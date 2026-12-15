"""eroya `us-stocks-day-aggs` day bars: reader, symbol spellings, listing segments, adjustment.

The data (DuckDB over hive-partitioned Parquet, 2020 onwards, delisted names kept) is raw: no
split or dividend adjustment, no security type, and symbols are reused by unrelated securities.
A gap of >= REUSE_GAP trading days starts a new `segment`.

`AdjustedBars` adjusts with the factor table eroya_data builds (adj_factors.parquet) and adds the
hourly snapshot; the app uses it. research/rlib/eroya.py reads the same factor table for its
adapter (all listings, split flags) on top of `EroyaStore` and `segments`.
"""
from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

OHLCV = ["Open", "High", "Low", "Close", "Volume"]
REUSE_GAP = 20


# ---------------------------------------------------------------- symbols
def to_eroya_symbol(symbol: str) -> str:
    """yfinance / TradingView / eroya spellings → eroya. BRK-B → BRK.B, ABR-PD → ABRpD."""
    s = symbol.strip()
    if re.fullmatch(r"[A-Z]+p[A-Z]*", s):  # already eroya preferred notation
        return s
    s = s.upper()
    m = re.fullmatch(r"([A-Z]+)-P([A-Z]?)", s)
    if m:
        return f"{m[1]}p{m[2]}"
    return s.replace("-", ".")


def to_cache_symbol(symbol: str) -> str:
    """eroya → yfinance price-cache file name. BRK.B → BRK-B, ABRpD → ABR-PD."""
    m = re.fullmatch(r"([A-Z]+)p([A-Z]*)", symbol)
    if m:
        return f"{m[1]}-P{m[2]}"
    return symbol.replace(".", "-")


# ---------------------------------------------------------------- raw access
class EroyaStore:
    """Thin DuckDB reader. Filters on `ticker` and the `year` partition are pushed down."""

    def __init__(self, root: Path):
        import duckdb

        self.source = f"read_parquet('{Path(root).as_posix()}/year=*/data.parquet', hive_partitioning=true)"
        self.con = duckdb.connect()
        self.con.execute("SET enable_progress_bar = false")

    def query(self, tickers: list[str] | None = None, start: str | None = None,
              end: str | None = None) -> pd.DataFrame:
        """Long frame: ticker, date (New York trading date), Open, High, Low, Close, Volume, Transactions."""
        where, params = [], []
        if tickers is not None:
            if not tickers:
                return pd.DataFrame(columns=["ticker", "date", *OHLCV, "Transactions"])
            where.append(f"ticker IN ({', '.join('?' * len(tickers))})")
            params += [to_eroya_symbol(t) for t in tickers]
        if start is not None:
            where.append("year >= ?")
            params.append(pd.Timestamp(start).year)
        if end is not None:
            where.append("year <= ?")
            params.append(pd.Timestamp(end).year)
        # Casting to an NY date in SQL avoids DuckDB's pytz requirement for tz-aware results.
        sql = (f"SELECT ticker, CAST(timezone('America/New_York', ts) AS DATE) AS date, "
               f"open AS Open, high AS High, low AS Low, close AS Close, "
               f"CAST(volume AS DOUBLE) AS Volume, transactions AS Transactions FROM {self.source}"
               + (" WHERE " + " AND ".join(where) if where else "") + " ORDER BY ticker, date")
        df = self.con.execute(sql, params).df()
        df["date"] = pd.to_datetime(df["date"])
        if start is not None:
            df = df[df["date"] >= pd.Timestamp(start)]
        if end is not None:
            df = df[df["date"] <= pd.Timestamp(end)]
        return df.reset_index(drop=True)

    @lru_cache(maxsize=1)
    def calendar(self) -> pd.DatetimeIndex:
        sql = (f"SELECT DISTINCT CAST(timezone('America/New_York', ts) AS DATE) AS d "
               f"FROM {self.source} ORDER BY d")
        return pd.DatetimeIndex(pd.to_datetime(self.con.execute(sql).df()["d"]))


# ---------------------------------------------------------------- listings
def segments(index: pd.DatetimeIndex, calendar: pd.DatetimeIndex, gap: int = REUSE_GAP) -> np.ndarray:
    pos = calendar.get_indexer(index)
    jumps = np.diff(pos, prepend=pos[0]) >= gap
    return np.cumsum(jumps)


# ---------------------------------------------------------------- adjusted bars from eroya_data
NY_DATE = "CAST(timezone('America/New_York', ts) AS DATE)"


class AdjustedBars:
    """Adjusted day bars using the factor table that eroya_data builds (b04_build_factors.py →
    adj_factors.parquet: ticker, segment, start_date, end_date (exclusive), split_factor,
    total_factor), plus the provisional bars of the hourly snapshot (a04_snapshot.py) for the
    trading day whose flat file has not arrived yet.

    Prices are multiplied by total_factor (splits and cash dividends, like yfinance auto_adjust) and
    volume divided by split_factor, as eroya_data's own `day_adj` view does; a bar outside every
    interval has factor 1. A day in both the flat files and the snapshot uses the flat bar. Only the
    most recent listing of a reused symbol is returned (a gap of >= REUSE_GAP trading days starts a
    new one, the rule b04 uses for its segments).

    Inputs are reloaded when their files change (`refresh`). A missing factor file leaves prices
    unadjusted; a missing snapshot file means no provisional bars. Not thread-safe: one DuckDB
    connection, so callers serialise access.
    """

    def __init__(self, bars_dir: Path, factors_file: Path, snapshot_file: Path | None = None):
        import duckdb

        self.bars_dir = Path(bars_dir)
        self.factors_file = Path(factors_file)
        self.snapshot_file = Path(snapshot_file) if snapshot_file else None
        self.source = f"read_parquet('{self.bars_dir.as_posix()}/year=*/data.parquet', hive_partitioning=true)"
        self.con = duckdb.connect()
        self.con.execute("SET enable_progress_bar = false")
        self.calendar: pd.DatetimeIndex = pd.DatetimeIndex([])
        self.snapshot_utc: pd.Timestamp | None = None
        self.factors_loaded = False
        self.key = None
        self._keys: dict[str, object] = {}
        self._flat_dates: pd.DatetimeIndex = pd.DatetimeIndex([])

    # ------------------------------------------------------------ inputs
    @staticmethod
    def _mtime(path: Path | None):
        return path.stat().st_mtime_ns if path is not None and path.exists() else None

    def _flat_key(self):
        return tuple(sorted((p.parent.name, p.stat().st_mtime_ns) for p in self.bars_dir.glob("year=*/data.parquet")))

    def refresh(self) -> bool:
        """Reload whichever input changed. Returns True when anything was reloaded."""
        keys = {"flat": self._flat_key(), "factors": self._mtime(self.factors_file),
                "snapshot": self._mtime(self.snapshot_file)}
        if keys == self._keys:
            return False
        if keys["flat"] != self._keys.get("flat"):
            d = self.con.execute(f"SELECT DISTINCT {NY_DATE} AS d FROM {self.source} ORDER BY d").df()["d"]
            self._flat_dates = pd.DatetimeIndex(pd.to_datetime(d))
        if keys["factors"] != self._keys.get("factors") or "factors" not in self._keys:
            self._load_factors()
        if keys["snapshot"] != self._keys.get("snapshot") or "snapshot" not in self._keys:
            self._load_snapshot()
        snap_dates = pd.to_datetime(self.con.execute("SELECT DISTINCT date FROM snap").df()["date"])
        self.calendar = self._flat_dates.union(pd.DatetimeIndex(snap_dates)).sort_values()
        cal = pd.DataFrame({"date": self.calendar.date, "pos": np.arange(len(self.calendar))})
        self.con.register("cal_df", cal)
        self.con.execute("CREATE OR REPLACE TEMP TABLE cal AS SELECT CAST(date AS DATE) AS date, pos FROM cal_df")
        self.con.unregister("cal_df")
        self._keys = keys
        self.key = tuple(keys.values())
        return True

    def _load_factors(self) -> None:
        if self.factors_file.exists():
            self.con.execute(
                "CREATE OR REPLACE TEMP TABLE factors AS SELECT ticker, start_date, end_date, split_factor, "
                f"total_factor FROM read_parquet('{self.factors_file.as_posix()}')")
            self.factors_loaded = True
        else:
            self.con.execute("CREATE OR REPLACE TEMP TABLE factors (ticker VARCHAR, start_date DATE, "
                             "end_date DATE, split_factor DOUBLE, total_factor DOUBLE)")
            self.factors_loaded = False

    def _load_snapshot(self) -> None:
        cols = ("ticker VARCHAR, date DATE, open DOUBLE, high DOUBLE, low DOUBLE, close DOUBLE, "
                "volume DOUBLE, snapshot_epoch DOUBLE")
        self.con.execute(f"CREATE OR REPLACE TEMP TABLE snap ({cols})")
        self.snapshot_utc = None
        if self.snapshot_file is None or not self.snapshot_file.exists():
            return
        self.con.execute(
            f"INSERT INTO snap SELECT ticker, {NY_DATE}, open, high, low, close, CAST(volume AS DOUBLE), "
            f"epoch(snapshot_utc) FROM read_parquet('{self.snapshot_file.as_posix()}')")
        newest = self.con.execute("SELECT max(snapshot_epoch) FROM snap").fetchone()[0]
        self.snapshot_utc = None if newest is None else pd.Timestamp(newest, unit="s", tz="UTC")

    @property
    def provisional_dates(self) -> pd.DatetimeIndex:
        """Calendar days that only the snapshot has (after the last flat-file day). Any bar on
        these days is provisional; normally there is at most one."""
        if not len(self._flat_dates):
            return self.calendar
        return self.calendar[self.calendar > self._flat_dates[-1]]

    # ------------------------------------------------------------ bars
    def query(self, tickers: list[str], start=None, provisional: bool = True) -> pd.DataFrame:
        """Long frame: ticker, date, Open, High, Low, Close, Volume (adjusted), RawClose, provisional.
        `start` limits the dates (the listing filter then only sees that window). Call `refresh`
        first; it is not called here so a batch of queries sees one version of the inputs."""
        cols = ["ticker", "date", *OHLCV, "RawClose", "provisional"]
        tickers = sorted({to_eroya_symbol(t) for t in tickers})
        if not tickers:
            return pd.DataFrame(columns=cols)
        if not self._keys:
            self.refresh()
        marks = ", ".join("?" * len(tickers))
        flat_where, params = f"ticker IN ({marks})", list(tickers)
        if start is not None:
            flat_where += " AND year >= ?"
            params.append(pd.Timestamp(start).year)
        snap_part = ""
        if provisional:
            snap_part = (f"UNION ALL SELECT ticker, date, open, high, low, close, volume, TRUE "
                         f"FROM snap WHERE ticker IN ({marks})")
            params += tickers
        date_where = ""
        if start is not None:
            date_where = "WHERE date >= ?"
            params.append(pd.Timestamp(start).date())
        sql = f"""
            WITH b AS (
                SELECT ticker, {NY_DATE} AS date, open, high, low, close, CAST(volume AS DOUBLE) AS volume,
                       FALSE AS provisional
                FROM {self.source} WHERE {flat_where}
                {snap_part}),
            d AS (SELECT * FROM b {date_where}
                  QUALIFY row_number() OVER (PARTITION BY ticker, date ORDER BY provisional) = 1),
            g AS (SELECT d.*, c.pos - lag(c.pos) OVER (PARTITION BY d.ticker ORDER BY d.date) AS step
                  FROM d JOIN cal c USING (date)),
            s AS (SELECT *, sum(CASE WHEN step >= {REUSE_GAP} THEN 1 ELSE 0 END)
                            OVER (PARTITION BY ticker ORDER BY date ROWS UNBOUNDED PRECEDING) AS seg
                  FROM g),
            l AS (SELECT * FROM s QUALIFY seg = max(seg) OVER (PARTITION BY ticker))
            SELECT l.ticker, l.date,
                   l.open  * coalesce(f.total_factor, 1) AS Open,
                   l.high  * coalesce(f.total_factor, 1) AS High,
                   l.low   * coalesce(f.total_factor, 1) AS Low,
                   l.close * coalesce(f.total_factor, 1) AS Close,
                   l.volume / coalesce(f.split_factor, 1) AS Volume,
                   l.close AS RawClose, l.provisional
            FROM l LEFT JOIN factors f
              ON l.ticker = f.ticker AND l.date >= f.start_date AND l.date < f.end_date
            ORDER BY l.ticker, l.date"""
        df = self.con.execute(sql, params).df()
        df["date"] = pd.to_datetime(df["date"])
        return df[cols]

    def wide(self, symbols: list[str], fields=("Close", "RawClose"), provisional: bool = False,
             chunk: int = 1500, progress=None) -> tuple[pd.DatetimeIndex, dict[str, pd.DataFrame]]:
        """(calendar, {field: frame}): one column per eroya symbol found, one row per calendar day
        (with provisional=True the calendar includes the snapshot day). Fields are query columns:
        Open, High, Low, Close, Volume (adjusted) and RawClose."""
        self.refresh()
        eroya = sorted({to_eroya_symbol(s) for s in symbols})
        parts: dict[str, list[pd.DataFrame]] = {f: [] for f in fields}
        for k in range(0, len(eroya), chunk):
            q = self.query(eroya[k:k + chunk], provisional=provisional)
            for f in fields:
                parts[f].append(q.pivot(index="date", columns="ticker", values=f))
            if progress:
                progress(min(k + chunk, len(eroya)), len(eroya))
        cal = self.calendar if provisional else self._flat_dates
        return cal, {f: (pd.concat(p, axis=1) if p else pd.DataFrame()).reindex(cal) for f, p in parts.items()}

    def closes(self, symbols: list[str], provisional: bool = False, chunk: int = 1500, progress=None):
        """(calendar, adjusted closes, raw closes): one column per eroya symbol found, on the
        calendar."""
        cal, w = self.wide(symbols, ("Close", "RawClose"), provisional, chunk, progress)
        return cal, w["Close"], w["RawClose"]
