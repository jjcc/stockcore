"""AdjustedBars: eroya bars × eroya_data's factor table, plus the provisional snapshot."""
from pathlib import Path

import pandas as pd
import pytest

from stockcore.eroya import AdjustedBars

DAYS = pd.bdate_range("2024-12-02", periods=30)
SPLIT = DAYS[20]  # ABC 2-for-1: 100 → 50


def _ts(d) -> pd.Timestamp:
    return pd.Timestamp(d).tz_localize("America/New_York").tz_convert("UTC")


def _bar(ticker, d, px, volume=1000):
    return {"ticker": ticker, "ts": _ts(d), "open": px, "high": px + 1, "low": px - 1, "close": px,
            "volume": volume, "transactions": 10}


def write_inputs(root: Path, snapshot: bool = True, factors: bool = True) -> dict:
    rows = []
    for i, d in enumerate(DAYS):
        rows.append(_bar("ABC", d, 100.0 if d < SPLIT else 50.0))
        rows.append(_bar("BRK.B", d, 400.0 + i))
        rows.append(_bar("DIV", d, 20.0))
        if i < 5 or i >= 26:  # XYZ: an old listing, a 21-day gap, then a new one
            rows.append(_bar("XYZ", d, 5.0 if i < 5 else 80.0))
    df = pd.DataFrame(rows)
    bars = root / "us-stocks-day-aggs"
    for year, g in df.groupby(df["ts"].dt.tz_convert("America/New_York").dt.year):
        (bars / f"year={year}").mkdir(parents=True)
        g.assign(year=year).drop(columns="year").to_parquet(bars / f"year={year}" / "data.parquet", index=False)
    end = pd.Timestamp("9999-12-31").date()
    f = pd.DataFrame([
        ("ABC", 0, DAYS[0].date(), SPLIT.date(), 0.5, 0.5),
        ("ABC", 0, SPLIT.date(), end, 1.0, 1.0),
        ("DIV", 0, DAYS[0].date(), DAYS[10].date(), 1.0, 0.98),
        ("XYZ", 0, DAYS[0].date(), DAYS[5].date(), 1.0, 0.5),  # old listing only
    ], columns=["ticker", "segment", "start_date", "end_date", "split_factor", "total_factor"])
    factors_file = root / "adj_factors.parquet"
    if factors:
        f.to_parquet(factors_file, index=False)
    snap = root / "snapshot.parquet"
    if snapshot:
        today = DAYS[-1] + pd.offsets.BDay(1)
        taken = pd.Timestamp("2025-01-13 18:05", tz="UTC")
        pd.DataFrame([{**_bar("ABC", today, 52.0, 500), "snapshot_utc": taken},
                      {**_bar("BRK.B", DAYS[-1], 999.0), "snapshot_utc": taken}]).to_parquet(snap, index=False)
    return {"bars_dir": bars, "factors_file": factors_file, "snapshot_file": snap}


def test_factors_applied_to_prices_and_volume(tmp_path: Path):
    src = AdjustedBars(**write_inputs(tmp_path))
    df = src.query(["ABC", "DIV"], provisional=False).set_index(["ticker", "date"])
    abc, div = df.loc["ABC"], df.loc["DIV"]
    assert len(abc) == 30 and not abc["provisional"].any()
    assert abc["Close"].iloc[0] == 50.0 and abc["High"].iloc[0] == 50.5 and abc["Volume"].iloc[0] == 2000.0
    assert abc["RawClose"].iloc[0] == 100.0
    assert abc["Close"].iloc[-1] == 50.0 and abc["Volume"].iloc[-1] == 1000.0
    # Dividend: prices only, volume untouched.
    assert div["Close"].iloc[0] == pytest.approx(19.6) and div["Volume"].iloc[0] == 1000.0
    assert div["Close"].iloc[10] == 20.0


def test_snapshot_adds_today_and_flat_bar_wins(tmp_path: Path):
    src = AdjustedBars(**write_inputs(tmp_path))
    df = src.query(["ABC", "BRK-B"])
    abc = df[df["ticker"] == "ABC"]
    assert len(abc) == 31 and abc["provisional"].tolist() == [False] * 30 + [True]
    assert abc["Close"].iloc[-1] == 52.0 and abc["Volume"].iloc[-1] == 500.0
    brk = df[df["ticker"] == "BRK.B"]
    assert len(brk) == 30 and brk["Close"].iloc[-1] == 429.0 and not brk["provisional"].any()
    assert src.snapshot_utc == pd.Timestamp("2025-01-13 18:05", tz="UTC")
    assert src.calendar[-1] == DAYS[-1] + pd.offsets.BDay(1)


def test_last_listing_only(tmp_path: Path):
    df = AdjustedBars(**write_inputs(tmp_path)).query(["XYZ"])
    assert len(df) == 4 and (df["Close"] == 80.0).all()


def test_start_limits_dates(tmp_path: Path):
    df = AdjustedBars(**write_inputs(tmp_path)).query(["ABC"], start=DAYS[25], provisional=False)
    assert df["date"].min() == DAYS[25] and len(df) == 5


def test_missing_factor_and_snapshot_files(tmp_path: Path):
    src = AdjustedBars(**write_inputs(tmp_path, snapshot=False, factors=False))
    df = src.query(["ABC"])
    assert len(df) == 30 and df["Close"].iloc[0] == 100.0
    assert not src.factors_loaded and src.snapshot_utc is None


def test_reloads_when_snapshot_changes(tmp_path: Path):
    paths = write_inputs(tmp_path, snapshot=False)
    src = AdjustedBars(**paths)
    assert len(src.query(["ABC"])) == 30 and not src.refresh()
    today = DAYS[-1] + pd.offsets.BDay(1)
    pd.DataFrame([{**_bar("ABC", today, 52.0), "snapshot_utc": pd.Timestamp("2025-01-13", tz="UTC")}]
                 ).to_parquet(paths["snapshot_file"], index=False)
    assert src.refresh() and len(src.query(["ABC"])) == 31


def test_closes(tmp_path: Path):
    cal, adj, raw = AdjustedBars(**write_inputs(tmp_path)).closes(["ABC", "BRK-B", "NOPE"])
    assert list(cal) == list(DAYS) and set(adj.columns) == {"ABC", "BRK.B"}
    assert adj["ABC"].iloc[0] == 50.0 and raw["ABC"].iloc[0] == 100.0


def test_provisional_dates(tmp_path: Path):
    src = AdjustedBars(**write_inputs(tmp_path))
    src.refresh()
    assert list(src.provisional_dates) == [DAYS[-1] + pd.offsets.BDay(1)]
    src2 = AdjustedBars(**write_inputs(tmp_path / "x", snapshot=False))
    src2.refresh()
    assert len(src2.provisional_dates) == 0
