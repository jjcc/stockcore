"""Industry indices (Study 15) and their daily candles (Study 16).

Two daily indices per industry, both rebalanced at each quarter start and chain-linked (base 100):
  cap  weights = shares x raw close at the rebalance date, any single member capped at CAP
  eq   equal weights
Within a quarter the holdings are fixed, so weights drift with prices as in a real index. A member
without prices at a rebalance date joins at the next one; a delisted member holds its last value.

Candles (`build_candles`): the close is the index level; the open is the weighted member opens (day
bars: each member's first regular-session trade). The weighted member highs and lows overstate the
index's real high and low, because members peak at different times; the wicks beyond the body are
shrunk by k = sqrt(w'Sw) / (w . sigma), from members' daily-return covariance S over the K_WINDOW
trading days before each month. Study 16 (research/output/16_industry_candles__eroya) measured
against minute data: k cuts the wick error by 45-70%; wicks stay estimates (typical error about 0.2%
of the index for cap, 0.4% for eq).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .runs import run_days

CAP = 0.25
KINDS = ("cap", "eq")


def cap_weights(w: np.ndarray, cap: float = CAP) -> np.ndarray:
    """Normalise to sum 1 with no weight above `cap` (excess spread pro rata over the rest);
    equal weights when there are too few members for the cap to be met."""
    w = w / w.sum()
    if len(w) * cap <= 1:
        return np.full(len(w), 1 / len(w))
    for _ in range(50):
        over = w > cap + 1e-12
        if not over.any():
            break
        excess = (w[over] - cap).sum()
        w[over] = cap
        under = ~over & (w < cap)
        w[under] += excess * w[under] / w[under].sum()
    return w


def quarter_starts(cal: pd.DatetimeIndex) -> np.ndarray:
    """Position of the first trading day of each calendar quarter."""
    return pd.Series(np.arange(len(cal)), index=cal).groupby(cal.to_period("Q")).min().to_numpy()


def _segments(TR: pd.DataFrame, RAW: pd.DataFrame, shares: pd.Series, kind: str):
    """Quarter segments of an index: (a, b, cols, w, base) with a, b the first and last calendar
    positions (b = the next quarter's first day, or the last day), the members priced at a, their
    weights set at a, and their total-return closes at a."""
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}, not {kind!r}")
    cal = TR.index
    starts = quarter_starts(cal)
    for i, a in enumerate(starts):
        b = starts[i + 1] if i + 1 < len(starts) else len(cal) - 1
        base = TR.iloc[a]
        ok = base.notna() & (base > 0) & RAW.iloc[a].notna()
        if ok.sum() < 2:
            continue
        cols = base.index[ok]
        if kind == "cap":
            w = cap_weights((shares.reindex(cols).fillna(0) * RAW.iloc[a][cols]).to_numpy(float))
        else:
            w = np.full(len(cols), 1 / len(cols))
        yield a, b, cols, w, base[cols]


def build_index(TR: pd.DataFrame, RAW: pd.DataFrame, shares: pd.Series, kind: str) -> pd.Series:
    """Daily index level from total-return closes `TR` and raw closes `RAW` (same calendar index,
    one column per member) and `shares` per member (used by kind="cap")."""
    level, out = 100.0, pd.Series(np.nan, index=TR.index)
    for a, b, cols, w, base in _segments(TR, RAW, shares, kind):
        path = TR.iloc[a:b + 1][cols].ffill() / base  # a delisted member holds its last value
        v = path.to_numpy() @ w
        if np.isnan(out.iloc[a]):
            out.iloc[a:b + 1] = level * v
        else:
            out.iloc[a + 1:b + 1] = out.iloc[a] * v[1:]
        level = out.iloc[b]
    return out


K_WINDOW, K_MIN_OBS = 63, 40


def wick_k(returns: np.ndarray, w: np.ndarray) -> float:
    """Share of the summed member wicks that the index really moves: sqrt(w'Sw) / (w . sigma), from
    daily returns (rows = days, columns = members, NaN = no bar). Members with fewer than
    K_MIN_OBS returns are left out; NaN when fewer than two remain."""
    good = np.isfinite(returns).sum(axis=0) >= K_MIN_OBS
    if good.sum() < 2:
        return np.nan
    r = returns[:, good]
    r = r - np.nanmean(r, axis=0)
    r = np.where(np.isfinite(r), r, 0.0)  # a missing day contributes no co-movement
    v = w[good] / w[good].sum()
    n = (np.isfinite(returns[:, good])).sum(axis=0)
    sig = np.sqrt((r ** 2).sum(axis=0) / (n - 1))
    port = np.sqrt(((r @ v) ** 2).sum() / (len(r) - 1))
    denom = float(v @ sig)
    return float(min(port / denom, 1.0)) if denom > 0 else np.nan


def build_candles(TR: pd.DataFrame, RAW: pd.DataFrame, OPEN: pd.DataFrame, HIGH: pd.DataFrame,
                  LOW: pd.DataFrame, shares: pd.Series, kind: str) -> pd.DataFrame:
    """Daily candles of the index `build_index` returns: columns open, high, low, close, k.
    OPEN/HIGH/LOW are adjusted like TR (same factors), NaN where a member has no bar. A member
    without a bar that day counts as unchanged. The first day of the index has open = high = low =
    close; k is NaN where it cannot be estimated (then the raw weighted wicks are used)."""
    cal = TR.index
    res = np.full((len(cal), 5), np.nan)  # open, high, low, close, k
    rets = TR.pct_change(fill_method=None)
    month_first = pd.Series(np.arange(len(cal)), index=cal).groupby(cal.to_period("M")).transform("min").to_numpy()
    level = 100.0
    for a, b, cols, w, base in _segments(TR, RAW, shares, kind):
        P = (TR.iloc[a:b + 1][cols].ffill() / base).to_numpy()
        if np.isnan(res[a, 3]):  # the index (re)starts here
            res[a, :4] = level * (P[0] @ w)
        level_a = res[a, 3]
        P1 = P[1:]
        if not len(P1):
            continue
        filled = {}
        for f, F in (("open", OPEN), ("high", HIGH), ("low", LOW)):
            x = (F.iloc[a + 1:b + 1][cols] / base).to_numpy()
            filled[f] = level_a * (np.where(np.isfinite(x), x, P1) @ w)
        c = level_a * (P1 @ w)
        o = filled["open"]
        days = np.arange(a + 1, b + 1)
        k = np.full(len(days), np.nan)
        for m0 in np.unique(month_first[days]):
            drift = w * P[max(m0 - 1 - a, 0)]
            k[month_first[days] == m0] = wick_k(rets.iloc[max(m0 - K_WINDOW, 0):m0][cols].to_numpy(float), drift)
        kk = np.where(np.isnan(k), 1.0, k)
        top, bot = np.maximum(o, c), np.minimum(o, c)
        res[a + 1:b + 1] = np.column_stack([
            o, top + kk * np.maximum(filled["high"] - top, 0.0), bot - kk * np.maximum(bot - filled["low"], 0.0), c, k])
        level = res[b, 3]
    return pd.DataFrame(res, index=cal, columns=["open", "high", "low", "close", "k"])


def current_weights(TR: pd.DataFrame, RAW: pd.DataFrame, shares: pd.Series, kind: str = "cap") -> pd.Series:
    """Weights set at the latest rebalance (members priced then), indexed by member."""
    a = quarter_starts(TR.index)[-1]
    base = TR.iloc[a]
    cols = base.index[base.notna() & (base > 0) & RAW.iloc[a].notna()]
    if len(cols) == 0:
        return pd.Series(dtype=float)
    if kind == "cap":
        w = cap_weights((shares.reindex(cols).fillna(0) * RAW.iloc[a][cols]).to_numpy(float))
    else:
        w = np.full(len(cols), 1 / len(cols))
    return pd.Series(w, index=cols)


def index_run_days(levels: pd.DataFrame) -> pd.DataFrame:
    """Run days (Study 8 rule) of each column of a level frame."""
    r = np.log(levels).diff().T.to_numpy()
    return pd.DataFrame(run_days(r).T, index=levels.index, columns=levels.columns)
