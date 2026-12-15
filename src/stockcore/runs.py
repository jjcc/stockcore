"""The Study 8 run-day rule: a day is in a local run when, over the trailing WIN trading days,
at least MIN_VALID days traded, UP_SHARE of them closed up, the total return is positive, and the
log price stayed above its EMA_N-day EMA on ABOVE_SHARE of them."""
from __future__ import annotations

import numpy as np

WIN, UP_SHARE, ABOVE_SHARE, EMA_N, MIN_VALID = 20, 0.60, 0.80, 10, 18
MERGE_GAP = 5  # run days with at most this many non-run days between them form one episode


def rsum(X: np.ndarray, w: int) -> np.ndarray:
    """Trailing w-column sum along axis 1, NaN treated as 0; the first w-1 columns are NaN."""
    C = np.cumsum(np.nan_to_num(X.astype(np.float64), nan=0.0), axis=1)
    out = np.full(C.shape, np.nan)
    out[:, w - 1] = C[:, w - 1]
    out[:, w:] = C[:, w:] - C[:, :-w]
    return out


def run_days(r: np.ndarray) -> np.ndarray:
    """Boolean run indicator from a (rows x days) log-return matrix with NaN where not trading."""
    v = np.isfinite(r)
    n = rsum(v, WIN)
    with np.errstate(invalid="ignore", divide="ignore"):  # n = 0 before a series starts → NaN → not a run
        up = rsum(r > 0, WIN) / n
    ret = rsum(np.where(v, r, 0.0), WIN)
    lp = np.cumsum(np.where(v, r, 0.0), axis=1)
    a = 2.0 / (EMA_N + 1)
    ema = np.full(r.shape[0], np.nan)
    above = np.zeros(r.shape, bool)
    for t in range(r.shape[1]):
        vt = v[:, t]
        ema = np.where(vt, np.where(np.isnan(ema), lp[:, t], ema + a * (lp[:, t] - ema)), ema)
        above[:, t] = vt & (lp[:, t] > ema + 1e-12)
    with np.errstate(invalid="ignore", divide="ignore"):
        ab = rsum(above, WIN) / n
        return (n >= MIN_VALID) & (up >= UP_SHARE) & (ret > 0) & (ab >= ABOVE_SHARE)


def episodes(row: np.ndarray) -> list[tuple[int, int]]:
    """(first run day, last run day) per episode; run days <= MERGE_GAP apart are merged."""
    idx = np.flatnonzero(row)
    if not len(idx):
        return []
    br = np.flatnonzero(np.diff(idx) > MERGE_GAP + 1)
    starts = np.r_[idx[0], idx[br + 1]]
    ends = np.r_[idx[br], idx[-1]]
    return list(zip(starts.tolist(), ends.tolist()))
