import numpy as np
import pandas as pd
import pytest

from stockcore.eroya import segments, to_cache_symbol, to_eroya_symbol
from stockcore.industry_index import (build_candles, build_index, cap_weights, current_weights, index_run_days,
                                      wick_k)
from stockcore.runs import episodes, run_days


def test_symbol_spellings_round_trip():
    assert to_eroya_symbol("BRK-B") == "BRK.B"
    assert to_eroya_symbol("ABR-PD") == "ABRpD"
    assert to_eroya_symbol("ABRpD") == "ABRpD"
    assert to_cache_symbol("BRK.B") == "BRK-B"
    assert to_cache_symbol("ABRpD") == "ABR-PD"


def test_cap_weights_caps_and_redistributes():
    w = cap_weights(np.array([90.0, 5.0, 3.0, 1.0, 1.0]))
    assert w.sum() == pytest.approx(1.0)
    assert w.max() <= 0.25 + 1e-9
    # Too few members for a 25% cap: equal weights.
    assert np.allclose(cap_weights(np.array([9.0, 1.0, 1.0])), 1 / 3)


def _cal(n=130, start="2025-01-01"):
    return pd.bdate_range(start, periods=n)


def test_build_index_equal_weight_and_chain_link():
    cal = _cal()
    a = pd.Series(np.linspace(10, 20, len(cal)), index=cal)
    b = pd.Series(np.full(len(cal), 5.0), index=cal)
    TR = pd.DataFrame({"A": a, "B": b})
    eq = build_index(TR, TR, pd.Series({"A": 1.0, "B": 1.0}), "eq")
    assert eq.iloc[0] == pytest.approx(100.0)
    # First quarter: equal weights at the start, then fixed holdings.
    q1_end = cal[cal < "2025-04-01"][-1]
    assert eq[q1_end] == pytest.approx(50 * a[q1_end] / a.iloc[0] + 50)
    # No jump at the rebalance.
    q2_start = cal[cal >= "2025-04-01"][0]
    assert np.isfinite(eq[q2_start])
    assert eq.notna().all()


def test_build_index_member_without_price_joins_next_quarter():
    cal = _cal()
    TR = pd.DataFrame({"A": 10.0, "B": 10.0, "C": np.nan}, index=cal)
    TR.loc[cal >= "2025-02-01", "C"] = 20.0
    eq = build_index(TR, TR, pd.Series(dtype=float), "eq")
    assert np.allclose(eq.to_numpy(), 100.0)
    w = current_weights(TR, TR, pd.Series({"A": 1.0, "B": 1.0, "C": 1.0}), "eq")
    assert set(w.index) == {"A", "B", "C"}


def test_build_index_rejects_unknown_kind():
    cal = _cal(5)
    TR = pd.DataFrame({"A": 1.0, "B": 1.0}, index=cal)
    with pytest.raises(ValueError):
        build_index(TR, TR, pd.Series(dtype=float), "price")


def test_run_days_and_episodes_on_steady_rise():
    n = 60
    r = np.full((2, n), 0.01)
    r[1] = np.where(np.arange(n) % 2 == 0, 0.02, -0.02)  # choppy: never a run
    days = run_days(r)
    assert not days[0, :19].any() and days[0, 25:].all()
    assert not days[1].any()
    assert episodes(np.array([1, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1], bool)) == [(0, 7), (15, 15)]
    levels = pd.DataFrame({"x": np.exp(np.cumsum(r[0]))}, index=_cal(n))
    assert index_run_days(levels)["x"].iloc[-1]


def test_segments_start_after_a_long_gap():
    cal = _cal(60)
    idx = cal[:10].append(cal[40:50])  # 30-day gap: symbol reused
    assert segments(idx, cal).tolist() == [0] * 10 + [1] * 10


def test_wick_k_correlated_vs_independent():
    rng = np.random.default_rng(0)
    one = rng.normal(0, 0.02, (63, 1))
    assert wick_k(np.repeat(one, 4, axis=1), np.full(4, 0.25)) == pytest.approx(1.0)
    k = wick_k(rng.normal(0, 0.02, (2000, 16)), np.full(16, 1 / 16))
    assert k == pytest.approx(0.25, abs=0.03)  # independent: 1/sqrt(n)
    sparse = rng.normal(0, 0.02, (63, 3))
    sparse[:30, 2] = np.nan  # too few returns: left out
    assert np.isfinite(wick_k(sparse, np.full(3, 1 / 3)))
    assert np.isnan(wick_k(sparse[:, 2:], np.ones(1)))


def _ohlc(cal, closes, spread=0.02, seed=1):
    rng = np.random.default_rng(seed)
    C = pd.DataFrame(closes, index=cal)
    O = C.shift(1).fillna(C) * (1 + rng.normal(0, 0.003, C.shape))
    top = np.maximum(O, C)
    bot = np.minimum(O, C)
    H = top * (1 + spread * rng.random(C.shape))
    L = bot * (1 - spread * rng.random(C.shape))
    return O, H, L, C


def test_build_candles_close_is_the_index_and_wicks_shrink():
    cal = _cal(260)
    rng = np.random.default_rng(3)
    closes = {s: 50 * np.exp(np.cumsum(rng.normal(0, 0.02, len(cal)))) for s in "ABCDEFGH"}
    O, H, L, C = _ohlc(cal, closes)
    shares = pd.Series(1.0, index=list(closes))
    for kind in ("cap", "eq"):
        c = build_candles(C, C, O, H, L, shares, kind)
        assert np.allclose(c["close"], build_index(C, C, shares, kind), equal_nan=True)
        body_top, body_bot = c[["open", "close"]].max(axis=1), c[["open", "close"]].min(axis=1)
        assert (c["high"] >= body_top - 1e-9).all() and (c["low"] <= body_bot + 1e-9).all()
        np.testing.assert_allclose(c[["open", "close"]].iloc[0], 100.0, rtol=0, atol=1e-12)
        k = c["k"].dropna()
        assert len(k) > 100 and ((k > 0) & (k < 1)).all()  # independent members: shrunk


def test_build_candles_identical_members_keep_full_wicks_and_missing_bar_is_flat():
    cal = _cal(150)
    x = 50 * np.exp(np.cumsum(np.random.default_rng(5).normal(0, 0.02, len(cal))))
    O, H, L, C = _ohlc(cal, {"A": x, "B": x})
    O["B"], H["B"], L["B"] = O["A"], H["A"], L["A"]
    shares = pd.Series(1.0, index=["A", "B"])
    c = build_candles(C, C, O, H, L, shares, "eq")
    late = c.index[-20:]
    assert np.allclose(c.loc[late, "k"], 1.0)
    # The index moves exactly like A: same wicks in relative terms.
    ratio = c.loc[late, "high"] / c.loc[late, "close"]
    assert np.allclose(ratio, (H["A"] / C["A"])[late])
    # B has no bar on one day: it counts as unchanged from its last close.
    day = cal[-5]
    O2, H2, L2 = O.copy(), H.copy(), L.copy()
    O2.loc[day, "B"] = H2.loc[day, "B"] = L2.loc[day, "B"] = np.nan
    c2 = build_candles(C, C, O2, H2, L2, shares, "eq")
    assert c2.loc[day, "close"] == pytest.approx(c.loc[day, "close"])
    assert c2.loc[day, "open"] != pytest.approx(c.loc[day, "open"])
