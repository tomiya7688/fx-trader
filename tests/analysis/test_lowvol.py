import numpy as np
import pandas as pd
import pytest

from fx_trader.analysis.lowvol import build_frame, expanding_quantile_mask, parkinson, rule_pnl


def _daily(n=400, seed=0):
    rng = np.random.default_rng(seed)
    c = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    o = np.r_[c[0], c[:-1]] * (1 + rng.normal(0, 0.002, n))
    h = np.maximum(o, c) * 1.003
    low = np.minimum(o, c) * 0.997
    return pd.DataFrame(
        {"date": pd.date_range("2020-01-01", periods=n), "o": o, "h": h, "l": low, "c": c}
    )


def test_parkinson_ignores_broken_bars():
    v = parkinson(np.array([101.0, 99.0]), np.array([99.0, 101.0]))
    assert v[0] > 0 and np.isnan(v[1])


def test_expanding_quantile_uses_only_history():
    x = pd.Series(np.r_[np.ones(300), 5.0, np.ones(10)])
    m = expanding_quantile_mask(x, 1 / 3, 250)
    assert not m.iloc[300]  # 急に大きい日は低ボラでない
    assert not m.iloc[:249].any()


def test_no_lookahead_in_rules():
    # 後の行を書き換えても、前の損益が変わらないこと
    df = _daily()
    base = {r: rule_pnl(build_frame(df), r, "LV1") for r in ["R1", "R2", "R3b", "R4", "R5"]}
    df2 = df.copy()
    df2.loc[300:, ["o", "h", "l", "c"]] *= 1.5
    f2 = build_frame(df2)
    for r, p in base.items():
        q = rule_pnl(f2, r, "LV1")
        a, b = p.iloc[:290], q.iloc[:290]
        pd.testing.assert_series_equal(a, b)


def test_r1_all_pnl_matches_open_to_close_minus_cost():
    df = _daily(50)
    f = build_frame(df)
    p = rule_pnl(f, "R1", "ALL")
    exp = (f["c"] / f["o"] - 1) * 1e4 - 3.0
    np.testing.assert_allclose(p.to_numpy(), exp.to_numpy())


def test_unknown_rule():
    with pytest.raises(ValueError):
        rule_pnl(build_frame(_daily(50)), "R9", "ALL")
