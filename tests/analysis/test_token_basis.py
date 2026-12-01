# ruff: noqa: E501
# トークンと元の相場の測定部品のテスト: 合成データで既知の答えと一致することを確かめる
import numpy as np

from fx_trader.analysis import token_basis as tb


def test_lagged_corr_finds_lead() -> None:
    rng = np.random.default_rng(0)
    x = rng.normal(size=5000)
    y = np.r_[np.zeros(2), x[:-2]] + 0.1 * rng.normal(size=5000)  # yはxより2遅れる
    c, n = tb.lagged_corr(x, y, [-2, 0, 2, 3])
    assert c[2] > 0.9 and abs(c[1]) < 0.1 and abs(c[0]) < 0.1 and n[2] > 4900


def test_half_life_ar1() -> None:
    rng = np.random.default_rng(1)
    d = np.zeros(20000)
    for i in range(1, len(d)):
        d[i] = 0.9 * d[i - 1] + rng.normal()
    phi, hl = tb.half_life(d)
    assert abs(phi - 0.9) < 0.02 and abs(hl - np.log(0.5) / np.log(0.9)) < 1.0


def test_expanding_forecast_has_no_lookahead() -> None:
    rng = np.random.default_rng(2)
    x = rng.normal(size=200)
    gap = 0.5 * x + 0.1 * rng.normal(size=200)
    p1, _ = tb.expanding_forecast(x, gap, 30)
    gap2 = gap.copy()
    gap2[150:] = 99.0  # 未来を書き換えても、それ以前の予測は変わらない
    p2, _ = tb.expanding_forecast(x, gap2, 30)
    assert np.allclose(p1[:151], p2[:151], equal_nan=True)
    assert np.isnan(p1[0]) and abs(p1[100] - 0.5 * x[100]) < 0.1


def test_gap_events_and_last_at() -> None:
    m = np.array([1, 2, 3, 100, 101, 400], dtype=np.int64)
    e = tb.gap_events(m, 30)
    assert e.tolist() == [[3, 100, 97], [101, 400, 299]]
    v = np.arange(6, dtype=float)
    out = tb.last_at(m, v, [0, 3, 50, 99, 1000], max_stale=60)
    assert (
        np.isnan(out[0]) and out[1] == 2 and out[2] == 2 and np.isnan(out[3]) and np.isnan(out[4])
    )


def test_wilson_low_and_dense() -> None:
    assert 0.7 < tb.wilson_low(80, 100) < 0.8
    assert np.isnan(tb.wilson_low(0, 0))
    d = tb.dense(np.array([5, 7]), np.array([1.0, 2.0]), 4, 8)
    assert np.isnan(d[0]) and d[1] == 1.0 and np.isnan(d[2]) and d[3] == 2.0
