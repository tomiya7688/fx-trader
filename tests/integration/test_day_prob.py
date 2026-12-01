# 『今日勝つ確率』のテスト: t分布の累積、未来を使わないこと、較正の改善、見送りの効果
import numpy as np

from fx_trader.integration.day_prob import (
    calibration_metrics,
    fit_t,
    raw_day_prob,
    skip_effect,
    t_cdf,
    walk_forward_calibrate,
)


def test_t_cdf_known_values():
    assert abs(t_cdf(0.0, 5) - 0.5) < 1e-9
    assert abs(t_cdf(2.015, 5) - 0.95) < 1e-3  # 自由度5の95%点
    assert abs(t_cdf(-1.0, 1) - 0.25) < 1e-6  # コーシー分布


def test_fit_t_heavy_tail_has_small_df():
    rng = np.random.default_rng(0)
    v = rng.standard_t(4, 4000)
    _, _, df = fit_t(v, np.ones(len(v)))
    assert 3.0 <= df <= 8.0


def test_raw_day_prob_does_not_use_future():
    rng = np.random.default_rng(1)
    x = rng.normal(0.3, 1.0, 120)
    a = np.ones(120, dtype=bool)
    p1 = raw_day_prob(x, a)
    y = x.copy()
    y[100:] = -50.0
    p2 = raw_day_prob(y, a)
    assert np.allclose(p1[:100], p2[:100], equal_nan=True)
    assert np.isnan(p1[:20]).all() and np.isfinite(p1[50])


def test_calibration_fixes_overconfidence_and_is_causal():
    rng = np.random.default_rng(2)
    n = 1500
    true_q = rng.uniform(0.3, 0.7, n)
    y = (rng.random(n) < true_q).astype(float)
    p = np.clip(0.5 + (true_q - 0.5) * 3.0, 0.02, 0.98)  # 過信した予測
    base = calibration_metrics(p, y)
    for method in ("iso", "platt"):
        q = walk_forward_calibrate(p, y, method=method)
        m = calibration_metrics(q[300:], y[300:])
        assert m["brier"] < calibration_metrics(p[300:], y[300:])["brier"]
    y2 = y.copy()
    y2[1000:] = 1 - y2[1000:]
    q1 = walk_forward_calibrate(p, y, method="iso")
    q2 = walk_forward_calibrate(p, y2, method="iso")
    assert np.allclose(q1[:1000], q2[:1000])
    assert base["ece"] > 0.05


def test_skip_effect_raises_win_rate_when_informative():
    rng = np.random.default_rng(3)
    q = rng.uniform(0.3, 0.9, 2000)
    pnl = np.where(rng.random(2000) < q, 1.0, -1.0)
    rows = skip_effect(pnl, np.ones(2000, dtype=bool), q, thresholds=(0.0, 0.7))
    assert rows[1]["win"] > rows[0]["win"] and rows[1]["kept_frac"] < 1.0
