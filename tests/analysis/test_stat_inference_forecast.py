# ruff: noqa: E501
import numpy as np
import pytest
from scipy import stats

from fx_trader.analysis import inference_forecast as f


def test_dm_detects_better_forecast():
    rng = np.random.default_rng(1)
    y = rng.normal(size=800)
    good = y + rng.normal(0, 0.5, 800)
    bad = y + rng.normal(0, 1.0, 800)
    r = f.diebold_mariano(good - y, bad - y)
    assert r["dm"] < -5 and r["p"] < 1e-5
    same = f.diebold_mariano(good - y, good - y + rng.normal(0, 1e-3, 800))
    assert same["p"] > 0.01
    # 帰無の下で棄却率は約5%
    rej = 0
    for _ in range(300):
        a, b = rng.normal(size=200), rng.normal(size=200)
        rej += f.diebold_mariano(a, b)["p"] < 0.05
    assert rej / 300 < 0.1


def test_mincer_zarnowitz():
    rng = np.random.default_rng(2)
    fc = rng.normal(size=2000)
    ok = f.mincer_zarnowitz(fc + rng.normal(size=2000), fc)
    assert ok["p"] > 0.01 and ok["b"] == pytest.approx(1, abs=0.1)
    bad = f.mincer_zarnowitz(0.5 * fc + rng.normal(size=2000), fc)
    assert bad["p"] < 1e-6


def test_giacomini_white():
    rng = np.random.default_rng(3)
    d = rng.normal(size=1500)
    assert f.giacomini_white(d)["p"] > 0.01
    d2 = np.zeros(1500)
    for i in range(1, 1500):
        d2[i] = 0.5 * d2[i - 1] + rng.normal()
    assert f.giacomini_white(d2)["p"] < 1e-6


def test_scores_known_values():
    assert f.brier_score([1, 0], [0.8, 0.3]) == pytest.approx((0.04 + 0.09) / 2)
    assert f.log_loss([1], [0.5]) == pytest.approx(np.log(2))
    # N(0,1)で y=0 のCRPSの既知値 2φ(0)-1/√π = 0.2337
    assert f.crps_gaussian(0.0, 0.0, 1.0) == pytest.approx(0.23369, abs=1e-4)
    s = np.random.default_rng(0).normal(size=4000)
    assert f.crps_ensemble(0.0, s) == pytest.approx(0.2337, abs=0.02)
    rng = np.random.default_rng(1)
    p = rng.uniform(size=5000)
    y = (rng.uniform(size=5000) < p).astype(float)
    d = f.brier_decomposition(y, p, 10)
    assert d["brier"] == pytest.approx(f.brier_score(y, p), abs=0.005)


def test_murphy_diagram_integrates_to_squared_error():
    rng = np.random.default_rng(4)
    y = rng.normal(size=500)
    fc = y + rng.normal(0, 0.5, 500)
    th = np.linspace(-8, 8, 3201)
    s = f.murphy_diagram(y, fc, th)
    # 基本スコアのθ積分は、2×二乗誤差の半分(=二乗誤差/2×2)に等しい: ∫S=(y-f)^2/2*... を確かめる
    area = np.trapezoid(s, th)
    assert area == pytest.approx(np.mean((y - fc) ** 2) / 2, rel=0.05)


def test_calibration_methods_improve_overconfident_probs():
    rng = np.random.default_rng(5)
    true_p = rng.uniform(0.2, 0.8, 8000)
    y = (rng.uniform(size=8000) < true_p).astype(float)
    over = np.clip(0.5 + 2.0 * (true_p - 0.5), 0.01, 0.99)  # 過信した確率
    base = f.log_loss(y, over)
    tr, te = slice(0, 4000), slice(4000, 8000)
    iso = f.isotonic_calibrate(over[tr], y[tr])
    assert f.log_loss(y[te], np.clip(iso(over[te]), 0.01, 0.99)) < f.log_loss(y[te], over[te])
    pl, _ = f.platt_scaling(np.log(over[tr] / (1 - over[tr])), y[tr])
    assert f.log_loss(y[te], pl(np.log(over[te] / (1 - over[te])))) < f.log_loss(y[te], over[te])
    be, _ = f.beta_calibration(over[tr], y[tr])
    assert f.log_loss(y[te], be(over[te])) < f.log_loss(y[te], over[te])
    assert f.expected_calibration_error(y[te], be(over[te])) < f.expected_calibration_error(
        y[te], over[te]
    )
    assert base > 0


def test_ic_direction_and_binom():
    r = f.ic_test_fisher_z(0.1, 403)
    assert r["z"] == pytest.approx(np.arctanh(0.1) * 20, rel=1e-6)
    assert r["ci"][0] < 0.1 < r["ci"][1]
    assert f.ic_test_fisher_z(0.3, 300, 0.1, 300)["diff_p"] < 0.1
    rng = np.random.default_rng(6)
    y = rng.normal(size=1000)
    assert f.pesaran_timmermann(y, y + rng.normal(size=1000))["p"] < 1e-6
    assert f.pesaran_timmermann(y, rng.normal(size=1000))["p"] > 0.01
    b = f.hit_rate_binom_test(550, 1000)
    assert b["p_greater"] == pytest.approx(stats.binom.sf(549, 1000, 0.5))
    assert b["ci"][0] < 0.55 < b["ci"][1]
