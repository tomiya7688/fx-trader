# ruff: noqa: E501
import numpy as np
import pytest
from sklearn.covariance import ledoit_wolf as sk_lw

from fx_trader.analysis import portfolio_stats as ps


def sample(t=400, n=6, seed=0):
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(n, n))
    return rng.normal(size=(t, n)) @ a * 0.01


def test_ledoit_wolf_matches_sklearn():
    x = sample()
    ref_cov, ref_sh = sk_lw(x)
    r = ps.ledoit_wolf_cov(x)
    assert r["shrinkage"] == pytest.approx(ref_sh, rel=1e-6)
    assert np.allclose(r["cov"], ref_cov)


def test_mp_denoise():
    rng = np.random.default_rng(1)
    f = rng.normal(size=(1000, 1))
    x = f @ np.ones((1, 20)) * 0.5 + rng.normal(size=(1000, 20))
    out = ps.mp_denoise_corr(np.corrcoef(x, rowvar=False), 1000 / 20)
    assert out["n_signal"] == 1
    assert np.allclose(np.diag(out["corr"]), 1.0)


def test_hrp_and_risk_parity():
    cov = np.diag([1.0, 4.0, 9.0]) * 1e-4
    w = ps.hrp_weights(cov)["w"]
    assert w.sum() == pytest.approx(1.0) and np.all(w > 0) and w[0] > w[1] > w[2]
    # 無相関なら、リスクパリティは逆標準偏差の比
    rp = ps.risk_parity_weights(cov)
    assert rp == pytest.approx(np.array([6, 3, 2]) / 11, abs=1e-4)
    c = sample()
    cv = np.cov(c, rowvar=False)
    rc = ps.risk_contributions(ps.risk_parity_weights(cv), cv)
    assert rc == pytest.approx(np.full(6, 1 / 6), abs=1e-3)
    assert ps.hrp_weights(cv)["w"].sum() == pytest.approx(1.0)


def test_kelly():
    assert ps.kelly_binary(0.6, 1.0) == pytest.approx(0.2)
    rng = np.random.default_rng(2)
    r = np.where(rng.uniform(size=200000) < 0.6, 0.1, -0.1)
    k = ps.kelly_from_returns(r)
    assert k["full"] == pytest.approx(0.2 / 0.1, rel=0.05)  # f*=(p-q)/b を収益率0.1で割る
    assert ps.kelly_from_returns(r, 0.5)["used"] == pytest.approx(k["full"] / 2)
    assert ps.kelly_from_returns(-np.abs(r))["full"] == 0.0
    f = ps.kelly_multi_gaussian([0.01, 0.02], np.diag([0.04, 0.04]))
    assert f == pytest.approx([0.25, 0.5])


def test_cvar():
    rng = np.random.default_rng(3)
    x = rng.normal(0, 1, 200000)
    c = ps.cvar(x, 0.05)
    assert c["cvar"] == pytest.approx(2.0627, abs=0.03)  # 正規のES = φ(1.645)/0.05
    r = np.column_stack([rng.normal(0.001, 0.01, 2000), rng.normal(0.001, 0.03, 2000)])
    o = ps.cvar_optimize(r, 0.05)
    assert o["w"].sum() == pytest.approx(1.0) and o["w"][0] > 0.8
    assert o["cvar"] == pytest.approx(ps.cvar(r @ o["w"], 0.05)["cvar"], abs=1e-3)


def test_win_rate_theory():
    rng = np.random.default_rng(4)
    x = rng.standard_t(3, 20000) * 5 + 1.0
    r = ps.daily_win_rate_theory(x)
    assert r["student_t"] == pytest.approx(r["empirical"], abs=0.01)
    assert r["empirical"] > r["normal"] + 0.02  # 裾が重いと正規近似は勝率を低く見積もる
    assert r["aic"]["student_t"] < r["aic"]["normal"]
    m = ps.fit_normal_mixture(np.r_[rng.normal(0, 1, 5000), rng.normal(5, 1, 5000)])
    assert sorted(np.round(m["means"])) == [0, 5]


def test_effective_n():
    assert ps.effective_n_corr(np.eye(5)) == pytest.approx(5.0)
    assert ps.effective_n_corr(np.ones((5, 5))) == pytest.approx(1.0)
    assert ps.effective_number_of_bets(np.ones(4) / 4, np.eye(4))["enb"] == pytest.approx(4.0)
    assert ps.effective_number_of_bets([1, 0, 0], np.eye(3))["enb"] == pytest.approx(1.0)
    # 日シャープ0.25の独立な流れは、勝率80%に約11本(要求の正本の値)
    n = ps.streams_needed_for_win_rate(0.25, 0.0, 0.8)["n"]
    assert n == pytest.approx(11.3, abs=0.2)
    assert ps.streams_needed_for_win_rate(0.25, 0.3, 0.8)["n"] == float("inf")
    assert ps.streams_needed_for_win_rate(0.25, 0.1, 0.8)["n"] > n
