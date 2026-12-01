# ruff: noqa: E501
import numpy as np
import pytest

from fx_trader.analysis import timeseries as ts


def ar1(n, phi, seed=0):
    rng = np.random.default_rng(seed)
    e = rng.normal(size=n)
    x = np.zeros(n)
    for i in range(1, n):
        x[i] = phi * x[i - 1] + e[i]
    return x


def test_hurst_and_dfa():
    rng = np.random.default_rng(0)
    w = rng.normal(size=8000)
    assert ts.hurst_rs(w) == pytest.approx(0.55, abs=0.08)
    assert ts.hurst_dfa(w) == pytest.approx(0.5, abs=0.07)
    assert ts.hurst_dfa(np.cumsum(w)) == pytest.approx(1.5, abs=0.1)  # ランダムウォークそのもの
    assert ts.hurst_dfa(ar1(8000, 0.8)) > 0.6


def test_variance_ratio_and_ljung():
    rng = np.random.default_rng(1)
    r = rng.normal(size=4000)
    v = ts.variance_ratio(r, 5)
    assert v["vr"] == pytest.approx(1.0, abs=0.1) and v["p"] > 0.01
    x = ar1(4000, 0.3)
    assert ts.variance_ratio(x, 5)["vr"] > 1.4
    assert ts.ljung_box(r, 10)["p"] > 0.01
    assert ts.ljung_box(x, 10)["p"] < 1e-10


def test_stationarity_and_cointegration():
    rng = np.random.default_rng(2)
    rw = np.cumsum(rng.normal(size=1500))
    assert ts.adf_test(rw)["p"] > 0.05
    assert ts.adf_test(ar1(1500, 0.5))["p"] < 0.01
    assert ts.kpss_test(ar1(1500, 0.3))["p"] > 0.05
    assert ts.kpss_test(rw)["stat"] > 0.5
    x = np.cumsum(rng.normal(size=1500))
    y = 2.0 * x + ar1(1500, 0.5, 7)
    eg = ts.engle_granger(y, x)
    assert eg["p"] < 0.01 and eg["beta"] == pytest.approx(2.0, abs=0.1)
    assert eg["half_life"] == pytest.approx(1.0, abs=1.0)
    assert ts.johansen_trace(np.column_stack([y, x]))["rank"] == 1
    assert ts.johansen_trace(np.column_stack([rw, x]))["rank"] == 0


def test_garch_and_har():
    rng = np.random.default_rng(3)
    n = 3000
    h, r = np.zeros(n), np.zeros(n)
    h[0] = 1.0
    for i in range(1, n):
        h[i] = 0.1 + 0.1 * r[i - 1] ** 2 + 0.85 * h[i - 1]
        r[i] = math_sqrt(h[i]) * rng.normal()
    f = ts.garch_fit(r, "GARCH", "normal")
    assert f["persistence"] == pytest.approx(0.95, abs=0.04)
    assert ts.garch_fit(r, "EGARCH", "t")["persistence"] < 1.0
    assert ts.garch_fit(r, "GJR", "t")["persistence"] < 1.0
    # HAR: 真の係数を合成で戻せるか
    e = rng.normal(0, 0.1, 6000)
    rv = np.full(6000, 1.0)
    for i in range(22, 6000):
        rv[i] = (
            0.1 + 0.3 * rv[i - 1] + 0.3 * rv[i - 5 : i].mean() + 0.3 * rv[i - 22 : i].mean() + e[i]
        )
    out = ts.har_rv(rv)
    assert out["r2"] > 0.3 and out["coef"][1:].sum() == pytest.approx(0.9, abs=0.1)


def math_sqrt(v):
    return float(np.sqrt(v))


def test_hawkes_recovers_branching():
    rng = np.random.default_rng(4)
    mu, alpha, beta, t_end = 0.5, 0.5, 2.0, 4000.0
    # Ogata の薄め法でシミュレーション
    ev, t, a = [], 0.0, 0.0
    lam_prev = mu
    while t < t_end:
        lam_bar = mu + alpha * beta * a
        w = rng.exponential(1 / lam_bar)
        t_new = t + w
        a_dec = a * np.exp(-beta * w)
        if rng.uniform() * lam_bar <= mu + alpha * beta * a_dec:
            ev.append(t_new)
            a = a_dec + 1.0
        else:
            a = a_dec
        t = t_new
    ev = np.array([e for e in ev if e < t_end])
    r = ts.hawkes_fit(ev, t_end)
    assert r["alpha"] == pytest.approx(0.5, abs=0.08)
    assert r["mu"] == pytest.approx(0.5, abs=0.1)
    assert r["beta"] == pytest.approx(2.0, rel=0.3)
    assert lam_prev == mu


def test_hmm_recovers_regimes():
    rng = np.random.default_rng(5)
    state = np.zeros(3000, dtype=int)
    for i in range(1, 3000):
        stay = 0.97 if state[i - 1] == 0 else 0.9
        state[i] = state[i - 1] if rng.uniform() < stay else 1 - state[i - 1]
    x = rng.normal(0, np.where(state == 0, 1.0, 3.0))
    h = ts.gaussian_hmm(x, 2, n_init=3)
    assert h["vars"][0] == pytest.approx(1.0, rel=0.2) and h["vars"][1] == pytest.approx(
        9.0, rel=0.25
    )
    assert (h["viterbi"] == state).mean() > 0.9
    assert h["trans"][0, 0] == pytest.approx(0.97, abs=0.02)
    assert ts.gaussian_hmm(x, 1, n_init=1)["bic"] > h["bic"]
    ms = ts.markov_switching(x, 2)
    assert ms["smoothed"].shape[0] == 3000


# {
#   "責務": {"optimal_partition": "枝刈りをせず全部の区切りを調べて、最適な変化点を返す"},
#   "処理": ["終わりの位置ごとに、全部の始まりの二乗誤差と罰の和の最小を選び、後ろからたどる"],
#   "引数": {"x": "系列", "penalty": "区間ごとの罰", "min_size": "区間の最短の長さ"},
#   "戻り値": {"cps": "変化点の位置"}
# }
def optimal_partition(x, penalty, min_size):
    c1, c2 = np.r_[0.0, np.cumsum(x)], np.r_[0.0, np.cumsum(x**2)]
    best = np.full(len(x) + 1, np.inf)
    best[0] = -penalty
    last = np.zeros(len(x) + 1, dtype=int)
    for t in range(min_size, len(x) + 1):
        s = np.arange(t - min_size + 1)
        cost = c2[t] - c2[s] - (c1[t] - c1[s]) ** 2 / (t - s)
        value = best[s] + cost + penalty
        j = int(value.argmin())
        best[t], last[t] = value[j], s[j]
    cps, t = [], len(x)
    while t > 0:
        t = int(last[t])
        if t > 0:
            cps.append(t)
    return cps[::-1]


def test_change_points_match_exhaustive_search():
    rng = np.random.default_rng(6)
    x = np.r_[rng.normal(0, 1, 300), rng.normal(3, 1, 300), rng.normal(-1, 1, 400)]
    cps = ts.pelt(x)
    assert len(cps) == 2 and abs(cps[0] - 300) <= 5 and abs(cps[1] - 600) <= 5
    sig = np.median(np.abs(np.diff(x))) / 0.6745 / np.sqrt(2)
    assert cps == optimal_partition(x, 2 * sig**2 * np.log(len(x)), 2)
    bp = ts.bai_perron_mean(x, 4, 30)
    assert bp["n_breaks"] == 2 and abs(bp["breaks"][0] - 300) <= 5
    assert ts.ols_cusum(x)["p"] < 0.001
    assert ts.ols_cusum(rng.normal(size=1000))["p"] > 0.01


def test_kalman_and_spectral():
    rng = np.random.default_rng(7)
    level = np.cumsum(rng.normal(0, 0.3, 1500))
    y = level + rng.normal(0, 1.0, 1500)
    k = ts.kalman_local_level(y)
    assert k["sigma_obs2"] == pytest.approx(1.0, rel=0.3)
    assert k["sigma_level2"] == pytest.approx(0.09, rel=0.5)
    t = np.arange(1024)
    s = np.sin(2 * np.pi * t / 16) + rng.normal(0, 1, 1024)
    p = ts.periodogram_peak(s)
    assert p["peak_period"] == pytest.approx(16, rel=0.05) and p["p"] < 1e-6
    assert ts.periodogram_peak(rng.normal(size=1024))["p"] > 0.01
    wv = ts.haar_wavelet_variance(rng.normal(size=4096), 6)
    assert np.allclose(wv["variance"], 1.0, atol=0.25)
    wv2 = ts.haar_wavelet_variance(ar1(4096, 0.9), 6)
    assert wv2["variance"][-1] > wv2["variance"][0] * 0.3


def test_pca_ica_strength():
    rng = np.random.default_rng(8)
    cur = ["USD", "EUR", "JPY", "GBP"]
    s = rng.normal(size=(2000, 4))
    s -= s.mean(1, keepdims=True)
    pairs = [
        ("USD", "JPY"),
        ("EUR", "JPY"),
        ("GBP", "JPY"),
        ("EUR", "USD"),
        ("GBP", "USD"),
        ("GBP", "EUR"),
    ]
    r = np.column_stack([s[:, cur.index(b)] - s[:, cur.index(q)] for b, q in pairs])
    out = ts.currency_strength(r, pairs, cur)
    assert out["fit_r2"] > 0.999
    assert np.corrcoef(out["strength"][:, 2], s[:, 2])[0, 1] > 0.999
    pc = ts.pca_analysis(r)
    assert pc["explained"].sum() == pytest.approx(1.0)
    src = np.column_stack([rng.laplace(size=3000), rng.uniform(-1, 1, 3000)])
    mix = src @ np.array([[1.0, 0.5], [0.4, 1.0]])
    ic = ts.ica_components(mix, 2)
    c = np.abs(np.corrcoef(ic["sources"].T, src.T)[:2, 2:])
    assert c.max(1).min() > 0.95


def test_granger_te_mi():
    from statsmodels.tsa.stattools import grangercausalitytests

    rng = np.random.default_rng(9)
    x = rng.normal(size=1500)
    y = np.zeros(1500)
    for i in range(1, 1500):
        y[i] = 0.5 * x[i - 1] + 0.2 * y[i - 1] + rng.normal()
    g = ts.granger_causality(y, x, 2)
    ref = grangercausalitytests(np.column_stack([y, x]), 2)[2][0]["ssr_ftest"]
    assert g["f"] == pytest.approx(ref[0], rel=1e-6) and g["p"] == pytest.approx(ref[1], rel=1e-4)
    assert ts.granger_causality(x, y, 2)["p"] > 0.01
    a = ts.transfer_entropy(x, y, 3, 100)
    b = ts.transfer_entropy(y, x, 3, 100)
    assert a["p"] < 0.02 and a["te"] > 5 * b["te"]
    z = rng.multivariate_normal([0, 0], [[1, 0.8], [0.8, 1]], 3000)
    true_mi = -0.5 * np.log(1 - 0.64)
    assert ts.mutual_information(z[:, 0], z[:, 1]) == pytest.approx(true_mi, abs=0.05)
    assert ts.mutual_information(z[:, 0], z[:, 1], "hist") == pytest.approx(true_mi, abs=0.08)
    assert abs(ts.mutual_information(z[:, 0], rng.normal(size=3000))) < 0.03
