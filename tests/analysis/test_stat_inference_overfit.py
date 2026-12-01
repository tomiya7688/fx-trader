# ruff: noqa: E501
import numpy as np
import pytest
from scipy import stats

from fx_trader.analysis import inference_overfit as io


def test_expected_max_sharpe_known_value():
    # 論文の式: N=100, V=1 で約2.53
    assert io.expected_max_sharpe(100, 1.0) == pytest.approx(2.528, abs=0.01)
    assert io.expected_max_sharpe(1, 1.0) == 0.0


def test_psr_dsr_basic():
    assert io.psr(0.1, 0.1, 500) == pytest.approx(0.5)
    assert io.psr(0.2, 0.0, 500) > 0.99
    # 試行が増えるほどDSRは下がる
    a = io.dsr(0.15, 10, 0.01, 500)
    b = io.dsr(0.15, 1000, 0.01, 500)
    assert a > b


def test_psr_is_uniform_under_null():
    rng = np.random.default_rng(1)
    ps = [io.psr_from_returns(rng.normal(0, 1, 250)) for _ in range(600)]
    assert np.mean(ps) == pytest.approx(0.5, abs=0.05)


def test_min_trl():
    # 正規でSR=0.1(日)・5%片側なら 1+1.005*(1.645/0.1)^2 約 273
    assert io.min_track_record_length(0.1) == pytest.approx(273.8, abs=1.0)
    assert io.min_track_record_length(-0.1) == float("inf")


def test_cscv_pbo_noise_vs_signal():
    rng = np.random.default_rng(2)
    noise = rng.normal(0, 1, (640, 30))
    assert 0.3 < io.cscv_pbo(noise, 8)["pbo"] < 0.7
    sig = noise.copy()
    sig[:, 0] += 0.3  # 本物の優位がある試行
    assert io.cscv_pbo(sig, 8)["pbo"] < 0.1


def test_multiple_testing_vs_statsmodels():
    from statsmodels.stats.multitest import multipletests

    rng = np.random.default_rng(3)
    p = np.r_[rng.uniform(0, 0.01, 8), rng.uniform(0, 1, 40)]
    for fn, name in [(io.benjamini_hochberg, "fdr_bh"), (io.benjamini_yekutieli, "fdr_by"),
                     (io.holm, "holm"), (io.bonferroni, "bonferroni")]:  # fmt: skip
        ref = multipletests(p, 0.05, method=name)
        out = fn(p)
        assert np.array_equal(out["reject"], ref[0])
        assert np.allclose(out["adj_p"], ref[1])


def test_reality_check_spa_rw():
    rng = np.random.default_rng(4)
    d = rng.normal(0, 1, (500, 20))
    assert io.whites_reality_check(d, 500)["p"] > 0.05
    assert io.hansen_spa(d, 500)["p_consistent"] > 0.05
    assert io.romano_wolf(d, 500)["adj_p"].min() > 0.05
    d[:, 3] += 0.35
    assert io.whites_reality_check(d, 500)["p"] < 0.01
    assert io.hansen_spa(d, 500)["p_consistent"] < 0.01
    rw = io.romano_wolf(d, 500)["adj_p"]
    assert rw[3] < 0.05 and np.delete(rw, 3).min() > 0.05


def test_hac_and_bootstrap():
    rng = np.random.default_rng(5)
    e = rng.normal(size=3000)
    x = np.zeros(3000)
    for i in range(1, 3000):
        x[i] = 0.7 * x[i - 1] + e[i]
    # AR(1)の長期分散は 1/(1-0.7)^2 = 11.1
    assert io.newey_west_variance(x, 40) == pytest.approx(11.1, rel=0.25)
    ci = io.stationary_bootstrap_ci(x, mean_block=30, b=500)
    assert ci["ci"][0] < 0 < ci["ci"][1]
    assert io.hac_tstat(rng.normal(0.5, 1, 400))["t"] > 5


def test_hlz_haircut():
    p = np.array([0.001] + [0.5] * 19)
    r = io.hlz_haircut(p, 0, 1.0, "bonferroni")
    assert r["adj_p"] == pytest.approx(0.02)
    assert 0 < r["haircut"] < 1
    assert stats.norm.isf(0.01) == pytest.approx(r["adj_t"])
    with pytest.raises(ValueError):
        io.hlz_haircut(p, 0, 1.0, "x")


def test_cpcv_and_purge():
    assert io.cpcv_n_paths(6, 2) == 5
    n = 120
    end = np.minimum(np.arange(n) + 5, n - 1)
    splits = list(io.combinatorial_purged_cv(n, 6, 2, end, embargo=3))
    assert len(splits) == 15
    for tr, te, _ in splits:
        assert not set(tr) & set(te)
        # 学習の行のラベル終了は、検証の行の手前
        for i in tr:
            assert not any(i <= j <= end[i] for j in te)
    folds = list(io.purged_kfold(n, 4, end, 2))
    assert len(folds) == 4 and 20 not in folds[0][0]
