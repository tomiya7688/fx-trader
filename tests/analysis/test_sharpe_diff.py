"""シャープ差の検定(analysis/inference_overfit.sharpe_diff_test)のテスト。"""

import numpy as np

from fx_trader.analysis import inference_overfit as io


def test_identical_series_have_zero_difference_and_p_near_half():
    rng = np.random.default_rng(0)
    x = rng.normal(1, 10, 800)
    r = io.sharpe_diff_test(x, x.copy(), b=300)
    assert r["diff"] == 0.0
    assert r["p_one_sided"] > 0.4


def test_clearly_better_series_is_significant():
    rng = np.random.default_rng(1)
    noise = rng.normal(0, 10, 1500)
    a = noise + 3.0  # 同じ雑音に平均だけ高い
    b = noise.copy()
    r = io.sharpe_diff_test(a, b, b=500)
    assert r["diff"] > 0
    assert r["p_one_sided"] < 0.05
    assert r["ci"][0] > 0


def test_size_is_roughly_calibrated_for_equal_series():
    # 同じ分布の独立な2系列で、片側5%水準の棄却率が極端に高くならない(過大な有意を出さない)
    rng = np.random.default_rng(2)
    rej = 0
    reps = 40
    for k in range(reps):
        a = rng.normal(1, 10, 500)
        b = rng.normal(1, 10, 500)
        rej += io.sharpe_diff_test(a, b, b=200, seed=k)["p_one_sided"] < 0.05
    assert rej / reps < 0.2


def test_family_adjusted_p_is_at_least_raw_and_finds_the_good_column():
    rng = np.random.default_rng(3)
    noise = rng.normal(0, 10, 1200)
    x = np.column_stack([noise + 3.0, rng.normal(0, 10, 1200), -noise])
    r = io.sharpe_diff_family(x, noise, b=400)
    assert np.all(r["p_adj"] >= r["p_raw"] - 1e-12)
    assert r["p_adj"][0] < 0.05
    assert r["p_adj"][2] > 0.5


def test_invalid_inputs_are_rejected():
    import pytest

    ok = np.random.default_rng(4).normal(0, 1, 50)
    with pytest.raises(ValueError):
        io.sharpe_diff_test(ok, ok[:40])  # 長さ不一致
    bad = ok.copy()
    bad[3] = np.nan
    with pytest.raises(ValueError):
        io.sharpe_diff_test(bad, ok)  # 非有限
    with pytest.raises(ValueError):
        io.sharpe_diff_family(ok[:1], ok[:1])  # 長さ1
    with pytest.raises(ValueError):
        io.sharpe_diff_family(np.zeros((50, 2)), ok, b=0)  # 回数不正
