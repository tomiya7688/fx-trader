"""GPUの経路のテスト。CUDAがない環境では飛ばす。

ほかのテストはGPUを隠してCPUで走るので、この場所だけを指定して実行する:
    python -m pytest tests/gpu
"""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
sklearn_ensemble = pytest.importorskip("sklearn.ensemble")
sklearn_linear = pytest.importorskip("sklearn.linear_model")

from fx_trader.discovery.screening import monthly_rank_ic, monthly_rank_ic_many  # noqa: E402
from fx_trader.predict.gpu_models import BoostedTrees, ridge_predict  # noqa: E402

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDAがありません")


def data(n=60000, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 12)).astype(np.float32)
    x[rng.random(x.shape) < 0.02] = np.nan
    y = (
        np.where(x[:, 0] > 0.3, 1.0, -0.5)
        + 0.5 * np.nan_to_num(x[:, 1]) * (x[:, 2] > 0)
        + 0.05 * np.nan_to_num(x[:, 3])
        + rng.normal(0, 1.0, n)
    )
    return x, y.astype(np.float32)


def test_fitting_twice_on_the_gpu_gives_exactly_the_same_predictions():
    x, y = data()
    found = [BoostedTrees(trees=60, learning_rate=0.05, min_leaf=100).fit(x, y) for _ in range(3)]
    assert [m.used for m in found] == ["cuda"] * 3
    first = found[0].predict(x)
    for model in found[1:]:
        assert np.array_equal(first, model.predict(x))


def test_gpu_trees_agree_with_the_cpu_trees_and_sklearn():
    x, y = data()
    gpu = BoostedTrees(trees=60, learning_rate=0.1, min_leaf=200).fit(x[:50000], y[:50000])
    cpu = BoostedTrees(trees=60, learning_rate=0.1, min_leaf=200, device="cpu")
    cpu.fit(x[:50000], y[:50000])
    assert np.array_equal(gpu.predict(x[50000:]), cpu.predict(x[50000:]))
    reference = sklearn_ensemble.HistGradientBoostingRegressor(
        max_depth=3, learning_rate=0.1, max_iter=60, min_samples_leaf=200,
        l2_regularization=1.0, early_stopping=False, random_state=0,
    ).fit(x[:50000], y[:50000]).predict(x[50000:])  # fmt: skip
    assert np.corrcoef(gpu.predict(x[50000:]), reference)[0, 1] > 0.99


def test_gpu_ridge_matches_sklearn():
    x, y = data()
    x = np.nan_to_num(x)
    expected = sklearn_linear.Ridge(alpha=10.0).fit(x[:50000], y[:50000]).predict(x[50000:])
    got = ridge_predict(x[:50000], y[:50000], x[50000:], alpha=10.0, device="cuda")
    assert np.allclose(got, expected, atol=1e-4)


def test_gpu_ranking_matches_one_by_one():
    rng = np.random.default_rng(0)
    month = np.repeat(np.arange(24), 700)
    x = np.round(rng.normal(size=(40, len(month))), 1)
    y = np.round(0.1 * x + rng.normal(size=x.shape), 1)
    x[rng.random(x.shape) < 0.05] = np.nan
    _, ic = monthly_rank_ic_many(x, y, month, device="cuda")
    for row in (0, 17, 39):
        assert np.allclose(ic[row], monthly_rank_ic(x[row], y[row], month)[1], atol=1e-5)
