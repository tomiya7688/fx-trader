"""GPUで学ぶ回帰(ridgeと勾配ブースティングの木)のテスト。"""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
sklearn_ensemble = pytest.importorskip("sklearn.ensemble")
sklearn_linear = pytest.importorskip("sklearn.linear_model")

from fx_trader.predict import gpu_models  # noqa: E402
from fx_trader.predict.gpu_models import BoostedTrees, ridge_predict  # noqa: E402
from fx_trader.predict.sequence import TorchMissing  # noqa: E402

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def data(n=20000, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 8)).astype(np.float32)
    y = (
        np.where(x[:, 0] > 0.3, 1.0, -0.5)
        + 0.5 * x[:, 1] * (x[:, 2] > 0)
        + 0.3 * x[:, 3]
        + rng.normal(0, 0.5, n)
    )
    return x, y


@pytest.mark.parametrize("device", DEVICES)
def test_ridge_matches_sklearn(device):
    x, y = data()
    expected = sklearn_linear.Ridge(alpha=10.0).fit(x[:15000], y[:15000]).predict(x[15000:])
    got = ridge_predict(x[:15000], y[:15000], x[15000:], alpha=10.0, device=device)
    assert np.allclose(got, expected, atol=1e-4)


@pytest.mark.parametrize("device", DEVICES)
def test_boosted_trees_are_as_good_as_sklearn(device):
    x, y = data()
    settings = {"learning_rate": 0.1, "l2": 1.0}
    reference = sklearn_ensemble.HistGradientBoostingRegressor(
        max_depth=3, learning_rate=0.1, max_iter=60, min_samples_leaf=200,
        l2_regularization=1.0, early_stopping=False, random_state=0,
    ).fit(x[:15000], y[:15000]).predict(x[15000:])  # fmt: skip
    model = BoostedTrees(trees=60, depth=3, min_leaf=200, device=device, **settings)
    got = model.fit(x[:15000], y[:15000]).predict(x[15000:])
    truth = y[15000:]
    assert np.corrcoef(got, reference)[0, 1] > 0.99
    assert np.mean((got - truth) ** 2) < 1.03 * np.mean((reference - truth) ** 2)


@pytest.mark.parametrize("device", DEVICES)
def test_boosted_trees_learn_from_missing_values(device):
    rng = np.random.default_rng(1)
    x = rng.normal(size=(6000, 3)).astype(np.float32)
    gone = rng.random(6000) < 0.3
    x[gone, 1] = np.nan
    y = np.where(gone, 2.0, 0.0)
    got = BoostedTrees(trees=40, learning_rate=0.2, min_leaf=50, device=device).fit(x, y).predict(x)
    assert got[gone].mean() > 1.9 and got[~gone].mean() < 0.1


def test_boosted_trees_keep_the_minimum_leaf_size():
    x, y = data(900)
    model = BoostedTrees(trees=5, min_leaf=500, device="cpu").fit(x, y)
    assert np.allclose(model.predict(x), y.mean(), atol=1e-5)


def test_boosted_trees_use_only_training_values_for_the_bins():
    x, y = data(5000)
    model = BoostedTrees(trees=10, min_leaf=100, device="cpu").fit(x[:4000], y[:4000])
    alone = model.predict(x[4000:4100])
    changed = x[4000:].copy()
    changed[100:] *= 100
    assert np.allclose(alone, model.predict(changed)[:100])


def test_predict_before_fit_is_an_error():
    with pytest.raises(RuntimeError):
        BoostedTrees(device="cpu").predict(np.zeros((2, 3), dtype=np.float32))


def without_torch(monkeypatch):
    def missing():
        raise TorchMissing("PyTorchがありません")

    monkeypatch.setattr(gpu_models, "require_torch", missing)


def test_the_default_device_is_the_gpu_when_there_is_one():
    x, y = data(2000)
    model = BoostedTrees(trees=3, min_leaf=50).fit(x, y)
    assert model.used == ("cuda" if torch.cuda.is_available() else "cpu")


def test_without_torch_the_cpu_library_is_used(monkeypatch):
    x, y = data(5000)
    without_torch(monkeypatch)
    model = BoostedTrees(trees=20, learning_rate=0.1, min_leaf=100).fit(x[:4000], y[:4000])
    assert model.used == "sklearn"
    assert np.corrcoef(model.predict(x[4000:]), y[4000:])[0, 1] > 0.5
    expected = sklearn_linear.Ridge(alpha=10.0).fit(x[:4000], y[:4000]).predict(x[4000:])
    assert np.allclose(ridge_predict(x[:4000], y[:4000], x[4000:]), expected)


def test_running_out_of_gpu_memory_falls_back_to_the_cpu(monkeypatch):
    x, y = data(3000)
    real = BoostedTrees._grow
    seen = []

    def grow(self, torch_module, values, target, where, at_once):
        seen.append((where, at_once))
        if where == "cuda":
            raise torch.cuda.OutOfMemoryError("test")
        return real(self, torch_module, values, target, where, at_once)

    monkeypatch.setattr(BoostedTrees, "_grow", grow)
    with pytest.warns(UserWarning, match="CPU"):
        model = BoostedTrees(trees=3, min_leaf=50, device="cuda").fit(x, y)
    assert model.used == "cpu"
    assert [where for where, _ in seen] == ["cuda", "cuda", "cpu"]
    assert seen[1][1] < seen[0][1]
    assert np.isfinite(model.predict(x)).all()


@pytest.mark.parametrize("device", DEVICES)
def test_fitting_twice_gives_exactly_the_same_trees(device):
    x, y = data(60000)
    first, second = (
        BoostedTrees(trees=40, learning_rate=0.1, min_leaf=100, device=device).fit(x, y).predict(x)
        for _ in range(2)
    )
    assert np.array_equal(first, second)


@pytest.mark.parametrize("unit", [1e-6, 1e6])
def test_boosted_trees_do_not_depend_on_the_unit_of_the_target(unit):
    x, y = data(8000)
    settings = {"trees": 20, "learning_rate": 0.1, "min_leaf": 100, "device": "cpu"}
    base = BoostedTrees(**settings).fit(x, y).predict(x)
    got = BoostedTrees(**settings).fit(x, y * unit).predict(x) / unit
    assert np.std(base) > 0.3
    assert np.allclose(got, base, atol=1e-4)


def test_a_constant_target_is_predicted_as_is():
    x, _ = data(3000)
    model = BoostedTrees(trees=3, min_leaf=50, device="cpu").fit(x, np.full(3000, 0.25))
    assert np.allclose(model.predict(x), 0.25)


@pytest.mark.parametrize("where", ["x", "y"])
def test_infinite_values_are_rejected(where):
    x, y = data(2000)
    (x if where == "x" else y)[7] = np.inf
    with pytest.raises(ValueError):
        BoostedTrees(trees=2, min_leaf=50, device="cpu").fit(x, y)
    with pytest.raises(ValueError):
        ridge_predict(x[:1000], y[:1000], x[:10], device="cpu")


def test_predict_rejects_infinite_values_and_other_widths():
    x, y = data(2000)
    model = BoostedTrees(trees=2, min_leaf=50, device="cpu").fit(x, y)
    bad = x[:5].copy()
    bad[0, 0] = -np.inf
    for rows in (bad, x[:5, :3]):
        with pytest.raises(ValueError):
            model.predict(rows)
