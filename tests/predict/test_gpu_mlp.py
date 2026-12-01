"""GPUで学ぶ小さなニューラルネットのテスト。テストはCPUで走り、同じ学習の手順を確かめる。"""

import pickle

import numpy as np
import pytest
from sklearn.compose import TransformedTargetRegressor
from sklearn.metrics import roc_auc_score
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

torch = pytest.importorskip("torch")

from fx_trader.predict import gpu_mlp, models  # noqa: E402
from fx_trader.predict.gpu_mlp import GpuMLPClassifier, GpuMLPRegressor  # noqa: E402

SETTINGS = {"hidden_layer_sizes": (32, 16), "alpha": 1e-3, "max_iter": 50}


def data(n=24000, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 10))
    change = np.sin(2 * x[:, 0]) + 0.5 * x[:, 1] * x[:, 2] + 0.3 * x[:, 3] + rng.normal(0, 0.8, n)
    return x, change


def test_the_classifier_is_as_good_as_sklearn():
    x, change = data()
    up = np.where(change > 0, 1, 0)
    train, test = slice(0, 20000), slice(20000, None)
    reference = MLPClassifier(**SETTINGS, batch_size=512, random_state=0).fit(x[train], up[train])
    model = GpuMLPClassifier(**SETTINGS, random_state=0, device="cpu").fit(x[train], up[train])
    chance = model.predict_proba(x[test])
    assert chance.shape == (4000, 2) and np.allclose(chance.sum(axis=1), 1.0)
    assert model.classes_.tolist() == [0, 1]
    expected = roc_auc_score(up[test], reference.predict_proba(x[test])[:, 1])
    assert roc_auc_score(up[test], chance[:, 1]) > expected - 0.01


def test_the_regressor_is_as_good_as_sklearn():
    x, change = data()
    train, test = slice(0, 20000), slice(20000, None)
    reference = MLPRegressor(**SETTINGS, batch_size=512, random_state=0).fit(
        x[train], change[train]
    )
    model = GpuMLPRegressor(**SETTINGS, random_state=0, device="cpu").fit(x[train], change[train])
    truth = change[test]
    error = np.mean((model.predict(x[test]) - truth) ** 2)
    assert error < 1.03 * np.mean((reference.predict(x[test]) - truth) ** 2)


def test_it_works_inside_the_pipelines_of_the_app():
    x, change = data(4000)
    wrapped = TransformedTargetRegressor(
        regressor=make_pipeline(StandardScaler(), GpuMLPRegressor(max_iter=5, device="cpu")),
        transformer=StandardScaler(),
    ).fit(x, 1000 * change + 5)
    assert np.corrcoef(wrapped.predict(x), change)[0, 1] > 0.5
    chances = make_pipeline(StandardScaler(), GpuMLPClassifier(max_iter=5, device="cpu"))
    assert chances.fit(x, change > 0).predict_proba(x).shape == (4000, 2)


def test_a_saved_model_predicts_without_torch(monkeypatch):
    x, change = data(4000)
    model = GpuMLPClassifier(max_iter=3, device="cpu").fit(x, change > 0)
    # 自分で作った模型の往復だけに使う。外部のデータは読み込まない
    restored = pickle.loads(pickle.dumps(model))

    def missing():
        raise AssertionError("予測でPyTorchを読み込みました")

    monkeypatch.setattr(gpu_mlp, "require_torch", missing)
    assert np.array_equal(restored.predict_proba(x), model.predict_proba(x))


def test_the_same_seed_gives_the_same_model():
    x, change = data(4000)
    first, second = (
        GpuMLPRegressor(max_iter=3, random_state=3, device="cpu").fit(x, change).predict(x)
        for _ in range(2)
    )
    assert np.array_equal(first, second)


def test_values_that_cannot_be_used_are_rejected():
    x, change = data(1000)
    x[3, 0] = np.nan
    with pytest.raises(ValueError):
        GpuMLPRegressor(max_iter=1, device="cpu").fit(x, change)
    with pytest.raises(ValueError):
        GpuMLPClassifier(max_iter=1, device="cpu").fit(np.nan_to_num(x), np.zeros(1000))


@pytest.mark.parametrize("device, expected", [("cuda", GpuMLPClassifier), (None, MLPClassifier)])
def test_the_app_uses_the_gpu_network_only_when_there_is_a_gpu(monkeypatch, device, expected):
    monkeypatch.setattr(models, "production_device", lambda: device)
    assert isinstance(models._classifier("mlp", 0, 1000)[-1], expected)
    network = models._regressor("mlp", 0, 1000).regressor[-1]
    assert type(network).__name__ == expected.__name__.replace("Classifier", "Regressor")


@pytest.mark.parametrize("setting, expected", [("cpu", None), ("auto", None), ("", None)])
def test_hidden_gpu_or_forced_cpu_keeps_the_library_models(monkeypatch, setting, expected):
    monkeypatch.setenv("FX_TRADER_DEVICE", setting)
    assert gpu_mlp.production_device() is expected


def test_an_unknown_device_setting_is_an_error(monkeypatch):
    monkeypatch.setenv("FX_TRADER_DEVICE", "gpu2")
    with pytest.raises(ValueError):
        gpu_mlp.production_device()


@pytest.mark.parametrize("profile, alpha", [("default", 1e-3), ("regularized", 1e-1)])
def test_the_profile_reaches_the_gpu_network(monkeypatch, profile, alpha):
    monkeypatch.setattr(models, "production_device", lambda: "cuda")
    classifier = models._classifier("mlp", 0, 1000, profile).steps[-1][1]
    regressor = models._regressor("mlp", 0, 1000, profile).regressor.steps[-1][1]
    assert isinstance(classifier, GpuMLPClassifier) and isinstance(regressor, GpuMLPRegressor)
    assert classifier.alpha == regressor.alpha == alpha


def test_rows_with_more_weight_decide_the_network():
    x = np.zeros((4000, 3), dtype=np.float32)
    y = (np.arange(4000) < 2000).astype(int)
    weight = np.where(y == 1, 9.0, 1.0)
    model = GpuMLPClassifier(max_iter=30, device="cpu").fit(x, y, sample_weight=weight)
    assert model.predict_proba(x[:1])[0, 1] == pytest.approx(0.9, abs=0.05)
    regressor = GpuMLPRegressor(max_iter=30, device="cpu")
    regressor.fit(x, y.astype(np.float32), sample_weight=weight)
    assert regressor.predict(x[:1])[0] == pytest.approx(0.9, abs=0.05)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_the_app_can_weight_the_rows_of_the_network(monkeypatch, device):
    monkeypatch.setattr(models, "production_device", lambda: device)
    if device == "cuda":
        # GPUの版を、テストではCPUで動かす
        for name in ("GpuMLPClassifier", "GpuMLPRegressor"):
            made = getattr(gpu_mlp, name)
            monkeypatch.setattr(models, name, lambda made=made, **kw: made(**kw, device="cpu"))
    rng = np.random.default_rng(0)
    x = rng.normal(size=(1500, 4)).astype(np.float32)
    change = x[:, 0] + rng.normal(size=len(x))
    weight = np.linspace(0.1, 1.0, len(x))
    direction = models.DirectionModel("mlp")
    direction.fit(x, np.sign(change), x, np.sign(change), weight, weight)
    move = models.MoveModel("mlp")
    move.fit(x, change, weight)
    assert np.isfinite(direction.probability_up(x[:3])).all()
