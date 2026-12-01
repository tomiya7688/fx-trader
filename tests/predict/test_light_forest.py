"""LightGBMで学ぶランダムフォレストのテスト。"""

import pickle
import warnings

import numpy as np
import pytest
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import roc_auc_score

pytest.importorskip("lightgbm")

from fx_trader.predict import models  # noqa: E402
from fx_trader.predict.light_forest import LightForestClassifier, LightForestRegressor  # noqa: E402

SETTINGS = {"n_estimators": 100, "max_depth": 10, "min_samples_leaf": 100, "n_jobs": 4}


def data(n=24000, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 12))
    change = np.sin(2 * x[:, 0]) + 0.5 * x[:, 1] * x[:, 2] + 0.3 * x[:, 3] + rng.normal(0, 0.8, n)
    return x, change


def test_the_classifier_is_as_good_as_sklearn():
    x, change = data()
    up = (change > 0).astype(int)
    train, test = slice(0, 20000), slice(20000, None)
    reference = RandomForestClassifier(**SETTINGS, random_state=0).fit(x[train], up[train])
    model = LightForestClassifier(**SETTINGS, random_state=0).fit(x[train], up[train])
    expected = roc_auc_score(up[test], reference.predict_proba(x[test])[:, 1])
    chance = model.predict_proba(x[test])
    assert model.classes_.tolist() == [0, 1] and np.allclose(chance.sum(axis=1), 1.0)
    assert roc_auc_score(up[test], chance[:, 1]) > expected - 0.01


@pytest.mark.parametrize("strength, allowed", [(0.05, 1.005), (1.0, 1.1)])
def test_the_regressor_stays_close_to_sklearn(strength, allowed):
    # 値動きの学習は信号がとても弱い。信号が強いと、この版は誤差が大きくなる(上限1割で見張る)
    x, change = data()
    noise = np.random.default_rng(1).normal(0, 1.0, len(x))
    change = strength * change + (1 - strength) * noise
    train, test = slice(0, 20000), slice(20000, None)
    reference = RandomForestRegressor(**SETTINGS, max_features=1 / 3, random_state=0)
    reference.fit(x[train], change[train])
    model = LightForestRegressor(**SETTINGS, max_features=1 / 3, random_state=0)
    model.fit(x[train], change[train])
    truth = change[test]
    error = np.mean((model.predict(x[test]) - truth) ** 2)
    assert error < allowed * np.mean((reference.predict(x[test]) - truth) ** 2)


def test_predicting_gives_no_warnings_and_survives_saving():
    x, change = data(4000)
    model = LightForestClassifier(n_estimators=10, min_samples_leaf=50).fit(x, change > 0)
    # 自分で作った模型の往復だけに使う。外部のデータは読み込まない
    restored = pickle.loads(pickle.dumps(model))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        first = model.predict_proba(x[:5])
        assert np.array_equal(restored.predict_proba(x[:5]), first)


def test_the_same_seed_gives_the_same_forest():
    x, change = data(6000)
    first, second = (
        LightForestRegressor(n_estimators=20, random_state=5).fit(x, change).predict(x)
        for _ in range(2)
    )
    assert np.array_equal(first, second)


def test_the_number_of_threads_can_be_lowered_after_fitting():
    x, change = data(4000)
    model = LightForestRegressor(n_estimators=10).fit(x, change)
    before = model.predict(x[:50])
    model.set_params(n_jobs=1)
    assert np.array_equal(model.predict(x[:50]), before)


def test_without_any_split_the_forest_answers_with_the_average():
    x = np.ones((1000, 3))
    y = 2.0 + np.random.default_rng(3).uniform(size=1000)
    up = (np.arange(1000) % 4 == 0).astype(int)
    value = LightForestRegressor(n_estimators=20).fit(x, y).predict(x[:3])
    chance = LightForestClassifier(n_estimators=20).fit(x, up).predict_proba(x[:3])
    assert np.allclose(value, y.mean(), atol=0.02)
    assert np.allclose(chance[:, 1], 0.25, atol=0.02)


@pytest.mark.parametrize("setting, light", [("", True), ("lightgbm", True), ("sklearn", False)])
def test_the_app_chooses_the_forest(monkeypatch, setting, light):
    monkeypatch.setenv("FX_TRADER_FOREST", setting)
    classifier = models._classifier("random_forest", 0, 1000)
    regressor = models._regressor("random_forest", 0, 1000)
    assert isinstance(classifier, LightForestClassifier) is light
    assert isinstance(regressor, LightForestRegressor) is light
    # ExtraTreesは切り替えない
    assert type(models._classifier("extra_trees", 0, 1000)).__name__ == "ExtraTreesClassifier"


def test_without_lightgbm_the_default_is_sklearn(monkeypatch):
    monkeypatch.delenv("FX_TRADER_FOREST", raising=False)
    monkeypatch.setattr(models, "find_spec", lambda name: None)
    assert type(models._classifier("random_forest", 0, 1000)).__name__ == "RandomForestClassifier"
    assert type(models._regressor("random_forest", 0, 1000)).__name__ == "RandomForestRegressor"


def test_an_unknown_forest_setting_is_an_error(monkeypatch):
    monkeypatch.setenv("FX_TRADER_FOREST", "xgboost")
    with pytest.raises(ValueError):
        models._classifier("random_forest", 0, 1000)


@pytest.mark.parametrize("model_class", [LightForestRegressor, LightForestClassifier])
def test_rows_with_more_weight_decide_the_answer(model_class):
    x = np.ones((2000, 3))
    y = np.arange(2000) < 1000
    weight = np.where(y, 9.0, 1.0)
    model = model_class(n_estimators=20).fit(x, y.astype(int), sample_weight=weight)
    if model_class is LightForestRegressor:
        answer = model.predict(x[:1])[0]
    else:
        answer = model.predict_proba(x[:1])[0, 1]
    assert answer == pytest.approx(0.9, abs=0.02)


def test_the_app_can_weight_the_rows_of_the_forest(monkeypatch):
    monkeypatch.setenv("FX_TRADER_FOREST", "lightgbm")
    x, change = data(2000)
    weight = np.linspace(0.1, 1.0, len(x))
    direction = models.DirectionModel("random_forest")
    direction.fit(x, np.sign(change), x, np.sign(change), weight, weight)
    move = models.MoveModel("random_forest")
    move.fit(x, change, weight)
    assert np.isfinite(direction.probability_up(x[:3])).all()
