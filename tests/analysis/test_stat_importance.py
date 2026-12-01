# ruff: noqa: E501
import numpy as np
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from fx_trader.analysis import importance as imp


def make_data(n=1500, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 6))
    x[:, 5] = x[:, 0] + 0.1 * rng.normal(size=n)  # 特徴0とほぼ同じ
    logit = 2.0 * x[:, 0] + 1.5 * x[:, 1] * (x[:, 2] > 0)
    y = (rng.uniform(size=n) < 1 / (1 + np.exp(-logit))).astype(int)
    return x, y


def test_permutation_mdi_mda_sfi():
    x, y = make_data()
    rf = RandomForestClassifier(100, min_samples_leaf=5, random_state=0).fit(x[:1000], y[:1000])
    pi = imp.permutation_importance(rf, x[1000:], y[1000:])
    assert pi["mean"][0] > 5 * max(abs(pi["mean"][3]), abs(pi["mean"][4]), 1e-4)
    mdi = imp.mdi_importance(x, y, 100)
    assert mdi["mean"].sum() == pytest.approx(1.0, abs=1e-6)
    assert mdi["mean"][[0, 5]].sum() > mdi["mean"][[3, 4]].sum() * 2
    mk = lambda: RandomForestClassifier(60, min_samples_leaf=5, random_state=0)  # noqa: E731
    groups = imp.cluster_features(x, 0.3)
    assert [0, 5] in [sorted(g) for g in groups]
    mda = imp.mda_importance(x, y, mk, 4, groups=groups)
    best = max(range(len(groups)), key=lambda i: mda["mean"][i])
    assert 0 in groups[best]
    sfi = imp.sfi_importance(x, y, lambda: LogisticRegression(), 4)
    assert sfi["mean"][0] > sfi["mean"][3] and sfi["mean"][5] > sfi["mean"][4]


def test_shapley_linear_exact():
    rng = np.random.default_rng(1)
    w = np.array([2.0, -1.0, 0.5, 0.0])
    bg = rng.normal(size=(500, 4))
    row = np.array([1.0, 2.0, -1.0, 3.0])
    phi = imp.shapley_values(lambda z: z @ w, row, bg, 300)
    expect = w * (row - bg.mean(0))
    assert phi == pytest.approx(expect, abs=0.25)
    # 効率性: 合計 = f(x) - E f(背景)
    assert phi.sum() == pytest.approx(row @ w - (bg @ w).mean(), abs=0.15)
    assert imp.mean_abs_shap(lambda z: z @ w, bg[:5], bg, 20)[3] < 0.5


def test_boruta():
    x, y = make_data(1200)
    r = imp.boruta_selection(x, y, n_iter=20, n_estimators=60)
    assert 0 in r["confirmed"] and 3 not in r["confirmed"] and 4 not in r["confirmed"]
