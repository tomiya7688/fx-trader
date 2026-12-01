"""特徴を使い道ごとに選り分ける部品のテスト。"""

import numpy as np
import pytest

from fx_trader.discovery.screening import monthly_rank_ic, monthly_rank_ic_many, screen
from fx_trader.predict import gpu_models
from fx_trader.predict.sequence import TorchMissing

PERIODS = {"発見": (0, 36), "確認": (36, 60), "後": (60, 72)}


def make_tables(seed=0):
    rng = np.random.default_rng(seed)
    tables = {}
    for symbol in ("AAA", "BBB"):
        n = 72 * 300
        month = np.repeat(np.arange(72), 300)
        features = {f"noise{i}": rng.normal(size=n) for i in range(8)}
        features["lead"] = rng.normal(size=n)
        features["wild"] = rng.normal(size=n)
        features["when"] = rng.normal(size=n)
        features["bend"] = rng.normal(size=n)
        base = rng.normal(size=n)
        direction = (
            0.12 * features["lead"]
            + 0.25 * base * (features["when"] > 0.43)
            + 0.1 * (features["bend"] ** 2 - 1)
            + rng.normal(size=n)
        )
        size = np.abs(rng.normal(size=n)) * np.exp(0.2 * features["wild"])
        tables[symbol] = {
            "month": month,
            "features": features,
            "bases": {"flip": base},
            "targets": {"direction": {4: direction}, "size": {4: size}},
        }
    return tables


def test_monthly_ic_skips_missing_values_and_short_months():
    x = np.r_[np.arange(100.0), np.arange(10.0)]
    y = x.copy()
    y[:3] = np.nan
    month = np.r_[np.zeros(100), np.ones(10)].astype(int)
    months, ic = monthly_rank_ic(x, y, month, min_rows=60)
    assert months.tolist() == [0, 1]
    assert ic[0] == pytest.approx(1.0) and np.isnan(ic[1])


def test_screen_sorts_features_into_their_uses():
    rows = screen(make_tables(), PERIODS)
    found = {(row["feature"], row["use"]) for row in rows if row["candidate"]}
    assert ("lead", "方向") in found
    assert ("wild", "値幅") in found
    assert ("wild", "方向") not in found
    assert ("when", "場面:flip") in found
    assert ("bend", "形") in found
    assert ("bend", "方向") not in found
    assert not [item for item in found if item[0].startswith("noise")]
    lead = next(r for r in rows if r["feature"] == "lead" and r["use"] == "方向")
    assert lead["horizon"] == 4
    assert lead["periods"]["後"]["ic"] > 0.05 and lead["periods"]["後"]["months"] == 12


def test_screen_learns_only_from_the_first_period():
    first = make_tables()
    changed = make_tables()
    rng = np.random.default_rng(5)
    for table in changed.values():
        later = table["month"] >= 60
        table["targets"]["direction"][4][later] = rng.normal(size=later.sum())
    for row, other in zip(screen(first, PERIODS), screen(changed, PERIODS), strict=True):
        assert row["candidate"] == other["candidate"], row["feature"]
        for span in ("発見", "確認"):
            assert row["periods"][span] == other["periods"][span]


def many(seed=0):
    rng = np.random.default_rng(seed)
    month = np.repeat(np.arange(9), 150)
    month[-40:] = 9
    x = np.round(rng.normal(size=(5, len(month))), 1)
    y = np.round(0.3 * x + rng.normal(size=x.shape), 1)
    x[rng.random(x.shape) < 0.1] = np.nan
    y[rng.random(y.shape) < 0.1] = np.nan
    x[3] = 1.0
    return x, y, month


@pytest.mark.parametrize("backend", ["torch", "numpy"])
def test_ranking_many_features_at_once_matches_one_by_one(backend, monkeypatch):
    x, y, month = many()
    if backend == "numpy":

        def missing():
            raise TorchMissing("PyTorchがありません")

        monkeypatch.setattr(gpu_models, "require_torch", missing)
    else:
        pytest.importorskip("torch")
    months, ic = monthly_rank_ic_many(x, y, month, min_rows=60)
    assert ic.shape == (5, 10)
    for row in range(5):
        expected_months, expected = monthly_rank_ic(x[row], y[row], month, min_rows=60)
        assert months.tolist() == expected_months.tolist()
        assert np.allclose(ic[row], expected, atol=1e-5, equal_nan=True)
    assert np.isnan(ic[3]).all() and np.isnan(ic[:, 9]).all()


def test_ranking_one_target_for_all_features():
    x, y, month = many()
    _, shared = monthly_rank_ic_many(x, y[0], month, min_rows=60)
    _, each = monthly_rank_ic_many(x, np.tile(y[0], (5, 1)), month, min_rows=60)
    assert np.allclose(shared, each, equal_nan=True)


@pytest.mark.parametrize("function", [monthly_rank_ic, monthly_rank_ic_many])
def test_ranking_needs_months_in_order_and_matching_rows(function):
    x, y = np.arange(200.0), np.arange(200.0)
    mixed = np.tile([0, 1], 100)
    for month in (mixed, np.zeros(150, int)):
        with pytest.raises(ValueError):
            function(x, y, month)
