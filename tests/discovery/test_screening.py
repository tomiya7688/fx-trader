"""特徴を使い道ごとに選り分ける部品のテスト。"""

import numpy as np
import pytest

from fx_trader.discovery.screening import monthly_product, screen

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


def test_monthly_product_skips_missing_values_and_short_months():
    x = np.vstack((np.ones(110), np.arange(110.0)))
    y = np.full(110, 2.0)
    y[:3] = np.nan
    month = np.r_[np.zeros(100), np.ones(10)].astype(int)
    months, found = monthly_product(x, y, month, min_rows=60)
    assert months.tolist() == [0, 1] and found.shape == (2, 2)
    assert found[0, 0] == pytest.approx(2.0) and found[1, 0] == pytest.approx(2 * 51.0)
    assert np.isnan(found[:, 1]).all()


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


def test_ranking_needs_months_in_order_and_matching_rows():
    x, y = np.arange(200.0), np.arange(200.0)
    mixed = np.tile([0, 1], 100)
    for month in (mixed, np.zeros(150, int)):
        with pytest.raises(ValueError):
            monthly_product(x, y, month)


def random_walk_tables(seed=0):
    """値動きが乱数の価格。過去から先は予想できない。"""
    rng = np.random.default_rng(seed)
    tables = {}
    for symbol in ("AAA", "BBB", "CCC"):
        month = np.repeat(np.arange(72), 500)
        n, ahead = len(month), 120
        price = np.cumsum(rng.normal(size=n + 480 + ahead))
        now = np.arange(480, 480 + n)
        past = {f"past{k}": (price[now] - price[now - k]) / np.sqrt(k) for k in (24, 120, 480)}
        move = (price[now + ahead] - price[now]) / np.sqrt(ahead)
        tables[symbol] = {
            "month": month,
            "features": past,
            "bases": {"flip": -past["past24"]},
            "targets": {"direction": {ahead: move}, "size": {ahead: np.abs(move)}},
        }
    return tables


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_overlapping_moves_of_a_random_walk_show_no_direction(seed):
    rows = screen(random_walk_tables(seed), PERIODS)
    direction = [r for r in rows if r["use"] == "方向"]
    assert direction
    for row in direction:
        assert abs(row["periods"]["発見"]["ic"]) < 0.12, row
        assert abs(row["periods"]["確認"]["ic"]) < 0.2, row
    assert sum(r["candidate"] for r in direction) <= 1
