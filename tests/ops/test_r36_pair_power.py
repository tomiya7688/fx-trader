"""決済日の脚を通貨ごとに分ける分析(scripts/research/r36_pair_power.py)のテスト。"""

import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location(
    "r36_pair_power", ROOT / "scripts/research/r36_pair_power.py"
)
pp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pp)


def test_needed_events_uses_one_sided_test_and_power():
    # (1.6449+0.8416)^2 * (10/2)^2 = 154.6 を切り上げる
    assert pp.needed_events(2.0, 10.0) == 155


def test_needed_events_is_infinite_without_a_positive_mean():
    assert math.isinf(pp.needed_events(0.0, 10.0))
    assert math.isinf(pp.needed_events(-1.0, 10.0))


def test_basket_averages_the_pairs_present_each_day():
    parts = {
        "USD_JPY": (np.array([1, 2]), np.array([4.0, 2.0])),
        "EUR_JPY": (np.array([2, 3]), np.array([0.0, 6.0])),
    }
    day, net = pp.basket(parts)
    assert day.tolist() == [1, 2, 3]
    assert net.tolist() == pytest.approx([4.0, 1.0, 6.0])


def test_rows_cover_each_pair_and_the_basket_with_the_same_measures():
    rng = np.random.default_rng(0)
    day = np.arange(200)
    parts = {p: (day, rng.normal(2.0, 5.0, 200)) for p in ("USD_JPY", "EUR_JPY")}
    rows = pp.table(parts)
    assert [r["組"] for r in rows] == ["USD_JPY", "EUR_JPY", "束"]
    for r in rows:
        assert r["回数"] == 200
        assert r["要る回数"] == pp.needed_events(r["平均bp"], r["標準偏差bp"])
        assert 0.0 <= r["勝った割合"] <= 1.0
        iid = r["平均bp"] / r["標準偏差bp"] * math.sqrt(r["回数"])
        wider = (iid / r["t値(HAC)"]) ** 2
        raw = pp.needed_events(r["平均bp"], r["標準偏差bp"] * math.sqrt(wider))
        assert r["要る回数(HAC)"] == raw
    # 独立な2組の束は、ばらつきが小さくなり、要る回数が減る
    assert rows[2]["標準偏差bp"] < min(rows[0]["標準偏差bp"], rows[1]["標準偏差bp"])


def test_correlation_uses_only_shared_days():
    parts = {
        "USD_JPY": (np.array([1, 2, 3, 9]), np.array([1.0, 2.0, 3.0, -50.0])),
        "EUR_JPY": (np.array([1, 2, 3]), np.array([2.0, 4.0, 6.0])),
    }
    assert pp.mean_correlation(parts) == pytest.approx(1.0)
