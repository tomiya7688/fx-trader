"""前向きの記録が何を判別できるかの計算(scripts/research/allocator_forward_power.py)のテスト。"""

import importlib.util
import tomllib
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location(
    "allocator_forward_power", ROOT / "scripts/research/allocator_forward_power.py"
)
pw = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pw)


def test_null_threshold_comes_from_the_demeaned_series():
    rng = np.random.default_rng(0)
    base = rng.normal(0.0, 100.0, 1000)
    low = pw.study(base, horizon=100, paths=4000, block=5.0, seed=1)
    high = pw.study(base + 500.0, horizon=100, paths=4000, block=5.0, seed=1)
    assert high["帰無の95%点"] == pytest.approx(low["帰無の95%点"], abs=1e-6)
    assert high["合格の確率"] > 0.99
    assert high["0以下の確率"] < 0.01


def test_no_edge_passes_about_one_in_twenty():
    rng = np.random.default_rng(2)
    x = rng.normal(0.0, 100.0, 1000)
    x -= x.mean()
    got = pw.study(x, horizon=200, paths=20000, block=1.0, seed=3)
    assert got["合格の確率"] == pytest.approx(0.05, abs=0.01)
    assert got["0以下の確率"] == pytest.approx(0.5, abs=0.03)
    assert got["帰無で正の確率"] == pytest.approx(0.5, abs=0.03)


def test_horizon_matches_the_historical_frequency_of_events():
    assert pw.horizon_days(events=50, calendar_days=1000, wanted=10) == 200


def test_history_legs_add_up_and_stay_near_the_committed_account():
    cfg = tomllib.loads((ROOT / "config/allocator_forward.toml").read_text(encoding="utf-8"))
    legs, events, _ = pw.history(cfg, keep=1.0)
    np.testing.assert_allclose(legs["合計"], legs["キャリー"] + legs["決済日"])
    assert events == 212
    # R34の同じ倍率の年の円(23,423円)と、会計の並べ方の差の範囲で合う
    year = legs["合計"].sum() / len(legs["合計"]) * 365.25
    assert year == pytest.approx(23_423, abs=300)


def test_a_horizon_longer_than_the_history_is_still_that_long():
    x = np.full(100, 10.0)
    got = pw.study(x, horizon=250, paths=500, block=5.0, seed=1)
    assert got["合計の中央値"] == pytest.approx(2500.0)
    assert got["帰無の95%点"] == pytest.approx(0.0, abs=1e-9)
