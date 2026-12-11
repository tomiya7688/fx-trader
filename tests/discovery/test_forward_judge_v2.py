"""前向き判定の版2と、見直しの模擬の部品の検査。"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from fx_trader.analysis import judge_null as jn
from fx_trader.discovery import forward_judge_v2 as v2
from fx_trader.discovery.forward_judge import cluster_mean_t, judge_rule


def _trades(seed: int, days: int, per_day: int, mean: float = 0.0, inside_share: float = 0.5):
    rng = np.random.default_rng(seed)
    n = days * per_day
    day = np.repeat(np.arange(days), per_day)
    inside = rng.random(n) < inside_share
    shock = rng.normal(0, 20, days)[day]
    y = mean + shock + rng.normal(0, 50, n)
    return y, inside, day


def test_cumulative_t_matches_cluster_mean_t():
    y, inside, day = _trades(1, 20, 12)
    s = v2.cum_stats(*v2.daily_arrays(y, inside, day, 20))
    for d in (4, 11, 19):
        m = (day <= d) & inside
        n, mean, t = cluster_mean_t(y[m], day[m])
        assert s["n_in"][d] == n
        assert s["mean_in"][d] == pytest.approx(mean)
        assert s["t0"][d] == pytest.approx(t)
        g = len(np.unique(day[m]))
        assert s["g"][d] == g
        assert s["t1"][d] == pytest.approx(t * np.sqrt((g - 1) / g))


def test_v1_engine_matches_judge_rule_every_day():
    v1 = {"kind": "daily", "min_days": 1, "t": 1.5}
    for seed in range(12):
        y, inside, day = _trades(seed, 25, 14, mean=5.0)
        got = v2.pass_days(v2.cum_stats(*v2.daily_arrays(y, inside, day, 25)), v1, 0.05)
        for d in range(25):
            m = day <= d
            fwd = pd.DataFrame(
                {
                    "rule": "disc_spike60",
                    "荒さ": np.where(inside[m], "荒れ", "中"),
                    "net": y[m],
                    "day": day[m],
                }
            )
            assert bool(got[d]) == (judge_rule(fwd, "disc_spike60")["state"] == "合格"), (seed, d)


def test_fixed_look_happens_only_on_the_look_day():
    y, inside, day = _trades(3, 80, 12, mean=60.0)
    s = v2.cum_stats(*v2.daily_arrays(y, inside, day, 80))
    got = v2.pass_days(s, {"kind": "looks", "days": [60]}, 0.05 / 3)
    assert np.flatnonzero(got).tolist() == [int(np.flatnonzero(s["g"] == 60)[0])]


def test_critical_values():
    looks = {"kind": "looks", "days": [30, 60]}
    assert v2.critical_t(looks, 30, 0.02) == pytest.approx(stats.t.ppf(0.99, 29))
    obf = {"kind": "obf", "min_days": 30, "max_days": 120}
    c = stats.norm.ppf(1 - 0.02 / 2)
    assert v2.critical_t(obf, 30, 0.02) == pytest.approx(c * 2.0)
    assert v2.critical_t(obf, 120, 0.02) == pytest.approx(c)


def test_later_rows_do_not_change_earlier_decisions():
    y, inside, day = _trades(4, 70, 12, mean=30.0)
    cand = {"kind": "daily", "min_days": 30, "t": 1.5}
    a = v2.pass_days(v2.cum_stats(*v2.daily_arrays(y, inside, day, 70)), cand, 0.05)
    y2 = np.where(day >= 50, -1000.0, y)
    b = v2.pass_days(v2.cum_stats(*v2.daily_arrays(y2, inside, day, 70)), cand, 0.05)
    assert np.array_equal(a[:50], b[:50])


def test_demean_makes_each_group_zero():
    y, inside, day = _trades(5, 30, 10, mean=40.0)
    arr = np.stack(v2.daily_arrays(y, inside, day, 30), axis=1)
    out = jn.shift_effect(arr, 0.0)
    assert out[:, 1].sum() == pytest.approx(0.0, abs=1e-8)
    assert out[:, 3].sum() == pytest.approx(0.0, abs=1e-8)
    assert jn.shift_effect(arr, 0.5)[:, 1].sum() == pytest.approx(arr[:, 1].sum() * 0.5)


def test_busy_days_reaches_target_mean_with_most_days():
    totals = np.array([1, 100, 50, 10, 90])
    picked = jn.busy_days(totals, 80.0)
    assert sorted(picked.tolist()) == [1, 2, 4]


def test_single_look_has_nominal_size_on_gaussian_noise():
    rng = np.random.default_rng(7)
    pool = np.zeros((500, 4))
    pool[:, 0] = pool[:, 2] = 10
    pool[:, 1] = rng.normal(0, 100, 500)
    pool[:, 3] = rng.normal(0, 100, 500)
    pool = jn.shift_effect(pool, 0.0)
    cand = {"kind": "looks", "days": [60]}
    res = jn.simulate([pool], {"c": cand}, [90], 4000, 1.0, 1, alpha=0.05)
    # 平均が正で外より大きい条件も重なるので、片側5%以下になります
    assert 0.02 < res["c"][90]["any"] < 0.062


def _forward(seed: int, days: int, mean: float, start_day: int):
    y, inside, day = _trades(seed, days, 12, mean=mean)
    return pd.DataFrame(
        {
            "rule": "disc_spike60",
            "荒さ": np.where(inside, "荒れ", "中"),
            "net": y,
            "day": day + start_day,
        }
    )


def test_judge_v2_ignores_days_before_start_and_waits_for_the_look():
    cfg = {"start_day": 1000, "alpha": 0.05 / 3, "rule": {"kind": "looks", "days": [60]}}
    before = _forward(8, 100, 200.0, 800)
    after = _forward(9, 40, 200.0, 1000)
    r = v2.judge_v2(pd.concat([before, after]), "disc_spike60", cfg)
    assert r["state"] == "継続" and r["仮説の局面の取引日"] == 40
    assert r["次に見る取引日"] == 60


def test_judge_v2_needs_a_later_day_before_looking():
    cfg = {"start_day": 1000, "alpha": 0.05 / 3, "rule": {"kind": "looks", "days": [60]}}
    r = v2.judge_v2(_forward(10, 60, 200.0, 1000), "disc_spike60", cfg)
    assert r["state"] == "継続"
    r = v2.judge_v2(_forward(10, 61, 200.0, 1000), "disc_spike60", cfg)
    assert r["state"] == "合格" and r["見た結果"][0]["取引日"] == 60


def test_judge_v2_keeps_the_first_result_of_a_look():
    cfg = {"start_day": 1000, "alpha": 0.05 / 3, "rule": {"kind": "looks", "days": [60]}}
    first = v2.judge_v2(_forward(11, 70, -50.0, 1000), "disc_spike60", cfg)
    assert first["state"] == "不合格"
    again = v2.judge_v2(_forward(11, 70, 200.0, 1000), "disc_spike60", cfg, previous=first)
    assert again["state"] == "不合格" and again["見た結果"] == first["見た結果"]


def test_judge_v2_reuses_stored_result_under_same_conditions_after_json_round_trip():
    cfg = {"start_day": 1000, "alpha": 0.05 / 3, "rule": {"kind": "looks", "days": [60]}}
    first = v2.judge_v2(_forward(12, 70, -50.0, 1000), "disc_spike60", cfg)
    assert first["条件"] == {"start_day": 1000, "alpha": 0.05 / 3, "days": [60]}
    stored = json.loads(json.dumps(first, ensure_ascii=False))
    again = v2.judge_v2(_forward(12, 70, 200.0, 1000), "disc_spike60", cfg, previous=stored)
    assert again["見た結果"] == first["見た結果"]
    assert again["state"] == first["state"] == "不合格"


def test_judge_v2_rejects_changed_alpha_when_a_result_is_stored():
    cfg = {"start_day": 1000, "alpha": 0.05 / 3, "rule": {"kind": "looks", "days": [60]}}
    first = v2.judge_v2(_forward(13, 70, -50.0, 1000), "disc_spike60", cfg)
    changed = {**cfg, "alpha": 0.05}
    with pytest.raises(ValueError, match="条件"):
        v2.judge_v2(_forward(13, 70, -50.0, 1000), "disc_spike60", changed, previous=first)


def test_judge_v2_rejects_changed_start_day_or_look_days_when_a_result_is_stored():
    cfg = {"start_day": 1000, "alpha": 0.05 / 3, "rule": {"kind": "looks", "days": [60]}}
    first = v2.judge_v2(_forward(14, 70, -50.0, 1000), "disc_spike60", cfg)
    moved = {**cfg, "start_day": 999}
    with pytest.raises(ValueError, match="条件"):
        v2.judge_v2(_forward(14, 70, -50.0, 1000), "disc_spike60", moved, previous=first)
    relooked = {**cfg, "rule": {"kind": "looks", "days": [61]}}
    with pytest.raises(ValueError, match="条件"):
        v2.judge_v2(_forward(14, 70, -50.0, 1000), "disc_spike60", relooked, previous=first)


def test_judge_v2_rejects_stored_result_without_conditions():
    cfg = {"start_day": 1000, "alpha": 0.05 / 3, "rule": {"kind": "looks", "days": [60]}}
    first = v2.judge_v2(_forward(15, 70, -50.0, 1000), "disc_spike60", cfg)
    legacy = {k: v for k, v in first.items() if k != "条件"}
    with pytest.raises(ValueError, match="条件"):
        v2.judge_v2(_forward(15, 70, -50.0, 1000), "disc_spike60", cfg, previous=legacy)


def test_judge_v2_allows_changed_conditions_when_nothing_was_seen():
    cfg = {"start_day": 1000, "alpha": 0.05 / 3, "rule": {"kind": "looks", "days": [60]}}
    empty = {"見た結果": [], "条件": {"start_day": 1, "alpha": 0.5, "days": [9]}}
    r = v2.judge_v2(_forward(16, 40, 200.0, 1000), "disc_spike60", cfg, previous=empty)
    assert r["state"] == "継続" and r["見た結果"] == []


def test_with_canonical_replaces_the_table_cost():
    t = pd.DataFrame(
        {
            "sym": ["BTC", "SOL"],
            "ts": [1_796_900_000_000] * 2,
            "rule": ["disc_spike60"] * 2,
            "net": [10.0, 10.0],
        }
    )
    out = v2.with_canonical(t)
    assert (out["net"] == t["net"]).all()
    total = 10.0 + v2.TABLE_COST_BP - out["net_canonical"]
    assert (total > 0).all() and total.iloc[1] > total.iloc[0]  # SOLは手数料がある


def test_registered_config_is_a_single_future_look():
    cfg = v2.load_config(Path("config/disc3_judge_v2.toml"))
    assert cfg["rule"] == {"kind": "looks", "days": [120]}
    assert cfg["alpha"] == pytest.approx(0.05 / 3)
    assert cfg["start_day"] == int(pd.Timestamp("2026-12-14", tz="UTC").timestamp()) // 86_400
