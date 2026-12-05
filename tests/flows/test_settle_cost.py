"""決済日の執行の費用の中間判定の、数え方・区間・固定を確かめます。"""

import datetime as dt
import tomllib
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

from fx_trader.flows import settle_cost as sc

ROOT = Path(__file__).resolve().parents[2]
CFG = {
    "name": "b",
    "latency_ms": 3000,
    "pairs": ["A", "B"],
    "first_day": "2026-12-04",
    "days": 5,
    "threshold_bp": 2.1,
    "t_crit": 2.776,
}


# {
#   "責務": {"records": "日ごとの追加の滑りから、前向きの記録の形の行を作る"},
#   "引数": {"values": "日の値の列(2組は値の上下1)", "start": "初日"},
#   "戻り値": {"rows": "記録の行"}
# }
def records(values, start=dt.date(2026, 12, 4)) -> list[dict]:
    rows = []
    for i, value in enumerate(values):
        day = (start + dt.timedelta(days=i)).isoformat()
        for pair, shift in (("A", 1.0), ("B", -1.0)):
            slip = None if value is None else value + shift
            rows.append(
                {"name": "b", "day": day, "pair": pair, "latency_ms": 3000, "slip_bp": slip}
            )
    return rows


def test_too_few_days_shows_only_counts():
    found = sc.judge(records([5.0] * 4), CFG)
    assert found == {"state": "未判定", "days": 4, "need": 5, "missing_days": 0}


def test_incomplete_days_other_rows_and_early_days_are_not_counted():
    rows = records([None, 1.0, 1.0]) + records([9.0], start=dt.date(2026, 11, 1))
    rows += [dict(rows[2], latency_ms=0, day="2026-12-20")]
    rows += [dict(rows[2], name="other", day="2026-12-21")]
    rows += [r for r in records([1.0], start=dt.date(2026, 12, 15)) if r["pair"] == "A"]
    found = sc.judge(rows, CFG)
    assert (found["days"], found["missing_days"]) == (2, 2)


def test_interval_uses_the_first_days_only_and_drops_when_lower_exceeds():
    values = [5.0, 5.2, 4.8, 5.1, 4.9]
    found = sc.judge(records(values + [-100.0]), CFG)
    mean, half = np.mean(values), 2.776 * np.std(values, ddof=1) / np.sqrt(5)
    assert found["state"] == "外す"
    assert found["mean_bp"] == pytest.approx(mean)
    assert found["lower_bp"] == pytest.approx(mean - half)
    assert found["upper_bp"] == pytest.approx(mean + half)
    assert (found["first"], found["last"], found["days"]) == ("2026-12-04", "2026-12-08", 5)


@pytest.mark.parametrize("values", [[0.0, 0.1, 0.0, 0.2, 0.1], [-8.0, 12.0, -6.0, 14.0, 3.0]])
def test_otherwise_continues(values):
    assert sc.judge(records(values), CFG)["state"] == "続ける"


def test_later_rows_do_not_change_the_judgement():
    base = records([5.0] * 5)
    assert sc.judge(base + records([0.0] * 3, start=dt.date(2027, 1, 5)), CFG) == sc.judge(
        base, CFG
    )


def test_non_finite_slip_stops_instead_of_continuing():
    with pytest.raises(ValueError, match="有限でない"):
        sc.judge(records([1.0, float("nan"), 1.0]), CFG)


def test_first_final_judgement_is_kept(tmp_path):
    path = tmp_path / "judge.json"
    assert sc.keep(path, sc.judge(records([5.0] * 4), CFG))["state"] == "未判定"
    assert sc.keep(path, sc.judge(records([5.0] * 5), CFG))["state"] == "外す"
    assert sc.keep(path, sc.judge(records([0.0] * 5), CFG))["state"] == "外す"


def test_registered_values_match_the_forward_record_rules():
    cfg = tomllib.loads((ROOT / "config/settle_cost_interim.toml").read_text("utf-8"))["judge"]
    frozen = tomllib.loads((ROOT / "config/flow_frozen.toml").read_text("utf-8"))["frozen"]
    spec = next(f for f in frozen if f["name"] == cfg["name"])
    assert cfg["pairs"] == spec["pairs"]
    assert cfg["latency_ms"] in spec["latencies_ms"]
    assert cfg["t_crit"] == pytest.approx(stats.t.ppf(0.975, cfg["days"] - 1), abs=1e-4)
