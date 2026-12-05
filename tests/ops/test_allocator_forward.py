"""配分器の仮想の口座の前向き記録(scripts/ops/allocator_forward.py)のテスト。"""

import importlib.util
import json
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location(
    "allocator_forward", ROOT / "scripts/ops/allocator_forward.py"
)
fw = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fw)

FIXED = {
    "capital_jpy": 100_000.0,
    "budget_jpy": 5_000.0,
    "carry_adverse": 0.02,
    "settlement_adverse_bp": 20.0,
    "stress_extra_bp": 2.0,
}
MAIN = {"carry_cap": 1.0, "settlement_cap": 10.0, "first": "carry"}
HALF = (0.0002, 0.0004)


def _days(rows):
    return [fw.CarryDay(*r) for r in rows]


def _half(_day):
    return HALF


def _run(carry, settle, version=MAIN, settle_days=()):
    return fw.simulate(carry, settle, _half, version, FIXED, set(settle_days) | set(settle))


def test_carry_earns_next_row_and_pays_cost_on_change():
    got = _run(_days([(100, True, 0.0), (101, True, 0.01), (102, False, -0.005)]), {})
    # 100日: 建てる費用だけ。101日: 前の建玉が1%を得る。102日: -0.5%を受けてから閉じる費用
    assert got[100]["main"]["carry"] == pytest.approx(-100_000 * 0.0002)
    assert got[101]["main"]["carry"] == pytest.approx(1_000.0)
    assert got[102]["main"]["carry"] == pytest.approx(-500.0 - 20.0)
    assert got[102]["stress"]["carry"] == pytest.approx(-500.0 - 40.0)


def test_settlement_uses_budget_left_by_carry_held_into_the_day():
    fixed_adverse = FIXED | {"carry_adverse": 0.04}
    got = fw.simulate(
        _days([(100, True, 0.0), (101, True, 0.0)]),
        {101: 3.0},
        _half,
        MAIN,
        fixed_adverse,
        {101},
    )
    # キャリー10万円×4%=4000円を使い、残り1000円÷20bp=50万円
    assert got[101]["main"]["settlement_size"] == pytest.approx(500_000.0)
    assert got[101]["main"]["settlement"] == pytest.approx(500_000 * 3e-4)
    assert got[101]["stress"]["settlement"] == pytest.approx(500_000 * 1e-4)


def test_settlement_ignores_the_carry_decided_on_the_same_day():
    # 101日の台帳の行は仲値より後に書くので、101日の決済日の建玉には使わない
    got = _run(_days([(101, True, 0.0)]), {101: 1.0})
    assert got[101]["main"]["settlement_size"] == pytest.approx(1_000_000.0)


def test_settlement_first_shrinks_the_carry_held_over_a_settlement_day():
    version = {"carry_cap": 1.0, "settlement_cap": 20.0, "first": "settlement"}
    got = _run(_days([(100, True, 0.0), (101, True, 0.01)]), {101: 1.0}, version)
    # 決済日が20倍×20bp=4000円を先に使い、残り1000円÷2%=5万円だけを前の日から持つ
    assert got[100]["main"]["carry_position"] == pytest.approx(50_000.0)
    assert got[101]["main"]["carry"] == pytest.approx(500.0 - 50_000 * 0.0002)
    assert got[101]["main"]["settlement_size"] == pytest.approx(2_000_000.0)


def test_later_rows_do_not_change_earlier_output():
    base = _days([(100, True, 0.0), (101, True, 0.01), (104, True, 0.002)])
    short = _run(base[:2], {101: 2.0})
    long = _run(base + _days([(105, False, -0.5)]), {101: 2.0, 105: -50.0})
    for day in short:
        assert long[day] == short[day]


def test_ledger_rows_become_returns_of_the_held_position():
    frame = pd.DataFrame(
        {
            "day": ["2026-12-07", "2026-12-08", "2026-12-09"],
            "hold": [1, 0, 1],
            "price_jpy": [8.0, 8.08, 8.0],
            "swap_jpy_per_10k": [0.0, 16.0, 0.0],
        }
    )
    got = fw.carry_days(frame)
    assert [d.hold for d in got] == [True, False, True]
    assert got[0].ret == 0.0
    assert got[1].ret == pytest.approx((8.08 - 8.0 + 0.0016) / 8.0)
    # 前の日に持っていなければ、値動きは受けない
    assert got[2].ret == 0.0


def _record(name, day, pair, late, net):
    return {"name": name, "day": day, "pair": pair, "latency_ms": late, "net_bp": net}


def test_settlement_basket_needs_every_pair_and_counts_only_after_start():
    pairs = ("USD_JPY", "EUR_JPY")
    records = [_record("settle_fix_sell", "2026-12-04", p, 1000, 9.0) for p in pairs]
    records += [
        _record("settle_fix_sell", "2026-12-10", "USD_JPY", 1000, 1.0),
        _record("settle_fix_sell", "2026-12-10", "EUR_JPY", 1000, 3.0),
        _record("settle_fix_sell", "2026-12-10", "EUR_JPY", 0, 99.0),
        _record("settle_fix_sell", "2026-12-15", "USD_JPY", 1000, 5.0),
    ]
    values, missing = fw.settlement_days(
        records,
        name="settle_fix_sell",
        latency_ms=1000,
        pairs=pairs,
        expected=[fw.day_number("2026-12-10"), fw.day_number("2026-12-15")],
    )
    assert values == {fw.day_number("2026-12-10"): pytest.approx(2.0)}
    assert missing == [fw.day_number("2026-12-15")]


def _summary(total, worst=-100.0, events=40, rows=130):
    return {
        "total_jpy": total,
        "worst_day_jpy": worst,
        "settlement_days": events,
        "carry_rows": rows,
    }


RULES = {
    "min_settlement_days": 40,
    "min_carry_rows": 126,
    "pass_total_jpy": 6_000.0,
    "worst_day_floor_jpy": -5_000.0,
}


@pytest.mark.parametrize(
    ("summary", "expected"),
    [
        (_summary(99_000.0, events=39), "記録中"),
        (_summary(99_000.0, rows=125), "記録中"),
        (_summary(6_001.0), "合格"),
        (_summary(3_000.0), "判定不能"),
        (_summary(0.0), "停止"),
        (_summary(99_000.0, worst=-5_001.0), "停止"),
    ],
)
def test_verdict_is_fixed_in_advance(summary, expected):
    assert fw.verdict(summary, RULES) == expected


def test_a_day_beyond_the_floor_stops_before_the_counts_are_reached():
    assert fw.verdict(_summary(10.0, worst=-6_000.0, events=1, rows=1), RULES) == "停止"


def test_summary_counts_money_and_drawdown():
    got = _run(_days([(100, True, 0.0), (101, True, -0.01), (102, True, 0.002)]), {102: 1.0})
    total = fw.summarize(got, "main")
    assert total["total_jpy"] == pytest.approx(-20.0 - 1000.0 + 200.0 + 100.0)
    assert total["worst_day_jpy"] == pytest.approx(-1000.0)
    assert total["max_drawdown_jpy"] == pytest.approx(1020.0)
    assert total["settlement_days"] == 1
    assert total["carry_rows"] == 3


def test_run_reports_missing_inputs_instead_of_zero_results(tmp_path):
    cfg = tomllib.loads((ROOT / "config/allocator_forward.toml").read_text(encoding="utf-8"))
    out = fw.run(cfg, tmp_path / "none.csv", tmp_path / "none.jsonl", "2026-12-06")
    assert out["入力"] == {"キャリーの台帳": "なし", "決済日の記録": "なし"}
    main = out["版"]["主の版"]
    assert main["主の費用"]["total_jpy"] == 0.0
    assert main["判定"] == "記録中"


def test_run_reads_the_two_records_and_lists_every_version(tmp_path):
    cfg = tomllib.loads((ROOT / "config/allocator_forward.toml").read_text(encoding="utf-8"))
    ledger = tmp_path / "carry.csv"
    ledger.write_text(
        "day,hold,reason,price_jpy,swap_jpy_per_10k,swap_days,pnl_rate,pnl_yen\n"
        "2026-12-07,1,x,8.0,0,0,0,0\n"
        "2026-12-10,1,x,8.0,48,3,0,0\n",
        encoding="utf-8",
    )
    records = tmp_path / "forward.jsonl"
    pairs = cfg["settlement"]["pairs"]
    records.write_text(
        "".join(
            json.dumps(_record("settle_fix_sell", "2026-12-10", p, late, 2.0)) + "\n"
            for p in pairs
            for late in (0, 1000)
        ),
        encoding="utf-8",
    )
    out = fw.run(cfg, ledger, records, "2026-12-11")
    main = out["版"]["主の版"]
    assert main["主の費用"]["settlement_days"] == 1
    assert main["主の費用"]["carry_rows"] == 2
    assert main["主の費用"]["total_jpy"] > main["辛い費用"]["total_jpy"] > 0
    assert set(out["版"]) == {"主の版", *(v["name"] for v in cfg["explore"])}


def test_frozen_adverse_moves_reproduce_from_committed_history():
    cfg = tomllib.loads((ROOT / "config/allocator_forward.toml").read_text(encoding="utf-8"))
    spec_r = importlib.util.spec_from_file_location(
        "risk_budget_run", ROOT / "scripts/research/risk_budget_run.py"
    )
    run = importlib.util.module_from_spec(spec_r)
    spec_r.loader.exec_module(run)
    base = tomllib.loads((ROOT / "config/risk_budget.toml").read_text(encoding="utf-8"))
    r27 = tomllib.loads((ROOT / "config/stream_money_table.toml").read_text(encoding="utf-8"))
    cut = run.day_number(cfg["history_before"])
    day, daily, _, _ = run.carry_inputs(base, r27, ROOT / "results/fx_em_carry/daily.csv")
    assert -np.quantile(daily[day < cut], 0.01) == pytest.approx(cfg["carry"]["adverse"], abs=1e-6)
    s = pd.read_csv(ROOT / "results/streams/flow_settlement.csv")
    old = s[s["day"] < cut]["pnl_bp"].to_numpy()
    assert -np.quantile(old, 0.01) == pytest.approx(cfg["settlement"]["adverse_bp"], abs=1e-4)


def test_the_judgement_is_taken_once_when_both_counts_are_first_met():
    rules = RULES | {"min_settlement_days": 1, "min_carry_rows": 2, "pass_total_jpy": 50.0}
    carry = _days([(100, False, 0.0), (101, False, 0.0)])
    first = _run(carry, {102: 1.0})
    later = _run(carry, {102: 1.0, 103: -4.0})
    assert fw.judge(first, rules) == ("合格", "1970-04-13")
    assert fw.judge(later, rules) == ("合格", "1970-04-13")
    assert fw.judge(_run(carry[:1], {}), rules) == ("記録中", None)


def test_the_floor_stops_even_after_a_pass():
    rules = RULES | {"min_settlement_days": 1, "min_carry_rows": 1, "pass_total_jpy": 0.5}
    got = _run(_days([(100, False, 0.0)]), {101: 1.0, 102: -60.0})
    assert fw.judge(got, rules) == ("停止", "1970-04-13")


def test_a_pass_needs_the_settlement_days_to_be_mostly_recorded():
    rules = RULES | {"min_settlement_days": 1, "min_carry_rows": 1, "pass_total_jpy": 0.5}
    rules |= {"max_missing_settlement_days": 1}
    got = _run(_days([(100, False, 0.0)]), {104: 1.0})
    assert fw.judge(got, rules, [101]) == ("合格", "1970-04-15")
    assert fw.judge(got, rules, [101, 102]) == ("判定不能", "1970-04-15")
    # 判定の日より後の欠けは、判定を変えない
    assert fw.judge(got, rules, [101, 105]) == ("合格", "1970-04-15")


def test_duplicate_ledger_days_stop_instead_of_counting_twice():
    frame = pd.DataFrame(
        {
            "day": ["2026-12-07", "2026-12-07"],
            "hold": [1, 1],
            "price_jpy": [8.0, 8.1],
            "swap_jpy_per_10k": [0.0, 16.0],
        }
    )
    with pytest.raises(ValueError, match="2026-12-07"):
        fw.carry_days(frame)


def test_conflicting_settlement_records_stop_and_identical_ones_are_allowed():
    same = [_record("settle_fix_sell", "2026-12-10", "USD_JPY", 1000, 1.0)] * 2
    values, _ = fw.settlement_days(same, "settle_fix_sell", 1000, ("USD_JPY",), [])
    assert values == {}
    other = same + [_record("settle_fix_sell", "2026-12-10", "USD_JPY", 1000, 2.0)]
    with pytest.raises(ValueError, match="2026-12-10"):
        fw.settlement_days(other, "settle_fix_sell", 1000, ("USD_JPY",), [])
