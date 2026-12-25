# ruff: noqa: E501
# 持つ分と為替の口座(版1)の計算の検査。人工の列で、先読みなし・費用・単元・証拠金・同時の落ち込みを確かめる。
import datetime as dt
import sys
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fx_trader.predict.holding_fx import (
    adverse_excursion,
    buy_and_hold,
    margin_ratios,
    max_drawdown,
    month_start_indices,
    shortfall_summary,
)

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "research"))
import holding_fx_account_run as run  # noqa: E402

EPOCH = dt.date(1970, 1, 1)


# {"責務": {"day": "ISOの日付を日番号にする"}, "引数": {"text": "日付"}, "戻り値": "日番号"}
def day(text: str) -> int:
    return (dt.date.fromisoformat(text) - EPOCH).days


# {"責務": {"test_buy_and_hold_cost_and_cash": "寄りで単元を切り捨てて買い、期末に売りの費用を引く"}, "引数": {}, "戻り値": []}
def test_buy_and_hold_cost_and_cash():
    opens = np.array([100.0, 110.0, 120.0])
    closes = np.array([110.0, 120.0, 130.0])
    held = buy_and_hold(opens, closes, budget=1000.0, cost_side=0.01, step=3.0)
    assert held.units == 9.0
    assert held.spent == pytest.approx(900 * 1.01)
    assert held.pnl == pytest.approx([9 * 10 - 9, 9 * 10, 9 * 10 - 9 * 130 * 0.01])
    assert held.gross == pytest.approx(9 * 30)


# {"責務": {"test_buy_and_hold_fractional_and_unbought": "単元なしは全額、単元が買えない時は0"}, "引数": {}, "戻り値": []}
def test_buy_and_hold_fractional_and_unbought():
    full = buy_and_hold(np.array([100.0]), np.array([100.0]), 1000.0, 0.0, step=0.0)
    assert full.units == pytest.approx(10.0)
    none = buy_and_hold(np.array([100.0]), np.array([200.0]), 1000.0, 0.0, step=100.0)
    assert none.units == 0.0 and none.pnl.sum() == 0.0
    small = buy_and_hold(np.array([100.0]), np.array([200.0]), 1000.0, 0.0, step=1.0, minimum=20.0)
    assert small.units == 0.0


# {"責務": {"test_no_lookahead_in_holding": "後の日の価格を変えても、前の日の損益は変わらない"}, "引数": {}, "戻り値": []}
def test_no_lookahead_in_holding():
    opens = np.linspace(100, 120, 10)
    closes = opens + 1
    base = buy_and_hold(opens, closes, 1000.0, 0.001, step=1.0).pnl
    opens2, closes2 = opens.copy(), closes.copy()
    opens2[6:] *= 3
    closes2[6:] *= 0.5
    changed = buy_and_hold(opens2, closes2, 1000.0, 0.001, step=1.0).pnl
    assert changed[:6] == pytest.approx(base[:6])


# {"責務": {"test_margin_shortfall_detected": "元手と累計と当日の逆行が必要証拠金を割る日を数える"}, "引数": {}, "戻り値": []}
def test_margin_shortfall_detected():
    pnl = np.array([0.0, -30000.0, 0.0, 100000.0])
    adverse = np.array([0.0, 0.0, -1000.0, 0.0])
    required = np.array([44000.0, 0.0, 44000.0, 44000.0])
    ratio = margin_ratios(pnl, adverse, required, 70000.0, start=0)
    assert np.isinf(ratio[1])
    assert ratio[2] == pytest.approx((70000 - 30000 - 1000) / 44000)
    assert ratio[3] == pytest.approx((70000 - 30000) / 44000)
    out = shortfall_summary(pnl, adverse, required, 70000.0, [0, 2])
    assert out["初日開始の足りない日数"] == 2
    assert out["足りない開始日の数"] == 1
    assert out["最小の維持率"] == pytest.approx((70000 - 31000) / 44000)


# {"責務": {"test_margin_uses_only_past_pnl": "当日の引けの損益は当日の判定に使わない"}, "引数": {}, "戻り値": []}
def test_margin_uses_only_past_pnl():
    required = np.full(3, 44000.0)
    a = margin_ratios(np.array([0.0, 0.0, -99999.0]), np.zeros(3), required, 70000.0, 0)
    assert a == pytest.approx([70000 / 44000] * 3)


# {"責務": {"test_month_starts": "期間の初日と各月の1日を開始日にする"}, "引数": {}, "戻り値": []}
def test_month_starts():
    idx = month_start_indices(day("2012-01-04"), day("2012-03-05"))
    assert idx == [0, day("2012-02-01") - day("2012-01-04"), day("2012-03-01") - day("2012-01-04")]


# {"責務": {"test_adverse_excursion": "売りの建玉の逆行は、売値の高値の上げを負の割合にする"}, "引数": {}, "戻り値": []}
def test_adverse_excursion():
    assert adverse_excursion(100.0, np.array([100.5, 101.0, 99.0])) == pytest.approx(-0.01)
    assert adverse_excursion(100.0, np.array([99.0])) == 0.0


# {"責務": {"test_joint_drawdown": "落ち込みは合計の列で数え、重なれば足され、打ち消せば小さくなる"}, "引数": {}, "戻り値": []}
def test_joint_drawdown():
    etf = np.array([0.0, -100.0, -100.0, 300.0])
    same = np.array([0.0, -100.0, -100.0, 300.0])
    hedge = np.array([0.0, 100.0, 100.0, -50.0])
    assert max_drawdown(etf + same) == 400.0
    assert max_drawdown(etf + hedge) == 0.0


# {"責務": {"write_csvs": "R27の列の形の、人工のキャリーと決済日のCSVを書く"}, "引数": {"tmp": "作る場所", "extra": "締め切り後の行を足すか"}, "戻り値": "2つのパス"}
def write_csvs(tmp: Path, extra: bool):
    dates = [dt.date(2026, 8, 1) + dt.timedelta(days=i) for i in range(28 if not extra else 40)]
    always = [0.001] * len(dates)
    always[0] -= 0.0002
    carry = pd.DataFrame(
        {"day": [str(d) for d in dates], "MXN:always": always, "MXN:filtered": always}
    )
    events = [d for d in dates if d.day % 5 == 0]
    settle = pd.DataFrame(
        {
            "day": [(d - EPOCH).days for d in events],
            "pnl_bp": [2.0] * len(events),
        }
    )
    carry.to_csv(tmp / f"c{int(extra)}.csv", index=False)
    settle.to_csv(tmp / f"s{int(extra)}.csv", index=False)
    return tmp / f"c{int(extra)}.csv", tmp / f"s{int(extra)}.csv"


# {"責務": {"test_fx_series_ignores_rows_after_end": "2026-08-29以降の行を足しても、日の円は変わらない"}, "引数": {"tmp_path": "作業場所"}, "戻り値": []}
def test_fx_series_ignores_rows_after_end(tmp_path):
    base = tomllib.loads((ROOT / "config/stream_money_table.toml").read_text(encoding="utf-8"))
    a, b = day("2026-08-01"), day("2026-08-29")
    out = []
    for extra in (False, True):
        carry, settle = write_csvs(tmp_path, extra)
        out.append(run.fx_yen(base, carry, settle, "main", a, b))
    assert out[0] == pytest.approx(out[1])


# {"責務": {"test_judge_gates": "4条件の全部を満たす時だけ通る"}, "引数": {}, "戻り値": []}
def test_judge_gates():
    ok = {
        "維持率の最小": 1.2,
        "主": {"A": 100.0, "B": 110.0},
        "辛い": {"A": 50.0, "B": 60.0},
        "効率": {"A": 1.0, "B": 1.1},
        "半分": 0.001,
    }
    assert all(run.gates([ok], ok, 0.01).values())
    bad = ok | {"維持率の最小": 0.9, "辛い": {"A": 60.0, "B": 60.0}, "半分": 0.01}
    out = run.gates([ok, bad], bad | {"効率": {"A": 1.0, "B": 0.9}}, 0.01)
    assert out == {"G1": False, "G2": False, "G3": False, "G4": False}


# {"責務": {"test_measure_unbought": "単元が買えず全部0の列でも、指標は0で返る"}, "引数": {}, "戻り値": []}
def test_measure_unbought():
    out = run.measure(np.zeros(10), {"judge": {"paths": 10, "seed": 1}})
    assert out["合計の円"] == 0.0 and out["年の円÷最大の落ち込み"] is None
