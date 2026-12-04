"""流れの円の1表(R27)の部品と、R16の固定版の年+13,115円の再現を確かめます。"""

import importlib.util
import os
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location(
    "stream_money_table", ROOT / "scripts" / "research" / "stream_money_table.py"
)
sm = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sm)

DISC = ROOT / "results" / "discovery" / "disc3_trades_all.csv"
OOS = Path(os.environ.get("FX_DISC3_OOS", ROOT / "results" / "discovery" / "disc3_oos_trades.csv"))


# {
#   "責務": {"test_recover_held_from_filtered_pnl":
#     "常時の列と見送りありの列から、持った日を戻せる"},
#   "引数": {},
#   "戻り値": []
# }
def test_recover_held_from_filtered_pnl():
    daily = np.array([0.01, -0.004, 0.0, 0.003, 0.0, -0.002])
    held = np.array([0.0, 1.0, 1.0, 0.0, 0.0, 1.0])
    half = 0.0002
    always = sm.carry_pnl(daily, np.ones(6), half)
    filtered = sm.carry_pnl(daily, held, half)
    base, found = sm.recover_held(np.round(always, 8), np.round(filtered, 8), half)
    assert base == pytest.approx(daily, abs=1e-8)
    assert found.tolist() == held.tolist()


# {
#   "責務": {"test_recover_held_rejects_other_series":
#     "持つか持たないかで説明できない日があれば止める"},
#   "引数": {},
#   "戻り値": []
# }
def test_recover_held_rejects_other_series():
    always = np.array([0.0098, 0.004])
    with pytest.raises(ValueError):
        sm.recover_held(always, np.array([0.0098, 0.123]), 0.0002)


# {
#   "責務": {"test_carry_pnl_charges_each_switch": "建て替えの日だけ、その日の片道の費用を引く"},
#   "引数": {},
#   "戻り値": []
# }
def test_carry_pnl_charges_each_switch():
    daily = np.array([0.01, 0.01, 0.01])
    cost = np.array([0.001, 0.002, 0.003])
    out = sm.carry_pnl(daily, np.array([1.0, 1.0, 0.0]), cost)
    assert out == pytest.approx([0.009, 0.01, -0.003])


# {
#   "責務": {"test_calendar_series_pads_empty_days":
#     "取引のない暦日は0にし、期間の外の日は入れない"},
#   "引数": {},
#   "戻り値": []
# }
def test_calendar_series_pads_empty_days():
    out = sm.calendar_series(np.array([9, 11, 11, 15]), np.array([5.0, 1.0, 2.0, 7.0]), 10, 14)
    assert out.tolist() == [0.0, 3.0, 0.0, 0.0]


# {
#   "責務": {"test_money_row_is_linear_yen_and_same_distribution":
#     "固定の建玉の年の円は倍率に比例し、分布はR17の関数と同じ値になる"},
#   "引数": {},
#   "戻り値": []
# }
def test_money_row_is_linear_yen_and_same_distribution():
    rng = np.random.default_rng(3)
    r = rng.normal(0.0005, 0.004, 730)
    one = sm.money_row(r, 2.0, 365.0, paths=200, seed=1)
    two = sm.money_row(r, 4.0, 365.0, paths=200, seed=1)
    assert one["固定の建玉の年の円"] == pytest.approx(r.sum() / 2 * 2.0 * 100_000)
    assert two["固定の建玉の年の円"] == pytest.approx(2 * one["固定の建玉の年の円"])
    assert one["固定の建玉の最悪日の円"] == pytest.approx(r.min() * 2.0 * 100_000)
    want = sm.r17.year_distribution(r, None, 365.0, 2.0, n=200, seed=1)
    assert one["分布"] == want


# {
#   "責務": {"test_decide_uses_fixed_rule": "合否は、固定した順で判定する"},
#   "引数": {},
#   "戻り値": []
# }
def test_decide_uses_fixed_rule():
    assert sm.decide(0.0, 1.0, 9.0, 1.65) == "対象外"
    assert sm.decide(float("nan"), 1.0, 9.0, 1.65) == "対象外"
    assert sm.decide(1.0, -0.1, 9.0, 1.65) == "保留"
    assert sm.decide(1.0, 0.1, 1.0, 1.65) == "保留"
    assert sm.decide(1.0, 0.1, 1.65, 1.65) == "候補"


# {
#   "責務": {"test_r16_fixed_version_reproduces_13115_yen":
#     "R16の固定版(表の仮定)の年の円を、同じ取引表と同じ関数で再現する"},
#   "処理": ["非公開の取引表がない環境では飛ばす。検証の記録には、飛ばさずに通った実行を残す"],
#   "引数": {},
#   "戻り値": []
# }
@pytest.mark.skipif(not (DISC.exists() and OOS.exists()), reason="非公開の取引表がありません")
def test_r16_fixed_version_reproduces_13115_yen():
    t, days, notional = sm.load_three_rules(DISC, OOS, "5分", "2026-11-01", 2.0)
    score = sm.rescore.score(t, t["net"].to_numpy(), notional, 2.0, days)
    assert score["年換算円"] == pytest.approx(13115, abs=1)
