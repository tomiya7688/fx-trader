"""12月の判定の要約を、合成した結果JSONで確かめます。"""

import datetime as dt
import importlib.util
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "research" / "xlag_december_check.py"


# {
#   "責務": {"load_script": "12月の要約のスクリプトを、モジュールとして読み込む"},
#   "引数": {},
#   "戻り値": ["読み込んだモジュール"]
# }
def load_script():
    spec = importlib.util.spec_from_file_location("xlag_december_check", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# {
#   "責務": {"synthetic_result": "11月末から12月7日までの合成した結果JSONを作る"},
#   "引数": {"mod": "読み込んだスクリプト"},
#   "戻り値": ["結果の辞書"]
# }
def synthetic_result(mod):
    # 11月の3日は大きい値にして、12月の集計から外れることを確かめる
    base = [100.0, 100.0, 100.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    ten = [100.0, 100.0, 100.0] + [2.0] * 7
    versions = {mod.BASE: {"daily_lev1_bp": base}, mod.COMPARE: {"daily_lev1_bp": [0.0] * 10}}
    for label in mod.TEN:
        versions[label] = {"daily_lev1_bp": ten}
    return {"test_start_day": "2026-11-28", "versions": versions}


# {
#   "責務": {"test_december_summary_uses_only_december_days": "12月の日だけを数え、差の区間を出す"},
#   "引数": {},
#   "戻り値": []
# }
def test_december_summary_uses_only_december_days():
    mod = load_script()
    summary = mod.december_summary(synthetic_result(mod), dt.date(2026, 12, 1))
    assert summary["december_days"] == 7
    assert summary["traded_days"][mod.BASE] == 1
    # 動8は10版の一つでもあるため、12月の全7日で取引がある(合成データの値は10版と同じ)
    assert summary["traded_days"][mod.COMPARE] == 7
    # 差は [1, 2, 2, 2, 2, 2, 2] の平均 13/7
    assert summary["ten_mean_minus_base_bp"]["estimate"] == pytest.approx(13 / 7)


# {
#   "責務": {"test_december_summary_rejects_missing_version": "10版の一部が無い結果はValueError"},
#   "引数": {},
#   "戻り値": []
# }
def test_december_summary_rejects_missing_version():
    mod = load_script()
    result = synthetic_result(mod)
    del result["versions"][mod.TEN[-1]]
    with pytest.raises(ValueError):
        mod.december_summary(result, dt.date(2026, 12, 1))


# {
#   "責務": {"test_december_summary_stops_at_year_end": "12月の上限は1月1日未満。1月は数えない"},
#   "引数": {},
#   "戻り値": []
# }
def test_december_summary_stops_at_year_end():
    mod = load_script()
    result = synthetic_result(mod)
    # 2026-11-28から50日分にして、2027年1月の日を含める(12月は31日)
    for _label, version in result["versions"].items():
        version["daily_lev1_bp"] = [1.0] * 50
    summary = mod.december_summary(result, dt.date(2026, 12, 1))
    assert summary["december_days"] == 31


# {
#   "責務": {"test_december_summary_rejects_length_mismatch": "版の長さが違う結果はValueError"},
#   "引数": {},
#   "戻り値": []
# }
def test_december_summary_rejects_length_mismatch():
    mod = load_script()
    result = synthetic_result(mod)
    result["versions"][mod.TEN[0]]["daily_lev1_bp"] = [2.0] * 9
    with pytest.raises(ValueError):
        mod.december_summary(result, dt.date(2026, 12, 1))


# {
#   "責務": {"test_december_summary_rejects_no_december_days": "12月の日が0件の結果はValueError"},
#   "引数": {},
#   "戻り値": []
# }
def test_december_summary_rejects_no_december_days():
    mod = load_script()
    result = synthetic_result(mod)
    # 結果は11月28日から12月7日まで。12月を2027年にずらすと12月の日が0件になる
    with pytest.raises(ValueError):
        mod.december_summary(result, dt.date(2027, 12, 1))


# {
#   "責務": {"test_december_summary_reports_trade_days_for_all_ten": "10版と基準1の取引日数を出す"},
#   "引数": {},
#   "戻り値": []
# }
def test_december_summary_reports_trade_days_for_all_ten():
    mod = load_script()
    summary = mod.december_summary(synthetic_result(mod), dt.date(2026, 12, 1))
    expected = {mod.BASE, mod.COMPARE, *mod.TEN}
    assert set(summary["traded_days"]) == expected
