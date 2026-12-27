# ruff: noqa: E501
# {
#   "責務": {"test_judge_criteria": "前向きの記録の判定の基準(config/holding_fx_forward.toml の [judge])が事前登録の通りに固定されていることを確かめる"},
#   "処理": ["設定の [judge] の項目と期間の順序を確かめる", "版1の基準値から導く合格の数値が一致するかを確かめる"],
#   "引数": {},
#   "戻り値": ["[]"],
#   "副作用": ["設定ファイルを読み取るだけ", "価格データは読まない"],
#   "補足": ["判定の数値を変える時は、この検査と事前登録の検証記録を同じ作業で更新する"]
# }
from __future__ import annotations

import datetime as dt
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


# {
#   "責務": {"load_judge": "前向きの記録の設定から [judge] の節と開始日を読む"},
#   "処理": ["設定ファイルを読む", "[judge] の節と開始日の文字列を返す"],
#   "引数": {},
#   "戻り値": ["([judge] の辞書, 開始日の文字列)"]
# }
def load_judge() -> tuple[dict, str]:
    cfg = tomllib.loads((ROOT / "config" / "holding_fx_forward.toml").read_text(encoding="utf-8"))
    return cfg["judge"], cfg["start"]


def test_judge_dates_follow_start_and_capital():
    judge, start = load_judge()
    start_day = dt.date.fromisoformat(start)
    stage1 = dt.date.fromisoformat(judge["stage1_date"])
    stage2 = dt.date.fromisoformat(judge["stage2_date"])
    assert start_day < stage1 < stage2
    # 1回目は2年、2回目は4年(版1の実物の期間4.73年に近い長さ)
    assert abs((stage1 - start_day).days / 365.25 - 2.0) < 0.02
    assert abs((stage2 - start_day).days / 365.25 - 4.0) < 0.02
    assert judge["capital_yen"] == 100000
    assert judge["stage1_min_total_yen"] == 0


def test_pass_numbers_derive_from_baseline():
    judge, _ = load_judge()
    per_year = judge["baseline_total_yen"] / judge["baseline_years"]
    # 合格の年率は版1の見込みの半分、下げの上限は版1の最大下落の2倍
    assert abs(judge["baseline_yen_per_year"] - per_year) < 1.0
    assert judge["pass_min_yen_per_year"] == round(per_year * 0.5)
    assert judge["pass_max_drawdown_yen"] == judge["baseline_max_drawdown_yen"] * 2
    assert judge["baseline_total_yen"] == 22754
    assert judge["baseline_max_drawdown_yen"] == 7195
