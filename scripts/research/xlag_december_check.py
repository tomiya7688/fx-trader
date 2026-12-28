# {
#   "責務": {"xlag_december_check": "判定の結果JSONから、12月の同じ日だけで10版の平均と基準1の差の95%区間を出し、取引の有無を確かめる"},
#   "補足": [
#     "日付の軸は test_start_day から1日ずつ。全版が同じ軸(同じ長さ・同じ日)の日次系列を持つ",
#     "10版の名前は docs/reports/r10-model-zoo.md の10版(動1・2・4・5・7〜12。動10は分位0.4)に合わせる",
#     "区間は stationary_bootstrap_ci(平均ブロック10日、再抽出2000回、seed 0)で出す"
#   ]
# }
import argparse
import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np

from fx_trader.analysis.inference_overfit import stationary_bootstrap_ci

BASE = "基準1:偏差24bp以上の固定の規則"
COMPARE = "動8:中央値の目的(絶対誤差)"
TEN = (
    "動1:ExtraTrees(全銘柄)",
    "動2:ヒストグラムGBDT(全銘柄)",
    "動4:ExtraTrees(銘柄別)",
    "動5:ヒストグラムGBDT(銘柄別)",
    "動7:2段(確率×値幅)",
    "動8:中央値の目的(絶対誤差)",
    "動9:Huber風(目的の幅を20bpに制限)",
    "動10:分位0.4",
    "動11:中央値(銘柄別)",
    "動12:中央値(大きい木)",
)


# {
#   "責務": {"december_summary": "12月の同じ日だけで、10版の平均と基準1の差の区間と、取引の有無を出す"},
#   "処理": [
#     "必要なラベルが結果に全部あるかを確かめ、無ければ ValueError にする",
#     "全版の日次の長さが基準1と同じかを確かめ、違えば ValueError にする",
#     "日付の軸を test_start_day から作り、first_december 以上・翌年1月1日未満の日の位置を求める",
#     "12月の日が0件なら ValueError にする",
#     "10版の日次損益を日ごとに平均し、基準1との差の系列を作る",
#     "差の系列に定常ブートストラップの区間を付け、10版と基準1の12月の損益が0でない日数を数える"
#   ],
#   "引数": {
#     "result": "xlag_ev_run.py の出力JSON(辞書)",
#     "first_december": "12月の最初の日"
#   },
#   "戻り値": ["12月の日数、取引のある日数、10版平均と基準1の差の区間を含む辞書"]
# }
def december_summary(result: dict, first_december: dt.date) -> dict:
    versions = result["versions"]
    wanted = [BASE, COMPARE, *TEN]
    absent = [label for label in wanted if label not in versions]
    if absent:
        raise ValueError(f"結果に無いラベルがあります: {absent}")
    series = {label: np.asarray(versions[label]["daily_lev1_bp"], dtype=float) for label in wanted}
    size = series[BASE].size
    bad_lengths = [label for label in wanted if series[label].size != size]
    if bad_lengths:
        raise ValueError(f"日次の長さが基準1と違います: {bad_lengths}")
    start = dt.date.fromisoformat(result["test_start_day"])
    days = [start + dt.timedelta(days=i) for i in range(size)]
    next_year = dt.date(first_december.year + 1, 1, 1)
    picked = np.array([first_december <= day < next_year for day in days])
    if int(picked.sum()) == 0:
        raise ValueError(f"12月の日が0件です: {first_december} 以降の日がありません")
    ten_mean = np.mean([series[label] for label in TEN], axis=0)[picked]
    diff = ten_mean - series[BASE][picked]
    interval = stationary_bootstrap_ci(diff, mean_block=10.0, b=2000, level=0.95, seed=0)
    return {
        "december_days": int(picked.sum()),
        "traded_days": {
            label: int((series[label][picked] != 0).sum()) for label in (BASE, COMPARE, *TEN)
        },
        "ten_mean_minus_base_bp": interval,
    }


# {
#   "責務": {"main": "判定の結果JSONを読み、12月の要約を表示する。候補か基準1に取引が無い時は終了コード1にする"},
#   "処理": [
#     "引数の結果JSONを読む",
#     "12月の要約を作って表示する",
#     "候補(動8)か基準1の12月の取引日が0なら終了コード1にする"
#   ],
#   "引数": [],
#   "戻り値": []
# }
def main() -> None:
    parser = argparse.ArgumentParser(description="12月の判定の要約を出します")
    parser.add_argument("--result", type=Path, required=True)
    parser.add_argument("--first-december", type=dt.date.fromisoformat, default="2026-12-01")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    result = json.loads(args.result.read_text(encoding="utf-8"))
    summary = december_summary(result, args.first_december)
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    # 終了条件は手順書どおり、候補(動8)と基準1の2版だけ(他の版の取引日は表示のみ)
    gate = (BASE, COMPARE)
    if min(summary["traded_days"][label] for label in gate) == 0:
        print("12月に取引のある日が0の版があります(動8か基準1)")
        sys.exit(1)


if __name__ == "__main__":
    main()
