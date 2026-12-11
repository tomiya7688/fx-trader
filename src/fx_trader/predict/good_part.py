"""good-part-combination（cost_abstain）の組み合わせ規則を置くモジュール。"""

import math
import statistics
from collections.abc import Sequence


# {
#   "責務": "費用の列にNaN・無限大が無いことを確かめ、あれば例外にする",
#   "処理": "各値を有限かどうかで調べ、1つでも有限でなければ ValueError を上げる",
#   "引数": {"values": "検査する費用（bp）の列"},
#   "戻り値": [],
#   "エラー": {"ValueError": "NaN または無限大を含むとき"},
#   "補足": "負の費用は maker の手数料の受け取りなので拒否しない"
# }
def _require_finite(values: Sequence[float]) -> None:
    # 有限でない値が混じると中央値や比較が意味を失うので、先に止める
    for value in values:
        if not math.isfinite(value):
            raise ValueError("費用に NaN または無限大は使えません")


# {
#   "責務": "発見期間の往復費用から、cost_abstainの閾値（中央値）を求める",
#   "処理": "渡された発見期間の費用だけの中央値を返す。検証期間の値は受け取らない",
#   "引数": {"discovery_costs_bp": "発見期間の往復費用（bp）の列。空でないこと"},
#   "戻り値": "発見期間費用の中央値（bp）",
#   "エラー": {"ValueError": "discovery_costs_bp が空のとき、またはNaN・無限大を含むとき"},
#   "補足": "中央値は発見期間の値だけから決まるため、未来のデータを使わない。負の費用は拒否しない"
# }
def cost_abstain_threshold(discovery_costs_bp: Sequence[float]) -> float:
    # 空の発見期間では中央値が定まらないので、先に例外にする
    if len(discovery_costs_bp) == 0:
        raise ValueError("発見期間の費用が空です")
    # NaN・無限大が混じると中央値が意味を失うので拒否する
    _require_finite(discovery_costs_bp)
    # statistics.median は偶数個のとき中央の2値の平均を返す
    return float(statistics.median(discovery_costs_bp))


# {
#   "責務": "各バーの往復費用が閾値以下かを判定し、取引してよいバーを示すマスクを作る",
#   "処理": "費用が閾値以下ならTrue、超えるならFalseとして、入力と同じ長さのリストを返す",
#   "引数": {
#     "costs_bp": "各バーの往復費用（bp）の列",
#     "threshold_bp": "cost_abstain_threshold で求めた閾値（bp）"
#   },
#   "戻り値": "各バーの取引可否（True=取引してよい）のリスト。入力と同じ長さ",
#   "エラー": {"ValueError": "費用の列、または閾値がNaN・無限大のとき"},
#   "補足": "閾値と同じ費用は許可する。空の入力は空リストを返す。負の費用は拒否しない"
# }
def cost_abstain_mask(costs_bp: Sequence[float], threshold_bp: float) -> list[bool]:
    # 閾値が有限でないと比較の結果が意味を失うので、先に拒否する
    if not math.isfinite(threshold_bp):
        raise ValueError("閾値に NaN または無限大は使えません")
    _require_finite(costs_bp)
    # 閾値以下（同値を含む）のバーだけを取引可能にする
    return [cost <= threshold_bp for cost in costs_bp]
