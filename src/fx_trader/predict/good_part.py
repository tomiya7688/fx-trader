"""good-part-combination（cost_abstain）の組み合わせ規則を置くモジュール。"""

import statistics
from collections.abc import Sequence


# {
#   "責務": "発見期間の往復費用から、cost_abstainの閾値（中央値）を求める",
#   "処理": "渡された発見期間の費用だけの中央値を返す。検証期間の値は受け取らない",
#   "引数": {"discovery_costs_bp": "発見期間の往復費用（bp）の列。空でないこと"},
#   "戻り値": "発見期間費用の中央値（bp）",
#   "エラー": {"ValueError": "discovery_costs_bp が空のとき"},
#   "補足": "中央値は発見期間の値だけから決まるため、未来のデータを使わない"
# }
def cost_abstain_threshold(discovery_costs_bp: Sequence[float]) -> float:
    # 空の発見期間では中央値が定まらないので、先に例外にする
    if len(discovery_costs_bp) == 0:
        raise ValueError("発見期間の費用が空です")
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
#   "エラー": {},
#   "補足": "閾値と同じ費用は許可する。空の入力は空リストを返す"
# }
def cost_abstain_mask(costs_bp: Sequence[float], threshold_bp: float) -> list[bool]:
    # 閾値以下（同値を含む）のバーだけを取引可能にする
    return [cost <= threshold_bp for cost in costs_bp]
