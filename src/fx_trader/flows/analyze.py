"""勝ち負けを、期間、条件、時刻に分けて見ます。"""

from statistics import NormalDist

import numpy as np


# {
#   "責務": {"summary": "取引の列を、取引ごとと日ごとの成績にする"},
#   "処理": [
#     "日ごとに損益を足す",
#     "取引の平均と勝率、日の勝率、日のシャープ、t値、最悪の日、最大の落ち込みを求める"
#   ],
#   "引数": {"days": "取引の日の番号", "values": "取引の損益(bp)"},
#   "戻り値": {"found": "成績の辞書。取引が無ければnだけ"}
# }
def summary(days: np.ndarray, values: np.ndarray) -> dict:
    keep = np.isfinite(values)
    days, values = days[keep], values[keep]
    if values.size == 0:
        return {"n": 0, "days": 0}
    unique, place = np.unique(days, return_inverse=True)
    daily = np.bincount(place, weights=values, minlength=unique.size)
    spread = daily.std(ddof=1) if daily.size > 1 else 0.0
    total = np.cumsum(daily)
    return {
        "n": int(values.size),
        "days": int(daily.size),
        "mean": float(values.mean()),
        "hit": float((values > 0).mean()),
        "day_win": float((daily > 0).mean()),
        "day_sharpe": float(daily.mean() / spread) if spread > 0 else 0.0,
        "t": float(daily.mean() / spread * np.sqrt(daily.size)) if spread > 0 else 0.0,
        "total": float(total[-1]),
        "worst_day": float(daily.min()),
        "max_drawdown": float((np.maximum.accumulate(np.maximum(total, 0)) - total).max()),
    }


# {
#   "責務": {"condition_table": "建てる前の値で区切り、期間ごとの成績を出す"},
#   "処理": [
#     "発見の期間の分位点で区切りを決める",
#     "同じ区切りを全部の期間へ当て、件数、平均、t値、勝率を出す"
#   ],
#   "引数": {
#     "feature": "条件の値", "net": "損益", "period": "期間の名前の列",
#     "discovery": "区切りを決める期間の名前", "bins": "区切りの数"
#   },
#   "戻り値": {"found": "区切りと、区切りごとの行"}
# }
def condition_table(
    feature: np.ndarray, net: np.ndarray, period: np.ndarray, discovery: str, bins: int = 3
) -> dict:
    usable = np.isfinite(feature) & np.isfinite(net)
    base = feature[usable & (period == discovery)]
    if base.size < bins:
        return {"cuts": [], "rows": []}
    cuts = np.quantile(base, np.arange(1, bins) / bins)
    group = np.searchsorted(cuts, feature, side="right")
    rows = []
    for b in range(bins):
        row = {"bin": b}
        for name in dict.fromkeys(period.tolist()):
            part = net[usable & (group == b) & (period == name)]
            cell = {"n": int(part.size)}
            if part.size > 1:
                spread = part.std(ddof=1)
                cell["mean"] = float(part.mean())
                cell["hit"] = float((part > 0).mean())
                cell["t"] = float(part.mean() / spread * np.sqrt(part.size)) if spread else 0.0
            row[name] = cell
        rows.append(row)
    return {"cuts": [float(c) for c in cuts], "rows": rows}


# {
#   "責務": {"best_window": "基準の前後の動きから、発見の日だけで入りと出を選ぶ"},
#   "処理": [
#     "長さの範囲に入る入りと出の組ごとに、日の動きの平均とt値を出す",
#     "t値の絶対値が最も大きい組を選び、平均の符号を向きにする"
#   ],
#   "引数": {
#     "path": "日×ずれの中値の動き(bp)", "offsets": "ずれ(分)", "mask": "選ぶのに使う日",
#     "min_len": "最短の保有(分)", "max_len": "最長の保有(分)"
#   },
#   "戻り値": {"found": "entry、exit、side、mean、t"}
# }
def best_window(
    path: np.ndarray, offsets: np.ndarray, mask: np.ndarray, min_len: int, max_len: int
) -> dict:
    part = path[mask]
    best: dict = {"t": 0.0, "entry": None, "exit": None, "side": 0, "mean": 0.0}
    for i, start in enumerate(offsets):
        for j in range(i + 1, offsets.size):
            if not min_len <= offsets[j] - start <= max_len:
                continue
            move = part[:, j] - part[:, i]
            move = move[np.isfinite(move)]
            if move.size < 30 or move.std() == 0:
                continue
            t = move.mean() / move.std(ddof=1) * np.sqrt(move.size)
            if abs(t) > abs(best["t"]):
                best = {
                    "t": float(t),
                    "entry": int(start),
                    "exit": int(offsets[j]),
                    "side": 1 if t > 0 else -1,
                    "mean": float(abs(move.mean())),
                }
    return best


# {
#   "責務": {"bonferroni_t": "試した数を考えた時の、必要なt値を返す"},
#   "処理": ["両側5%を試した数で割った点の、標準正規の分位点を返す"],
#   "引数": {"tests": "試した数"},
#   "戻り値": {"t": "t値の境"}
# }
def bonferroni_t(tests: int) -> float:
    return NormalDist().inv_cdf(1 - 0.025 / max(tests, 1))
