"""決済日の建玉を、前の日までの揺れで決める部品です。判断の日の lag 日前以前の値だけを使います。"""

import numpy as np


# {
#   "責務": {"vol_and_target": "指定の日ごとに、直近の揺れと、その時点までの揺れの中央値を返す"},
#   "引数": {
#     "days": "値のある日番号(昇順)", "close": "値", "query": "判断の日番号",
#     "window": "揺れを測る変化の本数", "rows": "目安の中央値を取る揺れの本数",
#     "lag": "使う値の遅れの日数"
#   },
#   "戻り値": ["揺れの配列。値が足りない日はNaN", "目安の配列。同じ日はNaN"]
# }
def vol_and_target(
    days: np.ndarray, close: np.ndarray, query: np.ndarray, window: int, rows: int, lag: int
) -> tuple[np.ndarray, np.ndarray]:
    change = np.diff(np.log(close))
    # rolled[i] は close[i + window] までの値で作った揺れ
    rolled = np.lib.stride_tricks.sliding_window_view(change, window).std(axis=1, ddof=1)
    vol = np.full(len(query), np.nan)
    target = np.full(len(query), np.nan)
    last = np.searchsorted(days, query - lag, side="right") - 1
    for k, i in enumerate(last):
        end = i - window + 1
        if end >= rows:
            vol[k] = rolled[end - 1]
            target[k] = np.median(rolled[end - rows : end])
    return vol, target


# {
#   "責務": {"size_weights": "目安と揺れの比の累乗を、上下で止めた倍率にする"},
#   "引数": {
#     "vol": "揺れ", "target": "目安", "power": "累乗", "low": "下の限度", "high": "上の限度"
#   },
#   "戻り値": {"w": "倍率。値が無い日は1"}
# }
def size_weights(
    vol: np.ndarray, target: np.ndarray, power: float, low: float, high: float
) -> np.ndarray:
    ratio = np.divide(target, vol, out=np.ones(len(vol)), where=vol > 0)
    return np.nan_to_num(np.clip(ratio**power, low, high), nan=1.0)


# {
#   "責務": {"lot_leverage": "最小の注文の単位へ切り下げた、実際の倍率を返す"},
#   "引数": {"lev": "狙う倍率", "equity": "元手の円", "price": "1ドルの円", "unit": "注文の単位"},
#   "戻り値": {"out": "切り下げた建玉の円を元手で割った値"}
# }
def lot_leverage(lev: np.ndarray, equity: float, price: np.ndarray, unit: int) -> np.ndarray:
    units = np.floor(lev * equity / price / unit) * unit
    return units * price / equity


# {
#   "責務": {"day_group": "月の中の日にちを、区切りの日で組の番号にする"},
#   "引数": {"dom": "日にち", "edges": "次の組が始まる日にち(昇順)"},
#   "戻り値": {"group": "0からの組の番号"}
# }
def day_group(dom: np.ndarray, edges: tuple[int, ...]) -> np.ndarray:
    return np.searchsorted(np.asarray(edges), dom, side="right")


# {
#   "責務": {"group_t": "組とほかの平均の差のt値の、全部の組の最大を返す"},
#   "引数": {"x": "値", "group": "組の番号"},
#   "戻り値": {"out": "t値の絶対値の最大"},
#   "エラー": "組かほかが2件未満、または標準誤差が0か非数の時は ValueError"
# }
def group_t(x: np.ndarray, group: np.ndarray) -> float:
    out = 0.0
    for name in np.unique(group):
        a, b = x[group == name], x[group != name]
        if len(a) < 2 or len(b) < 2:
            raise ValueError("組とほかは、どちらも2件以上が必要です")
        se = np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
        if not se > 0:
            raise ValueError("標準誤差が計算できない組があります")
        out = max(out, abs(a.mean() - b.mean()) / se)
    return float(out)


# {
#   "責務": {"group_p": "組の差の最大が、組の札を並べ替えても出る確率を返す"},
#   "引数": {"x": "値", "group": "組の番号", "paths": "並べ替えの回数", "seed": "乱数の種"},
#   "戻り値": {"p": "全部の組の最大で数えた確率"}
# }
def group_p(x: np.ndarray, group: np.ndarray, paths: int, seed: int) -> float:
    rng = np.random.default_rng(seed)
    real = group_t(x, group)
    hits = sum(group_t(x, rng.permutation(group)) >= real for _ in range(paths))
    return float((1 + hits) / (1 + paths))
