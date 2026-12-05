"""キャリーを持たない局面の印を、前の日までの値で作る部品と、印をずらす帰無です。"""

from collections.abc import Callable

import numpy as np


# {
#   "責務": {"below_mean": "遅れの日の値が、その日までのwindow行の平均より下かを返す"},
#   "引数": {"values": "日の順の値", "window": "平均の行数", "lag": "使う値の遅れの行数"},
#   "戻り値": {"flag": "下ならTrue。値が足りない日はFalse"}
# }
def below_mean(values: np.ndarray, window: int, lag: int) -> np.ndarray:
    flag = np.zeros(len(values), dtype=bool)
    for t in range(window - 1 + lag, len(values)):
        past = values[t - lag - window + 1 : t - lag + 1]
        flag[t] = past[-1] < past.mean()
    return flag


# {
#   "責務": {"jump_top": "change行の上げ幅が、直前のwindow行の上げ幅の上位にある日の印を返す"},
#   "引数": {
#     "values": "日の順の値", "change": "上げ幅を測る行数", "window": "比べる過去の行数",
#     "quantile": "しきいの分位", "lag": "使う値の遅れの行数"
#   },
#   "戻り値": {"flag": "上位ならTrue。値が足りない日はFalse"}
# }
def jump_top(values: np.ndarray, change: int, window: int, quantile: float, lag: int) -> np.ndarray:
    delta = np.full(len(values), np.nan)
    delta[change:] = values[change:] - values[:-change]
    flag = np.zeros(len(values), dtype=bool)
    for t in range(change + window + lag, len(values)):
        now = delta[t - lag]
        past = delta[t - lag - window : t - lag]
        flag[t] = now > 0 and now >= np.nanquantile(past, quantile)
    return flag


# {
#   "責務": {"asof": "指定の日以前の最後の値を返す"},
#   "引数": {"days": "値のある日番号(昇順)", "values": "値", "query": "知りたい日番号"},
#   "戻り値": {"out": "値の配列。以前の値が無い日はNaN"}
# }
def asof(days: np.ndarray, values: np.ndarray, query: np.ndarray) -> np.ndarray:
    pos = np.searchsorted(days, query, side="right") - 1
    return np.where(pos >= 0, values[np.maximum(pos, 0)], np.nan)


# {
#   "責務": {"shift_p": "印を円環でずらした全部の版のうち、得が実際以上になる割合を返す"},
#   "引数": {
#     "off": "持たない日の印", "gain": "印を受けて得を返す関数", "min_shift": "最小のずれの行数"
#   },
#   "戻り値": {"p": "片側の確率(実際の版を分子と分母に1つ足す)"}
# }
def shift_p(off: np.ndarray, gain: Callable[[np.ndarray], float], min_shift: int) -> float:
    real = gain(off)
    null = [gain(np.roll(off, k)) for k in range(min_shift, len(off) - min_shift + 1)]
    return float((1 + sum(g >= real for g in null)) / (1 + len(null)))


# {
#   "責務": {"tilt_weights": "建てる日の平均を1にそろえた、局面で傾けた大きさの倍率を返す"},
#   "処理": ["平均は期間の全体でそろえるので、探索の比較だけに使う(その時点では分からない)"],
#   "引数": {"flag": "局面の印", "event": "建てる日の印", "ratio": "印の日/他の日の大きさの比"},
#   "戻り値": {"w": "日ごとの大きさの倍率"}
# }
def tilt_weights(flag: np.ndarray, event: np.ndarray, ratio: float) -> np.ndarray:
    w = np.where(flag, ratio, 1.0)
    mean = w[event].mean() if event.any() else 0.0
    return w / mean if mean > 0 else np.ones(len(w))


# {
#   "責務": {"swap_part": "キャリーの日の割合のうち、金利差から取り分を引いた持ち越しの分を返す"},
#   "引数": {"day": "日番号(昇順)", "diff": "各行の金利差(年率の割合)", "markup": "取り分(年率)"},
#   "戻り値": {"out": "前の行の金利差と暦日の間隔で作る割合。最初の行と欠けた日は0"}
# }
def swap_part(day: np.ndarray, diff: np.ndarray, markup: float) -> np.ndarray:
    out = np.zeros(len(day))
    out[1:] = (diff[:-1] - markup) * np.diff(day) / 365
    return np.nan_to_num(out)


# {
#   "責務": {"grid_gap": "比を掛けた値が刻みから外れる幅の、始まりの値の総当たりでの最小を返す"},
#   "引数": {
#     "ratio": "始まりの値に対する比の列", "start": "始まりの値の候補", "unit": "公表の刻み"
#   },
#   "戻り値": {"gap": "最も外れた行の幅(刻みを1とする)の、候補の中の最小"}
# }
def grid_gap(ratio: np.ndarray, start: np.ndarray, unit: float) -> float:
    worst = np.zeros(len(start))
    for k in ratio:
        v = start * k / unit
        worst = np.maximum(worst, np.abs(v - np.round(v)))
    return float(worst.min())


# {
#   "責務": {"pnl_parts": "選んだ日の持ち高の損益を、費用の前(持ち越しと値動き)と費用に分ける"},
#   "引数": {"held": "持つ印か大きさ", "daily": "持ち続けた日の割合", "swap": "持ち越しの割合",
#     "net": "費用後の日の割合", "sel": "選ぶ日の印"},
#   "戻り値": {"out": "割合の合計と、持つ日の割合"}
# }
def pnl_parts(
    held: np.ndarray, daily: np.ndarray, swap: np.ndarray, net: np.ndarray, sel: np.ndarray
) -> dict:
    gross = float((held * daily)[sel].sum())
    carried = float((held * swap)[sel].sum())
    total = float(net[sel].sum())
    return {
        "持つ日の割合": float((held[sel] > 0).mean()),
        "費用の前": gross,
        "持ち越し": carried,
        "値動き": gross - carried,
        "費用": total - gross,
        "差し引き": total,
    }


# {
#   "責務": {"recent_masks": "最後の日から暦日で数える直近の窓の印を返す"},
#   "引数": {"day": "日番号(昇順)", "lengths": "窓の暦日の長さ"},
#   "戻り値": {"masks": "recent<長さ> ごとの印"}
# }
def recent_masks(day: np.ndarray, lengths: tuple[int, ...] = (730, 365, 180, 90)) -> dict:
    return {f"recent{n}": day > day[-1] - n for n in lengths}


# {
#   "責務": {"granted_yen": "固定の建玉で買いを持った時の、業者の付与の合計の円を返す"},
#   "引数": {"buy": "付与ごとの1万通貨あたりの円", "price": "付与ごとの円の値", "stake": "建玉円"},
#   "戻り値": {"yen": "円"},
#   "エラー": "値段が正の有限値でない時は ValueError"
# }
def granted_yen(buy: np.ndarray, price: np.ndarray, stake: float) -> float:
    if not (np.isfinite(price).all() and (price > 0).all()):
        raise ValueError("値段は正の有限値が必要です")
    return float(np.sum(buy / 10_000 * stake / price))


# {
#   "責務": {"_window_sums": "暦日の長さの満の窓の合計を、終わりの日の順に返す"},
#   "引数": {"day": "日番号(昇順、飛びがあってよい)", "x": "日の値", "length": "窓の暦日の長さ"},
#   "戻り値": {"sums": "合計の配列"},
#   "エラー": "データが窓より短い時は ValueError"
# }
def _window_sums(day: np.ndarray, x: np.ndarray, length: int) -> np.ndarray:
    span = int(day[-1] - day[0]) + 1
    if span < length:
        raise ValueError("データが窓の長さに足りません")
    daily = np.zeros(span)
    daily[day - day[0]] = x
    total = np.r_[0.0, np.cumsum(daily)]
    return total[length:] - total[:-length]


# {
#   "責務": {"window_rank": "最後の暦日の窓の合計が、同じ長さの全部の窓のどこにあるかを返す"},
#   "引数": {"day": "日番号(昇順、飛びがあってよい)", "x": "日の値", "length": "窓の暦日の長さ"},
#   "戻り値": {"out": "最後の合計、窓の数、下回る割合、負の割合、重ならない窓の数"},
#   "エラー": "データが窓より短い時は ValueError"
# }
def window_rank(day: np.ndarray, x: np.ndarray, length: int) -> dict:
    sums = _window_sums(day, x, length)
    span = len(sums) + length - 1
    last = sums[-1]
    return {
        "最後の合計": float(last),
        "窓の数": len(sums),
        "下回る割合": float((sums < last - 1e-12).mean()),
        "負の割合": float((sums < 0).mean()),
        "重ならない窓の数": span // length,
    }


# {
#   "責務": {"after_strong": "最後の窓以上に強い過去の窓の、最後の窓と重ならない次の窓を集める"},
#   "引数": {"day": "日番号(昇順、飛びがあってよい)", "x": "日の値", "length": "窓の暦日の長さ"},
#   "戻り値": {"out": "回数、次の窓の平均、負の割合、長さより離れて始まる別々のまとまりの数"},
#   "エラー": "データが窓より短い時は ValueError"
# }
def after_strong(day: np.ndarray, x: np.ndarray, length: int) -> dict:
    sums = _window_sums(day, x, length)
    # 次の窓が直近の窓と日を共有しない開始日だけを数える(共有すると直近の強さが次の窓に混ざる)
    head = sums[: max(len(sums) - 2 * length, 0)]
    pick = np.flatnonzero(head >= sums[-1] - 1e-12)
    if len(pick) == 0:
        return {"回数": 0, "次の窓の平均": None, "次の窓が負の割合": None, "別々のまとまり": 0}
    after = sums[pick + length]
    return {
        "回数": len(pick),
        "次の窓の平均": float(after.mean()),
        "次の窓が負の割合": float((after < 0).mean()),
        "別々のまとまり": int(1 + (np.diff(pick) > length).sum()),
    }
