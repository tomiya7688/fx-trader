# {
#   "責務": {"indicators": "価格の配列から、各位置までの値だけを使う指標を計算する"},
#   "補足": ["出力は入力と同じ長さで、必要な本数がない先頭はnanです"]
# }
from collections.abc import Callable
from itertools import accumulate

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from numpy.typing import ArrayLike


# {
#   "責務": {"sma": "直近n本の単純移動平均を返す"},
#   "処理": ["区間ごとに平均、最大、最小を求める", "値が一定の区間はその値にする"],
#   "引数": {"x": "値の列", "n": "本数(1以上)"},
#   "戻り値": {"out": "単純移動平均。有効なのは位置n-1から"}
# }
def sma(x: ArrayLike, n: int) -> np.ndarray:
    values = _floats(x)
    low = _rolling(values, n, np.min)
    # 一定の区間は、平均の丸め誤差を残さない
    return np.where(low == _rolling(values, n, np.max), low, _rolling(values, n, np.mean))


# {
#   "責務": {"ema": "指数移動平均を返す"},
#   "処理": ["係数2/(n+1)で平滑化する"],
#   "引数": {"x": "値の列。先頭のnanは飛ばす", "n": "本数(1以上)"},
#   "戻り値": {"out": "指数移動平均。有効なのは最初の有効な値から数えてn本目から"}
# }
def ema(x: ArrayLike, n: int) -> np.ndarray:
    return _smooth(_floats(x), n, 2 / (n + 1))


# {
#   "責務": {"rsi": "Wilderの平滑化によるRSIを返す"},
#   "処理": [
#     "終値の差を上げ幅と下げ幅に分ける",
#     "それぞれを平滑化する",
#     "上げ幅の割合を百分率にする"
#   ],
#   "引数": {"close": "終値の列", "n": "本数(1以上)"},
#   "戻り値": {"out": "0から100の値。値動きがなければ50。有効なのは位置nから"}
# }
def rsi(close: ArrayLike, n: int) -> np.ndarray:
    delta = _diff(_floats(close))
    gain = _wilder(np.maximum(delta, 0), n)
    loss = _wilder(np.maximum(-delta, 0), n)
    return _ratio(100 * gain, gain + loss, 50.0)


# {
#   "責務": {"atr": "Wilderの平滑化による平均の真の値幅を返す"},
#   "処理": ["真の値幅を求める", "平滑化する"],
#   "引数": {"high": "高値の列", "low": "安値の列", "close": "終値の列", "n": "本数(1以上)"},
#   "戻り値": {"out": "平均の真の値幅。有効なのは位置n-1から"},
#   "補足": ["先頭の足の真の値幅は、高値と安値の差です"]
# }
def atr(high: ArrayLike, low: ArrayLike, close: ArrayLike, n: int) -> np.ndarray:
    return _wilder(_true_range(_floats(high), _floats(low), _floats(close)), n)


# {
#   "責務": {"macd": "MACDの線、合図の線、差を返す"},
#   "処理": [
#     "短い指数移動平均から長い指数移動平均を引く",
#     "その線を指数移動平均して合図の線にする",
#     "線と合図の線の差を求める"
#   ],
#   "引数": {
#     "close": "終値の列", "fast": "短い本数", "slow": "長い本数(fastより大きい)",
#     "signal": "合図の線の本数"
#   },
#   "戻り値": [
#     "MACDの線。有効なのは位置slow-1から",
#     "合図の線。有効なのは位置slow+signal-2から",
#     "線と合図の線の差。有効なのは合図の線と同じ"
#   ]
# }
def macd(
    close: ArrayLike, fast: int = 12, slow: int = 26, signal: int = 9
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    values = _floats(close)
    line = ema(values, fast) - ema(values, slow)
    signal_line = ema(line, signal)
    return line, signal_line, line - signal_line


# {
#   "責務": {"stochastic": "直近n本の値幅の中で、終値がある位置を百分率で返す"},
#   "処理": ["区間の高値と安値を求める", "終値の位置を百分率にする"],
#   "引数": {"high": "高値の列", "low": "安値の列", "close": "終値の列", "n": "本数(1以上)"},
#   "戻り値": {"out": "平滑化しない%K(0から100)。高値と安値が同じなら50。有効なのは位置n-1から"}
# }
def stochastic(high: ArrayLike, low: ArrayLike, close: ArrayLike, n: int) -> np.ndarray:
    return 100 * _range_position(high, low, close, n)


# {
#   "責務": {"bollinger_position": "移動平均からの離れを、標準偏差の2倍を1として返す"},
#   "処理": ["移動平均と母標準偏差を求める", "終値と平均の差を標準偏差の2倍で割る"],
#   "引数": {"close": "終値の列", "n": "本数(1以上)"},
#   "戻り値": {"out": "位置の値。標準偏差が0なら0。有効なのは位置n-1から"}
# }
def bollinger_position(close: ArrayLike, n: int) -> np.ndarray:
    values = _floats(close)
    mean = sma(values, n)
    out = np.full(len(values), np.nan)
    if len(values) >= n:
        # 区間内の位置ごとに足し込み、本数倍の大きさの配列を作らない
        total = np.zeros(len(values) - n + 1)
        for offset in range(n):
            total += (values[offset : offset + len(total)] - mean[n - 1 :]) ** 2
        deviation = np.sqrt(total / n)
        out[n - 1 :] = _ratio(values[n - 1 :] - mean[n - 1 :], 2 * deviation, 0.0)
    return out


# {
#   "責務": {"donchian_position": "直近n本の高値と安値の間で、終値がある位置を返す"},
#   "処理": ["区間の高値と安値を求める", "終値の位置を割合にする"],
#   "引数": {"high": "高値の列", "low": "安値の列", "close": "終値の列", "n": "本数(1以上)"},
#   "戻り値": {"out": "0から1の値。値幅が0なら0.5。有効なのは位置n-1から"}
# }
def donchian_position(high: ArrayLike, low: ArrayLike, close: ArrayLike, n: int) -> np.ndarray:
    return _range_position(high, low, close, n)


# {
#   "責務": {"adx": "流れの強さを表すADXを返す"},
#   "処理": [
#     "上向きと下向きの値動きを求める",
#     "値動きと真の値幅を平滑化し、方向の指数にする",
#     "2つの指数の差の割合を平滑化する"
#   ],
#   "引数": {"high": "高値の列", "low": "安値の列", "close": "終値の列", "n": "本数(1以上)"},
#   "戻り値": {"out": "0から100の値。値動きがなければ0。有効なのは位置2n-1から"}
# }
def adx(high: ArrayLike, low: ArrayLike, close: ArrayLike, n: int) -> np.ndarray:
    highs, lows = _floats(high), _floats(low)
    up = _diff(highs)
    down = -_diff(lows)
    # 大きい方の向きだけを数える
    plus = np.where((up > down) & (up > 0), up, 0.0)
    minus = np.where((down > up) & (down > 0), down, 0.0)
    true_range = _true_range(highs, lows, _floats(close))
    # 差が取れない先頭の足は使わない
    plus[:1] = minus[:1] = true_range[:1] = np.nan
    smoothed_range = _wilder(true_range, n)
    plus_index = _ratio(100 * _wilder(plus, n), smoothed_range, 0.0)
    minus_index = _ratio(100 * _wilder(minus, n), smoothed_range, 0.0)
    spread_index = _ratio(100 * np.abs(plus_index - minus_index), plus_index + minus_index, 0.0)
    return _wilder(spread_index, n)


# {
#   "責務": {"_floats": "入力を小数の配列にする"},
#   "処理": ["float64の配列に変換する"],
#   "引数": {"x": "値の列"},
#   "戻り値": {"values": "float64の配列"}
# }
def _floats(x: ArrayLike) -> np.ndarray:
    return np.asarray(x, dtype=np.float64)


# {
#   "責務": {"_diff": "1つ前との差を、入力と同じ長さで返す"},
#   "処理": ["差を求め、先頭をnanにする"],
#   "引数": {"values": "値の列"},
#   "戻り値": {"delta": "差。先頭はnan"}
# }
def _diff(values: np.ndarray) -> np.ndarray:
    delta = np.full(len(values), np.nan)
    delta[1:] = values[1:] - values[:-1]
    return delta


# {
#   "責務": {"_rolling": "直近n本ごとの集計を、入力と同じ長さで返す"},
#   "処理": ["コピーしない区間の見方を作る", "区間ごとに集計する"],
#   "引数": {"values": "値の列", "n": "本数", "reduce": "axisを指定できる集計の関数"},
#   "戻り値": {"out": "集計の列。先頭n-1本はnan"}
# }
def _rolling(values: np.ndarray, n: int, reduce: Callable[..., np.ndarray]) -> np.ndarray:
    out = np.full(len(values), np.nan)
    if len(values) >= n:
        out[n - 1 :] = reduce(sliding_window_view(values, n), axis=1)
    return out


# {
#   "責務": {"_smooth": "最初のn本の単純平均を初期値にして、指数的に平滑化する"},
#   "処理": [
#     "最初の有効な位置を探す",
#     "最初のn本の平均を初期値にする",
#     "前の値に、差の係数倍を足していく"
#   ],
#   "引数": {"values": "値の列。nanは先頭だけ", "n": "初期値の本数", "alpha": "係数"},
#   "戻り値": {"out": "平滑化した列。初期値より前はnan"}
# }
def _smooth(values: np.ndarray, n: int, alpha: float) -> np.ndarray:
    out = np.full(len(values), np.nan)
    valid = np.flatnonzero(~np.isnan(values))
    if not len(valid) or len(values) - valid[0] < n:
        return out
    seed_end = valid[0] + n
    head = values[valid[0] : seed_end]
    # 先頭との差で平均を取り、一定の値に丸め誤差を残さない
    seed = float(head[0] + np.mean(head - head[0]))
    # 「係数*x + (1-係数)*前の値」と同じ式。値が一定なら前の値のまま変わらない
    smoothed = accumulate(
        memoryview(np.ascontiguousarray(values[seed_end:])),
        lambda previous, value: previous + alpha * (value - previous),
        initial=seed,
    )
    out[seed_end - 1 :] = np.fromiter(smoothed, np.float64, len(values) - seed_end + 1)
    return out


# {
#   "責務": {"_wilder": "Wilderの平滑化をする"},
#   "処理": ["係数1/nで平滑化する"],
#   "引数": {"values": "値の列", "n": "本数"},
#   "戻り値": {"out": "平滑化した列"}
# }
def _wilder(values: np.ndarray, n: int) -> np.ndarray:
    return _smooth(values, n, 1 / n)


# {
#   "責務": {"_true_range": "足ごとの真の値幅を返す"},
#   "処理": ["高値と安値の差、前の終値との差のうち、最も大きい値を取る"],
#   "引数": {"high": "高値の列", "low": "安値の列", "close": "終値の列"},
#   "戻り値": {"true_range": "真の値幅。先頭は高値と安値の差"}
# }
def _true_range(high: np.ndarray, low: np.ndarray, close: np.ndarray) -> np.ndarray:
    out = high - low
    previous = close[:-1]
    out[1:] = np.maximum.reduce([out[1:], np.abs(high[1:] - previous), np.abs(low[1:] - previous)])
    return out


# {
#   "責務": {"_ratio": "0での割り算を避けて割る"},
#   "処理": ["分母が0の位置は指定の値にする"],
#   "引数": {"numerator": "分子", "denominator": "分母", "when_zero": "分母が0の時の値"},
#   "戻り値": {"out": "比。分母がnanの位置はnan"}
# }
def _ratio(numerator: np.ndarray, denominator: np.ndarray, when_zero: float) -> np.ndarray:
    out = np.full(len(denominator), when_zero)
    np.divide(numerator, denominator, out=out, where=denominator != 0)
    return out


# {
#   "責務": {"_range_position": "直近n本の安値を0、高値を1とした終値の位置を返す"},
#   "処理": ["区間の高値と安値を求める", "値幅で割る"],
#   "引数": {"high": "高値の列", "low": "安値の列", "close": "終値の列", "n": "本数"},
#   "戻り値": {"out": "0から1の位置。値幅が0なら0.5。先頭n-1本はnan"}
# }
def _range_position(high: ArrayLike, low: ArrayLike, close: ArrayLike, n: int) -> np.ndarray:
    top = _rolling(_floats(high), n, np.max)
    bottom = _rolling(_floats(low), n, np.min)
    return _ratio(_floats(close) - bottom, top - bottom, 0.5)
