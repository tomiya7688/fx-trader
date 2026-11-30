# {
#   "責務": {"signals": "公開されている手法の合図を、足の配列から作る。向きと強さを1つの値で返す"},
#   "補足": [
#     "どの関数も、まとめた足の配列を受け取り、足ごとの値を返す。値が正なら上、負なら下を示す",
#     "足ごとの値は、その足までの値だけから作る。将来の足を使わない",
#     "出力は入力と同じ長さで、必要な本数がない先頭はnan",
#     "出典と版とライセンスは experts.py の EXTERNAL_EXPERTS にある。コードは出典から写さず、",
#     "手法を自分で書き直している。数式と定義だけを出典に合わせる",
#     "値の大きさの単位は手法ごとに違う。experts.py の対応の学習が、ATRを1とした変化へそろえる"
#   ]
# }
from dataclasses import dataclass

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from fx_trader.predict.indicators import atr
from fx_trader.predict.series import Series

_HOUR_MS = 3_600_000
_DAY_MS = 86_400_000
_TINY = 1e-12


# {
#   "責務": {"SignalSettings": "手法ごとの本数や倍率の初期値を保持する。値は出典の標準"},
#   "フィールド": {
#     "bar_min": "足をまとめる分", "atr_bars": "ATRの本数",
#     "slope_bars": "回帰の傾きの本数(Qlib Alpha158のBETA20)",
#     "st_period": "Supertrendの本数", "st_mult": "Supertrendの倍率",
#     "ibs_bars": "IBSを平均する本数", "candle_avg": "ローソク足の大きさの平均を取る本数",
#     "candle_context": "反転の足の前の流れを見る本数",
#     "tsmom_lookbacks": "時系列モメンタムの見る本数の一覧", "tsmom_vol_bars": "変動を測る本数",
#     "vr_window": "分散比を測る本数", "vr_q": "分散比の間隔(本数)",
#     "ac_window": "自己相関を測る本数",
#     "range_from_h": "範囲の開始(UTCの時)",
#     "range_to_h": "範囲の終わりで、抜けを見る開始(UTCの時)",
#     "active_to_h": "抜けを見る終わり(UTCの時)", "min_range_share": "範囲に必要な足の割合"
#   }
# }
@dataclass(frozen=True)
class SignalSettings:
    bar_min: int = 15
    atr_bars: int = 14
    slope_bars: int = 20
    st_period: int = 10
    st_mult: float = 3.0
    ibs_bars: int = 3
    candle_avg: int = 10
    candle_context: int = 5
    tsmom_lookbacks: tuple[int, ...] = (16, 96, 480, 1920)
    tsmom_vol_bars: int = 960
    vr_window: int = 480
    vr_q: int = 8
    ac_window: int = 240
    range_from_h: int = 0
    range_to_h: int = 7
    active_to_h: int = 16
    min_range_share: float = 0.7

    def __post_init__(self) -> None:
        counts = (
            "bar_min", "atr_bars", "slope_bars", "st_period", "ibs_bars", "candle_avg",
            "candle_context", "tsmom_vol_bars", "vr_window", "vr_q", "ac_window",
        )  # fmt: skip
        for name in counts:
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f"{name} は1以上の整数にします: {value!r}")
        if self.slope_bars < 3 or self.vr_q < 2 or self.vr_window <= self.vr_q * 2:
            raise ValueError(
                "slope_bars は3以上、vr_q は2以上、vr_window はvr_qの2倍より大きくします"
            )
        if self.ac_window < 10:
            raise ValueError("ac_window は10以上にします")
        if not self.tsmom_lookbacks or any(int(n) < 1 for n in self.tsmom_lookbacks):
            raise ValueError("tsmom_lookbacks は1以上の本数の一覧にします")
        if not self.st_mult > 0:
            raise ValueError("st_mult は正の値にします")
        if not 0 <= self.range_from_h < self.range_to_h < self.active_to_h <= 24:
            raise ValueError(
                "範囲と抜けを見る時間は 0 <= 開始 < 範囲の終わり < 終わり <= 24 にします"
            )
        if not 0 < self.min_range_share <= 1:
            raise ValueError("min_range_share は0より大きく1以下にします")


# {
#   "責務": {"alpha158_slope": "Qlib Alpha158のBETAとRSQRから、当てはまりで重み付けした傾きを返す"},
#   "処理": [
#     "直近n本の終値を直線に当てはめ、傾きを最後の終値で割る(BETA)",
#     "当てはまりの強さ(決定係数、RSQR)を掛ける"
#   ],
#   "引数": {"bars": "まとめた足", "settings": "設定"},
#   "戻り値": {"out": "BETA×RSQR。有効なのは位置n-1から。値動きがない窓は0"},
#   "補足": ["BETAとRSQRを掛ける組み合わせは、このシステムの追加。Qlibは別々の特徴として渡す"]
# }
def alpha158_slope(bars: Series, settings: SignalSettings) -> np.ndarray:
    n = settings.slope_bars
    close = bars.close
    out = np.full(len(close), np.nan)
    if len(close) < n:
        return out
    window = sliding_window_view(close, n)
    steps = np.arange(n) - (n - 1) / 2
    centered = window - window.mean(axis=1, keepdims=True)
    sxy = centered @ steps
    sxx = float(steps @ steps)
    syy = np.einsum("ij,ij->i", centered, centered)
    slope = sxy / sxx
    rsq = np.where(syy > _TINY, sxy * sxy / (sxx * np.maximum(syy, _TINY)), 0.0)
    out[n - 1 :] = slope / close[n - 1 :] * rsq
    return out


# {
#   "責務": {"candle_patterns": "TA-Libのローソク足パターンの考え方で、足型の合計点を返す"},
#   "処理": [
#     "実体と影と、直前の本数の平均の大きさを求める",
#     "包み足、ハンマー系(ハンマー、首吊り、逆ハンマー、流れ星)、明けの明星と宵の明星、",
#     "赤三兵と黒三兵を、強気なら+1、弱気なら-1の点にして足す"
#   ],
#   "引数": {"bars": "まとめた足", "settings": "設定"},
#   "戻り値": {"out": "足型の合計点(整数の値をfloatで)。有効なのは位置candle_avgから"},
#   "補足": [
#     "定義はTA-Libの標準の考え方を単純にしたもので、同じ値にはなりません",
#     "大きさの平均は直前の足までなので、その足自身を含みません"
#   ]
# }
def candle_patterns(bars: Series, settings: SignalSettings) -> np.ndarray:
    count = len(bars.close)
    out = np.full(count, np.nan)
    m = settings.candle_avg
    k = settings.candle_context
    start = max(m, k + 3, 3)
    if count <= start:
        return out
    o, h, low, c = bars.open, bars.high, bars.low, bars.close
    body = np.abs(c - o)
    rng = h - low
    top = np.maximum(o, c)
    bottom = np.minimum(o, c)
    upper = h - top
    lower = bottom - low
    bull = c > o
    bear = c < o
    # 直前のm本の平均。位置iの値は、位置i-mから位置i-1まで
    csum = np.concatenate([[0.0], np.cumsum(body)])
    avg_body = np.full(count, np.nan)
    avg_body[m:] = (csum[m:count] - csum[0 : count - m]) / m
    long_body = body > avg_body
    short_body = body < avg_body
    score = np.zeros(count)

    # shift本前の値。先頭は、数値ならnan、真偽値ならFalse
    def prev(x: np.ndarray, shift: int) -> np.ndarray:
        fill = False if x.dtype == bool else np.nan
        return np.concatenate([np.full(shift, fill, dtype=x.dtype), x[:-shift]])

    p1 = {"o": prev(o, 1), "c": prev(c, 1), "body": prev(body, 1), "bull": prev(bull, 1)}
    p1_bear = prev(bear, 1)
    # 包み足
    engulf_up = p1_bear & bull & (o <= p1["c"]) & (c >= p1["o"]) & (body > p1["body"])
    engulf_down = p1["bull"] & bear & (o >= p1["c"]) & (c <= p1["o"]) & (body > p1["body"])
    score += engulf_up.astype(float) - engulf_down.astype(float)
    # ハンマー系。流れは、直前の足の終値が、その前のk本前より下か上か
    before = prev(c, 1) - prev(c, 1 + k)
    down_before = before < 0
    up_before = before > 0
    small = short_body & (rng > 0)
    hammer_shape = small & (lower >= 2 * body) & (upper <= 0.1 * np.maximum(rng, _TINY))
    inverted_shape = small & (upper >= 2 * body) & (lower <= 0.1 * np.maximum(rng, _TINY))
    score += (hammer_shape & down_before).astype(float) - (hammer_shape & up_before).astype(float)
    score += (inverted_shape & down_before).astype(float) - (inverted_shape & up_before).astype(
        float
    )
    # 明けの明星と宵の明星
    p2_long_bear = prev(long_body & bear, 2)
    p2_long_bull = prev(long_body & bull, 2)
    p1_small = prev(short_body, 1)
    mid2 = (prev(o, 2) + prev(c, 2)) / 2
    p1_top, p1_bottom = prev(top, 1), prev(bottom, 1)
    morning = p2_long_bear & p1_small & (p1_top < prev(c, 2)) & bull & (c > mid2)
    evening = p2_long_bull & p1_small & (p1_bottom > prev(c, 2)) & bear & (c < mid2)
    score += morning.astype(float) - evening.astype(float)
    # 赤三兵と黒三兵
    soldiers = (
        bull
        & prev(bull, 1)
        & prev(bull, 2)
        & long_body
        & prev(long_body, 1)
        & (c > prev(c, 1))
        & (prev(c, 1) > prev(c, 2))
        & (o >= prev(o, 1))
        & (o <= prev(c, 1))
        & (prev(o, 1) >= prev(o, 2))
        & (prev(o, 1) <= prev(c, 2))
        & (upper <= 0.3 * np.maximum(body, _TINY))
    )
    crows = (
        bear
        & prev(bear, 1)
        & prev(bear, 2)
        & long_body
        & prev(long_body, 1)
        & (c < prev(c, 1))
        & (prev(c, 1) < prev(c, 2))
        & (o <= prev(o, 1))
        & (o >= prev(c, 1))
        & (prev(o, 1) <= prev(o, 2))
        & (prev(o, 1) >= prev(c, 2))
        & (lower <= 0.3 * np.maximum(body, _TINY))
    )
    score += soldiers.astype(float) - crows.astype(float)
    out[start:] = score[start:]
    return out


# {
#   "責務": {"supertrend": "Supertrendの線と終値の距離を、ATRを1として返す"},
#   "処理": [
#     "中値±倍率×ATRの帯を作り、終値が帯を越えたら向きを替える通常の手順で線を作る",
#     "(終値 - 線)÷ATR を返す。上昇の向きなら正、下降なら負"
#   ],
#   "引数": {"bars": "まとめた足", "settings": "設定"},
#   "戻り値": {"out": "線までの距離(ATR単位)。有効なのはATRが有効になる位置から"},
#   "補足": ["線は直前の線に依るので、系列の先頭に依ります。数十本で影響は消えます"]
# }
def supertrend(bars: Series, settings: SignalSettings) -> np.ndarray:
    count = len(bars.close)
    out = np.full(count, np.nan)
    width = atr(bars.high, bars.low, bars.close, settings.st_period)
    valid = np.flatnonzero(np.isfinite(width))
    if not len(valid):
        return out
    first = int(valid[0])
    close = bars.close
    mid = (bars.high + bars.low) / 2
    upper_basic = mid + settings.st_mult * width
    lower_basic = mid - settings.st_mult * width
    upper = float(upper_basic[first])
    lower = float(lower_basic[first])
    line = upper if close[first] <= upper else lower
    out[first] = (close[first] - line) / max(width[first], _TINY)
    for i in range(first + 1, count):
        prev_close = close[i - 1]
        new_upper = upper_basic[i] if (upper_basic[i] < upper or prev_close > upper) else upper
        new_lower = lower_basic[i] if (lower_basic[i] > lower or prev_close < lower) else lower
        if line == upper:
            line = new_upper if close[i] <= new_upper else new_lower
        else:
            line = new_lower if close[i] >= new_lower else new_upper
        upper, lower = float(new_upper), float(new_lower)
        out[i] = (close[i] - line) / max(width[i], _TINY)
    return out


# {
#   "責務": {"ibs_reversion": "IBS(内部の足の位置)による短期の逆張りの値を返す"},
#   "処理": ["IBS=(終値-安値)÷(高値-安値)を、直近n本で平均する", "0.5からの差を返す。安値圏なら正"],
#   "引数": {"bars": "まとめた足", "settings": "設定"},
#   "戻り値": {"out": "0.5 - IBSの平均。有効なのは位置n-1から。値幅0の足は0.5として扱う"}
# }
def ibs_reversion(bars: Series, settings: SignalSettings) -> np.ndarray:
    n = settings.ibs_bars
    span = bars.high - bars.low
    ibs = np.where(span > _TINY, (bars.close - bars.low) / np.maximum(span, _TINY), 0.5)
    return 0.5 - _rolling_mean(ibs, n)


# {
#   "責務": {"tsmom": "時系列モメンタム(Moskowitz-Ooi-Pedersen)を、複数の見る本数の平均で返す"},
#   "処理": [
#     "1本の変化率の直近の標準偏差sigmaを求める",
#     "見る本数Lごとに、L本の変化率÷(sigma×√L)を-3から3に抑える",
#     "見る本数の平均を返す"
#   ],
#   "引数": {"bars": "まとめた足", "settings": "設定"},
#   "戻り値": {"out": "平均した値。有効なのは、最長の本数とsigmaの本数がそろう位置から"}
# }
def tsmom(bars: Series, settings: SignalSettings) -> np.ndarray:
    close = bars.close
    count = len(close)
    out = np.full(count, np.nan)
    returns = np.full(count, np.nan)
    returns[1:] = close[1:] / close[:-1] - 1
    sigma = _rolling_std(returns, settings.tsmom_vol_bars)
    parts = []
    for lookback in settings.tsmom_lookbacks:
        change = np.full(count, np.nan)
        if count > lookback:
            change[lookback:] = close[lookback:] / close[:-lookback] - 1
        z = change / np.where(sigma > _TINY, sigma * np.sqrt(lookback), np.nan)
        parts.append(np.clip(z, -3.0, 3.0))
    out[:] = np.mean(parts, axis=0)
    return out


# {
#   "責務": {"variance_ratio": "分散比(Lo-MacKinlay)で、順張りと逆張りを切り替えた値を返す"},
#   "処理": [
#     "直近の窓で VR(q)=Var(q本の変化)÷(q×Var(1本の変化)) を求める",
#     "直近q本の変化の大きさ(sigma√q単位)に、(VR-1)を掛ける。VR>1なら順張り、VR<1なら逆張り"
#   ],
#   "引数": {"bars": "まとめた足", "settings": "設定"},
#   "戻り値": {"out": "(VR-1)×直近q本の変化の大きさ。有効なのは窓がそろう位置から"}
# }
def variance_ratio(bars: Series, settings: SignalSettings) -> np.ndarray:
    close = bars.close
    count = len(close)
    q, window = settings.vr_q, settings.vr_window
    out = np.full(count, np.nan)
    returns = np.full(count, np.nan)
    returns[1:] = np.diff(close) / close[:-1]
    long_returns = np.full(count, np.nan)
    if count > q:
        long_returns[q:] = close[q:] / close[:-q] - 1
    var_one = _rolling_var(returns, window)
    var_long = _rolling_var(long_returns, window)
    ratio = var_long / np.where(var_one > _TINY**2, q * var_one, np.nan)
    sigma = np.sqrt(var_one)
    z = long_returns / np.where(sigma > 0, sigma * np.sqrt(q), np.nan)
    out[:] = (ratio - 1) * z
    return out


# {
#   "責務": {"autocorr_momentum": "tsfreshのautocorrelation(lag 1)の考え方で、連続か反転かを返す"},
#   "処理": [
#     "直近の窓で、1本の変化率の1つ前との自己相関を求める",
#     "最後の1本の変化率を窓の標準偏差で割り、自己相関を掛ける。正の相関なら同じ向きに続く"
#   ],
#   "引数": {"bars": "まとめた足", "settings": "設定"},
#   "戻り値": {"out": "自己相関×最後の変化の大きさ。有効なのは窓がそろう位置から"}
# }
def autocorr_momentum(bars: Series, settings: SignalSettings) -> np.ndarray:
    close = bars.close
    count = len(close)
    n = settings.ac_window
    out = np.full(count, np.nan)
    returns = np.full(count, np.nan)
    returns[1:] = np.diff(close) / close[:-1]
    lagged = np.full(count, np.nan)
    lagged[1:] = returns[:-1]
    mean_x = _rolling_mean(returns, n)
    mean_y = _rolling_mean(lagged, n)
    cov = _rolling_mean(returns * lagged, n) - mean_x * mean_y
    var_x = _rolling_var(returns, n)
    var_y = _rolling_var(lagged, n)
    denominator = np.sqrt(var_x * var_y)
    rho = cov / np.where(denominator > _TINY**2, denominator, np.nan)
    sigma = np.sqrt(var_x)
    last = returns / np.where(sigma > 0, sigma, np.nan)
    out[:] = rho * last
    return out


# {
#   "責務": {"range_breakout": "決まった時間帯の範囲を、その後に抜けた強さを、ATRを1として返す"},
#   "処理": [
#     "UTCの日ごとに、範囲の時間帯(既定は東京の取引時間にあたる0時から7時)の高値と安値を求める",
#     "範囲が終わった後から抜けを見る終わりまでの足で、終値が高値を超えた分は正、",
#     "安値を割った分は負、範囲の中なら0を返す(ATR単位)"
#   ],
#   "引数": {"bars": "まとめた足", "settings": "設定"},
#   "戻り値": {"out": "抜けの強さ。範囲が終わる前、抜けを見る時間の外、範囲の足が足りない日はnan"},
#   "補足": ["時間はUTCで固定。夏時間は考えない近似です", "足の値が分かる時刻は、足の開始+足の長さ"]
# }
def range_breakout(bars: Series, settings: SignalSettings) -> np.ndarray:
    count = len(bars.close)
    out = np.full(count, np.nan)
    if not count:
        return out
    width = atr(bars.high, bars.low, bars.close, settings.atr_bars)
    ts = bars.ts_ms
    day = ts // _DAY_MS
    hour = (ts % _DAY_MS) // _HOUR_MS
    bar_ms = int(np.median(np.diff(ts))) if count > 1 else _HOUR_MS
    in_range = (hour >= settings.range_from_h) & (hour < settings.range_to_h)
    expected = max(1, int((settings.range_to_h - settings.range_from_h) * _HOUR_MS // bar_ms))
    active = (hour >= settings.range_to_h) & (hour < settings.active_to_h)
    days, first = np.unique(day, return_index=True)
    bounds = np.append(first, count)
    for number in range(len(days)):
        lo, hi = bounds[number], bounds[number + 1]
        marks = in_range[lo:hi]
        if marks.sum() < settings.min_range_share * expected:
            continue
        high = bars.high[lo:hi][marks].max()
        low = bars.low[lo:hi][marks].min()
        use = np.flatnonzero(active[lo:hi]) + lo
        if not len(use):
            continue
        closes = bars.close[use]
        strength = np.where(closes > high, closes - high, np.where(closes < low, closes - low, 0.0))
        out[use] = strength / np.where(width[use] > _TINY, width[use], np.nan)
    return out


# {
#   "責務": {"_rolling_mean": "直近n本の平均を返す。nanを含む窓はnan"},
#   "引数": {"x": "値の列", "n": "本数"},
#   "戻り値": {"out": "平均。先頭はnan"}
# }
def _rolling_mean(x: np.ndarray, n: int) -> np.ndarray:
    out = np.full(len(x), np.nan)
    if len(x) < n:
        return out
    clean = np.where(np.isfinite(x), x, 0.0)
    bad = np.concatenate([[0], np.cumsum(~np.isfinite(x))])
    total = np.concatenate([[0.0], np.cumsum(clean)])
    mean = (total[n:] - total[:-n]) / n
    holes = bad[n:] - bad[:-n]
    out[n - 1 :] = np.where(holes == 0, mean, np.nan)
    return out


# {
#   "責務": {"_rolling_var": "直近n本の分散(母分散)を返す"},
#   "処理": ["最初の有効な値を引いてから、二乗の平均と平均の二乗の差を求める"],
#   "引数": {"x": "値の列", "n": "本数"},
#   "戻り値": {"out": "分散。先頭とnanを含む窓はnan"}
# }
def _rolling_var(x: np.ndarray, n: int) -> np.ndarray:
    if len(x) < n:
        return np.full(len(x), np.nan)
    # 最初の有効な値を引いて桁を小さくする。分散は平行移動で変わらず、将来の値は使わない
    finite = np.flatnonzero(np.isfinite(x))
    y = x - (x[finite[0]] if len(finite) else 0.0)
    mean = _rolling_mean(y, n)
    square = _rolling_mean(y * y, n)
    return np.maximum(square - mean * mean, 0.0)


# {
#   "責務": {"_rolling_std": "直近n本の標準偏差(母標準偏差)を返す"},
#   "引数": {"x": "値の列", "n": "本数"},
#   "戻り値": {"out": "標準偏差"}
# }
def _rolling_std(x: np.ndarray, n: int) -> np.ndarray:
    return np.sqrt(_rolling_var(x, n))
