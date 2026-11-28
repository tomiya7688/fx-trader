# {
#   "責務": {"features": "予測の時刻ごとに、その時刻までの足だけから特徴の行列を作る"},
#   "補足": [
#     "価格の大きさに左右されないように、値はATRか価格で割った値か、割合にします",
#     "指標は、予測の時刻の間隔にまとめた足のうち、全部の分がそろう足だけで計算します",
#     "特徴の作り方を変える場合は、FEATURE_VERSIONを大きくします"
#   ]
# }
from collections.abc import Iterable, Iterator
from dataclasses import dataclass

import numpy as np

from fx_trader.models import MINUTE_MS
from fx_trader.predict.indicators import (
    adx,
    atr,
    bollinger_position,
    donchian_position,
    macd,
    rsi,
    sma,
    stochastic,
)
from fx_trader.predict.series import Series, resample

# 特徴の計算方法の版。保存した模型の版と違えば読み込まない
FEATURE_VERSION = 2
_DAY_MS = 86_400_000
_JST_MS = 9 * 3_600_000
# まとめた足が必要な本数。MACDの合図の線が有効になる本数(26+9-1)
_INDICATOR_BARS = 34
# 必要な本数のそろった足を探す範囲(まとめた足の本数)。必要な本数の1.5倍
_SEARCH_BARS = _INDICATOR_BARS * 3 // 2
# 自分の銘柄の変化率を見る分
_RETURN_MINUTES = (5, 15, 60)
# 他の銘柄の変化率を見る分
_CROSS_MINUTES = 15
# ATRが価格に対してこの割合以下なら、値動きなしとして扱う。丸め誤差どうしの割り算を避ける
_NEGLIGIBLE_ATR = 1e-9
# 予測の時刻の特徴を学習の時と同じ値にするために、さかのぼって読み込む期間
HISTORY_MS = 14 * _DAY_MS

# 他の銘柄がない場合の特徴の名前。この順に列を作る
_BASE_NAMES = (
    *(f"ret_{minutes}" for minutes in _RETURN_MINUTES),
    "ma_cross",
    "macd_hist",
    "adx",
    "rsi",
    "stoch",
    "bollinger",
    "donchian",
    "atr_rate",
    "spread_rate",
    "hour_sin",
    "hour_cos",
    "dow_sin",
    "dow_cos",
)


# {
#   "責務": {"Features": "予測の時刻ごとの特徴の行列を保持する"},
#   "フィールド": {
#     "ts_ms": "予測の時刻のUTCエポックミリ秒(int64、昇順)。使う最後の足が終わった時刻",
#     "matrix": "行が時刻、列が特徴のfloat32の行列", "names": "列の特徴の名前",
#     "index": "各行で使う最後の1分足の、系列内の位置(int64)"
#   }
# }
@dataclass(frozen=True, eq=False)
class Features:
    ts_ms: np.ndarray
    matrix: np.ndarray
    names: tuple[str, ...]
    index: np.ndarray


# {
#   "責務": {"feature_names": "指定の他の銘柄を使う場合の、特徴の名前を列の順で返す"},
#   "処理": ["基本の名前の後に、他の銘柄の変化率の名前を銘柄の名前の順で足す"],
#   "引数": {"others": "他の銘柄の名前"},
#   "戻り値": {"names": "build_featuresが作る列の順の名前"}
# }
def feature_names(others: Iterable[str]) -> tuple[str, ...]:
    cross = (f"ret_{_CROSS_MINUTES}_{symbol}" for symbol in sorted(others))
    return (*_BASE_NAMES, *cross)


# {
#   "責務": {"build_features": "必要な足がそろう予測の時刻の特徴を作る"},
#   "処理": [
#     "全部の分がそろう足にまとめ、必要な足がそろう予測の時刻の位置を選ぶ",
#     "1分足から変化率とスプレッドの割合を求める",
#     "予測の時刻までに終わった、まとめた足から指標を求める",
#     "日本時間の時刻と曜日を、周期の値にする",
#     "他の銘柄の直近15分の変化率を、名前の順に追加する",
#     "足りない値がある行を除く"
#   ],
#   "引数": {
#     "series": "予測する銘柄の1分足", "step_min": "予測の時刻の間隔(分)。UTCの境目にそろえる",
#     "others": "同じ取得元の他の銘柄の名前と1分足。予測する銘柄は入れない"
#   },
#   "戻り値": {"features": "特徴。条件を満たす時刻がなければ0行"},
#   "補足": [
#     "必要な足は、予測の時刻で終わるまとまりの全部の分と、直近61分の全部の分です",
#     "加えて、全部の分がそろうまとまりが、直前の51本分の時間に34本以上必要です",
#     "平滑化する指標は区間より前の足の影響も受けるので、予測の時はHISTORY_MS分を読み込みます"
#   ]
# }
def build_features(series: Series, *, step_min: int, others: dict[str, Series]) -> Features:
    symbols = sorted(others)
    names = feature_names(symbols)
    bars = resample(series, step_min)
    index = _rows(series, bars, step_min)
    matrix = np.empty((len(index), len(names)), dtype=np.float32)
    # 予測の時刻は、使う最後の足が終わった時刻
    ts_ms = series.ts_ms[index] + MINUTE_MS
    if len(index):
        # 列を1つずつ埋めて、float64の列を同時に何本も持たない
        columns = iter(range(len(names)))
        close = series.close[index]
        for minutes in _RETURN_MINUTES:
            # 区間に抜けがないので、位置の差が分の差になる
            matrix[:, next(columns)] = close / series.close[index - minutes] - 1
        # 予測の時刻にちょうど終わる足の位置。これより後の足は使わない
        last = np.searchsorted(bars.ts_ms, ts_ms - step_min * MINUTE_MS)
        for values in _indicator_columns(bars):
            matrix[:, next(columns)] = values[last]
        matrix[:, next(columns)] = series.spread[index] / close
        for values in _time_columns(ts_ms):
            matrix[:, next(columns)] = values
        for symbol in symbols:
            matrix[:, next(columns)] = _change_until(others[symbol], ts_ms, _CROSS_MINUTES)
    # 他の銘柄の足がない行や、極端な値で有限にならない行は作らない
    complete = np.isfinite(matrix).all(axis=1)
    if not complete.all():
        ts_ms, matrix, index = ts_ms[complete], matrix[complete], index[complete]
    return Features(ts_ms, matrix, names, index)


# {
#   "責務": {"subset": "特徴の一部の行を取り出す"},
#   "処理": ["時刻、行列、足の位置を、同じ行の選び方で取り出す"],
#   "引数": {"features": "特徴", "mask": "残す行はTrue(行と同じ長さのbool)"},
#   "戻り値": {"part": "残した行の特徴。列の名前は同じ"}
# }
def subset(features: Features, mask: np.ndarray) -> Features:
    # 全部の行を残す場合は、行列を複写しない
    if mask.all():
        return features
    ts_ms, matrix, index = features.ts_ms[mask], features.matrix[mask], features.index[mask]
    return Features(ts_ms, matrix, features.names, index)


# {
#   "責務": {"_rows": "特徴を作る足の位置を選ぶ"},
#   "処理": [
#     "予測の時刻までの51本分の時間に、そろった足が34本以上あるまとまりを選ぶ",
#     "まとまりの最後の分の足の位置を求める",
#     "直近の変化率に使う61分に抜けがない位置を残す"
#   ],
#   "引数": {
#     "series": "1分足", "bars": "seriesを全部の分がそろう足にまとめた結果",
#     "step_min": "予測の時刻の間隔(分)"
#   },
#   "戻り値": {"index": "足の位置(int64、昇順)"},
#   "補足": ["どの条件も、予測の時刻より後の足を使いません"]
# }
def _rows(series: Series, bars: Series, step_min: int) -> np.ndarray:
    width = step_min * MINUTE_MS
    ends = bars.ts_ms + width
    # 34本前を含めて数えるので、その足の開始が範囲に入れば本数がそろう
    older = _INDICATOR_BARS - 1
    enough = bars.ts_ms[: max(len(ends) - older, 0)] >= ends[older:] - _SEARCH_BARS * width
    # そろうまとまりの最後の分の足は、必ず系列にある
    index = np.searchsorted(series.ts_ms, ends[older:][enough] - MINUTE_MS)
    span = max(_RETURN_MINUTES)
    index = index[index >= span]
    # 時刻は昇順で重複がないので、両端の差だけで欠けがないと分かる
    ts = series.ts_ms
    return index[ts[index] - ts[index - span] == span * MINUTE_MS]


# {
#   "責務": {"_indicator_columns": "まとめた足から、指標の特徴を1列ずつ作る"},
#   "処理": [
#     "ATRを求め、無視できる大きさの位置は0にする",
#     "移動平均の差とMACDの差はATRで割る",
#     "0から100や0から1の指標は、中心が0の割合にする",
#     "値動きの大きさはATRを価格で割る"
#   ],
#   "引数": {"bars": "まとめた足"},
#   "戻り値": {"columns": "_BASE_NAMESのma_crossからatr_rateまでの順の列"},
#   "補足": ["rsi、stoch、donchianは-0.5から0.5、bollingerは標準偏差の2倍が1です"]
# }
def _indicator_columns(bars: Series) -> Iterator[np.ndarray]:
    high, low, close = bars.high, bars.low, bars.close
    true_range = atr(high, low, close, 14)
    scale = np.where(true_range > _NEGLIGIBLE_ATR * close, true_range, 0.0)
    yield _per_atr(sma(close, 5) - sma(close, 20), scale)
    yield _per_atr(macd(close)[2], scale)
    yield adx(high, low, close, 14) / 100
    yield rsi(close, 14) / 100 - 0.5
    yield stochastic(high, low, close, 14) / 100 - 0.5
    yield bollinger_position(close, 20)
    yield donchian_position(high, low, close, 20) - 0.5
    yield true_range / close


# {
#   "責務": {"_per_atr": "価格の差をATRで割る"},
#   "処理": ["ATRが0の位置は0にする"],
#   "引数": {"difference": "価格の差", "scale": "ATR。値動きがない位置は0"},
#   "戻り値": {"ratio": "ATRを1とした差"}
# }
def _per_atr(difference: np.ndarray, scale: np.ndarray) -> np.ndarray:
    ratio = np.zeros(len(scale))
    np.divide(difference, scale, out=ratio, where=scale > 0)
    return ratio


# {
#   "責務": {"_time_columns": "日本時間の時刻と曜日を、周期の値にする"},
#   "処理": [
#     "日本時間の1日の中の分と曜日を求める",
#     "それぞれを円周上の正弦と余弦にする"
#   ],
#   "引数": {"ts_ms": "予測の時刻のUTCエポックミリ秒"},
#   "戻り値": {"columns": "時刻の正弦、余弦、曜日の正弦、余弦の順の列"},
#   "補足": ["曜日は月曜日を0にします"]
# }
def _time_columns(ts_ms: np.ndarray) -> Iterator[np.ndarray]:
    local = ts_ms + _JST_MS
    day_angle = 2 * np.pi * (local % _DAY_MS) / _DAY_MS
    yield np.sin(day_angle)
    yield np.cos(day_angle)
    # 1970年1月1日は木曜日
    week_angle = 2 * np.pi * ((local // _DAY_MS + 3) % 7) / 7
    yield np.sin(week_angle)
    yield np.cos(week_angle)


# {
#   "責務": {"_change_until": "各時刻で終わる直近の区間の、終値の変化率を返す"},
#   "処理": [
#     "時刻の直前の足を探す",
#     "区間の分の足がすべてある時刻だけ、変化率を求める"
#   ],
#   "引数": {"series": "他の銘柄の1分足", "ts_ms": "予測の時刻", "minutes": "変化を見る分"},
#   "戻り値": {"change": "変化率。足が1つでも足りない時刻はnan"}
# }
def _change_until(series: Series, ts_ms: np.ndarray, minutes: int) -> np.ndarray:
    change = np.full(len(ts_ms), np.nan)
    last = np.searchsorted(series.ts_ms, ts_ms - MINUTE_MS)
    found = np.flatnonzero((last >= minutes) & (last < len(series.ts_ms)))
    end = last[found]
    # 直前の足があり、区間の先頭までの時刻の差が分の数と同じなら、抜けがない
    complete = (series.ts_ms[end] == ts_ms[found] - MINUTE_MS) & (
        series.ts_ms[end] - series.ts_ms[end - minutes] == minutes * MINUTE_MS
    )
    found, end = found[complete], end[complete]
    change[found] = series.close[end] / series.close[end - minutes] - 1
    return change
