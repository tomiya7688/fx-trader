# {
#   "責務": {"features": "予測の時刻ごとに、その時刻までの足だけから特徴の行列を作る"},
#   "補足": [
#     "価格の大きさに左右されないように、値はATRか価格で割った値か、割合にします",
#     "指標は、予測の時刻の間隔にまとめた足のうち、全部の分がそろう足だけで計算します",
#     "特徴の作り方を変える場合は、FEATURE_VERSIONを大きくします"
#   ]
# }
import calendar
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass
from datetime import date, timedelta

import numpy as np

from fx_trader.macro import MacroSpec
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
from fx_trader.predict.macro import DailySeries, macro_columns, macro_names
from fx_trader.predict.series import Series, resample
from fx_trader.predict.sessions import FX_CRYPTO_RULE, SessionRule

# 特徴の計算方法の版。保存した模型の版と違えば読み込まない
FEATURE_VERSION = 4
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
HISTORY_MS = 40 * _DAY_MS

# 前の取引日を探す日数。読み込む期間(HISTORY_MS)に、前の取引日の全部と今の日の始めが入る
_PREVIOUS_DAY_LIMIT = 39
# 1分の変化の大きさを比べる、短い期間と長い期間の足の本数
_VOL_SHORT_BARS = 60
_VOL_LONG_BARS = 28_800
# 「当日の高値までの距離」などを割るATRの足の分
_LEVEL_ATR_MINUTES = 60
_ATR_PERIOD = 14
# 日本時間の分で表した、仲値の決まる9時55分
_FIXING_MINUTE = 9 * 60 + 55
_MINUTES_PER_DAY = 1440
# 銘柄の群の名前から、足す列の名前。この順に列を作る。macroの列の名前は、外部市場の系列で決まる
FEATURE_GROUPS: dict[str, tuple[str, ...]] = {
    "trend": ("ret_240", "ret_1440", "vol_ratio"),
    "levels": ("prev_high", "prev_low", "prev_close", "day_open", "day_high", "day_low"),
    "round": ("round_gap",),
    "session": ("sess_tokyo", "sess_europe", "sess_us", "to_fixing", "gotobi", "month_end"),
    "events": ("nfp_day",),
    "macro": (),
}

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
#   "責務": {"feature_names": "指定の他の銘柄と群を使う場合の、特徴の名前を列の順で返す"},
#   "処理": [
#     "基本の名前の後に、他の銘柄の変化率の名前を銘柄の名前の順で足す",
#     "その後に、群の列の名前をFEATURE_GROUPSの順で足す。macroはシンボルの順に系列ごとの名前を足す"
#   ],
#   "引数": {
#     "others": "他の銘柄の名前", "groups": "足す群の名前。順序は問わない",
#     "macro": "外部市場の系列の設定。群にmacroがある場合に必要"
#   },
#   "戻り値": {"names": "build_featuresが作る列の順の名前"},
#   "エラー": {"ValueError": "知らない群の名前、macroの群があるのに系列がない"}
# }
def feature_names(
    others: Iterable[str], groups: Iterable[str] = (), macro: Iterable[MacroSpec] = ()
) -> tuple[str, ...]:
    chosen = _chosen_groups(groups)
    specs = sorted(macro, key=lambda spec: spec.symbol)
    if "macro" in chosen and not specs:
        raise ValueError("特徴の群macroには、外部市場の系列が必要です")
    cross = (f"ret_{_CROSS_MINUTES}_{symbol}" for symbol in sorted(others))
    extra = (
        name
        for group in chosen
        for name in (
            [name for spec in specs for name in macro_names(spec)]
            if group == "macro"
            else FEATURE_GROUPS[group]
        )
    )
    return (*_BASE_NAMES, *cross, *extra)


# {
#   "責務": {"build_features": "必要な足がそろう予測の時刻の特徴を作る"},
#   "処理": [
#     "全部の分がそろう足にまとめ、必要な足がそろう予測の時刻の位置を選ぶ",
#     "1分足から変化率とスプレッドの割合を求める",
#     "予測の時刻までに終わった、まとめた足から指標を求める",
#     "日本時間の時刻と曜日を、周期の値にする",
#     "他の銘柄の直近15分の変化率を、名前の順に追加する",
#     "指定の群の列を、FEATURE_GROUPSの順に追加する。macroは確定済みの最新の日足から作る",
#     "足りない値がある行を除く"
#   ],
#   "引数": {
#     "series": "予測する銘柄の1分足", "step_min": "予測の時刻の間隔(分)。UTCの境目にそろえる",
#     "others": "同じ取得元の他の銘柄の名前と1分足。予測する銘柄は入れない",
#     "groups": "足す群の名前。空なら版2と同じ列",
#     "rule": "取引日の規則。取得元からrule_ofで決める。既定はFXと暗号資産",
#     "macro": "外部市場の日足。シンボルから系列への表。群にmacroがある場合に必要"
#   },
#   "戻り値": {"features": "特徴。条件を満たす時刻がなければ0行"},
#   "補足": [
#     "必要な足は、予測の時刻で終わるまとまりの全部の分と、直近61分の全部の分です",
#     "加えて、全部の分がそろうまとまりが、直前の51本分の時間に34本以上必要です",
#     "平滑化する指標は区間より前の足の影響も受けるので、予測の時はHISTORY_MS分を読み込みます",
#     "macroの列は、予測の時刻より後に確定する日足を使いません"
#   ]
# }
def build_features(
    series: Series,
    *,
    step_min: int,
    others: dict[str, Series],
    groups: Iterable[str] = (),
    rule: SessionRule = FX_CRYPTO_RULE,
    macro: Mapping[str, DailySeries] | None = None,
) -> Features:
    symbols = sorted(others)
    chosen = _chosen_groups(groups)
    daily = [macro[symbol] for symbol in sorted(macro or {})]
    names = feature_names(symbols, chosen, (item.spec for item in daily))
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
        for group in chosen:
            if group == "macro":
                built = (column for item in daily for column in macro_columns(item, ts_ms))
            else:
                built = _GROUP_BUILDERS[group](series, index, ts_ms, rule)
            for column in built:
                matrix[:, next(columns)] = column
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


# {
#   "責務": {"_chosen_groups": "群の名前を検査し、FEATURE_GROUPSの順に並べる"},
#   "処理": ["知らない名前があれば失敗にする", "重複を除いて、定義の順にする"],
#   "引数": {"groups": "群の名前"},
#   "戻り値": {"chosen": "FEATURE_GROUPSの順の群の名前"},
#   "エラー": {"ValueError": "知らない群の名前"}
# }
def _chosen_groups(groups: Iterable[str]) -> tuple[str, ...]:
    wanted = set(groups)
    unknown = sorted(wanted - FEATURE_GROUPS.keys())
    if unknown:
        raise ValueError(f"知らない特徴の群です: {', '.join(unknown)}")
    return tuple(group for group in FEATURE_GROUPS if group in wanted)


# {
#   "責務": {"_atr_scale": "各時刻までに終わった60分の足のATRを、割る値にする"},
#   "処理": [
#     "60分の足のATR(14本)を求める",
#     "各時刻までに終わった最後の足の値を取る",
#     "価格に対して無視できる大きさは0にする"
#   ],
#   "引数": {"series": "1分足", "ts_ms": "予測の時刻", "close": "各行の最後の終値"},
#   "戻り値": {"scale": "ATR。足がなければnan、値動きがなければ0"}
# }
def _atr_scale(series: Series, ts_ms: np.ndarray, close: np.ndarray) -> np.ndarray:
    bars = resample(series, _LEVEL_ATR_MINUTES)
    scale = np.full(len(ts_ms), np.nan)
    if not len(bars.ts_ms):
        return scale
    true_range = atr(bars.high, bars.low, bars.close, _ATR_PERIOD)
    # 区間の終わりが予測の時刻以前の、最後の足
    last = np.searchsorted(bars.ts_ms, ts_ms - _LEVEL_ATR_MINUTES * MINUTE_MS, side="right") - 1
    found = last >= 0
    values = true_range[last[found]]
    large = values > _NEGLIGIBLE_ATR * close[found]
    scale[found] = np.where(np.isnan(values), np.nan, np.where(large, values, 0.0))
    return scale


# {
#   "責務": {"_per_scale": "価格の差をATRで割る。ATRか差が求められない行はnanにする"},
#   "処理": ["ATRが正なら割る", "ATRが0の行は0にする", "ATRか差がnanの行はnanのままにする"],
#   "引数": {"difference": "価格の差", "scale": "_atr_scaleの値"},
#   "戻り値": {"ratio": "ATRを1とした差"}
# }
def _per_scale(difference: np.ndarray, scale: np.ndarray) -> np.ndarray:
    ratio = np.where(np.isnan(scale), np.nan, 0.0)
    np.divide(difference, scale, out=ratio, where=scale > 0)
    ratio[np.isnan(difference)] = np.nan
    return ratio


# {
#   "責務": {"_trend_columns": "長い期間の変化率と、値動きの大きさの比を作る"},
#   "処理": [
#     "240本と1440本前からの変化率を求める",
#     "直近60本と28800本の1分の対数変化の二乗平均の平方根の比を求める"
#   ],
#   "引数": {"series": "1分足", "index": "各行の最後の足の位置", "ts_ms": "予測の時刻"},
#   "戻り値": {"columns": "ret_240、ret_1440、vol_ratioの順の列"},
#   "補足": [
#     "本数は足の位置の差で数えます。週末や休日で行が消えないようにするためです",
#     "本数に足りない行はnan、長い期間の二乗平均が0なら比は0にします"
#   ]
# }
def _trend_columns(
    series: Series, index: np.ndarray, ts_ms: np.ndarray, rule: SessionRule
) -> Iterator[np.ndarray]:
    close = series.close
    for bars in (240, 1440):
        change = np.full(len(index), np.nan)
        ready = index >= bars
        change[ready] = close[index[ready]] / close[index[ready] - bars] - 1
        yield change
    squares = np.zeros(len(close))
    squares[1:] = np.log(close[1:] / close[:-1]) ** 2
    total = np.cumsum(squares)
    del squares
    ratio = np.full(len(index), np.nan)
    ready = index >= _VOL_LONG_BARS
    last = index[ready]
    short = (total[last] - total[last - _VOL_SHORT_BARS]) / _VOL_SHORT_BARS
    long = (total[last] - total[last - _VOL_LONG_BARS]) / _VOL_LONG_BARS
    ratio[ready] = np.where(long > 0, np.sqrt(short / np.where(long > 0, long, 1.0)), 0.0)
    yield ratio


# {
#   "責務": {"_levels_columns": "前の取引日と当日の高値、安値、始値、終値までの距離を作る"},
#   "処理": [
#     "取引日ごとの始値、高値、安値、最後の終値、足の本数を求める",
#     "足が360本以上ある、直前の取引日を前の取引日にする",
#     "前の取引日の値と、当日のiまでの値を、60分のATRで割った距離にする"
#   ],
#   "引数": {"series": "1分足", "index": "各行の最後の足の位置", "ts_ms": "予測の時刻"},
#   "戻り値": {
#     "columns": "prev_high、prev_low、prev_close、day_open、day_high、day_lowの順の列"
#   },
#   "補足": [
#     "前の取引日は、今の取引日の開始より前に終わっているので、予測の時刻より後の足は入りません",
#     "39日以内に前の取引日がなければnan。当日の高値と安値は、iまでの足だけの累積です"
#   ]
# }
def _levels_columns(
    series: Series, index: np.ndarray, ts_ms: np.ndarray, rule: SessionRule
) -> Iterator[np.ndarray]:
    close = series.close[index]
    scale = _atr_scale(series, ts_ms, close)
    day = rule.trading_day(series.ts_ms)
    starts = np.flatnonzero(np.diff(day, prepend=day[0] - 1) != 0)
    ends = np.append(starts[1:], len(day))
    group = np.cumsum(np.isin(np.arange(len(day)), starts)) - 1
    row_group = group[index]
    del group
    valid = (ends - starts) >= rule.min_day_bars
    newest = np.maximum.accumulate(np.where(valid, np.arange(len(starts)), -1))
    # 各取引日の直前にある、足が十分な取引日
    previous = np.concatenate(([-1], newest[:-1]))[row_group]
    found = previous >= 0
    found[found] = day[starts[row_group[found]]] - day[starts[previous[found]]] <= (
        _PREVIOUS_DAY_LIMIT
    )
    high = np.maximum.reduceat(series.high, starts)
    low = np.minimum.reduceat(series.low, starts)
    last_close = series.close[ends - 1]

    def previous_level(values: np.ndarray) -> np.ndarray:
        level = np.full(len(index), np.nan)
        level[found] = values[previous[found]]
        return _per_scale(close - level, scale)

    yield previous_level(high)
    yield previous_level(low)
    yield previous_level(last_close)
    yield _per_scale(close - series.open[starts[row_group]], scale)
    for values, reducer in ((series.high, np.maximum), (series.low, np.minimum)):
        running = np.empty(len(values))
        for first, last in zip(starts, ends, strict=True):
            running[first:last] = reducer.accumulate(values[first:last])
        yield _per_scale(close - running[index], scale)


# {
#   "責務": {"_round_columns": "きりのよい価格からの距離を作る"},
#   "処理": [
#     "価格の桁から、0.5×10^(桁−2)の区切りを決める",
#     "最も近い区切りまでの差を、60分のATRで割る"
#   ],
#   "引数": {"series": "1分足", "index": "各行の最後の足の位置", "ts_ms": "予測の時刻"},
#   "戻り値": {"columns": "round_gapの列"},
#   "補足": ["区切りは150円で0.5円、1.08ドルで0.005、1500万円で5万円です"]
# }
def _round_columns(
    series: Series, index: np.ndarray, ts_ms: np.ndarray, rule: SessionRule
) -> Iterator[np.ndarray]:
    close = series.close[index]
    step = 0.5 * 10.0 ** (np.floor(np.log10(2 * close)) - 2)
    yield _per_scale(close - step * np.round(close / step), _atr_scale(series, ts_ms, close))


# {
#   "責務": {"_session_columns": "取引の時間帯、仲値までの時間、暦の目印を作る"},
#   "処理": [
#     "予測の時刻の日本時間の分から、東京、欧州、米国の時間帯を求める",
#     "9時55分までの1日に対する時間の割合を求める",
#     "取引日の日付から、5と10の付く日と月末の平日を求める"
#   ],
#   "引数": {"series": "1分足", "index": "各行の最後の足の位置", "ts_ms": "予測の時刻"},
#   "戻り値": {
#     "columns": "sess_tokyo、sess_europe、sess_us、to_fixing、gotobi、month_endの順の列"
#   },
#   "補足": [
#     "時間帯は日本時間の固定の時刻です。東京は9時から15時、欧州は16時から1時、",
#     "米国は22時から6時です",
#     "取引日の日付は、日本時間7時の区切りの日付です"
#   ]
# }
def _session_columns(
    series: Series, index: np.ndarray, ts_ms: np.ndarray, rule: SessionRule
) -> Iterator[np.ndarray]:
    minute = ((ts_ms + _JST_MS) % _DAY_MS) // MINUTE_MS
    yield ((minute >= 9 * 60) & (minute < 15 * 60)).astype(np.float64)
    yield ((minute >= 16 * 60) | (minute < 60)).astype(np.float64)
    yield ((minute >= 22 * 60) | (minute < 6 * 60)).astype(np.float64)
    yield ((_FIXING_MINUTE - minute) % _MINUTES_PER_DAY) / _MINUTES_PER_DAY
    days = rule.trading_day(series.ts_ms[index])
    yield _calendar_flags(days, _is_gotobi)
    yield _calendar_flags(days, _is_month_end)


# {
#   "責務": {"_events_columns": "月の最初の金曜日の目印を作る"},
#   "処理": ["取引日の日付が、その月の最初の金曜日なら1にする"],
#   "引数": {"series": "1分足", "index": "各行の最後の足の位置", "ts_ms": "予測の時刻"},
#   "戻り値": {"columns": "nfp_dayの列"},
#   "補足": ["雇用統計の日の例外は扱いません。第1金曜の規則だけです"]
# }
def _events_columns(
    series: Series, index: np.ndarray, ts_ms: np.ndarray, rule: SessionRule
) -> Iterator[np.ndarray]:
    yield _calendar_flags(rule.trading_day(series.ts_ms[index]), _is_first_friday)


# 群の名前から、列を作る関数
_GROUP_BUILDERS: dict[
    str, Callable[[Series, np.ndarray, np.ndarray, SessionRule], Iterator[np.ndarray]]
] = {
    "trend": _trend_columns,
    "levels": _levels_columns,
    "round": _round_columns,
    "session": _session_columns,
    "events": _events_columns,
}
# 取引日の番号0の日付
_EPOCH = date(1970, 1, 1)


# {
#   "責務": {"_calendar_flags": "取引日の番号ごとに、日付の規則を調べて1か0の列にする"},
#   "処理": ["重複のない番号だけ規則を調べ、各行に戻す"],
#   "引数": {"days": "各行の取引日の番号", "rule": "日付から真偽を返す関数"},
#   "戻り値": {"flags": "規則を満たせば1、満たさなければ0(float64)"}
# }
def _calendar_flags(days: np.ndarray, rule: Callable[[date], bool]) -> np.ndarray:
    unique, inverse = np.unique(days, return_inverse=True)
    flags = np.array([rule(_EPOCH + timedelta(days=int(day))) for day in unique], dtype=np.float64)
    return flags[inverse]


# {
#   "責務": {"_is_gotobi": "5と10の付く日か、その振替の平日かを判定する"},
#   "処理": [
#     "日の数字が5の倍数の日と、30日未満の月の最後の日を、対象の日にする",
#     "対象の日が土日なら、直前の金曜日に振り替える"
#   ],
#   "引数": {"day": "取引日の日付"},
#   "戻り値": {"flag": "平日で、対象の日か振替の日ならTrue"}
# }
def _is_gotobi(day: date) -> bool:
    def target(candidate: date) -> bool:
        length = calendar.monthrange(candidate.year, candidate.month)[1]
        return candidate.day % 5 == 0 or (candidate.day == length and length < 30)

    if day.weekday() >= 5:
        return False
    if target(day):
        return True
    return day.weekday() == 4 and any(target(day + timedelta(days=gap)) for gap in (1, 2))


# {
#   "責務": {"_is_month_end": "その月の最後の平日かを判定する"},
#   "処理": ["月の最後の日から、平日まで戻した日と比べる"],
#   "引数": {"day": "取引日の日付"},
#   "戻り値": {"flag": "最後の平日ならTrue"},
#   "補足": ["日本の祝日は見ません"]
# }
def _is_month_end(day: date) -> bool:
    last = date(day.year, day.month, calendar.monthrange(day.year, day.month)[1])
    while last.weekday() >= 5:
        last -= timedelta(days=1)
    return day == last


# {
#   "責務": {"_is_first_friday": "その月の最初の金曜日かを判定する"},
#   "処理": ["金曜日で、日が7以下かを調べる"],
#   "引数": {"day": "取引日の日付"},
#   "戻り値": {"flag": "最初の金曜日ならTrue"}
# }
def _is_first_friday(day: date) -> bool:
    return day.weekday() == 4 and day.day <= 7
