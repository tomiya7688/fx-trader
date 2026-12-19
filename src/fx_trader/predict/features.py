# {
#   "責務": {"features": "予測の時刻ごとに、その時刻までの足だけから特徴の行列を作る"},
#   "補足": [
#     "価格の大きさに左右されないように、値はATRか価格で割った値か、割合にします",
#     "指標は、予測の時刻の間隔にまとめた足のうち、全部の分がそろう足だけで計算します",
#     "追加の列は群ごとに選びます。値が作れない列はnanにして、行ごと除きます",
#     "時間帯、仲値、日付は、日本時間の固定の時刻と暦で決めます。日本の祝日は見ません",
#     "特徴の作り方を変える場合は、FEATURE_VERSIONを大きくします"
#   ]
# }
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from fx_trader.flows.calendar import gotobi_mask
from fx_trader.fxclock import in_local_hours, local_holiday, minutes_to_fixing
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
from fx_trader.predict.sessions import FX_CRYPTO_RULE, TRADING_DAY_SHIFT_MS, SessionRule

# 特徴の計算方法の版。保存した模型の版と違えば読み込まない
# 版3と版4は統合前の2系統(main側とクラウド側)の版。5はmacroの群と取引日の規則を含む統合後の版
FEATURE_VERSION = 5
_DAY_MS = 86_400_000
# 日付の足し算は、単位を指定する
_JST_MS = 9 * 3_600_000
# まとめた足が必要な本数。MACDの合図の線が有効になる本数(26+9-1)
_INDICATOR_BARS = 34
# 必要な本数のそろった足を探す範囲(まとめた足の本数)。必要な本数の1.5倍
_SEARCH_BARS = _INDICATOR_BARS * 3 // 2
# 為替の週末の閉場。金曜22:00から日曜21:00(UTC)の47時間は、夏と冬のどちらでも閉じている
_WEEK_MS = 7 * 24 * 60 * MINUTE_MS
# 1970-01-02(金)22:00 UTC
_WEEKEND_START_MS = 46 * 60 * MINUTE_MS
_WEEKEND_MS = 47 * 60 * MINUTE_MS
# 自分の銘柄の変化率を見る分
_RETURN_MINUTES = (5, 15, 60)
# 他の銘柄の変化率を見る分
_CROSS_MINUTES = 15
# ATRが価格に対してこの割合以下なら、値動きなしとして扱う。丸め誤差どうしの割り算を避ける
_NEGLIGIBLE_ATR = 1e-9
# 予測の時刻の特徴を学習の時と同じ値にするために、さかのぼって読み込む期間
HISTORY_MS = 40 * _DAY_MS

# 追加の特徴の群の名前と、列の名前。列はこの順に作る
FEATURE_GROUPS: dict[str, tuple[str, ...]] = {
    "trend": ("ret_240", "ret_1440", "vol_ratio"),
    "levels": ("prev_high", "prev_low", "prev_close", "day_open", "day_high", "day_low"),
    "round": ("round_gap",),
    "session": ("sess_tokyo", "sess_europe", "sess_us", "to_fixing", "gotobi", "month_end"),
    "events": ("nfp_day",),
    # 日足の流れと値動き。1日以上の時間幅のための群(2026-12-01に追加。指定した版だけが使う)
    "daily": (
        "d_ret_1",
        "d_ret_5",
        "d_ret_20",
        "d_vol_5",
        "d_vol_20",
        "d_range_20",
        "d_z_5",
    ),
    # 夏時間を入れた現地の時刻の時間帯と、為替の決まった時刻までの長さ(2026-12-02に追加)。
    # sessionの群は日本時間の固定の時刻のまま残す(保存した模型の値を変えないため)
    "fixings": (
        "sess_london",
        "sess_ny",
        "to_ecb_fix",
        "to_london_fix",
        "to_ny_cut",
        "to_ny_close",
    ),
    # 重要な指標の発表(FOMC、日銀、ECB、雇用統計)までと、発表からの長さ。1日で頭打ち、1日を1。
    # 暦は config/events/calendar.csv(前もって公表される日程で、先の値ではない)。2026-12-02に追加
    "event_clock": ("to_event", "since_event"),
    # 日本・米国・英国の祝日(各市場の現地の日付)。薄い相場の日を表す(2026-12-02に追加)
    "holidays": ("hol_jp", "hol_us", "hol_uk"),
    # 外部市場の日足から作る群。列の名前は、設定のmacroの系列で決まる
    "macro": (),
}
# 長い流れの変化率を見る足の本数。週末と休日で行が消えないように、本数で数える
_TREND_BARS = (240, 1440)
# 値動きの大きさを比べる、短い方と長い方(24時間の20日分)の足の本数
_VOL_SHORT_BARS = 60
_VOL_LONG_BARS = 20 * 1440
# 節目の価格との差を割るATRの、足の分と本数。時間幅で値が変わらないようにする
_LEVEL_BAR_MIN = 60
_LEVEL_ATR_BARS = 14
# 東京、欧州、米国の時間帯(日本時間の開始の時と終わりの時。終わりは含まない)
_SESSION_HOURS = ((9, 15), (16, 1), (22, 6))
# 仲値の時刻(日本時間の0時からの分)
_FIXING_MIN = 9 * 60 + 55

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
#   "責務": {"ordered_groups": "指定の特徴の群を調べて、列を作る順にする"},
#   "処理": ["知らない名前がないか調べる", "FEATURE_GROUPSの順に、指定の群を並べる"],
#   "引数": {"groups": "群の名前の並び"},
#   "戻り値": {"groups": "重複のない、列を作る順の群の名前"},
#   "エラー": {"ValueError": "知らない群の名前"}
# }
def ordered_groups(groups: Iterable[str]) -> tuple[str, ...]:
    chosen = list(groups)
    unknown = [name for name in chosen if name not in tuple(FEATURE_GROUPS)]
    if unknown:
        raise ValueError(f"知らない特徴の群です: {unknown}。使える群: {', '.join(FEATURE_GROUPS)}")
    return tuple(name for name in FEATURE_GROUPS if name in chosen)


# {
#   "責務": {"feature_names": "指定の他の銘柄と群を使う場合の、特徴の名前を列の順で返す"},
#   "処理": [
#     "基本の名前の後に、他の銘柄の変化率の名前を銘柄の名前の順で足す",
#     "その後に、指定の群の名前をFEATURE_GROUPSの順で足す。macroは系列の名前をシンボルの順に足す"
#   ],
#   "引数": {
#     "others": "他の銘柄の名前", "groups": "追加の特徴の群の名前。空なら追加しない",
#     "macro": "外部市場の系列の設定。群にmacroがある場合に必要"
#   },
#   "戻り値": {"names": "build_featuresが作る列の順の名前"},
#   "エラー": {"ValueError": "知らない群の名前、macroの群があるのに系列がない"}
# }
def feature_names(
    others: Iterable[str], groups: Iterable[str] = (), macro: Iterable[MacroSpec] = ()
) -> tuple[str, ...]:
    chosen = ordered_groups(groups)
    specs = sorted(macro, key=lambda spec: spec.symbol)
    if "macro" in chosen and not specs:
        raise ValueError("特徴の群macroには、外部市場の系列が必要です")
    cross = (f"ret_{_CROSS_MINUTES}_{symbol}" for symbol in sorted(others))
    added = (
        name
        for group in chosen
        for name in (
            [name for spec in specs for name in macro_names(spec)]
            if group == "macro"
            else FEATURE_GROUPS[group]
        )
    )
    return (*_BASE_NAMES, *cross, *added)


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
#     "groups": "追加の特徴の群の名前。空なら版2と同じ列",
#     "rule": "取引日の規則。取得元からrule_ofで決める。既定はFXと暗号資産",
#     "macro": "外部市場の日足。シンボルから系列への表。群にmacroがある場合に必要"
#   },
#   "戻り値": {"features": "特徴。条件を満たす時刻がなければ0行"},
#   "補足": [
#     "必要な足は、予測の時刻で終わるまとまりの全部の分と、直近61分の全部の分です",
#     "加えて、全部の分がそろうまとまりが、直前の51本分の時間に34本以上必要です",
#     "平滑化する指標は区間より前の足の影響も受けるので、予測の時はHISTORY_MS分を読み込みます",
#     "群の列も、各行で使う最後の足より後の足を使いません",
#     "群の列に必要な足がない行は作りません。trendは直近28800本の変化が必要です",
#     "群の列は、予測の時刻からHISTORY_MSより前に始まる足を使う行を作りません。",
#     "予測の時に読み込む期間で、学習と同じ行を作るためです"
#   ],
#   "エラー": {"ValueError": "知らない群の名前"}
# }
def build_features(
    series: Series,
    *,
    step_min: int,
    others: dict[str, Series],
    groups: Iterable[str] = (),
    rule: SessionRule = FX_CRYPTO_RULE,
    macro: Mapping[str, DailySeries] | None = None,
    weekend_closed: bool = False,
) -> Features:
    symbols = sorted(others)
    groups = ordered_groups(groups)
    daily = [macro[symbol] for symbol in sorted(macro or {})]
    names = feature_names(symbols, groups, (item.spec for item in daily))
    bars = resample(series, step_min)
    index = _rows(series, bars, step_min, weekend_closed)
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
        for values in _group_columns(series, index, ts_ms, groups, rule):
            matrix[:, next(columns)] = values
        if "macro" in groups:
            for item in daily:
                for values in macro_columns(item, ts_ms):
                    matrix[:, next(columns)] = values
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
#   "責務": {"open_time": "為替の週末の閉場を除いた時計に、時刻を直す"},
#   "処理": ["それまでの週の週末の長さと、今の週の週末のうち過ぎた分を引く"],
#   "引数": {"ts_ms": "時刻(UTCのミリ秒)の配列"},
#   "戻り値": {"open_ms": "週末を除いた時刻。金曜22時から日曜21時の間は進まない"}
# }
def open_time(ts_ms: np.ndarray) -> np.ndarray:
    since = np.asarray(ts_ms, dtype=np.int64) - _WEEKEND_START_MS
    weeks = since // _WEEK_MS
    return ts_ms - (weeks * _WEEKEND_MS + np.minimum(since - weeks * _WEEK_MS, _WEEKEND_MS))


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
def _rows(series: Series, bars: Series, step_min: int, weekend_closed: bool = False) -> np.ndarray:
    width = step_min * MINUTE_MS
    ends = bars.ts_ms + width
    # 週末を数えない時は、開いていた時間の時計で51本分を数える
    clock = open_time if weekend_closed else np.asarray
    # 34本前を含めて数えるので、その足の開始が範囲に入れば本数がそろう
    older = _INDICATOR_BARS - 1
    enough = clock(bars.ts_ms[: max(len(ends) - older, 0)]) >= (
        clock(ends[older:]) - _SEARCH_BARS * width
    )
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
#   "責務": {"_group_columns": "指定の群の特徴を、FEATURE_GROUPSの順に1列ずつ作る"},
#   "処理": [
#     "長い流れの列を作る",
#     "節目の価格と区切りの価格との差を、60分の足のATRで割る",
#     "時間帯と仲値までの分の列を作る",
#     "時間帯か指標の群がある場合だけ、取引日の日付から日付の印の列を作る"
#   ],
#   "引数": {
#     "series": "1分足", "index": "行ごとの最後の足の位置(1件以上)",
#     "ts_ms": "行ごとの予測の時刻", "groups": "ordered_groupsで並べた群の名前",
#     "rule": "取引日の規則。macroは含まない(呼び出し側が足す)"
#   },
#   "戻り値": {"columns": "行ごとの値の列。作れない値はnan"},
#   "補足": ["1分足の長さのfloat64の作業の配列は、同時に少ない本数だけ持ちます"]
# }
def _group_columns(
    series: Series,
    index: np.ndarray,
    ts_ms: np.ndarray,
    groups: tuple[str, ...],
    rule: SessionRule = FX_CRYPTO_RULE,
) -> Iterator[np.ndarray]:
    if "trend" in groups:
        yield from _trend_columns(series, index, ts_ms)
    close = series.close[index]
    if "levels" in groups or "round" in groups:
        width = _level_atr(series, ts_ms)
    if "levels" in groups:
        for level in _level_prices(series, index, ts_ms, rule):
            yield _over_atr(close - level, width, close)
    if "round" in groups:
        yield _over_atr(close - _round_price(close), width, close)
    if "session" in groups or "events" in groups:
        # 取引日は、使う最後の足の日。7時ちょうどの行は前の日になる
        gotobi, month_end, first_friday = calendar_flags(rule.trading_day(series.ts_ms[index]))
        if "session" in groups:
            yield from _session_columns(ts_ms)
            yield gotobi
            yield month_end
        if "events" in groups:
            yield first_friday
    # dailyはFEATURE_GROUPSでeventsの後なので、列もその順にする
    if "daily" in groups:
        yield from _daily_columns(series, index, ts_ms, rule)
    if "fixings" in groups:
        yield from _fixing_columns(ts_ms)
    if "event_clock" in groups:
        yield from _event_columns(ts_ms)
    if "holidays" in groups:
        for zone in ("tokyo", "new_york", "london"):
            yield local_holiday(ts_ms, zone)


# 日足の群で見る、完了した取引日の数(短い方と長い方)
_DAILY_SHORT_DAYS = 5
_DAILY_LONG_DAYS = 20
# 日足の列の数(_daily_columns の yield の数)
_DAILY_COLUMNS = 7


# {
#   "責務": {"_daily_columns": "完了した取引日の終値と高値と安値から、日足の流れと値動きを作る"},
#   "処理": [
#     "1分足を取引日に分け、足がそろう日だけを完了した日として、終値・高値・安値を求める",
#     "各行で、今の取引日より前の完了した日だけを使う(今の日の途中の値は今の終値だけ)",
#     "今の終値と1・5・20日前の完了した日の終値の変化率を求める",
#     "直近5日と20日の日ごとの対数変化の標準偏差を求める",
#     "直近20日の高値と安値の幅の中の今の位置を、中心0の割合にする",
#     "5日の変化率を、20日の値動きを5日分に直した値で割る",
#     "使う最も古い日の始まりが、予測の時に読み込む期間(HISTORY_MS)より前の行はnanにする"
#   ],
#   "引数": {
#     "series": "1分足", "index": "行ごとの最後の足の位置", "ts_ms": "行ごとの予測の時刻",
#     "rule": "取引日の規則"
#   },
#   "戻り値": {"columns": "FEATURE_GROUPSのdailyの順の列"},
#   "補足": [
#     "完了した日の値は、その日が終わった後にしか使いません。予測の時刻より後の足は入りません",
#     "21日分の完了した日が要ります。FXは約30日、暗号資産は21日でHISTORY_MS(40日)に収まります"
#   ]
# }
def _daily_columns(
    series: Series, index: np.ndarray, ts_ms: np.ndarray, rule: SessionRule = FX_CRYPTO_RULE
) -> Iterator[np.ndarray]:
    days = rule.trading_day(series.ts_ms)
    first = np.flatnonzero(np.concatenate(([True], days[1:] != days[:-1])))
    counts = np.diff(first, append=len(series.ts_ms))
    del days
    complete = np.flatnonzero(counts >= rule.min_day_bars)
    if complete.size == 0:
        # 完了した取引日が1日も無い銘柄は、全列を欠損にする(列数は下の yield の数 3+2+1+1)
        for _ in range(_DAILY_COLUMNS):
            yield np.full(len(index), np.nan)
        return
    closes = series.close[(first + counts - 1)[complete]]
    highs = np.maximum.reduceat(series.high, first)[complete]
    lows = np.minimum.reduceat(series.low, first)[complete]
    starts = series.ts_ms[first[complete]]
    # 各行の今の取引日の番号と、それより前の完了した日の数
    today = np.searchsorted(first, index, side="right") - 1
    done = np.searchsorted(complete, today, side="left")
    need = _DAILY_LONG_DAYS + 1
    found = done >= need
    oldest = np.where(found, done - need, 0)
    found &= starts[oldest] >= ts_ms - HISTORY_MS
    last = np.where(found, done - 1, 0)
    close = series.close[index]
    log_close = np.log(closes)
    step = np.diff(log_close, prepend=np.nan)
    # 日ごとの対数変化の累積和で、直近の日数の標準偏差を出す
    filled = np.where(np.isfinite(step), step, 0.0)
    c1 = np.concatenate(([0.0], np.cumsum(filled)))
    c2 = np.concatenate(([0.0], np.cumsum(filled * filled)))
    for back in (1, _DAILY_SHORT_DAYS, _DAILY_LONG_DAYS):
        past = closes[np.clip(last - back + 1, 0, None)]
        yield np.where(found, close / past - 1, np.nan)
    vols = []
    for length in (_DAILY_SHORT_DAYS, _DAILY_LONG_DAYS):
        hi = last + 1
        lo = hi - length
        mean = (c1[hi] - c1[np.clip(lo, 0, None)]) / length
        var = (c2[hi] - c2[np.clip(lo, 0, None)]) / length - mean * mean
        vol = np.where(found, np.sqrt(np.clip(var, 0.0, None)), np.nan)
        vols.append(vol)
        yield vol
    # 直近20日の高値と安値。累積の最大最小は使えないので、日数の窓で取る
    window = np.lib.stride_tricks.sliding_window_view
    if len(highs) >= _DAILY_LONG_DAYS:
        high20 = np.max(window(highs, _DAILY_LONG_DAYS), axis=1)
        low20 = np.min(window(lows, _DAILY_LONG_DAYS), axis=1)
        pos = np.clip(last - _DAILY_LONG_DAYS + 1, 0, len(high20) - 1)
        top, bottom = high20[pos], low20[pos]
        width = top - bottom
        place = np.divide(close - bottom, width, out=np.full(len(index), 0.5), where=width > 0)
        yield np.where(found, place - 0.5, np.nan)
    else:
        yield np.full(len(index), np.nan)
    ret5 = close / closes[np.clip(last - _DAILY_SHORT_DAYS + 1, 0, None)] - 1
    scale = vols[1] * np.sqrt(_DAILY_SHORT_DAYS)
    yield np.where(found & (scale > 0), ret5 / np.where(scale > 0, scale, 1.0), np.nan)


# {
#   "責務": {"_trend_columns": "長い流れの変化率と、値動きの大きさの比の列を作る"},
#   "処理": [
#     "指定の本数前の足からの終値の変化率を求める。足りない行はnan",
#     "短い本数と長い本数の値動きの大きさの比を求める。長い本数の足が古すぎる行はnan"
#   ],
#   "引数": {
#     "series": "1分足", "index": "行ごとの最後の足の位置", "ts_ms": "行ごとの予測の時刻"
#   },
#   "戻り値": {"columns": "ret_240、ret_1440、vol_ratioの順の列"},
#   "補足": [
#     "vol_ratioが最も古い足を使うので、その期間の制限でret_240とret_1440の行も除かれます"
#   ]
# }
def _trend_columns(series: Series, index: np.ndarray, ts_ms: np.ndarray) -> Iterator[np.ndarray]:
    close = series.close
    for bars in _TREND_BARS:
        change = np.full(len(index), np.nan)
        found = index >= bars
        change[found] = close[index[found]] / close[index[found] - bars] - 1
        yield change
    ratio = _volatility_ratio(close, index)
    # 予測の時に読み込む期間より古い足が必要な行は、学習でも作らない
    found = index >= _VOL_LONG_BARS
    oldest = series.ts_ms[index[found] - _VOL_LONG_BARS]
    ratio[np.flatnonzero(found)[oldest < ts_ms[found] - HISTORY_MS]] = np.nan
    yield ratio


# {
#   "責務": {"_volatility_ratio": "直近60本と28800本の、1分の対数変化の大きさの比を返す"},
#   "処理": [
#     "前の足からの対数変化の二乗を、先頭から足し上げる",
#     "足し上げた値の差から、2つの期間の二乗平均の平方根を求めて割る",
#     "長い方が0の行は0にする"
#   ],
#   "引数": {"close": "1分足の終値", "index": "行ごとの最後の足の位置"},
#   "戻り値": {"ratio": "比。28800本の変化がそろわない行はnan"},
#   "補足": [
#     "欠けをまたぐ変化も、1本の変化として数えます",
#     "作業の配列は1分足の長さの1本だけです"
#   ]
# }
def _volatility_ratio(close: np.ndarray, index: np.ndarray) -> np.ndarray:
    # 位置kの値は、位置kの足までの二乗の和。後の足は前の値に影響しない
    total = np.zeros(len(close))
    np.divide(close[1:], close[:-1], out=total[1:])
    np.log(total[1:], out=total[1:])
    np.square(total, out=total)
    np.cumsum(total, out=total)
    ratio = np.full(len(index), np.nan)
    found = index >= _VOL_LONG_BARS
    end = index[found]
    short = np.sqrt((total[end] - total[end - _VOL_SHORT_BARS]) / _VOL_SHORT_BARS)
    long = np.sqrt((total[end] - total[end - _VOL_LONG_BARS]) / _VOL_LONG_BARS)
    ratio[found] = np.divide(short, long, out=np.zeros(len(end)), where=long > 0)
    return ratio


# {
#   "責務": {"_level_atr": "各予測の時刻までに終わった、60分の足のATRを返す"},
#   "処理": [
#     "全部の分がそろう60分の足にまとめて、ATR(14本)を求める",
#     "時刻までに終わった最後の足の値を選ぶ",
#     "履歴の期間の中で始まる足が14本に満たない行は、値なしにする"
#   ],
#   "引数": {"series": "1分足", "ts_ms": "予測の時刻"},
#   "戻り値": {"width": "行ごとのATR。足がないか本数が足りない行はnan"}
# }
def _level_atr(series: Series, ts_ms: np.ndarray) -> np.ndarray:
    bars = resample(series, _LEVEL_BAR_MIN)
    width = np.full(len(ts_ms), np.nan)
    if len(bars.ts_ms):
        values = atr(bars.high, bars.low, bars.close, _LEVEL_ATR_BARS)
        ended = ts_ms - _LEVEL_BAR_MIN * MINUTE_MS
        last = np.searchsorted(bars.ts_ms, ended, side="right") - 1
        # 予測の時に読み込む期間だけで本数がそろわない行は、学習でも作らない
        first = np.searchsorted(bars.ts_ms, ts_ms - HISTORY_MS)
        found = last - first + 1 >= _LEVEL_ATR_BARS
        width[found] = values[last[found]]
    return width


# {
#   "責務": {"_over_atr": "価格の差を、節目の価格用のATRで割る"},
#   "処理": [
#     "無視できる大きさのATRの行は0にする",
#     "差かATRが作れない行はnanにする"
#   ],
#   "引数": {"difference": "価格の差", "width": "行ごとのATR", "close": "行ごとの終値"},
#   "戻り値": {"ratio": "ATRを1とした差"}
# }
def _over_atr(difference: np.ndarray, width: np.ndarray, close: np.ndarray) -> np.ndarray:
    ratio = _per_atr(difference, np.where(width > _NEGLIGIBLE_ATR * close, width, 0.0))
    # 値がない行を0で埋めない
    ratio[~(np.isfinite(difference) & np.isfinite(width))] = np.nan
    return ratio


# {
#   "責務": {"_level_prices": "前の取引日と当日の節目の価格を、1列ずつ作る"},
#   "処理": [
#     "1分足を取引日に分ける",
#     "当日より前で、足が360本以上ある最後の取引日を、行ごとに選ぶ",
#     "その日の開始が履歴の期間より前の行は、値なしにする",
#     "その日の高値、安値、最後の終値を作る",
#     "当日の最初の始値と、行の足までの高値と安値を作る"
#   ],
#   "引数": {
#     "series": "1分足", "index": "行ごとの最後の足の位置", "ts_ms": "行ごとの予測の時刻",
#     "rule": "取引日の規則。足が十分な日の本数と、取引日の区切りを決める"
#   },
#   "戻り値": {
#     "prices": "prev_high、prev_low、prev_close、day_open、day_high、day_lowの順の価格"
#   },
#   "補足": [
#     "前の取引日は当日の開始より前に終わっているので、予測の時刻より後の足は入りません",
#     "予測の時に読み込む期間で同じ値になるように、前の日はHISTORY_MSの中だけで探します"
#   ]
# }
def _level_prices(
    series: Series, index: np.ndarray, ts_ms: np.ndarray, rule: SessionRule = FX_CRYPTO_RULE
) -> Iterator[np.ndarray]:
    days = rule.trading_day(series.ts_ms)
    # 取引日ごとの最初の足の位置と、日の番号
    first = np.flatnonzero(np.concatenate(([True], days[1:] != days[:-1])))
    numbers = days[first]
    del days
    counts = np.diff(first, append=len(series.ts_ms))
    today = np.searchsorted(first, index, side="right") - 1
    # 各日までで、足がそろう最後の日の番号。ない場合は-1
    full = np.where(counts >= rule.min_day_bars, np.arange(len(first)), -1)
    latest = np.maximum.accumulate(full)
    previous = np.concatenate(([-1], latest[:-1]))[today]
    # FXと暗号資産は日本時間7時の区切りの時刻、株式は日の最初の足の時刻
    if rule.exchange is None:
        start_ms = numbers[previous] * _DAY_MS - TRADING_DAY_SHIFT_MS
    else:
        start_ms = series.ts_ms[first][previous]
    found = (previous >= 0) & (start_ms >= ts_ms - HISTORY_MS)
    for values in (
        np.maximum.reduceat(series.high, first),
        np.minimum.reduceat(series.low, first),
        series.close[first + counts - 1],
    ):
        yield np.where(found, values[previous], np.nan)
    yield series.open[first[today]]
    for extreme, values in ((np.maximum, series.high), (np.minimum, series.low)):
        # 日ごとに、その足までの最大か最小を求める
        running = np.empty(len(values))
        for start, count in zip(first.tolist(), counts.tolist(), strict=True):
            part = slice(start, start + count)
            extreme.accumulate(values[part], out=running[part])
        yield running[index]


# {
#   "責務": {"_round_price": "終値に近い、キリの良い区切りの価格を返す"},
#   "処理": ["価格の桁から区切りの幅を決める", "区切りの幅の倍数のうち、終値に近い値にする"],
#   "引数": {"close": "終値(正の値)"},
#   "戻り値": {"price": "区切りの価格"},
#   "補足": ["幅は、150円で0.5円、1.08で0.005、1500万円で5万円です"]
# }
def _round_price(close: np.ndarray) -> np.ndarray:
    step = 0.5 * 10.0 ** (np.floor(np.log10(2 * close)) - 2)
    return step * np.round(close / step)


# {
#   "責務": {"_session_columns": "予測の時刻の時間帯と、仲値までの長さの列を作る"},
#   "処理": [
#     "日本時間の1日の中の分を求める",
#     "東京、欧州、米国の時間帯の中なら1にする",
#     "次の9時55分までの分を、1日を1とした値にする"
#   ],
#   "引数": {"ts_ms": "予測の時刻のUTCエポックミリ秒"},
#   "戻り値": {"columns": "sess_tokyo、sess_europe、sess_us、to_fixingの順の列"},
#   "補足": ["時間帯は開始を含み、終わりを含みません。夏時間は考えません"]
# }
def _session_columns(ts_ms: np.ndarray) -> Iterator[np.ndarray]:
    minute = (ts_ms + _JST_MS) % _DAY_MS // MINUTE_MS
    for start, end in _SESSION_HOURS:
        after, before = minute >= start * 60, minute < end * 60
        # 日をまたぐ時間帯は、開始の後か終わりの前
        yield after & before if start < end else after | before
    yield (_FIXING_MIN - minute) % (24 * 60) / (24 * 60)


# {
#   "責務": {"_fixing_columns": "夏時間を入れた現地の時刻で、時間帯と決まった時刻の列を作る"},
#   "処理": [
#     "ロンドンの7時から16時と、ニューヨークの8時から16時の中なら1にする",
#     "ECBの参照レート、ロンドンのフィックス、NYのオプションの期日とNY17時までの分を、1日を1とする"
#   ],
#   "引数": {"ts_ms": "予測の時刻のUTCエポックミリ秒"},
#   "戻り値": {"columns": "FEATURE_GROUPSのfixingsの順の列"}
# }
def _fixing_columns(ts_ms: np.ndarray) -> Iterator[np.ndarray]:
    yield in_local_hours(ts_ms, "london", 7 * 60, 16 * 60)
    yield in_local_hours(ts_ms, "new_york", 8 * 60, 16 * 60)
    for name in ("ecb_fix", "london_fix", "ny_cut", "ny_close"):
        yield minutes_to_fixing(ts_ms, name)


# 指標の発表の暦の場所
EVENT_CALENDAR = Path(__file__).resolve().parents[3] / "config" / "events" / "calendar.csv"


# {
#   "責務": {"_event_columns": "重要な指標の発表までと発表からの長さの列を作る"},
#   "処理": [
#     "暦を読み(結果は再利用する)、次の発表までと前の発表からの分を求める",
#     "1日で頭打ちにして、1日を1とした値にする。暦がない、または前後に発表がない行は1"
#   ],
#   "引数": {"ts_ms": "予測の時刻のUTCエポックミリ秒"},
#   "戻り値": {"columns": "to_event、since_eventの順の列"}
# }
def _event_columns(ts_ms: np.ndarray) -> Iterator[np.ndarray]:
    from fx_trader.events.calendar import minutes_since_last, minutes_to_next

    events = _calendar_events()
    for minutes in (minutes_to_next(ts_ms, events), minutes_since_last(ts_ms, events)):
        yield np.minimum(np.nan_to_num(minutes, nan=1440.0), 1440.0) / 1440.0


# {
#   "責務": {"_calendar_events": "指標の発表の暦を読み、再利用する"},
#   "戻り値": {"events": "発表の一覧。暦のファイルがなければ空"}
# }
@lru_cache(maxsize=1)
def _calendar_events() -> tuple:
    from fx_trader.events.calendar import load_events

    if not EVENT_CALENDAR.exists():
        return ()
    return tuple(load_events(EVENT_CALENDAR))


# {
#   "責務": {"calendar_flags": "取引日の日付が、特定の日にあたるかを返す"},
#   "処理": [
#     "五十日は flows.calendar.gotobi_mask で決める",
#     "五十日は日本の祝日と年末年始を除いた営業日で数え、休みの分は直前の営業日にする",
#     "その月の最後の平日か調べる",
#     "その月の最初の金曜日か調べる"
#   ],
#   "引数": {"days": "取引日の番号(int64)。取引日の開始の日本時間の、1970年1月1日からの日数"},
#   "戻り値": ["五十日", "月の最後の平日", "月の最初の金曜日"],
#   "補足": ["月末と最初の金曜日は暦だけで決め、祝日は見ません"]
# }
def calendar_flags(days: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    dates = days.astype("datetime64[D]")
    # 1970年1月1日は木曜日。月曜日を0にする
    weekday = (days + 3) % 7
    working, friday = weekday < 5, weekday == 4
    gotobi = gotobi_mask(dates)
    next_working = dates + np.where(friday, 3, 1).astype("timedelta64[D]")
    month_end = working & (next_working.astype("datetime64[M]") != dates.astype("datetime64[M]"))
    first_friday = friday & (_day_of_month(dates) <= 7)
    return gotobi, month_end, first_friday


# {
#   "責務": {"_day_of_month": "日付の、月の中の日を返す"},
#   "処理": ["月の最初の日との差に1を足す"],
#   "引数": {"dates": "日付(datetime64の日)"},
#   "戻り値": {"day": "1から31(int64)"}
# }
def _day_of_month(dates: np.ndarray) -> np.ndarray:
    first = dates.astype("datetime64[M]").astype("datetime64[D]")
    return (dates - first).astype(np.int64) + 1
