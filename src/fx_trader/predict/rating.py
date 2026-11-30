# {
#   "責務": {"rating": "多くのテクニカル指標の売り買いを平均した値(テクニカル総合)を作る"},
#   "補足": [
#     "TradingViewが公開する規則を参考にした独自の実装で、同じ値は保証しません",
#     "票は、買いが1、中立が0、売りがマイナス1で、指標の値が作れない所はnanです",
#     "比べる値がちょうど同じ場合は中立です",
#     "出来高を使う指標は、FXの足に出来高がないので使いません",
#     "足は指定の分の区切りで、足がある区切りだけを作ります。使うのは区切りが終わってからです",
#     "各位置の値は、その位置までの足だけで決まります"
#   ]
# }
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from fx_trader.models import MINUTE_MS
from fx_trader.predict.indicators import (
    _ratio,
    _rolling,
    _true_range,
    _wilder,
    adx,
    ema,
    macd,
    rsi,
    sma,
    stochastic,
)
from fx_trader.predict.series import Series

# 値を作るのに必要な、まとめた足の本数
_MIN_BARS = 200
# 単純移動平均と指数移動平均の本数
_AVERAGE_BARS = (10, 20, 30, 50, 100, 200)
# 一目均衡表の本数(転換線、基準線、先行スパン2)と、先行スパンを先へずらす本数
_ICHIMOKU_BARS = (9, 26, 52)
_ICHIMOKU_SHIFT = 26
# 上昇と下降の流れを分ける指数移動平均の本数
_TREND_BARS = 50
# RSIを丸める小数の桁。横ばいの丸め誤差で上昇中や下降中にしない
_RSI_DECIMALS = 9

# 移動平均の組の列の名前。ma_votesの列の順
MA_NAMES = (
    *(f"sma{n}" for n in _AVERAGE_BARS),
    *(f"ema{n}" for n in _AVERAGE_BARS),
    "hma9",
    "ichimoku",
)
# オシレーターの組の列の名前。oscillator_votesの列の順
OSCILLATOR_NAMES = (
    "rsi",
    "stochastic",
    "cci",
    "adx",
    "awesome",
    "momentum",
    "macd",
    "stochastic_rsi",
    "williams",
    "bull_bear",
    "ultimate",
)


# {
#   "責務": {"rating_values": "予測の時刻ごとに、テクニカル総合の値を返す"},
#   "処理": [
#     "1分足を指定の分の区切りの足にまとめる",
#     "移動平均の組とオシレーターの組の、値がある指標の票を平均する",
#     "2つの組の平均を平均する。足が200本に満たない位置はnanにする",
#     "時刻ごとに、その時刻までに終わった最後の区切りの値を取り出す"
#   ],
#   "引数": {
#     "series": "1分足", "ts_ms": "値を求める予測の時刻", "timeframe_min": "指標を計算する足の分"
#   },
#   "戻り値": {"values": "ts_msと同じ順の、マイナス1から1の値(float64)。作れない時刻はnan"},
#   "エラー": {"ValueError": "timeframe_minが1より小さい"},
#   "補足": [
#     "片方の組の指標が全部値なしの位置はnanです",
#     "指数移動平均などは先頭の足から計算するので、渡す足の始まりで値がわずかに変わります"
#   ]
# }
def rating_values(series: Series, ts_ms: np.ndarray, timeframe_min: int) -> np.ndarray:
    ts_ms = np.asarray(ts_ms, dtype=np.int64)
    bars = bucket_bars(series, timeframe_min)
    values = np.full(len(ts_ms), np.nan)
    if len(bars.ts_ms) < _MIN_BARS:
        return values
    rating = (_group_mean(ma_votes(bars)) + _group_mean(oscillator_votes(bars))) / 2
    rating[: _MIN_BARS - 1] = np.nan
    # 区切りの値が分かるのは、区切りが終わる時刻から
    ends = bars.ts_ms + timeframe_min * MINUTE_MS
    last = np.searchsorted(ends, ts_ms, side="right") - 1
    found = last >= 0
    values[found] = rating[last[found]]
    return values


# {
#   "責務": {"bucket_bars": "1分足を、足がある区切りごとの長い足にまとめる"},
#   "処理": [
#     "UTCの起点からの時刻の境目で区切る",
#     "区切りごとに、最初の始値、高値の最大、安値の最小、最後の終値とスプレッドを取る"
#   ],
#   "引数": {"series": "1分足", "minutes": "区切りの分(1以上)"},
#   "戻り値": {"bars": "まとめた足。ts_msは区切りの開始時刻"},
#   "エラー": {"ValueError": "minutesが1より小さい"},
#   "補足": [
#     "series.resampleと違い、分がそろわない区切りも残します",
#     "最後の区切りは途中の場合があります。使う側が、区切りの開始からminutes分後以降に使います"
#   ]
# }
def bucket_bars(series: Series, minutes: int) -> Series:
    if minutes < 1:
        raise ValueError(f"区切りの分は1以上にします: {minutes}")
    if not len(series.ts_ms):
        return series
    width = minutes * MINUTE_MS
    buckets = series.ts_ms // width
    first = np.flatnonzero(np.concatenate(([True], buckets[1:] != buckets[:-1])))
    last = np.append(first[1:], len(buckets)) - 1
    return Series(
        buckets[first] * width,
        series.open[first],
        np.maximum.reduceat(series.high, first),
        np.minimum.reduceat(series.low, first),
        series.close[last],
        series.spread[last],
    )


# {
#   "責務": {"ma_votes": "移動平均の組の、足ごとの票を作る"},
#   "処理": [
#     "単純移動平均、指数移動平均、Hullの移動平均は、終値が上なら買い、下なら売りにする",
#     "一目均衡表は、先行スパン1が2より上、基準線が先行スパン1より上、転換線が基準線より上、",
#     "終値が転換線より上の全部がそろえば買い、全部が逆なら売りにする"
#   ],
#   "引数": {"bars": "まとめた足"},
#   "戻り値": {"votes": "行が足、列がMA_NAMESの順の票。値がない所はnan"}
# }
def ma_votes(bars: Series) -> np.ndarray:
    close = bars.close
    averages = [sma(close, n) for n in _AVERAGE_BARS]
    averages += [ema(close, n) for n in _AVERAGE_BARS]
    averages.append(_hull(close, 9))
    columns = [_vote(close > average, close < average, average) for average in averages]
    conversion, base, lead_a, lead_b = _ichimoku(bars.high, bars.low)
    buy = (lead_a > lead_b) & (base > lead_a) & (conversion > base) & (close > conversion)
    sell = (lead_a < lead_b) & (base < lead_a) & (conversion < base) & (close < conversion)
    columns.append(_vote(buy, sell, conversion, base, lead_a, lead_b))
    return np.column_stack(columns)


# {
#   "責務": {"oscillator_votes": "オシレーターの組の、足ごとの票を作る"},
#   "処理": [
#     "RSIは30未満で上昇中なら買い、70超で下降中なら売り",
#     "CCIはマイナス100と100、ウィリアムズ%Rはマイナス80とマイナス20で、RSIと同じ形",
#     "ストキャスティクスは%Kが20未満で%Dより上なら買い、80超で%Dより下なら売り",
#     "ADXは20超で上昇中の時、+DIが-DIより上なら買い、下なら売り",
#     "オーサムは0の交差か、同じ側で値動きが反転した向きにする",
#     "モメンタムは前の足より上昇なら買い、下降なら売り",
#     "MACDは信号線より上なら買い、下なら売り",
#     "ストキャスティクスRSIは、下降の流れで20未満かつ%Kが%Dより上なら買い、",
#     "上昇の流れで80超かつ%Kが%Dより下なら売り",
#     "ブルベアパワーは、上昇の流れでベアが0未満で上昇中なら買い、",
#     "下降の流れでブルが0超で下降中なら売り",
#     "UOは70超で買い、30未満で売り",
#     "流れは、終値がEMA(50)より上なら上昇、下なら下降にする",
#     "ストキャスティクスRSIは、%Kと%Dの元の位置に、RSIの範囲がない位置を含めば中立にする"
#   ],
#   "引数": {"bars": "まとめた足"},
#   "戻り値": {"votes": "行が足、列がOSCILLATOR_NAMESの順の票。値がない所はnan"},
#   "補足": ["上昇中と下降中は、1本前の値との比較です"]
# }
def oscillator_votes(bars: Series) -> np.ndarray:
    high, low, close = bars.high, bars.low, bars.close
    trend = _trend_line(close)
    up, down = close > trend, close < trend
    columns = [_turn_votes(_rsi(close), 30, 70)]

    k, d = _stochastic(high, low, close)
    columns.append(_vote((k < 20) & (k > d), (k > 80) & (k < d), k, d))

    columns.append(_turn_votes(_cci(high, low, close), -100, 100))

    strength, plus, minus = _directional(high, low, close)
    before = _previous(strength)
    strong = (strength > 20) & (strength > before)
    columns.append(
        _vote(strong & (plus > minus), strong & (plus < minus), strength, before, plus, minus)
    )

    columns.append(_awesome_votes(_awesome(high, low)))

    momentum = _momentum(close)
    before = _previous(momentum)
    columns.append(_vote(momentum > before, momentum < before, momentum, before))

    line, signal, _ = macd(close, 12, 26, 9)
    columns.append(_vote(line > signal, line < signal, line, signal))

    k, d = _stochastic_rsi(close)
    votes = _vote(down & (k < 20) & (k > d), up & (k > 80) & (k < d), k, d, trend)
    # RSIの範囲がない区間の位置は仮の値なので、その位置を使う%Kと%Dは中立にする
    votes[_flat_rsi(close) & ~np.isnan(votes)] = 0.0
    columns.append(votes)

    columns.append(_turn_votes(_williams(high, low, close), -80, -20))

    bull, bear = _bull_bear(high, low, close)
    bull_before, bear_before = _previous(bull), _previous(bear)
    columns.append(
        _vote(
            up & (bear < 0) & (bear > bear_before),
            down & (bull > 0) & (bull < bull_before),
            bull_before,
            bear_before,
            trend,
        )
    )

    ultimate = _ultimate(high, low, close)
    columns.append(_vote(ultimate > 70, ultimate < 30, ultimate))
    return np.column_stack(columns)


# {
#   "責務": {"_group_mean": "行ごとに、値がある指標の票を平均する"},
#   "処理": ["nanでない票の和を、その数で割る"],
#   "引数": {"votes": "行が足、列が指標の票"},
#   "戻り値": {"mean": "行ごとの平均。全部の指標が値なしの行はnan"}
# }
def _group_mean(votes: np.ndarray) -> np.ndarray:
    count = np.count_nonzero(~np.isnan(votes), axis=1)
    return np.divide(
        np.nansum(votes, axis=1), count, out=np.full(len(votes), np.nan), where=count > 0
    )


# {
#   "責務": {"_vote": "買いと売りの条件から票を作る"},
#   "処理": [
#     "買いは1、売りはマイナス1、他は0にする",
#     "条件に使う値がない所はnanにする"
#   ],
#   "引数": {"buy": "買いの条件", "sell": "売りの条件", "needed": "条件に使う値の列"},
#   "戻り値": {"votes": "票(float64)"}
# }
def _vote(buy: np.ndarray, sell: np.ndarray, *needed: np.ndarray) -> np.ndarray:
    votes = np.where(buy, 1.0, np.where(sell, -1.0, 0.0))
    for values in needed:
        votes[np.isnan(values)] = np.nan
    return votes


# {
#   "責務": {"_turn_votes": "行き過ぎた範囲から戻り始めた指標の票を作る"},
#   "処理": ["下限未満で上昇中なら買い、上限超で下降中なら売りにする"],
#   "引数": {"values": "指標の値", "low": "下限", "high": "上限"},
#   "戻り値": {"votes": "票"}
# }
def _turn_votes(values: np.ndarray, low: float, high: float) -> np.ndarray:
    before = _previous(values)
    buy = (values < low) & (values > before)
    sell = (values > high) & (values < before)
    return _vote(buy, sell, values, before)


# {
#   "責務": {"_awesome_votes": "オーサムの値から票を作る"},
#   "処理": [
#     "0以下から0より上へ交差したら買い、0以上から0より下へ交差したら売りにする",
#     "0より上で、前の変化が下向き、最新の変化が上向きなら買いにする",
#     "0より下で、前の変化が上向き、最新の変化が下向きなら売りにする"
#   ],
#   "引数": {"values": "オーサムの値"},
#   "戻り値": {"votes": "票。直近の3本がそろわない所はnan"}
# }
def _awesome_votes(values: np.ndarray) -> np.ndarray:
    first = _previous(values)
    second = _previous(first)
    falling, rising = first < second, first > second
    buy = (values > 0) & ((first <= 0) | (falling & (values > first)))
    sell = (values < 0) & ((first >= 0) | (rising & (values < first)))
    return _vote(buy, sell, values, first, second)


# {
#   "責務": {"_previous": "1本前の値を、同じ長さで返す"},
#   "処理": ["1つ後ろへずらし、先頭をnanにする"],
#   "引数": {"values": "値の列", "bars": "ずらす本数(1以上)"},
#   "戻り値": {"out": "前の値"}
# }
def _previous(values: np.ndarray, bars: int = 1) -> np.ndarray:
    out = np.full(len(values), np.nan)
    out[bars:] = values[:-bars]
    return out


# {
#   "責務": {"_wma": "新しい値ほど重みを大きくした移動平均を返す"},
#   "処理": [
#     "区間の最後の値との差を、1からnの重みで平均して、最後の値に足す"
#   ],
#   "引数": {"values": "値の列", "n": "本数"},
#   "戻り値": {"out": "加重移動平均。先頭n-1本はnan"},
#   "補足": ["差の形にして、値が一定の区間に丸め誤差を残しません"]
# }
def _wma(values: np.ndarray, n: int) -> np.ndarray:
    out = np.full(len(values), np.nan)
    if len(values) >= n:
        windows = sliding_window_view(values, n)
        newest = windows[:, -1:]
        weights = np.arange(1, n + 1, dtype=np.float64)
        out[n - 1 :] = newest[:, 0] + (windows - newest) @ weights / weights.sum()
    return out


# {
#   "責務": {"_hull": "Hullの移動平均を返す"},
#   "処理": [
#     "本数の半分(切り捨て)の加重移動平均の2倍から、本数の加重移動平均を引く",
#     "その値を、本数の平方根(切り捨て)で加重移動平均する"
#   ],
#   "引数": {"close": "終値の列", "n": "本数(4以上)"},
#   "戻り値": {"out": "Hullの移動平均"}
# }
def _hull(close: np.ndarray, n: int) -> np.ndarray:
    return _wma(2 * _wma(close, n // 2) - _wma(close, n), int(n**0.5))


# {
#   "責務": {"_ichimoku": "一目均衡表の、判定する足の位置の4本の線を返す"},
#   "処理": [
#     "転換線と基準線は、直近9本と26本の高値の最大と安値の最小の中間にする",
#     "先行スパン1は転換線と基準線の中間、先行スパン2は52本の中間にして、26本先へずらす"
#   ],
#   "引数": {"high": "高値の列", "low": "安値の列"},
#   "戻り値": ["転換線", "基準線", "先行スパン1", "先行スパン2"],
#   "補足": [
#     "先行スパンは、判定する足の雲の値(26本前に計算した値)です。先の足は使いません"
#   ]
# }
def _ichimoku(
    high: np.ndarray, low: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    conversion, base, slow = (
        (_rolling(high, n, np.max) + _rolling(low, n, np.min)) / 2 for n in _ICHIMOKU_BARS
    )
    lead_a = _previous((conversion + base) / 2, _ICHIMOKU_SHIFT)
    return conversion, base, lead_a, _previous(slow, _ICHIMOKU_SHIFT)


# {
#   "責務": {"_trend_line": "上昇と下降の流れを分ける線を返す"},
#   "処理": ["EMA(50)を求める"],
#   "引数": {"close": "終値の列"},
#   "戻り値": {"line": "流れを分ける線"}
# }
def _trend_line(close: np.ndarray) -> np.ndarray:
    return ema(close, _TREND_BARS)


# {
#   "責務": {"_stochastic": "ストキャスティクス(14,3,3)の%Kと%Dを返す"},
#   "処理": ["14本の位置を3本の平均で%Kにし、%Kの3本の平均を%Dにする"],
#   "引数": {"high": "高値の列", "low": "安値の列", "close": "終値の列"},
#   "戻り値": ["%K", "%D"]
# }
def _stochastic(
    high: np.ndarray, low: np.ndarray, close: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    k = sma(stochastic(high, low, close, 14), 3)
    return k, sma(k, 3)


# {
#   "責務": {"_rsi": "票に使うRSI(14)を、丸めて返す"},
#   "処理": ["RSI(14)を求め、_RSI_DECIMALSの桁に丸める"],
#   "引数": {"close": "終値の列"},
#   "戻り値": {"out": "丸めたRSI"},
#   "補足": ["動いた後の横ばいでは、丸め誤差だけでRSIが上下し、票が出るためです"]
# }
def _rsi(close: np.ndarray) -> np.ndarray:
    return np.round(rsi(close, 14), _RSI_DECIMALS)


# {
#   "責務": {"_flat_rsi": "ストキャスティクスRSIの%Dが、RSIの範囲のない位置を使うかを返す"},
#   "処理": [
#     "丸めたRSIの直近14本の最大と最小が同じ位置を、範囲のない位置にする",
#     "%Dが使う直近5つの位置に、範囲のない位置があればTrueにする"
#   ],
#   "引数": {"close": "終値の列"},
#   "戻り値": {"flat": "足ごとの印(bool)"},
#   "補足": ["範囲のない位置は0.5の仮の値になり、横ばいの後に%Kが跳ねるためです"]
# }
def _flat_rsi(close: np.ndarray) -> np.ndarray:
    strength = _rsi(close)
    flat = _rolling(strength, 14, np.max) == _rolling(strength, 14, np.min)
    # %Kは3つの位置、%Dは3つの%Kを使うので、直近5つの位置を見る
    return _rolling(flat.astype(np.float64), 5, np.max) == 1.0


# {
#   "責務": {"_stochastic_rsi": "ストキャスティクスRSI(3,3,14,14)の%Kと%Dを返す"},
#   "処理": [
#     "丸めたRSI(14)の、直近14本の中の位置を求める",
#     "3本の平均を%Kにし、%Kの3本の平均を%Dにする"
#   ],
#   "引数": {"close": "終値の列"},
#   "戻り値": ["%K", "%D"]
# }
def _stochastic_rsi(close: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    strength = _rsi(close)
    k = sma(stochastic(strength, strength, strength, 14), 3)
    return k, sma(k, 3)


# {
#   "責務": {"_cci": "CCI(20)を返す"},
#   "処理": [
#     "高値、安値、終値の平均の、20本の平均からの離れを求める",
#     "離れを、区間の平均からの差の絶対値の平均の0.015倍で割る"
#   ],
#   "引数": {"high": "高値の列", "low": "安値の列", "close": "終値の列"},
#   "戻り値": {"out": "CCI。差がない区間は0。有効なのは20本目から"}
# }
def _cci(high: np.ndarray, low: np.ndarray, close: np.ndarray) -> np.ndarray:
    n = 20
    typical = (high + low + close) / 3
    mean = sma(typical, n)
    deviation = np.full(len(typical), np.nan)
    if len(typical) >= n:
        windows = sliding_window_view(typical, n)
        deviation[n - 1 :] = np.abs(windows - mean[n - 1 :, None]).mean(axis=1)
    return _ratio(typical - mean, 0.015 * deviation, 0.0)


# {
#   "責務": {"_directional": "ADX(14,14)と、+DIと-DIを返す"},
#   "処理": [
#     "ADXはindicators.adxで求める",
#     "上向きと下向きの値動きと真の値幅を平滑化して、2つの方向の指数にする"
#   ],
#   "引数": {"high": "高値の列", "low": "安値の列", "close": "終値の列"},
#   "戻り値": ["ADX", "+DI", "-DI"],
#   "補足": ["方向の指数の式は、indicators.adxの中の式と同じです"]
# }
def _directional(
    high: np.ndarray, low: np.ndarray, close: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = 14
    up = high - _previous(high)
    down = _previous(low) - low
    # 大きい方の向きだけを数える
    plus = np.where((up > down) & (up > 0), up, 0.0)
    minus = np.where((down > up) & (down > 0), down, 0.0)
    true_range = _true_range(high, low, close)
    # 差が取れない先頭の足は使わない
    plus[:1] = minus[:1] = true_range[:1] = np.nan
    smoothed = _wilder(true_range, n)
    return (
        adx(high, low, close, n),
        _ratio(100 * _wilder(plus, n), smoothed, 0.0),
        _ratio(100 * _wilder(minus, n), smoothed, 0.0),
    )


# {
#   "責務": {"_awesome": "オーサムの値を返す"},
#   "処理": ["高値と安値の中間の、5本の平均から34本の平均を引く"],
#   "引数": {"high": "高値の列", "low": "安値の列"},
#   "戻り値": {"out": "オーサムの値。有効なのは34本目から"}
# }
def _awesome(high: np.ndarray, low: np.ndarray) -> np.ndarray:
    middle = (high + low) / 2
    return sma(middle, 5) - sma(middle, 34)


# {
#   "責務": {"_momentum": "モメンタム(10)を返す"},
#   "処理": ["終値から10本前の終値を引く"],
#   "引数": {"close": "終値の列"},
#   "戻り値": {"out": "モメンタム。有効なのは11本目から"}
# }
def _momentum(close: np.ndarray) -> np.ndarray:
    return close - _previous(close, 10)


# {
#   "責務": {"_williams": "ウィリアムズ%R(14)を返す"},
#   "処理": ["14本の値幅の中の終値の位置から100を引く"],
#   "引数": {"high": "高値の列", "low": "安値の列", "close": "終値の列"},
#   "戻り値": {"out": "マイナス100から0の値"}
# }
def _williams(high: np.ndarray, low: np.ndarray, close: np.ndarray) -> np.ndarray:
    return stochastic(high, low, close, 14) - 100


# {
#   "責務": {"_bull_bear": "ブルベアパワー(13)の、ブルとベアの値を返す"},
#   "処理": ["高値と安値から、終値のEMA(13)を引く"],
#   "引数": {"high": "高値の列", "low": "安値の列", "close": "終値の列"},
#   "戻り値": ["ブルの値", "ベアの値"]
# }
def _bull_bear(
    high: np.ndarray, low: np.ndarray, close: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    average = ema(close, 13)
    return high - average, low - average


# {
#   "責務": {"_ultimate": "UO(7,14,28)を返す"},
#   "処理": [
#     "前の終値を含む安値から終値までの幅と、前の終値を含む値幅を求める",
#     "本数ごとに2つの和の比を求める",
#     "7本を4、14本を2、28本を1の重みで平均して百分率にする"
#   ],
#   "引数": {"high": "高値の列", "low": "安値の列", "close": "終値の列"},
#   "戻り値": {"out": "0から100の値。値幅がない区間の比は0.5。有効なのは29本目から"}
# }
def _ultimate(high: np.ndarray, low: np.ndarray, close: np.ndarray) -> np.ndarray:
    before = _previous(close)
    floor = np.minimum(low, before)
    pressure = close - floor
    reach = np.maximum(high, before) - floor
    # 平均どうしの比は、和どうしの比と同じ
    fast, middle, slow = (_ratio(sma(pressure, n), sma(reach, n), 0.5) for n in (7, 14, 28))
    return 100 * (4 * fast + 2 * middle + slow) / 7
