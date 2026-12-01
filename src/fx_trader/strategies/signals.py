# {
#   "責務": {"signals": "データ生成用の軽い戦略の合図を作る。注文は送らない"},
#   "補足": [
#     "合図は(1分足の位置, 向き)です。位置の足が終わった時刻が予測の時刻です",
#     "backtest.simulateにそのまま渡せます",
#     "時刻の合図は、その時刻までに終わった足だけから作ります。将来の足を使いません",
#     "時間帯固定の戦略は、日本時間の固定の時刻に買います。夏時間は考えない近似です",
#     "randomだけ乱数が要ります。同じ乱数の状態なら同じ合図になります"
#   ]
# }
import math
from collections.abc import Mapping
from dataclasses import dataclass, fields
from typing import Any

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from fx_trader.flows.calendar import gotobi_days
from fx_trader.models import MINUTE_MS
from fx_trader.predict.indicators import bollinger_position, rsi, sma
from fx_trader.predict.series import Series, resample
from fx_trader.predict.sessions import FX_CRYPTO_RULE, SessionRule

_DAY_MS = 86_400_000
_JST_MS = 9 * 3_600_000
# 時間帯固定の戦略の、日本時間の0時からの分
_TIMED_MINUTES = {
    "tokyo_open": 9 * 60,
    "europe_open": 16 * 60,
    "us_open": 22 * 60,
    "pre_fixing": 9 * 60 + 30,
    "gotobi_open": 9 * 60,
}
# 足でなく、固定の時刻で作る戦略
_TIMED = tuple(_TIMED_MINUTES)
# 戦略の名前。試した数はこの長さまで
STRATEGIES: tuple[str, ...] = (
    "random",
    "ma_cross",
    "momentum",
    "rsi_reversal",
    "bollinger_reversal",
    "donchian_breakout",
    "prev_day_breakout",
    *_TIMED,
)


# {
#   "責務": {
#     "StrategySettings": "戦略の初期値を保持する。値は仮置きで、結果を見て選ぶためのものではない"
#   },
#   "フィールド": {
#     "step_min": "予測の間隔(分)。足をまとめる分", "random_rate": "randomが各時刻で建てる確率",
#     "ma_fast": "短期の移動平均の本数", "ma_slow": "長期の移動平均の本数",
#     "momentum_min": "momentumが変化を見る分", "rsi_n": "RSIの本数",
#     "rsi_low": "RSIの買いの上限", "rsi_high": "RSIの売りの下限",
#     "boll_n": "ボリンジャーの本数", "boll_edge": "標準偏差の2倍を1とした、逆張りに入る離れ",
#     "donchian_n": "ドンチャンの本数"
#   }
# }
@dataclass(frozen=True)
class StrategySettings:
    step_min: int = 15
    random_rate: float = 0.1
    ma_fast: int = 5
    ma_slow: int = 20
    momentum_min: int = 240
    rsi_n: int = 14
    rsi_low: float = 30.0
    rsi_high: float = 70.0
    boll_n: int = 20
    boll_edge: float = 1.0
    donchian_n: int = 20


# {
#   "責務": {"strategy_settings_from": "名前と値の対応(設定ファイルの表)から、戦略の設定を作る"},
#   "処理": [
#     "知らない項目、型の違い(整数の項目に小数、真偽値)、範囲の外を拒否する",
#     "指定のない項目は初期値"
#   ],
#   "引数": {"values": "StrategySettingsの項目名から値への対応"},
#   "戻り値": {"settings": "戦略の設定"},
#   "エラー": {"ValueError": "知らない項目、型が違う、範囲の外"}
# }
def strategy_settings_from(values: Mapping[str, Any]) -> StrategySettings:
    defaults = StrategySettings()
    known = {item.name for item in fields(StrategySettings)}
    unknown = set(values) - known
    if unknown:
        raise ValueError(f"知らない戦略の設定です: {sorted(unknown)}")
    for name, value in values.items():
        integer = isinstance(getattr(defaults, name), int)
        ok = isinstance(value, int) if integer else isinstance(value, int | float)
        if isinstance(value, bool) or not ok or not math.isfinite(value):
            raise ValueError(f"戦略の設定の型が違います: {name}={value!r}")
        if name == "random_rate" and not 0 <= value <= 1:
            raise ValueError("random_rate は0から1にします")
        if name in ("rsi_low", "rsi_high") and not 0 <= value <= 100:
            raise ValueError(f"{name} は0から100にします")
        if name not in ("random_rate", "rsi_low", "rsi_high") and value <= 0:
            raise ValueError(f"{name} は正の値にします")
    return StrategySettings(**values)


# {
#   "責務": {"generate_signals": "戦略の合図を、時刻の順に作る"},
#   "処理": [
#     "時間帯固定の戦略は、1分足から日本時間の固定の時刻の位置を探す",
#     "他の戦略は、予測の間隔の足にまとめて、足ごとの向きを求める",
#     "向きがある足の、最後の1分足の位置を合図にする"
#   ],
#   "引数": {
#     "name": "STRATEGIESの名前", "series": "1分足", "settings": "戦略の設定",
#     "rule": "取引日の規則(prev_day_breakoutの日の区切り)", "rng": "乱数。randomだけ必要"
#   },
#   "戻り値": {"signals": "(位置, 向き)の一覧。位置の昇順、向きは1か-1"},
#   "エラー": {"ValueError": "知らない戦略、randomに乱数がない"}
# }
def generate_signals(
    name: str,
    series: Series,
    settings: StrategySettings | None = None,
    rule: SessionRule = FX_CRYPTO_RULE,
    rng: np.random.Generator | None = None,
) -> list[tuple[int, int]]:
    if name not in STRATEGIES:
        raise ValueError(f"知らない戦略です: {name!r}")
    settings = settings or StrategySettings()
    if name in _TIMED:
        return _timed(name, series)
    bars = resample(series, settings.step_min)
    if not len(bars.ts_ms):
        return []
    if name == "random":
        if rng is None:
            raise ValueError("randomには乱数が必要です")
        direction = _random(len(bars.ts_ms), settings.random_rate, rng)
    else:
        direction = _BAR_STRATEGIES[name](bars, settings, rule)
    # まとめた足の最後の1分足の位置
    last_ms = bars.ts_ms + (settings.step_min - 1) * MINUTE_MS
    position = np.searchsorted(series.ts_ms, last_ms)
    chosen = np.flatnonzero(direction != 0)
    return [(int(position[i]), int(direction[i])) for i in chosen]


# {
#   "責務": {"direction_now": "確定した足までの系列から、今建てる向きを返す"},
#   "処理": ["合図を作り、系列の最後の足が合図の足なら、その向きを返す"],
#   "引数": {
#     "name": "戦略の名前", "series": "今までの確定した1分足", "settings": "設定",
#     "rule": "規則", "rng": "乱数"
#   },
#   "戻り値": {"direction": "買いが1、売りが-1、建てないは0"},
#   "エラー": {"ValueError": "generate_signalsと同じ"},
#   "補足": ["口座の複数化が入ったら、口座の方針から呼びます。実口座には流しません"]
# }
def direction_now(
    name: str,
    series: Series,
    settings: StrategySettings | None = None,
    rule: SessionRule = FX_CRYPTO_RULE,
    rng: np.random.Generator | None = None,
) -> int:
    if not len(series.ts_ms):
        return 0
    last = len(series.ts_ms) - 1
    for position, direction in reversed(generate_signals(name, series, settings, rule, rng)):
        if position == last:
            return direction
        if position < last:
            break
    return 0


# {
#   "責務": {"_random": "足ごとに、確率で買いか売りを等確率で選ぶ"},
#   "引数": {"size": "足の数", "rate": "建てる確率", "rng": "乱数"},
#   "戻り値": {"direction": "足ごとの向き(1、-1、0)"}
# }
def _random(size: int, rate: float, rng: np.random.Generator) -> np.ndarray:
    fire = rng.random(size) < rate
    side = np.where(rng.random(size) < 0.5, 1, -1)
    return np.where(fire, side, 0)


# {
#   "責務": {"_timed": "日本時間の固定の時刻に終わる足を合図にする"},
#   "引数": {"name": "時間帯固定の戦略の名前", "series": "1分足"},
#   "戻り値": {"signals": "買いの合図の一覧"}
# }
def _timed(name: str, series: Series) -> list[tuple[int, int]]:
    local = series.ts_ms + MINUTE_MS + _JST_MS
    minute = (local % _DAY_MS) // MINUTE_MS
    hit = (minute == _TIMED_MINUTES[name]) & _contiguous(series)
    if name == "gotobi_open":
        days = (local // _DAY_MS).astype("datetime64[D]")
        found: set = set()
        if days.size:
            found = gotobi_days(days.min().astype(object), days.max().astype(object))
        hit &= np.isin(days, np.array(sorted(found), dtype="datetime64[D]"))
    return [(int(i), 1) for i in np.flatnonzero(hit)]


# {
#   "責務": {"_contiguous": "前の足が1分前にある足を返す"},
#   "処理": ["欠けの直後の足を除く。先頭の足は残す"],
#   "引数": {"series": "1分足"},
#   "戻り値": {"mask": "足ごとの真偽"}
# }
def _contiguous(series: Series) -> np.ndarray:
    mask = np.ones(len(series.ts_ms), dtype=bool)
    mask[1:] = np.diff(series.ts_ms) == MINUTE_MS
    return mask


# {
#   "責務": {"_ma_cross": "短期の移動平均が長期を上に抜けたら買い、下に抜けたら売りにする"},
#   "引数": {"bars": "まとめた足", "settings": "設定", "rule": "規則"},
#   "戻り値": {"direction": "足ごとの向き"}
# }
def _ma_cross(bars: Series, settings: StrategySettings, rule: SessionRule) -> np.ndarray:
    gap = sma(bars.close, settings.ma_fast) - sma(bars.close, settings.ma_slow)
    before = np.concatenate([[np.nan], gap[:-1]])
    with np.errstate(invalid="ignore"):
        up = (before <= 0) & (gap > 0)
        down = (before >= 0) & (gap < 0)
    return up.astype(int) - down.astype(int)


# {
#   "責務": {"_momentum": "直近の変化の向きに乗る"},
#   "引数": {"bars": "まとめた足", "settings": "設定", "rule": "規則"},
#   "戻り値": {"direction": "足ごとの向き"}
# }
def _momentum(bars: Series, settings: StrategySettings, rule: SessionRule) -> np.ndarray:
    count = max(1, settings.momentum_min // settings.step_min)
    change = np.full(len(bars.ts_ms), np.nan)
    change[count:] = bars.close[count:] - bars.close[:-count]
    return np.nan_to_num(np.sign(change)).astype(int)


# {
#   "責務": {"_rsi_reversal": "RSIが低すぎれば買い、高すぎれば売りにする"},
#   "引数": {"bars": "まとめた足", "settings": "設定", "rule": "規則"},
#   "戻り値": {"direction": "足ごとの向き"}
# }
def _rsi_reversal(bars: Series, settings: StrategySettings, rule: SessionRule) -> np.ndarray:
    value = rsi(bars.close, settings.rsi_n)
    with np.errstate(invalid="ignore"):
        return (value < settings.rsi_low).astype(int) - (value > settings.rsi_high).astype(int)


# {
#   "責務": {"_bollinger_reversal": "移動平均から下に離れすぎれば買い、上に離れすぎれば売りにする"},
#   "引数": {"bars": "まとめた足", "settings": "設定", "rule": "規則"},
#   "戻り値": {"direction": "足ごとの向き"}
# }
def _bollinger_reversal(bars: Series, settings: StrategySettings, rule: SessionRule) -> np.ndarray:
    value = bollinger_position(bars.close, settings.boll_n)
    with np.errstate(invalid="ignore"):
        return (value < -settings.boll_edge).astype(int) - (value > settings.boll_edge).astype(int)


# {
#   "責務": {"_donchian_breakout": "直前の高値を抜けたら買い、安値を抜けたら売りにする"},
#   "処理": ["直前n本(その足を含まない)の高値と安値を、終値が初めて超えた足だけ合図にする"],
#   "引数": {"bars": "まとめた足", "settings": "設定", "rule": "規則"},
#   "戻り値": {"direction": "足ごとの向き"}
# }
def _donchian_breakout(bars: Series, settings: StrategySettings, rule: SessionRule) -> np.ndarray:
    count = settings.donchian_n
    high = np.full(len(bars.ts_ms), np.nan)
    low = np.full(len(bars.ts_ms), np.nan)
    if len(bars.ts_ms) > count:
        # 位置iの水準は、位置i-countからi-1まで
        high[count:] = sliding_window_view(bars.high[:-1], count).max(axis=1)
        low[count:] = sliding_window_view(bars.low[:-1], count).min(axis=1)
    return _crossing(bars.close, high, low)


# {
#   "責務": {"_prev_day_breakout": "前の取引日の高値を抜けたら買い、安値を抜けたら売りにする"},
#   "処理": [
#     "取引日ごとの高値と安値を求め、次の取引日の水準にする",
#     "水準を超えた最初の足だけ合図にする"
#   ],
#   "引数": {"bars": "まとめた足", "settings": "設定", "rule": "取引日の規則"},
#   "戻り値": {"direction": "足ごとの向き"}
# }
def _prev_day_breakout(bars: Series, settings: StrategySettings, rule: SessionRule) -> np.ndarray:
    day = np.asarray(rule.trading_day(bars.ts_ms))
    days, first = np.unique(day, return_index=True)
    day_high = np.maximum.reduceat(bars.high, first)
    day_low = np.minimum.reduceat(bars.low, first)
    # 日ごとの水準を、1日ずらして次の日に当てる
    level_high = np.concatenate([[np.nan], day_high[:-1]])
    level_low = np.concatenate([[np.nan], day_low[:-1]])
    # 前の日が連続していない(欠けた)日は使わない
    gap = np.concatenate([[True], np.diff(days) != 1])
    level_high[gap] = np.nan
    level_low[gap] = np.nan
    which = np.searchsorted(days, day)
    return _crossing(bars.close, level_high[which], level_low[which])


# {
#   "責務": {"_crossing": "終値が水準を新しく超えた足の向きを返す"},
#   "処理": ["前の足の終値が水準の内側で、今の足の終値が外側になった足だけ選ぶ"],
#   "引数": {"close": "終値", "high": "上の水準", "low": "下の水準"},
#   "戻り値": {"direction": "上抜けが1、下抜けが-1"}
# }
def _crossing(close: np.ndarray, high: np.ndarray, low: np.ndarray) -> np.ndarray:
    before = np.concatenate([[np.nan], close[:-1]])
    with np.errstate(invalid="ignore"):
        up = (close > high) & ~(before > high)
        down = (close < low) & ~(before < low)
    return up.astype(int) - down.astype(int)


_BAR_STRATEGIES = {
    "ma_cross": _ma_cross,
    "momentum": _momentum,
    "rsi_reversal": _rsi_reversal,
    "bollinger_reversal": _bollinger_reversal,
    "donchian_breakout": _donchian_breakout,
    "prev_day_breakout": _prev_day_breakout,
}
