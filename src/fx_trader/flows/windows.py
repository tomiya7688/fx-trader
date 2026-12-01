"""決まり(基準の時刻、入り、出、向き)から、取引と損益の分解を作ります。"""

import datetime as dt
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from fx_trader.flows.calendar import local_ms
from fx_trader.flows.prices import MIN_MS, Quotes, asof_index, lookup


# {
#   "責務": {"Rule": "時刻を決めて建てて閉じる決まり"},
#   "フィールド": {
#     "name": "名前", "anchor": "基準の現地時刻HH:MM", "tz": "時間帯の名前",
#     "entry_min": "基準から入りまでの分", "exit_min": "基準から出までの分",
#     "side": "+1は買い、-1は売り", "days": "日の種類", "pairs": "対象の銘柄"
#   }
# }
@dataclass(frozen=True)
class Rule:
    name: str
    anchor: str
    tz: str
    entry_min: int
    exit_min: int
    side: int
    days: str = "all"
    pairs: tuple[str, ...] = ()


# {
#   "責務": {"Trades": "取引ごとの損益の分解(bp)"},
#   "フィールド": {
#     "day": "現地の日付(1970年1月1日からの日数)", "entry_ms": "入りの時刻",
#     "gross": "中値の損益", "spread": "価格差の費用", "fee": "手数料", "net": "差し引き"
#   }
# }
@dataclass(frozen=True)
class Trades:
    day: np.ndarray
    entry_ms: np.ndarray
    gross: np.ndarray
    spread: np.ndarray
    fee: np.ndarray
    net: np.ndarray


# {
#   "責務": {"trades": "決まりを日の列に当て、約定できる価格で損益を分解する"},
#   "処理": [
#     "基準の時刻をUTCにして、入りと出の時刻を作る。遅れは入りだけに足す",
#     "買いは売値で建てて買値で閉じる。売りは逆にする",
#     "中値の損益との差を価格差の費用にし、片道の手数料の2回分を引く",
#     "入りか出の分が無い日は除く"
#   ],
#   "引数": {
#     "quotes": "Quotes", "rule": "Rule", "days": "現地の日付の列",
#     "delay_min": "入りの遅れ(分)", "fee_bp": "片道の手数料(bp)"
#   },
#   "戻り値": {"trades": "Trades"}
# }
def trades(
    quotes: Quotes,
    rule: Rule,
    days: Sequence[dt.date],
    delay_min: int = 0,
    fee_bp: float = 0.0,
) -> Trades:
    anchors = local_ms(days, rule.anchor, rule.tz)
    entry = anchors + (rule.entry_min + delay_min) * MIN_MS
    leave = anchors + rule.exit_min * MIN_MS
    bid_in, ask_in = lookup(quotes, entry)
    bid_out, ask_out = lookup(quotes, leave)
    mid_in, mid_out = (bid_in + ask_in) / 2, (bid_out + ask_out) / 2
    if rule.side > 0:
        gross = (mid_out / mid_in - 1) * 1e4
        done = (bid_out / ask_in - 1) * 1e4
    else:
        gross = (mid_in / mid_out - 1) * 1e4
        done = (bid_in / ask_out - 1) * 1e4
    ok = np.isfinite(done)
    number = np.array([(day - dt.date(1970, 1, 1)).days for day in days], dtype=np.int64)
    fee = np.full(int(ok.sum()), 2 * fee_bp)
    return Trades(number[ok], entry[ok], gross[ok], (gross - done)[ok], fee, done[ok] - 2 * fee_bp)


# {
#   "責務": {"path_profile": "基準の時刻の前後の中値の動きを、日ごとの列にする"},
#   "処理": [
#     "各日の基準と、ずらした時刻の直近の中値を引く(5分より古ければ欠け)",
#     "基準の中値との比をbpにする"
#   ],
#   "引数": {"quotes": "Quotes", "anchors_ms": "基準の時刻の列", "offsets": "ずらす分の列"},
#   "戻り値": {"path": "日×ずれの行列(bp)"}
# }
def path_profile(quotes: Quotes, anchors_ms: np.ndarray, offsets: np.ndarray) -> np.ndarray:
    times = anchors_ms[:, None] + offsets[None, :] * MIN_MS
    at = asof_index(quotes, times, 5)
    base = asof_index(quotes, anchors_ms, 5)
    mid = quotes.mid
    values = np.where(at >= 0, mid[at], np.nan)
    origin = np.where(base >= 0, mid[base], np.nan)
    return (values / origin[:, None] - 1) * 1e4
