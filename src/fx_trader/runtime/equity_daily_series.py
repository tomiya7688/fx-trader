"""株・ETFの日足の予想の、日次の円の列を作ります。

規則は scripts/research/equity_daily_run.py(版1の物差し)と同じです。
  - 建て方: p>0.5 かつ (2p−1)×直近20日の荒さ > 往復の費用 の日だけ、
    翌日の寄りで買い、同じ日の引けで売る。
  - 損益は決済の日(建てた日)に計上する。同じ日の買いは元手を均等に割る。
  - 費用は設定の [equity_daily.markets.<市場>] から引く。
    (往復の手数料・為替・スプレッド)。新しい仮定は作らない。
  - 日本株は円建て。米国株は円換算の関数(FREDのDEXJPUS等)が
    ある場合だけ作り、無ければ対象外として断る。
予想の確率と荒さは呼び出し側が作る(学び直しは行わない)。保留期間(CUTOFF_DAY 以降)の足は読まない。
取引時の規則(runtime/sessions.py の当日全決済)は変えない。この列は物差しの経路だけを使う。
設計: docs/features/symbol-promotion.md
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass

import numpy as np

# 保留期間の始め。これより後(この日を含む)の日は読まない(設計書の保留期間と同じ)
CUTOFF_DAY = "2026-08-29"


# {
#   "責務": {"EquityDays": "1銘柄の日足と、その日の予想の確率・荒さを保持する"},
#   "フィールド": {
#     "days": "日付(YYYY-MM-DD)の並び。日の順",
#     "opens": "寄値", "closes": "終値",
#     "prob": "日tの引けまでの値で出した、翌日の上昇の確率(分からない日はNaN)",
#     "magnitude": "日tまでの直近20日の値動きの絶対値の平均(分からない日はNaN)"
#   }
# }
@dataclass(frozen=True)
class EquityDays:
    days: tuple[str, ...]
    opens: np.ndarray
    closes: np.ndarray
    prob: np.ndarray
    magnitude: np.ndarray


# {
#   "責務": {"round_trip_cost": "市場の設定から往復の費用の割合を求める"},
#   "処理": ["片道の手数料×2と、片道の為替×2と、スプレッド(往復で1回分)を足す"],
#   "引数": {"market": "[equity_daily.markets.<市場>] の設定"},
#   "戻り値": {"cost": "往復の費用(価格に対する割合)"}
# }
def round_trip_cost(market: Mapping) -> float:
    return 2 * market["fee_per_side"] + 2 * market["fx_per_side"] + market["spread_rate"]


# {
#   "責務": {"trade_yen": "1銘柄の1日の建玉を、割り当ての元手と単元から決めて、費用の後の円を出す"},
#   "処理": [
#     "寄値を円に直して、単元の代金で割り当てを切り下げる",
#     "1単元も買えなければNoneを返す",
#     "値動きの損益を円にし、往復の費用を引く"
#   ],
#   "引数": {
#     "market": "市場の設定(lot、往復の費用に使う)", "open_px": "建ての寄値",
#     "close_px": "決済の終値", "alloc_jpy": "割り当ての元手(円)",
#     "fx_in": "建ての日の換算(円/通貨)", "fx_out": "決済の日の換算(円/通貨)"
#   },
#   "戻り値": {"net_yen": "費用の後の円。買えなければNone"}
# }
def trade_yen(
    market: Mapping,
    open_px: float,
    close_px: float,
    alloc_jpy: float,
    fx_in: float,
    fx_out: float,
) -> float | None:
    lot = market["lot"]
    price_jpy = open_px * fx_in
    lots = math.floor(alloc_jpy / (price_jpy * lot))
    if lots < 1:
        return None
    shares = lots * lot
    notional = shares * price_jpy
    gross = shares * (close_px * fx_out - open_px * fx_in)
    return gross - notional * round_trip_cost(market)


# {
#   "責務": {"daily_rows": "市場の全銘柄の予想を、建てた日ごとの費用の後の円の行にまとめる"},
#   "処理": [
#     "カットオフより前で、確率と荒さがそろう日tについて、規則を満たせば翌日(t+1)の寄りで建てる",
#     "同じ日の買いは元手を均等に割り、1単元も買えない取引は0円として数えない",
#     "建てた日(t+1)ごとに損益を合計する。予想の対象になった日は、建てなくても0円の行にする",
#     "米ドル建ての市場は、建ての日と決済の日の換算で円にする"
#   ],
#   "引数": {
#     "market": "市場の設定", "series": "銘柄名から1銘柄の日足への表",
#     "capital": "元手(円)",
#     "fx_on": "日付から円/ドルの値を返す関数(米ドル建ての時だけ必要)",
#     "cutoff_day": "読まない最初の日"
#   },
#   "戻り値": {"rows": "(日付, 費用の後の円)の一覧。日の順"},
#   "エラー": {"ValueError": "米ドル建てで換算の関数がない"}
# }
def daily_rows(
    market: Mapping,
    series: Mapping[str, EquityDays],
    capital: float,
    fx_on: Callable[[str], float] | None = None,
    cutoff_day: str = CUTOFF_DAY,
) -> list[tuple[str, float]]:
    jpy = market["currency"] == "JPY"
    if not jpy and fx_on is None:
        raise ValueError("米ドル建ての市場の円換算がないため、対象外です")
    cost = round_trip_cost(market)
    eligible: set[str] = set()
    entries: dict[str, list[tuple[str, int]]] = {}
    for symbol, item in series.items():
        for t in range(len(item.days) - 1):
            # 建てる日(t+1)が、読んでよい日より前で、予想がそろう日だけを使う
            day = item.days[t + 1]
            if day >= cutoff_day or not (
                np.isfinite(item.prob[t]) and np.isfinite(item.magnitude[t])
            ):
                continue
            eligible.add(day)
            p = float(item.prob[t])
            if p > 0.5 and (2 * p - 1) * float(item.magnitude[t]) > cost:
                entries.setdefault(day, []).append((symbol, t))
    yen_by_day = {day: 0.0 for day in eligible}
    for day, items in entries.items():
        alloc = capital / len(items)
        for symbol, t in items:
            item = series[symbol]
            fx_in = 1.0 if jpy else fx_on(item.days[t])
            fx_out = 1.0 if jpy else fx_on(item.days[t + 1])
            net = trade_yen(
                market, float(item.opens[t + 1]), float(item.closes[t + 1]), alloc, fx_in, fx_out
            )
            if net is not None:
                yen_by_day[day] += net
    return sorted(yen_by_day.items())
