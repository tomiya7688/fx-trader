# {
#   "責務": {"stats": "時間帯ごとの値動きとスプレッドの統計を計算する"}
# }
from collections.abc import Iterable
from dataclasses import dataclass
from decimal import Decimal

from fx_trader.models import MINUTE_MS, Bar

_HOUR_MS = 3_600_000
_JST_HOURS = 9


# {
#   "責務": {"HourlyStat": "日本時間の1つの時の統計を表す"},
#   "フィールド": {
#     "hour_jst": "時(0から23)", "count": "足の件数", "mean_abs_change": "1分の値動きの平均",
#     "spread_median": "スプレッドの中央値(なければNone)",
#     "spread_p90": "スプレッドの90%の値(なければNone)"
#   }
# }
@dataclass(frozen=True)
class HourlyStat:
    hour_jst: int
    count: int
    mean_abs_change: Decimal
    spread_median: Decimal | None
    spread_p90: Decimal | None


# {
#   "責務": {"_nearest_rank": "順位による方法で百分位の値を返す"},
#   "処理": ["切り上げた順位の値を返す"],
#   "引数": {"ordered": "昇順の値", "percent": "百分位(1から100)"},
#   "戻り値": {"value": "値。空ならNone"}
# }
def _nearest_rank(ordered: list[Decimal], percent: int) -> Decimal | None:
    if not ordered:
        return None
    rank = (percent * len(ordered) + 99) // 100
    return ordered[rank - 1]


# {
#   "責務": {"hourly_stats": "買値(または約定)と売値の足から、時ごとの統計を作る"},
#   "処理": [
#     "1分だけ前の足との終値の差を集める",
#     "同じ時刻の売値があればスプレッドを集める",
#     "時ごとに平均と百分位を計算する"
#   ],
#   "引数": {"bid": "昇順の買値か約定の足", "ask": "昇順の売値の足(なければ空)"},
#   "戻り値": {"stats": "時の順の統計"}
# }
def hourly_stats(bid: Iterable[Bar], ask: Iterable[Bar]) -> list[HourlyStat]:
    counts: dict[int, int] = {}
    changes: dict[int, list[Decimal]] = {}
    spreads: dict[int, list[Decimal]] = {}
    asks = iter(ask)
    current_ask = next(asks, None)
    previous: Bar | None = None
    for bar in bid:
        hour = (bar.start_ms // _HOUR_MS + _JST_HOURS) % 24
        counts[hour] = counts.get(hour, 0) + 1
        if previous is not None and bar.start_ms - previous.start_ms == MINUTE_MS:
            changes.setdefault(hour, []).append(abs(bar.close - previous.close))
        previous = bar
        # 売値を同じ時刻まで進める
        while current_ask is not None and current_ask.start_ms < bar.start_ms:
            current_ask = next(asks, None)
        if current_ask is not None and current_ask.start_ms == bar.start_ms:
            spreads.setdefault(hour, []).append(current_ask.close - bar.close)
    stats = []
    for hour in sorted(counts):
        moved = changes.get(hour, [])
        ordered = sorted(spreads.get(hour, []))
        mean = sum(moved, Decimal(0)) / len(moved) if moved else Decimal(0)
        stats.append(
            HourlyStat(
                hour,
                counts[hour],
                mean,
                _nearest_rank(ordered, 50),
                _nearest_rank(ordered, 90),
            )
        )
    return stats
