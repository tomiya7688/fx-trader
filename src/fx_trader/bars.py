# {
#   "責務": {"bars": "届いた気配から、買値と売値の1分足を作る"}
# }
from dataclasses import dataclass
from decimal import Decimal

from fx_trader.models import MINUTE_MS, Bar, Quote


# {
#   "責務": {"_Side": "作成中の足の片側(買値か売値)を保持する"},
#   "フィールド": {"open": "始値", "high": "高値", "low": "安値", "close": "終値"}
# }
@dataclass
class _Side:
    open: Decimal
    high: Decimal
    low: Decimal
    close: Decimal

    # {
    #   "責務": {"add": "価格を足に反映する"},
    #   "処理": ["高値と安値を広げる", "新しい価格なら終値を更新する"],
    #   "引数": {"price": "価格", "newest": "これまでで最も新しい時刻の価格か"},
    #   "戻り値": []
    # }
    def add(self, price: Decimal, newest: bool) -> None:
        self.high = max(self.high, price)
        self.low = min(self.low, price)
        if newest:
            self.close = price


# {
#   "責務": {"_Minute": "作成中の1分を保持する"},
#   "フィールド": {
#     "start_ms": "分の開始", "last_ms": "最も新しい気配の時刻",
#     "bid": "買値の足", "ask": "売値の足"
#   }
# }
@dataclass
class _Minute:
    start_ms: int
    last_ms: int
    bid: _Side
    ask: _Side


# {
#   "責務": {"MinuteBarBuilder": "銘柄ごとに作成中の1分足を持ち、分が進んだら確定する"},
#   "フィールド": {"_minutes": "(取得元, 銘柄)ごとの作成中の分"},
#   "処理": ["気配を作成中の足に反映する", "次の分の気配で前の分を返す"]
# }
class MinuteBarBuilder:
    # {
    #   "責務": {"__init__": "空の状態を作る"},
    #   "処理": ["作成中の分を空にする"],
    #   "引数": {},
    #   "戻り値": []
    # }
    def __init__(self) -> None:
        self._minutes: dict[tuple[str, str], _Minute] = {}

    # {
    #   "責務": {"add": "気配を反映し、確定した足があれば返す"},
    #   "処理": [
    #     "前の分の遅れた気配は無視する",
    #     "同じ分なら足を更新する",
    #     "次の分なら前の分の足を返して作り直す。間の分は作らない"
    #   ],
    #   "引数": {"quote": "気配"},
    #   "戻り値": {"bars": "確定した買値と売値の足。なければ空"}
    # }
    def add(self, quote: Quote) -> list[Bar]:
        key = (quote.source, quote.symbol)
        start = quote.ts_ms - quote.ts_ms % MINUTE_MS
        current = self._minutes.get(key)
        if current is not None and start < current.start_ms:
            return []
        if current is not None and start == current.start_ms:
            newest = quote.ts_ms >= current.last_ms
            current.bid.add(quote.bid, newest)
            current.ask.add(quote.ask, newest)
            current.last_ms = max(current.last_ms, quote.ts_ms)
            return []
        self._minutes[key] = _Minute(
            start,
            quote.ts_ms,
            _Side(quote.bid, quote.bid, quote.bid, quote.bid),
            _Side(quote.ask, quote.ask, quote.ask, quote.ask),
        )
        if current is None:
            return []
        return [
            Bar(
                quote.source,
                quote.symbol,
                current.start_ms,
                price_type,
                side.open,
                side.high,
                side.low,
                side.close,
                "quote",
            )
            for price_type, side in (("bid", current.bid), ("ask", current.ask))
        ]
