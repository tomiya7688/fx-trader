# {
#   "責務": {"dedup": "同じ注文の番号を業者へ2回送らない"}
# }
import threading
from collections.abc import Callable
from dataclasses import replace

from fx_trader.trading.records import Order, OrderState


# {
#   "責務": {"_content": "同じ依頼かを比べる項目を取り出す"},
#   "引数": {"order": "注文"},
#   "戻り値": {"content": "銘柄、向き、数量、目的、建玉の組。建ての建玉は約定後に付くので除く"}
# }
def _content(order: Order) -> tuple[str, int, float, str, str | None]:
    position_id = None if order.purpose == "entry" else order.position_id
    return (order.symbol, order.side, order.units, order.purpose, position_id)


# {
#   "責務": {"SubmissionGuard": "送った注文を番号で覚え、2回目の送信を止める"},
#   "フィールド": {
#     "_orders": "番号ごとの注文(送信後は業者の応答)",
#     "_requests": "番号ごとの送る前の依頼の内容。比較はこちらを使う",
#     "_lock": "複数スレッドの排他"
#   },
#   "補足": ["記録はメモリだけです。再起動をまたぐ記録と照合はTraderの役割です"]
# }
class SubmissionGuard:
    # {
    #   "責務": {"__init__": "空の記録を持つ"},
    #   "処理": ["記録と排他を作る"],
    #   "引数": {},
    #   "戻り値": []
    # }
    def __init__(self) -> None:
        self._orders: dict[str, Order] = {}
        # 業者の応答で _orders を置き換えても、比較は送る前の依頼のままにする
        self._requests: dict[str, tuple[str, int, float, str, str | None]] = {}
        self._lock = threading.Lock()

    # {
    #   "責務": {"submit": "番号が初めての時だけ送る"},
    #   "処理": [
    #     "送る前に不明の状態で記録する",
    #     "記録があれば送らずに返す",
    #     "送れたら応答を記録する。例外の時は不明のまま残す"
    #   ],
    #   "引数": {"order": "送る前の注文", "send": "1回だけ業者へ送る関数"},
    #   "戻り値": {"order": "業者の応答か、記録した注文"},
    #   "エラー": {"ValueError": "同じ番号で内容が違う。sendの例外はそのまま出す"}
    # }
    def submit(self, order: Order, send: Callable[[], Order]) -> Order:
        with self._lock:
            known = self._orders.get(order.client_id)
            if known is not None:
                if self._requests[order.client_id] != _content(order):
                    raise ValueError(f"同じ注文の番号で内容が違います: {order.client_id}")
                return known
            self._requests[order.client_id] = _content(order)
            self._orders[order.client_id] = replace(order, state=OrderState.UNKNOWN)
        result = send()
        with self._lock:
            self._orders[order.client_id] = result
        return result
