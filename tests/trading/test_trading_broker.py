from fx_trader.trading.broker import GuardedBroker, LiveGate
from fx_trader.trading.records import (
    CloseRequest,
    Order,
    OrderRequest,
    OrderState,
    StopRequest,
)


class Recorder:
    """呼ばれた操作を記録するだけの業者。実際の通信はしない"""

    name = "fake"
    virtual = False

    def __init__(self):
        self.calls = []

    def place_order(self, request):
        self.calls.append(("place_order", request))
        return Order(
            request.client_id,
            request.symbol,
            request.side,
            request.units,
            "entry",
            "market",
            OrderState.ACCEPTED,
            request.ts_ms,
            request.ts_ms,
        )

    def place_stop(self, request):
        self.calls.append(("place_stop", request))
        return self.place_order(OrderRequest(request.client_id, "X", 1, 1.0, 1.0, request.ts_ms))

    def close_position(self, request):
        self.calls.append(("close_position", request))
        return self.place_order(OrderRequest(request.client_id, "X", 1, 1.0, 1.0, request.ts_ms))

    def cancel_order(self, client_id, ts_ms):
        self.calls.append(("cancel_order", client_id))
        return self.place_order(OrderRequest(client_id, "X", 1, 1.0, 1.0, ts_ms))

    def list_orders(self):
        self.calls.append(("list_orders",))
        return ()

    def list_fills(self):
        self.calls.append(("list_fills",))
        return ()

    def list_positions(self):
        self.calls.append(("list_positions",))
        return ()

    def get_balance(self):
        self.calls.append(("get_balance",))
        return None


REQUEST = OrderRequest("e1", "USD_JPY", 1, 100.0, 1.0, 0)


def test_gate_is_disabled_by_default():
    inner = Recorder()
    broker = GuardedBroker(inner)
    order = broker.place_order(REQUEST)
    assert order.state == OrderState.REJECTED
    assert order.reason == "live_disabled"
    assert inner.calls == []


def test_enabled_but_unapproved_symbol_is_not_sent():
    inner = Recorder()
    broker = GuardedBroker(inner, LiveGate(enabled=True))
    assert broker.place_order(REQUEST).reason == "not_approved"
    assert inner.calls == []


def test_approved_without_enable_is_not_sent():
    inner = Recorder()
    broker = GuardedBroker(inner, LiveGate(enabled=False, approved_symbols=frozenset({"USD_JPY"})))
    assert broker.place_order(REQUEST).reason == "live_disabled"
    assert inner.calls == []


def test_enabled_and_approved_symbol_is_sent():
    inner = Recorder()
    broker = GuardedBroker(inner, LiveGate(True, frozenset({"USD_JPY"})))
    assert broker.place_order(REQUEST).state == OrderState.ACCEPTED
    assert inner.calls == [("place_order", REQUEST)]


def test_gate_can_be_replaced_with_other_approved_symbols():
    gate = LiveGate(enabled=True).with_approved(["EUR_JPY"])
    assert gate.reason("EUR_JPY") is None
    assert gate.reason("USD_JPY") == "not_approved"


def test_protective_operations_pass_even_when_disabled():
    inner = Recorder()
    broker = GuardedBroker(inner)
    broker.place_stop(StopRequest("s1", "p1", 99.0, 0))
    broker.close_position(CloseRequest("c1", "p1", None, 0, "user"))
    broker.cancel_order("s1", 0)
    broker.list_orders()
    broker.list_fills()
    broker.list_positions()
    broker.get_balance()
    names = [call[0] for call in inner.calls]
    assert names == [
        "place_stop",
        "place_order",
        "close_position",
        "place_order",
        "cancel_order",
        "place_order",
        "list_orders",
        "list_fills",
        "list_positions",
        "get_balance",
    ]
