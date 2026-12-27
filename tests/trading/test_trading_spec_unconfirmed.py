from decimal import Decimal
from types import SimpleNamespace

from fx_trader.brokers.errors import SpecUnconfirmed
from fx_trader.models import MINUTE_MS, Quote
from fx_trader.modes.gate import _cancel
from fx_trader.predict.backtest import Costs
from fx_trader.trading.records import OrderRequest, OrderState
from fx_trader.trading.trader import MemoryJournal, Trader, TraderConfig
from fx_trader.trading.virtual import VirtualAccount, VirtualConfig

COSTS = Costs(fee_rate=0.001, slippage_spreads=0.5)
T0 = 1_700_000_000_000


def quote(ts, bid=100.0, ask=100.5, symbol="USD_JPY"):
    return Quote("gmo_fx", symbol, ts, Decimal(str(bid)), Decimal(str(ask)))


# {
#   "責務": {"UnconfirmedAccount": "指定の操作は業者へ送らず SpecUnconfirmed を投げる"},
#   "フィールド": {
#     "unconfirmed": "仕様未確認で止める操作の名前の集合",
#     "calls": "呼ばれた操作の名前"
#   },
#   "補足": ["送っていないので、仮想口座の処理は一度も呼ばない"]
# }
class UnconfirmedAccount(VirtualAccount):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.unconfirmed = set()
        self.calls = []

    def _maybe_stop(self, name):
        self.calls.append(name)
        if name in self.unconfirmed:
            raise SpecUnconfirmed(f"{name}は仕様が未確認です")

    def place_order(self, request):
        self._maybe_stop("place_order")
        return super().place_order(request)

    def place_stop(self, request):
        self._maybe_stop("place_stop")
        return super().place_stop(request)

    def close_position(self, request):
        self._maybe_stop("close_position")
        return super().close_position(request)

    def cancel_order(self, client_id, ts_ms):
        self._maybe_stop("cancel_order")
        return super().cancel_order(client_id, ts_ms)


# {
#   "責務": {"make": "仕様未確認の業者を繋いだTraderを作る"},
#   "引数": {"unconfirmed": "仕様未確認で止める操作の名前"},
#   "戻り値": {"parts": "(業者, 記録先, Trader)"}
# }
def make(unconfirmed=()):
    broker = UnconfirmedAccount("gmo_fx", 1_000_000.0, VirtualConfig(COSTS))
    broker.unconfirmed = set(unconfirmed)
    journal = MemoryJournal()
    return broker, journal, Trader(broker, journal, TraderConfig())


def request(client_id="e1", ts=T0):
    return OrderRequest(client_id, "USD_JPY", 1, 100.0, 1.0, ts)


# {
#   "責務": {"enter": "未確認の操作が無い状態で建て、逆指値まで置いた建玉を作る"},
#   "引数": {"broker": "業者", "trader": "Trader"},
#   "戻り値": {"position_id": "建玉の番号"}
# }
def enter(broker, trader):
    broker.on_quote(quote(T0))
    assert trader.submit_entry(request(), 99.0).reason == "ok"
    broker.on_quote(quote(T0 + MINUTE_MS))
    trader.step(T0 + MINUTE_MS)
    (position,) = broker.list_positions()
    return position.position_id


# {
#   "責務": {"last_record": "記録の中で、指定の番号の最後の注文を返す"},
#   "引数": {"journal": "記録先", "client_id": "注文の番号"},
#   "戻り値": {"order": "最後の記録。無ければNone"}
# }
def last_record(journal, client_id):
    found = [o for o in journal.records if o.client_id == client_id]
    return found[-1] if found else None


# {
#   "責務": {"unsettled_sends": "注文ごとの最後の記録が、送信中か不明のまま残っている番号を返す"},
#   "引数": {"journal": "記録先"},
#   "戻り値": {"ids": "送信中か不明で終わっている注文の番号"}
# }
def unsettled_sends(journal):
    latest = {}
    for order in journal.records:
        latest[order.client_id] = order.state
    return [
        cid for cid, state in latest.items() if state in (OrderState.SENDING, OrderState.UNKNOWN)
    ]


# 送る前に仕様未確認で止まった注文は、送っていない拒否として記録する


# {
#   "責務": "建ての未確認は拒否として記録する",
#   "引数": [],
#   "戻り値": []
# }
def test_entry_unconfirmed_is_recorded_as_rejected_not_unknown():
    broker, journal, trader = make(unconfirmed={"place_order"})
    broker.on_quote(quote(T0))
    result = trader.submit_entry(request(), 99.0)
    assert result.order is not None
    assert result.order.state == OrderState.REJECTED
    assert result.order.reason == "unconfirmed"
    assert last_record(journal, "e1").state == OrderState.REJECTED
    assert not unsettled_sends(journal)
    assert any(alert.code == "spec_unconfirmed" for alert in trader.alerts)


# {
#   "責務": "逆指値の未確認は拒否にし決済へ進む",
#   "引数": [],
#   "戻り値": []
# }
def test_stop_unconfirmed_is_rejected_then_position_is_closed():
    broker, journal, trader = make(unconfirmed={"place_stop"})
    broker.on_quote(quote(T0))
    trader.submit_entry(request(), 99.0)
    broker.on_quote(quote(T0 + MINUTE_MS))
    trader.step(T0 + MINUTE_MS)
    stop_records = [o for o in journal.records if o.kind == "stop"]
    assert stop_records[-1].state == OrderState.REJECTED
    assert stop_records[-1].reason == "unconfirmed"
    assert not unsettled_sends(journal)
    assert any(alert.code == "stop_failed" for alert in trader.alerts)
    # 逆指値が出せないので、建玉を守るために決済へ進む
    assert broker.calls.count("close_position") == 1


# {
#   "責務": "決済の未確認は緊急停止で知らせる",
#   "引数": [],
#   "戻り値": []
# }
def test_close_unconfirmed_is_rejected_and_reported_as_failed():
    broker, journal, trader = make()
    position_id = enter(broker, trader)
    broker.unconfirmed = {"close_position"}
    assert trader.request_close(position_id, "user", T0 + 2 * MINUTE_MS)
    broker.on_quote(quote(T0 + 2 * MINUTE_MS))
    trader.step(T0 + 2 * MINUTE_MS)
    close_records = [o for o in journal.records if o.purpose == "close"]
    assert close_records[-1].state == OrderState.REJECTED
    assert close_records[-1].reason == "unconfirmed"
    assert not unsettled_sends(journal)
    # 決済が出せないことは、緊急停止と通知で利用者に分かる
    assert trader.emergency
    assert any(alert.code == "close_failed" for alert in trader.alerts)
    assert len(broker.list_positions()) == 1


# {
#   "責務": "取消の未確認で例外を出さず決済しない",
#   "引数": [],
#   "戻り値": []
# }
def test_cancel_unconfirmed_during_close_does_not_crash_or_send_close():
    broker, journal, trader = make()
    position_id = enter(broker, trader)
    assert len([o for o in journal.records if o.kind == "stop"]) >= 1
    broker.unconfirmed = {"cancel_order"}
    assert trader.request_close(position_id, "user", T0 + 2 * MINUTE_MS)
    broker.on_quote(quote(T0 + 2 * MINUTE_MS))
    # 例外で止まらず、取消を送っていない逆指値が残ったまま、決済は送らない
    trader.step(T0 + 2 * MINUTE_MS)
    assert "close_position" not in broker.calls
    assert trader.emergency
    assert any(alert.code == "cancel_unsent" for alert in trader.alerts)
    stop = [o for o in journal.records if o.kind == "stop"][-1]
    assert stop.state == OrderState.ACCEPTED


# {
#   "責務": "門の取消の未確認は未決着として返す",
#   "引数": [],
#   "戻り値": []
# }
def test_gate_cancel_unconfirmed_is_not_settled_and_does_not_raise():
    class Broker:
        def cancel_order(self, client_id, ts_ms):
            raise SpecUnconfirmed("取消は仕様が未確認です")

    trader = SimpleNamespace(broker=Broker())
    assert _cancel(trader, "e1", T0) is False
