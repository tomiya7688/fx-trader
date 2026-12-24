"""承認の取り消し(取消要求、再試行、失敗、取消済み)の検査。偽の接続だけを使う。"""

import pytest
from modes_data import D0, SYMBOL, at, cfg, change, open_every_day

from fx_trader.ledger.journal import load, save
from fx_trader.ledger.records import ModeChange, Order
from fx_trader.modes.gate import advance_revocations, guarded_submit
from fx_trader.modes.manager import ModeError, ModeManager, closes_real
from fx_trader.modes.promotion import ModeData
from fx_trader.modes.state import make_reason, restore
from fx_trader.modes.status import describe
from fx_trader.storage import Store
from fx_trader.trading.broker import BrokerTimeout, LiveGate
from fx_trader.trading.records import Order as AccountOrder
from fx_trader.trading.records import OrderRequest, OrderState, Position

OTHER = "EUR_JPY"
NOW = at(D0 + 1, 5)
PRACTICE = [
    change(at(D0, 2), scope, "practice", make_reason("approve")) for scope in ("all", SYMBOL, OTHER)
]


@pytest.fixture
def store(tmp_path):
    with Store(tmp_path / "fx.sqlite3") as opened:
        yield opened


def make(store, *records):
    save(store, list(records or PRACTICE))
    return ModeManager.open(store, cfg(), [SYMBOL, OTHER])


def order(client_id, state=OrderState.ACCEPTED, symbol=SYMBOL, purpose="entry"):
    return AccountOrder(client_id, symbol, 1, 1000.0, purpose, "market", state, 1, 1)


class FakeBroker:
    """注文と建玉を持つだけの偽の接続。fail=Trueなら取消に応答せず、down=Trueなら一覧も取れない"""

    def __init__(self, *orders):
        self.book = {item.client_id: item for item in orders}
        self.fail = False
        self.down = False
        self.cancelled = []
        self.positions = []

    def list_orders(self):
        if self.down:
            raise BrokerTimeout("down")
        return tuple(self.book.values())

    def cancel_order(self, client_id, ts_ms):
        self.cancelled.append(client_id)
        if self.fail:
            raise BrokerTimeout("no response")
        self.book[client_id] = order(client_id, OrderState.CANCELED)
        return self.book[client_id]

    def list_positions(self):
        return tuple(self.positions)


class FakeTrader:
    def __init__(self, broker, local=()):
        self.broker = broker
        self.orders = tuple(local)
        self.closed = []
        self.submitted = []

    def request_close(self, position_id, reason, ts_ms):
        self.closed.append(position_id)
        return True

    def submit_entry(self, request, stop_price):
        self.submitted.append(request)


def step(manager, trader, now_ms=NOW, recorded=()):
    return advance_revocations(manager, now_ms, trader, recorded)


def stage(manager, scope=SYMBOL):
    return manager.state.scope(scope).revoke


def test_request_stops_new_real_orders_at_once_but_not_virtual_ones(store):
    manager = make(store)
    manager.request_revoke(SYMBOL, NOW)
    assert stage(manager) == "requested" and manager.mode(SYMBOL) == "practice"
    assert manager.can_trade_real(SYMBOL) is False and manager.can_trade_real(OTHER) is True
    assert manager.may_enter("virtual", SYMBOL) is True
    assert manager.live_gate(LiveGate(enabled=True)).approved_symbols == {OTHER}
    trader = FakeTrader(FakeBroker())
    request = OrderRequest("c1", SYMBOL, 1, 1000.0, 1.0, NOW)
    assert guarded_submit(manager, trader, request, 100.0, "real").reason == "mode"
    assert trader.submitted == []


def test_cancels_only_entry_orders_and_demotes_when_nothing_is_left(store):
    manager = make(store)
    manager.request_revoke(SYMBOL, NOW)
    broker = FakeBroker(order("entry"), order("stop", purpose="stop"), order("other", symbol=OTHER))
    broker.positions = [Position("p1", SYMBOL, 1, 1000.0, 150.0, 1, 1.0, 1.0)]
    trader = FakeTrader(broker)
    changes = step(manager, trader)
    assert broker.cancelled == ["entry"]
    assert stage(manager) == "done" and manager.mode(SYMBOL) == "evaluation"
    assert manager.state.scope(SYMBOL).approved is False
    # 建玉は自動で決済しない
    assert trader.closed == [] and closes_real(changes) == []
    # 記録から復元しても同じ状態になる
    state = restore(load(store, ModeChange))
    assert state.scope(SYMBOL).revoke == "done" and state.resets == 0
    assert state.scope(SYMBOL).approved is False


def test_close_now_closes_the_positions_of_that_symbol_only(store):
    manager = make(store)
    manager.request_revoke(SYMBOL, NOW, close_now=True)
    broker = FakeBroker()
    broker.positions = [
        Position("p1", SYMBOL, 1, 1000.0, 150.0, 1, 1.0, 1.0),
        Position("p2", OTHER, 1, 1000.0, 160.0, 1, 1.0, 1.0),
    ]
    trader = FakeTrader(broker)
    step(manager, trader)
    assert trader.closed == ["p1"] and stage(manager) == "done"


@pytest.mark.parametrize("state", [OrderState.SENDING, OrderState.UNKNOWN])
def test_unconfirmed_orders_keep_the_request_pending(store, state):
    manager = make(store)
    manager.request_revoke(SYMBOL, NOW)
    # 業者の一覧に無いだけでは取消済みにしない
    trader = FakeTrader(FakeBroker(), local=[order("x", state)])
    assert step(manager, trader) == [] and stage(manager) == "requested"


def test_a_lost_connection_keeps_the_request_without_counting_retries(store):
    manager = make(store)
    manager.request_revoke(SYMBOL, NOW)
    broker = FakeBroker(order("entry"))
    broker.down = True
    for n in range(10):
        assert step(manager, FakeTrader(broker), NOW + n * 60_000) == []
    assert stage(manager) == "requested" and manager.state.scope(SYMBOL).revoke_tries == 0


def test_unresolved_real_order_in_the_ledger_blocks_completion(store):
    manager = make(store)
    manager.request_revoke(SYMBOL, NOW)
    real = Order("x", "real", SYMBOL, "fx", "buy", 1.0, 1.0, "entry", "unknown", 1, None, None)
    assert step(manager, None, recorded=[real]) == [] and stage(manager) == "requested"
    settled = Order("x", "real", SYMBOL, "fx", "buy", 1.0, 1.0, "entry", "cancelled", 2, None, None)
    step(manager, None, recorded=[real, settled])
    assert stage(manager) == "done"


def test_failing_cancel_is_retried_up_to_the_limit_then_waits_for_the_user(store):
    manager = make(store)
    manager.request_revoke(SYMBOL, NOW)
    broker = FakeBroker(order("entry"))
    broker.fail = True
    trader = FakeTrader(broker)
    step(manager, trader, NOW)
    assert stage(manager) == "retry"
    # 再試行の間隔の前は、取消を送り直さない
    step(manager, trader, NOW + 1000)
    assert len(broker.cancelled) == 1
    step(manager, trader, NOW + 10_000)
    step(manager, trader, NOW + 20_000)
    assert stage(manager) == "failed" and len(broker.cancelled) == 3
    step(manager, trader, NOW + 60_000)
    assert len(broker.cancelled) == 3 and manager.can_trade_real(SYMBOL) is False
    assert "entry" in load(store, ModeChange)[-1].reason
    manager.confirm_revoked(SYMBOL, NOW + 70_000)
    assert stage(manager) == "done" and manager.mode(SYMBOL) == "evaluation"


def test_confirm_is_only_for_a_failed_revocation(store):
    manager = make(store)
    with pytest.raises(ModeError):
        manager.confirm_revoked(SYMBOL, NOW)
    manager.request_revoke(SYMBOL, NOW)
    with pytest.raises(ModeError):
        manager.confirm_revoked(SYMBOL, NOW)


def test_request_needs_an_approval_and_is_not_repeated(store):
    manager = make(store, change(at(D0, 2), "all", "practice", make_reason("approve")))
    with pytest.raises(ModeError):
        manager.request_revoke(SYMBOL, NOW)
    with pytest.raises(ModeError):
        manager.request_revoke("NOPE", NOW)
    manager.request_revoke("all", NOW)
    with pytest.raises(ModeError):
        manager.request_revoke("all", NOW)


def test_revoking_the_whole_stops_every_symbol(store):
    manager = make(store)
    manager.request_revoke("all", NOW)
    assert not manager.can_trade_real(SYMBOL) and not manager.can_trade_real(OTHER)
    broker = FakeBroker(order("a"), order("b", symbol=OTHER))
    step(manager, FakeTrader(broker))
    assert sorted(broker.cancelled) == ["a", "b"]
    assert manager.mode("all") == "evaluation" and manager.state.scope(SYMBOL).approved is True


def test_bulk_revoke_of_every_scope(store):
    manager = make(store)
    for scope in (SYMBOL, OTHER, "all"):
        manager.request_revoke(scope, NOW)
    assert manager.pending_revocations() == ["all", SYMBOL, OTHER]
    step(manager, None)
    assert manager.pending_revocations() == []
    assert not any(item.approved for item in manager.state.scopes.values())


def test_no_automatic_resume_and_approval_is_refused_while_pending(store):
    manager = make(
        store,
        *PRACTICE,
        change(at(D0, 3), SYMBOL, "evaluation", make_reason("stop", ["S1"])),
    )
    manager.request_revoke(SYMBOL, NOW)
    assert "revoke" in manager.state.blocked(SYMBOL)
    data = ModeData([], [], open_every_day())
    manager.on_day_end(at(D0 + 2, 0), data)
    assert manager.mode(SYMBOL) == "evaluation"
    with pytest.raises(ModeError):
        manager.approve_symbol(SYMBOL, NOW, data)
    manager.start_practice(NOW)
    assert manager.mode(SYMBOL) == "evaluation"


def test_a_user_can_approve_again_after_done(store):
    manager = make(store)
    manager.request_revoke(SYMBOL, NOW)
    step(manager, None)
    manager._commit([ModeChange(NOW + 1, SYMBOL, "practice", make_reason("approve"))])
    assert stage(manager) is None and manager.can_trade_real(SYMBOL) is True


@pytest.mark.parametrize("reason", ["revoke:done", "revoke:retry", "revoke:nonsense", "revoke:"])
def test_a_broken_record_means_no_approval(store, reason):
    manager = make(store, *PRACTICE, change(at(D0, 3), SYMBOL, "practice", reason))
    assert manager.state.resets == 1
    assert not manager.can_trade_real(SYMBOL) and not manager.state.scope(SYMBOL).approved


def test_status_lines_show_the_revocation_in_japanese(store):
    manager = make(store)
    manager.request_revoke(SYMBOL, NOW)
    assert any("承認の取消中" in line for line in describe(manager.state))
