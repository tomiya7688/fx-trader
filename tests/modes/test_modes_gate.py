from dataclasses import replace
from decimal import Decimal

import pytest
from modes_data import D0, SYMBOL, at, cfg, change, open_every_day, trade

from fx_trader.ledger.journal import save
from fx_trader.models import MINUTE_MS, Quote
from fx_trader.modes.gate import close_real, guarded_submit
from fx_trader.modes.manager import ModeManager, closes_real
from fx_trader.modes.promotion import ModeData
from fx_trader.modes.state import make_reason
from fx_trader.predict.backtest import Costs
from fx_trader.storage import Store
from fx_trader.trading.broker import GuardedBroker, LiveGate
from fx_trader.trading.records import OrderRequest
from fx_trader.trading.trader import MemoryJournal, Trader
from fx_trader.trading.virtual import VirtualAccount, VirtualConfig

T0 = 1_700_000_000_000
PRACTICE = [
    change(at(D0, 2), "all", "practice", make_reason("approve")),
    change(at(D0, 2), SYMBOL, "practice", make_reason("approve")),
]


class Counting(VirtualAccount):
    """建ての注文が届いた回数を数える。実際の業者への送信の代わり"""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.entries = 0

    def place_order(self, request):
        self.entries += 1
        return super().place_order(request)


def quote(ts, symbol=SYMBOL):
    return Quote("gmo_fx", symbol, ts, Decimal("100.0"), Decimal("100.5"))


def request(client_id="e1", symbol=SYMBOL):
    return OrderRequest(client_id, symbol, 1, 100.0, 1.0, T0)


@pytest.fixture
def store(tmp_path):
    with Store(tmp_path / "fx.sqlite3") as opened:
        yield opened


def manager_with(store, *records):
    if records:
        save(store, list(records))
    return ModeManager.open(store, cfg(), [SYMBOL, "EUR_JPY"])


def make_trader():
    broker = Counting(
        "gmo_fx", 1_000_000.0, VirtualConfig(Costs(fee_rate=0.001, slippage_spreads=0.5))
    )
    broker.on_quote(quote(T0))
    return broker, Trader(broker, MemoryJournal())


def test_a_never_approved_symbol_sends_no_real_order(store):
    manager = manager_with(store)
    broker, trader = make_trader()
    result = guarded_submit(manager, trader, request(), 99.0, "real")
    assert (result.order, result.reason) == (None, "mode")
    assert broker.entries == 0


def test_approving_only_the_symbol_still_sends_no_real_order(store):
    manager = manager_with(store, change(at(D0, 2), SYMBOL, "practice", make_reason("approve")))
    broker, trader = make_trader()
    assert guarded_submit(manager, trader, request(), 99.0, "real").reason == "mode"
    assert broker.entries == 0


def test_an_approved_symbol_with_a_practicing_whole_can_send(store):
    manager = manager_with(store, *PRACTICE)
    broker, trader = make_trader()
    assert guarded_submit(manager, trader, request(), 99.0, "real").reason == "ok"
    assert broker.entries == 1
    # 承認していない別の銘柄は送れない
    assert guarded_submit(manager, trader, request("e2", "EUR_JPY"), 99.0, "real").reason == "mode"
    assert broker.entries == 1


def test_virtual_orders_continue_in_every_mode_and_real_orders_stop_in_emergency(store):
    manager = manager_with(store, *PRACTICE)
    manager.emergency("price_gap", "価格が届きません", at(D0 + 1, 1))
    broker, trader = make_trader()
    assert guarded_submit(manager, trader, request(), 99.0, "real").reason == "mode"
    assert broker.entries == 0
    assert guarded_submit(manager, trader, request(), 99.0, "virtual").reason == "ok"
    assert broker.entries == 1


def test_a_restart_in_evaluation_sends_no_real_order(store):
    manager_with(store, *PRACTICE)
    reopened = ModeManager.open(store, cfg(), [SYMBOL])
    # 緊急停止の後に再起動しても、実践には戻らない
    reopened.emergency("price_gap", "x", at(D0 + 1, 1))
    again = ModeManager.open(store, cfg(), [SYMBOL])
    assert again.mode() == "emergency"
    assert again.may_enter("real", SYMBOL) is False


def test_the_live_gate_follows_the_modes_even_without_the_guarded_submit(store):
    manager = manager_with(store)
    inner, _ = make_trader()
    base = LiveGate(enabled=True)
    guarded = GuardedBroker(inner, manager.live_gate(base))
    order = guarded.place_order(request())
    assert order.state.value == "rejected" and inner.entries == 0
    assert manager.live_gate(base).approved_symbols == frozenset()
    practicing = manager_with(store, *PRACTICE)
    assert practicing.live_gate(base).approved_symbols == frozenset({SYMBOL})
    practicing.user_stop(at(D0 + 1, 1))
    assert practicing.live_gate(base).approved_symbols == frozenset()


def open_position(broker, trader):
    assert trader.submit_entry(request(), 90.0).reason == "ok"
    broker.on_quote(quote(T0 + MINUTE_MS))
    trader.step(T0 + MINUTE_MS)
    (position,) = broker.list_positions()
    return position.position_id


def test_stopping_the_whole_closes_the_real_positions(store):
    manager = manager_with(store, *PRACTICE)
    broker, trader = make_trader()
    open_position(broker, trader)
    changes = manager.on_tick(at(D0 + 1, 5), _real_loss_data(-100_000))
    assert closes_real(changes) == ["all"]
    ids = close_real(trader, changes, T0 + 2 * MINUTE_MS)
    assert len(ids) == 1
    broker.on_quote(quote(T0 + 3 * MINUTE_MS))
    trader.step(T0 + 3 * MINUTE_MS)
    assert broker.list_positions() == ()


def test_stopping_one_symbol_closes_only_its_real_positions(store):
    manager = manager_with(store, *PRACTICE)
    broker, trader = make_trader()
    open_position(broker, trader)
    stop = change(at(D0 + 1, 5), "EUR_JPY", "evaluation", make_reason("stop", ["S1"]))
    assert close_real(trader, [stop], T0 + 2 * MINUTE_MS) == []
    stop = change(at(D0 + 1, 5), SYMBOL, "evaluation", make_reason("stop", ["S1"]))
    assert len(close_real(trader, [stop], T0 + 2 * MINUTE_MS)) == 1
    assert manager.mode(SYMBOL) == "practice"


def test_an_emergency_change_does_not_close_positions(store):
    manager = manager_with(store, *PRACTICE)
    broker, trader = make_trader()
    open_position(broker, trader)
    changes = manager.emergency("price_gap", "x", at(D0 + 1, 1))
    assert close_real(trader, changes, T0 + 2 * MINUTE_MS) == []
    assert len(broker.list_positions()) == 1


def _real_loss_data(pnl):
    return ModeData([trade(D0 + 1, pnl, "real")], [], open_every_day())


def test_stop_rule_closing_waits_while_an_emergency_holds_the_trader(store):
    manager = manager_with(store, *PRACTICE)
    broker, trader = make_trader()
    open_position(broker, trader)
    trader.emergency_stop("position_mismatch", "不一致", T0 + MINUTE_MS)
    stop = change(at(D0 + 1, 5), "all", "evaluation", make_reason("stop", ["G1"]))
    # 緊急停止中は、停止ルールの自動決済より緊急停止を優先する(建玉は自動で決済しない)
    assert close_real(trader, [stop], T0 + 2 * MINUTE_MS) == []
    assert len(broker.list_positions()) == 1
    assert manager.mode() == "practice"


def test_a_non_main_account_never_reaches_the_real_account(store):
    # 全体と銘柄が実践でも、main以外の口座は実口座の注文を送れない
    save(store, [replace(item, account_id="trend-01") for item in PRACTICE])
    other = ModeManager.open(store, cfg(), [SYMBOL], "trend-01")
    assert other.mode() == "practice" and other.can_trade_real(SYMBOL) is False
    assert other.may_enter("real", SYMBOL) is False
    broker, trader = make_trader()
    result = guarded_submit(other, trader, request(), 99.0, "real")
    assert (result.order, result.reason) == (None, "account")
    assert broker.entries == 0
    # 仮想の注文は通る
    assert guarded_submit(other, trader, request(), 99.0, "virtual").reason == "ok"
    assert broker.entries == 1


def test_the_account_id_argument_rejects_a_real_order_even_for_the_main_manager(store):
    manager = manager_with(store, *PRACTICE)
    broker, trader = make_trader()
    for account_id in ("random-01", "trend-01"):
        result = guarded_submit(manager, trader, request(), 99.0, "real", account_id)
        assert (result.order, result.reason) == (None, "account")
    assert broker.entries == 0
    # main の口座は、実践の銘柄なら今までどおり送れる
    assert guarded_submit(manager, trader, request(), 99.0, "real", "main").reason == "ok"
    assert broker.entries == 1


def test_the_live_gate_approves_nothing_for_a_non_main_account(store):
    save(store, [replace(item, account_id="trend-01") for item in PRACTICE])
    other = ModeManager.open(store, cfg(), [SYMBOL], "trend-01")
    gate = other.live_gate(LiveGate(enabled=True))
    assert gate.approved_symbols == frozenset()
    inner, _ = make_trader()
    order = GuardedBroker(inner, gate).place_order(request())
    assert order.state.value == "rejected" and inner.entries == 0
