"""実口座の組み立て。偽の業者と偽のキーだけを使い、通信しない"""

from decimal import Decimal

import pytest

from fx_trader.brokers.gmo_fx import GmoFxBroker, load_client
from fx_trader.ledger.journal import save
from fx_trader.ledger.records import ModeChange, Trade
from fx_trader.models import Quote
from fx_trader.modes.config import ModesConfig
from fx_trader.modes.gate import guarded_submit
from fx_trader.modes.manager import ModeManager
from fx_trader.modes.promotion import ModeData
from fx_trader.modes.state import make_reason
from fx_trader.predict.backtest import Costs
from fx_trader.runtime.live import LiveUnavailable, build_live_trader, load_live_enabled
from fx_trader.storage import Store
from fx_trader.trading.records import OrderRequest, OrderState
from fx_trader.trading.trader import MemoryJournal, Trader
from fx_trader.trading.virtual import VirtualAccount, VirtualConfig

SYMBOL = "USD_JPY"
DAY = 86_400_000
T0 = 20_000 * DAY
NOW = T0 + 30 * DAY
WRITES = {"place_order", "place_stop", "close_position", "cancel_order"}


def virtual_account():
    return VirtualAccount("fx", 1_000_000.0, VirtualConfig(Costs(0.0, 0.0)))


class FakeReal:
    """仮想口座を中に持つ偽の実業者。呼ばれた操作を記録する"""

    name = "fake"
    virtual = False

    def __init__(self):
        self.account = virtual_account()
        self.calls = []

    def __getattr__(self, name):
        target = getattr(self.account, name)

        def call(*args):
            self.calls.append(name)
            return target(*args)

        return call

    def writes(self):
        return [name for name in self.calls if name in WRITES]


def change(ts, scope, mode, *reason):
    return ModeChange(ts, scope, mode, make_reason(*reason))


MODEL = change(T0, "all", "evaluation", "model", ["v1|same"])
APPROVE = [
    change(T0 + 1, "all", "practice", "approve"),
    change(T0 + 1, SYMBOL, "practice", "approve"),
]


def data(pnl=100.0):
    trades = [
        Trade(
            f"t{day}",
            "virtual",
            "fx",
            SYMBOL,
            "buy",
            1000.0,
            1.0,
            T0 + day * DAY,
            T0 + day * DAY + 60_000,
            150.0,
            150.0,
            0.0,
            pnl,
            "horizon",
            f"{T0 + day * DAY}|{SYMBOL}|15|v1",
            None,
        )
        for day in range(2, 22)
    ]
    return ModeData(trades, [], lambda symbol, first, last: list(range(first, last + 1)))


@pytest.fixture
def store(tmp_path):
    with Store(tmp_path / "fx.sqlite3") as opened:
        yield opened


class World:
    def __init__(self, store, records=(MODEL, *APPROVE), enabled=True, pnl=100.0):
        if records:
            save(store, list(records))
        self.store = store
        self.enabled = enabled
        self.pnl = pnl
        self.broker = FakeReal()
        self.manager = ModeManager.open(store, ModesConfig(order_confirmed=True), [SYMBOL])
        self.quote(NOW)

    def quote(self, ts):
        self.broker.account.on_quote(Quote("fx", SYMBOL, ts, Decimal("150.0"), Decimal("150.01")))

    def build(self):
        return build_live_trader(
            self.broker,
            MemoryJournal(),
            self.manager,
            self.store,
            enabled=lambda: self.enabled,
            data=lambda: data(self.pnl),
            clock=lambda: NOW,
        )

    def submit(self, trader, cid="e1", ts=NOW):
        request = OrderRequest(cid, SYMBOL, 1, 1000.0, 1.0, ts)
        return guarded_submit(self.manager, trader, request, 149.0, "real")

    def gate(self, trader):
        return trader.broker.gate.reason(SYMBOL)


def refused(world):
    with pytest.raises(LiveUnavailable) as error:
        world.build()
    return error.value.reason


def test_default_settings_reach_nothing(store, tmp_path):
    world = World(store, records=(), enabled=load_live_enabled(tmp_path / "none.toml"))
    assert refused(world) == "not_configured"
    assert world.broker.calls == []


@pytest.mark.parametrize(
    "text",
    ["", "[live]\nenabled = false\n", '[live]\nenabled = "true"\n', "[live", "live = 1"],
)
def test_settings_are_disabled_unless_literally_true(tmp_path, text):
    path = tmp_path / "live.toml"
    path.write_text(text, encoding="utf-8")
    assert load_live_enabled(path) is False
    path.write_text("[live]\nenabled = true\n", encoding="utf-8")
    assert load_live_enabled(path) is True


def test_deeply_nested_settings_are_disabled_not_raised(tmp_path):
    # 深い入れ子の TOML は RecursionError になる。読めない扱いで無効にし、運転を止めない
    path = tmp_path / "live.toml"
    nested = "x = " + "[" * 5000 + "]" * 5000
    path.write_text(nested + "\n[live]\nenabled = true\n", encoding="utf-8")
    assert load_live_enabled(path) is False


def test_all_conditions_send_the_entry(store):
    world = World(store)
    trader = world.build()
    assert world.submit(trader).order.state == OrderState.ACCEPTED
    assert world.broker.writes() == ["place_order"]


def test_approval_alone_does_not_send(store):
    world = World(store, enabled=False)
    trader = world.build()
    assert world.submit(trader).order.reason == "live_disabled"
    assert world.broker.writes() == []


def test_enabled_alone_does_not_send(store):
    world = World(store, records=(MODEL,))
    trader = world.build()
    assert world.submit(trader).reason == "mode"
    assert world.gate(trader) == "not_approved"
    # 窓口を直接呼んでも、門が止める
    order = trader.submit_entry(OrderRequest("e2", SYMBOL, 1, 1000.0, 1.0, NOW), 149.0).order
    assert order.state == OrderState.REJECTED
    assert world.broker.writes() == []


def test_paper_approval_is_not_a_user_approval(store):
    paper = [change(T0 + 1, scope, "practice", "approve", ["paper"]) for scope in ("all", SYMBOL)]
    world = World(store, records=(MODEL, *paper))
    assert world.submit(world.build()).order.reason == "not_approved"
    assert world.broker.writes() == []


def test_below_criteria_does_not_send(store):
    world = World(store, pnl=-100.0)
    assert world.submit(world.build()).order.reason == "criteria"
    assert world.broker.writes() == []


@pytest.mark.parametrize("broken", ["disabled", "criteria", "revoked", "unreadable"])
def test_losing_a_condition_blocks_entries_but_allows_closing(store, broken):
    world = World(store)
    trader = world.build()
    assert world.submit(trader).order.state == OrderState.ACCEPTED
    world.quote(NOW + 1_000)
    trader.step(NOW + 1_000)
    (position,) = world.broker.account.list_positions()
    if broken == "disabled":
        world.enabled = False
    elif broken == "criteria":
        world.pnl = -100.0
    elif broken == "revoked":
        world.manager.request_revoke(SYMBOL, NOW + 1_500)
    else:
        world.manager.readable = False
    sent = world.broker.calls.count("place_order")
    result = world.submit(trader, "e2", NOW + 2_000)
    assert result.order is None or result.order.state == OrderState.REJECTED
    assert world.gate(trader) is not None
    assert world.broker.calls.count("place_order") == sent
    assert trader.request_close(position.position_id, "user", NOW + 2_000)
    assert "close_position" in world.broker.calls


def test_disabled_after_restart_still_builds_for_closing(store):
    world = World(store, enabled=False)
    assert isinstance(world.build(), Trader)


def test_unreadable_state_blocks_entries(store):
    world = World(store)
    trader = world.build()

    def fail():
        raise OSError("読めない")

    trader.broker.gate.enabled = fail
    assert world.gate(trader) == "state_unreadable"
    trader.broker.gate.enabled = lambda: True
    trader.broker.gate.data = fail
    assert world.gate(trader) == "state_unreadable"
    assert world.submit(trader).order.state == OrderState.REJECTED
    store.close()
    assert world.gate(trader) == "state_unreadable"
    assert world.broker.writes() == []


def test_unconfirmed_adapter_gets_no_trader(store):
    class FakeReader:
        def read(self, target):
            return "fake-value"

    def transport(*args):
        raise AssertionError("通信してはいけない")

    world = World(store)
    world.broker = GmoFxBroker(load_client(FakeReader(), transport))
    world.quote = lambda ts: None
    assert refused(world) == "unconfirmed"


def test_virtual_broker_and_other_account_are_refused(store):
    world = World(store)
    world.manager = ModeManager.open(store, ModesConfig(), [SYMBOL], "trend-01")
    assert refused(world) == "account"
    world.broker = virtual_account()
    assert refused(world) == "virtual"


def test_trader_rejects_an_unguarded_real_broker():
    with pytest.raises(ValueError):
        Trader(FakeReal(), MemoryJournal())
