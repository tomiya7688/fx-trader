"""運転から実口座の組み立てを呼ぶ経路。偽の業者と偽のキーと一時フォルダだけを使い、通信しない"""

from decimal import Decimal

import pytest
from runtime_data import START, SYMBOL, Market, config, providers, target

from fx_trader.brokers.errors import SpecUnconfirmed
from fx_trader.brokers.gmo_fx import GmoFxBroker
from fx_trader.ledger.journal import save
from fx_trader.ledger.records import ModeChange
from fx_trader.models import Quote
from fx_trader.modes.config import ModesConfig
from fx_trader.modes.manager import ModeManager
from fx_trader.modes.promotion import ModeData
from fx_trader.modes.state import make_reason
from fx_trader.predict.backtest import Costs
from fx_trader.runtime.live_wire import LiveSettings, gmo_fx_inner, wire_live
from fx_trader.runtime.runtime import Runtime
from fx_trader.status.store import StatusStore
from fx_trader.storage import Store
from fx_trader.trading.broker import BrokerError
from fx_trader.trading.trader import MemoryJournal
from fx_trader.trading.virtual import VirtualAccount, VirtualConfig

NOW = START + 30 * 86_400_000
WRITES = {"place_order", "place_stop", "close_position", "cancel_order"}


class FakeReal:
    """仮想口座を中に持つ偽の業者。呼ばれた操作を記録する"""

    name = "fake"
    virtual = False

    def __init__(self, fail=None):
        self.account = VirtualAccount("fx", 1_000_000.0, VirtualConfig(Costs(0.0, 0.0)))
        self.calls: list[str] = []
        self.fail = fail
        self.account.on_quote(Quote("fx", SYMBOL, NOW, Decimal("150.0"), Decimal("150.01")))

    def __getattr__(self, name):
        target_fn = getattr(self.account, name)

        def call(*args):
            self.calls.append(name)
            if name == self.fail:
                raise BrokerError("偽の通信の失敗")
            return target_fn(*args)

        return call

    def writes(self):
        return [name for name in self.calls if name in WRITES]


class FakeReader:
    """偽のキーの保存先。値の有無を指定できる"""

    def __init__(self, values=None, error=None):
        self.values = values or {}
        self.error = error
        self.reads = []

    def read(self, target_name):
        self.reads.append(target_name)
        if self.error is not None:
            raise self.error
        return self.values.get(target_name)


def write_config(path, enabled):
    path.write_text(f"[live]\nenabled = {'true' if enabled else 'false'}\n", encoding="utf-8")
    return path


APPROVE = [
    ModeChange(START + 1, "all", "practice", make_reason("approve")),
    ModeChange(START + 1, SYMBOL, "practice", make_reason("approve")),
]


def data():
    return ModeData([], [], lambda symbol, first, last: list(range(first, last + 1)))


@pytest.fixture
def store(tmp_path):
    with Store(tmp_path / "fx.sqlite3") as opened:
        yield opened


def manager_for(store, records=()):
    if records:
        save(store, list(records))
    return ModeManager.open(store, ModesConfig(order_confirmed=True), [SYMBOL])


def wire(store, settings, manager=None):
    return wire_live(
        settings,
        manager=manager or manager_for(store, APPROVE),
        journal=MemoryJournal(),
        store=store,
        data=data,
    )


def settings_for(path, inner):
    return LiveSettings(path, inner, lambda: NOW)


def test_disabled_with_approvals_calls_no_broker(tmp_path, store):
    # 無効の設定で承認の記録があっても、業者の接続を作らず、どの操作も呼ばない
    calls = []
    fake = FakeReal()

    def inner():
        calls.append("made")
        return fake

    path = write_config(tmp_path / "live.toml", enabled=False)
    result = wire(store, settings_for(path, inner))
    assert result.reason == "live_disabled"
    assert result.trader is None
    assert calls == []
    assert fake.calls == []


def test_a_missing_config_file_is_disabled(tmp_path, store):
    # 設定のファイルが無い時も、無効として扱い、何も作らない
    calls = []
    result = wire(store, settings_for(tmp_path / "none.toml", lambda: calls.append(1)))
    assert result.reason == "live_disabled"
    assert calls == []


def test_enabled_without_keys_gives_a_reason(tmp_path, store):
    # 鍵が無い時は落ちず、理由を no_credentials として返す
    path = write_config(tmp_path / "live.toml", enabled=True)
    result = wire(store, settings_for(path, lambda: None))
    assert result.reason == "no_credentials"
    assert result.trader is None


def test_unreadable_keys_gives_a_reason(tmp_path, store):
    # 鍵の保存先が読めない時も、落ちずに理由を返す
    path = write_config(tmp_path / "live.toml", enabled=True)

    def broken():
        raise OSError("保存先が読めない")

    result = wire(store, settings_for(path, broken))
    assert result.reason == "credentials_unreadable"
    assert result.trader is None


def test_a_failed_query_discards_the_trader(tmp_path, store):
    # 照会が通信で失敗したら Trader を捨て、query_failed を返す。建ては送られない
    fake = FakeReal(fail="list_positions")
    path = write_config(tmp_path / "live.toml", enabled=True)
    result = wire(store, settings_for(path, lambda: fake))
    assert result.reason == "query_failed"
    assert result.trader is None
    assert fake.writes() == []


def test_unconfirmed_gmo_fx_gives_a_reason_and_sends_nothing(tmp_path, store):
    # 仕様が未確認の GmoFxBroker は照会で止まり、通信も建ても行わない
    sent = []

    reader = FakeReader({"fx-trader:gmo:api_key": b"k", "fx-trader:gmo:api_secret": b"s"})

    def transport(method, url, headers):
        sent.append(url)
        return 200, b"{}"

    path = write_config(tmp_path / "live.toml", enabled=True)
    result = wire(store, settings_for(path, gmo_fx_inner(reader, transport)))
    assert result.reason == "unconfirmed"
    assert result.trader is None
    assert sent == []


def test_enabled_with_a_fake_broker_builds_a_trader_without_writes(tmp_path, store):
    # 有効で承認があり、照会が通る偽の業者なら Trader を作る。建て以外の書き込みも0回
    fake = FakeReal()
    path = write_config(tmp_path / "live.toml", enabled=True)
    result = wire(store, settings_for(path, lambda: fake))
    assert result.reason is None
    assert result.trader is not None
    assert fake.writes() == []


def test_gmo_fx_inner_is_none_without_keys():
    # 鍵が揃わなければ接続を作らず None を返す。保存先は呼ばれるまで読まない
    reader = FakeReader({})
    make = gmo_fx_inner(reader, lambda *args: (200, b"{}"))
    assert reader.reads == []
    assert make() is None
    assert len(reader.reads) == 2


def test_gmo_fx_inner_builds_the_unconfirmed_broker_from_keys():
    # 鍵が揃えば GmoFxBroker を作る。作るだけで、業者の照会は仕様の確認まで止まる
    reader = FakeReader({"fx-trader:gmo:api_key": b"k", "fx-trader:gmo:api_secret": b"s"})
    broker = gmo_fx_inner(reader, lambda *args: (200, b"{}"))()
    assert isinstance(broker, GmoFxBroker)
    with pytest.raises(SpecUnconfirmed):
        broker.list_orders()


def test_runtime_records_the_reason_and_keeps_running(tmp_path, store):
    # 運転は、設定が無効でも落ちず、理由を状態に残し、鍵にも業者にも触れない
    calls = []
    path = write_config(tmp_path / "live.toml", enabled=False)
    market = Market()
    with StatusStore(tmp_path / "status.sqlite3") as status:
        runtime = Runtime(
            store,
            status,
            config(),
            [target()],
            providers(market),
            live=settings_for(path, lambda: calls.append(1)),
        )
        runtime.start(START)
    assert runtime.live_reason == "live_disabled"
    assert runtime.live_trader is None
    assert calls == []
