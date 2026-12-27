"""運転から実口座の組み立てを呼ぶ経路。偽の業者と偽のキーと一時フォルダだけを使い、通信しない"""

from decimal import Decimal

import pytest
from runtime_data import START, SYMBOL, Market, config, providers, target

from fx_trader.brokers.errors import SpecUnconfirmed
from fx_trader.brokers.gmo_fx import GmoFxBroker
from fx_trader.ledger.journal import LedgerWriteError, latest_live_stop, load, save
from fx_trader.ledger.records import LiveStop, ModeChange
from fx_trader.models import Quote
from fx_trader.modes.config import ModesConfig
from fx_trader.modes.manager import ModeManager
from fx_trader.modes.promotion import ModeData
from fx_trader.modes.state import make_reason
from fx_trader.predict.backtest import Costs
from fx_trader.runtime.live_wire import LiveSettings, gmo_fx_inner, wire_live
from fx_trader.runtime.runtime import Runtime
from fx_trader.status.operations import submit_operation
from fx_trader.status.store import StatusStore
from fx_trader.storage import Store
from fx_trader.trading.broker import BrokerError
from fx_trader.trading.records import Balance, OrderRequest, Position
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


class FakeLive:
    """起動時の照合の確認用の偽の業者。list_positions の呼び出しごとに結果を順に返す。
    結果が例外なら投げる。注文の操作は呼ばれた時に記録だけして失敗させる(通信はしない)"""

    name = "fake-live"
    virtual = False

    def __init__(self, positions_results):
        self._results = list(positions_results)
        self.position_calls = 0
        self.writes: list[str] = []

    def list_orders(self):
        return ()

    def get_balance(self):
        return Balance(1_000_000.0, 1_000_000.0, 0.0, 1_000_000.0, NOW)

    def list_positions(self):
        self.position_calls += 1
        result = self._results.pop(0) if self._results else ()
        if isinstance(result, Exception):
            raise result
        return tuple(result)

    def __getattr__(self, name):
        def refuse(*args, **kwargs):
            self.writes.append(name)
            raise BrokerError("偽の業者は注文を受けません")

        return refuse


UNKNOWN_POSITION = Position("p-unknown", SYMBOL, 1, 1000.0, 150.0, NOW, 1.0, 0.0)


def test_startup_reconcile_match_keeps_the_trader(tmp_path, store):
    # 業者の建玉が記録と一致(両方空)なら Trader を残す。照合は組み立ての照会の後に1回だけ行う
    fake = FakeLive([(), ()])
    path = write_config(tmp_path / "live.toml", enabled=True)
    result = wire(store, settings_for(path, lambda: fake))
    assert result.reason is None
    assert result.trader is not None
    assert fake.position_calls == 2
    assert fake.writes == []


def test_startup_reconcile_mismatch_discards_the_trader(tmp_path, store):
    # 業者に記録にない建玉があれば、Trader を捨てて reconcile_mismatch を返す。注文は送らない
    fake = FakeLive([(), [UNKNOWN_POSITION]])
    path = write_config(tmp_path / "live.toml", enabled=True)
    result = wire(store, settings_for(path, lambda: fake))
    assert result.reason == "reconcile_mismatch"
    assert result.trader is None
    assert fake.writes == []


def test_startup_reconcile_broker_error_is_a_failed_check(tmp_path, store):
    # 照合の取得が通信で失敗したら、緊急停止として Trader を捨て、reconcile_failed を返す
    fake = FakeLive([(), BrokerError("偽の通信の失敗")])
    path = write_config(tmp_path / "live.toml", enabled=True)
    result = wire(store, settings_for(path, lambda: fake))
    assert result.reason == "reconcile_failed"
    assert result.trader is None
    assert fake.writes == []


def test_startup_reconcile_unconfirmed_spec_is_a_failed_check(tmp_path, store):
    # 照合の取得が SpecUnconfirmed でも、取得失敗として扱い、落とさずに reconcile_failed を返す
    fake = FakeLive([(), SpecUnconfirmed("仕様が未確認")])
    path = write_config(tmp_path / "live.toml", enabled=True)
    result = wire(store, settings_for(path, lambda: fake))
    assert result.reason == "reconcile_failed"
    assert result.trader is None
    assert fake.writes == []


def test_startup_reconcile_unexpected_error_does_not_crash(tmp_path, store):
    # 照合の想定外の例外でも落とさず、reconcile_failed として実口座だけ止める
    fake = FakeLive([(), RuntimeError("想定外")])
    path = write_config(tmp_path / "live.toml", enabled=True)
    result = wire(store, settings_for(path, lambda: fake))
    assert result.reason == "reconcile_failed"
    assert result.trader is None
    assert fake.writes == []


def test_runtime_reconcile_mismatch_stops_only_the_live_side(tmp_path, store):
    # 運転の起動で照合が不一致でも、仮想の口座の緊急停止や判定の状態は変わらず、理由だけ残る
    fake = FakeLive([(), [UNKNOWN_POSITION]])
    path = write_config(tmp_path / "live.toml", enabled=True)
    market = Market()
    with StatusStore(tmp_path / "status.sqlite3") as status:
        runtime = Runtime(
            store,
            status,
            config(),
            [target()],
            providers(market),
            live=settings_for(path, lambda: fake),
        )
        runtime.start(START)
    assert runtime.live_reason == "reconcile_mismatch"
    assert runtime.live_trader is None
    assert fake.writes == []
    for slot in runtime.slots.values():
        assert slot.trader.emergencies == []
        assert slot.manager.mode("all") != "emergency"


def start_wire(store, tmp_path, fake):
    path = write_config(tmp_path / "live.toml", enabled=True)
    return wire(store, settings_for(path, lambda: fake))


@pytest.mark.parametrize(
    ("second", "reason"),
    [([UNKNOWN_POSITION], "reconcile_mismatch"), (BrokerError("偽"), "reconcile_failed")],
)
def test_a_failed_reconcile_stops_entries_after_a_matching_restart(tmp_path, store, second, reason):
    # 不一致・取得失敗は保存し、次の起動で照合が一致しても建ては止まる。自動では解除しない
    assert start_wire(store, tmp_path, FakeLive([(), second])).reason == reason
    stop = latest_live_stop(store)
    assert stop is not None and stop.active and stop.code == reason
    fake = FakeLive([(), ()])
    result = start_wire(store, tmp_path, fake)
    assert result.reason == "real_stopped"
    assert result.trader is not None and result.trader.emergency
    request = OrderRequest("c1", SYMBOL, 1, 1000.0, 1.0, NOW)
    assert result.trader.submit_entry(request, 149.0).reason == "emergency"
    assert fake.writes == []
    assert latest_live_stop(store).active is True


def test_the_same_failure_is_not_recorded_twice(tmp_path, store):
    # 同じ理由の停止が有効な間は、行を足さない
    for _ in range(2):
        start_wire(store, tmp_path, FakeLive([(), [UNKNOWN_POSITION]]))
    assert len(load(store, LiveStop, history=True)) == 1


def test_an_unreadable_stop_record_stops_entries(tmp_path, store):
    # 停止の記録が読めない時は、安全側で停止として扱う
    store.append_ledger([("live_stop", "", {"broken": True})])
    result = start_wire(store, tmp_path, FakeLive([(), ()]))
    assert result.reason == "real_stopped"
    assert result.trader is not None and result.trader.emergency


def test_a_stop_that_cannot_be_saved_still_discards_the_trader(tmp_path, store, monkeypatch):
    # 保存に失敗しても落とさず、Trader は捨てる
    def broken(*args):
        raise LedgerWriteError("偽の失敗")

    monkeypatch.setattr("fx_trader.runtime.live_wire.save", broken)
    result = start_wire(store, tmp_path, FakeLive([(), [UNKNOWN_POSITION]]))
    assert result.reason == "reconcile_mismatch"
    assert result.trader is None


def test_release_allows_entries_again_without_touching_the_virtual_side(tmp_path, store):
    # 再起動後も止まり、利用者の解除の後の起動で戻る。仮想の口座とモードは変えない
    path = write_config(tmp_path / "live.toml", enabled=True)
    market = Market()

    def run(status, fake):
        runtime = Runtime(
            store,
            status,
            config(),
            [target()],
            providers(market),
            live=settings_for(path, lambda: fake),
        )
        runtime.start(START)
        return runtime

    with StatusStore(tmp_path / "status.sqlite3") as status:
        run(status, FakeLive([(), [UNKNOWN_POSITION]]))
        restarted = run(status, FakeLive([(), ()]))
        assert restarted.live_reason == "real_stopped"
        for slot in restarted.slots.values():
            assert slot.trader.emergencies == []
            assert slot.manager.mode("all") != "emergency"
        modes = load(store, ModeChange)
        result = submit_operation(store, status, "release_emergency", START)
        assert result.accepted and result.code == "real_released"
        assert result.request_id is None
        assert load(store, ModeChange) == modes
        assert latest_live_stop(store).active is False
        released = run(status, FakeLive([(), ()]))
    assert released.live_reason is None
    assert released.live_trader is not None and not released.live_trader.emergency
