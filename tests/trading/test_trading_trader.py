from decimal import Decimal

import pytest

from fx_trader.models import MINUTE_MS, Quote
from fx_trader.predict.backtest import Costs
from fx_trader.trading.broker import BrokerError, BrokerTimeout, GuardedBroker, LiveGate
from fx_trader.trading.records import (
    OrderRequest,
    OrderState,
    Position,
)
from fx_trader.trading.trader import (
    JournalError,
    MemoryJournal,
    Trader,
    TraderConfig,
)
from fx_trader.trading.virtual import VirtualAccount, VirtualConfig

COSTS = Costs(fee_rate=0.001, slippage_spreads=0.5)
T0 = 1_700_000_000_000
SECOND = 1000


def quote(ts, bid=100.0, ask=100.5, symbol="USD_JPY"):
    return Quote("gmo_fx", symbol, ts, Decimal(str(bid)), Decimal(str(ask)))


class Flaky(VirtualAccount):
    """呼び出しを数え、指定の操作を失敗させる仮想口座。応答の消失を再現する"""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.calls = []
        # 操作の名前 -> "before"(実行せず失敗)、"after"(実行して応答だけ失敗)、"reject"(拒否)
        self.modes = {}

    def _run(self, name, call):
        self.calls.append(name)
        mode = self.modes.get(name)
        if mode == "before":
            raise BrokerTimeout(name)
        result = call()
        if mode == "after":
            raise BrokerTimeout(name)
        if mode == "reject":
            return self._set(result, OrderState.REJECTED, result.updated_ms, "rejected_by_test")
        return result

    def count(self, name):
        return self.calls.count(name)

    def place_order(self, request):
        return self._run("place_order", lambda: super(Flaky, self).place_order(request))

    def place_stop(self, request):
        return self._run("place_stop", lambda: super(Flaky, self).place_stop(request))

    def close_position(self, request):
        return self._run("close_position", lambda: super(Flaky, self).close_position(request))

    def cancel_order(self, client_id, ts_ms):
        return self._run("cancel_order", lambda: super(Flaky, self).cancel_order(client_id, ts_ms))

    def list_orders(self):
        return self._run("list_orders", super().list_orders)

    def list_positions(self):
        return self._run("list_positions", super().list_positions)


class FailingJournal(MemoryJournal):
    def __init__(self):
        super().__init__()
        self.failing = False

    def record(self, order):
        if self.failing:
            raise JournalError("disk full")
        super().record(order)


def make(cash=1_000_000.0, journal=None, **config):
    broker = Flaky("gmo_fx", cash, VirtualConfig(COSTS))
    journal = journal if journal is not None else MemoryJournal()
    trader = Trader(broker, journal, TraderConfig(**config))
    return broker, journal, trader


def request(client_id="e1", ts=T0, symbol="USD_JPY", side=1, units=100.0):
    return OrderRequest(client_id, symbol, side, units, 1.0, ts)


def enter(broker, trader, stop=99.0, **kwargs):
    """T0に判断し、次の価格で建て、逆指値まで置いた状態にする。建玉の番号を返す"""
    broker.on_quote(quote(T0))
    result = trader.submit_entry(request(**kwargs), stop)
    assert result.reason == "ok"
    broker.on_quote(quote(T0 + MINUTE_MS))
    trader.step(T0 + MINUTE_MS)
    (position,) = broker.list_positions()
    return position.position_id


def stops(broker, position_id=None, state=None):
    return [
        o
        for o in broker.list_orders()
        if o.kind == "stop"
        and (position_id is None or o.position_id == position_id)
        and (state is None or o.state == state)
    ]


# 注文の状態と記録


def test_order_is_recorded_before_it_is_sent():
    seen = []
    broker, journal, trader = make()
    original = broker.place_order

    def spy(request):
        seen.append([order.state for order in journal.records])
        return original(request)

    broker.place_order = spy
    broker.on_quote(quote(T0))
    trader.submit_entry(request(), 99.0)
    # 送る時点で、未送信と送信中が記録されている
    assert seen == [[OrderState.UNSENT, OrderState.SENDING]]
    assert [o.state for o in journal.records][-1] == OrderState.ACCEPTED


def test_journal_failure_stops_new_orders_without_sending():
    journal = FailingJournal()
    broker, _, trader = make(journal=journal)
    broker.on_quote(quote(T0))
    journal.failing = True
    result = trader.submit_entry(request(), 99.0)
    assert result.order is None and result.reason == "journal"
    assert broker.count("place_order") == 0
    assert trader.emergency
    journal.failing = False
    assert trader.submit_entry(request("e2"), 99.0).reason == "emergency"


class SendingFailingJournal(MemoryJournal):
    """送信中の記録だけを失敗させる記録先。送る前の記録の失敗を再現する"""

    def __init__(self):
        super().__init__()
        self.failing = False

    def record(self, order):
        if self.failing and order.state == OrderState.SENDING:
            raise JournalError("disk full")
        super().record(order)


def test_entry_is_not_sent_when_sending_record_fails():
    journal = SendingFailingJournal()
    broker, _, trader = make(journal=journal)
    broker.on_quote(quote(T0))
    journal.failing = True
    result = trader.submit_entry(request(), 99.0)
    # 送信中を記録できなければ、業者へ送らず、新規注文を止める
    assert result.order is None and result.reason == "journal"
    assert broker.count("place_order") == 0
    assert trader.emergency


def test_stop_is_sent_even_when_sending_record_fails():
    journal = SendingFailingJournal()
    broker, _, trader = make(journal=journal)
    broker.on_quote(quote(T0))
    trader.submit_entry(request(), 99.0)
    broker.on_quote(quote(T0 + MINUTE_MS))
    journal.failing = True
    trader.step(T0 + MINUTE_MS)
    # 逆指値は、記録に失敗しても送る(建玉を守る操作を止めない。設計書の決まり)
    assert broker.count("place_stop") == 1
    assert len(stops(broker, state=OrderState.ACCEPTED)) == 1


def test_entry_is_sent_once_for_the_same_client_id():
    broker, _, trader = make()
    broker.on_quote(quote(T0))
    first = trader.submit_entry(request(), 99.0)
    second = trader.submit_entry(request(), 99.0)
    assert second.reason == "duplicate_id"
    assert second.order == first.order
    assert broker.count("place_order") == 1


def test_second_entry_for_same_symbol_is_refused_while_first_is_unsettled():
    broker, _, trader = make()
    broker.on_quote(quote(T0))
    assert trader.submit_entry(request("e1"), 99.0).reason == "ok"
    second = trader.submit_entry(request("e2"), 99.0)
    assert second.reason == "duplicate_order" and second.order is None
    assert broker.count("place_order") == 1


def test_second_entry_for_same_symbol_is_refused_while_position_is_open():
    broker, _, trader = make()
    enter(broker, trader)
    second = trader.submit_entry(request("e2", ts=T0 + 2 * MINUTE_MS), 99.0)
    assert second.reason in ("duplicate_order", "duplicate_position")
    assert broker.count("place_order") == 1
    assert len(broker.list_positions()) == 1


def test_duplicate_position_is_detected_from_broker_list_after_restart():
    broker, _, trader = make()
    enter(broker, trader)
    # 記録を失った新しい窓口でも、業者の建玉の一覧で重複を防ぐ
    fresh = Trader(broker, MemoryJournal())
    result = fresh.submit_entry(request("e9", ts=T0 + 5 * MINUTE_MS), 99.0)
    assert result.reason == "duplicate_position"


def test_other_symbols_can_be_entered():
    broker, _, trader = make()
    enter(broker, trader)
    broker.on_quote(quote(T0 + MINUTE_MS, 150.0, 150.5, "EUR_JPY"))
    result = trader.submit_entry(request("e2", ts=T0 + MINUTE_MS, symbol="EUR_JPY"), 149.0)
    assert result.reason == "ok"


def test_entry_is_refused_when_positions_cannot_be_listed():
    broker, _, trader = make()
    broker.on_quote(quote(T0))
    broker.modes["list_positions"] = "before"
    assert trader.submit_entry(request(), 99.0).reason == "cannot_confirm"
    assert broker.count("place_order") == 0


def test_entry_needs_a_stop_price():
    broker, _, trader = make()
    broker.on_quote(quote(T0))
    assert trader.submit_entry(request(), float("nan")).reason == "no_stop"
    assert trader.submit_entry(request(), 0.0).reason == "no_stop"
    assert broker.count("place_order") == 0


def test_no_response_makes_order_unknown_and_blocks_resend():
    broker, journal, trader = make()
    broker.on_quote(quote(T0))
    broker.modes["place_order"] = "before"
    result = trader.submit_entry(request(), 99.0)
    assert result.order.state == OrderState.UNKNOWN
    # 不明の間は、同じ目的の注文を送り直さない
    assert trader.submit_entry(request("e2"), 99.0).reason == "duplicate_order"
    assert broker.count("place_order") == 1
    assert journal.records[-1].state == OrderState.UNKNOWN


def test_unknown_order_is_resolved_from_broker_list():
    broker, _, trader = make()
    broker.on_quote(quote(T0))
    broker.modes["place_order"] = "after"
    assert trader.submit_entry(request(), 99.0).order.state == OrderState.UNKNOWN
    broker.modes.clear()
    broker.on_quote(quote(T0 + MINUTE_MS))
    trader.step(T0 + MINUTE_MS)
    order = next(o for o in trader.orders if o.client_id == "e1")
    assert order.state == OrderState.FILLED
    assert not trader.emergency
    # 約定した建玉に逆指値が置かれる
    assert len(stops(broker, state=OrderState.ACCEPTED)) == 1


def test_missing_from_list_does_not_mean_unsent_but_times_out_to_emergency():
    broker, _, trader = make()
    broker.on_quote(quote(T0))
    broker.modes["place_order"] = "before"
    trader.submit_entry(request(), 99.0)
    broker.modes.clear()
    trader.step(T0 + 30 * SECOND)
    order = next(o for o in trader.orders if o.client_id == "e1")
    # 一覧にないだけでは、未送信とは判断せず、不明のまま
    assert order.state == OrderState.UNKNOWN
    assert not trader.emergency
    trader.step(T0 + 60 * SECOND)
    assert trader.emergency
    assert any(alert.code == "unknown_order" for alert in trader.alerts)
    assert trader.submit_entry(request("e2", ts=T0 + 61 * SECOND), 99.0).reason == "emergency"


def test_rejected_order_is_recorded_and_clears_the_block():
    broker, _, trader = make(cash=1_000.0)
    broker.on_quote(quote(T0))
    trader.submit_entry(request(), 99.0)
    broker.on_quote(quote(T0 + MINUTE_MS))
    trader.step(T0 + MINUTE_MS)
    order = next(o for o in trader.orders if o.client_id == "e1")
    assert order.state == OrderState.REJECTED
    assert trader.submit_entry(request("e2", ts=T0 + MINUTE_MS), 99.0).reason == "ok"


def test_disabled_live_orders_never_reach_the_broker():
    inner = Flaky("gmo_fx", 1_000_000.0, VirtualConfig(COSTS))
    inner.on_quote(quote(T0))
    trader = Trader(GuardedBroker(inner), MemoryJournal())
    result = trader.submit_entry(request(), 99.0)
    assert result.order.state == OrderState.REJECTED
    assert result.order.reason == "live_disabled"
    assert inner.count("place_order") == 0
    approved = LiveGate(enabled=True).with_approved(["USD_JPY"])
    trader = Trader(GuardedBroker(inner, approved), MemoryJournal())
    assert trader.submit_entry(request("e2"), 99.0).order.state == OrderState.ACCEPTED


# 逆指値の管理


def test_stop_is_placed_after_fill_and_confirmed():
    broker, _, trader = make()
    position_id = enter(broker, trader)
    (stop,) = stops(broker, position_id, OrderState.ACCEPTED)
    assert stop.stop_price == 99.0
    assert trader.is_protected(position_id)


def test_stop_is_not_placed_twice():
    broker, _, trader = make()
    enter(broker, trader)
    trader.step(T0 + 2 * MINUTE_MS)
    trader.step(T0 + 3 * MINUTE_MS)
    assert broker.count("place_stop") == 1


def test_rejected_stop_closes_the_position():
    broker, _, trader = make()
    broker.modes["place_stop"] = "reject"
    broker.on_quote(quote(T0))
    trader.submit_entry(request(), 99.0)
    broker.on_quote(quote(T0 + MINUTE_MS))
    trader.step(T0 + MINUTE_MS)
    assert broker.count("close_position") == 1
    broker.on_quote(quote(T0 + 2 * MINUTE_MS))
    trader.step(T0 + 2 * MINUTE_MS)
    assert broker.list_positions() == ()
    assert broker.closed_trades()[0].reason == "unprotected"
    assert any(alert.code == "stop_failed" for alert in trader.alerts)


def test_unknown_stop_waits_ten_seconds_then_closes_without_resending():
    broker, _, trader = make()
    broker.on_quote(quote(T0))
    trader.submit_entry(request(), 99.0)
    broker.modes["place_stop"] = "before"
    broker.on_quote(quote(T0 + MINUTE_MS))
    base = T0 + MINUTE_MS
    trader.step(base)
    assert broker.count("place_stop") == 1
    assert broker.count("close_position") == 0
    # 10秒未満は待つ。逆指値は送り直さない
    trader.step(base + 9 * SECOND)
    assert broker.count("place_stop") == 1
    assert broker.count("close_position") == 0
    trader.step(base + 10 * SECOND)
    assert broker.count("place_stop") == 1
    assert broker.count("close_position") == 1


def test_missing_stop_without_price_closes_the_position():
    broker, _, trader = make()
    position_id = enter(broker, trader)
    (stop,) = stops(broker, position_id)
    broker.cancel_order(stop.client_id, T0 + MINUTE_MS)
    fresh = Trader(broker, MemoryJournal())
    # 逆指値の価格を知らない窓口は、守れない建玉を決済する
    fresh.step(T0 + 2 * MINUTE_MS)
    assert broker.count("close_position") == 1


def test_canceled_stop_is_placed_again():
    broker, _, trader = make()
    position_id = enter(broker, trader)
    (stop,) = stops(broker, position_id)
    broker.cancel_order(stop.client_id, T0 + MINUTE_MS)
    assert stops(broker, position_id, OrderState.ACCEPTED) == []
    trader.step(T0 + 2 * MINUTE_MS)
    (again,) = stops(broker, position_id, OrderState.ACCEPTED)
    assert again.client_id != stop.client_id
    assert again.stop_price == 99.0
    assert broker.count("close_position") == 0


def test_startup_restores_stop_for_unprotected_position():
    broker, _, trader = make()
    position_id = enter(broker, trader)
    (stop,) = stops(broker, position_id)
    broker.cancel_order(stop.client_id, T0 + MINUTE_MS)
    fresh = Trader(broker, MemoryJournal())
    recorded = broker.list_positions()
    mismatches = fresh.startup(recorded, {position_id: 98.5}, T0 + 2 * MINUTE_MS)
    assert mismatches == []
    (again,) = stops(broker, position_id, OrderState.ACCEPTED)
    assert again.stop_price == 98.5


def test_stop_placement_runs_during_emergency():
    broker, _, trader = make()
    position_id = enter(broker, trader)
    (stop,) = stops(broker, position_id)
    broker.cancel_order(stop.client_id, T0 + MINUTE_MS)
    trader.emergency_stop("data_stale", "価格が届かない", T0 + 2 * MINUTE_MS)
    trader.step(T0 + 2 * MINUTE_MS)
    assert len(stops(broker, position_id, OrderState.ACCEPTED)) == 1


# 決済の手順


class Sequence:
    """業者への操作の順を記録する"""

    def __init__(self, broker):
        self.events = []
        for name in ("cancel_order", "close_position"):
            original = getattr(broker, name)
            setattr(broker, name, self._wrap(name, original))

    def _wrap(self, name, original):
        def call(*args, **kwargs):
            self.events.append(name)
            return original(*args, **kwargs)

        return call


def test_close_cancels_stop_before_sending_close_order():
    broker, _, trader = make()
    position_id = enter(broker, trader)
    sequence = Sequence(broker)
    assert trader.request_close(position_id, "user", T0 + 2 * MINUTE_MS)
    assert sequence.events == ["cancel_order", "close_position"]
    (stop,) = stops(broker, position_id)
    assert stop.state == OrderState.CANCELED
    broker.on_quote(quote(T0 + 3 * MINUTE_MS))
    trader.step(T0 + 3 * MINUTE_MS)
    assert broker.list_positions() == ()
    assert broker.closed_trades()[0].reason == "user"
    assert position_id not in trader.closing
    assert not trader.emergency


def test_close_does_not_send_when_stop_cancel_is_unknown():
    broker, _, trader = make()
    position_id = enter(broker, trader)
    broker.modes["cancel_order"] = "before"
    trader.request_close(position_id, "user", T0 + 2 * MINUTE_MS)
    trader.step(T0 + 3 * MINUTE_MS)
    # 取消の結果が分からない間は、決済も取消も送り直さない
    assert broker.count("close_position") == 0
    assert broker.count("cancel_order") == 1
    assert trader.emergency
    assert any(alert.code == "cancel_unknown" for alert in trader.alerts)


def test_close_continues_when_cancel_is_confirmed_from_list():
    broker, _, trader = make()
    position_id = enter(broker, trader)
    # 取消は実行されたが、応答がなかった
    broker.modes["cancel_order"] = "after"
    trader.request_close(position_id, "user", T0 + 2 * MINUTE_MS)
    assert broker.count("close_position") == 0
    broker.modes.clear()
    trader.step(T0 + 3 * MINUTE_MS)
    assert broker.count("cancel_order") == 1
    assert broker.count("close_position") == 1


def test_rejected_close_restores_stop_and_stops_trading():
    broker, _, trader = make()
    position_id = enter(broker, trader)
    broker.modes["close_position"] = "reject"
    trader.request_close(position_id, "user", T0 + 2 * MINUTE_MS)
    assert trader.emergency
    assert any(alert.code == "close_failed" for alert in trader.alerts)
    # 建玉が残るため、逆指値を設定し直す
    assert len(stops(broker, position_id, OrderState.ACCEPTED)) == 1
    assert position_id not in trader.closing
    # 失敗の後に自動で決済を繰り返さない
    trader.step(T0 + 3 * MINUTE_MS)
    assert broker.count("close_position") == 1


def test_unknown_close_is_not_resent_and_times_out_to_emergency():
    broker, _, trader = make()
    position_id = enter(broker, trader)
    broker.modes["close_position"] = "before"
    trader.request_close(position_id, "user", T0 + 2 * MINUTE_MS)
    assert broker.count("close_position") == 1
    broker.modes.clear()
    trader.step(T0 + 2 * MINUTE_MS + 30 * SECOND)
    assert broker.count("close_position") == 1
    assert not trader.emergency
    trader.step(T0 + 2 * MINUTE_MS + 60 * SECOND)
    assert broker.count("close_position") == 1
    assert trader.emergency
    assert len(stops(broker, position_id, OrderState.ACCEPTED)) == 1


def test_close_request_is_idempotent():
    broker, _, trader = make()
    position_id = enter(broker, trader)
    trader.request_close(position_id, "user", T0 + 2 * MINUTE_MS)
    trader.request_close(position_id, "user", T0 + 2 * MINUTE_MS)
    assert broker.count("close_position") == 1


def test_close_all_closes_every_position():
    broker, _, trader = make()
    enter(broker, trader)
    broker.on_quote(quote(T0 + MINUTE_MS, 150.0, 150.5, "EUR_JPY"))
    trader.submit_entry(request("e2", ts=T0 + MINUTE_MS, symbol="EUR_JPY"), 149.0)
    broker.on_quote(quote(T0 + 2 * MINUTE_MS, 150.0, 150.5, "EUR_JPY"))
    trader.step(T0 + 2 * MINUTE_MS)
    assert len(broker.list_positions()) == 2
    ids = trader.close_all("close_all", T0 + 3 * MINUTE_MS)
    assert len(ids) == 2
    broker.on_quote(quote(T0 + 4 * MINUTE_MS))
    broker.on_quote(quote(T0 + 4 * MINUTE_MS, 150.0, 150.5, "EUR_JPY"))
    trader.step(T0 + 4 * MINUTE_MS)
    assert broker.list_positions() == ()


def test_emergency_suppresses_automatic_exits_but_allows_user_and_unprotected():
    broker, _, trader = make()
    position_id = enter(broker, trader)
    trader.emergency_stop("manual", "停止", T0 + 2 * MINUTE_MS)
    for reason in ("stop_rule", "horizon", "close_all"):
        assert not trader.request_close(position_id, reason, T0 + 2 * MINUTE_MS)
    assert broker.count("close_position") == 0
    assert trader.request_close(position_id, "user", T0 + 2 * MINUTE_MS)
    assert broker.count("close_position") == 1


def test_unprotected_position_is_closed_even_in_emergency():
    broker, _, trader = make()
    broker.on_quote(quote(T0))
    trader.submit_entry(request(), 99.0)
    trader.emergency_stop("manual", "停止", T0)
    broker.modes["place_stop"] = "reject"
    broker.on_quote(quote(T0 + MINUTE_MS))
    trader.step(T0 + MINUTE_MS)
    assert broker.count("close_position") == 1


# 照合と緊急停止


def test_reconcile_matches_recorded_positions():
    broker, _, trader = make()
    enter(broker, trader)
    assert trader.reconcile_positions(broker.list_positions(), T0 + 2 * MINUTE_MS) == []
    assert not trader.emergency


def test_reconcile_mismatch_stops_trading():
    broker, _, trader = make()
    position_id = enter(broker, trader)
    ghost = Position("ghost", "EUR_JPY", 1, 10.0, 150.0, T0, 1.0, 1500.0)
    problems = trader.reconcile_positions([ghost], T0 + 2 * MINUTE_MS)
    assert len(problems) == 2
    assert trader.emergency
    assert any(alert.code == "position_mismatch" for alert in trader.alerts)
    # 数量の違いも不一致
    other = Trader(broker, MemoryJournal())
    wrong = Position(position_id, "USD_JPY", 1, 50.0, 100.75, T0, 1.0, 5000.0)
    assert other.reconcile_positions([wrong], T0 + 2 * MINUTE_MS)
    assert other.emergency


def test_reconcile_fails_safe_when_list_is_unavailable():
    broker, _, trader = make()
    broker.modes["list_positions"] = "before"
    problems = trader.reconcile_positions([], T0)
    assert problems and trader.emergency


def test_emergency_blocks_entries_and_only_user_releases_it():
    broker, _, trader = make()
    broker.on_quote(quote(T0))
    trader.emergency_stop("manual", "停止", T0)
    trader.emergency_stop("manual", "停止", T0)
    assert len(trader.emergencies) == 1
    assert trader.submit_entry(request(), 99.0).reason == "emergency"
    assert broker.count("place_order") == 0
    trader.release_emergency(T0 + 1)
    assert not trader.emergency
    assert trader.submit_entry(request(), 99.0).reason == "ok"


def test_alerts_are_passed_to_the_notifier():
    received = []
    broker = Flaky("gmo_fx", 1_000_000.0, VirtualConfig(COSTS))
    trader = Trader(broker, MemoryJournal(), notify=received.append)
    trader.emergency_stop("manual", "停止", T0)
    assert [alert.code for alert in received] == ["manual"]
    assert received[0].level == "critical"


def test_step_survives_list_failure_and_reports_it():
    broker, _, trader = make()
    broker.modes["list_orders"] = "before"
    trader.step(T0)
    assert any(alert.code == "list_failed" for alert in trader.alerts)


def test_trader_config_is_validated():
    with pytest.raises(ValueError):
        TraderConfig(stop_confirm_ms=0)
    with pytest.raises(ValueError):
        TraderConfig(unknown_timeout_ms=-1)


def test_broker_error_base_is_caught_like_timeout():
    broker, _, trader = make()
    broker.on_quote(quote(T0))

    def boom(request):
        raise BrokerError("connection reset")

    broker.place_order = boom
    assert trader.submit_entry(request(), 99.0).order.state == OrderState.UNKNOWN
