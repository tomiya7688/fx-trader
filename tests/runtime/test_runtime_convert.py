import sqlite3

import pytest
from runtime_data import START, SYMBOL, target

from fx_trader.ledger import records as led
from fx_trader.ledger.journal import load
from fx_trader.predict.models import Prediction
from fx_trader.runtime.convert import (
    LedgerOrderJournal,
    asset_of_source,
    ledger_fill,
    ledger_order,
    ledger_prediction,
    ledger_trade,
    trade_id,
)
from fx_trader.storage import Store
from fx_trader.trading import records as acc
from fx_trader.trading.trader import JournalError


@pytest.fixture
def store(tmp_path):
    with Store(tmp_path / "fx.sqlite3") as opened:
        yield opened


def order(**changes):
    values = {
        "client_id": "e1",
        "symbol": SYMBOL,
        "side": 1,
        "units": 100.0,
        "purpose": "entry",
        "kind": "market",
        "state": acc.OrderState.CANCELED,
        "created_ms": START,
        "updated_ms": START + 1000,
        "virtual": True,
    }
    return acc.Order(**(values | changes))


def test_asset_is_fx_only_for_the_fx_source():
    assert asset_of_source("gmo_fx") == "fx"
    assert asset_of_source("gmo_crypto") == "crypto"
    assert asset_of_source("bitflyer") == "crypto"


def test_order_conversion_maps_names_and_states():
    converted = ledger_order(order(), "fx", "k")
    assert (converted.order_id, converted.account, converted.side) == ("e1", "virtual", "buy")
    # 取消済みの綴りと、決済の呼び名は記録の型に合わせる
    assert converted.state == "cancelled"
    assert converted.ts_ms == START + 1000 and converted.prediction_key == "k"
    closing = ledger_order(order(purpose="close", side=-1, state=acc.OrderState.FILLED), "fx", None)
    assert (closing.kind, closing.side, closing.state) == ("exit", "sell", "filled")
    stop = ledger_order(order(purpose="stop", kind="stop", stop_price=149.5), "fx", None)
    assert (stop.kind, stop.price) == ("stop", 149.5)


def test_fill_conversion_makes_the_id_unique_across_runs():
    fill = acc.Fill(
        "gmo_fx-f1", "e1", SYMBOL, -1, 100.0, 150.1, 0.3, START, "gmo_fx-p1", "close", virtual=True
    )
    converted = ledger_fill(fill)
    assert converted.fill_id == f"gmo_fx-f1@{START}"
    assert (converted.order_id, converted.side, converted.account) == ("e1", "sell", "virtual")
    assert converted.broker_fill_id is None


def closed(**changes):
    values = {
        "position_id": "gmo_fx-p1",
        "symbol": SYMBOL,
        "side": 1,
        "units": 100.0,
        "leverage": 1.0,
        "entry_ms": START,
        "exit_ms": START + 900_000,
        "entry_price": 150.0,
        "exit_price": 150.2,
        "fees": 0.6,
        "pnl": 19.4,
        "reason": "horizon",
        "virtual": True,
    }
    return acc.ClosedTrade(**(values | changes))


def test_trade_conversion_keeps_the_prediction_and_expected_profit():
    converted = ledger_trade(closed(), "fx", "key", 15.0)
    assert converted.trade_id == trade_id(closed()) == f"gmo_fx-p1@{START}"
    assert (converted.account, converted.side, converted.exit_reason) == (
        "virtual",
        "buy",
        "horizon",
    )
    assert (converted.prediction_key, converted.expected_pnl) == ("key", 15.0)
    assert (converted.cost, converted.pnl) == (0.6, 19.4)


def test_prediction_conversion_derives_the_up_probability_from_the_direction():
    item = target()
    up = Prediction(START, 1, 0.7, 0.15, -0.05, 0.2, 0.6)
    down = Prediction(START, -1, 0.7, -0.15, -0.2, 0.05, 0.6)
    flat = Prediction(START, 0, 0.5, 0.0, -0.1, 0.1, 0.6)
    assert ledger_prediction(item, up, 150.0, 0.003).prob_up == pytest.approx(0.7)
    assert ledger_prediction(item, down, 150.0, 0.003).prob_up == pytest.approx(0.3)
    made = ledger_prediction(item, flat, 150.0, 0.003)
    assert made.prob_up == 0.5 and made.direction == 0
    assert (made.symbol, made.version, made.horizon_min) == (SYMBOL, item.version, 15)
    assert (made.mid, made.spread, made.size_confidence) == (150.0, 0.003, 0.6)


def test_journal_appends_every_state_and_marks_the_asset(store):
    journal = LedgerOrderJournal(store, lambda symbol: "fx", {"e1": "k"}.get)
    journal.record(order(state=acc.OrderState.UNSENT))
    journal.record(order(state=acc.OrderState.FILLED))
    saved = load(store, led.Order)
    assert [item.state for item in saved] == ["unsent", "filled"]
    assert {item.asset for item in saved} == {"fx"} and saved[0].prediction_key == "k"


def test_journal_turns_a_failed_save_into_a_journal_error(store, monkeypatch):
    journal = LedgerOrderJournal(store, lambda symbol: "fx", lambda client_id: None)

    def broken(rows):
        raise sqlite3.OperationalError("disk full")

    monkeypatch.setattr(store, "append_ledger", broken)
    with pytest.raises(JournalError):
        journal.record(order())


def test_journal_turns_an_unrecordable_order_into_a_journal_error(store):
    journal = LedgerOrderJournal(store, lambda symbol: "fx", lambda client_id: None)
    # 建玉がない逆指値は、向きと数量が0で、記録の型に入らない
    with pytest.raises(JournalError):
        journal.record(order(side=0, units=0.0))


def test_conversions_carry_the_account_id_and_default_to_main():
    fill = acc.Fill(
        "gmo_fx-f1", "e1", SYMBOL, -1, 100.0, 150.1, 0.3, START, "gmo_fx-p1", "close", virtual=True
    )
    assert ledger_fill(fill).account_id == "main"
    assert ledger_fill(fill, "trend-01").account_id == "trend-01"
    assert ledger_order(order(), "fx", None).account_id == "main"
    assert ledger_order(order(), "fx", None, "trend-01").account_id == "trend-01"
    made = Prediction(START, 1, 0.7, 0.15, -0.075, 0.225, 0.6, entry=1)
    plain = ledger_prediction(target(), made, 150.0, 0.003)
    other = ledger_prediction(target(), made, 150.0, 0.003, "trend-01", "always-buy")
    assert (plain.account_id, plain.version) == ("main", target().version)
    assert (other.account_id, other.version) == ("trend-01", "always-buy")
    assert other.key != plain.key


def test_the_journal_stamps_the_account_id_on_every_order(store):
    journal = LedgerOrderJournal(store, lambda symbol: "fx", lambda client_id: None, "trend-01")
    journal.record(order())
    assert [item.account_id for item in load(store, led.Order)] == ["trend-01"]
