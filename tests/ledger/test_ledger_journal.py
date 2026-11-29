import sqlite3

import pytest
from ledger_data import T0, fill, mode_change, order, prediction, trade

from fx_trader.ledger.journal import LedgerWriteError, load, save
from fx_trader.ledger.records import (
    Decision,
    Fill,
    ModeChange,
    Order,
    Outcome,
    Prediction,
    Trade,
    judge_outcome,
)
from fx_trader.storage import Store


@pytest.fixture
def store(tmp_path):
    with Store(tmp_path / "db" / "fx.sqlite3") as opened:
        yield opened


def test_every_kind_is_saved_and_loaded_in_order(store):
    made = prediction()
    records = [
        made,
        Decision(made.key, "virtual", T0, False, "期待値が基準未満"),
        judge_outcome(made, 150.5, T0 + 1),
        order(),
        fill(),
        trade(),
        mode_change(),
    ]
    ids = save(store, records)
    assert ids == sorted(ids) and len(set(ids)) == 7
    assert load(store, Prediction) == [made]
    assert load(store, Decision)[0].entered is False
    assert load(store, Outcome)[0].direction == 1
    assert load(store, Order) == [order()]
    assert load(store, Fill) == [fill()]
    assert load(store, Trade) == [trade()]
    assert load(store, ModeChange) == [mode_change()]


def test_predictions_without_a_trade_are_kept(store):
    # 取引しなかった予測も記録する
    save(store, [prediction(), prediction(ts_ms=T0 + 1)])
    assert len(load(store, Prediction)) == 2
    assert load(store, Trade) == []


def test_rows_cannot_be_updated_or_deleted(store, tmp_path):
    save(store, [trade()])
    db = sqlite3.connect(tmp_path / "db" / "fx.sqlite3")
    with pytest.raises(sqlite3.DatabaseError):
        db.execute("UPDATE ledger SET record = '{}'")
    with pytest.raises(sqlite3.DatabaseError):
        db.execute("DELETE FROM ledger")
    db.close()
    assert load(store, Trade) == [trade()]


def test_correction_is_a_new_row_and_history_keeps_both(store):
    save(store, [trade(pnl=300.0)])
    save(store, [trade(pnl=250.0)])
    assert [item.pnl for item in load(store, Trade)] == [250.0]
    assert [item.pnl for item in load(store, Trade, history=True)] == [300.0, 250.0]


def test_orders_keep_every_state(store):
    save(store, [order(state="unsent"), order(state="sending", ts_ms=T0 + 1)])
    save(store, [order(state="accepted", ts_ms=T0 + 2)])
    assert [item.state for item in load(store, Order)] == ["unsent", "sending", "accepted"]


def test_failure_raises_a_ledger_error_and_saves_nothing(tmp_path):
    path = tmp_path / "fx.sqlite3"
    opened = Store(path)
    opened.close()
    with pytest.raises(LedgerWriteError):
        save(opened, [trade()])
    with Store(path) as again:
        assert load(again, Trade) == []


def test_unknown_record_saves_nothing(store):
    with pytest.raises(TypeError):
        save(store, [trade(), object()])
    assert load(store, Trade) == []
