import sqlite3

from ledger_data import T0, fill, trade

from fx_trader.ledger.backup import backup_ledger
from fx_trader.ledger.journal import load, save
from fx_trader.ledger.reconcile import BrokerFill, compare_fills
from fx_trader.ledger.records import Trade
from fx_trader.storage import Store


def broker(**changes):
    values = {
        "broker_fill_id": "b1",
        "symbol": "USD_JPY",
        "side": "buy",
        "qty": 1000.0,
        "price": 150.25,
        "ts_ms": T0 + 1000,
    }
    values.update(changes)
    return BrokerFill(**values)


def test_matching_fills_have_no_difference():
    assert compare_fills([fill()], [broker()]) == []


def test_virtual_fills_are_not_compared():
    assert compare_fills([fill(account="virtual", broker_fill_id=None)], []) == []


def test_missing_and_mismatched_fills_are_reported():
    ledger = [
        fill(),
        fill(fill_id="f2", broker_fill_id="b2"),
        fill(fill_id="f3", broker_fill_id="b3", price=150.5),
    ]
    at_broker = [broker(), broker(broker_fill_id="b3", price=150.75), broker(broker_fill_id="b4")]
    found = {(d.kind, d.broker_fill_id) for d in compare_fills(ledger, at_broker)}
    assert found == {
        ("missing_at_broker", "b2"),
        ("mismatch", "b3"),
        ("missing_in_ledger", "b4"),
    }


def test_duplicate_fill_in_ledger_is_reported():
    # 同じ業者の約定を2回記録した場合、照合で隠さず差にする
    ledger = [fill(fill_id="f1"), fill(fill_id="f1-again", ts_ms=T0 + 2000)]
    found = compare_fills(ledger, [broker()])
    assert [(d.kind, d.broker_fill_id) for d in found] == [("duplicate_in_ledger", "b1")]


def test_duplicate_fill_at_broker_is_reported():
    # 業者の一覧に同じ番号が2件あれば、照合で隠さず差にする
    found = compare_fills([fill()], [broker(), broker(ts_ms=T0 + 2000)])
    assert [(d.kind, d.broker_fill_id) for d in found] == [("duplicate_at_broker", "b1")]


def test_real_fill_without_broker_id_is_a_difference():
    found = compare_fills([fill(broker_fill_id=None)], [])
    assert [d.kind for d in found] == ["missing_broker_id"]


def test_backup_keeps_the_records_and_is_repeatable(tmp_path):
    db_path = tmp_path / "data" / "fx.sqlite3"
    with Store(db_path) as store:
        save(store, [trade()])
        first = backup_ledger(db_path, tmp_path / "backup", T0)
        save(store, [trade(trade_id="t2")])
        second = backup_ledger(db_path, tmp_path / "backup", T0)
    assert first == second
    assert first.name == "ledger-20261130.sqlite3"
    assert [p.name for p in (tmp_path / "backup").iterdir()] == [first.name]
    with Store(first) as copy:
        assert [item.trade_id for item in load(copy, Trade)] == ["t1", "t2"]


def test_backup_does_not_touch_the_original(tmp_path):
    db_path = tmp_path / "fx.sqlite3"
    with Store(db_path) as store:
        save(store, [trade()])
    backup_ledger(db_path, tmp_path / "b", T0)
    db = sqlite3.connect(db_path)
    assert db.execute("SELECT COUNT(*) FROM ledger").fetchone() == (1,)
    db.close()
