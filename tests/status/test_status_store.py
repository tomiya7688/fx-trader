import pytest
from status_data import NOW, sample_snapshot

from fx_trader.status.snapshot import (
    StatusDataError,
    snapshot_from_dict,
    snapshot_to_dict,
)
from fx_trader.status.store import REQUEST_TTL_MS, StatusStore


def test_snapshot_round_trips_through_the_store(tmp_path):
    with StatusStore(tmp_path / "s.sqlite3") as store:
        assert store.snapshot() is None
        store.publish(sample_snapshot(), NOW)
        updated_ms, snapshot = store.snapshot()
    assert updated_ms == NOW
    assert snapshot == sample_snapshot()


def test_publish_replaces_the_previous_snapshot(tmp_path):
    with StatusStore(tmp_path / "s.sqlite3") as store:
        store.publish(sample_snapshot(needs_review=False), NOW)
        store.publish(sample_snapshot(needs_review=True), NOW + 1000)
        updated_ms, snapshot = store.snapshot()
    assert updated_ms == NOW + 1000 and snapshot.needs_review is True


def test_unknown_fields_are_ignored_and_bad_bodies_are_rejected():
    body = snapshot_to_dict(sample_snapshot())
    body["api_key"] = "secret-key"
    assert snapshot_from_dict(body) == sample_snapshot()
    broken = snapshot_to_dict(sample_snapshot())
    del broken["virtual"]
    with pytest.raises(StatusDataError):
        snapshot_from_dict(broken)
    with pytest.raises(StatusDataError):
        snapshot_from_dict("not a dict")


def test_corrupt_snapshot_row_is_reported_as_unreadable(tmp_path):
    with StatusStore(tmp_path / "s.sqlite3") as store:
        store._db.execute(
            "INSERT OR REPLACE INTO snapshot (id, updated_ms, body) VALUES (1, 5, '{oops')"
        )
        store._db.commit()
        with pytest.raises(StatusDataError):
            store.snapshot()


def test_request_is_claimed_once_and_finished(tmp_path):
    with StatusStore(tmp_path / "s.sqlite3") as store:
        request_id = store.add_request("close_all", {}, NOW)
        claimed = store.claim(NOW + 1000)
        assert [r.id for r in claimed] == [request_id]
        assert claimed[0].kind == "close_all" and claimed[0].status == "claimed"
        assert store.claim(NOW + 2000) == []
        assert store.finish(request_id, True, "決済しました", NOW + 3000) is True
        done = store.requests()[0]
    assert done.status == "done" and done.result == "決済しました"
    assert done.finished_ms == NOW + 3000


def test_stale_request_is_never_claimed(tmp_path):
    with StatusStore(tmp_path / "s.sqlite3") as store:
        old = store.add_request("close_all", {}, NOW)
        # 60秒ちょうどまでは有効で、60秒を過ぎると無効
        assert [r.id for r in store.claim(NOW + REQUEST_TTL_MS)] == [old]
        late = store.add_request("close_all", {}, NOW)
        assert store.claim(NOW + REQUEST_TTL_MS + 1) == []
        expired = [r for r in store.requests() if r.id == late][0]
    assert expired.status == "expired"
    assert "期限" in expired.result


def test_expired_request_cannot_be_finished_as_done(tmp_path):
    with StatusStore(tmp_path / "s.sqlite3") as store:
        request_id = store.add_request("release_emergency", {}, NOW)
        store.expire(NOW + REQUEST_TTL_MS + 1)
        assert store.finish(request_id, True, "実行", NOW + REQUEST_TTL_MS + 2) is False
        assert store.requests()[0].status == "expired"


def test_account_view_is_built_from_trading_records():
    from fx_trader.status.snapshot import account_from_trading
    from fx_trader.trading.records import Balance, Position

    buy = Position("p1", "USD_JPY", 1, 1000.0, 150.0, NOW, 10.0, 15_000.0, True)
    sell = Position("p2", "EUR_JPY", -1, 100.0, 160.0, NOW, 10.0, 1_600.0, True)
    account = account_from_trading(
        Balance(1000.0, 1250.0, 16_600.0, 500.0, NOW),
        [buy, sell],
        marks={"USD_JPY": 150.25, "EUR_JPY": 160.5},
        stops={"p1": 149.5},
        exits={"p1": NOW + 1000},
    )
    first, second = account.positions
    # 買い: (150.25-150)*1000、売り: -(160.5-160)*100
    assert first.unrealized_pnl == 250.0 and second.unrealized_pnl == -50.0
    assert first.loss_at_stop == 500.0 and first.planned_exit_ms == NOW + 1000
    assert second.stop_price is None and second.loss_at_stop is None
    assert account.balance.available == 500.0


def test_request_params_are_kept(tmp_path):
    with StatusStore(tmp_path / "s.sqlite3") as store:
        store.add_request("approve", {"scope": "USD_JPY"}, NOW)
        assert store.requests()[0].params == {"scope": "USD_JPY"}
