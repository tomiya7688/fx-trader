from dataclasses import replace

import pytest
from status_data import NOW, open_stores, sample_snapshot

from fx_trader.ledger.journal import latest_live_stop, load, save
from fx_trader.ledger.records import LiveStop, ModeChange
from fx_trader.modes.state import make_reason
from fx_trader.status.operations import (
    OPERATIONS,
    emergency_stop_from_command,
    submit_operation,
)
from fx_trader.status.snapshot import AccountDetail
from fx_trader.status.view import latest_modes
from fx_trader.storage import Store


def test_confirmation_table_matches_the_design():
    needs = {kind: op.confirm for kind, op in OPERATIONS.items()}
    assert needs == {
        "emergency_stop": False,
        "close_all": True,
        "release_emergency": True,
        "approve": True,
        "revoke_approval": True,
        "confirm_revoked": True,
        "export_review": False,
        "evaluation_stop": True,
        "evaluation_start": False,
    }


def test_emergency_stop_makes_a_request_and_records_the_mode(tmp_path):
    ledger, status = open_stores(tmp_path, sample_snapshot(), updated_ms=NOW - 1000)
    result = submit_operation(ledger, status, "emergency_stop", NOW)
    assert result.accepted is True and result.code == "accepted"
    request = status.requests()[0]
    assert request.kind == "emergency_stop" and request.created_ms == NOW
    change = load(ledger, ModeChange)[-1]
    assert (change.scope, change.mode, change.ts_ms) == ("all", "emergency", NOW)
    assert change.reason == "emergency:user_stop"


def test_emergency_stop_is_recorded_even_when_the_trader_is_down(tmp_path):
    ledger, status = open_stores(tmp_path, None)
    result = emergency_stop_from_command(ledger, status, NOW)
    assert result.accepted is True and result.code == "recorded_only"
    assert status.requests() == []
    assert latest_modes(ledger)["all"].mode == "emergency"
    assert "業者の画面" in result.message


@pytest.mark.parametrize(
    "kind", ["close_all", "release_emergency", "approve", "export_review", "evaluation_stop"]
)
def test_no_request_is_made_while_the_trader_is_down(tmp_path, kind):
    ledger, status = open_stores(tmp_path, sample_snapshot(), updated_ms=NOW - 10_000)
    save(ledger, [ModeChange(NOW - 5000, "all", "emergency", "テスト")])
    before = len(load(ledger, ModeChange))
    result = submit_operation(ledger, status, kind, NOW, scope="USD_JPY")
    assert result.accepted is False and result.code == "trader_down"
    assert "業者の画面" in result.message
    assert status.requests() == []
    assert len(load(ledger, ModeChange)) == before


def test_trader_is_alive_just_before_ten_seconds(tmp_path):
    ledger, status = open_stores(tmp_path, sample_snapshot(), updated_ms=NOW - 9_999)
    assert submit_operation(ledger, status, "close_all", NOW).accepted is True


def test_release_requires_emergency_and_records_evaluation(tmp_path):
    ledger, status = open_stores(tmp_path, sample_snapshot())
    refused = submit_operation(ledger, status, "release_emergency", NOW)
    assert refused.accepted is False and refused.code == "not_emergency"
    save(ledger, [ModeChange(NOW - 500, "all", "emergency", "テスト")])
    result = submit_operation(ledger, status, "release_emergency", NOW)
    assert result.accepted is True
    change = latest_modes(ledger)["all"]
    # 緊急停止から実践へは直接戻らない。解除は評価に戻す
    assert change.mode == "evaluation" and change.ts_ms == NOW
    assert [r.kind for r in status.requests()] == ["release_emergency"]


def test_approve_needs_a_scope_and_keeps_it_in_the_request(tmp_path):
    ledger, status = open_stores(tmp_path, sample_snapshot())
    bad = submit_operation(ledger, status, "approve", NOW, scope="")
    assert bad.accepted is False and bad.code == "invalid_scope"
    ok = submit_operation(ledger, status, "approve", NOW, scope="BTC_JPY")
    assert ok.accepted is True
    assert status.requests()[0].params == {"scope": "BTC_JPY"}
    # 承認の依頼だけでは、モードを変えない。変えるのは取引の処理側
    assert "BTC_JPY" not in latest_modes(ledger)


def test_other_operations_only_make_requests(tmp_path):
    ledger, status = open_stores(tmp_path, sample_snapshot())
    before = len(load(ledger, ModeChange))
    for kind in ("close_all", "export_review", "evaluation_stop", "evaluation_start"):
        assert submit_operation(ledger, status, kind, NOW).accepted is True
    assert [r.kind for r in status.requests()] == [
        "close_all",
        "export_review",
        "evaluation_stop",
        "evaluation_start",
    ]
    assert len(load(ledger, ModeChange)) == before


def test_unknown_operation_is_rejected(tmp_path):
    ledger, status = open_stores(tmp_path, sample_snapshot())
    with pytest.raises(ValueError):
        submit_operation(ledger, status, "delete_everything", NOW)


def multi_snapshot():
    base = sample_snapshot()
    return replace(
        base,
        accounts=(
            AccountDetail("main", "model", "evaluation", base.virtual.balance, ()),
            AccountDetail("trend-01", "external", "evaluation", base.virtual.balance, ()),
        ),
    )


def test_emergency_stop_for_one_account_records_only_that_account(tmp_path):
    ledger, status = open_stores(tmp_path, multi_snapshot())
    result = submit_operation(ledger, status, "emergency_stop", NOW, account_id="trend-01")
    assert result.accepted is True and result.code == "accepted"
    assert status.requests()[0].params == {"account_id": "trend-01"}
    changes = load(ledger, ModeChange)
    assert [(c.account_id, c.mode) for c in changes if c.ts_ms == NOW] == [
        ("trend-01", "emergency")
    ]
    assert latest_modes(ledger, "trend-01")["all"].mode == "emergency"
    assert latest_modes(ledger)["all"].mode == "evaluation"


def test_emergency_stop_without_an_account_records_every_known_account(tmp_path):
    ledger, status = open_stores(tmp_path, multi_snapshot())
    submit_operation(ledger, status, "emergency_stop", NOW)
    assert status.requests()[0].params == {}
    stopped = {c.account_id for c in load(ledger, ModeChange) if c.ts_ms == NOW}
    assert stopped == {"main", "trend-01"}
    # 取引の処理が止まっていても、記録に現れる口座のぶんは記録する
    (tmp_path / "again").mkdir()
    ledger2, status2 = open_stores(tmp_path / "again", None)
    save(ledger2, [ModeChange(NOW - 10, "all", "evaluation", "開始", "random-01")])
    emergency_stop_from_command(ledger2, status2, NOW)
    stopped = {c.account_id for c in load(ledger2, ModeChange) if c.ts_ms == NOW}
    assert stopped == {"main", "random-01"}


def test_release_applies_only_to_accounts_in_emergency(tmp_path):
    ledger, status = open_stores(tmp_path, multi_snapshot())
    reason = "emergency:user_stop 停止"
    save(ledger, [ModeChange(NOW - 500, "all", "emergency", reason, "trend-01")])
    refused = submit_operation(ledger, status, "release_emergency", NOW, account_id="main")
    assert refused.accepted is False and refused.code == "not_emergency"
    result = submit_operation(ledger, status, "release_emergency", NOW)
    assert result.accepted is True
    assert status.requests()[-1].params == {}
    released = [c for c in load(ledger, ModeChange) if c.ts_ms == NOW]
    assert [(c.account_id, c.mode) for c in released] == [("trend-01", "evaluation")]


def test_other_operations_keep_the_account_id_in_the_request(tmp_path):
    ledger, status = open_stores(tmp_path, multi_snapshot())
    submit_operation(ledger, status, "evaluation_stop", NOW, account_id="trend-01")
    submit_operation(ledger, status, "approve", NOW, scope="USD_JPY", account_id="main")
    assert [r.params for r in status.requests()] == [
        {"account_id": "trend-01"},
        {"scope": "USD_JPY", "account_id": "main"},
    ]


@pytest.mark.parametrize("bad", ["", "Bad Id", "a b", "x" * 40])
def test_an_invalid_account_id_makes_no_request(tmp_path, bad):
    ledger, status = open_stores(tmp_path, multi_snapshot())
    before = len(load(ledger, ModeChange))
    result = submit_operation(ledger, status, "emergency_stop", NOW, account_id=bad)
    assert result.accepted is False and result.code == "invalid_account"
    assert status.requests() == [] and len(load(ledger, ModeChange)) == before


@pytest.mark.parametrize("kind", ["revoke_approval", "confirm_revoked"])
def test_revocation_requests_keep_the_scope_and_do_not_change_modes(tmp_path, kind):
    ledger, status = open_stores(tmp_path, sample_snapshot())
    bad = submit_operation(ledger, status, kind, NOW, scope="")
    assert bad.accepted is False and bad.code == "invalid_scope"
    before = len(load(ledger, ModeChange))
    assert submit_operation(ledger, status, kind, NOW, scope="USD_JPY", close_now=True).accepted
    expected = {"scope": "USD_JPY"}
    if kind == "revoke_approval":
        expected["close_now"] = "1"
    assert status.requests()[0].params == expected
    assert len(load(ledger, ModeChange)) == before


def test_an_emergency_followed_by_a_stale_record_can_still_be_released(tmp_path):
    with Store(tmp_path / "l.sqlite3") as ledger:
        save(
            ledger,
            [
                ModeChange(1, "all", "emergency", make_reason("emergency", ["user_stop"])),
                ModeChange(2, "all", "practice", make_reason("hit", ["G1"])),
            ],
        )
        assert latest_modes(ledger)["all"].mode == "emergency"


def _positions(symbols):
    from fx_trader.status.snapshot import PositionView

    return tuple(
        PositionView(f"r{n}", symbol, 1, 100.0, 0.0, None, None, None)
        for n, symbol in enumerate(symbols, start=1)
    )


def test_close_all_preview_names_the_virtual_account_and_counts_it(tmp_path):
    from fx_trader.status.operations import close_all_preview

    accounts = (
        AccountDetail("main", "model", "evaluation", None, _positions(["USD_JPY", "BTC_JPY"])),
        AccountDetail("trend-01", "external", "evaluation", None, _positions(["EUR_JPY"])),
    )
    _, status = open_stores(tmp_path, replace(sample_snapshot(), accounts=accounts))
    everyone = close_all_preview(status, NOW)
    assert everyone.state == "known"
    assert ("対象", "仮想口座: main、trend-01") in everyone.lines
    assert ("建玉の件数", "3件") in everyone.lines
    assert ("建玉3", "trend-01 EUR_JPY 買い 100") in everyone.lines
    one = close_all_preview(status, NOW, account_id="trend-01")
    assert ("対象", "仮想口座: trend-01") in one.lines
    assert ("建玉の件数", "1件") in one.lines
    assert all("main" not in value for _, value in one.lines)


def test_close_all_preview_is_unknown_when_the_named_account_is_missing(tmp_path):
    from fx_trader.status.operations import close_all_preview

    _, status = open_stores(tmp_path, replace(sample_snapshot(), accounts=()))
    preview = close_all_preview(status, NOW)
    assert preview.state == "unknown"
    assert ("建玉の件数", "分かりません") in preview.lines
    assert close_all_preview(status, NOW, account_id="main").state == "unknown"


def test_close_all_for_an_empty_account_creates_no_request(tmp_path):
    accounts = (AccountDetail("main", "model", "evaluation", None, ()),)
    ledger, status = open_stores(tmp_path, replace(sample_snapshot(), accounts=accounts))
    result = submit_operation(ledger, status, "close_all", NOW)
    assert result.accepted is False and result.code == "close_all_empty"
    assert not any(r.kind == "close_all" for r in status.requests())


def test_close_all_with_unknown_positions_still_creates_a_request(tmp_path):
    ledger, status = open_stores(tmp_path, replace(sample_snapshot(), accounts=()))
    result = submit_operation(ledger, status, "close_all", NOW)
    assert result.accepted is True
    assert any(r.kind == "close_all" for r in status.requests())


def test_close_all_preview_uses_the_shared_number_format(tmp_path):
    from fx_trader.status.operations import close_all_preview
    from fx_trader.status.snapshot import PositionView

    position = PositionView("p1", "USD_JPY", 1, 1_000_000.0, 0.0, None, None, None)
    accounts = (AccountDetail("main", "model", "evaluation", None, (position,)),)
    _, status = open_stores(tmp_path, replace(sample_snapshot(), accounts=accounts))
    assert ("建玉1", "main USD_JPY 買い 1,000,000") in close_all_preview(status, NOW).lines


STOP = LiveStop(NOW - 500, True, "reconcile_mismatch", "テスト")


def test_release_of_the_live_stop_does_not_change_modes(tmp_path):
    # 実口座の停止だけの時は、解除の記録だけを足す。モードも依頼も作らない
    ledger, status = open_stores(tmp_path, sample_snapshot())
    save(ledger, [ModeChange(NOW - 600, "all", "practice", "テスト"), STOP])
    before = load(ledger, ModeChange)
    result = submit_operation(ledger, status, "release_emergency", NOW)
    assert result.accepted is True and result.code == "real_released"
    assert latest_live_stop(ledger).active is False
    assert latest_modes(ledger)["all"].mode == "practice"
    assert load(ledger, ModeChange) == before
    assert status.requests() == []


def test_release_of_both_stops_records_both(tmp_path):
    # 仮想の緊急停止と実口座の停止があれば、両方を解除して依頼を作る
    ledger, status = open_stores(tmp_path, sample_snapshot())
    save(ledger, [ModeChange(NOW - 600, "all", "emergency", "テスト"), STOP])
    result = submit_operation(ledger, status, "release_emergency", NOW)
    assert result.accepted is True and result.code == "accepted"
    assert latest_live_stop(ledger).active is False
    assert latest_modes(ledger)["all"].mode == "evaluation"


def test_release_for_another_account_keeps_the_live_stop(tmp_path):
    # main 以外の口座の解除は、実口座の停止に触れない
    ledger, status = open_stores(tmp_path, sample_snapshot())
    save(ledger, [STOP])
    result = submit_operation(ledger, status, "release_emergency", NOW, account_id="other")
    assert result.accepted is False and result.code == "not_emergency"
    assert latest_live_stop(ledger).active is True
