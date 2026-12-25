from dataclasses import replace

import pytest
from status_data import DAY_MS, HOUR_MS, NOW, T0, open_stores, prediction, sample_snapshot, trade

from fx_trader.ledger.journal import save
from fx_trader.ledger.records import ModeChange
from fx_trader.status.snapshot import (
    AccountDetail,
    BalanceView,
    PositionView,
    StatusDataError,
    snapshot_from_dict,
    snapshot_to_dict,
)
from fx_trader.status.store import StatusStore
from fx_trader.status.view import build_view, judgement_lines, load_view
from fx_trader.storage import Store


def by_symbol(view):
    return {row.symbol: row for row in view.symbols}


def test_view_matches_the_sample_data(tmp_path):
    ledger, status = open_stores(tmp_path, sample_snapshot())
    view = build_view(ledger, status, NOW)
    # 全体: 最新の変更は評価。理由はその行の理由
    assert view.overall_mode == "evaluation"
    assert view.overall_reason == "G1: 日の損失が上限に達した"
    assert view.needs_review is False
    assert view.trader_alive is True
    # お金: 当日の確定損益1500-500と、含み損益2500-500。前の取引日の+9999は入れない
    virtual = view.accounts[0]
    assert virtual.account == "virtual" and virtual.used is True
    assert virtual.realized == 1000.0 and virtual.unrealized == 2000.0
    assert virtual.day_pnl == 3000.0
    assert virtual.available == 812_500.0
    # 建玉の損失の見込み。逆指値のない建玉があるので、一部不明
    assert virtual.loss_at_stop == 5000.0 and virtual.loss_unknown is True
    assert [p.position_id for p in virtual.positions] == ["p1", "p2"]
    # 実口座は使っていない。仮想と合算しない
    real = view.accounts[1]
    assert real.account == "real" and real.used is False and real.day_pnl == 0.0


def test_symbols_show_mode_price_prediction_and_resume(tmp_path):
    ledger, status = open_stores(tmp_path, sample_snapshot())
    rows = by_symbol(build_view(ledger, status, NOW))
    assert set(rows) == {"USD_JPY", "BTC_JPY", "EUR_JPY"}
    usd = rows["USD_JPY"]
    # 全体は評価（日の損失の停止）なので、銘柄の記録が実践でも実の注文はできず評価と表示する
    assert usd.mode == "evaluation" and usd.price == 150.25 and usd.price_stale is False
    assert usd.prediction.direction == 1 and usd.prediction.confidence == 0.75
    assert usd.prediction.horizon_min == 15
    assert usd.resume.days_done == 3 and usd.resume.trades_needed == 100
    # モードの記録がない銘柄は評価
    assert rows["BTC_JPY"].mode == "evaluation"
    assert rows["BTC_JPY"].prediction is None
    assert rows["EUR_JPY"].price is None


def test_price_age_boundary_marks_stale(tmp_path):
    snapshot = sample_snapshot()
    ledger, status = open_stores(tmp_path, snapshot)
    # BTC_JPYは30秒前。USD_JPYは2秒前
    rows = by_symbol(build_view(ledger, status, NOW))
    assert rows["BTC_JPY"].price_stale is True
    # 10秒ちょうどは古い、9.999秒は新しい
    assert by_symbol(build_view(ledger, status, NOW - 2000 + 10_000))["USD_JPY"].price_stale
    assert not by_symbol(build_view(ledger, status, NOW - 2000 + 9_999))["USD_JPY"].price_stale


def test_trader_is_down_after_ten_seconds_without_a_response(tmp_path):
    ledger, status = open_stores(tmp_path, sample_snapshot(), updated_ms=NOW)
    assert build_view(ledger, status, NOW + 9_999).trader_alive is True
    down = build_view(ledger, status, NOW + 10_000)
    assert down.trader_alive is False and down.heartbeat_ms == NOW


def test_trader_is_down_when_no_snapshot_exists(tmp_path):
    ledger, status = open_stores(tmp_path, None)
    view = build_view(ledger, status, NOW)
    assert view.trader_alive is False and view.heartbeat_ms is None
    assert view.accounts[0].used is False
    # 記録だけから分かる銘柄は表示する
    assert "USD_JPY" in by_symbol(view)


def test_quote_time_staleness(tmp_path):
    ledger, status = open_stores(tmp_path, sample_snapshot(last_quote_ms=NOW - 20_000))
    view = build_view(ledger, status, NOW)
    assert view.quote_ms == NOW - 20_000 and view.quote_stale is True


def test_emergency_mode_and_default_mode(tmp_path):
    ledger, status = open_stores(tmp_path, sample_snapshot())
    save(ledger, [ModeChange(NOW - 1000, "all", "emergency", "価格データが60秒以上届かない")])
    view = build_view(ledger, status, NOW)
    assert view.overall_mode == "emergency"
    assert view.overall_reason == "価格データが60秒以上届かない"
    empty = build_view(Store(tmp_path / "empty.sqlite3"), status, NOW)
    # 記録がなければ評価。実践にはしない
    assert empty.overall_mode == "evaluation"


def test_alerts_requests_and_review_flag(tmp_path):
    ledger, status = open_stores(tmp_path, sample_snapshot(needs_review=True))
    status.add_request("close_all", {}, NOW - 5000)
    view = build_view(ledger, status, NOW)
    assert view.needs_review is True
    assert view.alerts[0].code == "quote_gap"
    assert view.requests[0].kind == "close_all"


def test_unfinished_old_request_is_shown_as_expired(tmp_path):
    ledger, status = open_stores(tmp_path, sample_snapshot())
    status.add_request("close_all", {}, NOW - 61_000)
    assert build_view(ledger, status, NOW).requests[0].status == "expired"


def test_previous_trading_day_boundary_is_seven_in_japan(tmp_path):
    ledger, status = open_stores(tmp_path, sample_snapshot())
    # 日本時間7時の直前の決済は前の取引日。7時ちょうどは当日
    seven = T0 - 3 * HOUR_MS
    save(
        ledger,
        [
            trade(trade_id="b1", exit_ms=seven - 1, pnl=100_000.0),
            trade(trade_id="b2", exit_ms=seven, pnl=40.0),
        ],
    )
    assert build_view(ledger, status, NOW).accounts[0].realized == 1040.0


def test_judgement_lines_come_from_virtual_trades(tmp_path):
    ledger, _ = open_stores(tmp_path, sample_snapshot())
    lines = dict(judgement_lines(ledger, "USD_JPY"))
    assert lines["仮想口座の取引"] == "2件"
    assert lines["損益の合計"] == "+11,499円"
    assert dict(judgement_lines(ledger, "all"))["仮想口座の取引"] == "3件"
    assert dict(judgement_lines(ledger, "ETH"))["仮想口座の取引"] == "件数0"


def test_load_view_reports_unreadable_database(tmp_path):
    status = tmp_path / "s.sqlite3"
    StatusStore(status).close()
    with pytest.raises(StatusDataError):
        load_view(tmp_path / "missing.sqlite3", status, NOW)
    broken = tmp_path / "broken.sqlite3"
    broken.write_bytes(b"this is not a database" * 100)
    with pytest.raises(StatusDataError):
        load_view(broken, status, NOW)


def test_broken_file_and_connection_failure_have_different_messages(tmp_path):
    # 壊れたファイル(SQLITE_NOTADB)は「壊れている」、開けない時(SQLITE_CANTOPEN)は
    # 「接続できない」と、別の文にする
    ledger = tmp_path / "l.sqlite3"
    Store(ledger).close()
    broken = tmp_path / "broken.sqlite3"
    broken.write_bytes(b"this is not a database" * 100)
    with pytest.raises(StatusDataError) as broken_error:
        load_view(broken, tmp_path / "s.sqlite3", NOW)
    folder_as_file = tmp_path / "s-folder"
    folder_as_file.mkdir()
    with pytest.raises(StatusDataError) as cant_open:
        # フォルダを同じ名前のファイルとして開くので、SQLITE_CANTOPEN になる
        load_view(ledger, folder_as_file, NOW)
    assert "壊れ" in str(broken_error.value), str(broken_error.value)
    assert "壊れ" not in str(cant_open.value), str(cant_open.value)
    assert "接続" in str(cant_open.value), str(cant_open.value)


def test_load_view_reports_invalid_records(tmp_path):
    ledger = Store(tmp_path / "l.sqlite3")
    ledger.append_ledger([("mode", "", {"ts_ms": 1, "scope": "all", "mode": "bad", "reason": "x"})])
    ledger.close()
    with pytest.raises(StatusDataError):
        load_view(tmp_path / "l.sqlite3", tmp_path / "s.sqlite3", NOW)


def test_latest_prediction_is_used(tmp_path):
    ledger, status = open_stores(tmp_path, sample_snapshot())
    save(ledger, [prediction(ts_ms=T0 + DAY_MS, direction=-1, prob_up=0.125, horizon_min=60)])
    made = by_symbol(build_view(ledger, status, NOW))["USD_JPY"].prediction
    assert made.direction == -1 and made.confidence == 0.875 and made.horizon_min == 60


def multi_stores(tmp_path):
    base = sample_snapshot()
    other_balance = BalanceView(50_000.0, 50_800.0, 10_000.0, 40_000.0)
    other_position = PositionView("q1", "USD_JPY", -1, 300.0, 800.0, 151.0, None, 300.0)
    main = AccountDetail(
        "main", "model", "evaluation", base.virtual.balance, base.virtual.positions
    )
    other = AccountDetail(
        "trend-01", "external", "emergency", other_balance, (other_position,), False
    )
    ledger, status = open_stores(tmp_path, replace(base, accounts=(main, other)))
    save(
        ledger,
        [
            trade(trade_id="x1", pnl=700.0, account_id="trend-01"),
            trade(trade_id="x2", pnl=-200.0, account_id="trend-01", exit_ms=T0 - DAY_MS),
            ModeChange(T0, "all", "emergency", "emergency:user_stop 停止", "trend-01"),
        ],
    )
    return ledger, status


def test_panels_show_pnl_positions_and_mode_per_account(tmp_path):
    ledger, status = multi_stores(tmp_path)
    view = build_view(ledger, status, NOW)
    main, other = view.panels
    assert (main.account_id, main.policy, main.mode) == ("main", "model", "evaluation")
    assert (other.account_id, other.policy, other.mode) == ("trend-01", "external", "emergency")
    # 口座ごとの損益。他の口座の取引と混ざらない
    assert (main.realized, main.unrealized, main.day_pnl) == (1000.0, 2000.0, 3000.0)
    assert (other.realized, other.unrealized, other.day_pnl) == (700.0, 800.0, 1500.0)
    assert main.total_pnl == 1000.0 + 9999.0 and other.total_pnl == 500.0
    assert (main.trade_count, other.trade_count) == (2, 1)
    assert [p.position_id for p in main.positions] == ["p1", "p2"]
    assert [p.position_id for p in other.positions] == ["q1"]
    assert other.available == 40_000.0 and other.evaluation_running is False
    # 全体のモードは main のもの。従来の仮想口座の表は main の値
    assert view.overall_mode == "evaluation"
    assert view.accounts[0].realized == 1000.0 and view.accounts[0].trade_count == 2


def test_an_old_snapshot_without_accounts_shows_main_from_virtual(tmp_path):
    ledger, status = open_stores(tmp_path, sample_snapshot())
    view = build_view(ledger, status, NOW)
    (only,) = view.panels
    assert (only.account_id, only.policy, only.mode) == ("main", "model", "evaluation")
    assert only.day_pnl == 3000.0 and len(only.positions) == 2
    assert snapshot_from_dict(snapshot_to_dict(sample_snapshot())).accounts == ()


def test_the_view_of_a_stopped_trader_still_lists_the_accounts_from_the_ledger(tmp_path):
    ledger, status = open_stores(tmp_path, None)
    save(ledger, [ModeChange(T0, "all", "emergency", "emergency:user_stop 停止", "random-01")])
    view = build_view(ledger, status, NOW)
    assert [(p.account_id, p.mode) for p in view.panels] == [
        ("main", "evaluation"),
        ("random-01", "emergency"),
    ]
