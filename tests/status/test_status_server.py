import http.client
import json
import threading
from contextlib import contextmanager
from pathlib import Path
from urllib.parse import urlencode

from status_data import NOW, fill_ledger, sample_snapshot

from fx_trader.cli import main
from fx_trader.status.server import StatusApp, make_server
from fx_trader.status.store import StatusStore
from fx_trader.status.view import latest_modes
from fx_trader.storage import Store

DEFAULT = Path(__file__).resolve().parents[2] / "config" / "default.toml"
TOKEN = "test-token-0123456789"


# {
#   "責務": {"running": "見本のデータでサーバをポート0で起動し、接続の窓口を渡す"},
#   "処理": ["見本を保存する", "127.0.0.1だけで待ち受けて別のスレッドで動かす", "終わったら止める"],
#   "引数": {"tmp_path": "一時フォルダ", "alive": "取引の処理が動いているか"},
#   "戻り値": {"client": "(接続の関数, アプリ, 記録のファイル, 状態のファイル)"}
# }
@contextmanager
def running(tmp_path, alive=True, snapshot=None):
    ledger_path = tmp_path / "ledger.sqlite3"
    status_path = tmp_path / "status.sqlite3"
    with Store(ledger_path) as ledger:
        fill_ledger(ledger)
    with StatusStore(status_path) as status:
        status.publish(snapshot or sample_snapshot(), NOW - 1000 if alive else NOW - 60_000)
    app = StatusApp(ledger_path, status_path, now_ms=lambda: NOW, token=TOKEN)
    server = make_server(app, 0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    port = server.server_address[1]

    def call(method, path, body=None, headers=None):
        connection = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        merged = {"Host": f"127.0.0.1:{port}"}
        merged.update(headers or {})
        if body is not None:
            merged["Content-Type"] = "application/x-www-form-urlencoded"
        connection.request(method, path, body=body, headers=merged)
        response = connection.getresponse()
        data = response.read().decode("utf-8")
        result = (response.status, dict(response.getheaders()), data)
        connection.close()
        return result

    try:
        yield call, app, ledger_path, status_path
    finally:
        server.shutdown()
        server.server_close()
        thread.join(5)


def form(**values):
    return urlencode(values)


def test_server_listens_on_localhost_only(tmp_path):
    app = StatusApp(tmp_path / "l.sqlite3", tmp_path / "s.sqlite3", now_ms=lambda: NOW)
    server = make_server(app, 0)
    try:
        assert server.server_address[0] == "127.0.0.1"
    finally:
        server.server_close()


def test_page_is_served_with_protective_headers(tmp_path):
    with running(tmp_path) as (call, *_):
        status, headers, body = call("GET", "/")
    assert status == 200 and "text/html" in headers["Content-Type"]
    assert headers["Cache-Control"] == "no-store"
    assert "default-src 'none'" in headers["Content-Security-Policy"]
    assert headers["X-Frame-Options"] == "DENY"
    assert TOKEN in body and "USD_JPY" in body and "+3,000円" in body


def test_fragment_is_served_for_auto_refresh(tmp_path):
    with running(tmp_path) as (call, *_):
        status, _, body = call("GET", "/fragment")
    assert status == 200 and 'id="status-overall-mode"' in body and TOKEN not in body


def test_foreign_host_and_origin_are_refused(tmp_path):
    with running(tmp_path) as (call, _, ledger_path, status_path):
        assert call("GET", "/", headers={"Host": "evil.example:80"})[0] == 403
        bad = form(token=TOKEN, op="emergency_stop")
        assert call("POST", "/do", bad, {"Origin": "http://evil.example"})[0] == 403
        assert call("POST", "/do", bad, {"Origin": "null"})[0] == 403
    with StatusStore(status_path) as status:
        assert status.requests() == []


def test_post_without_the_token_does_nothing(tmp_path):
    with running(tmp_path) as (call, _, ledger_path, status_path):
        assert call("POST", "/do", form(op="emergency_stop"))[0] == 403
        assert call("POST", "/do", form(token="wrong", op="emergency_stop"))[0] == 403
    with StatusStore(status_path) as status, Store(ledger_path) as ledger:
        assert status.requests() == []
        assert latest_modes(ledger)["all"].mode == "evaluation"


def test_emergency_stop_is_accepted_without_confirmation(tmp_path):
    with running(tmp_path) as (call, _, ledger_path, status_path):
        status, headers, _ = call("POST", "/do", form(token=TOKEN, op="emergency_stop"))
        assert status == 303 and headers["Location"] == "/?notice=accepted"
        page = call("GET", "/fragment")[2]
    with StatusStore(status_path) as store, Store(ledger_path) as ledger:
        assert [r.kind for r in store.requests()] == ["emergency_stop"]
        assert latest_modes(ledger)["all"].mode == "emergency"
    assert "緊急停止" in page and "待機中" in page


def test_operations_with_confirmation_cannot_skip_it(tmp_path):
    with running(tmp_path) as (call, _, _, status_path):
        assert call("POST", "/do", form(token=TOKEN, op="close_all"))[0] == 400
        assert call("POST", "/do", form(token=TOKEN, op="close_all", confirmed="1"))[0] == 303
        assert call("POST", "/do", form(token=TOKEN, op="export_review"))[0] == 303
        assert call("POST", "/do", form(token=TOKEN, op="evaluation_stop"))[0] == 400
        assert call("POST", "/do", form(token=TOKEN, op="evaluation_start"))[0] == 303
    with StatusStore(status_path) as store:
        assert [r.kind for r in store.requests()] == [
            "close_all",
            "export_review",
            "evaluation_start",
        ]


def test_unknown_operation_and_methods_are_refused(tmp_path):
    with running(tmp_path) as (call, *_):
        assert call("POST", "/do", form(token=TOKEN, op="rm_rf"))[0] == 400
        assert call("GET", "/missing")[0] == 404
        assert call("PUT", "/do", "x")[0] == 405
        assert call("GET", "/do")[0] == 405


def test_confirm_page_lists_the_judgement(tmp_path):
    with running(tmp_path) as (call, *_):
        status, _, body = call("GET", "/confirm?" + form(op="approve", scope="USD_JPY"))
        assert status == 200 and "仮想口座の取引" in body and "+11,499円" in body
        assert call("GET", "/confirm?" + form(op="nope"))[0] == 400
        assert call("GET", "/confirm?" + form(op="emergency_stop"))[0] == 400


def test_trader_down_creates_no_request_and_says_so(tmp_path):
    with running(tmp_path, alive=False) as (call, _, _, status_path):
        page = call("GET", "/")[2]
        assert "停止中" in page and "業者の画面で建玉を確認" in page
        status, headers, _ = call("POST", "/do", form(token=TOKEN, op="close_all", confirmed="1"))
        assert status == 303 and headers["Location"] == "/?notice=trader_down"
        notice = call("GET", "/?notice=trader_down")[2]
        assert "依頼を作りませんでした" in notice
    with StatusStore(status_path) as store:
        assert store.requests() == []


def test_unknown_notice_code_is_ignored(tmp_path):
    with running(tmp_path) as (call, *_):
        body = call("GET", "/?notice=%3Cscript%3E")[2]
    assert 'id="notice"' not in body and "alert(" not in body


def test_unreadable_database_shows_no_last_display(tmp_path):
    with running(tmp_path) as (call, _, ledger_path, _):
        assert "USD_JPY" in call("GET", "/fragment")[2]
        ledger_path.unlink()
        for suffix in ("-wal", "-shm"):
            Path(str(ledger_path) + suffix).unlink(missing_ok=True)
        status, _, body = call("GET", "/fragment")
        page = call("GET", "/")[2]
    assert status == 200 and "データベースを読めません" in body
    assert "USD_JPY" not in body and "USD_JPY" not in page
    assert "データベースを読めません" in page


def test_stop_command_records_the_emergency_stop(tmp_path, capsys):
    db = tmp_path / "data" / "fx.sqlite3"
    db.parent.mkdir()
    config = tmp_path / "config.toml"
    config.write_text(
        DEFAULT.read_text(encoding="utf-8").replace(
            '"data/fx_trader.sqlite3"', json.dumps(db.as_posix())
        ),
        encoding="utf-8",
    )
    with Store(db) as ledger:
        fill_ledger(ledger)
    assert main(["--config", str(config), "status", "stop"], now_ms=NOW) == 0
    out = capsys.readouterr().out
    assert "緊急停止" in out and "業者の画面" in out
    with Store(db) as ledger:
        assert latest_modes(ledger)["all"].mode == "emergency"


def test_an_emergency_stop_can_name_one_account(tmp_path):
    with running(tmp_path) as (call, _, ledger_path, status_path):
        sent = form(token=TOKEN, op="emergency_stop", account_id="trend-01")
        status, headers, _ = call("POST", "/do", sent)
        assert status == 303 and headers["Location"] == "/?notice=accepted"
        bad = form(token=TOKEN, op="emergency_stop", account_id="Bad Id")
        assert call("POST", "/do", bad)[1]["Location"] == "/?notice=invalid_account"
    with StatusStore(status_path) as store, Store(ledger_path) as ledger:
        assert [r.params for r in store.requests()] == [{"account_id": "trend-01"}]
        assert latest_modes(ledger, "trend-01")["all"].mode == "emergency"
        assert latest_modes(ledger)["all"].mode == "evaluation"


def test_close_all_confirm_page_names_the_virtual_positions(tmp_path):
    from dataclasses import replace

    from status_data import sample_snapshot

    from fx_trader.status.snapshot import AccountDetail, PositionView

    positions = (
        PositionView("p1", "USD_JPY", 1, 1000.0, 0.0, None, None, None),
        PositionView("p2", "BTC_JPY", -1, 0.5, 0.0, None, None, None),
    )
    accounts = (AccountDetail("main", "model", "evaluation", None, positions),)
    snapshot = replace(sample_snapshot(), real=None, accounts=accounts)
    with running(tmp_path, snapshot=snapshot) as (call, _, _, _):
        status, _, body = call("GET", "/confirm?" + form(op="close_all"))
    assert status == 200
    assert "仮想口座: main" in body and "建玉の件数" in body and "2件" in body
    assert "main USD_JPY 買い 1,000" in body
    assert "実口座(業者)" not in body


def test_close_all_confirm_with_no_positions_redirects_to_the_notice(tmp_path):
    from dataclasses import replace

    from status_data import sample_snapshot

    from fx_trader.status.snapshot import AccountDetail

    accounts = (AccountDetail("main", "model", "evaluation", None, ()),)
    snapshot = replace(sample_snapshot(), real=None, accounts=accounts)
    with running(tmp_path, snapshot=snapshot) as (call, _, _, status_path):
        status, headers, _ = call("GET", "/confirm?" + form(op="close_all"))
    assert status == 303 and headers["Location"] == "/?notice=close_all_empty"
    with StatusStore(status_path) as store:
        assert store.requests() == []
