# {
#   "責務": {"status.server": "状態の画面を、127.0.0.1だけで待ち受ける小さなHTTPサーバで配る"},
#   "補足": [
#     "標準ライブラリだけで動きます。外部のネットワークには接続しません",
#     "他のパソコンからは接続できません。待ち受ける場所は127.0.0.1に固定し、変えられません",
#     "他のサイトのページから操作されないように、HostとOriginを検査し、操作にトークンを要求します",
#     "確認が必要な操作は、確認の画面を通った送信(confirmed=1)だけを受け付けます",
#     "画面を止めても、取引の処理と安全対策は動き続けます。画面は別のプロセスです"
#   ]
# }
import secrets
import sqlite3
import time
from collections.abc import Callable, Mapping
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, quote, urlsplit

from fx_trader.status.operations import (
    NOTICES,
    OPERATIONS,
    close_all_preview,
    emergency_stop_from_command,
    submit_operation,
    trader_alive,
)
from fx_trader.status.render import (
    render_confirm,
    render_fragment,
    render_page,
    render_unreadable,
    render_unreadable_fragment,
)
from fx_trader.status.snapshot import StatusDataError
from fx_trader.status.store import StatusStore
from fx_trader.status.view import judgement_lines, load_view
from fx_trader.storage import Store

# 待ち受ける場所。他のパソコンからは接続できない
HOST = "127.0.0.1"
# 送信の本文の上限(バイト)
_MAX_BODY = 4096
_HEADERS = {
    "Content-Type": "text/html; charset=utf-8",
    "Cache-Control": "no-store",
    "Content-Security-Policy": (
        "default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; "
        "connect-src 'self'; form-action 'self'; frame-ancestors 'none'; base-uri 'none'"
    ),
    "X-Frame-Options": "DENY",
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
}

Response = tuple[int, dict[str, str], bytes]


# {
#   "責務": {"StatusApp": "リクエストを受けて、ページと操作の結果を返す。サーバから分けて試せる"},
#   "フィールド": {
#     "ledger_path": "記録のファイル", "status_path": "状態のファイル",
#     "token": "操作の保護のトークン。起動のたびに作る", "port": "待ち受けているポート"
#   }
# }
class StatusApp:
    # {
    #   "責務": {"__init__": "保存先と時刻の関数を受け取る"},
    #   "処理": ["トークンがなければ、乱数で作る"],
    #   "引数": {
    #     "ledger_path": "記録のファイル", "status_path": "状態のファイル",
    #     "now_ms": "現在の時刻を返す関数。テストで差し替える", "token": "固定するトークン"
    #   },
    #   "戻り値": []
    # }
    def __init__(
        self,
        ledger_path: Path,
        status_path: Path,
        now_ms: Callable[[], int] | None = None,
        token: str | None = None,
    ) -> None:
        self.ledger_path = Path(ledger_path)
        self.status_path = Path(status_path)
        self.now_ms = now_ms or (lambda: time.time_ns() // 1_000_000)
        self.token = token or secrets.token_urlsafe(24)
        self.port = 0

    # {
    #   "責務": {"handle": "リクエスト1件を処理して、応答を返す"},
    #   "処理": [
    #     "Hostが自分のものでなければ拒否する",
    #     "GETはページ、更新の部分、確認の画面を返す",
    #     "POSTは /do だけを受け付ける"
    #   ],
    #   "引数": {
    #     "method": "メソッド", "target": "パスとquery", "headers": "ヘッダ", "body": "本文"
    #   },
    #   "戻り値": {"response": "(状態コード, ヘッダ, 本文)"}
    # }
    def handle(
        self, method: str, target: str, headers: Mapping[str, str], body: bytes = b""
    ) -> Response:
        lowered = {key.lower(): value for key, value in headers.items()}
        if lowered.get("host", "").lower() not in self._hosts():
            return _text(403, "このホストからは操作できません")
        parts = urlsplit(target)
        query = parse_qs(parts.query, keep_blank_values=True)
        if method == "GET":
            if parts.path == "/":
                return self._page(_first(query, "notice"))
            if parts.path == "/fragment":
                return self._fragment()
            if parts.path == "/confirm":
                return self._confirm(_first(query, "op"), _first(query, "scope"))
            if parts.path == "/do":
                return _text(405, "この操作は送信でだけ受け付けます")
            return _text(404, "ページがありません")
        if method == "POST" and parts.path == "/do":
            return self._do(lowered.get("origin"), parse_qs(body.decode("utf-8", "replace")))
        if parts.path in ("/", "/fragment", "/confirm", "/do"):
            return _text(405, "このメソッドは使えません")
        return _text(404, "ページがありません")

    # {
    #   "責務": {"_hosts": "自分のものとして受け付けるHostを返す"},
    #   "処理": ["127.0.0.1とlocalhostに、ポートを付ける"],
    #   "引数": {},
    #   "戻り値": {"hosts": "Hostの集合"}
    # }
    def _hosts(self) -> set[str]:
        return {f"127.0.0.1:{self.port}", f"localhost:{self.port}"}

    # {
    #   "責務": {"_page": "状態の画面の全体を返す"},
    #   "処理": ["表示を作る。読めなければ、読めないことだけを表示する"],
    #   "引数": {"notice": "お知らせの名前。なければNone"},
    #   "戻り値": {"response": "応答"}
    # }
    def _page(self, notice: str | None) -> Response:
        code = notice if notice in NOTICES else None
        try:
            view = load_view(self.ledger_path, self.status_path, self.now_ms())
        except StatusDataError as error:
            return _html(200, render_unreadable(str(error), code))
        return _html(200, render_page(view, self.token, code))

    # {
    #   "責務": {"_fragment": "1秒ごとに差し替える部分を返す"},
    #   "処理": ["表示を作る。読めなければ、読めないことだけを返す"],
    #   "引数": {},
    #   "戻り値": {"response": "応答"}
    # }
    def _fragment(self) -> Response:
        try:
            view = load_view(self.ledger_path, self.status_path, self.now_ms())
        except StatusDataError as error:
            return _html(200, render_unreadable_fragment(str(error)))
        return _html(200, render_fragment(view))

    # {
    #   "責務": {"_confirm_lines": "確認の画面に出す判定の内容を、操作ごとに作る"},
    #   "処理": [
    #     "承認は仮想口座の判定の内容を出す",
    #     "全建玉の決済は、GUIと同じく全口座の仮想口座の建玉の内容を出す",
    #     "他の操作は内容を出さない"
    #   ],
    #   "引数": {"kind": "操作の名前", "ledger": "記録", "status": "状態", "scope": "承認の対象"},
    #   "戻り値": {"lines": "(項目, 値)の一覧"}
    # }
    def _confirm_lines(self, kind, ledger, status, scope) -> list[tuple[str, str]]:
        if kind == "approve":
            return judgement_lines(ledger, scope or "all")
        if kind == "close_all":
            return list(close_all_preview(status, self.now_ms()).lines)
        return []

    # {
    #   "責務": {"_confirm": "確認の画面を返す"},
    #   "処理": ["確認が必要な操作だけ受け付ける", "承認なら、仮想口座の判定の内容を添える"],
    #   "引数": {"kind": "操作の名前", "scope": "承認の対象"},
    #   "戻り値": {"response": "応答"}
    # }
    def _confirm(self, kind: str | None, scope: str | None) -> Response:
        if kind not in OPERATIONS or not OPERATIONS[kind].confirm:
            return _text(400, "確認が必要な操作ではありません")
        try:
            if not self.ledger_path.is_file():
                raise StatusDataError(f"記録のファイルがありません: {self.ledger_path}")
            with Store(self.ledger_path) as ledger, StatusStore(self.status_path) as status:
                if (
                    kind == "close_all"
                    and close_all_preview(status, self.now_ms()).state == "empty"
                ):
                    return 303, {"Location": "/?notice=close_all_empty", "Content-Length": "0"}, b""
                lines = self._confirm_lines(kind, ledger, status, scope)
                alive = trader_alive(status, self.now_ms())
        except (StatusDataError, sqlite3.Error, ValueError, TypeError, KeyError) as error:
            return _html(200, render_unreadable(str(error)))
        shown = (scope or "all") if kind == "approve" else ""
        return _html(200, render_confirm(kind, shown, self.token, lines, trader_alive=alive))

    # {
    #   "責務": {"_do": "操作の送信を受けて、依頼とモード変更を作る"},
    #   "処理": [
    #     "Originがあれば自分のものか、トークンが合うかを調べる",
    #     "確認が必要な操作は、確認を通った送信だけ受け付ける",
    #     "結果の名前を付けて、状態の画面へ移す"
    #   ],
    #   "引数": {"origin": "Originヘッダ。なければNone", "form": "送信の項目"},
    #   "戻り値": {"response": "応答"}
    # }
    def _do(self, origin: str | None, form: dict[str, list[str]]) -> Response:
        allowed = {f"http://127.0.0.1:{self.port}", f"http://localhost:{self.port}"}
        if origin is not None and origin not in allowed:
            return _text(403, "他のサイトからは操作できません")
        sent = (_first(form, "token") or "").encode("utf-8")
        if not secrets.compare_digest(sent, self.token.encode("utf-8")):
            return _text(403, "操作の許可がありません。画面を開き直してください")
        kind = _first(form, "op")
        if kind not in OPERATIONS:
            return _text(400, "知らない操作です")
        if OPERATIONS[kind].confirm and _first(form, "confirmed") != "1":
            return _text(400, "確認の画面を通っていません")
        try:
            if not self.ledger_path.is_file():
                raise StatusDataError("記録のファイルがありません")
            with Store(self.ledger_path) as ledger, StatusStore(self.status_path) as status:
                result = submit_operation(
                    ledger,
                    status,
                    kind,
                    self.now_ms(),
                    scope=_first(form, "scope"),
                    account_id=_first(form, "account_id") or None,
                )
            code = result.code
        except StatusDataError, sqlite3.Error, ValueError, TypeError, KeyError:
            code = "unreadable"
        return 303, {"Location": f"/?notice={quote(code)}", "Content-Length": "0"}, b""


# {
#   "責務": {"_first": "項目の最初の値を返す"},
#   "処理": ["なければNoneを返す"],
#   "引数": {"values": "項目の辞書", "name": "名前"},
#   "戻り値": {"value": "値"}
# }
def _first(values: Mapping[str, list[str]], name: str) -> str | None:
    found = values.get(name)
    return found[0] if found else None


# {
#   "責務": {"_html": "HTMLの応答を作る"},
#   "処理": ["保護のヘッダを付ける"],
#   "引数": {"status": "状態コード", "html": "本文"},
#   "戻り値": {"response": "応答"}
# }
def _html(status: int, html: str) -> Response:
    return status, dict(_HEADERS), html.encode("utf-8")


# {
#   "責務": {"_text": "短い文の応答を作る"},
#   "処理": ["HTMLの応答にして、文を本文にする"],
#   "引数": {"status": "状態コード", "message": "文"},
#   "戻り値": {"response": "応答"}
# }
def _text(status: int, message: str) -> Response:
    return _html(status, f'<!doctype html><html lang="ja"><meta charset="utf-8"><p>{message}</p>')


# {
#   "責務": {"make_server": "127.0.0.1だけで待ち受けるサーバを作る"},
#   "処理": ["待ち受けるポートをアプリに伝える", "リクエストをアプリに渡す部品を作る"],
#   "引数": {"app": "アプリ", "port": "ポート。0なら空いているポート"},
#   "戻り値": {"server": "まだ動かしていないサーバ"}
# }
def make_server(app: StatusApp, port: int = 0) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        # {
        #   "責務": {"_serve": "リクエストをアプリに渡して、応答を返す"},
        #   "処理": ["本文を上限まで読み、アプリの応答を書く"],
        #   "引数": {},
        #   "戻り値": []
        # }
        def _serve(self) -> None:
            try:
                length = min(int(self.headers.get("Content-Length") or 0), _MAX_BODY)
            except ValueError:
                length = 0
            body = self.rfile.read(length) if length > 0 else b""
            status, headers, payload = app.handle(
                self.command, self.path, dict(self.headers.items()), body
            )
            self.send_response(status)
            headers = {"Content-Length": str(len(payload)), **headers}
            for name, value in headers.items():
                self.send_header(name, value)
            self.end_headers()
            self.wfile.write(payload)

        do_GET = do_POST = do_PUT = do_DELETE = do_PATCH = do_HEAD = _serve

        # {
        #   "責務": {"log_message": "リクエストの記録を出さない"},
        #   "処理": ["何もしない"],
        #   "引数": {"format": "書式", "args": "値"},
        #   "戻り値": []
        # }
        def log_message(self, format: str, *args: object) -> None:
            return

    server = ThreadingHTTPServer((HOST, port), Handler)
    server.daemon_threads = True
    app.port = server.server_address[1]
    return server


# {
#   "責務": {"serve": "状態の画面を、止められるまで配り続ける"},
#   "処理": ["サーバを作ってURLを表示する", "止められたら、取引の処理は続くことを表示する"],
#   "引数": {"app": "アプリ", "port": "ポート"},
#   "戻り値": []
# }
def serve(app: StatusApp, port: int) -> None:
    server = make_server(app, port)
    print(f"状態の画面: http://{HOST}:{app.port}/ (止める時は Ctrl+C)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        print("画面を止めました。取引の処理と安全対策は動いています。")


# {
#   "責務": {"run_stop": "画面が使えない時のために、コマンドで緊急停止する"},
#   "処理": ["画面の緊急停止と同じ仕組みで、依頼とモード変更を作り、結果を表示する"],
#   "引数": {
#     "ledger_path": "記録のファイル", "status_path": "状態のファイル", "now_ms": "現在の時刻"
#   },
#   "戻り値": {"code": "受け付けたら0、できなければ1"}
# }
def run_stop(ledger_path: Path, status_path: Path, now_ms: int) -> int:
    with Store(ledger_path) as ledger, StatusStore(status_path) as status:
        result = emergency_stop_from_command(ledger, status, now_ms)
    print(f"緊急停止: {result.message}")
    return 0 if result.accepted else 1
