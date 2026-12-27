"""GMOコインFXの接続部品の試験。偽の通信と偽のキーだけを使い、実通信はしない。"""

import importlib.util
import json
import traceback
from http.client import RemoteDisconnected
from pathlib import Path
from urllib.error import URLError

import pytest

from fx_trader.brokers.dedup import SubmissionGuard
from fx_trader.brokers.errors import BrokerMaintenance, SpecUnconfirmed
from fx_trader.brokers.gmo_fx import (
    GET_MIN_INTERVAL_S,
    POST_MIN_INTERVAL_S,
    GmoFxBroker,
    GmoFxClient,
    load_client,
    sign,
)
from fx_trader.http import RateLimiter
from fx_trader.status.credentials import VenueSecret
from fx_trader.trading.broker import BrokerError, BrokerTimeout, GuardedBroker
from fx_trader.trading.records import CloseRequest, Order, OrderRequest, OrderState, StopRequest

URL = "https://forex-api.coin.z.com/private/test-only"
PATH = "/test-only"
KEY = "fake-key-0001"
SECRET = "fake-secret-0002"


# {
#   "責務": {"FakeTransport": "決めた応答を返し、呼び出しを覚える偽の通信"},
#   "フィールド": {
#     "status": "HTTPの状態", "body": "本文", "error": "起こす例外", "calls": "呼び出し"
#   }
# }
class FakeTransport:
    # {
    #   "責務": {"__init__": "返す応答を決める"},
    #   "処理": ["値を覚える"],
    #   "引数": {"body": "本文の値かバイト列", "status": "HTTPの状態", "error": "起こす例外"},
    #   "戻り値": []
    # }
    def __init__(self, body: object = None, status: int = 200, error: Exception | None = None):
        self.body = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.status = status
        self.error = error
        self.calls: list[tuple[str, str, dict[str, str]]] = []

    # {
    #   "責務": {"__call__": "呼び出しを覚えて応答を返す"},
    #   "処理": ["例外の指定があれば起こす"],
    #   "引数": {"method": "メソッド", "url": "呼び出し先", "headers": "ヘッダー"},
    #   "戻り値": {"response": "(HTTPの状態, 本文)"}
    # }
    def __call__(self, method, url, headers):
        self.calls.append((method, url, dict(headers)))
        if self.error is not None:
            raise self.error
        return self.status, self.body


# {
#   "責務": {"_client": "偽の通信と偽のキーを持つ接続を作る"},
#   "処理": ["待たない制限器と固定の時刻を使う"],
#   "引数": {"transport": "偽の通信"},
#   "戻り値": {"client": "接続"}
# }
def _client(transport: FakeTransport) -> GmoFxClient:
    return GmoFxClient(
        VenueSecret(KEY),
        VenueSecret(SECRET),
        transport,
        limiter=RateLimiter(0),
        clock_ms=lambda: 1700000000000,
    )


# {
#   "責務": {"_assert_no_secret_in_trace": "例外の整形全体に秘密の値が出ないことを確かめる"},
#   "処理": ["format_exceptionの全文でKEYとSECRETを探す。連鎖の文も含む"],
#   "引数": {"raised": "pytest.raisesで受けた例外"},
#   "戻り値": []
# }
def _assert_no_secret_in_trace(raised: BaseException):
    text = "".join(traceback.format_exception(raised))
    assert KEY not in text and SECRET not in text


# {
#   "責務": {"_assert_clean_chain": "元の例外を連鎖させず、抑制された状態であることを確かめる"},
#   "処理": ["__cause__がNoneで、__suppress_context__が真であることを確かめる"],
#   "引数": {"raised": "pytest.raisesで受けた例外"},
#   "戻り値": []
# }
def _assert_clean_chain(raised: BaseException):
    assert raised.__cause__ is None
    assert raised.__suppress_context__


# {
#   "責務": {"test_sign_matches_recorded_tool": "署名が、記録のある道具の署名と一致する"},
#   "処理": ["道具のスクリプトを読み込み、同じ入力で比べる"],
#   "引数": {},
#   "戻り値": []
# }
def test_sign_matches_recorded_tool():
    path = Path(__file__).resolve().parents[2] / "scripts" / "ops" / "gmo_order_latency.py"
    spec = importlib.util.spec_from_file_location("gmo_order_latency", path)
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    args = ("1700000000000", "POST", "/v1/order", '{"a":1}')
    assert sign(VenueSecret(SECRET), *args) == tool.sign(SECRET, *args)


# {
#   "責務": {"test_get_signs_and_returns_data": "GETが3つのヘッダーを付け、dataを返す"},
#   "処理": ["外枠だけの成功の応答を返す"],
#   "引数": {},
#   "戻り値": []
# }
def test_get_signs_and_returns_data():
    transport = FakeTransport({"status": 0, "data": {}})
    assert _client(transport).get(URL, PATH) == {}
    ((method, url, headers),) = transport.calls
    assert (method, url) == ("GET", URL)
    assert headers["API-KEY"] == KEY
    assert headers["API-TIMESTAMP"] == "1700000000000"
    assert headers["API-SIGN"] == sign(VenueSecret(SECRET), "1700000000000", "GET", PATH, "")


# {
#   "責務": {"test_maintenance": "メンテナンスの番号はBrokerMaintenanceにする"},
#   "処理": ["2つの番号と、HTTPの失敗の場合を試す"],
#   "引数": {"code": "番号", "http": "HTTPの状態"},
#   "戻り値": []
# }
@pytest.mark.parametrize(("code", "http"), [("ERR-5201", 200), ("ERR-5202", 503)])
def test_maintenance(code, http):
    body = {"status": 5, "messages": [{"message_code": code}]}
    with pytest.raises(BrokerMaintenance):
        _client(FakeTransport(body, http)).get(URL, PATH)


# {
#   "責務": {"test_bad_responses": "失敗や壊れた応答はBrokerErrorにし、秘密を文に含めない"},
#   "処理": ["失敗の形を順に試し、再試行がないことも確かめる"],
#   "引数": {"body": "本文", "http": "HTTPの状態"},
#   "戻り値": []
# }
@pytest.mark.parametrize(
    ("body", "http"),
    [
        ({"status": 1, "messages": [{"message_code": "ERR-0000"}]}, 200),
        ({"status": 0}, 200),
        ({"status": False, "data": {}}, 200),
        ({"status": 0, "data": {}}, 500),
        ([1], 200),
        (b"<html>", 200),
        # 深く入れ子のJSONは解析の再帰の上限を超えるが、BrokerErrorにする
        (b"[" * 100_000, 200),
        # 空の本文と、UTF-8として読めない本文も、JSONの失敗と同じBrokerErrorにする
        (b"", 200),
        (b"\xff\xfe\x00", 200),
        (b"null", 200),
        # statusは整数の0だけを成功とする。文字列や小数の0は失敗にする
        ({"status": "0", "data": {}}, 200),
        ({"status": 0.0, "data": {}}, 200),
        # HTTPの状態が200以外なら、statusが0でも成功にしない
        ({"status": 0, "data": {}}, 302),
        ({"status": 0, "data": {}}, 204),
        # 番号の欄が形に合わない時は番号を出さず、秘密の値も文に入れない
        ({"status": 1, "messages": [{"message_code": SECRET}, "x", {"message_code": None}]}, 200),
        ({"status": 1, "messages": {"message_code": "ERR-0000"}}, 200),
    ],
)
def test_bad_responses(body, http):
    transport = FakeTransport(body, http)
    with pytest.raises(BrokerError) as raised:
        _client(transport).get(URL, PATH)
    assert not isinstance(raised.value, BrokerMaintenance)
    assert KEY not in str(raised.value) and SECRET not in str(raised.value)
    _assert_no_secret_in_trace(raised.value)
    assert len(transport.calls) == 1


# {
#   "責務": {"test_transport_failures": "時間切れと通信の失敗を、秘密を含まない例外にする"},
#   "処理": ["秘密を含む例外を偽の通信が起こす"],
#   "引数": {"error": "起こす例外", "expected": "期待する例外"},
#   "戻り値": []
# }
@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (TimeoutError(SECRET), BrokerTimeout),
        # urllibはタイムアウトをURLErrorで包むので、時間切れとして扱う
        (URLError(TimeoutError(SECRET)), BrokerTimeout),
        (ConnectionError(SECRET), BrokerError),
    ],
)
def test_transport_failures(error, expected):
    with pytest.raises(expected) as raised:
        _client(FakeTransport(error=error)).get(URL, PATH)
    assert SECRET not in str(raised.value)
    _assert_no_secret_in_trace(raised.value)
    _assert_clean_chain(raised.value)


# {
#   "責務": {"test_transport_errors_hide_values": "他の通信の例外を値なしのBrokerErrorにする"},
#   "補足": ["再送はしない。呼び出しは1回だけ"],
#   "処理": ["ヘッダーの不正、接続の拒否、途中切断、OSの例外を偽の通信が起こす"],
#   "引数": {"error": "起こす例外"},
#   "戻り値": []
# }
@pytest.mark.parametrize(
    "error",
    [
        # ヘッダーの値が不正な時、http.clientはValueErrorに値を入れて起こす
        ValueError(f"Invalid header value {SECRET}"),
        URLError(ConnectionRefusedError(SECRET)),
        RemoteDisconnected(SECRET),
        OSError(SECRET),
    ],
)
def test_transport_errors_hide_values(error):
    transport = FakeTransport(error=error)
    with pytest.raises(BrokerError) as raised:
        _client(transport).get(URL, PATH)
    assert not isinstance(raised.value, BrokerTimeout)
    assert KEY not in str(raised.value) and SECRET not in str(raised.value)
    _assert_no_secret_in_trace(raised.value)
    _assert_clean_chain(raised.value)
    assert len(transport.calls) == 1


# {
#   "責務": {"test_malformed_params_are_refused": "決めた形に合わないクエリは、通信せず拒否する"},
#   "処理": ["形が違う値、未知の名前を渡し、ValueErrorと呼び出し0回を確かめる"],
#   "引数": {"params": "クエリ"},
#   "戻り値": []
# }
@pytest.mark.parametrize(
    "params",
    [
        {"symbol": "usd/jpy"},
        {"symbol": "USD_JPY" * 5},
        {"count": "0"},
        {"count": "101"},
        {"count": "010"},
        {"order": "1"},
    ],
)
def test_malformed_params_are_refused(params):
    transport = FakeTransport({"status": 0, "data": {}})
    with pytest.raises(ValueError):
        _client(transport).get(URL, PATH, params)
    assert transport.calls == []


# {
#   "責務": {"test_params_go_in_url_but_not_in_signature": "クエリはURLへ入り署名へは入らない"},
#   "処理": ["USD_JPYと100を渡し、URLの形と署名が固定のパスだけで作られることを確かめる"],
#   "引数": {},
#   "戻り値": []
# }
def test_params_go_in_url_but_not_in_signature():
    transport = FakeTransport({"status": 0, "data": []})
    assert _client(transport).get(URL, PATH, {"symbol": "USD_JPY", "count": "100"}) == []
    ((_, url, headers),) = transport.calls
    assert url == URL + "?symbol=USD_JPY&count=100"
    assert headers["API-SIGN"] == sign(VenueSecret(SECRET), "1700000000000", "GET", PATH, "")


# {
#   "責務": {"test_get_rejects_unsafe_targets": "クエリや別のホストは、通信せず拒否する"},
#   "処理": ["ValueErrorと呼び出し0回を確かめる"],
#   "引数": {"url": "呼び出し先", "path": "署名のパス"},
#   "戻り値": []
# }
@pytest.mark.parametrize(
    ("url", "path"),
    [
        (URL + "?a=1", PATH),
        (URL, PATH + "?a=1"),
        ("https://example.com/test-only", PATH),
        ("http://forex-api.coin.z.com/test-only", PATH),
        (URL, "/other"),
    ],
)
def test_get_rejects_unsafe_targets(url, path):
    transport = FakeTransport({"status": 0, "data": {}})
    with pytest.raises(ValueError):
        _client(transport).get(url, path)
    assert transport.calls == []


# {
#   "責務": {"test_rate_limit": "GETの間隔が1秒6回を超えない"},
#   "処理": ["偽の時計と待つ関数で、2回目の待ち時間を調べる"],
#   "引数": {},
#   "戻り値": []
# }
def test_rate_limit():
    slept: list[float] = []
    limiter = RateLimiter(GET_MIN_INTERVAL_S, clock=lambda: 0.0, sleep=slept.append)
    client = GmoFxClient(
        VenueSecret(KEY), VenueSecret(SECRET), FakeTransport({"status": 0, "data": []}), limiter
    )
    client.get(URL, PATH)
    client.get(URL, PATH)
    assert slept == [pytest.approx(1 / 6)]
    assert POST_MIN_INTERVAL_S == 1.0


# {
#   "責務": {"test_unconfirmed_operations": "未確認の操作は、通信せず明示の例外で止まる"},
#   "処理": ["8つの操作を呼ぶ"],
#   "引数": {"operation": "操作の呼び出し"},
#   "戻り値": []
# }
@pytest.mark.parametrize(
    "operation",
    [
        lambda b: b.list_orders(),
        lambda b: b.list_fills(),
        lambda b: b.list_positions(),
        lambda b: b.get_balance(),
        lambda b: b.place_order(OrderRequest("c1", "USD_JPY", 1, 1.0, 1.0, 0)),
        lambda b: b.place_stop(StopRequest("c2", "p", 1.0, 0)),
        lambda b: b.close_position(CloseRequest("c3", "p", None, 0, "user")),
        lambda b: b.cancel_order("c1", 0),
    ],
)
def test_unconfirmed_operations(operation):
    transport = FakeTransport({"status": 0, "data": {}})
    with pytest.raises(SpecUnconfirmed) as raised:
        operation(GmoFxBroker(_client(transport)))
    assert not isinstance(raised.value, BrokerError)
    assert transport.calls == []


# {
#   "責務": {"test_default_gate_rejects_entry": "既定の門では、建ては拒否になり通信しない"},
#   "処理": ["GuardedBrokerで包んで建てる"],
#   "引数": {},
#   "戻り値": []
# }
def test_default_gate_rejects_entry():
    transport = FakeTransport({"status": 0, "data": {}})
    broker = GuardedBroker(GmoFxBroker(_client(transport)))
    order = broker.place_order(OrderRequest("c1", "USD_JPY", 1, 1.0, 1.0, 0))
    assert order.state == OrderState.REJECTED
    assert not broker.virtual
    assert transport.calls == []


# {
#   "責務": {"test_load_client": "キーが両方ある時だけ接続を作り、表示に値が出ない"},
#   "処理": ["偽の保存先を使う"],
#   "引数": {},
#   "戻り値": []
# }
def test_load_client():
    saved = {"fx-trader:gmo:api_key": KEY, "fx-trader:gmo:api_secret": SECRET}

    # {
    #   "責務": {"Reader": "辞書を読む偽の保存先"}, "フィールド": {"values": "値"}
    # }
    class Reader:
        def __init__(self, values):
            self.values = values

        def read(self, target):
            return self.values.get(target)

    client = load_client(Reader(saved), FakeTransport({}))
    assert client is not None
    assert KEY not in repr(vars(client)) and SECRET not in repr(vars(client))
    del saved["fx-trader:gmo:api_secret"]
    assert load_client(Reader(saved), FakeTransport({})) is None


# {
#   "責務": {"_order": "試験用の送る前の注文を作る"},
#   "処理": ["送信中の建ての注文にする"],
#   "引数": {"units": "数量"},
#   "戻り値": {"order": "注文"}
# }
def _order(units: float = 1.0) -> Order:
    return Order("c1", "USD_JPY", 1, units, "entry", "market", OrderState.SENDING, 0, 0)


# {
#   "責務": {"test_guard_sends_once": "同じ番号は1回だけ送る。内容が違えば拒否する"},
#   "処理": ["2回送り、数量を変えて3回目を試す"],
#   "引数": {},
#   "戻り値": []
# }
def test_guard_sends_once():
    sent: list[int] = []

    def send():
        sent.append(1)
        return Order("c1", "USD_JPY", 1, 1.0, "entry", "market", OrderState.ACCEPTED, 0, 1)

    guard = SubmissionGuard()
    first = guard.submit(_order(), send)
    assert guard.submit(_order(), send) == first
    assert first.state == OrderState.ACCEPTED and sent == [1]
    with pytest.raises(ValueError):
        guard.submit(_order(2.0), send)


# {
#   "責務": {"test_guard_unknown_is_not_resent": "結果が分からない番号は送り直さない"},
#   "処理": ["送信で例外を起こし、同じ番号を送る。送信中の再入も確かめる"],
#   "引数": {},
#   "戻り値": []
# }
def test_guard_unknown_is_not_resent():
    guard = SubmissionGuard()
    sent: list[int] = []

    def send():
        sent.append(1)
        assert guard.submit(_order(), send).state == OrderState.UNKNOWN
        raise BrokerTimeout("x")

    with pytest.raises(BrokerTimeout):
        guard.submit(_order(), send)
    assert guard.submit(_order(), send).state == OrderState.UNKNOWN
    assert sent == [1]


# {
#   "責務": {
#     "test_guard_compares_original_request_after_response": "応答が違っても、元の依頼で比べる"
#   },
#   "処理": ["数量や銘柄が違う応答を返させ、元の依頼で2回目を送る"],
#   "引数": {},
#   "戻り値": []
# }
def test_guard_compares_original_request_after_response():
    sent: list[int] = []

    def send():
        sent.append(1)
        return Order("c1", "EUR_JPY", -1, 9.0, "entry", "market", OrderState.ACCEPTED, 0, 1)

    guard = SubmissionGuard()
    first = guard.submit(_order(), send)
    assert first.symbol == "EUR_JPY"
    assert guard.submit(_order(), send) == first
    with pytest.raises(ValueError):
        guard.submit(_order(2.0), send)
    assert sent == [1]


# {
#   "責務": {
#     "test_message_code_is_shown_only_when_short_form": "短い形の番号だけを例外文に入れる"
#   },
#   "処理": ["短い番号、秘密らしい文字列、長い文字列の応答を順に試す"],
#   "引数": {"code": "業者の番号", "shown": "文に入る値。入らない時はNone"},
#   "戻り値": []
# }
@pytest.mark.parametrize(
    ("code", "shown"),
    [("ERR-0000", "ERR-0000"), ("<b>" + KEY, None), ("X" * 200, None), ("ERR-00000000", None)],
)
def test_message_code_is_shown_only_when_short_form(code, shown):
    body = {"status": 1, "messages": [{"message_code": code}]}
    with pytest.raises(BrokerError) as raised:
        _client(FakeTransport(body)).get(URL, PATH)
    text = str(raised.value)
    assert KEY not in text
    if shown is not None:
        assert shown in text
    else:
        assert code not in text and "省略" in text


# {
#   "責務": {"test_wait_is_last_before_send": "制限の待ちの後に時刻を取り、その時刻で署名して送る"},
#   "処理": ["待ち、時刻、送信の呼び出し順と、ヘッダーの時刻が待ち後の時刻であることを確かめる"],
#   "引数": {},
#   "戻り値": []
# }
def test_wait_is_last_before_send():
    events: list[str] = []

    class RecordingLimiter:
        def wait(self):
            events.append("wait")

    def clock():
        events.append("clock")
        return 1700000000000

    def transport(method, url, headers):
        events.append("send")
        assert headers["API-TIMESTAMP"] == "1700000000000"
        return 200, json.dumps({"status": 0, "data": {}}).encode()

    client = GmoFxClient(
        VenueSecret(KEY), VenueSecret(SECRET), transport, RecordingLimiter(), clock
    )
    client.get(URL, PATH)
    assert events == ["wait", "clock", "send"]
