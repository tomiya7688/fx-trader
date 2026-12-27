"""実通信の関数と、接続の宛先の固定の試験。偽の接続だけを使う。"""

import inspect
from http.client import IncompleteRead

import pytest

from fx_trader.brokers import gmo_https
from fx_trader.brokers.gmo_fx import CRYPTO_HOST, HOST, GmoCryptoClient, GmoFxClient, sign
from fx_trader.http import RateLimiter
from fx_trader.status.credentials import VenueSecret
from fx_trader.trading.broker import BrokerError, BrokerTimeout

KEY = "fake-key-0001"
SECRET = "fake-secret-0002"


# {
#   "責務": {"FakeConnection": "呼び出しを覚える偽のHTTPS接続。既定では転送の応答を返す"},
#   "フィールド": {
#     "made": "作った接続",
#     "reply": "次の応答の(状態, 本文, ヘッダー)",
#     "read_error": "本文を読む時に起こす例外。無ければNone",
#     "sent": "送った内容",
#     "closed": "閉じたか"
#   }
# }
class FakeConnection:
    made: list = []
    reply: tuple = (302, b"moved", {})
    read_error: BaseException | None = None
    request_error: BaseException | None = None

    # {
    #   "責務": {"__init__": "宛先を覚える"},
    #   "処理": ["作った接続を記録する"],
    #   "引数": {"host": "宛先", "timeout": "待ち時間"},
    #   "戻り値": []
    # }
    def __init__(self, host, timeout):
        self.host, self.timeout, self.sent, self.closed = host, timeout, [], False
        FakeConnection.made.append(self)

    # {
    #   "責務": {"request": "送る内容を覚える"},
    #   "処理": ["記録する", "request_errorがあれば送信の途中で起こす"],
    #   "引数": {"method": "メソッド", "target": "パスとクエリ", "headers": "ヘッダー"},
    #   "戻り値": []
    # }
    def request(self, method, target, headers):
        self.sent.append((method, target, headers))
        if FakeConnection.request_error is not None:
            raise FakeConnection.request_error

    # {
    #   "責務": {"getresponse": "用意した応答を返す"},
    #   "処理": ["状態・本文・ヘッダーを自分に写して自分を返す"],
    #   "引数": {},
    #   "戻り値": {"response": "応答"}
    # }
    def getresponse(self):
        self.status, self._body, self._headers = FakeConnection.reply
        return self

    # {
    #   "責務": {"getheader": "用意したヘッダーの値を返す"},
    #   "処理": ["名前で探し、無ければNoneを返す"],
    #   "引数": {"name": "ヘッダー名"},
    #   "戻り値": {"value": "値かNone"}
    # }
    def getheader(self, name):
        return self._headers.get(name)

    # {
    #   "責務": {"read": "用意した本文を上限まで返す。途中で切れた時の例外も再現する"},
    #   "処理": ["read_errorがあれば起こす", "本文を上限の長さで切って返す"],
    #   "引数": {"size": "上限"},
    #   "戻り値": {"body": "本文"}
    # }
    def read(self, size):
        if FakeConnection.read_error is not None:
            raise FakeConnection.read_error
        return self._body[:size]

    # {
    #   "責務": {"close": "閉じたことを覚える"},
    #   "処理": ["印を付ける"],
    #   "引数": {},
    #   "戻り値": []
    # }
    def close(self):
        self.closed = True


# {
#   "責務": {"_fake": "接続を偽物にして、応答の設定を既定に戻す"},
#   "処理": ["差し替えて記録を空にし、応答を既定に戻す"],
#   "引数": {"monkeypatch": "差し替え"},
#   "戻り値": []
# }
@pytest.fixture(autouse=True)
def _fake(monkeypatch):
    FakeConnection.made = []
    FakeConnection.reply = (302, b"moved", {})
    FakeConnection.read_error = None
    FakeConnection.request_error = None
    monkeypatch.setattr(gmo_https, "HTTPSConnection", FakeConnection)


# {
#   "責務": {"test_get_is_sent_once_without_redirect": "固定の宛先へ1回だけ送り、転送は追わない"},
#   "処理": ["2つのホストで確かめる"],
#   "引数": {"host": "宛先"},
#   "戻り値": []
# }
@pytest.mark.parametrize("host", [HOST, CRYPTO_HOST])
def test_get_is_sent_once_without_redirect(host):
    status, body = gmo_https.https_get("GET", f"https://{host}/private/v1/x?symbol=A", {"a": "b"})
    assert (status, body) == (302, b"moved")
    (conn,) = FakeConnection.made
    assert conn.host == host and conn.closed and conn.timeout > 0
    assert conn.sent == [("GET", "/private/v1/x?symbol=A", {"a": "b"})]


# {
#   "責務": {"test_refuses_other_methods_and_hosts": "GET以外と別の宛先は接続を作らない"},
#   "処理": ["ValueErrorと接続0件を確かめる"],
#   "引数": {"method": "メソッド", "url": "呼び出し先"},
#   "戻り値": []
# }
@pytest.mark.parametrize(
    ("method", "url"),
    [
        ("POST", f"https://{HOST}/private/v1/order"),
        ("PUT", f"https://{HOST}/private/v1/order"),
        ("DELETE", f"https://{CRYPTO_HOST}/private/v1/order"),
        ("GET", f"http://{HOST}/private/v1/x"),
        ("GET", "https://example.com/private/v1/x"),
        ("GET", f"https://{HOST}.example.com/private/v1/x"),
        ("GET", f"https://{HOST}@example.com/private/v1/x"),
        ("GET", f"https://{HOST}:8443/private/v1/x"),
    ],
)
def test_refuses_other_methods_and_hosts(method, url):
    with pytest.raises(ValueError):
        gmo_https.https_get(method, url, {})
    assert FakeConnection.made == []


# {
#   "責務": {"test_clients_have_no_write_method": "接続に書き込みの操作がない"},
#   "処理": ["公開の操作の名前を固定する"],
#   "引数": {},
#   "戻り値": []
# }
def test_clients_have_no_write_method():
    for cls in (GmoFxClient, GmoCryptoClient):
        public = {n for n, _ in inspect.getmembers(cls, inspect.isfunction) if n[0] != "_"}
        assert public == {"get", "read"}


# {
#   "責務": {"test_crypto_client_signs_without_query": "署名は/v1からのパスで、クエリを含めない"},
#   "処理": ["偽の通信で、URLと署名を確かめる。FXの宛先は拒否する"],
#   "引数": {},
#   "戻り値": []
# }
def test_crypto_client_signs_without_query():
    calls = []

    def transport(method, url, headers):
        calls.append((method, url, headers))
        return 200, b'{"status":0,"data":{}}'

    client = GmoCryptoClient(
        VenueSecret(KEY), VenueSecret(SECRET), transport, RateLimiter(0), lambda: 1700000000000
    )
    client.read("/v1/activeOrders", {"symbol": "BTC_JPY"})
    ((method, url, headers),) = calls
    assert url == f"https://{CRYPTO_HOST}/private/v1/activeOrders?symbol=BTC_JPY"
    assert headers["API-SIGN"] == sign(
        VenueSecret(SECRET), "1700000000000", "GET", "/v1/activeOrders", ""
    )
    with pytest.raises(ValueError):
        client.get(f"https://{HOST}/private/v1/activeOrders", "/v1/activeOrders")
    for params in ({"symbol": "A&x=1"}, {"other": "1"}, {"symbol": ""}):
        with pytest.raises(ValueError):
            client.read("/v1/activeOrders", params)
    assert len(calls) == 1


# {
#   "責務": {"test_bad_header_value_is_not_shown": "ヘッダーの値の例外は、値を含まない失敗にする"},
#   "処理": ["値を含むValueErrorを起こす"],
#   "引数": {},
#   "戻り値": []
# }
def test_bad_header_value_is_not_shown():
    def transport(method, url, headers):
        raise ValueError(f"Invalid header value {headers['API-KEY']}")

    client = GmoFxClient(VenueSecret(KEY), VenueSecret(SECRET), transport, RateLimiter(0))
    with pytest.raises(BrokerError) as raised:
        client.read("/v1/account/assets")
    assert KEY not in str(raised.value) and raised.value.__suppress_context__


# {
#   "責務": {"test_complete_body_is_returned": "Content-Lengthと同じ長さの本文は、そのまま返す"},
#   "処理": ["本文と長さを揃えて1回送り、同じ本文が返ることを確かめる"],
#   "引数": {},
#   "戻り値": []
# }
def test_complete_body_is_returned():
    FakeConnection.reply = (200, b'{"status":0}', {"Content-Length": "12"})
    assert gmo_https.https_get("GET", f"https://{HOST}/private/v1/x", {}) == (200, b'{"status":0}')


# {
#   "責務": {"test_short_body_is_unknown_outcome": "Content-Lengthより短い本文は結果不明にする"},
#   "処理": ["長さが足りない本文を用意し、TimeoutErrorになり本文を返さないことを確かめる"],
#   "引数": {},
#   "戻り値": []
# }
def test_short_body_is_unknown_outcome():
    FakeConnection.reply = (200, b'{"status":0', {"Content-Length": "100"})
    with pytest.raises(TimeoutError):
        gmo_https.https_get("GET", f"https://{HOST}/private/v1/x", {})
    assert FakeConnection.made[0].closed


# {
#   "責務": {"test_incomplete_read_is_unknown_outcome": "読み取りが途中で切れた時も結果不明にする"},
#   "処理": ["IncompleteReadを起こし、TimeoutErrorになることを確かめる"],
#   "引数": {},
#   "戻り値": []
# }
def test_incomplete_read_is_unknown_outcome():
    FakeConnection.reply = (200, b"", {"Transfer-Encoding": "chunked"})
    FakeConnection.read_error = IncompleteRead(b"partial")
    with pytest.raises(TimeoutError):
        gmo_https.https_get("GET", f"https://{HOST}/private/v1/x", {})
    assert FakeConnection.made[0].closed


# {
#   "責務": {"test_oversized_body_is_unknown_outcome": "上限を超える本文は結果不明にする"},
#   "処理": ["上限を4バイトに縮め、5バイトの本文でTimeoutErrorになることを確かめる"],
#   "引数": {"monkeypatch": "上限の差し替え"},
#   "戻り値": []
# }
def test_oversized_body_is_unknown_outcome(monkeypatch):
    monkeypatch.setattr(gmo_https, "_MAX_BODY_BYTES", 4)
    FakeConnection.reply = (200, b"12345", {})
    with pytest.raises(TimeoutError):
        gmo_https.https_get("GET", f"https://{HOST}/private/v1/x", {})


# {
#   "責務": {"test_truncated_body_is_not_success": "切れた本文は成功にならず、BrokerTimeoutになる"},
#   "処理": ["偽の接続で短い本文を返し、GmoFxClientの読み取りがBrokerTimeoutになることを確かめる"],
#   "引数": {},
#   "戻り値": []
# }
def test_truncated_body_is_not_success():
    FakeConnection.reply = (200, b'{"status":0,"data":{', {"Content-Length": "300"})
    client = GmoFxClient(VenueSecret(KEY), VenueSecret(SECRET), gmo_https.https_get, RateLimiter(0))
    with pytest.raises(BrokerTimeout):
        client.read("/v1/account/assets")


# {
#   "責務": {"test_request_failure_closes_connection": "送信途中の時間切れを伝え、接続を閉じる"},
#   "処理": ["request で TimeoutError を起こし、そのまま伝わり、接続が閉じられることを確かめる"],
#   "引数": {},
#   "戻り値": []
# }
def test_request_failure_closes_connection():
    FakeConnection.request_error = TimeoutError("timed out")
    with pytest.raises(TimeoutError):
        gmo_https.https_get("GET", f"https://{HOST}/private/v1/x", {})
    assert FakeConnection.made[0].closed


# {
#   "責務": {"test_client_maps_request_timeout": "送信時間切れを値なしのBrokerTimeoutにする"},
#   "処理": ["GmoFxClientにhttps_getを渡し、request で時間切れを起こして結果を確かめる"],
#   "引数": {},
#   "戻り値": []
# }
def test_client_maps_request_timeout():
    FakeConnection.request_error = TimeoutError("timed out")
    client = GmoFxClient(
        VenueSecret(KEY), VenueSecret(SECRET), gmo_https.https_get, RateLimiter(0), lambda: 1
    )
    with pytest.raises(BrokerTimeout) as raised:
        client.get(f"https://{HOST}/private/test-only", "/test-only")
    assert KEY not in str(raised.value) and SECRET not in str(raised.value)
    assert FakeConnection.made[0].closed
