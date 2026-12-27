"""実通信の関数と、接続の宛先の固定の試験。偽の接続だけを使う。"""

import inspect

import pytest

from fx_trader.brokers import gmo_https
from fx_trader.brokers.gmo_fx import CRYPTO_HOST, HOST, GmoCryptoClient, GmoFxClient, sign
from fx_trader.http import RateLimiter
from fx_trader.status.credentials import VenueSecret
from fx_trader.trading.broker import BrokerError

KEY = "fake-key-0001"
SECRET = "fake-secret-0002"


# {
#   "責務": {"FakeConnection": "呼び出しを覚える偽のHTTPS接続。必ず転送の応答を返す"},
#   "フィールド": {"made": "作った接続", "sent": "送った内容", "closed": "閉じたか"}
# }
class FakeConnection:
    made: list = []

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
    #   "処理": ["記録する"],
    #   "引数": {"method": "メソッド", "target": "パスとクエリ", "headers": "ヘッダー"},
    #   "戻り値": []
    # }
    def request(self, method, target, headers):
        self.sent.append((method, target, headers))

    # {
    #   "責務": {"getresponse": "別の宛先への転送の応答を返す"},
    #   "処理": ["自分を返す"],
    #   "引数": {},
    #   "戻り値": {"response": "応答"}
    # }
    def getresponse(self):
        self.status = 302
        return self

    # {
    #   "責務": {"read": "本文を返す"},
    #   "処理": ["固定の本文を返す"],
    #   "引数": {"size": "上限"},
    #   "戻り値": {"body": "本文"}
    # }
    def read(self, size):
        return b"moved"

    # {
    #   "責務": {"close": "閉じたことを覚える"},
    #   "処理": ["印を付ける"],
    #   "引数": {},
    #   "戻り値": []
    # }
    def close(self):
        self.closed = True


# {
#   "責務": {"_fake": "接続を偽物にする"},
#   "処理": ["差し替えて記録を空にする"],
#   "引数": {"monkeypatch": "差し替え"},
#   "戻り値": []
# }
@pytest.fixture(autouse=True)
def _fake(monkeypatch):
    FakeConnection.made = []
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
