"""注文の往復時間の道具(scripts/ops/gmo_order_latency.py)の、署名・価格・安全の確認。"""

import hashlib
import hmac
import importlib.util
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "ops" / "gmo_order_latency.py"
spec = importlib.util.spec_from_file_location("gol", SCRIPT)
gol = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gol)


def test_sign_matches_documented_scheme():
    # 署名のパスは /v1 から(/private は含めない)。公式の形と gmo_fx の仕様に合わせる
    got = gol.sign("secret", "1700000000000", "POST", "/v1/order", '{"a":1}')
    want = hmac.new(b"secret", b'1700000000000POST/v1/order{"a":1}', hashlib.sha256).hexdigest()
    assert got == want


def test_sign_is_gmo_fx_sign():
    # 二重実装をやめ、接続部品(gmo_fx)の署名関数をそのまま使う
    from fx_trader.brokers import gmo_fx
    from fx_trader.status.credentials import VenueSecret

    got = gol.sign("secret", "1700000000000", "POST", "/v1/order", '{"a":1}')
    want = gmo_fx.sign(VenueSecret("secret"), "1700000000000", "POST", "/v1/order", '{"a":1}')
    assert got == want


class _FakeResp:
    # 偽の応答。ネットワークには接続しない
    def __init__(self, raw: bytes) -> None:
        self._raw = raw

    def read(self) -> bytes:
        return self._raw


class _FakeConn:
    # 偽の接続。送られた呼び出しを記録するだけで、外部へ接続しない
    def __init__(self, raw: bytes = b'{"status":0,"data":"1"}') -> None:
        self.calls: list[tuple] = []
        self._raw = raw

    def request(self, method, path, body=None, headers=None) -> None:
        self.calls.append((method, path, body, dict(headers or {})))

    def getresponse(self) -> _FakeResp:
        return _FakeResp(self._raw)


def test_private_posts_to_private_url_and_signs_api_path():
    # 送信先は /private + /v1 のパス、署名は /v1 のパスで作る
    conn = _FakeConn()
    res, _ms = gol.private(conn, "KEY", "secret", "/v1/order", {"a": 1})
    method, path, body, headers = conn.calls[0]
    assert method == "POST" and path == "/private/v1/order"
    assert headers["API-KEY"] == "KEY"
    assert headers["API-SIGN"] == gol.sign(
        "secret", headers["API-TIMESTAMP"], "POST", "/v1/order", body
    )
    assert res == {"status": 0, "data": "1"}


def test_private_rejects_private_prefixed_api_path():
    # /private の付いたパスを渡すと、通信の前に止める(二重の /private を防ぐ)
    conn = _FakeConn()
    try:
        gol.private(conn, "KEY", "secret", "/private/v1/order", {})
    except ValueError:
        assert conn.calls == []
        return
    raise AssertionError("ValueErrorが出るはず")


def test_safe_price_is_half_the_bid_and_on_tick():
    assert gol.safe_price("100.123", "0.001") == "50.061"
    assert gol.safe_price("350", "1") == "175"


def test_safe_price_rejects_nonpositive():
    for bid, tick in (("0", "1"), ("10", "0")):
        try:
            gol.safe_price(bid, tick)
        except ValueError:
            continue
        raise AssertionError("例外が出るはず")


def test_summarize():
    s = gol.summarize([100.0, 200.0, 300.0, 400.0, 500.0])
    assert s["n"] == 5 and s["中央ms"] == 300.0 and s["最大ms"] == 500.0
    assert gol.summarize([]) == {"n": 0}


def test_execute_guard_comes_before_key_lookup():
    # --execute が無い経路は、鍵の読込と署名・注文の呼び出しより前で終わる
    src = SCRIPT.read_text(encoding="utf-8")
    guard = src.index("if not args.execute:")
    assert guard < src.index('os.environ.get("GMO_API_KEY")')
    assert guard < src.index('"/v1/order"')


# {
#   "責務": {"test_bad_arguments": "範囲外の回数・数量・銘柄なら通信前に終了する"},
#   "処理": ["範囲外の引数でmainを呼ぶ", "SystemExitになることを確かめる"],
#   "引数": ["monkeypatch"],
#   "戻り値": []
# }
def test_bad_arguments_exit_before_any_network(monkeypatch):
    import sys

    import pytest

    mod = gol
    for argv in (
        ["x", "-n", "0"],
        ["x", "-n", "51"],
        ["x", "--size", "0"],
        ["x", "--symbol", "BTC_JPY"],
    ):
        monkeypatch.setattr(sys, "argv", argv)
        with pytest.raises(SystemExit):
            mod.main()
