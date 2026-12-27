"""check-key の試験。偽の保存先と偽の値だけを使い、実際の資格情報と通信には触れない。"""

import logging
import socket
import urllib.request
from pathlib import Path

import pytest

from fx_trader import cli
from fx_trader.brokers import check_key
from fx_trader.brokers.errors import SpecUnconfirmed
from fx_trader.brokers.gmo_fx import GmoFxBroker, GmoFxClient
from fx_trader.status.credentials import CredentialStoreError, target_name

KEY = "SENTINEL-KEY-7f3a"
SECRET = "SENTINEL-SECRET-9c1b"
ROOT = Path(__file__).resolve().parents[2]


# {
#   "責務": {"FakeStore": "決めた値を持つ偽の保存先。読み出しの失敗も作れる"},
#   "フィールド": {"values": "対象の名前から値", "error": "起こす例外"}
# }
class FakeStore:
    # {
    #   "責務": {"__init__": "値と例外を持つ"},
    #   "処理": ["値を覚える"],
    #   "引数": {"key": "APIキー", "secret": "秘密鍵", "error": "読み出しで起こす例外"},
    #   "戻り値": []
    # }
    def __init__(self, key=KEY, secret=SECRET, error=None):
        pairs = {"api_key": key, "api_secret": secret}
        self.values = {target_name("gmo", f): v for f, v in pairs.items() if v is not None}
        self.error = error

    # {
    #   "責務": {"exists": "有無を返す"},
    #   "処理": ["辞書を調べる"],
    #   "引数": {"target": "対象の名前"},
    #   "戻り値": {"present": "あればTrue"}
    # }
    def exists(self, target):
        return target in self.values

    # {
    #   "責務": {"read": "値を返すか、決めた例外を起こす"},
    #   "処理": ["例外の指定があれば起こす。空はNone"],
    #   "引数": {"target": "対象の名前"},
    #   "戻り値": {"value": "値かNone"}
    # }
    def read(self, target):
        if self.error is not None:
            raise self.error
        return self.values.get(target) or None


# {
#   "責務": {"_no_side_effects": "通信と注文の操作が呼ばれたら試験を失敗にする"},
#   "処理": ["ソケット、urlopen、GET、注文の4操作を差し替える"],
#   "引数": {"monkeypatch": "差し替えの道具"},
#   "戻り値": []
# }
@pytest.fixture(autouse=True)
def _no_side_effects(monkeypatch):
    # {
    #   "責務": {"forbidden": "呼ばれたら失敗にする"},
    #   "処理": ["失敗にする"],
    #   "引数": {"args": "無視", "kwargs": "無視"},
    #   "戻り値": []
    # }
    def forbidden(*args, **kwargs):
        pytest.fail("呼んではいけない操作です")

    monkeypatch.setattr(socket.socket, "connect", forbidden)
    monkeypatch.setattr(urllib.request, "urlopen", forbidden)
    monkeypatch.setattr(GmoFxClient, "get", forbidden)
    for name in ("place_order", "place_stop", "close_position", "cancel_order"):
        monkeypatch.setattr(GmoFxBroker, name, forbidden)
    # 本物の資格情報マネージャーを開かせない
    monkeypatch.setattr(check_key, "open_store", forbidden)


# {
#   "責務": {"_assert_no_secret": "出力とログに値がないことを調べる"},
#   "処理": ["出力とログの全体を調べる"],
#   "引数": {"text": "出力とログ"},
#   "戻り値": []
# }
def _assert_no_secret(text):
    assert "SENTINEL" not in text


# {
#   "責務": {"test_cli_shows_unconfirmed": "コマンドは3項目を未確認と表示し、成功にしない"},
#   "処理": ["偽の保存先でコマンドを実行する"],
#   "引数": {"monkeypatch": "差し替え", "capsys": "出力", "caplog": "ログ"},
#   "戻り値": []
# }
def test_cli_shows_unconfirmed(monkeypatch, capsys, caplog):
    caplog.set_level(logging.DEBUG)
    monkeypatch.setattr(check_key, "open_store", FakeStore)
    code = cli.main(["--config", str(ROOT / "config" / "default.toml"), "check-key"])
    out, err = capsys.readouterr()
    assert code == check_key.EXIT_UNCONFIRMED
    for name in ("残高", "建玉", "注文一覧"):
        assert f"{name}: 未確認(" in out
    assert "通信はしていません" in out
    _assert_no_secret(out + err + caplog.text)


# {
#   "責務": {"test_missing_or_unreadable": "足りないキーと読めない保存先は、値を出さず1で終える"},
#   "処理": ["偽の保存先を変えて実行する"],
#   "引数": {"store": "偽の保存先", "word": "出るはずの言葉", "capsys": "出力", "caplog": "ログ"},
#   "戻り値": []
# }
@pytest.mark.parametrize(
    ("store", "word"),
    [
        (FakeStore(key=None, secret=None), "APIキー、APIシークレット"),
        (FakeStore(secret=None), "APIシークレット"),
        (FakeStore(secret=""), "空です"),
        (FakeStore(error=CredentialStoreError(f"壊れた {SECRET}")), "読めません"),
    ],
)
def test_missing_or_unreadable(store, word, capsys, caplog):
    caplog.set_level(logging.DEBUG)
    assert check_key.check_key(store) == check_key.EXIT_NO_KEY
    out, err = capsys.readouterr()
    assert word in out
    _assert_no_secret(out + err + caplog.text)


# {
#   "責務": {"test_closed_transport": "通信の関数は常に断り、例外の文に値を入れない"},
#   "処理": ["偽のヘッダーで呼ぶ"],
#   "引数": {},
#   "戻り値": []
# }
def test_closed_transport():
    with pytest.raises(SpecUnconfirmed) as caught:
        check_key._closed_transport("GET", "https://example.invalid", {"API-KEY": KEY})
    _assert_no_secret(str(caught.value))


# {
#   "責務": {"test_source_has_no_write_path": "原文に注文の操作と通信の部品がないことを固定する"},
#   "処理": ["原文を読んで調べる"],
#   "引数": {},
#   "戻り値": []
# }
def test_source_has_no_write_path():
    source = Path(check_key.__file__).read_text(encoding="utf-8")
    for word in ("POST", "place_order", "place_stop", "close_position", "cancel_order"):
        assert word not in source
    for word in ("urllib", "http.client", "socket", "requests"):
        assert f"import {word}" not in source and f"from {word}" not in source
