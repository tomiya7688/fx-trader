"""check-key の試験。偽の保存先、偽の値、偽の通信だけを使う。実際の資格情報と通信には触れない。"""

import json
import logging
import socket
import urllib.request
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import pytest

from fx_trader import cli
from fx_trader.brokers import check_key, gmo_fx
from fx_trader.brokers.gmo_fx import GmoFxBroker
from fx_trader.http import RateLimiter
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
#   "責務": {"_row": "偽の応答の1件を作る。値は全て偽"},
#   "処理": ["整数の項目は数値、他は文字列にする"],
#   "引数": {"names": "項目名の空白区切り"},
#   "戻り値": {"row": "1件"}
# }
def _row(names):
    ints = {"positionId", "orderId", "rootOrderId"}
    texts = {"symbol": "X_JPY", "side": "BUY", "timestamp": "2019-03-19T02:15:06.055Z"}
    return {n: 1 if n in ints else texts.get(n, "12") for n in names.split()}


FX_ASSET = _row(
    "equity availableAmount balance estimatedTradeFee margin marginRatio positionLossGain "
    "totalSwap transferableAmount"
)
FX_POSITION = _row("positionId symbol side size orderedSize price lossGain totalSwap timestamp")
FX_ORDER = _row(
    "rootOrderId orderId symbol side orderType executionType settleType size price status "
    "expiry timestamp"
)
MARGIN = _row(
    "actualProfitLoss availableAmount availableAmountForSpot cryptoShortfallStatus margin "
    "marginCallStatus marginRatio profitLoss transferableAmount"
)
# 日本円の行は withdrawable がない(公式の応答例と同じ)
ASSET = _row("amount available conversionRate symbol")
POSITION = _row(
    "positionId symbol side size orderdSize price lossGain leverage losscutPrice timestamp"
)
ORDER = _row(
    "rootOrderId orderId symbol side orderType executionType settleType size executedSize "
    "price losscutPrice status timeInForce timestamp"
)
FX = "forex-api.coin.z.com"
CRYPTO = "api.coin.z.com"
ANSWERS = {
    (FX, "/private/v1/account/assets"): [FX_ASSET],
    (FX, "/private/v1/openPositions"): {"list": [FX_POSITION]},
    (FX, "/private/v1/activeOrders"): {"list": [FX_ORDER]},
    (CRYPTO, "/private/v1/account/margin"): MARGIN,
    (CRYPTO, "/private/v1/account/assets"): [ASSET],
    (CRYPTO, "/private/v1/openPositions"): {"pagination": {}, "list": [POSITION]},
    (CRYPTO, "/private/v1/activeOrders"): {"pagination": {}, "list": [ORDER]},
}
SYMBOLS = ("BTC", "BTC_JPY")


# {
#   "責務": {"FakeGet": "宛先ごとの偽の応答を返し、呼び出しを覚える偽の通信"},
#   "フィールド": {"answers": "(ホスト, パス)からdata", "error": "起こす例外", "calls": "呼び出し"}
# }
class FakeGet:
    # {
    #   "責務": {"__init__": "応答を決める"},
    #   "処理": ["値を覚える"],
    #   "引数": {"answers": "応答の表", "error": "起こす例外"},
    #   "戻り値": []
    # }
    def __init__(self, answers=ANSWERS, error=None):
        self.answers = answers
        self.error = error
        self.calls = []

    # {
    #   "責務": {"__call__": "呼び出しを覚えて応答を返す"},
    #   "処理": ["指定があれば例外を起こす"],
    #   "引数": {"method": "メソッド", "url": "呼び出し先", "headers": "ヘッダー"},
    #   "戻り値": {"response": "(HTTPの状態, 本文)"}
    # }
    def __call__(self, method, url, headers):
        self.calls.append((method, url, dict(headers)))
        if self.error is not None:
            raise self.error
        parts = urlsplit(url)
        data = self.answers[(parts.netloc, parts.path)]
        return 200, json.dumps({"status": 0, "data": data}).encode()


# {
#   "責務": {"_no_side_effects": "実通信と注文の操作が呼ばれたら試験を失敗にする"},
#   "処理": ["ソケット、urlopen、注文の4操作、本物の保存先と通信を差し替え、制限の待ちをなくす"],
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
    for name in ("place_order", "place_stop", "close_position", "cancel_order"):
        monkeypatch.setattr(GmoFxBroker, name, forbidden)
    # 本物の資格情報マネージャーと通信を使わせない
    monkeypatch.setattr(check_key, "open_store", forbidden)
    monkeypatch.setattr(check_key, "transport", forbidden)
    for name in ("_ACCOUNT_GET_LIMITER", "_CRYPTO_GET_LIMITER"):
        monkeypatch.setattr(gmo_fx, name, RateLimiter(0))


# {
#   "責務": {"_assert_no_secret": "出力とログに値と署名がないことを調べる"},
#   "処理": ["値と、送った署名が含まれないことを調べる"],
#   "引数": {"text": "出力とログ", "fake": "偽の通信"},
#   "戻り値": []
# }
def _assert_no_secret(text, fake=None):
    assert "SENTINEL" not in text
    for _, _, headers in fake.calls if fake else ():
        assert headers["API-SIGN"] not in text


# {
#   "責務": {"_run": "偽の通信で確認を実行し、終了コードと出力を返す"},
#   "処理": ["通信を差し替えて実行し、秘密が出ないことを確かめる"],
#   "引数": {"monkeypatch": "差し替え", "capsys": "出力", "caplog": "ログ", "fake": "偽の通信"},
#   "戻り値": {"result": "(終了コード, 出力)"}
# }
def _run(monkeypatch, capsys, caplog, fake):
    caplog.set_level(logging.DEBUG)
    monkeypatch.setattr(check_key, "transport", fake)
    code = check_key.check_key(FakeStore(), SYMBOLS)
    out, err = capsys.readouterr()
    _assert_no_secret(out + err + caplog.text, fake)
    return code, out


# {
#   "責務": {"test_reads_both_accounts": "2つの宛先へGETだけを送り、日本語で表示して0で終える"},
#   "処理": ["呼び出しの宛先、メソッド、クエリと、表示を確かめる"],
#   "引数": {"monkeypatch": "差し替え", "capsys": "出力", "caplog": "ログ"},
#   "戻り値": []
# }
def test_reads_both_accounts(monkeypatch, capsys, caplog):
    fake = FakeGet()
    code, out = _run(monkeypatch, capsys, caplog, fake)
    assert code == 0, out
    assert {m for m, _, _ in fake.calls} == {"GET"}
    assert {urlsplit(u).netloc for _, u, _ in fake.calls} == {FX, CRYPTO}
    queried = {
        (urlsplit(u).path.rsplit("/", 1)[-1], parse_qs(urlsplit(u).query)["symbol"][0])
        for _, u, _ in fake.calls
        if urlsplit(u).query
    }
    # 建玉はレバレッジ取引の銘柄(_JPY)だけ、注文は全銘柄を照会する
    assert queried == {
        ("openPositions", "BTC_JPY"),
        ("activeOrders", "BTC"),
        ("activeOrders", "BTC_JPY"),
    }
    for word in ("残高", "建玉", "注文一覧", "資産余力", "資産残高", "純資産"):
        assert word in out
    assert "読めない" not in out
    assert "応答にない" in out
    assert "注文、取消、決済は送りません" in out


# {
#   "責務": {"test_cli_passes_symbols": "コマンドは設定の銘柄を使って照会する"},
#   "処理": ["偽の保存先と偽の通信でコマンドを実行する"],
#   "引数": {"monkeypatch": "差し替え", "capsys": "出力"},
#   "戻り値": []
# }
def test_cli_passes_symbols(monkeypatch, capsys):
    fake = FakeGet()
    monkeypatch.setattr(check_key, "open_store", FakeStore)
    monkeypatch.setattr(check_key, "transport", fake)
    code = cli.main(["--config", str(ROOT / "config" / "default.toml"), "check-key"])
    out, err = capsys.readouterr()
    assert code == 0, out
    assert any("symbol=ETH_JPY" in u for _, u, _ in fake.calls)
    _assert_no_secret(out + err, fake)


# {
#   "責務": {"test_unreadable_values": "欠落、型違い、数でない値、一覧の欠けは「読めない」にする"},
#   "処理": ["1か所だけ壊した応答で実行し、3で終えることと表示を確かめる"],
#   "引数": {"key": "壊す宛先", "data": "壊れた応答", "word": "出るはずの言葉"},
#   "戻り値": []
# }
@pytest.mark.parametrize(
    ("key", "data", "word"),
    [
        ((FX, "/private/v1/account/assets"), [], "読めない"),
        ((FX, "/private/v1/account/assets"), [FX_ASSET, FX_ASSET], "読めない"),
        ((FX, "/private/v1/account/assets"), [{**FX_ASSET, "equity": 100}], "純資産額: 読めない"),
        ((FX, "/private/v1/account/assets"), [{**FX_ASSET, "equity": "NaN"}], "純資産額: 読めない"),
        ((FX, "/private/v1/openPositions"), {}, "0件とは断定しません"),
        ((FX, "/private/v1/openPositions"), {"list": {}}, "読めない"),
        ((FX, "/private/v1/openPositions"), {"list": [1]}, "読めない"),
        (
            (FX, "/private/v1/openPositions"),
            {"list": [{**FX_POSITION, "positionId": True}]},
            "建玉ID 読めない",
        ),
        ((CRYPTO, "/private/v1/account/margin"), [MARGIN], "読めない"),
        ((CRYPTO, "/private/v1/account/assets"), {}, "読めない"),
        (
            (CRYPTO, "/private/v1/account/assets"),
            [{k: v for k, v in ASSET.items() if k != "available"}],
            "利用可能 読めない",
        ),
        (
            (CRYPTO, "/private/v1/activeOrders"),
            {"list": [{**ORDER, "status": "x\ny"}]},
            "状態 読めない",
        ),
        ((CRYPTO, "/private/v1/openPositions"), {}, "0件とは断定しません"),
    ],
)
def test_unreadable_values(key, data, word, monkeypatch, capsys, caplog):
    code, out = _run(monkeypatch, capsys, caplog, FakeGet({**ANSWERS, key: data}))
    assert code == check_key.EXIT_UNREADABLE
    assert word in out, out


# {
#   "責務": {"test_empty_lists_and_full_page": "空の一覧は0件、100件ちょうどは続きの可能性を示す"},
#   "処理": ["応答を差し替えて表示を確かめる"],
#   "引数": {"monkeypatch": "差し替え", "capsys": "出力", "caplog": "ログ"},
#   "戻り値": []
# }
def test_empty_lists_and_full_page(monkeypatch, capsys, caplog):
    answers = {
        **ANSWERS,
        (FX, "/private/v1/openPositions"): {"list": []},
        (FX, "/private/v1/activeOrders"): {"list": [FX_ORDER] * 100},
    }
    code, out = _run(monkeypatch, capsys, caplog, FakeGet(answers))
    assert code == 0
    assert "建玉: 0件" in out
    assert "100件以上の可能性" in out


# {
#   "責務": {"test_errors_are_unreadable": "通信の失敗は値を出さず読めないにし、続けて叩かない"},
#   "処理": ["秘密を含む例外を起こし、暗号資産の銘柄の照会が3回で止まることを確かめる"],
#   "引数": {"error": "起こす例外"},
#   "戻り値": []
# }
@pytest.mark.parametrize(
    "error", [ConnectionError(SECRET), TimeoutError(SECRET), ValueError(f"bad header {KEY}")]
)
def test_errors_are_unreadable(error, monkeypatch, capsys, caplog):
    caplog.set_level(logging.DEBUG)
    fake = FakeGet(error=error)
    monkeypatch.setattr(check_key, "transport", fake)
    symbols = ("A_JPY", "B_JPY", "C_JPY", "D_JPY", "E_JPY")
    assert check_key.check_key(FakeStore(), symbols) == check_key.EXIT_UNREADABLE
    out, err = capsys.readouterr()
    _assert_no_secret(out + err + caplog.text, fake)
    assert "残高: 読めない" in out
    # FXの3回、余力と資産の2回、建玉と注文は各3銘柄で打ち切り
    assert len(fake.calls) == 11
    assert "照会していない銘柄: D_JPY、E_JPY" in out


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
    assert check_key.check_key(store, SYMBOLS) == check_key.EXIT_NO_KEY
    out, err = capsys.readouterr()
    assert word in out
    _assert_no_secret(out + err + caplog.text)


# {
#   "責務": {"test_source_has_no_write_path": "原文に注文の操作と通信の部品がないことを固定する"},
#   "処理": ["確認と読み取りと通信の部品の原文を調べる"],
#   "引数": {},
#   "戻り値": []
# }
def test_source_has_no_write_path():
    folder = Path(check_key.__file__).parent
    for file in ("check_key.py", "gmo_reads.py", "gmo_https.py", "gmo_fx.py"):
        source = (folder / file).read_text(encoding="utf-8")
        for word in ('"POST"', '"PUT"', '"DELETE"', "import urllib.request", "import requests"):
            assert word not in source, (file, word)
        if file != "gmo_fx.py":
            for word in ("place_order", "place_stop", "close_position", "cancel_order"):
                assert word not in source, (file, word)
