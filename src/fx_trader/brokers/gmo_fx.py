# {
#   "責務": {"gmo_fx": "GMOコイン外国為替FXの署名、読み取りのGET、応答の解析、呼び出し口"},
#   "補足": [
#     "仕様の根拠と未確認の項目は docs/features/gmo-fx-adapter.md です",
#     "このモジュールは実際の通信の関数とPOSTを持ちません。実注文を有効にする経路はありません"
#   ]
# }
import hashlib
import hmac
import json
import re
import time
from collections.abc import Callable, Mapping
from decimal import Decimal
from http.client import HTTPException
from typing import NoReturn
from urllib.error import URLError
from urllib.parse import urlsplit

from fx_trader.brokers.errors import BrokerMaintenance, SpecUnconfirmed
from fx_trader.http import RateLimiter
from fx_trader.status.credentials import CredentialReader, VenueSecret, read_venue_secret
from fx_trader.trading.broker import BrokerError, BrokerTimeout
from fx_trader.trading.records import (
    Balance,
    CloseRequest,
    Fill,
    Order,
    OrderRequest,
    Position,
    StopRequest,
)

# 公開APIで使っているホスト。キーを他の宛先へ送らないために固定する
HOST = "forex-api.coin.z.com"
# 資格情報の業者の名前。FXと暗号資産で同じキーが使えるかは未確認
CREDENTIAL_VENUE = "gmo"
# 同一アカウントの制限(公式の検索抜粋): GETは1秒6回、POSTは1秒1回
GET_MIN_INTERVAL_S = 1 / 6
POST_MIN_INTERVAL_S = 1.0
_MAINTENANCE_CODES = frozenset({"ERR-5201", "ERR-5202"})
# 例外の文に入れてよい業者の番号の形(英字2〜6字、任意の-、数字1〜6桁)。合わない番号は文に入れない
_SHOWN_CODE_FORM = re.compile(r"[A-Za-z]{2,6}-?\d{1,6}")
# 制限はアカウント単位なので、同じプロセスの接続は1つの制限器を共有する
_ACCOUNT_GET_LIMITER = RateLimiter(GET_MIN_INTERVAL_S)

# 通信の関数。メソッド、URL、ヘッダーを受け、(HTTPの状態, 本文)を返す。再試行しないこと
type Transport = Callable[[str, str, Mapping[str, str]], tuple[int, bytes]]


# {
#   "責務": {"sign": "タイムスタンプ+メソッド+パス+本文のHMAC-SHA256を16進で返す"},
#   "処理": ["4つをつないで署名する"],
#   "引数": {
#     "secret": "秘密鍵", "timestamp": "ミリ秒の文字列", "method": "GETかPOST",
#     "path": "署名に使うパス", "body": "本文。GETは空"
#   },
#   "戻り値": {"signature": "16進の署名"},
#   "補足": ["連結の形は暗号資産の公式サンプルの抜粋です。FXの細部は未確認です"]
# }
def sign(secret: VenueSecret, timestamp: str, method: str, path: str, body: str) -> str:
    text = timestamp + method + path + body
    return hmac.new(secret.reveal().encode(), text.encode(), hashlib.sha256).hexdigest()


# {
#   "責務": {"_shown_codes": "例外の文に入れてよい番号だけを並べる"},
#   "処理": ["短い形に合う番号はそのまま、合わない番号は「省略」にする"],
#   "引数": {"codes": "応答の番号の一覧"},
#   "戻り値": {"text": "文に入れる番号。番号がなければ「なし」"}
# }
def _shown_codes(codes: list[str]) -> str:
    shown = [code if _SHOWN_CODE_FORM.fullmatch(code) else "省略" for code in codes]
    return ", ".join(shown) if shown else "なし"


# {
#   "責務": {"parse_response": "応答の外枠を調べて、dataを返す"},
#   "処理": [
#     "JSONとして読み、小数はDecimalにする",
#     "メンテナンスの番号を先に調べる",
#     "HTTPが200でstatusが0でdataがある時だけ成功にする"
#   ],
#   "引数": {"http_status": "HTTPの状態", "body": "本文"},
#   "戻り値": {"data": "dataの値"},
#   "エラー": {
#     "BrokerMaintenance": "メンテナンス中",
#     "BrokerError": "失敗の応答か壊れた応答。文には状態と、短い形の番号だけを入れる"
#   }
# }
def parse_response(http_status: int, body: bytes) -> object:
    try:
        payload = json.loads(body, parse_float=Decimal)
    except ValueError, RecursionError:
        # 深すぎる入れ子は再帰の上限で止まるので、壊れた応答と同じに扱う
        raise BrokerError(f"応答がJSONではありません(HTTP {http_status})") from None
    if not isinstance(payload, dict):
        raise BrokerError(f"応答の形が違います(HTTP {http_status})")
    messages = payload.get("messages")
    codes = [
        str(item.get("message_code"))
        for item in (messages if isinstance(messages, list) else [])
        if isinstance(item, dict)
    ]
    if _MAINTENANCE_CODES.intersection(codes):
        raise BrokerMaintenance("GMOコインがメンテナンス中です")
    status = payload.get("status")
    # FalseはPythonでは0と等しいので、型も調べる
    if http_status != 200 or type(status) is not int or status != 0 or "data" not in payload:
        raise BrokerError(f"失敗の応答です(HTTP {http_status}、番号 {_shown_codes(codes)})")
    return payload["data"]


# {
#   "責務": {"GmoFxClient": "署名を付けた読み取りのGETを、制限を守って1回だけ送る"},
#   "フィールド": {
#     "_key": "APIキー", "_secret": "秘密鍵", "_transport": "通信の関数",
#     "_limiter": "GETの制限器", "_clock_ms": "ミリ秒の時計"
#   },
#   "補足": ["URLと署名のパスは呼び出し側が渡します。私設APIのパスは未確認のため持ちません"]
# }
class GmoFxClient:
    # {
    #   "責務": {"__init__": "キー、通信の関数、制限器、時計を持つ"},
    #   "処理": ["値を保持する"],
    #   "引数": {
    #     "api_key": "APIキー", "api_secret": "秘密鍵", "transport": "通信の関数",
    #     "limiter": "制限器。省略はアカウント共有のもの", "clock_ms": "時計"
    #   },
    #   "戻り値": []
    # }
    def __init__(
        self,
        api_key: VenueSecret,
        api_secret: VenueSecret,
        transport: Transport,
        limiter: RateLimiter | None = None,
        clock_ms: Callable[[], int] = lambda: time.time_ns() // 1_000_000,
    ) -> None:
        self._key = api_key
        self._secret = api_secret
        self._transport = transport
        self._limiter = limiter if limiter is not None else _ACCOUNT_GET_LIMITER
        self._clock_ms = clock_ms

    # {
    #   "責務": {"get": "署名付きのGETを送り、dataを返す"},
    #   "処理": [
    #     "宛先とパスを調べる", "間隔を待ってから時刻を取り、署名する", "1回だけ送り、外枠を調べる"
    #   ],
    #   "引数": {"url": "呼び出し先", "sign_path": "署名に使うパス。URLのパスの末尾"},
    #   "戻り値": {"data": "応答のdata"},
    #   "エラー": {
    #     "ValueError": "許さない宛先かクエリ付き。通信しない",
    #     "BrokerTimeout": "時間切れ", "BrokerError": "通信の失敗か失敗の応答"
    #   }
    # }
    def get(self, url: str, sign_path: str) -> object:
        parts = urlsplit(url)
        if parts.scheme != "https" or parts.netloc != HOST:
            raise ValueError(f"許可していない宛先です: {parts.scheme}://{parts.netloc}")
        if "?" in url or "?" in sign_path:
            raise ValueError("クエリの署名の仕様が未確認のため、クエリは使えません")
        if not sign_path.startswith("/") or not parts.path.endswith(sign_path):
            raise ValueError("署名のパスがURLと一致しません")
        self._limiter.wait()
        timestamp = str(self._clock_ms())
        headers = {
            "API-KEY": self._key.reveal(),
            "API-TIMESTAMP": timestamp,
            "API-SIGN": sign(self._secret, timestamp, "GET", sign_path, ""),
        }
        # 通信の例外の文にはヘッダーが含まれ得るので、種類の名前だけを残す
        try:
            http_status, body = self._transport("GET", url, headers)
        except TimeoutError:
            raise BrokerTimeout("GMOコインの応答がありません") from None
        except URLError as error:
            # urllibはタイムアウトをURLErrorの理由に包むので、時間切れとして扱う
            if isinstance(error.reason, TimeoutError):
                raise BrokerTimeout("GMOコインの応答がありません") from None
            raise BrokerError(f"通信に失敗しました: {type(error).__name__}") from None
        except (OSError, HTTPException) as error:
            raise BrokerError(f"通信に失敗しました: {type(error).__name__}") from None
        return parse_response(http_status, body)


# {
#   "責務": {"load_client": "保存したキーから接続を作る"},
#   "処理": ["キーと秘密鍵を読む。片方でもなければ作らない"],
#   "引数": {"reader": "資格情報の保存先", "transport": "通信の関数"},
#   "戻り値": {"client": "接続。キーがそろわなければNone"},
#   "エラー": {"CredentialStoreError": "保存先を読めない"}
# }
def load_client(reader: CredentialReader, transport: Transport) -> GmoFxClient | None:
    key = read_venue_secret(reader, CREDENTIAL_VENUE, "api_key")
    secret = read_venue_secret(reader, CREDENTIAL_VENUE, "api_secret")
    if key is None or secret is None:
        return None
    return GmoFxClient(key, secret, transport)


# {
#   "責務": {"_unconfirmed": "未確認の操作を止める"},
#   "処理": ["操作と未確認の項目を入れた例外を起こす"],
#   "引数": {"operation": "操作の名前", "missing": "未確認の項目"},
#   "戻り値": [],
#   "エラー": {"SpecUnconfirmed": "常に出す"}
# }
def _unconfirmed(operation: str, missing: str) -> NoReturn:
    raise SpecUnconfirmed(f"GMOコインFXの{operation}は仕様が未確認です: {missing}")


# {
#   "責務": {"GmoFxBroker": "Brokerの形をしたGMOコインFXの接続。今はどの操作も止める"},
#   "フィールド": {
#     "name": "gmo_fx", "virtual": "False", "client": "仕様の確認後に読み取りで使う接続"
#   },
#   "補足": ["注文は常に送りません。Traderは例外を受け止めないので、実装までは渡しません"]
# }
class GmoFxBroker:
    name = "gmo_fx"
    virtual = False

    # {
    #   "責務": {"__init__": "接続を持つ"},
    #   "処理": ["接続を保持する"],
    #   "引数": {"client": "読み取りの接続"},
    #   "戻り値": []
    # }
    def __init__(self, client: GmoFxClient) -> None:
        self.client = client

    # {
    #   "責務": {"place_order": "建ては送らずに止める"},
    #   "引数": {"request": "注文の依頼"},
    #   "戻り値": [],
    #   "エラー": {"SpecUnconfirmed": "常に出す"}
    # }
    def place_order(self, request: OrderRequest) -> Order:
        _unconfirmed("建ての注文", "注文の種類、本文の項目、客側の注文番号")

    # {
    #   "責務": {"place_stop": "逆指値は送らずに止める"},
    #   "引数": {"request": "逆指値の依頼"},
    #   "戻り値": [],
    #   "エラー": {"SpecUnconfirmed": "常に出す"}
    # }
    def place_stop(self, request: StopRequest) -> Order:
        _unconfirmed("逆指値", "注文の種類、有効期限、同時指定")

    # {
    #   "責務": {"close_position": "決済は送らずに止める"},
    #   "引数": {"request": "決済の依頼"},
    #   "戻り値": [],
    #   "エラー": {"SpecUnconfirmed": "常に出す"}
    # }
    def close_position(self, request: CloseRequest) -> Order:
        _unconfirmed("決済", "必須の項目と応答")

    # {
    #   "責務": {"cancel_order": "取消は送らずに止める"},
    #   "引数": {"client_id": "注文の番号", "ts_ms": "依頼の時刻"},
    #   "戻り値": [],
    #   "エラー": {"SpecUnconfirmed": "常に出す"}
    # }
    def cancel_order(self, client_id: str, ts_ms: int) -> Order:
        _unconfirmed("取消", "パスと本文の項目")

    # {
    #   "責務": {"list_orders": "注文の照会を止める"},
    #   "戻り値": [],
    #   "エラー": {"SpecUnconfirmed": "常に出す"}
    # }
    def list_orders(self) -> tuple[Order, ...]:
        _unconfirmed("注文の照会", "パス、署名の対象、ページ送り、応答の項目")

    # {
    #   "責務": {"list_fills": "約定の照会を止める"},
    #   "戻り値": [],
    #   "エラー": {"SpecUnconfirmed": "常に出す"}
    # }
    def list_fills(self) -> tuple[Fill, ...]:
        _unconfirmed("約定の照会", "パス、署名の対象、ページ送り、応答の項目")

    # {
    #   "責務": {"list_positions": "建玉の照会を止める"},
    #   "戻り値": [],
    #   "エラー": {"SpecUnconfirmed": "常に出す"}
    # }
    def list_positions(self) -> tuple[Position, ...]:
        _unconfirmed("建玉の照会", "パス、署名の対象、ページ送り、応答の項目")

    # {
    #   "責務": {"get_balance": "残高の照会を止める"},
    #   "戻り値": [],
    #   "エラー": {"SpecUnconfirmed": "常に出す"}
    # }
    def get_balance(self) -> Balance:
        _unconfirmed("残高の照会", "パスと応答の項目")
