# {
#   "責務": {"gmo": "GMOコインの公開API(FXと暗号資産)を取得し、気配と足にする"}
# }
import json
from collections.abc import Callable, Sequence
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal

from fx_trader.http import Getter
from fx_trader.models import Bar, Market, Quote
from fx_trader.sources import (
    SourceError,
    SourceMaintenance,
    SourceRejected,
    decimal_value,
    parse_utc,
)

FX_SOURCE = "gmo_fx"
CRYPTO_SOURCE = "gmo_crypto"
FX_BASE = "https://forex-api.coin.z.com/public"
CRYPTO_BASE = "https://api.coin.z.com/public"
FX_WS_URL = "wss://forex-api.coin.z.com/ws/public/v1"
# 1分足を取得できる最初の日
FX_FIRST_DATE = date(2023, 10, 28)
CRYPTO_FIRST_DATE = date(2021, 4, 15)
# 定期メンテナンス中の応答のメッセージ番号
_MAINTENANCE_CODE = "ERR-5201"


# {
#   "責務": {"business_date": "時刻が属するGMOコインの営業日を返す"},
#   "処理": ["UTCに3時間を足して日付にする(日本時間6時で日付が変わる)"],
#   "引数": {"ts_ms": "UTCのエポックミリ秒"},
#   "戻り値": {"day": "営業日"}
# }
def business_date(ts_ms: int) -> date:
    return (datetime.fromtimestamp(ts_ms // 1000, UTC) + timedelta(hours=3)).date()


# {
#   "責務": {"_is_maintenance": "失敗の応答がメンテナンス中を表すか調べる"},
#   "処理": ["messagesの中に、メンテナンスの番号があるか調べる"],
#   "引数": {"payload": "失敗の応答"},
#   "戻り値": {"maintenance": "メンテナンス中ならTrue"}
# }
def _is_maintenance(payload: dict) -> bool:
    messages = payload.get("messages")
    if not isinstance(messages, list):
        return False
    return any(
        isinstance(item, dict) and item.get("message_code") == _MAINTENANCE_CODE
        for item in messages
    )


# {
#   "責務": {"_data_list": "REST応答の状態を調べ、dataの配列を返す"},
#   "処理": ["応答の形を調べる", "statusが0か調べる", "dataが配列か調べる"],
#   "引数": {"payload": "応答"},
#   "戻り値": {"data": "配列"},
#   "エラー": {
#     "SourceMaintenance": "メンテナンス中の応答",
#     "SourceRejected": "ほかのstatusが失敗の応答", "SourceError": "形が違う"
#   }
# }
def _data_list(payload: object) -> list:
    if not isinstance(payload, dict) or "status" not in payload:
        raise SourceError(f"応答の形が違います: {str(payload)[:200]}")
    if payload["status"] != 0:
        if _is_maintenance(payload):
            raise SourceMaintenance(f"メンテナンス中の応答です: {str(payload)[:200]}")
        raise SourceRejected(f"失敗の応答です: {str(payload)[:200]}")
    data = payload.get("data")
    if not isinstance(data, list):
        raise SourceError(f"dataが配列ではありません: {str(payload)[:200]}")
    return data


# {
#   "責務": {"parse_klines": "足の応答を足の一覧にする"},
#   "処理": ["応答の状態を調べる", "1件ずつ業者の足に変換する"],
#   "引数": {
#     "payload": "klinesの応答", "source": "取得元",
#     "symbol": "銘柄", "price_type": "価格の種類"
#   },
#   "戻り値": {"bars": "足の一覧"},
#   "エラー": {"SourceError": "1件でも形か値が違う"}
# }
def parse_klines(payload: object, *, source: str, symbol: str, price_type: str) -> list[Bar]:
    data = _data_list(payload)
    try:
        return [
            Bar(
                source=source,
                symbol=symbol,
                start_ms=int(item["openTime"]),
                price_type=price_type,
                open=decimal_value(item["open"]),
                high=decimal_value(item["high"]),
                low=decimal_value(item["low"]),
                close=decimal_value(item["close"]),
                origin="broker",
                volume=decimal_value(item["volume"]) if "volume" in item else None,
            )
            for item in data
        ]
    except (KeyError, TypeError, ValueError) as error:
        raise SourceError(f"足の形が違います: {error!r}") from error


# {
#   "責務": {"_quote": "tickerの1要素を気配にする"},
#   "処理": ["銘柄、時刻、買値、売値を読む"],
#   "引数": {"source": "取得元", "item": "応答の要素"},
#   "戻り値": {"quote": "気配"},
#   "エラー": {"SourceError": "形か値が違う"}
# }
def _quote(source: str, item: dict) -> Quote:
    try:
        return Quote(
            source,
            item["symbol"],
            parse_utc(item["timestamp"]),
            decimal_value(item["bid"]),
            decimal_value(item["ask"]),
        )
    except (KeyError, TypeError, ValueError) as error:
        raise SourceError(f"tickerの形が違います: {error!r}") from error


# {
#   "責務": {"parse_ws_ticker": "FXのWebSocketの1通を気配にする"},
#   "処理": [
#     "JSONとして読む", "エラーの通知と銘柄のない内容を失敗にする",
#     "ticker以外と取引中でない銘柄はNoneにする"
#   ],
#   "引数": {"message": "受信した文字列"},
#   "戻り値": {"quote": "気配。対象外はNone"},
#   "エラー": {"SourceError": "壊れた内容かエラーの通知"},
#   "補足": ["実際の通知にはchannelの項目がないため、ある場合だけ確かめる"]
# }
def parse_ws_ticker(message: str) -> Quote | None:
    try:
        item = json.loads(message, parse_float=Decimal)
    except (TypeError, ValueError) as error:
        raise SourceError(f"JSONではありません: {str(message)[:200]}") from error
    if not isinstance(item, dict) or "error" in item or "symbol" not in item:
        raise SourceError(f"想定外の通知です: {str(message)[:200]}")
    if item.get("channel", "ticker") != "ticker" or item.get("status") != "OPEN":
        return None
    return _quote(FX_SOURCE, item)


# {
#   "責務": {"parse_crypto_tickers": "暗号資産の現在価格の応答から、対象銘柄の気配を返す"},
#   "処理": [
#     "応答の状態を調べる",
#     "対象銘柄だけを変換する",
#     "一部の銘柄が壊れていても、残りの気配を返す",
#     "対象が全部壊れていれば、最初の失敗を送出する"
#   ],
#   "引数": {"payload": "tickerの応答", "symbols": "対象の銘柄"},
#   "戻り値": {"quotes": "気配の一覧"},
#   "エラー": {"SourceError": "応答の形が違うか、対象の全部の形か値が違う"},
#   "補足": ["除いた銘柄は、記録の未受信の監視がログに残します"]
# }
def parse_crypto_tickers(payload: object, symbols: Sequence[str]) -> list[Quote]:
    quotes: list[Quote] = []
    failure: SourceError | None = None
    for item in _data_list(payload):
        if not isinstance(item, dict) or item.get("symbol") not in symbols:
            continue
        try:
            quotes.append(_quote(CRYPTO_SOURCE, item))
        except SourceError as error:
            # 1銘柄の停止などで、他の銘柄の記録を止めない
            failure = failure or error
    if failure is not None and not quotes:
        raise failure
    return quotes


# {
#   "責務": {"_markets": "銘柄の一覧の応答を、取り扱いの銘柄にする"},
#   "処理": [
#     "応答の状態を調べる",
#     "1件ずつ銘柄名を読み、種類を付ける。知らない項目は無視する",
#     "空の一覧は失敗にする"
#   ],
#   "引数": {"payload": "symbolsの応答", "source": "取得元", "kind": "銘柄名から種類を返す関数"},
#   "戻り値": {"markets": "応答の順の銘柄"},
#   "エラー": {"SourceError": "失敗の応答、空の一覧、形が違う"}
# }
def _markets(payload: object, source: str, kind: Callable[[str], str]) -> list[Market]:
    data = _data_list(payload)
    if not data:
        raise SourceError(f"{source}の銘柄の一覧が空です")
    try:
        return [Market(source, item["symbol"], kind(item["symbol"])) for item in data]
    except (AttributeError, KeyError, TypeError, ValueError) as error:
        raise SourceError(f"{source}の銘柄の一覧の形が違います: {error!r}") from error


# {
#   "責務": {"parse_fx_symbols": "FXの銘柄の一覧の応答を、通貨ペアにする"},
#   "処理": ["全部をFXの銘柄にする"],
#   "引数": {"payload": "symbolsの応答"},
#   "戻り値": {"markets": "銘柄の一覧"},
#   "エラー": {"SourceError": "失敗の応答、空の一覧、形が違う"}
# }
def parse_fx_symbols(payload: object) -> list[Market]:
    return _markets(payload, FX_SOURCE, lambda symbol: "fx")


# {
#   "責務": {"parse_crypto_symbols": "暗号資産の銘柄の一覧の応答を、現物と証拠金の銘柄にする"},
#   "処理": ["_JPYで終わる銘柄名は証拠金取引、他は現物にする"],
#   "引数": {"payload": "symbolsの応答"},
#   "戻り値": {"markets": "銘柄の一覧"},
#   "エラー": {"SourceError": "失敗の応答、空の一覧、形が違う"},
#   "補足": ["種類を表す項目を使わず、GMOコインの銘柄名の付け方で分けます"]
# }
def parse_crypto_symbols(payload: object) -> list[Market]:
    return _markets(
        payload, CRYPTO_SOURCE, lambda symbol: "margin" if symbol.endswith("_JPY") else "spot"
    )


# {
#   "責務": {"fetch_fx_symbols": "FXの取り扱いの銘柄を取得する"},
#   "処理": ["symbolsを呼び、変換する"],
#   "引数": {"get": "取得関数"},
#   "戻り値": {"markets": "銘柄の一覧"}
# }
def fetch_fx_symbols(get: Getter) -> list[Market]:
    return parse_fx_symbols(get(FX_BASE + "/v1/symbols", {}))


# {
#   "責務": {"fetch_crypto_symbols": "暗号資産の取り扱いの銘柄を取得する"},
#   "処理": ["symbolsを呼び、変換する"],
#   "引数": {"get": "取得関数"},
#   "戻り値": {"markets": "銘柄の一覧"}
# }
def fetch_crypto_symbols(get: Getter) -> list[Market]:
    return parse_crypto_symbols(get(CRYPTO_BASE + "/v1/symbols", {}))


# {
#   "責務": {"fetch_fx_klines": "FXの1営業日分の1分足を取得する"},
#   "処理": ["queryを作って呼び、変換する"],
#   "引数": {"symbol": "銘柄", "price_type": "BIDかASK", "day": "営業日", "get": "取得関数"},
#   "戻り値": {"bars": "足の一覧"}
# }
def fetch_fx_klines(symbol: str, price_type: str, day: date, get: Getter) -> list[Bar]:
    params = {
        "symbol": symbol,
        "priceType": price_type,
        "interval": "1min",
        "date": day.strftime("%Y%m%d"),
    }
    payload = get(FX_BASE + "/v1/klines", params)
    return parse_klines(payload, source=FX_SOURCE, symbol=symbol, price_type=price_type.lower())


# {
#   "責務": {"fetch_crypto_klines": "暗号資産の1営業日分の1分足を取得する"},
#   "処理": ["queryを作って呼び、変換する"],
#   "引数": {"symbol": "銘柄", "day": "営業日", "get": "取得関数"},
#   "戻り値": {"bars": "足の一覧"}
# }
def fetch_crypto_klines(symbol: str, day: date, get: Getter) -> list[Bar]:
    params = {"symbol": symbol, "interval": "1min", "date": day.strftime("%Y%m%d")}
    payload = get(CRYPTO_BASE + "/v1/klines", params)
    return parse_klines(payload, source=CRYPTO_SOURCE, symbol=symbol, price_type="trade")


# {
#   "責務": {"fetch_crypto_tickers": "暗号資産の現在の気配を1回の呼び出しで取得する"},
#   "処理": ["tickerを呼び、対象銘柄を変換する"],
#   "引数": {"symbols": "対象の銘柄", "get": "取得関数"},
#   "戻り値": {"quotes": "気配の一覧"}
# }
def fetch_crypto_tickers(symbols: Sequence[str], get: Getter) -> list[Quote]:
    return parse_crypto_tickers(get(CRYPTO_BASE + "/v1/ticker", {}), symbols)
