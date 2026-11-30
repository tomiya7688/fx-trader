# {
#   "責務": {"book_feeds": "GMOコインの暗号資産とbitFlyerの板と約定の配信を、共通の出来事にする"}
# }
import json
import math
from collections.abc import Sequence
from dataclasses import dataclass

from fx_trader.sources import SourceError, SourceRejected, bitflyer, gmo, parse_utc

GMO_WS_URL = "wss://api.coin.z.com/ws/public/v1"
BITFLYER_WS_URL = "wss://ws.lightstream.bitflyer.com/json-rpc"
# bitFlyerのチャンネル名の先頭。全体の方は差分の名前で始まるため、先に調べる
_BF_EXECUTIONS = "lightning_executions_"
_BF_SNAPSHOT = "lightning_board_snapshot_"
_BF_DIFF = "lightning_board_"
# 解析の途中で起きる、通知の形か値の違いを表す例外
_SHAPE_ERRORS = (KeyError, TypeError, ValueError, AttributeError, OverflowError, RecursionError)


# {
#   "責務": {"BoardUpdate": "板の全体か差分の1通知を表す"},
#   "フィールド": {
#     "source": "取得元", "symbol": "銘柄", "bids": "買いの(価格, 数量)。順は保証しない",
#     "asks": "売りの(価格, 数量)。順は保証しない",
#     "snapshot": "板の全体ならTrue。差分ならFalseで、数量0の段は削除を表す"
#   }
# }
@dataclass(frozen=True)
class BoardUpdate:
    source: str
    symbol: str
    bids: tuple[tuple[float, float], ...]
    asks: tuple[tuple[float, float], ...]
    snapshot: bool


# {
#   "責務": {"Trade": "成立した約定の1件を表す"},
#   "フィールド": {
#     "source": "取得元", "symbol": "銘柄",
#     "side": "成立させた注文の側。BUYかSELL。分からない(板寄せ)場合は空",
#     "price": "価格", "size": "数量",
#     "ts_ms": "取引先の約定の時刻(UTCのミリ秒)。ないか読めなければNone",
#     "trade_id": "取引先の約定の番号。ない取引先(GMOコイン)は空"
#   }
# }
@dataclass(frozen=True)
class Trade:
    source: str
    symbol: str
    side: str
    price: float
    size: float
    ts_ms: int | None = None
    trade_id: str = ""


# {
#   "責務": {"gmo_subscriptions": "GMOコインの暗号資産の板と約定の購読の要求を作る"},
#   "処理": ["銘柄ごとに、約定と板の順で要求を作る"],
#   "引数": {"symbols": "銘柄"},
#   "戻り値": {"commands": "送る順の要求"},
#   "補足": [
#     "約定にTAKER_ONLYを指定しないと、同じ約定が買いと売りの2回届きます",
#     "約定を先にします。板がそろって行を作る時に、約定の購読が済んでいるためです"
#   ]
# }
def gmo_subscriptions(symbols: Sequence[str]) -> list[dict]:
    commands = []
    for symbol in symbols:
        trades = {"command": "subscribe", "channel": "trades", "symbol": symbol}
        commands.append(trades | {"option": "TAKER_ONLY"})
        commands.append({"command": "subscribe", "channel": "orderbooks", "symbol": symbol})
    return commands


# {
#   "責務": {"bitflyer_subscriptions": "bitFlyerの板と約定の購読の要求を作る"},
#   "処理": ["銘柄ごとに、約定、板の全体、板の差分の順で要求を作る"],
#   "引数": {"products": "銘柄"},
#   "戻り値": {"commands": "送る順の要求"},
#   "補足": ["約定を先にする理由は、gmo_subscriptionsと同じです"]
# }
def bitflyer_subscriptions(products: Sequence[str]) -> list[dict]:
    return [
        {"method": "subscribe", "params": {"channel": prefix + product}}
        for product in products
        for prefix in (_BF_EXECUTIONS, _BF_SNAPSHOT, _BF_DIFF)
    ]


# {
#   "責務": {"parse_gmo_book": "GMOコインの暗号資産の通知を、板か約定の出来事にする"},
#   "処理": [
#     "JSONを読む。失敗の応答は拒む",
#     "orderbooksは板の全体にする",
#     "tradesは約定にする。価格か数量が0の約定は除く"
#   ],
#   "引数": {"message": "受信した1通"},
#   "戻り値": {"events": "BoardUpdateかTradeの一覧"},
#   "エラー": {"SourceRejected": "失敗の応答", "SourceError": "知らないチャンネル、形か値が違う"}
# }
def parse_gmo_book(message: str) -> list[BoardUpdate | Trade]:
    payload = _payload(message)
    if "error" in payload:
        raise SourceRejected(f"GMOコインが失敗を返しました: {str(payload['error'])[:200]}")
    try:
        channel = payload["channel"]
        if channel not in ("orderbooks", "trades"):
            raise SourceError(f"知らないチャンネルです: {str(channel)[:200]}")
        symbol = payload["symbol"]
        if not isinstance(symbol, str) or not symbol:
            raise SourceError(f"銘柄がありません: {str(symbol)[:200]}")
        if channel == "orderbooks":
            bids, asks = _levels(payload["bids"]), _levels(payload["asks"])
            return [BoardUpdate(gmo.CRYPTO_SOURCE, symbol, bids, asks, True)]
        return _trades(gmo.CRYPTO_SOURCE, symbol, [payload], ("BUY", "SELL"), "timestamp")
    except _SHAPE_ERRORS as error:
        raise SourceError(f"GMOコインの通知の形が違います: {error!r}") from error


# {
#   "責務": {"parse_bitflyer_book": "bitFlyerの通知を、板か約定の出来事にする"},
#   "処理": [
#     "JSONを読む。失敗の応答は拒み、購読の成功の応答は空にする",
#     "チャンネル名から種類と銘柄を読む",
#     "約定の配列は1件ずつ約定にし、板は全体か差分にする"
#   ],
#   "引数": {"message": "受信した1通"},
#   "戻り値": {"events": "BoardUpdateかTradeの一覧"},
#   "エラー": {
#     "SourceRejected": "失敗の応答",
#     "SourceError": "知らないチャンネル、形か値が違う(1件でも)"
#   }
# }
def parse_bitflyer_book(message: str) -> list[BoardUpdate | Trade]:
    payload = _payload(message)
    if "error" in payload:
        raise SourceRejected(f"bitFlyerが失敗を返しました: {str(payload['error'])[:200]}")
    if payload.get("result") is False:
        raise SourceRejected("bitFlyerが購読を断りました")
    if payload.get("result") is True:
        return []
    try:
        if payload["method"] != "channelMessage":
            raise SourceError(f"知らない通知です: {str(payload)[:200]}")
        channel = payload["params"]["channel"]
        content = payload["params"]["message"]
        for prefix in (_BF_EXECUTIONS, _BF_SNAPSHOT, _BF_DIFF):
            if not channel.startswith(prefix):
                continue
            product = channel.removeprefix(prefix)
            # 銘柄がない名前を、後の短い方の先頭で読まない
            if not product:
                break
            if prefix == _BF_EXECUTIONS:
                if not isinstance(content, list):
                    raise SourceError(f"約定が配列ではありません: {str(content)[:200]}")
                return _trades(bitflyer.SOURCE, product, content, ("BUY", "SELL", ""), "exec_date")
            bids, asks = _levels(content["bids"]), _levels(content["asks"])
            return [BoardUpdate(bitflyer.SOURCE, product, bids, asks, prefix == _BF_SNAPSHOT)]
        raise SourceError(f"知らないチャンネルです: {channel[:200]}")
    except _SHAPE_ERRORS as error:
        raise SourceError(f"bitFlyerの通知の形が違います: {error!r}") from error


# {
#   "責務": {"_payload": "受信した1通をJSONのオブジェクトにする"},
#   "処理": ["JSONを読む", "オブジェクトか調べる"],
#   "引数": {"message": "受信した1通"},
#   "戻り値": {"payload": "辞書"},
#   "エラー": {"SourceError": "JSONでないか、オブジェクトでない"}
# }
def _payload(message: str) -> dict:
    try:
        payload = json.loads(message)
    except _SHAPE_ERRORS as error:
        raise SourceError(f"JSONではありません: {error!r}") from error
    if not isinstance(payload, dict):
        raise SourceError(f"オブジェクトではありません: {str(payload)[:200]}")
    return payload


# {
#   "責務": {"_number": "通知の数値を、0以上の有限の小数にする"},
#   "処理": ["型を調べる", "小数にする", "有限で0以上か調べる"],
#   "引数": {"value": "通知の値。数値か数値の文字列"},
#   "戻り値": {"number": "小数の値"},
#   "エラー": {
#     "SourceError": "数値でない型、有限でない、負",
#     "ValueError": "数値でない文字列",
#     "OverflowError": "大きすぎる整数"
#   }
# }
def _number(value: object) -> float:
    if type(value) not in (str, int, float):
        raise SourceError(f"数値ではありません: {str(value)[:100]}")
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise SourceError(f"数値の範囲が違います: {str(value)[:100]}")
    return number


# {
#   "責務": {"_levels": "板の片側の段の一覧を、(価格, 数量)にする"},
#   "処理": ["配列か調べる", "1段ずつ読む", "価格0の段は除く"],
#   "引数": {"items": "priceとsizeを持つ要素の配列"},
#   "戻り値": {"levels": "(価格, 数量)の一覧"},
#   "エラー": {"SourceError": "配列でない、値が違う", "KeyError": "項目がない"},
#   "補足": ["価格0は、bitFlyerの板寄せの時の成行の注文で、価格の段ではありません"]
# }
def _levels(items: object) -> tuple[tuple[float, float], ...]:
    if not isinstance(items, list):
        raise SourceError(f"板の段が配列ではありません: {str(items)[:200]}")
    levels = ((_number(item["price"]), _number(item["size"])) for item in items)
    return tuple(level for level in levels if level[0] > 0)


# {
#   "責務": {"_trades": "約定の要素の一覧を、約定の出来事にする"},
#   "処理": [
#     "向き、価格、数量を読む", "価格か数量が0の要素は除く",
#     "取引先の時刻と番号を読む。時刻がないか読めなければ時刻なしにする"
#   ],
#   "引数": {
#     "source": "取得元", "symbol": "銘柄", "items": "約定の要素", "sides": "認める向き",
#     "time_key": "時刻の項目の名前"
#   },
#   "戻り値": {"trades": "約定の一覧(通知の順)"},
#   "エラー": {"SourceError": "向きや値が違う", "KeyError": "項目がない"},
#   "補足": [
#     "時刻の誤りで板の記録を止めません",
#     "時刻なしの約定の分は、記録中の約定の足でそろわない分にします"
#   ]
# }
def _trades(
    source: str, symbol: str, items: list, sides: tuple[str, ...], time_key: str
) -> list[Trade]:
    trades = []
    for item in items:
        side, price, size = item["side"], _number(item["price"]), _number(item["size"])
        if side not in sides:
            raise SourceError(f"約定の向きが違います: {str(side)[:100]}")
        if price > 0 and size > 0:
            ts_ms = _trade_time(item.get(time_key))
            exec_id = item.get("id")
            # 真偽値は整数の一種のため除く
            trade_id = str(exec_id) if type(exec_id) is int else ""
            trades.append(Trade(source, symbol, side, price, size, ts_ms, trade_id))
    return trades


# {
#   "責務": {"_trade_time": "約定の時刻の文字列をUTCのミリ秒にする"},
#   "処理": ["ISO形式として読む。ゾーンなしはUTC", "読めなければNoneにする"],
#   "引数": {"value": "時刻の値。ない場合はNone"},
#   "戻り値": {"ts_ms": "UTCのミリ秒かNone"}
# }
def _trade_time(value: object) -> int | None:
    if not isinstance(value, str):
        return None
    try:
        return parse_utc(value)
    except SourceError:
        return None
