# {
#   "責務": {"bitflyer": "bitFlyerの公開APIを取得し、気配、約定、約定からの足にする"}
# }
from fx_trader.http import Getter
from fx_trader.models import MINUTE_MS, Bar, Execution, Market, Quote
from fx_trader.sources import SourceError, decimal_value, parse_utc

SOURCE = "bitflyer"
BASE_URL = "https://api.bitflyer.com/v1/"
# 1回に要求する件数。実際の上限が小さくても、番号でたどるため抜けない
_PAGE_COUNT = 500
# 応答の市場の種類と、このアプリの種類
_MARKET_KINDS = {"Spot": "spot", "FX": "margin", "Futures": "futures"}


# {
#   "責務": {"parse_ticker": "現在価格の応答を気配にする"},
#   "処理": ["稼働中でなければNoneを返す", "最良の買値と売値と時刻を読む"],
#   "引数": {"payload": "tickerの応答"},
#   "戻り値": {"quote": "気配。取引中でなければNone"},
#   "エラー": {"SourceError": "応答の形か値が違う"}
# }
def parse_ticker(payload: object) -> Quote | None:
    try:
        if payload["state"] != "RUNNING":
            return None
        return Quote(
            SOURCE,
            payload["product_code"],
            parse_utc(payload["timestamp"]),
            decimal_value(payload["best_bid"]),
            decimal_value(payload["best_ask"]),
        )
    except (KeyError, TypeError, ValueError) as error:
        raise SourceError(f"tickerの形が違います: {error!r}") from error


# {
#   "責務": {"parse_executions": "約定履歴の応答を約定の一覧にする"},
#   "処理": ["配列か調べる", "1件ずつ変換する", "価格か数量が0の要素は除く"],
#   "引数": {"payload": "executionsの応答", "symbol": "銘柄"},
#   "戻り値": {"rows": "約定の一覧(応答の順)"},
#   "エラー": {"SourceError": "1件でも形か値が違う"}
# }
def parse_executions(payload: object, symbol: str) -> list[Execution]:
    if not isinstance(payload, list):
        raise SourceError(f"executionsが配列ではありません: {str(payload)[:200]}")
    rows = []
    try:
        for item in payload:
            price = decimal_value(item["price"])
            size = decimal_value(item["size"])
            # 価格か数量が0の要素は足に使えないため、取り込みを止めずに除く
            if price == 0 or size == 0:
                continue
            exec_id = item["id"]
            if type(exec_id) is not int:
                raise SourceError(f"約定番号が整数ではありません: {exec_id!r}")
            ts_ms = parse_utc(item["exec_date"])
            rows.append(Execution(SOURCE, symbol, exec_id, ts_ms, price, size))
    except (KeyError, TypeError, ValueError) as error:
        raise SourceError(f"executionsの形が違います: {error!r}") from error
    return rows


# {
#   "責務": {"parse_markets": "銘柄の一覧の応答を、取り扱いの銘柄にする"},
#   "処理": [
#     "空でない配列か調べる",
#     "1件ずつ銘柄名と市場の種類を読む。知らない項目は無視する",
#     "知らない種類は、応答の値を小文字にして残す"
#   ],
#   "引数": {"payload": "getmarketsの応答"},
#   "戻り値": {"markets": "応答の順の銘柄"},
#   "エラー": {"SourceError": "配列でない、空、形が違う"}
# }
def parse_markets(payload: object) -> list[Market]:
    if not isinstance(payload, list) or not payload:
        raise SourceError(f"銘柄の一覧が空でない配列ではありません: {str(payload)[:200]}")
    markets = []
    try:
        for item in payload:
            kind = item["market_type"]
            if not isinstance(kind, str):
                raise SourceError(f"市場の種類が文字列ではありません: {kind!r}")
            kind = _MARKET_KINDS.get(kind, kind.lower())
            markets.append(Market(SOURCE, item["product_code"], kind))
    except (KeyError, TypeError, ValueError) as error:
        raise SourceError(f"銘柄の一覧の形が違います: {error!r}") from error
    return markets


# {
#   "責務": {"fetch_markets": "取り扱いの銘柄を取得する"},
#   "処理": ["getmarketsを呼び、変換する"],
#   "引数": {"get": "取得関数"},
#   "戻り値": {"markets": "銘柄の一覧"}
# }
def fetch_markets(get: Getter) -> list[Market]:
    return parse_markets(get(BASE_URL + "getmarkets", {}))


# {
#   "責務": {"fetch_ticker": "1銘柄の現在の気配を取得する"},
#   "処理": ["tickerを呼び、変換する"],
#   "引数": {"product": "銘柄", "get": "取得関数"},
#   "戻り値": {"quote": "気配。取引中でなければNone"}
# }
def fetch_ticker(product: str, get: Getter) -> Quote | None:
    return parse_ticker(get(BASE_URL + "ticker", {"product_code": product}))


# {
#   "責務": {"fetch_executions": "指定の番号より前の約定を1ページ取得する"},
#   "処理": ["queryを作る", "executionsを呼び、変換する"],
#   "引数": {"product": "銘柄", "before": "この番号より前。Noneは最新", "get": "取得関数"},
#   "戻り値": {"rows": "新しい順の約定"}
# }
def fetch_executions(product: str, before: int | None, get: Getter) -> list[Execution]:
    params = {"product_code": product, "count": str(_PAGE_COUNT)}
    if before is not None:
        params["before"] = str(before)
    return parse_executions(get(BASE_URL + "executions", params), product)


# {
#   "責務": {"executions_to_bars": "約定から1分足(trade)を作る"},
#   "処理": [
#     "時刻と番号の順に並べる",
#     "分ごとにまとめる",
#     "始値、高値、安値、終値、数量を計算する"
#   ],
#   "引数": {"rows": "約定(順不同)"},
#   "戻り値": {"bars": "古い順の足"}
# }
def executions_to_bars(rows: list[Execution]) -> list[Bar]:
    groups: dict[tuple[str, str, int], list[Execution]] = {}
    for row in sorted(rows, key=lambda r: (r.ts_ms, r.exec_id)):
        start = row.ts_ms - row.ts_ms % MINUTE_MS
        groups.setdefault((row.source, row.symbol, start), []).append(row)
    bars = []
    for (source, symbol, start), group in groups.items():
        prices = [r.price for r in group]
        bars.append(
            Bar(
                source=source,
                symbol=symbol,
                start_ms=start,
                price_type="trade",
                open=prices[0],
                high=max(prices),
                low=min(prices),
                close=prices[-1],
                origin="execution",
                volume=sum(r.size for r in group),
            )
        )
    return bars
