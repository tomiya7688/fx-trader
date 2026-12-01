# {
#   "責務": {"binance_stream": "Binanceの公開WebSocketの通知を、共通のティックにして保存する"},
#   "補足": [
#     "ネットワークには接続しません。解析、時刻合わせ、欠けの検出、保存だけです",
#     "個人利用の調査用で、認証は使いません。設計は data-collection.md の「リアルタイム受信」",
#     "約定の向きは、成立させた側(テイカー)です。Binanceの m(買い手がメイカー)がTrueなら売りです"
#   ]
# }
import json
import math
import sqlite3
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from fx_trader.sources import SourceError, SourceRejected
from fx_trader.sources.book_feeds import Trade

SOURCE = "binance"
BASE_URL = "wss://stream.binance.com:9443"
# 購読の種類。約定(trade)、最良気配(bookTicker)、上位5段の板(100ミリ秒ごと)
CHANNELS = ("trade", "bookTicker", "depth5@100ms")
_SHAPE_ERRORS = (KeyError, TypeError, ValueError, AttributeError, OverflowError, IndexError)
# 時刻合わせで、遅延の下限を見積もるために覚える受信の数
_CLOCK_WINDOW = 500


# {
#   "責務": {"Tick": "約定か最良気配の1件を表す"},
#   "フィールド": {
#     "kind": "trade(約定)かbook(最良気配か板の上位)", "symbol": "銘柄(BTCUSDTなど)",
#     "ts_ms": "取引先の時刻(UTCのミリ秒)。通知にない場合はNone",
#     "recv_ms": "受信した時刻(UTCのミリ秒)", "price": "約定の価格。bookは最良の買値と売値の中値",
#     "size": "約定の数量。bookは0", "side": "約定のテイカーの向き(BUY/SELL)。bookは空",
#     "trade_id": "約定の番号。ない場合は空", "bid": "最良の買値(bookのみ)", "bid_size": "その数量",
#     "ask": "最良の売値(bookのみ)", "ask_size": "その数量",
#     "update_id": "bookの更新番号。ない場合は0"
#   }
# }
@dataclass(frozen=True)
class Tick:
    kind: str
    symbol: str
    ts_ms: int | None
    recv_ms: int
    price: float
    size: float = 0.0
    side: str = ""
    trade_id: str = ""
    bid: float = 0.0
    bid_size: float = 0.0
    ask: float = 0.0
    ask_size: float = 0.0
    update_id: int = 0


# {
#   "責務": {"stream_url": "銘柄と種類から、複数の配信をまとめて受ける接続先を作る"},
#   "処理": ["銘柄を小文字にする", "銘柄×種類を「銘柄@種類」にして/でつなぐ"],
#   "引数": {"symbols": "銘柄(BTCUSDTなど)", "channels": "購読の種類", "base": "接続先の根元"},
#   "戻り値": {"url": "接続先のURL"},
#   "エラー": {"ValueError": "銘柄か種類が空"}
# }
def stream_url(
    symbols: Sequence[str], channels: Sequence[str] = ("trade", "bookTicker"), base: str = BASE_URL
) -> str:
    if not symbols or not channels:
        raise ValueError("銘柄と種類は1つ以上必要です")
    names = "/".join(f"{symbol.lower()}@{channel}" for symbol in symbols for channel in channels)
    return f"{base}/stream?streams={names}"


# {
#   "責務": {"_num": "通知の数値を、0以上の有限の小数にする"},
#   "引数": {"value": "数値か数値の文字列"},
#   "戻り値": {"number": "小数"},
#   "エラー": {"SourceError": "数値でない型、有限でない、負"}
# }
def _num(value: object) -> float:
    if type(value) not in (str, int, float):
        raise SourceError(f"数値ではありません: {str(value)[:100]}")
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise SourceError(f"数値の範囲が違います: {str(value)[:100]}")
    return number


# {
#   "責務": {"_ms": "通知の時刻(整数のミリ秒)を読む"},
#   "引数": {"value": "時刻の値"},
#   "戻り値": {"ts_ms": "ミリ秒"},
#   "エラー": {"SourceError": "整数でない(真偽値を含む)、または正でない"}
# }
def _ms(value: object) -> int:
    if type(value) is not int or value <= 0:
        raise SourceError(f"時刻が違います: {str(value)[:100]}")
    return value


# {
#   "責務": {"parse_binance_message": "受信した1通を、ティックの一覧にする"},
#   "処理": [
#     "JSONを読む。失敗の応答(codeとmsg)は拒む。購読の応答(result)は空にする",
#     "複数配信の包み(stream/data)を外す",
#     "trade、aggTrade、bookTicker、板の上位(depth)を、形から見分けてティックにする"
#   ],
#   "引数": {"message": "受信した1通", "recv_ms": "受信した時刻(UTCのミリ秒)"},
#   "戻り値": {"ticks": "ティックの一覧"},
#   "エラー": {"SourceRejected": "失敗の応答", "SourceError": "JSONでない、知らない形、値が違う"},
#   "補足": [
#     "bookTickerは現物では時刻がないため、ts_msはNoneです。受信の時刻で順序を付けます",
#     "価格か数量が0の約定、最良気配の片側が空か買値が売値以上の板は、除きます"
#   ]
# }
def parse_binance_message(message: str, recv_ms: int) -> list[Tick]:
    try:
        payload = json.loads(message)
    except ValueError as error:
        raise SourceError(f"JSONではありません: {error!r}") from error
    if not isinstance(payload, dict):
        raise SourceError(f"オブジェクトではありません: {str(payload)[:200]}")
    if "code" in payload and "msg" in payload:
        raise SourceRejected(f"Binanceが失敗を返しました: {str(payload)[:200]}")
    if "result" in payload and "data" not in payload:
        return []
    stream = payload.get("stream", "")
    data = payload.get("data", payload)
    try:
        event = data.get("e")
        if event in ("trade", "aggTrade"):
            return _trade_tick(data, recv_ms, event)
        if "b" in data and "a" in data and "s" in data:
            return _book_ticker_tick(data, recv_ms)
        if "bids" in data and "asks" in data:
            return _depth_tick(data, stream, recv_ms)
    except SourceError:
        raise
    except _SHAPE_ERRORS as error:
        raise SourceError(f"Binanceの通知の形が違います: {error!r}") from error
    raise SourceError(f"知らない通知です: {str(payload)[:200]}")


# {
#   "責務": {"_trade_tick": "tradeかaggTradeの通知を約定のティックにする"},
#   "引数": {"data": "通知の本体", "recv_ms": "受信の時刻", "event": "trade か aggTrade"},
#   "戻り値": {"ticks": "約定のティック(価格か数量が0なら空)"},
#   "エラー": {"SourceError": "値が違う"}
# }
def _trade_tick(data: dict, recv_ms: int, event: str) -> list[Tick]:
    price, size = _num(data["p"]), _num(data["q"])
    if price <= 0 or size <= 0:
        return []
    maker = data["m"]
    if type(maker) is not bool:
        raise SourceError(f"mが真偽値ではありません: {str(maker)[:50]}")
    ident = data["t"] if event == "trade" else data["a"]
    if type(ident) is not int:
        raise SourceError(f"約定の番号が整数ではありません: {str(ident)[:50]}")
    side = "SELL" if maker else "BUY"
    return [Tick("trade", str(data["s"]), _ms(data["T"]), recv_ms, price, size, side, str(ident))]


# {
#   "責務": {"_book_ticker_tick": "bookTickerの通知を最良気配のティックにする"},
#   "引数": {"data": "通知の本体", "recv_ms": "受信の時刻"},
#   "戻り値": {"ticks": "最良気配のティック(片側が空か逆転なら空)"},
#   "エラー": {"SourceError": "値が違う"}
# }
def _book_ticker_tick(data: dict, recv_ms: int) -> list[Tick]:
    bid, bid_size, ask, ask_size = (_num(data[key]) for key in ("b", "B", "a", "A"))
    if bid <= 0 or ask <= 0 or bid_size <= 0 or ask_size <= 0 or bid >= ask:
        return []
    raw_time = data.get("T")
    ts_ms = _ms(raw_time) if raw_time is not None else None
    update = data.get("u", 0)
    if type(update) is not int:
        raise SourceError(f"uが整数ではありません: {str(update)[:50]}")
    mid = (bid + ask) / 2
    return [
        Tick(
            "book",
            str(data["s"]),
            ts_ms,
            recv_ms,
            mid,
            0.0,
            "",
            "",
            bid,
            bid_size,
            ask,
            ask_size,
            update,
        )
    ]


# {
#   "責務": {"_depth_tick": "板の上位(depth5など)の通知を、最良気配のティックにする"},
#   "引数": {"data": "通知の本体", "stream": "配信の名前(銘柄の特定に使う)",
#     "recv_ms": "受信の時刻"},
#   "戻り値": {"ticks": "最良気配のティック(片側が空か逆転なら空)"},
#   "エラー": {"SourceError": "銘柄が分からない、値が違う"},
#   "補足": ["板の上位の通知には銘柄がないため、配信の名前(btcusdt@depth5@100ms)から読みます"]
# }
def _depth_tick(data: dict, stream: str, recv_ms: int) -> list[Tick]:
    symbol = stream.split("@")[0].upper()
    if not symbol:
        raise SourceError("板の通知の銘柄が分かりません")
    if not data["bids"] or not data["asks"]:
        return []
    bid, bid_size = _num(data["bids"][0][0]), _num(data["bids"][0][1])
    ask, ask_size = _num(data["asks"][0][0]), _num(data["asks"][0][1])
    if bid <= 0 or ask <= 0 or bid >= ask:
        return []
    update = data.get("lastUpdateId", 0)
    if type(update) is not int:
        raise SourceError(f"lastUpdateIdが整数ではありません: {str(update)[:50]}")
    # 板の上位は気配と別の番号の系列のため、bookTickerと混ぜない呼び出しにする
    return [
        Tick(
            "book",
            symbol,
            None,
            recv_ms,
            (bid + ask) / 2,
            0.0,
            "",
            "",
            bid,
            bid_size,
            ask,
            ask_size,
            update,
        )
    ]


# {
#   "責務": {"tick_from_trade": "板と約定の配信の約定(GMOコインなど)を、同じ形のティックにする"},
#   "引数": {"trade": "book_feedsの約定", "recv_ms": "受信の時刻"},
#   "戻り値": {"tick": "約定のティック"}
# }
def tick_from_trade(trade: Trade, recv_ms: int) -> Tick:
    return Tick(
        "trade",
        trade.symbol,
        trade.ts_ms,
        recv_ms,
        trade.price,
        trade.size,
        trade.side,
        trade.trade_id,
    )


# {
#   "責務": {"ClockSync": "取引先の時計と手元の時計のずれと、通信の遅れを見積もる"},
#   "フィールド": {"_offsets": "直近の(受信時刻-取引先の時刻)の列",
#     "_anchor": "往復の測定で得たずれ。なければNone"},
#   "処理": [
#     "受信のたびに、受信時刻と取引先の時刻の差を覚える",
#     "差の最小値を「時計のずれ+最小の遅れ」とみなす(遅れは0以上で、混んだ時だけ大きくなるため)",
#     "時刻の問い合わせ(/api/v3/time)の往復の中間を使って、ずれだけを測ることもできる"
#   ],
#   "補足": ["先行遅行の判断では、Binanceの約定時刻をGMO側の時計に直してから比べます"]
# }
class ClockSync:
    # {
    #   "責務": {"__init__": "空の状態を作る"},
    #   "引数": {"window": "覚える受信の数"},
    #   "戻り値": []
    # }
    def __init__(self, window: int = _CLOCK_WINDOW) -> None:
        self._offsets: deque[int] = deque(maxlen=window)
        self._anchor: float | None = None

    # {
    #   "責務": {"observe": "約定の受信を1件記録する"},
    #   "引数": {"ts_ms": "取引先の時刻", "recv_ms": "受信の時刻"},
    #   "戻り値": []
    # }
    def observe(self, ts_ms: int, recv_ms: int) -> None:
        self._offsets.append(recv_ms - ts_ms)

    # {
    #   "責務": {"observe_server_time": "時刻の問い合わせの往復から、ずれを測る"},
    #   "処理": ["往復の中間の時刻と取引先の時刻の差をずれにする"],
    #   "引数": {"server_ms": "取引先が答えた時刻", "sent_ms": "送った時刻",
    #     "received_ms": "答えを受けた時刻"},
    #   "戻り値": {"rtt_ms": "往復の時間"},
    #   "エラー": {"ValueError": "受けた時刻が送った時刻より前"}
    # }
    def observe_server_time(self, server_ms: int, sent_ms: int, received_ms: int) -> int:
        if received_ms < sent_ms:
            raise ValueError("受けた時刻が送った時刻より前です")
        self._anchor = (sent_ms + received_ms) / 2 - server_ms
        return received_ms - sent_ms

    # {
    #   "責務": {"offset_ms": "手元の時計から取引先の時計への、ずれ(手元-取引先)を返す"},
    #   "処理": ["往復の測定があればそれを使う",
    #     "なければ受信の差の最小値を使う(最小の遅れを含む)"],
    #   "引数": {},
    #   "戻り値": {"offset_ms": "ずれ。測っていなければNone"}
    # }
    def offset_ms(self) -> float | None:
        if self._anchor is not None:
            return self._anchor
        return float(min(self._offsets)) if self._offsets else None

    # {
    #   "責務": {"to_local_ms": "取引先の時刻を、手元の時計の時刻に直す"},
    #   "引数": {"ts_ms": "取引先の時刻"},
    #   "戻り値": {"local_ms": "手元の時計の時刻。ずれが分からなければNone"}
    # }
    def to_local_ms(self, ts_ms: int) -> float | None:
        offset = self.offset_ms()
        return None if offset is None else ts_ms + offset

    # {
    #   "責務": {"latency_ms": "約定1件の、最小の遅れを超えた分の遅れを返す"},
    #   "引数": {"ts_ms": "取引先の時刻", "recv_ms": "受信の時刻"},
    #   "戻り値": {"latency_ms": "遅れ。ずれが分からなければNone"}
    # }
    def latency_ms(self, ts_ms: int, recv_ms: int) -> float | None:
        offset = self.offset_ms()
        return None if offset is None else recv_ms - ts_ms - offset

    # {
    #   "責務": {"is_skewed": "手元の時計のずれが大きすぎるか調べる"},
    #   "引数": {"limit_ms": "許す大きさ"},
    #   "戻り値": {"skewed": "往復の測定のずれの絶対値が上限を超えたらTrue。測っていなければFalse"},
    #   "補足": ["受信の差だけでは、ずれと遅れを分けられないため、往復の測定だけで判断します"]
    # }
    def is_skewed(self, limit_ms: float) -> bool:
        return self._anchor is not None and abs(self._anchor) > limit_ms


# {
#   "責務": {"SequenceGuard": "銘柄ごとの約定の番号の連続を調べ、抜けた件数を数える"},
#   "フィールド": {"_last": "銘柄ごとの最後の番号"},
#   "補足": ["現物のtradeの番号は銘柄ごとに連続です。取りこぼすと番号が飛びます"]
# }
class SequenceGuard:
    # {
    #   "責務": {"__init__": "空の状態を作る"},
    #   "引数": {},
    #   "戻り値": []
    # }
    def __init__(self) -> None:
        self._last: dict[str, int] = {}

    # {
    #   "責務": {"observe": "約定1件の番号を調べる"},
    #   "処理": ["前の番号との差から、抜けた件数を求める",
    #     "古い番号(再送)は0件として、最後の番号を戻さない"],
    #   "引数": {"tick": "約定のティック"},
    #   "戻り値": {"missed": "抜けた件数。最初の1件や番号のないティックは0"}
    # }
    def observe(self, tick: Tick) -> int:
        if tick.kind != "trade" or not tick.trade_id.isdigit():
            return 0
        number = int(tick.trade_id)
        last = self._last.get(tick.symbol)
        if last is None or number > last:
            self._last[tick.symbol] = number
        return 0 if last is None or number <= last else number - last - 1

    # {
    #   "責務": {"reset": "切断の後に、番号の記憶を忘れる"},
    #   "引数": {},
    #   "戻り値": [],
    #   "補足": ["切断をまたぐ抜けも検出したい場合は呼びません。呼ぶと次の1件は基準になります"]
    # }
    def reset(self) -> None:
        self._last.clear()


_SCHEMA = """
CREATE TABLE IF NOT EXISTS tick_trades (
    source TEXT NOT NULL, symbol TEXT NOT NULL, ts_ms INTEGER, recv_ms INTEGER NOT NULL,
    price REAL NOT NULL, size REAL NOT NULL, side TEXT NOT NULL, trade_id TEXT NOT NULL
);
CREATE UNIQUE INDEX IF NOT EXISTS tick_trades_id ON tick_trades(source, symbol, trade_id)
    WHERE trade_id != '';
CREATE INDEX IF NOT EXISTS tick_trades_time ON tick_trades(source, symbol, recv_ms);
CREATE TABLE IF NOT EXISTS tick_books (
    source TEXT NOT NULL, symbol TEXT NOT NULL, ts_ms INTEGER, recv_ms INTEGER NOT NULL,
    update_id INTEGER NOT NULL, bid REAL NOT NULL, bid_size REAL NOT NULL,
    ask REAL NOT NULL, ask_size REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS tick_books_time ON tick_books(source, symbol, recv_ms);
"""


# {
#   "責務": {"TickStore": "ティックを、板の記録とは別のSQLiteに保存する"},
#   "フィールド": {"_conn": "保存先の接続"},
#   "処理": ["約定は同じ番号を1回だけ保存する", "最良気配は受信のたびに保存する(間引きは呼ぶ側)"],
#   "補足": ["保存先は data/ticks.sqlite3 を想定します。価格の保存先と別にして競合を避けます"]
# }
class TickStore:
    # {
    #   "責務": {"__init__": "保存先を開き、表を作る"},
    #   "副作用": {"ファイル": "保存先を作る。WALにする"},
    #   "引数": {"path": "保存先のファイル(:memory:も可)"},
    #   "戻り値": []
    # }
    def __init__(self, path: Path | str) -> None:
        self._conn = sqlite3.connect(str(path), timeout=60)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.executescript(_SCHEMA)

    # {
    #   "責務": {"insert": "ティックを保存する"},
    #   "処理": ["約定と最良気配に分けて、1回の書き込みにする"],
    #   "引数": {"source": "取得元", "ticks": "ティックの一覧"},
    #   "戻り値": {"stored": "新しく保存した件数(重複の約定は数えない)"},
    #   "副作用": {"ファイル": "保存先へ書く"}
    # }
    def insert(self, source: str, ticks: Sequence[Tick]) -> int:
        trades = [
            (source, t.symbol, t.ts_ms, t.recv_ms, t.price, t.size, t.side, t.trade_id)
            for t in ticks
            if t.kind == "trade"
        ]
        books = [
            (
                source,
                t.symbol,
                t.ts_ms,
                t.recv_ms,
                t.update_id,
                t.bid,
                t.bid_size,
                t.ask,
                t.ask_size,
            )
            for t in ticks
            if t.kind == "book"
        ]
        with self._conn:
            before = self._conn.total_changes
            self._conn.executemany(
                "INSERT OR IGNORE INTO tick_trades VALUES (?,?,?,?,?,?,?,?)", trades
            )
            added = self._conn.total_changes - before
            self._conn.executemany("INSERT INTO tick_books VALUES (?,?,?,?,?,?,?,?,?)", books)
        return added + len(books)

    # {
    #   "責務": {"count": "保存した件数を返す"},
    #   "引数": {"table": "tick_trades か tick_books"},
    #   "戻り値": {"count": "件数"},
    #   "エラー": {"ValueError": "知らない表"}
    # }
    def count(self, table: str) -> int:
        if table not in ("tick_trades", "tick_books"):
            raise ValueError(f"知らない表です: {table}")
        return self._conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]

    # {
    #   "責務": {"close": "保存先を閉じる"},
    #   "引数": {},
    #   "戻り値": []
    # }
    def close(self) -> None:
        self._conn.close()
