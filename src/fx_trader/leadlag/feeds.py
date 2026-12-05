# {
#   "責務": {"feeds": "Binanceの約定とGMOコインの板・約定の配信の電文を、保存する行に直す"},
#   "補足": [
#     "時刻は、配信元の時刻と、手元で受け取った時刻の両方を持ちます",
#     "模擬は受け取った時刻だけを使います。手元で判断できるのは受け取った後だからです",
#     "Binanceの約定は多いので、短い区切りに束ねて保存します"
#   ]
# }
import json
from dataclasses import dataclass
from datetime import datetime

# GMOコインの公開の配信(暗号資産)
GMO_WS_URL = "wss://api.coin.z.com/ws/public/v1"
# Binanceの公開の配信(市場データだけの配信先)
BINANCE_WS_URL = "wss://data-stream.binance.vision/stream"

# 既定の組。GMOコインの証拠金取引の銘柄と、先行する側のBinanceの銘柄
DEFAULT_PAIRS: dict[str, str] = {
    "BTC_JPY": "BTCUSDT",
    "ETH_JPY": "ETHUSDT",
    "SOL_JPY": "SOLUSDT",
    "XRP_JPY": "XRPUSDT",
    # 2026-12-03に追加: 規則4の研究で円の約8割を占めた銘柄。前向きに気配で確かめる
    "BCH_JPY": "BCHUSDT",
    "LTC_JPY": "LTCUSDT",
    "DOGE_JPY": "DOGEUSDT",
    "ADA_JPY": "ADAUSDT",
}


# {
#   "責務": {"Tick": "先行する側の約定を、短い区切りに束ねた1行"},
#   "フィールド": {
#     "symbol": "Binanceの銘柄", "recv_ms": "区切りの最後の約定を受け取った手元の時刻",
#     "exch_ms": "区切りの最後の約定の、配信元の時刻", "price": "区切りの最後の約定の価格",
#     "buy_qty": "買い手が成立させた数量の合計", "sell_qty": "売り手が成立させた数量の合計",
#     "count": "区切りの中の約定の件数"
#   }
# }
@dataclass(frozen=True)
class Tick:
    symbol: str
    recv_ms: int
    exch_ms: int
    price: float
    buy_qty: float
    sell_qty: float
    count: int


# {
#   "責務": {"Top": "GMOコインの板の最良の買値と売値"},
#   "フィールド": {
#     "symbol": "GMOコインの銘柄", "recv_ms": "受け取った手元の時刻", "exch_ms": "配信元の時刻",
#     "bid": "最良の買値", "bid_size": "最良の買値の数量",
#     "ask": "最良の売値", "ask_size": "最良の売値の数量"
#   }
# }
@dataclass(frozen=True)
class Top:
    symbol: str
    recv_ms: int
    exch_ms: int
    bid: float
    bid_size: float
    ask: float
    ask_size: float


# {
#   "責務": {"Fill": "GMOコインの約定の1件"},
#   "フィールド": {
#     "symbol": "GMOコインの銘柄", "recv_ms": "受け取った手元の時刻", "exch_ms": "配信元の時刻",
#     "price": "価格", "size": "数量", "side": "BUYかSELL(成立させた側)"
#   }
# }
@dataclass(frozen=True)
class Fill:
    symbol: str
    recv_ms: int
    exch_ms: int
    price: float
    size: float
    side: str


# {
#   "責務": {"_iso_ms": "GMOコインの時刻の文字列を、UTCのエポックミリ秒にする"},
#   "処理": ["末尾のZを時差に直して読む", "ミリ秒に切り捨てる"],
#   "引数": {"text": "2026-12-01T05:09:27.744Z の形の時刻"},
#   "戻り値": {"ms": "エポックミリ秒"},
#   "エラー": {"ValueError": "時刻の形が違う"}
# }
def _iso_ms(text: str) -> int:
    stamp = datetime.fromisoformat(text.replace("Z", "+00:00"))
    return int(stamp.timestamp() * 1000)


# {
#   "責務": {"binance_stream_url": "Binanceの複数の約定の配信をまとめて受け取る接続先を作る"},
#   "処理": ["銘柄を小文字にして@tradeを付け、/でつなぐ"],
#   "引数": {"symbols": "Binanceの銘柄"},
#   "戻り値": {"url": "接続先"}
# }
def binance_stream_url(symbols: list[str]) -> str:
    streams = "/".join(f"{symbol.lower()}@trade" for symbol in symbols)
    return f"{BINANCE_WS_URL}?streams={streams}"


# {
#   "責務": {"gmo_subscriptions": "GMOコインで購読する電文を、送る順に作る"},
#   "処理": ["銘柄ごとに板、約定の順で購読する", "約定は成立させた側だけを指定する"],
#   "引数": {"symbols": "GMOコインの銘柄"},
#   "戻り値": {"messages": "送る電文の文字列"},
#   "補足": ["板は最良の気配、約定は実際に成立した価格の確認に使います"]
# }
def gmo_subscriptions(symbols: list[str]) -> list[str]:
    messages: list[str] = []
    for symbol in symbols:
        for channel in ("orderbooks", "trades"):
            message = {"command": "subscribe", "channel": channel, "symbol": symbol}
            # 指定が無いと同じ約定が買いと売りの2回届き、向きが使えず数量が2倍になる
            if channel == "trades":
                message["option"] = "TAKER_ONLY"
            messages.append(json.dumps(message))
    return messages


# {
#   "責務": {"parse_binance_trade": "Binanceの約定の電文を読む"},
#   "処理": ["まとめた配信の包みを外す", "約定でなければNoneを返す", "向きは買い手がmakerなら売り"],
#   "引数": {"raw": "受け取った電文"},
#   "戻り値": {"trade": "(銘柄, 配信元の時刻, 価格, 数量, 買いならTrue)。約定でなければNone"}
# }
def parse_binance_trade(raw: str | bytes) -> tuple[str, int, float, float, bool] | None:
    message = json.loads(raw)
    data = message.get("data", message)
    if not isinstance(data, dict) or data.get("e") != "trade":
        return None
    # mがTrueは買い手がmaker、つまり売り手が成立させた約定
    is_buy = not bool(data["m"])
    return str(data["s"]), int(data["T"]), float(data["p"]), float(data["q"]), is_buy


# {
#   "責務": {"parse_gmo": "GMOコインの板と約定の電文を読む"},
#   "処理": [
#     "板は最良の買値と売値と数量を取り出す。片側が空ならNone",
#     "約定は1件の行にする",
#     "その他(購読の応答や誤り)はNone"
#   ],
#   "引数": {"raw": "受け取った電文", "recv_ms": "受け取った手元の時刻"},
#   "戻り値": {"row": "TopかFill。読まない電文はNone"}
# }
def parse_gmo(raw: str | bytes, recv_ms: int) -> Top | Fill | None:
    message = json.loads(raw)
    channel = message.get("channel")
    if channel == "orderbooks":
        asks = message.get("asks") or []
        bids = message.get("bids") or []
        if not asks or not bids:
            return None
        return Top(
            symbol=str(message["symbol"]),
            recv_ms=recv_ms,
            exch_ms=_iso_ms(str(message["timestamp"])),
            bid=float(bids[0]["price"]),
            bid_size=float(bids[0]["size"]),
            ask=float(asks[0]["price"]),
            ask_size=float(asks[0]["size"]),
        )
    if channel == "trades":
        return Fill(
            symbol=str(message["symbol"]),
            recv_ms=recv_ms,
            exch_ms=_iso_ms(str(message["timestamp"])),
            price=float(message["price"]),
            size=float(message["size"]),
            side=str(message["side"]),
        )
    return None


# {
#   "責務": {"TickBucketer": "先行する側の約定を、銘柄ごとに短い区切りへ束ねる"},
#   "フィールド": {
#     "_bucket_ms": "区切りの長さ(ミリ秒)",
#     "_open": "銘柄ごとの、まだ閉じていない区切り(区切りの番号と集計)"
#   },
#   "処理": ["受け取った時刻で区切りを決める", "区切りが変わったら前の区切りを1行にして返す"],
#   "補足": ["区切りは受け取った時刻で決めます。模擬が受け取った時刻で判断するためです"]
# }
class TickBucketer:
    # {
    #   "責務": {"__init__": "区切りの長さを決めて、空の状態にする"},
    #   "処理": ["長さを確かめる"],
    #   "引数": {"bucket_ms": "区切りの長さ(ミリ秒)"},
    #   "戻り値": [],
    #   "エラー": {"ValueError": "長さが正でない"}
    # }
    def __init__(self, bucket_ms: int = 100) -> None:
        if bucket_ms <= 0:
            raise ValueError("区切りの長さは正にしてください")
        self._bucket_ms = bucket_ms
        self._open: dict[str, tuple[int, dict[str, float]]] = {}

    # {
    #   "責務": {"add": "約定を1件足し、閉じた区切りがあれば返す"},
    #   "処理": [
    #     "受け取った時刻から区切りの番号を出す",
    #     "番号が変わったら前の区切りを閉じる",
    #     "今の区切りに価格と数量を足す"
    #   ],
    #   "引数": {
    #     "symbol": "銘柄", "recv_ms": "受け取った時刻", "exch_ms": "配信元の時刻",
    #     "price": "価格", "qty": "数量", "is_buy": "買い手が成立させたか"
    #   },
    #   "戻り値": {"closed": "閉じた区切りの行。なければNone"}
    # }
    def add(
        self, symbol: str, recv_ms: int, exch_ms: int, price: float, qty: float, is_buy: bool
    ) -> Tick | None:
        index = recv_ms // self._bucket_ms
        closed: Tick | None = None
        current = self._open.get(symbol)
        if current is not None and current[0] != index:
            closed = self._to_tick(symbol, current[1])
            current = None
        if current is None:
            current = (index, {"buy": 0.0, "sell": 0.0, "count": 0.0})
            self._open[symbol] = current
        state = current[1]
        state["recv_ms"] = float(recv_ms)
        state["exch_ms"] = float(exch_ms)
        state["price"] = price
        state["buy" if is_buy else "sell"] += qty
        state["count"] += 1
        return closed

    # {
    #   "責務": {"flush": "受け取った時刻より前に終わった区切りを全部閉じる"},
    #   "処理": ["区切りの番号が今より前の銘柄を閉じて返す"],
    #   "引数": {"now_ms": "今の手元の時刻"},
    #   "戻り値": {"closed": "閉じた区切りの行"},
    #   "補足": ["約定が途絶えた銘柄の最後の区切りを、待たずに保存するためです"]
    # }
    def flush(self, now_ms: int) -> list[Tick]:
        index = now_ms // self._bucket_ms
        closed: list[Tick] = []
        for symbol in list(self._open):
            bucket, state = self._open[symbol]
            if bucket < index:
                closed.append(self._to_tick(symbol, state))
                del self._open[symbol]
        return closed

    # {
    #   "責務": {"_to_tick": "集計を1行にする"},
    #   "処理": ["集計の値を型に合わせて詰める"],
    #   "引数": {"symbol": "銘柄", "state": "集計"},
    #   "戻り値": {"tick": "1行"}
    # }
    @staticmethod
    def _to_tick(symbol: str, state: dict[str, float]) -> Tick:
        return Tick(
            symbol=symbol,
            recv_ms=int(state["recv_ms"]),
            exch_ms=int(state["exch_ms"]),
            price=state["price"],
            buy_qty=state["buy"],
            sell_qty=state["sell"],
            count=int(state["count"]),
        )
