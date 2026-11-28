# {
#   "責務": {"book": "板の状態を保ち、板と約定を区切りごとの1行にまとめる"}
# }
import heapq
import time
from collections import deque
from dataclasses import dataclass, field

from fx_trader.sources.book_feeds import BoardUpdate, Trade

# 取得元ごとに、後の受信を待つ区切りの数の上限。10秒の区切りで受信の時間切れ(60秒)の分
_MAX_HELD_BUCKETS = 6


# {
#   "責務": {"BookRow": "1銘柄の1区切りの板と約定のまとめを表す"},
#   "フィールド": {
#     "source": "取得元", "symbol": "銘柄", "ts_ms": "区切りの終わり(受信時刻、UTCのミリ秒)",
#     "bid": "区切りの終わりの最良の買値", "ask": "最良の売値",
#     "bid_size": "最良の買値の数量", "ask_size": "最良の売値の数量",
#     "bid_depth5": "買いの上位5段の数量の合計", "ask_depth5": "売りの上位5段の数量の合計",
#     "bid_depth10": "買いの上位10段の数量の合計", "ask_depth10": "売りの上位10段の数量の合計",
#     "buy_volume": "区切りの中の、買いで成立した数量。約定の配信を確かめる前はNone(不明)",
#     "sell_volume": "売りで成立した数量。確かめる前はNone",
#     "trades": "約定の件数。向きのない約定も数える。確かめる前はNone",
#     "vwap": "数量で重み付けした平均の価格。約定がないか不明ならNone"
#   }
# }
@dataclass(frozen=True)
class BookRow:
    source: str
    symbol: str
    ts_ms: int
    bid: float
    ask: float
    bid_size: float
    ask_size: float
    bid_depth5: float
    ask_depth5: float
    bid_depth10: float
    ask_depth10: float
    buy_volume: float | None
    sell_volume: float | None
    trades: int | None
    vwap: float | None


# {
#   "責務": {"_Board": "1銘柄の板の現在の状態を保つ"},
#   "フィールド": {
#     "first_end_ms": "この銘柄の最初の全体を受け取った区切りの終わり。その区切りは行にしない",
#     "snapshot_ms": "最後に板の全体を受け取った時刻。差分では変えない",
#     "bids": "買いの価格ごとの数量", "asks": "売りの価格ごとの数量"
#   }
# }
@dataclass
class _Board:
    first_end_ms: int
    snapshot_ms: int
    bids: dict[float, float] = field(default_factory=dict)
    asks: dict[float, float] = field(default_factory=dict)


# {
#   "責務": {"_Flow": "1銘柄の、区切りの中の約定の合計を保つ"},
#   "フィールド": {
#     "buy": "買いで成立した数量", "sell": "売りで成立した数量", "count": "件数",
#     "size": "全部の数量", "amount": "価格と数量の積の合計"
#   }
# }
@dataclass
class _Flow:
    buy: float = 0.0
    sell: float = 0.0
    count: int = 0
    size: float = 0.0
    amount: float = 0.0


# {
#   "責務": {"_apply": "板の片側に、差分を反映する"},
#   "処理": ["数量0の段は消し、他の段は置き換える"],
#   "引数": {"side": "価格ごとの数量", "levels": "差分の(価格, 数量)"},
#   "戻り値": [],
#   "副作用": {"side": "段を変える"}
# }
def _apply(side: dict[float, float], levels: tuple[tuple[float, float], ...]) -> None:
    for price, size in levels:
        if size > 0:
            side[price] = size
        else:
            side.pop(price, None)


# {
#   "責務": {"BookAggregator": "受信した時刻の区切りごとに、銘柄の板と約定を1行にする"},
#   "フィールド": {
#     "received": "(取得元, 銘柄)ごとの、最後に板の全体を受け取った単調時刻",
#     "_interval_ms": "区切りの長さ",
#     "_stale_ms": "最後の全体からこれ以上たった板は行にしない長さ",
#     "_end_ms": "集めている区切りの終わり。まだ何も受け取っていなければNone",
#     "_boards": "全体の板を受け取った銘柄の板", "_flows": "集めている区切りの約定の合計",
#     "_traded": "開始か接続し直しの後に、約定が1件以上届いた銘柄",
#     "_held": "取得元ごとの、後の受信を待つ(区切りの終わり, 行)。古い順で、数に上限がある"
#   },
#   "処理": [
#     "区切りを越えたら、前の区切りの行を作って保留する",
#     "保留した行は、同じ取得元が区切りの終わり以後にも受信した時に返す",
#     "板がない、片側が空、古い、交差した板の銘柄は行を作らない",
#     "銘柄の最初の板を受け取った区切りは、約定が欠けるため行を作らない",
#     "約定が届くまでは、約定の項目を不明にする",
#     "受信が空いた区切りの行は、後から作らない"
#   ],
#   "補足": [
#     "切れた接続は、受信の時間切れまで分からないことがあります。その間の区切りは約定が欠けます"
#   ]
# }
class BookAggregator:
    # {
    #   "責務": {"__init__": "区切りと、板を古いとみなす長さを設定する"},
    #   "処理": ["ミリ秒にして、状態を空にする"],
    #   "引数": {"interval_s": "区切り(秒)", "stale_s": "板を古いとみなす秒数"},
    #   "戻り値": []
    # }
    def __init__(self, interval_s: int, stale_s: int) -> None:
        self._interval_ms = interval_s * 1000
        self._stale_ms = stale_s * 1000
        self._end_ms: int | None = None
        self._boards: dict[tuple[str, str], _Board] = {}
        self._flows: dict[tuple[str, str], _Flow] = {}
        self._traded: set[tuple[str, str]] = set()
        self._held: dict[str, deque[tuple[int, list[BookRow]]]] = {}
        self.received: dict[tuple[str, str], float] = {}

    # {
    #   "責務": {"accept": "板か約定の出来事を1件受け取る"},
    #   "処理": [
    #     "区切りを越えていれば、先に前の区切りを閉じる",
    #     "約定は区切りの合計に足し、その銘柄の約定の配信を確かめたことにする",
    #     "全体の板は置き換えて受け取った時刻を残す。銘柄の最初の全体は、その区切りも残す",
    #     "全体の板を受け取った場合は、未受信の監視の受信時刻を記録する",
    #     "差分は全体を受け取った板にだけ反映する"
    #   ],
    #   "引数": {"event": "BoardUpdateかTrade", "now_ms": "受信した時刻"},
    #   "戻り値": [],
    #   "補足": ["行はconfirmで返します"]
    # }
    def accept(self, event: BoardUpdate | Trade, now_ms: int) -> None:
        self.flush(now_ms)
        if self._end_ms is None:
            self._end_ms = self._bucket_end(now_ms)
        key = (event.source, event.symbol)
        if isinstance(event, Trade):
            self._traded.add(key)
            flow = self._flows.setdefault(key, _Flow())
            if event.side == "BUY":
                flow.buy += event.size
            elif event.side == "SELL":
                flow.sell += event.size
            flow.count += 1
            flow.size += event.size
            flow.amount += event.price * event.size
            return
        board = self._boards.get(key)
        if event.snapshot:
            first_end_ms = self._end_ms if board is None else board.first_end_ms
            board = self._boards[key] = _Board(first_end_ms, now_ms)
            # 差分では更新しない。全体が止まると行がなくなるため、監視で分かるようにする
            self.received[key] = time.monotonic()
        elif board is None:
            # 全体を受け取る前の差分は、元の板がないため使えない
            return
        _apply(board.bids, event.bids)
        _apply(board.asks, event.asks)

    # {
    #   "責務": {"confirm": "取得元の受信を確かめて、保存してよい行を返す"},
    #   "処理": [
    #     "指定の時刻までに終わった区切りを閉じる",
    #     "その取得元の保留した行のうち、区切りの終わりが指定の時刻以前のものを返す"
    #   ],
    #   "引数": {"source": "取得元", "now_ms": "その取得元から正しい通知を受信した時刻"},
    #   "戻り値": {"rows": "保存してよい行(区切りの順、銘柄の順)。返した行は残さない"}
    # }
    def confirm(self, source: str, now_ms: int) -> list[BookRow]:
        self.flush(now_ms)
        held = self._held.get(source)
        rows: list[BookRow] = []
        # 区切りの終わりより後の受信は、終わりまで接続が生きていた証拠になる
        while held and held[0][0] <= now_ms:
            rows.extend(held.popleft()[1])
        return rows

    # {
    #   "責務": {"flush": "指定の時刻までに終わった区切りを閉じて、行を保留する"},
    #   "処理": [
    #     "時計が区切り1つ分より大きく戻った場合は、板、約定、配信の確認、保留を捨てる",
    #     "集めている区切りが終わっていれば行を作り、取得元ごとに保留して、約定の合計を空にする",
    #     "指定の時刻を含む区切りへ進む"
    #   ],
    #   "引数": {"now_ms": "現在の時刻"},
    #   "戻り値": [],
    #   "補足": ["保留が上限を超える場合は、古い区切りから捨てます"]
    # }
    def flush(self, now_ms: int) -> None:
        if self._end_ms is None:
            return
        if now_ms < self._end_ms - 2 * self._interval_ms:
            # 戻る前の約定と板は、戻った後の時刻の行に混ぜられない
            self._boards.clear()
            self._flows.clear()
            self._traded.clear()
            self._held.clear()
            self._end_ms = None
            return
        if now_ms < self._end_ms:
            return
        end_ms = self._end_ms
        closed: dict[str, list[BookRow]] = {}
        for key in sorted(self._boards):
            row = self._row(key, end_ms)
            if row is not None:
                closed.setdefault(key[0], []).append(row)
        for source, rows in closed.items():
            held = self._held.setdefault(source, deque(maxlen=_MAX_HELD_BUCKETS))
            held.append((end_ms, rows))
        self._flows.clear()
        # 空いた区切りの行は作らない。推測で埋めないため
        self._end_ms = self._bucket_end(now_ms)

    # {
    #   "責務": {"reset": "接続が切れた取得元の板、未確定の約定、保留した行を捨てる"},
    #   "処理": ["その取得元の板、約定の合計、約定の配信の確認、保留した行を消す"],
    #   "引数": {"source": "取得元"},
    #   "戻り値": [],
    #   "補足": [
    #     "後の受信がない区切りは、切れた後に終わった可能性があるため保存しません",
    #     "板を消すため、同じ区切りで板を受け取り直しても、その区切りは行になりません"
    #   ]
    # }
    def reset(self, source: str) -> None:
        for state in (self._boards, self._flows):
            for key in [key for key in state if key[0] == source]:
                del state[key]
        self._traded = {key for key in self._traded if key[0] != source}
        self._held.pop(source, None)

    # {
    #   "責務": {"_bucket_end": "時刻を含む区切りの終わりを返す"},
    #   "処理": ["区切りの長さで切り捨てて、1つ分を足す。境目ちょうどは次の区切り"],
    #   "引数": {"now_ms": "時刻"},
    #   "戻り値": {"end_ms": "区切りの終わり"}
    # }
    def _bucket_end(self, now_ms: int) -> int:
        return (now_ms // self._interval_ms + 1) * self._interval_ms

    # {
    #   "責務": {"_row": "1銘柄の区切りの行を作る"},
    #   "処理": [
    #     "最初の板の区切り、最後の全体が古い板、片側が空の板はNoneにする",
    #     "値の良い順に上位10段を選ぶ。最良の買値が最良の売値以上ならNoneにする",
    #     "段の合計と約定の合計から行を作る。配信を確かめる前の約定の項目はNoneにする"
    #   ],
    #   "引数": {"key": "(取得元, 銘柄)", "end_ms": "区切りの終わり"},
    #   "戻り値": {"row": "行。作れなければNone"}
    # }
    def _row(self, key: tuple[str, str], end_ms: int) -> BookRow | None:
        board = self._boards[key]
        if board.first_end_ms == end_ms or end_ms - board.snapshot_ms >= self._stale_ms:
            return None
        if not board.bids or not board.asks:
            return None
        # 段が多くても全部を並べ替えない
        bids = heapq.nlargest(10, board.bids)
        asks = heapq.nsmallest(10, board.asks)
        if bids[0] >= asks[0]:
            return None
        bid_sizes = [board.bids[price] for price in bids]
        ask_sizes = [board.asks[price] for price in asks]
        flow = self._flows.get(key, _Flow())
        traded = key in self._traded
        return BookRow(
            source=key[0],
            symbol=key[1],
            ts_ms=end_ms,
            bid=bids[0],
            ask=asks[0],
            bid_size=bid_sizes[0],
            ask_size=ask_sizes[0],
            bid_depth5=sum(bid_sizes[:5]),
            ask_depth5=sum(ask_sizes[:5]),
            bid_depth10=sum(bid_sizes),
            ask_depth10=sum(ask_sizes),
            buy_volume=flow.buy if traded else None,
            sell_volume=flow.sell if traded else None,
            trades=flow.count if traded else None,
            vwap=flow.amount / flow.size if flow.count else None,
        )
