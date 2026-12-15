# {
#   "責務": {"live_bars": "板の記録の処理が受信した約定から、記録中の約定の1分足を作って保存する"},
#   "補足": [
#     "学習の入力(価格の保存先の足)とは別のファイルに保存し、学習の入力に混ぜません",
#     "そろった分だけを、仮想取引が使えます。そろわない分の値は使いません"
#   ]
# }
import logging
import sqlite3
import time
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from fx_trader.models import MINUTE_MS
from fx_trader.sources.book_feeds import Trade

LIVE_GRACE_MS = 3_000
# 約定のない分がこの分数を超えて続いた後の分は、そろっていない分にする
LIVE_QUIET_MINUTES = 10
# 確定した分の値を、遅れた約定を足すために覚えておく長さ。行を出した範囲と同じ1日にそろえる
# (短いと、覚えていない分が空から作られ、保存の行が1件分の値に壊れる)
_DONE_KEEP_MS = 86_400_000
# 同じ番号の約定を見分けるために、番号を覚えておく長さ
_SEEN_KEEP_MS = 60 * MINUTE_MS
# 行を出した分の範囲を、遅れた約定のために覚えておく長さ
_EMITTED_KEEP_MS = 86_400_000
# 保存の失敗の後に、書き直すまで空ける秒
_RETRY_S = 10.0
# 保存の失敗のERRORを残す間隔(秒)
_FAILURE_LOG_S = 600.0
# 保存できずに持っておく行の上限
_MAX_PENDING = 100_000
log = logging.getLogger("fx_trader.book")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS live_minutes (
    source TEXT NOT NULL,
    symbol TEXT NOT NULL,
    start_ms INTEGER NOT NULL,
    complete INTEGER NOT NULL,
    trades INTEGER NOT NULL,
    open REAL, high REAL, low REAL, close REAL,
    volume REAL NOT NULL,
    PRIMARY KEY (source, symbol, start_ms)
) WITHOUT ROWID;
"""


# {
#   "責務": {"LiveMinute": "記録中の約定の1分の行を表す"},
#   "フィールド": {
#     "source": "取得元", "symbol": "銘柄", "start_ms": "分の開始(UTCのミリ秒)",
#     "complete": [
#       "そろった分ならTrue。接続の後の最初の約定が分の開始より前に届き、切断がなく、",
#       "遅れた約定と時刻なしの約定がない分"
#     ],
#     "trades": "約定の件数", "open": "始値。約定0件はNone", "high": "高値。約定0件はNone",
#     "low": "安値。約定0件はNone", "close": "終値。約定0件はNone", "volume": "数量の合計"
#   }
# }
@dataclass(frozen=True)
class LiveMinute:
    source: str
    symbol: str
    start_ms: int
    complete: bool
    # 値がNoneの行は、保存の行をそろっていない分に変えるだけの印(値は変えない)
    trades: int | None
    open: float | None
    high: float | None
    low: float | None
    close: float | None
    volume: float | None


# {
#   "責務": {"_Minute": "1分の約定を集める途中の値を表す"},
#   "フィールド": {
#     "trades": "件数", "open": "始値", "high": "高値", "low": "安値", "close": "終値",
#     "volume": "数量の合計", "first": "始値の約定の並びの鍵", "last": "終値の約定の並びの鍵",
#     "complete": "そろった分ならTrue"
#   },
#   "補足": ["並びの鍵は(時刻, 番号, 受信の順)で、executions_to_barsの(時刻, 番号)の順と同じです"]
# }
@dataclass
class _Minute:
    trades: int = 0
    open: float | None = None
    high: float | None = None
    low: float | None = None
    close: float | None = None
    volume: float = 0.0
    first: tuple | None = None
    last: tuple | None = None
    complete: bool = True

    # {
    #   "責務": {"add": "約定を1件足す"},
    #   "処理": ["件数と数量を足す", "高値と安値を更新する", "並びの鍵で始値と終値を選ぶ"],
    #   "引数": {"price": "価格", "size": "数量", "key": "並びの鍵"},
    #   "戻り値": []
    # }
    def add(self, price: float, size: float, key: tuple) -> None:
        self.trades += 1
        self.volume += size
        self.high = price if self.high is None else max(self.high, price)
        self.low = price if self.low is None else min(self.low, price)
        if self.first is None or key < self.first:
            self.first, self.open = key, price
        if self.last is None or key > self.last:
            self.last, self.close = key, price

    # {
    #   "責務": {"row": "保存する行にする"},
    #   "処理": ["値を行にまとめる"],
    #   "引数": {"source": "取得元", "symbol": "銘柄", "start_ms": "分の開始"},
    #   "戻り値": {"row": "LiveMinute"}
    # }
    def row(self, source: str, symbol: str, start_ms: int) -> LiveMinute:
        return LiveMinute(
            source,
            symbol,
            start_ms,
            self.complete,
            self.trades,
            self.open,
            self.high,
            self.low,
            self.close,
            self.volume,
        )


# {
#   "責務": {"_Symbol": "1つの銘柄の、記録中の約定の足の状態を表す"},
#   "フィールド": {
#     "ready": "今の接続で、この銘柄の約定を受信したらTrue",
#     "next_start": "次に確定する分の開始",
#     "pending": "まだ確定していない分の値",
#     "done": "確定して行を出した分の値。遅れた約定を足すために、一定の長さだけ持つ",
#     "revised": "そろっていない分に変わり、次の確定で出し直す分",
#     "emitted": "行を出した分の範囲[開始, 終わり)の一覧。接続ごとに1つ",
#     "seen": "覚えている約定の番号の集合",
#     "seen_order": "覚えた順の(分の開始, 番号)。古いものから捨てる",
#     "quiet": "今の接続で、約定のない分が続いている数"
#   }
# }
@dataclass
class _Symbol:
    ready: bool = False
    next_start: int = 0
    pending: dict[int, _Minute] = field(default_factory=dict)
    done: dict[int, _Minute] = field(default_factory=dict)
    revised: set[int] = field(default_factory=set)
    # 行を出した範囲のうち、値を覚えていない分(そろっていない印だけを保存の行に付ける)
    orphans: set[int] = field(default_factory=set)
    emitted: list[list[int]] = field(default_factory=list)
    seen: set[str] = field(default_factory=set)
    seen_order: deque[tuple[int, str]] = field(default_factory=deque)
    quiet: int = 0


# {
#   "責務": {"_minute": "時刻を含む分の開始を返す"},
#   "処理": ["分の長さで切り捨てる"],
#   "引数": {"ts_ms": "時刻"},
#   "戻り値": {"start_ms": "分の開始"}
# }
def _minute(ts_ms: int) -> int:
    return ts_ms - ts_ms % MINUTE_MS


# {
#   "責務": {"LiveBarBuilder": "受信した約定から、取得元と銘柄ごとに記録中の約定の1分の行を作る"},
#   "フィールド": {
#     "_sources": "取得元ごとの、銘柄の状態", "_order": "受信の順の番号"
#   },
#   "処理": [
#     "約定の時刻は取引先の値を使い、同じ番号は1回だけ数える",
#     "そろった分は、接続の後のその銘柄の最初の約定が分の開始より前に届き、切断がない分にする",
#     "分の終わりから3秒以後に同じ取引先を受信した時に、約定0件の分も含めて行を確定する",
#     "確定の後に届いた約定と、時刻がない約定の分は、そろっていない分にして出し直す",
#     "約定のない分が10分を超えて続いた後の分は、そろっていない分にする"
#   ],
#   "補足": [
#     "最初の約定は銘柄ごとに数えます。購読の送信が銘柄ごとに遅れ、断られる銘柄もあるためです",
#     "最初の約定の分は、受信の時刻と取引先の時刻の遅い方です。",
#     "PCの時計が遅れても、購読の前の分を含めないためです",
#     "約定のない分の上限は、1銘柄の購読だけが黙って止まった時に、",
#     "約定0件の分を長く使わないためです",
#     "そろっていない分は、そろった分に戻しません"
#   ]
# }
class LiveBarBuilder:
    # {
    #   "責務": {"__init__": "状態を空にする"},
    #   "処理": ["状態を空にする"],
    #   "引数": {},
    #   "戻り値": []
    # }
    def __init__(self) -> None:
        self._sources: dict[str, dict[str, _Symbol]] = {}
        self._order = 0

    # {
    #   "責務": {"accept": "受信した約定を1件受け取る"},
    #   "処理": [
    #     "接続の後のその銘柄の最初の約定なら、受信の時刻と約定の時刻の遅い方の、",
    #     "次の分から確定の対象にする",
    #     "時刻がない約定は、受信の時刻の分と3秒前の分を、そろっていない分にする",
    #     "同じ番号の約定は除く",
    #     "確定していない分なら値を足し、行を出した分ならそろっていない分にする"
    #   ],
    #   "引数": {"trade": "約定", "now_ms": "受信した時刻"},
    #   "戻り値": []
    # }
    def accept(self, trade: Trade, now_ms: int) -> None:
        state = self._sources.setdefault(trade.source, {}).setdefault(trade.symbol, _Symbol())
        if not state.ready:
            state.ready = True
            state.quiet = 0
            # PCの時計が取引先より遅れていても、購読の前の約定が抜けた分を含めない
            first_ms = now_ms if trade.ts_ms is None else max(now_ms, trade.ts_ms)
            start = _minute(first_ms) + MINUTE_MS
            # 前の接続で行を出した分は、出し直さない
            if state.emitted:
                start = max(start, state.emitted[-1][1])
            state.next_start = start
            state.emitted.append([start, start])
            state.pending.clear()
        if trade.ts_ms is None:
            # 時刻がない約定は、確定を待つ3秒の間の、前の分の約定かもしれない
            for minute in {_minute(now_ms - LIVE_GRACE_MS), _minute(now_ms)}:
                self._spoil(state, minute, None)
            return
        minute = _minute(trade.ts_ms)
        if trade.trade_id:
            if trade.trade_id in state.seen:
                return
            state.seen.add(trade.trade_id)
            state.seen_order.append((minute, trade.trade_id))
        self._order += 1
        number = int(trade.trade_id) if trade.trade_id.isdigit() else 0
        key = (trade.ts_ms, number, self._order)
        if minute >= state.next_start:
            state.pending.setdefault(minute, _Minute()).add(trade.price, trade.size, key)
        else:
            self._spoil(state, minute, (trade.price, trade.size, key))

    # {
    #   "責務": {"confirm": "取得元の受信で、確定した分と出し直す分の行を返す"},
    #   "処理": [
    #     "そろっていない分に変わった分の行を出す",
    #     "受信を始めた銘柄ごとに、終わりから3秒たった分を、約定0件の分も含めて確定する",
    #     "約定のない分が10分を超えて続けば、その分をそろっていない分にする",
    #     "分を確定した時だけ、古い値と番号を捨てる"
    #   ],
    #   "引数": {"source": "取得元", "now_ms": "その取得元から通知を受信した時刻"},
    #   "戻り値": {"rows": "保存する行"}
    # }
    def confirm(self, source: str, now_ms: int) -> list[LiveMinute]:
        rows = []
        for symbol, state in self._sources.get(source, {}).items():
            for start in sorted(state.revised):
                rows.append(state.done[start].row(source, symbol, start))
            state.revised.clear()
            # 値を覚えていない分は、そろっていない印だけの行にする(値は保存の行のまま残る)
            for start in sorted(state.orphans):
                rows.append(
                    LiveMinute(source, symbol, start, False, None, None, None, None, None, None)
                )
            state.orphans.clear()
            if not state.ready or state.next_start + MINUTE_MS + LIVE_GRACE_MS > now_ms:
                # 通知ごとの処理を軽くするため、分が進まなければ何もしない
                continue
            while state.next_start + MINUTE_MS + LIVE_GRACE_MS <= now_ms:
                start = state.next_start
                minute = state.pending.pop(start, None) or _Minute()
                state.quiet = 0 if minute.trades else state.quiet + 1
                if state.quiet > LIVE_QUIET_MINUTES:
                    # 購読が黙って止まった銘柄を、約定0件と数え続けない
                    minute.complete = False
                rows.append(minute.row(source, symbol, start))
                state.done[start] = minute
                state.next_start += MINUTE_MS
                state.emitted[-1][1] = state.next_start
            _forget(state, now_ms)
        return rows

    # {
    #   "責務": {"reset": "切断した取得元の、確定していない分を捨てる"},
    #   "処理": ["銘柄ごとに受信を始めていない状態にし、確定していない値を捨てる"],
    #   "引数": {"source": "取得元"},
    #   "戻り値": [],
    #   "補足": ["出し直す分と、行を出した分の範囲は残します。次の確定で出し直すためです"]
    # }
    def reset(self, source: str) -> None:
        for state in self._sources.get(source, {}).values():
            state.ready = False
            state.pending.clear()

    # {
    #   "責務": {"_spoil": "1つの分を、そろっていない分にする"},
    #   "処理": [
    #     "確定していない分なら、印を付けて値を足す",
    #     "行を出した分なら、覚えている値に足して、出し直す分にする",
    #     "行を出していない分は使わない"
    #   ],
    #   "引数": {
    #     "state": "銘柄の状態", "minute": "分の開始", "trade": "(価格, 数量, 並びの鍵)かNone"
    #   },
    #   "戻り値": []
    # }
    def _spoil(self, state: _Symbol, minute: int, trade: tuple | None) -> None:
        if state.ready and minute >= state.next_start:
            target = state.pending.setdefault(minute, _Minute())
        elif any(start <= minute < end for start, end in state.emitted):
            # 覚えていない分は空から作らない(遅れた1件だけの行で保存の値を上書きするため)。
            # 保存の行はそろっていない分に印だけ付ける(仕様: 確定の後に届いた約定の分)
            target = state.done.get(minute)
            if target is None:
                state.orphans.add(minute)
                return
            state.revised.add(minute)
        else:
            return
        target.complete = False
        if trade is not None:
            target.add(*trade)


# {
#   "責務": {"_forget": "遅れた約定のために覚えている値を、古いものから捨てる"},
#   "処理": [
#     "確定した分の値と行を出した範囲を、それぞれの長さより古いものから捨てる",
#     "番号は、覚えた順の先頭から古いものを捨てる"
#   ],
#   "引数": {"state": "銘柄の状態", "now_ms": "受信した時刻"},
#   "戻り値": [],
#   "補足": ["分を確定した時だけ呼びます。1分に1回なので、通知の受信を遅らせません"]
# }
def _forget(state: _Symbol, now_ms: int) -> None:
    for start in [start for start in state.done if start < now_ms - _DONE_KEEP_MS]:
        del state.done[start]
    old = now_ms - _SEEN_KEEP_MS
    while state.seen_order and state.seen_order[0][0] < old:
        state.seen.discard(state.seen_order.popleft()[1])
    # 今の接続の範囲は残す
    while len(state.emitted) > 1 and state.emitted[0][1] < now_ms - _EMITTED_KEEP_MS:
        state.emitted.pop(0)


# {
#   "責務": {"LiveBarStore": "記録中の約定の1分の行を、SQLiteの1ファイルに保存して読む"},
#   "フィールド": {
#     "_path": "ファイルの場所", "_timeout": "他の書き込みを待つ秒",
#     "_db": "接続。読み取り専用でファイルがまだなければNone", "_read_only": "読み取り専用ならTrue"
#   },
#   "補足": [
#     "価格の保存先とは別のファイルです。学習の入力に混ぜず、記録の書き込みと競合しないためです"
#   ]
# }
class LiveBarStore:
    # {
    #   "責務": {"__init__": "保存先を開き、表を用意する"},
    #   "処理": ["親フォルダを作る", "接続してWALと待ち時間を設定する", "表を作る"],
    #   "引数": {"path": "ファイルの場所", "busy_timeout_s": "他の書き込みを待つ最大の秒数"},
    #   "戻り値": [],
    #   "副作用": {"ファイル": "保存先を作る"}
    # }
    def __init__(self, path: Path, busy_timeout_s: float = 5.0) -> None:
        self._path = Path(path)
        self._timeout = busy_timeout_s
        self._read_only = False
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._db: sqlite3.Connection | None = sqlite3.connect(self._path, timeout=busy_timeout_s)
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute(f"PRAGMA busy_timeout={int(busy_timeout_s * 1000)}")
        self._db.executescript(_SCHEMA)

    # {
    #   "責務": {"read_only": "保存先を、読み取り専用で開く"},
    #   "処理": ["接続は最初の読み出しまで遅らせる。ファイルと表は作らない"],
    #   "引数": {"path": "ファイルの場所", "busy_timeout_s": "他の書き込みを待つ最大の秒数"},
    #   "戻り値": {"store": "書き込みができないLiveBarStore"},
    #   "補足": ["板の記録の処理が後から始まってファイルを作っても、読めるようにするためです"]
    # }
    @classmethod
    def read_only(cls, path: Path, busy_timeout_s: float = 5.0) -> LiveBarStore:
        store = cls.__new__(cls)
        store._path = Path(path)
        store._timeout = busy_timeout_s
        store._read_only = True
        store._db = None
        return store

    # {
    #   "責務": {"__enter__": "with文で自身を使えるようにする"},
    #   "処理": ["自身を返す"],
    #   "引数": {},
    #   "戻り値": {"store": "自身"}
    # }
    def __enter__(self) -> LiveBarStore:
        return self

    # {
    #   "責務": {"__exit__": "with文の終わりに接続を閉じる"},
    #   "処理": ["closeを呼ぶ"],
    #   "引数": {"exc": "例外の情報"},
    #   "戻り値": []
    # }
    def __exit__(self, *exc: object) -> None:
        self.close()

    # {
    #   "責務": {"close": "接続を閉じる"},
    #   "処理": ["接続があれば閉じる"],
    #   "引数": {},
    #   "戻り値": []
    # }
    def close(self) -> None:
        if self._db is not None:
            self._db.close()
            self._db = None

    # {
    #   "責務": {"upsert": "行を保存する。そろっていない分は、そろった分に戻さない"},
    #   "処理": [
    #     "1回のトランザクションで挿入か更新をする",
    #     "そろったかは、前と新しい値の小さい方にする"
    #   ],
    #   "引数": {"rows": "保存する行"},
    #   "戻り値": {"count": "挿入か更新をした件数"},
    #   "エラー": {"sqlite3.Error": "保存できない。読み取り専用で開いた場合も"}
    # }
    def upsert(self, rows: Sequence[LiveMinute]) -> int:
        db = self._connection()
        if db is None or self._read_only:
            raise sqlite3.OperationalError("読み取り専用の保存先には書けません")
        values = [
            (
                r.source,
                r.symbol,
                r.start_ms,
                int(r.complete),
                r.trades,
                r.open,
                r.high,
                r.low,
                r.close,
                r.volume,
            )
            for r in rows
        ]
        marks = [(r.source, r.symbol, r.start_ms) for r in rows if r.trades is None]
        values = [value for value, r in zip(values, rows, strict=True) if r.trades is not None]
        with db:
            cursor = db.executemany(
                "INSERT INTO live_minutes VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"
                " ON CONFLICT (source, symbol, start_ms) DO UPDATE SET"
                " complete=MIN(live_minutes.complete, excluded.complete),"
                " trades=excluded.trades, open=excluded.open, high=excluded.high,"
                " low=excluded.low, close=excluded.close, volume=excluded.volume",
                values,
            )
            # 印だけの行は、保存の行をそろっていない分にするだけで値は変えない。
            # 同じ再試行に未保存の通常行が混じる場合に印を失わないよう、通常行の保存の後に適用する
            db.executemany(
                "UPDATE live_minutes SET complete=0 WHERE source=? AND symbol=? AND start_ms=?",
                marks,
            )
        return cursor.rowcount

    # {
    #   "責務": {"minutes": "期間内の行を古い順に返す"},
    #   "処理": ["接続がなければ開く。ファイルがなければ空", "開始以上、終了未満を読み出す"],
    #   "引数": {"source": "取得元", "symbol": "銘柄", "start_ms": "開始", "end_ms": "終了"},
    #   "戻り値": {"rows": "行の一覧"},
    #   "エラー": {"sqlite3.Error": "読めない"}
    # }
    def minutes(self, source: str, symbol: str, start_ms: int, end_ms: int) -> list[LiveMinute]:
        db = self._connection()
        if db is None:
            return []
        cursor = db.execute(
            "SELECT start_ms, complete, trades, open, high, low, close, volume FROM live_minutes"
            " WHERE source=? AND symbol=? AND start_ms>=? AND start_ms<? ORDER BY start_ms",
            (source, symbol, start_ms, end_ms),
        )
        return [
            LiveMinute(source, symbol, start, bool(complete), *values)
            for start, complete, *values in cursor
        ]

    # {
    #   "責務": {"_connection": "接続を返す。読み取り専用はここで初めて開く"},
    #   "処理": ["接続があれば返す", "ファイルがなければNone", "読み取り専用の指定で接続する"],
    #   "引数": {},
    #   "戻り値": {"db": "接続かNone"},
    #   "エラー": {"sqlite3.Error": "開けない"}
    # }
    def _connection(self) -> sqlite3.Connection | None:
        if self._db is None and self._read_only and self._path.exists():
            uri = f"{self._path.resolve().as_uri()}?mode=ro"
            self._db = sqlite3.connect(uri, uri=True, timeout=self._timeout)
        return self._db


# {
#   "責務": {"LiveBarWriter": "記録中の約定の行を保存し、失敗しても例外を出さずに後で書き直す"},
#   "フィールド": {
#     "_path": "保存先の場所", "_opener": "保存先を開く関数", "_monotonic": "単調時刻を返す関数",
#     "_retry_s": "失敗の後に書き直すまで空ける秒", "_max_pending": "持っておく行の上限",
#     "_store": "開いた保存先かNone", "_pending": "まだ保存していない行",
#     "_retry_at": "次に書き直せる時刻かNone", "_next_log": "次にERRORを残せる時刻かNone"
#   },
#   "処理": [
#     "保存先は最初の書き込みで開く",
#     "失敗はログに残し、保存先を閉じて、間隔を空けて開き直して書く",
#     "上限を超えた行は、そろった行の古いものから捨てる。そろっていない行は残す"
#   ],
#   "補足": [
#     "板の記録を止めないためです。捨てたそろった分は、仮想取引ではそろっていない分になります",
#     "そろっていない行を捨てると、保存先にそろった行が残り、学習と違う入力を使うため残します"
#   ]
# }
class LiveBarWriter:
    # {
    #   "責務": {"__init__": "書き込みの状態を用意する"},
    #   "処理": ["指定を持つ。保存先はまだ開かない"],
    #   "引数": {
    #     "path": "保存先の場所", "opener": "保存先を開く関数", "monotonic": "単調時刻を返す関数",
    #     "retry_s": "失敗の後に書き直すまで空ける秒", "max_pending": "持っておく行の上限"
    #   },
    #   "戻り値": []
    # }
    def __init__(
        self,
        path: Path,
        *,
        opener: Callable[[Path], LiveBarStore] = LiveBarStore,
        monotonic: Callable[[], float] = time.monotonic,
        retry_s: float = _RETRY_S,
        max_pending: int = _MAX_PENDING,
    ) -> None:
        self._path = Path(path)
        self._opener = opener
        self._monotonic = monotonic
        self._retry_s = retry_s
        self._max_pending = max_pending
        self._store: LiveBarStore | None = None
        self._pending: list[LiveMinute] = []
        self._retry_at: float | None = None
        self._next_log: float | None = None

    # {
    #   "責務": {"write": "行を保存する。失敗しても例外を出さない"},
    #   "処理": [
    #     "行を保存待ちに足す",
    #     "失敗の後の間隔の中なら、上限に合わせて終わる",
    #     "保存先を開いて保存待ちを全部書く。失敗はログに残し、保存先を閉じる"
    #   ],
    #   "引数": {"rows": "保存する行"},
    #   "戻り値": []
    # }
    def write(self, rows: Sequence[LiveMinute]) -> None:
        self._pending.extend(rows)
        if not self._pending:
            return
        now = self._monotonic()
        if self._retry_at is not None and now < self._retry_at:
            self._trim()
            return
        try:
            if self._store is None:
                self._store = self._opener(self._path)
            self._store.upsert(self._pending)
        except (sqlite3.Error, OSError) as error:
            self._failed(error, now)
            return
        if self._retry_at is not None:
            log.warning("記録中の約定の足の保存を再開しました: %d行", len(self._pending))
        self._pending = []
        self._retry_at = None

    # {
    #   "責務": {"close": "保存待ちの行を1回だけ保存して、保存先を閉じる"},
    #   "処理": [
    #     "保存待ちがあれば、書き直しの間隔を待たずに1回書く。そろっていない印を失わないため",
    #     "保存できなければ件数をログに残す",
    #     "保存先を閉じる"
    #   ],
    #   "引数": {},
    #   "戻り値": []
    # }
    def close(self) -> None:
        if self._pending:
            self._retry_at = None
            self.write([])
            if self._pending:
                log.error("記録中の約定の足 %d行を保存できないまま終了します", len(self._pending))
                self._pending = []
        self._release()

    # {
    #   "責務": {"_release": "開いている保存先を閉じる"},
    #   "処理": ["保存先があれば閉じる"],
    #   "引数": {},
    #   "戻り値": []
    # }
    def _release(self) -> None:
        if self._store is not None:
            self._store.close()
            self._store = None

    # {
    #   "責務": {"_failed": "保存の失敗を記録する"},
    #   "処理": [
    #     "保存先を閉じる", "次に書き直す時刻を決める", "間隔を空けてERRORを残す",
    #     "上限に合わせる"
    #   ],
    #   "引数": {"error": "例外", "now": "単調時刻"},
    #   "戻り値": []
    # }
    def _failed(self, error: Exception, now: float) -> None:
        try:
            self._release()
        except sqlite3.Error:
            self._store = None
        self._retry_at = now + self._retry_s
        if self._next_log is None or now >= self._next_log:
            log.error(
                "記録中の約定の足を保存できません。板の記録は続けます: %s: %s", self._path, error
            )
            self._next_log = now + _FAILURE_LOG_S
        self._trim()

    # {
    #   "責務": {"_trim": "保存待ちの行を上限に合わせる"},
    #   "処理": ["上限を超えたら、そろっていない行と新しいそろった行を、元の順のまま残す"],
    #   "引数": {},
    #   "戻り値": []
    # }
    def _trim(self) -> None:
        if len(self._pending) <= self._max_pending:
            return
        spoiled = sum(not row.complete for row in self._pending)
        # 捨てるそろった行の数。古い方から捨てる
        drop = len(self._pending) - max(self._max_pending, spoiled)
        kept = []
        for row in self._pending:
            if row.complete and drop > 0:
                drop -= 1
                continue
            kept.append(row)
        # 順を変えない。同じ分の古い値で新しい値を上書きしないため
        self._pending = kept
