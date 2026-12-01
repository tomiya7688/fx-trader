# {
#   "責務": {"store": "先行遅行の記録を、足の保存先とは別のSQLiteのファイルに保存し、読み出す"},
#   "補足": [
#     "表は先行する側の区切り(ticks)、GMOコインの最良の気配(tops)、GMOコインの約定(fills)です",
#     "板は最良の気配が変わった時だけ保存し、容量を抑えます"
#   ]
# }
import sqlite3
from collections.abc import Iterable
from pathlib import Path

from fx_trader.leadlag.feeds import Fill, Tick, Top

_SCHEMA = """
CREATE TABLE IF NOT EXISTS ticks (
    symbol TEXT NOT NULL, recv_ms INTEGER NOT NULL, exch_ms INTEGER NOT NULL,
    price REAL NOT NULL, buy_qty REAL NOT NULL, sell_qty REAL NOT NULL, count INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS ticks_symbol_recv ON ticks (symbol, recv_ms);
CREATE TABLE IF NOT EXISTS tops (
    symbol TEXT NOT NULL, recv_ms INTEGER NOT NULL, exch_ms INTEGER NOT NULL,
    bid REAL NOT NULL, bid_size REAL NOT NULL, ask REAL NOT NULL, ask_size REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS tops_symbol_recv ON tops (symbol, recv_ms);
CREATE TABLE IF NOT EXISTS fills (
    symbol TEXT NOT NULL, recv_ms INTEGER NOT NULL, exch_ms INTEGER NOT NULL,
    price REAL NOT NULL, size REAL NOT NULL, side TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS fills_symbol_recv ON fills (symbol, recv_ms);
"""


# {
#   "責務": {"LeadLagStore": "先行遅行の記録の保存先"},
#   "フィールド": {
#     "_conn": "SQLiteの接続",
#     "_last_top": "銘柄ごとの、最後に保存した最良の気配(買値, 売値, 数量2つ)"
#   },
#   "処理": ["表を作る", "行をまとめて書く", "期間の行を銘柄ごとに読む"]
# }
class LeadLagStore:
    # {
    #   "責務": {"__init__": "保存先を開き、表を作る"},
    #   "処理": ["親のフォルダを作る", "書き込みの方式をWALにする", "表と索引を作る"],
    #   "引数": {"path": "保存先のファイル"},
    #   "戻り値": [],
    #   "副作用": {"ファイル": "保存先と親のフォルダを作る"}
    # }
    def __init__(self, path: str | Path) -> None:
        target = Path(path)
        if str(target) != ":memory:":
            target.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(target))
        try:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.executescript(_SCHEMA)
        except sqlite3.Error:
            self._conn.close()
            raise
        self._last_top: dict[str, tuple[float, float, float, float]] = {}

    # {
    #   "責務": {"close": "保存先を閉じる"},
    #   "処理": ["接続を閉じる"],
    #   "引数": {},
    #   "戻り値": []
    # }
    def close(self) -> None:
        self._conn.close()

    # {
    #   "責務": {"__enter__": "with文で使えるようにする"},
    #   "処理": ["自分を返す"],
    #   "引数": {},
    #   "戻り値": {"store": "自分"}
    # }
    def __enter__(self) -> LeadLagStore:
        return self

    # {
    #   "責務": {"__exit__": "with文の終わりで閉じる"},
    #   "処理": ["接続を閉じる"],
    #   "引数": {"exc": "例外の情報"},
    #   "戻り値": []
    # }
    def __exit__(self, *exc: object) -> None:
        self.close()

    # {
    #   "責務": {"write": "行をまとめて1回の書き込みで保存する"},
    #   "処理": [
    #     "区切り、気配、約定に分ける",
    #     "気配は、最良の値と数量が前と同じなら捨てる",
    #     "1つの取引で書く"
    #   ],
    #   "引数": {"rows": "保存する行"},
    #   "戻り値": {"count": "保存した行の数"},
    #   "副作用": {"保存先": "行を足す"}
    # }
    def write(self, rows: Iterable[Tick | Top | Fill]) -> int:
        ticks: list[tuple[object, ...]] = []
        tops: list[tuple[object, ...]] = []
        fills: list[tuple[object, ...]] = []
        # 書けた後で覚える。失敗した気配を、次の回で重複と見なさないため
        latest = dict(self._last_top)
        for row in rows:
            if isinstance(row, Tick):
                ticks.append(
                    (
                        row.symbol,
                        row.recv_ms,
                        row.exch_ms,
                        row.price,
                        row.buy_qty,
                        row.sell_qty,
                        row.count,
                    )
                )
            elif isinstance(row, Top):
                key = (row.bid, row.ask, row.bid_size, row.ask_size)
                if latest.get(row.symbol) == key:
                    continue
                latest[row.symbol] = key
                tops.append(
                    (
                        row.symbol,
                        row.recv_ms,
                        row.exch_ms,
                        row.bid,
                        row.bid_size,
                        row.ask,
                        row.ask_size,
                    )
                )
            else:
                fills.append((row.symbol, row.recv_ms, row.exch_ms, row.price, row.size, row.side))
        with self._conn:
            self._conn.executemany("INSERT INTO ticks VALUES (?,?,?,?,?,?,?)", ticks)
            self._conn.executemany("INSERT INTO tops VALUES (?,?,?,?,?,?,?)", tops)
            self._conn.executemany("INSERT INTO fills VALUES (?,?,?,?,?,?)", fills)
        self._last_top = latest
        return len(ticks) + len(tops) + len(fills)

    # {
    #   "責務": {"read_ticks": "先行する側の区切りを、受け取った時刻の順に読む"},
    #   "処理": ["銘柄と期間で絞って読む"],
    #   "引数": {
    #     "symbol": "Binanceの銘柄", "start_ms": "始め(含む)", "end_ms": "終わり(含まない)"
    #   },
    #   "戻り値": {"rows": "(受け取った時刻, 配信元の時刻, 価格)の列"}
    # }
    def read_ticks(self, symbol: str, start_ms: int, end_ms: int) -> list[tuple[int, int, float]]:
        cursor = self._conn.execute(
            "SELECT recv_ms, exch_ms, price FROM ticks WHERE symbol=? AND recv_ms>=? AND recv_ms<?"
            " ORDER BY recv_ms",
            (symbol, start_ms, end_ms),
        )
        return [(int(a), int(b), float(c)) for a, b, c in cursor]

    # {
    #   "責務": {"read_tops": "GMOコインの最良の気配を、受け取った時刻の順に読む"},
    #   "処理": ["銘柄と期間で絞って読む"],
    #   "引数": {
    #     "symbol": "GMOコインの銘柄", "start_ms": "始め(含む)", "end_ms": "終わり(含まない)"
    #   },
    #   "戻り値": {"rows": "(受け取った時刻, 配信元の時刻, 買値, 買値の数量, 売値, 売値の数量)の列"}
    # }
    def read_tops(
        self, symbol: str, start_ms: int, end_ms: int
    ) -> list[tuple[int, int, float, float, float, float]]:
        cursor = self._conn.execute(
            "SELECT recv_ms, exch_ms, bid, bid_size, ask, ask_size FROM tops"
            " WHERE symbol=? AND recv_ms>=? AND recv_ms<? ORDER BY recv_ms",
            (symbol, start_ms, end_ms),
        )
        return [
            (int(a), int(b), float(c), float(d), float(e), float(f)) for a, b, c, d, e, f in cursor
        ]

    # {
    #   "責務": {"span": "記録のある期間を返す"},
    #   "処理": ["気配の表の最初と最後の受け取った時刻を読む"],
    #   "引数": {},
    #   "戻り値": {"span": "(最初, 最後)。記録がなければNone"}
    # }
    def span(self) -> tuple[int, int] | None:
        row = self._conn.execute("SELECT MIN(recv_ms), MAX(recv_ms) FROM tops").fetchone()
        if row is None or row[0] is None:
            return None
        return int(row[0]), int(row[1])

    # {
    #   "責務": {"latency_samples": "配信元の時刻から受け取りまでの遅れを、表ごとに読む"},
    #   "処理": ["受け取った時刻と配信元の時刻の差を読む"],
    #   "引数": {"table": "ticks か tops", "limit": "読む行の上限"},
    #   "戻り値": {"delays": "遅れ(ミリ秒)の列"},
    #   "エラー": {"ValueError": "表の名前が違う"},
    #   "補足": ["手元の時計と配信元の時計のずれを含みます。手元の時計は時刻合わせをしてください"]
    # }
    def latency_samples(self, table: str, limit: int = 200_000) -> list[int]:
        if table not in ("ticks", "tops"):
            raise ValueError(f"表の名前が違います: {table}")
        cursor = self._conn.execute(
            f"SELECT recv_ms - exch_ms FROM {table} ORDER BY rowid DESC LIMIT ?", (limit,)
        )
        return [int(value) for (value,) in cursor]
