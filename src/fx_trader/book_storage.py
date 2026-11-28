# {
#   "責務": {"book_storage": "板と約定のまとめを、足とは別のSQLiteに保存する"}
# }
import sqlite3
from dataclasses import astuple, fields
from pathlib import Path

from fx_trader.book import BookRow

_SCHEMA = """
CREATE TABLE IF NOT EXISTS book_rows (
    source TEXT NOT NULL, symbol TEXT NOT NULL, ts_ms INTEGER NOT NULL,
    bid REAL NOT NULL, ask REAL NOT NULL, bid_size REAL NOT NULL, ask_size REAL NOT NULL,
    bid_depth5 REAL NOT NULL, ask_depth5 REAL NOT NULL,
    bid_depth10 REAL NOT NULL, ask_depth10 REAL NOT NULL,
    buy_volume REAL, sell_volume REAL, trades INTEGER, vwap REAL,
    PRIMARY KEY (source, symbol, ts_ms)
) WITHOUT ROWID;
"""
# 約定の列のNULLは0ではなく、不明(約定の配信を確かめる前)を表す
# 表の列は、BookRowのフィールドと同じ名前と順にする
_COLUMNS = ", ".join(item.name for item in fields(BookRow))
_PLACEHOLDERS = ", ".join("?" for _ in fields(BookRow))


# {
#   "責務": {"BookStore": "板と約定の記録の1ファイルへの読み書きをまとめる"},
#   "フィールド": {"_db": "SQLiteの接続。作ったスレッドだけで使う"},
#   "処理": ["表を作る", "同じ取得元、銘柄、時刻は1件だけ残して保存する", "期間を指定して読み出す"]
# }
class BookStore:
    # {
    #   "責務": {"__init__": "データベースを開き、表を用意する"},
    #   "処理": ["親フォルダを作る", "接続してWALと待ち時間を設定する", "表を作る"],
    #   "引数": {"path": "SQLiteファイルの場所"},
    #   "戻り値": [],
    #   "副作用": {"ファイル": "データベースを作る"}
    # }
    def __init__(self, path: Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(path, timeout=5.0)
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute("PRAGMA busy_timeout=5000")
        self._db.executescript(_SCHEMA)

    # {
    #   "責務": {"__enter__": "with文で自身を使えるようにする"},
    #   "処理": ["自身を返す"],
    #   "引数": {},
    #   "戻り値": {"store": "自身"}
    # }
    def __enter__(self) -> BookStore:
        return self

    # {
    #   "責務": {"__exit__": "with文の終わりに接続を閉じる"},
    #   "処理": ["接続を閉じる"],
    #   "引数": {"exc": "例外の情報"},
    #   "戻り値": []
    # }
    def __exit__(self, *exc: object) -> None:
        self._db.close()

    # {
    #   "責務": {"insert": "行を保存する。同じ主キーは無視する"},
    #   "処理": ["行がなければ何もしない", "1回のトランザクションで挿入する"],
    #   "引数": {"rows": "保存する行"},
    #   "戻り値": {"count": "新しく保存した件数"},
    #   "エラー": {"sqlite3.Error": "保存の失敗"}
    # }
    def insert(self, rows: list[BookRow]) -> int:
        if not rows:
            return 0
        with self._db:
            cursor = self._db.executemany(
                f"INSERT OR IGNORE INTO book_rows ({_COLUMNS}) VALUES ({_PLACEHOLDERS})",
                [astuple(row) for row in rows],
            )
        return cursor.rowcount

    # {
    #   "責務": {"rows": "1銘柄の期間内の行を、古い順に返す"},
    #   "処理": ["開始以上、終了未満を読み出して、BookRowにする"],
    #   "引数": {"source": "取得元", "symbol": "銘柄", "start_ms": "開始", "end_ms": "終了"},
    #   "戻り値": {"rows": "行の一覧"}
    # }
    def rows(self, source: str, symbol: str, start_ms: int, end_ms: int) -> list[BookRow]:
        cursor = self._db.execute(
            f"SELECT {_COLUMNS} FROM book_rows WHERE source=? AND symbol=?"
            " AND ts_ms>=? AND ts_ms<? ORDER BY ts_ms",
            (source, symbol, start_ms, end_ms),
        )
        return [BookRow(*values) for values in cursor]
