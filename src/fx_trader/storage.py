# {
#   "責務": {"storage": "価格データ、取り込みの状態、予測の試行の記録をSQLiteに保存する"}
# }
import json
import sqlite3
from collections.abc import Iterator
from contextlib import closing
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path

from fx_trader.models import ORIGIN_RANK, Bar, Execution, Quote

_SCHEMA = """
CREATE TABLE IF NOT EXISTS bars (
    source TEXT NOT NULL, symbol TEXT NOT NULL, timeframe TEXT NOT NULL,
    start_ms INTEGER NOT NULL, price_type TEXT NOT NULL,
    open TEXT NOT NULL, high TEXT NOT NULL, low TEXT NOT NULL, close TEXT NOT NULL,
    volume TEXT, origin TEXT NOT NULL, origin_rank INTEGER NOT NULL,
    PRIMARY KEY (source, symbol, timeframe, price_type, start_ms)
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS quotes (
    source TEXT NOT NULL, symbol TEXT NOT NULL, ts_ms INTEGER NOT NULL,
    bid TEXT NOT NULL, ask TEXT NOT NULL,
    PRIMARY KEY (source, symbol, ts_ms)
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS executions (
    source TEXT NOT NULL, symbol TEXT NOT NULL, exec_id INTEGER NOT NULL,
    ts_ms INTEGER NOT NULL, price TEXT NOT NULL, size TEXT NOT NULL,
    PRIMARY KEY (source, symbol, exec_id)
) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS executions_time ON executions (source, symbol, ts_ms);
CREATE TABLE IF NOT EXISTS checkpoints (key TEXT PRIMARY KEY, state TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS import_log (
    source TEXT NOT NULL, symbol TEXT NOT NULL, period TEXT NOT NULL,
    count INTEGER NOT NULL, result TEXT NOT NULL, logged_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS trials (
    id INTEGER PRIMARY KEY AUTOINCREMENT, logged_at TEXT NOT NULL, record TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS holdout_uses (
    version TEXT PRIMARY KEY, symbol TEXT NOT NULL, horizon_min INTEGER NOT NULL,
    period_start_ms INTEGER NOT NULL, period_end_ms INTEGER NOT NULL, used_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS ledger (
    id INTEGER PRIMARY KEY AUTOINCREMENT, kind TEXT NOT NULL, key TEXT NOT NULL,
    logged_at TEXT NOT NULL, record TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS ledger_kind_key ON ledger (kind, key);
CREATE TRIGGER IF NOT EXISTS ledger_no_update BEFORE UPDATE ON ledger
BEGIN SELECT RAISE(ABORT, 'ledger is append-only'); END;
CREATE TRIGGER IF NOT EXISTS ledger_no_delete BEFORE DELETE ON ledger
BEGIN SELECT RAISE(ABORT, 'ledger is append-only'); END;
"""

_TIMEFRAME = "1m"


# {
#   "責務": {"_holdout_key": "最終確認の期間の境目を保存する状態の名前を作る"},
#   "処理": ["市場と時間幅をつなげる"],
#   "引数": {"market": "市場の名前", "horizon_min": "予想の時間幅(分)"},
#   "戻り値": {"key": "状態の名前"}
# }
def _holdout_key(market: str, horizon_min: int) -> str:
    return f"holdout_start:{market}:{horizon_min}"


# 組み合わせの確かめる期間の使用の記録は、市場の名前と衝突しない名前と時間幅0で保存する
_SELECTION_SYMBOL = "portfolio"
_SELECTION_HORIZON_MIN = 0


# {
#   "責務": {"Store": "SQLiteの1ファイルへの読み書きをまとめる"},
#   "フィールド": {"_db": "SQLiteの接続。作ったスレッドだけで使う"},
#   "処理": ["表を作る", "重複と優先順位を守って保存する", "期間を指定して読み出す"]
# }
class Store:
    # {
    #   "責務": {"__init__": "データベースを開き、表を用意する"},
    #   "処理": ["親フォルダを作る", "接続してWALと待ち時間を設定する", "表を作る"],
    #   "引数": {"path": "SQLiteファイルの場所", "busy_timeout_s": "他の書き込みを待つ最大の秒数"},
    #   "戻り値": [],
    #   "副作用": {"ファイル": "データベースを作る"}
    # }
    def __init__(self, path: Path, busy_timeout_s: float = 5.0) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(path, timeout=busy_timeout_s)
        try:
            self._db.execute("PRAGMA journal_mode=WAL")
            self._db.execute(f"PRAGMA busy_timeout={int(busy_timeout_s * 1000)}")
            self._db.executescript(_SCHEMA)
        except sqlite3.Error:
            # 開けなかった接続を残すと、同じプロセスの次の接続にも影響する
            self._db.close()
            raise

    # {
    #   "責務": {"read_only": "データベースを、読み取り専用で開く"},
    #   "処理": [
    #     "読み取り専用の指定で接続する。表の作成と設定の変更はしない",
    #     "開けることを、表の一覧を読んで確かめる"
    #   ],
    #   "引数": {"path": "SQLiteファイルの場所", "busy_timeout_s": "他の書き込みを待つ最大の秒数"},
    #   "戻り値": {"store": "書き込みができないStore"},
    #   "エラー": {"sqlite3.OperationalError": "ファイルがないか開けない"}
    # }
    @classmethod
    def read_only(cls, path: Path, busy_timeout_s: float = 5.0) -> Store:
        store = cls.__new__(cls)
        uri = f"{Path(path).resolve().as_uri()}?mode=ro"
        store._db = sqlite3.connect(uri, uri=True, timeout=busy_timeout_s)
        try:
            store._db.execute("SELECT name FROM sqlite_master LIMIT 1").fetchall()
        except sqlite3.Error:
            store._db.close()
            raise
        return store

    # {
    #   "責務": {"__enter__": "with文で自身を使えるようにする"},
    #   "処理": ["自身を返す"],
    #   "引数": {},
    #   "戻り値": {"store": "自身"}
    # }
    def __enter__(self) -> Store:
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
    #   "処理": ["接続を閉じる"],
    #   "引数": {},
    #   "戻り値": []
    # }
    def close(self) -> None:
        self._db.close()

    # {
    #   "責務": {"insert_quotes": "気配を保存する。同じ主キーは無視する"},
    #   "処理": ["1回のトランザクションで挿入する"],
    #   "引数": {"quotes": "保存する気配"},
    #   "戻り値": {"count": "新しく保存した件数"}
    # }
    def insert_quotes(self, quotes: list[Quote]) -> int:
        rows = [(q.source, q.symbol, q.ts_ms, str(q.bid), str(q.ask)) for q in quotes]
        with self._db:
            cursor = self._db.executemany(
                "INSERT OR IGNORE INTO quotes VALUES (?, ?, ?, ?, ?)", rows
            )
        return cursor.rowcount

    # {
    #   "責務": {"iter_quotes": "期間内の気配を古い順に1件ずつ返す"},
    #   "処理": ["開始以上、終了未満を読み出す", "Quoteに変換して順に返す"],
    #   "引数": {"source": "取得元", "symbol": "銘柄", "start_ms": "開始", "end_ms": "終了"},
    #   "戻り値": {"quotes": "気配の反復子"}
    # }
    def iter_quotes(self, source: str, symbol: str, start_ms: int, end_ms: int) -> Iterator[Quote]:
        cursor = self._db.execute(
            "SELECT ts_ms, bid, ask FROM quotes WHERE source=? AND symbol=?"
            " AND ts_ms>=? AND ts_ms<? ORDER BY ts_ms",
            (source, symbol, start_ms, end_ms),
        )
        for ts, bid, ask in cursor:
            yield Quote(source, symbol, ts, Decimal(bid), Decimal(ask))

    # {
    #   "責務": {"quotes": "期間内の気配を一覧で返す"},
    #   "処理": ["iter_quotesの結果を一覧にする"],
    #   "引数": {"source": "取得元", "symbol": "銘柄", "start_ms": "開始", "end_ms": "終了"},
    #   "戻り値": {"quotes": "気配の一覧"}
    # }
    def quotes(self, source: str, symbol: str, start_ms: int, end_ms: int) -> list[Quote]:
        return list(self.iter_quotes(source, symbol, start_ms, end_ms))

    # {
    #   "責務": {"upsert_bars": "足を保存する。優先が同じか高い場合だけ上書きする"},
    #   "処理": ["1回のトランザクションで挿入か更新をする"],
    #   "引数": {"bars": "保存する足"},
    #   "戻り値": {"count": "挿入か更新をした件数"}
    # }
    def upsert_bars(self, bars: list[Bar]) -> int:
        rows = [
            (
                b.source,
                b.symbol,
                _TIMEFRAME,
                b.start_ms,
                b.price_type,
                str(b.open),
                str(b.high),
                str(b.low),
                str(b.close),
                None if b.volume is None else str(b.volume),
                b.origin,
                ORIGIN_RANK[b.origin],
            )
            for b in bars
        ]
        with self._db:
            cursor = self._db.executemany(
                "INSERT INTO bars VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"
                " ON CONFLICT (source, symbol, timeframe, price_type, start_ms) DO UPDATE SET"
                " open=excluded.open, high=excluded.high, low=excluded.low,"
                " close=excluded.close, volume=excluded.volume, origin=excluded.origin,"
                " origin_rank=excluded.origin_rank"
                " WHERE excluded.origin_rank >= bars.origin_rank",
                rows,
            )
        return cursor.rowcount

    # {
    #   "責務": {"iter_bars": "期間内の足を古い順に1件ずつ返す"},
    #   "処理": [
    #     "開始以上、終了未満を読み出す", "Barに変換して順に返す",
    #     "最後まで読むか反復子を閉じた時に、読み出しを閉じる"
    #   ],
    #   "引数": {
    #     "source": "取得元", "symbol": "銘柄", "price_type": "価格の種類",
    #     "start_ms": "開始", "end_ms": "終了"
    #   },
    #   "戻り値": {"bars": "足の反復子"}
    # }
    def iter_bars(
        self, source: str, symbol: str, price_type: str, start_ms: int, end_ms: int
    ) -> Iterator[Bar]:
        cursor = self._db.execute(
            "SELECT start_ms, open, high, low, close, origin, volume FROM bars"
            " WHERE source=? AND symbol=? AND timeframe=? AND price_type=?"
            " AND start_ms>=? AND start_ms<? ORDER BY start_ms",
            (source, symbol, _TIMEFRAME, price_type, start_ms, end_ms),
        )
        with closing(cursor):
            for start, open_, high, low, close, origin, volume in cursor:
                yield Bar(
                    source,
                    symbol,
                    start,
                    price_type,
                    Decimal(open_),
                    Decimal(high),
                    Decimal(low),
                    Decimal(close),
                    origin,
                    None if volume is None else Decimal(volume),
                )

    # {
    #   "責務": {"latest_quote": "指定の範囲で最新の気配の足の始まりと、中値の終値を返す"},
    #   "処理": [
    #     "買値と売値の足がそろう最新の1分を、新しい順に1件だけ読む",
    #     "下限が指定されていれば、その時刻以降に始まる足だけを読む(下限なしは0以上)"
    #   ],
    #   "引数": {
    #     "source": "取得元", "symbol": "銘柄",
    #     "last_start_ms": "足の開始の上限(含む)",
    #     "first_start_ms": "足の開始の下限(含む)。Noneは下限なし"
    #   },
    #   "戻り値": {"quote": "(足の開始のミリ秒, 中値の終値)。そろう足がなければNone"}
    # }
    def latest_quote(
        self,
        source: str,
        symbol: str,
        last_start_ms: int,
        first_start_ms: int | None = None,
    ) -> tuple[int, float] | None:
        # 足の開始は正の時刻なので、下限なしは0にする
        first = 0 if first_start_ms is None else first_start_ms
        rows = self._db.execute(
            "SELECT b.start_ms, b.close, a.close FROM bars AS b JOIN bars AS a ON a.source=b.source"
            " AND a.symbol=b.symbol AND a.timeframe=b.timeframe AND a.price_type='ask'"
            " AND a.start_ms=b.start_ms WHERE b.source=? AND b.symbol=? AND b.timeframe=?"
            " AND b.price_type='bid' AND b.start_ms<=? AND b.start_ms>=?"
            " ORDER BY b.start_ms DESC LIMIT 1",
            (source, symbol, _TIMEFRAME, last_start_ms, first),
        ).fetchall()
        if not rows:
            return None
        start, bid, ask = rows[0]
        return int(start), float(Decimal(bid) + Decimal(ask)) / 2

    # {
    #   "責務": {"bars": "期間内の足を一覧で返す"},
    #   "処理": ["iter_barsの結果を一覧にする"],
    #   "引数": {
    #     "source": "取得元", "symbol": "銘柄", "price_type": "価格の種類",
    #     "start_ms": "開始", "end_ms": "終了"
    #   },
    #   "戻り値": {"bars": "足の一覧"}
    # }
    def bars(
        self, source: str, symbol: str, price_type: str, start_ms: int, end_ms: int
    ) -> list[Bar]:
        return list(self.iter_bars(source, symbol, price_type, start_ms, end_ms))

    # {
    #   "責務": {"bar_time_range": "指定の時刻より前の足の、最初と最後の開始時刻を返す"},
    #   "処理": ["最小と最大の開始時刻を調べる"],
    #   "引数": {
    #     "source": "取得元", "symbol": "銘柄", "price_type": "価格の種類",
    #     "end_ms": "終了(含まない)"
    #   },
    #   "戻り値": {"range": "(最初, 最後)。足がなければNone"}
    # }
    def bar_time_range(
        self, source: str, symbol: str, price_type: str, end_ms: int
    ) -> tuple[int, int] | None:
        first, last = self._db.execute(
            "SELECT MIN(start_ms), MAX(start_ms) FROM bars"
            " WHERE source=? AND symbol=? AND timeframe=? AND price_type=?"
            " AND start_ms>=0 AND start_ms<?",
            (source, symbol, _TIMEFRAME, price_type, end_ms),
        ).fetchone()
        return None if first is None else (first, last)

    # {
    #   "責務": {"save_executions": "約定と取り込みの状態を同時に保存する"},
    #   "処理": ["約定を挿入する", "状態を保存する", "失敗した場合は両方を取り消す"],
    #   "引数": {"rows": "約定", "checkpoint_key": "状態の名前", "state": "JSONにできる状態"},
    #   "戻り値": {"count": "新しく保存した約定の件数"}
    # }
    def save_executions(self, rows: list[Execution], checkpoint_key: str, state: dict) -> int:
        values = [(e.source, e.symbol, e.exec_id, e.ts_ms, str(e.price), str(e.size)) for e in rows]
        with self._db:
            cursor = self._db.executemany(
                "INSERT OR IGNORE INTO executions VALUES (?, ?, ?, ?, ?, ?)", values
            )
            self._write_checkpoint(checkpoint_key, state)
        return cursor.rowcount

    # {
    #   "責務": {"executions": "期間内の約定を時刻と番号の順に返す"},
    #   "処理": ["開始以上、終了未満を読み出す"],
    #   "引数": {"source": "取得元", "symbol": "銘柄", "start_ms": "開始", "end_ms": "終了"},
    #   "戻り値": {"rows": "約定の一覧"}
    # }
    def executions(self, source: str, symbol: str, start_ms: int, end_ms: int) -> list[Execution]:
        cursor = self._db.execute(
            "SELECT exec_id, ts_ms, price, size FROM executions WHERE source=? AND symbol=?"
            " AND ts_ms>=? AND ts_ms<? ORDER BY ts_ms, exec_id",
            (source, symbol, start_ms, end_ms),
        )
        return [
            Execution(source, symbol, exec_id, ts, Decimal(price), Decimal(size))
            for exec_id, ts, price, size in cursor
        ]

    # {
    #   "責務": {"execution_time_range": "保存済みの約定の最初と最後の時刻を返す"},
    #   "処理": ["最小と最大の時刻を調べる"],
    #   "引数": {"source": "取得元", "symbol": "銘柄"},
    #   "戻り値": {"range": "(最初, 最後)。約定がなければNone"}
    # }
    def execution_time_range(self, source: str, symbol: str) -> tuple[int, int] | None:
        first, last = self._db.execute(
            "SELECT MIN(ts_ms), MAX(ts_ms) FROM executions WHERE source=? AND symbol=?",
            (source, symbol),
        ).fetchone()
        return None if first is None else (first, last)

    # {
    #   "責務": {"load_checkpoint": "取り込みの状態を読み出す"},
    #   "処理": ["名前で読み出してJSONから戻す"],
    #   "引数": {"key": "状態の名前"},
    #   "戻り値": {"state": "状態。なければNone"}
    # }
    def load_checkpoint(self, key: str) -> dict | None:
        row = self._db.execute("SELECT state FROM checkpoints WHERE key=?", (key,)).fetchone()
        return None if row is None else json.loads(row[0])

    # {
    #   "責務": {"save_checkpoint": "取り込みの状態を保存する"},
    #   "処理": ["トランザクションで上書きする"],
    #   "引数": {"key": "状態の名前", "state": "JSONにできる状態"},
    #   "戻り値": []
    # }
    def save_checkpoint(self, key: str, state: dict) -> None:
        with self._db:
            self._write_checkpoint(key, state)

    # {
    #   "責務": {"log_import": "取り込みの結果を履歴に追加する"},
    #   "処理": ["現在の日時を付けて追加する"],
    #   "引数": {
    #     "source": "取得元", "symbol": "銘柄", "period": "対象の期間",
    #     "count": "件数", "result": "結果"
    #   },
    #   "戻り値": []
    # }
    def log_import(self, source: str, symbol: str, period: str, count: int, result: str) -> None:
        now = datetime.now(UTC).isoformat(timespec="seconds")
        with self._db:
            self._db.execute(
                "INSERT INTO import_log VALUES (?, ?, ?, ?, ?, ?)",
                (source, symbol, period, count, result, now),
            )

    # {
    #   "責務": {"import_log": "取り込みの履歴を古い順に返す"},
    #   "処理": ["全件を読み出す"],
    #   "引数": {},
    #   "戻り値": {"rows": "(取得元, 銘柄, 期間, 件数, 結果, 日時)の一覧"}
    # }
    def import_log(self) -> list[tuple]:
        return self._db.execute("SELECT * FROM import_log ORDER BY rowid").fetchall()

    # {
    #   "責務": {"save_trial": "予測の試行を1件記録する"},
    #   "処理": ["記録をJSONにする", "現在の日時を付けて追加する"],
    #   "引数": {"record": "JSONにできる試行の内容。idとlogged_atは保存先が決めるので無視する"},
    #   "戻り値": {"id": "試行の番号。記録の順に大きくなる"},
    #   "エラー": {"TypeError": "JSONにできない値がある"}
    # }
    def save_trial(self, record: dict) -> int:
        body = {key: value for key, value in record.items() if key not in ("id", "logged_at")}
        text = json.dumps(body)
        now = datetime.now(UTC).isoformat(timespec="seconds")
        with self._db:
            cursor = self._db.execute(
                "INSERT INTO trials (logged_at, record) VALUES (?, ?)", (now, text)
            )
        return cursor.lastrowid

    # {
    #   "責務": {"append_ledger": "記録の行を、1回のトランザクションで追記する"},
    #   "処理": ["現在の日時を付けて、順に追加する。途中で失敗したら、全部を取り消す"],
    #   "引数": {"rows": "(種類, 同じ記録を表す鍵, JSONにできる内容)の一覧"},
    #   "戻り値": {"ids": "行の番号。追記の順に大きくなる"},
    #   "エラー": {"TypeError": "JSONにできない値がある"}
    # }
    def append_ledger(self, rows: list[tuple[str, str, dict]]) -> list[int]:
        now = datetime.now(UTC).isoformat(timespec="milliseconds")
        ids = []
        with self._db:
            for kind, key, body in rows:
                cursor = self._db.execute(
                    "INSERT INTO ledger (kind, key, logged_at, record) VALUES (?, ?, ?, ?)",
                    (kind, key, now, json.dumps(body)),
                )
                ids.append(cursor.lastrowid)
        return ids

    # {
    #   "責務": {"ledger_rows": "記録の行を、追記した順に返す"},
    #   "処理": ["種類を指定して、番号の順に読み出す"],
    #   "引数": {"kind": "記録の種類"},
    #   "戻り値": {"rows": "(行の番号, 鍵, 追記の日時, 内容)の一覧"}
    # }
    def ledger_rows(self, kind: str) -> list[tuple[int, str, str, dict]]:
        cursor = self._db.execute(
            "SELECT id, key, logged_at, record FROM ledger WHERE kind=? ORDER BY id", (kind,)
        )
        return [(row_id, key, at, json.loads(text)) for row_id, key, at, text in cursor]

    # {
    #   "責務": {"trials": "予測の試行を記録した順に返す"},
    #   "処理": ["全件を読み出してJSONから戻し、番号と日時を加える"],
    #   "引数": {},
    #   "戻り値": {"records": "保存した内容にidとlogged_at(UTCのISO 8601)を加えた一覧"}
    # }
    def trials(self) -> list[dict]:
        cursor = self._db.execute("SELECT id, logged_at, record FROM trials ORDER BY id")
        return [
            {**json.loads(record), "id": number, "logged_at": logged_at}
            for number, logged_at, record in cursor
        ]

    # {
    #   "責務": {"holdout_boundary": "保存した最終確認の期間の境目を返す"},
    #   "処理": ["状態の表から読み出す"],
    #   "引数": {"market": "市場の名前", "horizon_min": "予想の時間幅(分)"},
    #   "戻り値": {"start_ms": "境目。保存していなければNone"}
    # }
    def holdout_boundary(self, market: str, horizon_min: int) -> int | None:
        state = self.load_checkpoint(_holdout_key(market, horizon_min))
        return None if state is None else state["start_ms"]

    # {
    #   "責務": {"claim_holdout": "版と期間が未使用の場合だけ、最終確認に使ったと記録する"},
    #   "処理": [
    #     "書き込みを予約して、調べてから追加するまで別の処理が変えないようにする",
    #     "境目が保存されていて、期間が境目以降に始まるか調べる",
    #     "同じ版の記録がないか調べる",
    #     "同じ市場と時間幅に、新しい期間の開始より後で終わる記録がないか調べて追加する"
    #   ],
    #   "引数": {
    #     "version": "確認する版", "market": "市場の名前", "horizon_min": "予想の時間幅(分)",
    #     "period_start_ms": "期間の開始(含む)", "period_end_ms": "期間の終了(含まない)"
    #   },
    #   "戻り値": {"claimed": "記録できたらTrue。使えない版か期間ならFalse"},
    #   "副作用": {"データベース": "使った版と期間を追加する"},
    #   "補足": ["symbolの列には市場の名前を保存します"]
    # }
    def claim_holdout(
        self,
        version: str,
        market: str,
        horizon_min: int,
        period_start_ms: int,
        period_end_ms: int,
    ) -> bool:
        now = datetime.now(UTC).isoformat(timespec="seconds")
        with self._db:
            self._db.execute("BEGIN IMMEDIATE")
            boundary = self.holdout_boundary(market, horizon_min)
            if boundary is None or period_start_ms < boundary:
                return False
            cursor = self._db.execute(
                "INSERT INTO holdout_uses SELECT ?, ?, ?, ?, ?, ? WHERE NOT EXISTS ("
                "SELECT 1 FROM holdout_uses WHERE version=? OR"
                " (symbol=? AND horizon_min=? AND period_end_ms>?))",
                (
                    version,
                    market,
                    horizon_min,
                    period_start_ms,
                    period_end_ms,
                    now,
                    version,
                    market,
                    horizon_min,
                    period_start_ms,
                ),
            )
        return cursor.rowcount == 1

    # {
    #   "責務": {"claim_selection_period": "確かめる期間の使用を、鍵と期間ごとに1回だけ記録する"},
    #   "処理": [
    #     "書き込みを予約して、調べてから追加するまで別の処理が変えないようにする",
    #     "同じ鍵の記録と期間が重なれば追加しない（終わりは実行で変わるため名前では判定しない）",
    #     "なければ、市場の名前の代わりに組み合わせの名前で追加する"
    #   ],
    #   "引数": {
    #     "key": "組み合わせの鍵(portfolio:で始まり、版の名前と衝突しない)",
    #     "period_start_ms": "確かめる期間の開始(含む)",
    #     "period_end_ms": "確かめる期間の終了(含まない)"
    #   },
    #   "戻り値": {"claimed": "記録できたらTrue。同じ鍵で期間が重なる記録があればFalse"},
    #   "副作用": {"データベース": "使った鍵と期間を追加する"},
    #   "補足": [
    #     "symbolには組み合わせの名前を入れるため、市場と時間幅の境目の計算には入りません",
    #     "同じ鍵で期間が重ならなければ、別の期間として記録できます"
    #   ]
    # }
    def claim_selection_period(self, key: str, period_start_ms: int, period_end_ms: int) -> bool:
        start, end = int(period_start_ms), int(period_end_ms)
        now = datetime.now(UTC).isoformat(timespec="seconds")
        # 終わりは読んだデータで決まり実行のたびに変わるため、名前ではなく期間の重なりで判定する
        name = f"{key}@{start}-{end}"
        with self._db:
            self._db.execute("BEGIN IMMEDIATE")
            used = self._db.execute(
                "SELECT period_start_ms, period_end_ms FROM holdout_uses"
                " WHERE symbol=? AND horizon_min=? AND substr(version, 1, ?)=?",
                (_SELECTION_SYMBOL, _SELECTION_HORIZON_MIN, len(key), key),
            ).fetchall()
            if any(old_start < end and old_end > start for old_start, old_end in used):
                return False
            cursor = self._db.execute(
                "INSERT INTO holdout_uses SELECT ?, ?, ?, ?, ?, ? WHERE NOT EXISTS ("
                "SELECT 1 FROM holdout_uses WHERE version=?)",
                (name, _SELECTION_SYMBOL, _SELECTION_HORIZON_MIN, start, end, now, name),
            )
        return cursor.rowcount == 1

    # {
    #   "責務": {"advance_holdout_boundary": "最終確認の期間の境目を読み、必要な場合だけ書く"},
    #   "処理": [
    #     "書き込みを予約してから、保存した境目を読む",
    #     "データが古ければ、何も書かずに終える",
    #     "境目がなければ候補を境目にする。候補が下限より前なら何も保存せずに終える",
    #     "使用の記録がなく、候補が境目より指定の幅を超えて新しければ、候補に進める",
    #     "境目より後まで使い済みなら、使った期間の終わりと候補の後の方にする",
    #     "新しい値の場合は状態の表に保存する"
    #   ],
    #   "引数": {
    #     "market": "市場の名前", "horizon_min": "予想の時間幅(分)",
    #     "candidate_ms": "今のデータから求めた境目の候補",
    #     "earliest_ms": "最初の境目にできる最も古い時刻",
    #     "fresh": "データが新しければTrue。Falseなら境目を作らず、動かさない",
    #     "move_after_ms": "使用の記録がない境目を進めるのに必要な、候補との差(この値を超える)"
    #   },
    #   "戻り値": [
    #     "呼び出し前の境目。なければNone",
    #     "呼び出し後の境目。最初の境目を保存できない場合はNone"
    #   ],
    #   "副作用": {"データベース": "境目を保存する"},
    #   "補足": ["読み出しから保存まで、1つの書き込みトランザクションで行います"]
    # }
    def advance_holdout_boundary(
        self,
        market: str,
        horizon_min: int,
        candidate_ms: int,
        earliest_ms: int,
        *,
        fresh: bool,
        move_after_ms: int,
    ) -> tuple[int | None, int | None]:
        key = _holdout_key(market, horizon_min)
        with self._db:
            # 読んでから書くまでの間に、別の処理が境目や使用の記録を変えないようにする
            self._db.execute("BEGIN IMMEDIATE")
            previous = self.holdout_boundary(market, horizon_min)
            if not fresh or (previous is None and candidate_ms < earliest_ms):
                return previous, previous
            start_ms = candidate_ms if previous is None else previous
            used_until = self._db.execute(
                "SELECT MAX(period_end_ms) FROM holdout_uses WHERE symbol=? AND horizon_min=?",
                (market, horizon_min),
            ).fetchone()[0]
            if used_until is not None:
                if used_until > start_ms:
                    start_ms = max(used_until, candidate_ms)
            elif candidate_ms - start_ms > move_after_ms:
                # 差が正の場合だけなので、境目は後ろに戻らない
                start_ms = candidate_ms
            if start_ms != previous:
                self._write_checkpoint(key, {"start_ms": start_ms})
        return previous, start_ms

    # {
    #   "責務": {"_write_checkpoint": "開いているトランザクション内で状態を書く"},
    #   "処理": ["JSONにして上書きする"],
    #   "引数": {"key": "状態の名前", "state": "JSONにできる状態"},
    #   "戻り値": [],
    #   "エラー": {"TypeError": "JSONにできない値がある"}
    # }
    def _write_checkpoint(self, key: str, state: dict) -> None:
        self._db.execute(
            "INSERT OR REPLACE INTO checkpoints VALUES (?, ?)", (key, json.dumps(state))
        )
