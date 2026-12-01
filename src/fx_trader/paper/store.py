# {
#   "責務": {"paper.store": "仮想取引の記録を、追記だけでSQLiteの別のファイルに保存する"},
#   "補足": [
#     "行を書き直す文と消す文は持ちません。訂正はcorrectionsに別の行で残します",
#     "金額と価格はDecimalで受け取り、文字列で保存します",
#     "注文と取引は、口座、版、予測の時刻、注文の種類の組で参照します",
#     "予測と注文は、入力の最後の約定の足(trade_ms)と、気配の足が混じるか(quote_tail)を持ちます",
#     "exit_statesは追いかける決済の状態、marksは持ち越した建玉の日ごとの評価と費用です",
#     "取引と評価の日の索引は、書ける接続で開いた時に、保存済みのファイルにも作ります",
#     "入力を読まなかった予測は、どちらも空です",
#     "書くのは常駐の処理1つだけです。分析のレポートはread_onlyで開いて読みます"
#   ]
# }
import json
import sqlite3
from collections.abc import Iterator, Mapping, Sequence
from contextlib import closing
from dataclasses import dataclass, field
from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

from fx_trader.config import UnrecoverableError
from fx_trader.predict.sessions import trading_day
from fx_trader.storage import Store

# 残すバックアップの数。毎日の写しがドライブを埋めないようにする
_KEPT_BACKUPS = 7
# 終わっていない注文を探す期間。1日後の建玉は、決済の時刻に足がなくても4日後には
# 決済するので、最後に処理した分より前のこの期間より古い注文は調べない
_OPEN_SPAN_MS = 8 * 86_400_000

_SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT, started_ms INTEGER NOT NULL,
    code_version TEXT NOT NULL, settings TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS predictions (
    run_id INTEGER NOT NULL, version TEXT NOT NULL, pred_ms INTEGER NOT NULL,
    source TEXT NOT NULL, symbol TEXT NOT NULL, horizon_min INTEGER NOT NULL,
    direction INTEGER, confidence REAL, ev REAL, cost REAL, entry INTEGER,
    stop_width REAL, atr REAL, status TEXT NOT NULL, reason TEXT,
    trade_ms INTEGER, quote_tail INTEGER,
    UNIQUE (version, pred_ms)
);
CREATE INDEX IF NOT EXISTS predictions_time ON predictions (pred_ms);
CREATE TABLE IF NOT EXISTS orders (
    run_id INTEGER NOT NULL, account TEXT NOT NULL, version TEXT NOT NULL,
    pred_ms INTEGER NOT NULL, kind TEXT NOT NULL, source TEXT NOT NULL, symbol TEXT NOT NULL,
    direction INTEGER NOT NULL, type TEXT NOT NULL, limit_price TEXT, signal_price TEXT,
    quantity TEXT, amount TEXT, margin TEXT, risk TEXT, rate TEXT,
    first_ms INTEGER, expires_ms INTEGER, release_ms INTEGER,
    stop_width TEXT, target_offset TEXT, horizon_min INTEGER, asset TEXT, grp TEXT,
    sized_by TEXT, decided_ms INTEGER, trade_ms INTEGER, quote_tail INTEGER,
    atr TEXT, trail_start_atr TEXT, trail_gap_atr TEXT, repredict INTEGER,
    UNIQUE (account, version, pred_ms, kind)
);
CREATE INDEX IF NOT EXISTS orders_time ON orders (pred_ms);
CREATE INDEX IF NOT EXISTS orders_account_time ON orders (account, pred_ms);
CREATE TABLE IF NOT EXISTS order_events (
    run_id INTEGER NOT NULL, account TEXT NOT NULL, version TEXT NOT NULL,
    pred_ms INTEGER NOT NULL, kind TEXT NOT NULL, status TEXT NOT NULL,
    ts_ms INTEGER NOT NULL, price TEXT, reason TEXT,
    UNIQUE (account, version, pred_ms, kind, status)
);
CREATE TABLE IF NOT EXISTS trades (
    run_id INTEGER NOT NULL, account TEXT NOT NULL, version TEXT NOT NULL,
    pred_ms INTEGER NOT NULL, source TEXT NOT NULL, symbol TEXT NOT NULL,
    direction INTEGER NOT NULL, quantity TEXT NOT NULL,
    entry_ms INTEGER NOT NULL, exit_ms INTEGER NOT NULL,
    entry_price TEXT NOT NULL, exit_price TEXT NOT NULL,
    fee_yen TEXT NOT NULL, pnl_yen TEXT NOT NULL, reason TEXT NOT NULL,
    exit_day INTEGER NOT NULL,
    UNIQUE (account, version, pred_ms)
);
CREATE INDEX IF NOT EXISTS trades_account_day ON trades (account, exit_day);
CREATE INDEX IF NOT EXISTS trades_exit_day ON trades (exit_day);
CREATE TABLE IF NOT EXISTS exit_states (
    run_id INTEGER NOT NULL, account TEXT NOT NULL, version TEXT NOT NULL,
    pred_ms INTEGER NOT NULL, ts_ms INTEGER NOT NULL,
    best_quote TEXT, trail_level TEXT, hit TEXT,
    UNIQUE (account, version, pred_ms, ts_ms)
);
CREATE TABLE IF NOT EXISTS marks (
    run_id INTEGER NOT NULL, account TEXT NOT NULL, version TEXT NOT NULL,
    pred_ms INTEGER NOT NULL, kind TEXT NOT NULL, day INTEGER NOT NULL, ts_ms INTEGER NOT NULL,
    price TEXT, days INTEGER, amount_yen TEXT NOT NULL,
    UNIQUE (account, version, pred_ms, kind, day)
);
CREATE INDEX IF NOT EXISTS marks_day ON marks (day);
CREATE INDEX IF NOT EXISTS marks_account_day ON marks (account, day);
CREATE TABLE IF NOT EXISTS daily (
    run_id INTEGER NOT NULL, account TEXT NOT NULL, day INTEGER NOT NULL,
    status TEXT NOT NULL, reason TEXT, start_balance_yen TEXT NOT NULL,
    realized_yen TEXT NOT NULL, trades INTEGER NOT NULL, close_all_ms INTEGER NOT NULL,
    UNIQUE (account, day)
);
CREATE TABLE IF NOT EXISTS progress (
    run_id INTEGER NOT NULL, minute_ms INTEGER NOT NULL, live INTEGER NOT NULL,
    cursors TEXT NOT NULL,
    UNIQUE (minute_ms)
);
CREATE TABLE IF NOT EXISTS corrections (
    id INTEGER PRIMARY KEY AUTOINCREMENT, run_id INTEGER NOT NULL,
    table_name TEXT NOT NULL, row_key TEXT NOT NULL, reason TEXT NOT NULL,
    new_value TEXT NOT NULL
);
"""

# 表ごとの、同じ行とみなす列の組
_KEYS = {
    "predictions": ("version", "pred_ms"),
    "orders": ("account", "version", "pred_ms", "kind"),
    "order_events": ("account", "version", "pred_ms", "kind", "status"),
    "trades": ("account", "version", "pred_ms"),
    "exit_states": ("account", "version", "pred_ms", "ts_ms"),
    "marks": ("account", "version", "pred_ms", "kind", "day"),
    "daily": ("account", "day"),
    "progress": ("minute_ms",),
    "corrections": (),
}
# 金額と価格の列。Decimalだけを受け取り、文字列で保存する
_DECIMAL_COLUMNS = frozenset(
    (
        "limit_price",
        "signal_price",
        "quantity",
        "amount",
        "margin",
        "risk",
        "rate",
        "stop_width",
        "target_offset",
        "price",
        "entry_price",
        "exit_price",
        "fee_yen",
        "pnl_yen",
        "start_balance_yen",
        "realized_yen",
        "atr",
        "trail_start_atr",
        "trail_gap_atr",
        "best_quote",
        "trail_level",
        "hit",
        "amount_yen",
    )
)
# 予測の表の同じ名前の列は、模型の出力の小数
_FLOAT_TABLES = frozenset(("predictions",))
# JSONの文字列にして保存する列
_JSON_COLUMNS = frozenset(("cursors", "new_value"))
# 終わっていない建ての注文を選ぶ条件
_UNRESOLVED = (
    "o.kind='open' AND NOT EXISTS (SELECT 1 FROM trades t WHERE t.account=o.account"
    " AND t.version=o.version AND t.pred_ms=o.pred_ms)"
    " AND NOT EXISTS (SELECT 1 FROM order_events e WHERE e.account=o.account"
    " AND e.version=o.version AND e.pred_ms=o.pred_ms AND e.kind=o.kind"
    " AND e.status IN ('cancelled', 'rejected'))"
)


# {
#   "責務": {"ConflictError": "同じ組の行が、違う内容で保存済みであることを表す"},
#   "フィールド": {}
# }
class ConflictError(Exception):
    pass


# {
#   "責務": {"SchemaError": "記録のファイルの表に列が足りず、使えないことを表す"},
#   "フィールド": {},
#   "補足": ["直すまで同じ失敗になるので、常駐を再開しません"]
# }
class SchemaError(UnrecoverableError):
    pass


# {
#   "責務": {"Row": "追記する1行を保持する"},
#   "フィールド": {"table": "表の名前", "values": "列の名前と値。run_idは入れない"}
# }
@dataclass(frozen=True)
class Row:
    table: str
    values: Mapping[str, Any]


# {
#   "責務": {"AccountState": "追記から組み立て直した、1つの口座の状態を保持する"},
#   "フィールド": {
#     "pending": "約定していない建ての注文",
#     "positions": "建玉。entry_ms、entry_price、追いかける決済の最後の状態、評価と費用を持つ",
#     "cancelled": "取り消したが、枠をまだ返していない注文",
#     "realized": "決済の取引日ごとの確定損益(円)", "trade_counts": "決済の取引日ごとの取引数",
#     "last_bars": "価格のキーごとの、最後に処理した足。常駐の処理が価格から足す",
#     "cursors": "価格のキーごとの、最後に処理した足の開始。常駐の処理が足す",
#     "earlier": "決済の取引日ごとの、確定損益のうち前の日の評価と費用にした分(円)",
#     "signals": "予想し直して決済する版の、予測の時刻と(向き, 期待値)",
#     "previous_bars": "価格のキーごとの、最後に処理した足の1分前の足。常駐の処理が価格から足す",
#     "closed_day": "日の記録がある最後の取引日。なければNone",
#     "parts": "決済の取引日ごとの、(版, 予測の時刻)ごとの確定損益から前の日の分を引いた値"
#   }
# }
@dataclass
class AccountState:
    pending: list[dict[str, Any]] = field(default_factory=list)
    positions: list[dict[str, Any]] = field(default_factory=list)
    cancelled: list[dict[str, Any]] = field(default_factory=list)
    realized: dict[int, Decimal] = field(default_factory=dict)
    trade_counts: dict[int, int] = field(default_factory=dict)
    last_bars: dict[str, Any] = field(default_factory=dict)
    cursors: dict[str, int] = field(default_factory=dict)
    earlier: dict[int, Decimal] = field(default_factory=dict)
    signals: dict[str, dict[int, tuple[int, float]]] = field(default_factory=dict)
    previous_bars: dict[str, Any] = field(default_factory=dict)
    closed_day: int | None = None
    parts: dict[int, dict[tuple[str, int], Decimal]] = field(default_factory=dict)


# {
#   "責務": {"open_market_readonly": "価格の保存先を、読み取り専用で開く"},
#   "処理": ["読み取り専用のStoreを作る"],
#   "引数": {"path": "価格のSQLiteファイル"},
#   "戻り値": {"store": "書き込みができないStore"},
#   "エラー": {"sqlite3.OperationalError": "ファイルがないか開けない"}
# }
def open_market_readonly(path: Path) -> Store:
    return Store.read_only(path)


# {
#   "責務": {"_table_columns": "接続先の表ごとの列の名前を返す"},
#   "処理": ["表の名前を調べて、表ごとに列を調べる"],
#   "引数": {"db": "接続"},
#   "戻り値": {"columns": "表の名前と列の名前の集合"}
# }
def _table_columns(db: sqlite3.Connection) -> dict[str, set[str]]:
    tables = db.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
    return {
        name: {item[1] for item in db.execute(f"PRAGMA table_info({name})")} for (name,) in tables
    }


# {
#   "責務": {"_check_columns": "保存済みの表に、今の形の列が全部あるか調べる"},
#   "処理": [
#     "ファイルがなければ何もしない",
#     "今の形の表をメモリに作り、ファイルを読み取り専用で開いて、両方にある表の列を比べる"
#   ],
#   "引数": {"path": "SQLiteファイルの場所", "busy_timeout_s": "他の接続を待つ最大の秒数"},
#   "戻り値": [],
#   "エラー": {"SchemaError": "列が足りない", "sqlite3.Error": "ファイルを読めない"},
#   "補足": ["ない表は後で作るので、調べません。ファイルの中身は変えません"]
# }
def _check_columns(path: Path, busy_timeout_s: float) -> None:
    if not path.exists():
        return
    with closing(sqlite3.connect(":memory:")) as db:
        db.executescript(_SCHEMA)
        expected = _table_columns(db)
    uri = f"{path.resolve().as_uri()}?mode=ro"
    # 書き足しのファイルがなければ本体で全部なので、補助のファイルを作らない開き方にする
    if not path.with_name(path.name + "-wal").exists():
        uri += "&immutable=1"
    with closing(sqlite3.connect(uri, uri=True, timeout=busy_timeout_s)) as db:
        saved = _table_columns(db)
    missing = [
        f"{table}({', '.join(sorted(expected[table] - saved[table]))})"
        for table in sorted(expected.keys() & saved.keys())
        if expected[table] - saved[table]
    ]
    if missing:
        raise SchemaError(
            f"仮想取引の記録の形が古いため使えません: {path}。足りない列: {'、'.join(missing)}。"
            "このファイルを、同じ名前で-walと-shmが付くファイルがあれば一緒に、"
            "別の場所へ移してから起動してください。アプリはこのファイルを消さず、中身を変えません"
        )


# {
#   "責務": {"PaperStore": "仮想取引の記録のファイルを読み書きする"},
#   "フィールド": {"path": "SQLiteファイルの場所", "_db": "接続。作ったスレッドだけで使う"},
#   "処理": [
#     "表を作る", "1回の分の行をまとめて追記する", "追記から状態を組み立て直す",
#     "分析のレポートに使う行と、日の損益を読む"
#   ]
# }
class PaperStore:
    # {
    #   "責務": {"__init__": "記録のファイルを開き、表を用意する"},
    #   "処理": [
    #     "親フォルダを作る", "保存済みの表の列を、書き込む前に調べる",
    #     "WALと待ち時間を設定する", "表を作る"
    #   ],
    #   "引数": {"path": "SQLiteファイルの場所", "busy_timeout_s": "他の接続を待つ最大の秒数"},
    #   "戻り値": [],
    #   "副作用": {"ファイル": "データベースを作る"},
    #   "エラー": {"SchemaError": "保存済みの表に列が足りない"}
    # }
    def __init__(self, path: Path, busy_timeout_s: float = 5.0) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        _check_columns(self.path, busy_timeout_s)
        self._db = sqlite3.connect(self.path, timeout=busy_timeout_s)
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute(f"PRAGMA busy_timeout={int(busy_timeout_s * 1000)}")
        self._db.executescript(_SCHEMA)

    # {
    #   "責務": {"read_only": "記録のファイルを、書き込めない接続で開く"},
    #   "処理": ["保存済みの表の列を調べる", "読み取り専用で接続して、ファイルを読めるか調べる"],
    #   "引数": {"path": "SQLiteファイルの場所", "busy_timeout_s": "他の接続を待つ最大の秒数"},
    #   "戻り値": {"store": "書き込みができない記録"},
    #   "エラー": {
    #     "sqlite3.Error": "ファイルがないか読めない", "SchemaError": "保存済みの表に列が足りない"
    #   },
    #   "補足": ["フォルダ、ファイル、表は作りません"]
    # }
    @classmethod
    def read_only(cls, path: Path, busy_timeout_s: float = 5.0) -> PaperStore:
        path = Path(path)
        _check_columns(path, busy_timeout_s)
        store = cls.__new__(cls)
        store.path = path
        uri = f"{path.resolve().as_uri()}?mode=ro"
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
    def __enter__(self) -> PaperStore:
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
    #   "責務": {"start_run": "常駐の開始を1件記録する"},
    #   "処理": ["開始の時刻、コードの版、設定の要約を追加する"],
    #   "引数": {
    #     "started_ms": "開始の時刻", "code_version": "コードの版",
    #     "settings": "JSONにできる設定の要約"
    #   },
    #   "戻り値": {"run_id": "実行の番号"}
    # }
    def start_run(self, started_ms: int, code_version: str, settings: dict) -> int:
        text = json.dumps(settings, ensure_ascii=False, sort_keys=True)
        with self._db:
            cursor = self._db.execute(
                "INSERT INTO runs (started_ms, code_version, settings) VALUES (?, ?, ?)",
                (started_ms, code_version, text),
            )
        return cursor.lastrowid

    # {
    #   "責務": {"append": "複数の行を、1つのトランザクションで追記する"},
    #   "処理": [
    #     "行ごとに表と列を調べて、保存する値にする",
    #     "同じ組の行がなければ追加する",
    #     "同じ組の行があれば、内容が同じなら無視し、違えば失敗にして全部を取り消す"
    #   ],
    #   "引数": {"run_id": "実行の番号", "rows": "追記する行"},
    #   "戻り値": [],
    #   "副作用": {"データベース": "行を追加する"},
    #   "エラー": {
    #     "ConflictError": "同じ組で内容が違う", "ValueError": "表か列が不明、金額がDecimalでない",
    #     "sqlite3.Error": "書き込みに失敗した"
    #   }
    # }
    def append(self, run_id: int, rows: Sequence[Row]) -> None:
        columns: dict[str, set[str]] = {}
        with self._db:
            for row in rows:
                if row.table not in _KEYS:
                    raise ValueError(f"知らない表です: {row.table}")
                if row.table not in columns:
                    info = self._db.execute(f"PRAGMA table_info({row.table})")
                    columns[row.table] = {item[1] for item in info} - {"run_id", "id"}
                self._insert(run_id, row, columns[row.table])

    # {
    #   "責務": {"_insert": "開いているトランザクションで、1行を追記する"},
    #   "処理": ["列を調べる", "追加して、追加できなければ保存済みの内容と比べる"],
    #   "引数": {"run_id": "実行の番号", "row": "行", "known": "表の列の名前"},
    #   "戻り値": [],
    #   "エラー": {"ConflictError": "内容が違う", "ValueError": "列か値が不正"}
    # }
    def _insert(self, run_id: int, row: Row, known: set[str]) -> None:
        unknown = set(row.values) - known
        if unknown:
            raise ValueError(f"知らない列です: {row.table}: {sorted(unknown)}")
        values = {name: _stored(row.table, name, row.values.get(name)) for name in sorted(known)}
        names = ["run_id", *values]
        marks = ", ".join("?" for _ in names)
        cursor = self._db.execute(
            f"INSERT INTO {row.table} ({', '.join(names)}) VALUES ({marks}) ON CONFLICT DO NOTHING",
            (run_id, *values.values()),
        )
        if cursor.rowcount == 1:
            return
        key = _KEYS[row.table]
        where = " AND ".join(f"{name}=?" for name in key)
        saved = self._db.execute(
            f"SELECT {', '.join(values)} FROM {row.table} WHERE {where}",
            tuple(values[name] for name in key),
        ).fetchone()
        if saved != tuple(values.values()):
            found = {name: values[name] for name in key}
            raise ConflictError(f"違う内容の行が保存済みです: {row.table}: {found}")

    # {
    #   "責務": {"_select": "問い合わせの結果を、列の名前と値の表の一覧にする"},
    #   "処理": ["_iterで読んで、全部を一覧にする"],
    #   "引数": {"sql": "問い合わせ", "values": "値"},
    #   "戻り値": {"rows": "行の一覧"}
    # }
    def _select(self, sql: str, values: Sequence[Any]) -> list[dict[str, Any]]:
        return list(self._iter(sql, values))

    # {
    #   "責務": {"_iter": "問い合わせの結果を、1行ずつ返す"},
    #   "処理": [
    #     "実行して、1行ずつ列の名前と値の表にする", "金額はDecimalに戻す", "読み出しを閉じる"
    #   ],
    #   "引数": {"sql": "問い合わせ", "values": "値"},
    #   "戻り値": {"rows": "行の反復子"}
    # }
    def _iter(self, sql: str, values: Sequence[Any]) -> Iterator[dict[str, Any]]:
        with closing(self._db.execute(sql, values)) as cursor:
            names = [item[0] for item in cursor.description]
            for item in cursor:
                row = dict(zip(names, item, strict=True))
                for name in _DECIMAL_COLUMNS & row.keys():
                    if row[name] is not None:
                        row[name] = Decimal(row[name])
                yield row

    # {
    #   "責務": {"_open_since": "終わっていない注文があり得る、最も古い予測の時刻を返す"},
    #   "処理": ["最後に処理した分から、探す期間を引く"],
    #   "引数": {"last": "最後に処理した分。記録がなければNone"},
    #   "戻り値": {"since": "時刻。記録がなければ全部を調べる値"}
    # }
    def _open_since(self, last: int | None) -> int:
        return -1 if last is None else last - _OPEN_SPAN_MS

    # {
    #   "責務": {"open_state": "追記した行から、口座の状態を組み立て直す"},
    #   "処理": [
    #     "決済も取消もしていない建ての注文を、約定の有無で建玉と待ちに分ける",
    #     "建玉に、追いかける決済の最後の状態と、締めた日の評価と費用を付ける",
    #     "予想し直して決済する注文の版の、期限内に出た後の予測を集める",
    #     "決済した建玉の、前の日の評価と費用にした分を、決済の取引日ごとに足し合わせる",
    #     "最後に処理した分より後に枠を返す、取り消した注文を集める",
    #     "取引から、取引日ごとの確定損益と取引数と、建玉ごとの内訳を足し合わせる",
    #     "日の記録の最大の取引日を、締めた最後の日にする"
    #   ],
    #   "引数": {"account": "口座の名前"},
    #   "戻り値": {"state": "口座の状態。価格の足は含まない"}
    # }
    def open_state(self, account: str) -> AccountState:
        state = AccountState()
        last = self.last_progress()
        since = self._open_since(last)
        orders = self._select(
            "SELECT o.*, f.ts_ms AS entry_ms, f.price AS price FROM orders o"
            " LEFT JOIN order_events f ON f.account=o.account AND f.version=o.version"
            " AND f.pred_ms=o.pred_ms AND f.kind=o.kind AND f.status='filled'"
            f" WHERE o.account=? AND o.pred_ms>? AND {_UNRESOLVED}"
            " ORDER BY o.pred_ms, o.rowid",
            (account, since),
        )
        for order in orders:
            price = order.pop("price")
            if order["entry_ms"] is None:
                state.pending.append(order)
            else:
                key = (account, order["version"], order["pred_ms"])
                where = " WHERE account=? AND version=? AND pred_ms=?"
                found = self._select(
                    f"SELECT * FROM exit_states{where} ORDER BY ts_ms DESC LIMIT 1", key
                )
                marks = self._select(f"SELECT * FROM marks{where} ORDER BY day, rowid", key)
                added = {"entry_price": price, "exit": next(iter(found), None), "marks": marks}
                state.positions.append(order | added)
            if order["repredict"]:
                self._add_signals(state, order["version"], order["pred_ms"])
        # 建玉ごとの、前の日の評価と費用にした分
        booked: dict[tuple[str, int], Decimal] = {}
        for row in self._select(
            "SELECT t.exit_day, t.version, t.pred_ms, m.amount_yen FROM trades t JOIN marks m"
            " ON m.account=t.account AND m.version=t.version AND m.pred_ms=t.pred_ms"
            " WHERE t.account=? ORDER BY m.rowid",
            (account,),
        ):
            day = row["exit_day"]
            state.earlier[day] = state.earlier.get(day, Decimal(0)) + row["amount_yen"]
            key = (row["version"], row["pred_ms"])
            booked[key] = booked.get(key, Decimal(0)) + row["amount_yen"]
        state.cancelled = self._select(
            "SELECT o.* FROM orders o JOIN order_events e ON e.account=o.account"
            " AND e.version=o.version AND e.pred_ms=o.pred_ms AND e.kind=o.kind"
            " AND e.status='cancelled' WHERE o.account=? AND o.pred_ms>? AND o.kind='open'"
            " AND o.release_ms>? ORDER BY o.pred_ms, o.rowid",
            (account, since, -1 if last is None else last),
        )
        for row in self._select(
            "SELECT exit_day, version, pred_ms, pnl_yen FROM trades WHERE account=? ORDER BY rowid",
            (account,),
        ):
            day = row["exit_day"]
            state.realized[day] = state.realized.get(day, Decimal(0)) + row["pnl_yen"]
            state.trade_counts[day] = state.trade_counts.get(day, 0) + 1
            key = (row["version"], row["pred_ms"])
            state.parts.setdefault(day, {})[key] = row["pnl_yen"] - booked.get(key, Decimal(0))
        state.closed_day = self._db.execute(
            "SELECT MAX(day) FROM daily WHERE account=?", (account,)
        ).fetchone()[0]
        return state

    # {
    #   "責務": {"_add_signals": "版の、指定の時刻より後の期限内に出た予測を状態に足す"},
    #   "処理": ["状態がokかno_entryの予測の、向きと期待値を読む。期待値がなければnanにする"],
    #   "引数": {"state": "口座の状態", "version": "版", "after_ms": "この予測の時刻より後"},
    #   "戻り値": [],
    #   "副作用": {"state": "合図を足す"}
    # }
    def _add_signals(self, state: AccountState, version: str, after_ms: int) -> None:
        rows = self._db.execute(
            "SELECT pred_ms, entry, ev FROM predictions WHERE version=? AND pred_ms>?"
            " AND status IN ('ok', 'no_entry')",
            (version, after_ms),
        )
        found = state.signals.setdefault(version, {})
        for pred_ms, entry, ev in rows:
            found[pred_ms] = (int(entry), float("nan") if ev is None else float(ev))

    # {
    #   "責務": {"open_accounts": "終わっていない建ての注文がある口座を返す"},
    #   "処理": ["口座の名前を重複なく集める"],
    #   "引数": {},
    #   "戻り値": {"accounts": "名前の順の口座"}
    # }
    def open_accounts(self) -> list[str]:
        sql = (
            "SELECT DISTINCT o.account FROM orders o"
            f" WHERE o.pred_ms>? AND {_UNRESOLVED} ORDER BY o.account"
        )
        since = self._open_since(self.last_progress())
        return [row[0] for row in self._db.execute(sql, (since,))]

    # {
    #   "責務": {"last_progress": "処理を終えた最後の分を返す"},
    #   "処理": ["最大の時刻を調べる"],
    #   "引数": {},
    #   "戻り値": {"minute_ms": "分の開始。記録がなければNone"}
    # }
    def last_progress(self) -> int | None:
        return self._db.execute("SELECT MAX(minute_ms) FROM progress").fetchone()[0]

    # {
    #   "責務": {"last_cursors": "最後に処理した分の、価格のキーごとの足の位置を返す"},
    #   "処理": ["最後の行のJSONを戻す"],
    #   "引数": {},
    #   "戻り値": {"cursors": "キーと、最後に処理した足の開始。記録がなければ空"}
    # }
    def last_cursors(self) -> dict[str, int]:
        row = self._db.execute(
            "SELECT cursors FROM progress ORDER BY minute_ms DESC LIMIT 1"
        ).fetchone()
        return {} if row is None else json.loads(row[0])

    # {
    #   "責務": {"has_live_progress": "期間内に、その時に処理した分があるか調べる"},
    #   "処理": ["追い付きでない分を1件探す"],
    #   "引数": {"start_ms": "開始(含む)", "end_ms": "終了(含まない)"},
    #   "戻り値": {"found": "あればTrue"}
    # }
    def has_live_progress(self, start_ms: int, end_ms: int) -> bool:
        row = self._db.execute(
            "SELECT 1 FROM progress WHERE minute_ms>=? AND minute_ms<? AND live=1 LIMIT 1",
            (start_ms, end_ms),
        ).fetchone()
        return row is not None

    # {
    #   "責務": {"daily": "口座の日の記録を、期間で返す"},
    #   "処理": ["取引日の順に読み出す"],
    #   "引数": {"account": "口座", "first_day": "最初の取引日", "last_day": "最後の取引日"},
    #   "戻り値": {"rows": "日の記録。金額はDecimal"}
    # }
    def daily(self, account: str, first_day: int, last_day: int) -> list[dict]:
        return self._select(
            "SELECT * FROM daily WHERE account=? AND day>=? AND day<=? ORDER BY day",
            (account, first_day, last_day),
        )

    # {
    #   "責務": {"day_pnls": "口座の取引日ごとの、日に分けた損益を期間で返す"},
    #   "処理": [
    #     "日の記録の確定損益から、決済した建玉の前の日の分を引く",
    #     "その日の評価と費用の行を足す(日のCSVのday_pnl_yenと同じ式)"
    #   ],
    #   "引数": {"account": "口座", "first_day": "最初の取引日", "last_day": "最後の取引日"},
    #   "戻り値": {"pnls": "取引日の整数から、日の損益(円。Decimal)への対応。日の記録がある日だけ"},
    #   "補足": ["日の勝率の集計(ledger.analytics.traded_day_summary)に渡す値です"]
    # }
    def day_pnls(self, account: str, first_day: int, last_day: int) -> dict[int, Decimal]:
        pnls: dict[int, Decimal] = {}
        zero = Decimal(0)
        for row in self.daily(account, first_day, last_day):
            marks = self.mark_groups(row["day"])
            pnls[row["day"]] = (
                row["realized_yen"]
                - marks.get((account, "earlier"), zero)
                + marks.get((account, "mark"), zero)
                + marks.get((account, "carry"), zero)
            )
        return pnls

    # {
    #   "責務": {"trades_between": "口座の決済した取引を、決済の取引日の範囲で返す(停止ルールの判定用)"},
    #   "引数": {"account": "口座", "first_day": "最初の取引日", "last_day": "最後の取引日"},
    #   "戻り値": {"rows": "取引の行(保存した順)。金額はDecimal"}
    # }
    def trades_between(self, account: str, first_day: int, last_day: int) -> list[dict]:
        return self._select(
            "SELECT * FROM trades WHERE account=? AND exit_day>=? AND exit_day<=? ORDER BY rowid",
            (account, first_day, last_day),
        )

    # {
    #   "責務": {"daily_for_day": "1つの取引日の、全部の口座の記録を返す"},
    #   "処理": ["保存した順に読み出す"],
    #   "引数": {"day": "取引日"},
    #   "戻り値": {"rows": "日の記録"}
    # }
    def daily_for_day(self, day: int) -> list[dict]:
        return self._select("SELECT * FROM daily WHERE day=? ORDER BY rowid", (day,))

    # {
    #   "責務": {"prediction_counts": "期間の予測の数を、銘柄ごとに数える"},
    #   "処理": [
    #     "全部の数、足がない数、遅れの数を数える",
    #     "入力を読んだ予測を、気配の足が混じる数と混じらない数に分ける"
    #   ],
    #   "引数": {"start_ms": "予測の時刻の開始(含む)", "end_ms": "終了(含まない)"},
    #   "戻り値": {
    #     "rows": "取得元、銘柄の順のsource、symbol、predictions、no_bar、late、気配の有無の2つの数"
    #   }
    # }
    def prediction_counts(self, start_ms: int, end_ms: int) -> list[dict]:
        return self._select(
            "SELECT source, symbol, COUNT(*) AS predictions,"
            " SUM(status='no_bar') AS no_bar, SUM(status='late') AS late,"
            " COALESCE(SUM(quote_tail=1), 0) AS quote_tail,"
            " COALESCE(SUM(quote_tail=0), 0) AS no_quote_tail FROM predictions"
            " WHERE pred_ms>=? AND pred_ms<? GROUP BY source, symbol ORDER BY source, symbol",
            (start_ms, end_ms),
        )

    # {
    #   "責務": {"trade_groups": "取引日の決済を、口座と入力の組ごとに合計する"},
    #   "処理": [
    #     "決済の取引日が指定の日の取引に、建ての注文の気配の印を付ける",
    #     "口座と印ごとに、取引数と損益をDecimalで足し合わせる"
    #   ],
    #   "引数": {"day": "取引日"},
    #   "戻り値": {"groups": "(口座, 気配の足が混じるか)と、(取引数, 損益(円))"}
    # }
    def trade_groups(self, day: int) -> dict[tuple[str, bool], tuple[int, Decimal]]:
        rows = self._select(
            "SELECT t.account, o.quote_tail, t.pnl_yen FROM trades t CROSS JOIN orders o"
            " ON o.account=t.account AND o.version=t.version AND o.pred_ms=t.pred_ms"
            " AND o.kind='open' WHERE t.exit_day=? ORDER BY t.rowid",
            (day,),
        )
        groups: dict[tuple[str, bool], tuple[int, Decimal]] = {}
        for row in rows:
            key = (row["account"], bool(row["quote_tail"]))
            count, total = groups.get(key, (0, Decimal(0)))
            groups[key] = (count + 1, total + row["pnl_yen"])
        return groups

    # {
    #   "責務": {"mark_groups": "取引日の評価と費用の行を、口座と種類ごとに合計する"},
    #   "処理": ["指定の日の評価と費用の行を、口座と種類ごとに足し合わせる"],
    #   "引数": {"day": "取引日"},
    #   "戻り値": {"groups": "(口座, markかcarry)と、円の合計"}
    # }
    def mark_groups(self, day: int) -> dict[tuple[str, str], Decimal]:
        rows = self._select(
            "SELECT account, kind, amount_yen FROM marks WHERE day=? ORDER BY rowid", (day,)
        )
        groups: dict[tuple[str, str], Decimal] = {}
        for row in rows:
            key = (row["account"], row["kind"])
            groups[key] = groups.get(key, Decimal(0)) + row["amount_yen"]
        return groups

    # {
    #   "責務": {"day_pnl": "口座の1つの取引日の、日に分けた損益を返す"},
    #   "処理": ["day_pnlsで1日分を求める"],
    #   "引数": {"account": "口座", "day": "取引日"},
    #   "戻り値": {"pnl": "円。取引も評価の行もなければ0"}
    # }
    def day_pnl(self, account: str, day: int) -> Decimal:
        return self.day_pnls(account, day, day).get(day, Decimal(0))

    # {
    #   "責務": {"day_pnls": "口座の期間の、日に分けた損益を、取引日ごとに返す"},
    #   "処理": [
    #     "期間に決済した取引の損益を、決済の取引日ごとに足す",
    #     "その取引の評価と費用の行の全部を、決済の取引日ごとに足す",
    #     "期間の評価と費用の行を、行の取引日ごとに足す",
    #     "日ごとに、確定損益から前の日の分を引き、その日の評価と費用を足す"
    #   ],
    #   "引数": {"account": "口座", "first_day": "最初の取引日", "last_day": "最後の取引日"},
    #   "戻り値": {"pnls": "取引日と円。取引も評価の行もない日は入らない"},
    #   "補足": [
    #     "確定損益は取引の行から合計するので、記録がない日と締めた後の決済も数えます",
    #     "口座と取引日の索引で期間の行だけを読みます。索引がない記録でも値は同じです",
    #     "足す順は、取引日ごとに行を保存した順です"
    #   ]
    # }
    def day_pnls(self, account: str, first_day: int, last_day: int) -> dict[int, Decimal]:
        # どの問い合わせも(取引日, 内訳の名前, 円の文字列)を返す
        queries = (
            "SELECT exit_day, 'realized', pnl_yen FROM trades WHERE account=? AND exit_day>=?"
            " AND exit_day<=? ORDER BY exit_day, rowid",
            # CROSS JOINで、期間の取引から先に読む順に固定する
            "SELECT t.exit_day, 'earlier', m.amount_yen FROM trades t CROSS JOIN marks m"
            " ON m.account=t.account AND m.version=t.version AND m.pred_ms=t.pred_ms"
            " WHERE t.account=? AND t.exit_day>=? AND t.exit_day<=? ORDER BY t.exit_day, m.rowid",
            "SELECT day, kind, amount_yen FROM marks WHERE account=? AND day>=? AND day<=?"
            " ORDER BY day, rowid",
        )
        parts = ("realized", "earlier", "mark", "carry")
        totals: dict[int, dict[str, Decimal]] = {}
        for sql in queries:
            with closing(self._db.execute(sql, (account, first_day, last_day))) as cursor:
                for day, part, amount in cursor:
                    found = totals.get(day)
                    if found is None:
                        found = totals[day] = dict.fromkeys(parts, Decimal(0))
                    found[part] += Decimal(amount)
        return {
            day: found["realized"] - found["earlier"] + found["mark"] + found["carry"]
            for day, found in sorted(totals.items())
        }

    # {
    #   "責務": {"day_parts": "口座の期間の、日に分けた損益を、取引日と建玉ごとに返す"},
    #   "処理": [
    #     "期間に決済した取引ごとに、確定損益から、その取引の評価と費用の行の合計を引く",
    #     "期間の評価と費用の行を、行の取引日と建玉ごとに足す",
    #     "建玉ごとに、決済の分に評価と費用の分を足す"
    #   ],
    #   "引数": {"account": "口座", "first_day": "最初の取引日", "last_day": "最後の取引日"},
    #   "戻り値": {"parts": "取引日と、(版, 予測の時刻)と円の対応"},
    #   "補足": ["建玉ごとの合計はday_pnlsの内訳です。常駐のメモリの値と同じ順に足します"]
    # }
    def day_parts(
        self, account: str, first_day: int, last_day: int
    ) -> dict[int, dict[tuple[str, int], Decimal]]:
        closed: dict[int, dict[tuple[str, int], Decimal]] = {}
        booked: dict[tuple[str, int], Decimal] = {}
        marked: dict[int, dict[tuple[str, int], Decimal]] = {}
        values = (account, first_day, last_day)
        for version, pred_ms, amount in self._db.execute(
            "SELECT t.version, t.pred_ms, m.amount_yen FROM trades t CROSS JOIN marks m"
            " ON m.account=t.account AND m.version=t.version AND m.pred_ms=t.pred_ms"
            " WHERE t.account=? AND t.exit_day>=? AND t.exit_day<=? ORDER BY t.exit_day, m.rowid",
            values,
        ):
            key = (version, pred_ms)
            booked[key] = booked.get(key, Decimal(0)) + Decimal(amount)
        for day, version, pred_ms, pnl in self._db.execute(
            "SELECT exit_day, version, pred_ms, pnl_yen FROM trades WHERE account=?"
            " AND exit_day>=? AND exit_day<=? ORDER BY exit_day, rowid",
            values,
        ):
            key = (version, pred_ms)
            closed.setdefault(day, {})[key] = Decimal(pnl) - booked.get(key, Decimal(0))
        for day, version, pred_ms, amount in self._db.execute(
            "SELECT day, version, pred_ms, amount_yen FROM marks WHERE account=? AND day>=?"
            " AND day<=? ORDER BY day, rowid",
            values,
        ):
            found = marked.setdefault(day, {})
            key = (version, pred_ms)
            found[key] = found.get(key, Decimal(0)) + Decimal(amount)
        parts: dict[int, dict[tuple[str, int], Decimal]] = {}
        for day in sorted(set(closed) | set(marked)):
            parts[day] = merged_parts(closed.get(day, {}), marked.get(day, {}))
        return parts

    # {
    #   "責務": {"predictions": "期間の予測の行を、銘柄ごとにまとまる順で返す"},
    #   "処理": ["取得元、銘柄、予測の時刻、版の順に読み出す"],
    #   "引数": {"start_ms": "予測の時刻の開始(含む)", "end_ms": "終了(含まない)"},
    #   "戻り値": {"rows": "版、時刻、銘柄、時間幅、向き、自信、期待値、状態"}
    # }
    def predictions(self, start_ms: int, end_ms: int) -> list[dict]:
        return self._select(
            "SELECT version, pred_ms, source, symbol, horizon_min, direction, confidence, ev,"
            " status FROM predictions WHERE pred_ms>=? AND pred_ms<?"
            " ORDER BY source, symbol, pred_ms, version",
            (start_ms, end_ms),
        )

    # {
    #   "責務": {"trade_details": "期間に決済した取引を、建ての注文と予測の値と一緒に返す"},
    #   "処理": [
    #     "決済の取引日の順に読み出す",
    #     "建ての注文の気配の印と円の値、予測の期待値と費用を付ける"
    #   ],
    #   "引数": {"first_day": "最初の決済の取引日", "last_day": "最後の決済の取引日"},
    #   "戻り値": {"rows": "取引の反復子。注文か予測の行がない取引の、その値はNone"}
    # }
    def trade_details(self, first_day: int, last_day: int) -> Iterator[dict]:
        return self._iter(
            "SELECT t.account, t.source, t.symbol, t.quantity, t.exit_day, t.pnl_yen,"
            " o.quote_tail, o.rate, p.ev, p.cost FROM trades t LEFT JOIN orders o"
            " ON o.account=t.account AND o.version=t.version AND o.pred_ms=t.pred_ms"
            " AND o.kind='open' LEFT JOIN predictions p ON p.version=t.version"
            " AND p.pred_ms=t.pred_ms WHERE t.exit_day>=? AND t.exit_day<=?"
            " ORDER BY t.exit_day, t.rowid",
            (first_day, last_day),
        )

    # {
    #   "責務": {"exit_counts": "口座の決済した取引の数を、決済の取引日ごとに数える"},
    #   "処理": ["期間の取引を日ごとに数える"],
    #   "引数": {"account": "口座", "first_day": "最初の取引日", "last_day": "最後の取引日"},
    #   "戻り値": {"counts": "取引日と取引数。取引がない日は入らない"}
    # }
    def exit_counts(self, account: str, first_day: int, last_day: int) -> dict[int, int]:
        found = self._db.execute(
            "SELECT exit_day, COUNT(*) FROM trades WHERE account=? AND exit_day>=?"
            " AND exit_day<=? GROUP BY exit_day",
            (account, first_day, last_day),
        )
        return dict(found.fetchall())

    # {
    #   "責務": {"daily_accounts": "期間に日の記録がある口座を返す"},
    #   "処理": ["口座の名前を重複なく集める"],
    #   "引数": {"first_day": "最初の取引日", "last_day": "最後の取引日"},
    #   "戻り値": {"accounts": "名前の順の口座"}
    # }
    def daily_accounts(self, first_day: int, last_day: int) -> list[str]:
        found = self._db.execute(
            "SELECT DISTINCT account FROM daily WHERE day>=? AND day<=? ORDER BY account",
            (first_day, last_day),
        )
        return [row[0] for row in found.fetchall()]

    # {
    #   "責務": {"first_day": "予測か日の記録がある最初の取引日を返す"},
    #   "処理": ["最初の予測の時刻の取引日と、日の記録の最初の取引日の、早い方を選ぶ"],
    #   "引数": {},
    #   "戻り値": {"day": "取引日。記録がなければNone"}
    # }
    def first_day(self) -> int | None:
        pred_ms = self._db.execute("SELECT MIN(pred_ms) FROM predictions").fetchone()[0]
        day = self._db.execute("SELECT MIN(day) FROM daily").fetchone()[0]
        found = [] if day is None else [day]
        if pred_ms is not None:
            found.append(int(trading_day(pred_ms)))
        return min(found, default=None)

    # {
    #   "責務": {"latest_daily_day": "日の記録がある最後の取引日を返す"},
    #   "処理": ["最大の取引日を調べる"],
    #   "引数": {},
    #   "戻り値": {"day": "取引日。記録がなければNone"}
    # }
    def latest_daily_day(self) -> int | None:
        return self._db.execute("SELECT MAX(day) FROM daily").fetchone()[0]

    # {
    #   "責務": {"backup": "記録のファイルを、取引日の名前で写す"},
    #   "処理": [
    #     "別の接続で、作りかけの名前に全部を写す",
    #     "名前を変える",
    #     "自分で作った古い写しを、決まった数を残して消す"
    #   ],
    #   "引数": {"directory": "写しの保存先", "day": "取引日"},
    #   "戻り値": {"path": "写しの場所"},
    #   "副作用": {"ファイル": "写しを作り、古い写しを消す"},
    #   "補足": ["別のスレッドから呼べます"]
    # }
    def backup(self, directory: Path, day: int) -> Path:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        target = directory / f"paper-{day_text(day)}.sqlite"
        partial = target.with_name(target.name + ".part")
        partial.unlink(missing_ok=True)
        with closing(sqlite3.connect(self.path)) as source:
            with closing(sqlite3.connect(partial)) as copy:
                # 1回で全部を写す。途中で書き込みがあっても、始めの内容で終わる
                source.backup(copy)
        partial.replace(target)
        pattern = "paper-" + "[0-9]" * 4 + "-" + "[0-9]" * 2 + "-" + "[0-9]" * 2 + ".sqlite"
        for old in sorted(directory.glob(pattern))[:-_KEPT_BACKUPS]:
            old.unlink()
        return target


# {
#   "責務": {"merged_parts": "建玉ごとの決済の分と、評価と費用の分を足す"},
#   "処理": ["建玉ごとに、決済の分(なければ0)に評価と費用の合計を足す"],
#   "引数": {"closed": "建玉ごとの決済の分", "marked": "建玉ごとの評価と費用の合計"},
#   "戻り値": {"parts": "建玉ごとの日の損益"},
#   "補足": ["常駐(runner._closed_row)と記録の読み直しで同じ足し方にするため、1か所にします"]
# }
def merged_parts(
    closed: Mapping[tuple[str, int], Decimal], marked: Mapping[tuple[str, int], Decimal]
) -> dict[tuple[str, int], Decimal]:
    parts = dict(closed)
    for key, amount in marked.items():
        parts[key] = parts.get(key, Decimal(0)) + amount
    return parts


# {
#   "責務": {"day_text": "取引日の番号を、始まりの日本時間の日付にする"},
#   "処理": ["起点の日に番号の日数を足す"],
#   "引数": {"day": "取引日の番号"},
#   "戻り値": {"text": "YYYY-MM-DD"}
# }
def day_text(day: int) -> str:
    return (date(1970, 1, 1) + timedelta(days=day)).isoformat()


# {
#   "責務": {"_stored": "値を、保存する形にする"},
#   "処理": ["金額と価格はDecimalを文字列にする", "表の値はJSONの文字列にする"],
#   "引数": {"table": "表", "name": "列", "value": "値"},
#   "戻り値": {"stored": "保存する値"},
#   "エラー": {"ValueError": "金額か価格がDecimalでない"}
# }
def _stored(table: str, name: str, value: Any) -> Any:
    if value is None:
        return None
    if name in _JSON_COLUMNS:
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    if name in _DECIMAL_COLUMNS and table not in _FLOAT_TABLES:
        if not isinstance(value, Decimal) or not value.is_finite():
            raise ValueError(f"金額と価格は有限のDecimalにします: {table}.{name}: {value!r}")
        return str(value)
    return value
