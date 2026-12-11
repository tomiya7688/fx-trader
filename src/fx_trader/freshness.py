# {
#   "責務": {"freshness": "記録が止まっていないかを、保存先の最後の時刻で調べる"},
#   "補足": [
#     "プロセスが生きていても保存が止まることがあるため、保存された時刻で判断します",
#     "読むだけで、記録の処理には触れません"
#   ]
# }
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

from fx_trader.leadlag.feeds import DEFAULT_PAIRS

# (表示名, ファイル, 表, 組を分ける列, 時刻の列)
TARGETS = (
    ("price", "fx_trader.sqlite3", "quotes", ("source", "symbol"), "ts_ms"),
    ("book", "book.sqlite3", "book_rows", ("source", "symbol"), "ts_ms"),
    ("leadlag-lead", "leadlag.sqlite3", "ticks", ("symbol",), "recv_ms"),
    ("leadlag-follow", "leadlag.sqlite3", "tops", ("symbol",), "recv_ms"),
)

# 24時間配信の記録。どの取引所も止まれば記録の止まりとします。FXの価格は週末に止まるため含めません
ALWAYS_LIVE = ("book",)

# 保存があるはずの銘柄。記録の既定の組から作ります。週末も配信がある暗号資産の記録だけに指定します
EXPECTED: dict[str, tuple[str, ...]] = {
    "leadlag-lead": tuple(DEFAULT_PAIRS.values()),
    "leadlag-follow": tuple(DEFAULT_PAIRS),
}


# {
#   "責務": {"Status": "1つの記録の、最後の保存からの経過を表す"},
#   "フィールド": {
#     "name": "表示名", "age_s": "最も新しい行の経過秒。読めないか行がなければNone",
#     "groups": "最初の列の値ごとの経過秒", "stopped": "止まっていると見るか",
#     "error": "読めない理由、または保存がない銘柄の説明",
#     "missing": "期待する銘柄のうち、行がないか経過が上限を超えるもの",
#     "stale": "24時間配信の記録で、経過が上限を超えた取引所(組)"
#   }
# }
@dataclass(frozen=True)
class Status:
    name: str
    age_s: int | None
    groups: dict[tuple[str, ...], int]
    stopped: bool
    error: str = ""
    missing: tuple[str, ...] = ()
    stale: tuple[str, ...] = ()


# {
#   "責務": {"_newest": "組ごとの最後の時刻を、索引を使って引く"},
#   "処理": [
#     "組の列の値を、前の値より大きい最初の値で1つずつたどる",
#     "組ごとに時刻の最大を引く。全部の行は走査しない"
#   ],
#   "引数": {"db": "接続", "table": "表", "keys": "組の列", "column": "時刻の列"},
#   "戻り値": {"found": "組から最後の時刻への対応"}
# }
def _newest(db: sqlite3.Connection, table: str, keys: tuple[str, ...], column: str) -> dict:
    groups: list[tuple] = [()]
    for depth, key in enumerate(keys):
        fixed = [f"{name}=?" for name in keys[:depth]]
        extended = []
        for group in groups:
            previous = None
            while True:
                where = fixed + ([f"{key}>?"] if previous is not None else [])
                query = f"SELECT {key} FROM {table}"
                if where:
                    query += " WHERE " + " AND ".join(where)
                values = group + (() if previous is None else (previous,))
                row = db.execute(f"{query} ORDER BY {key} LIMIT 1", values).fetchone()
                if row is None:
                    break
                previous = row[0]
                extended.append((*group, previous))
        groups = extended
    where = " AND ".join(f"{name}=?" for name in keys)
    query = f"SELECT max({column}) FROM {table} WHERE {where}"
    return {group: db.execute(query, group).fetchone()[0] for group in groups}


# {
#   "責務": {"check": "記録ごとの最後の保存からの経過を調べる"},
#   "処理": [
#     "保存先を読み取り専用で開く", "組ごとの最後の時刻を引く",
#     "最も新しい時刻が上限より古いか、読めない記録を、止まりとする",
#     "期待する銘柄の行がないか古ければ、止まりとは別に欠けとして示す"
#   ],
#   "引数": {"directory": "保存先のフォルダ", "now_ms": "今の時刻", "max_age_s": "上限の秒",
#     "expected": "表示名から、保存があるはずの最初の列の値への対応"},
#   "戻り値": {"rows": "記録ごとのStatus"},
#   "補足": ["FXは週末に配信が止まるので、期待の指定がない記録の組ごとの経過は表示にだけ使います"]
# }
def check(
    directory: Path,
    now_ms: int,
    max_age_s: int,
    expected: dict[str, tuple[str, ...]] = EXPECTED,
) -> list[Status]:
    found = []
    for name, file, table, keys, column in TARGETS:
        path = Path(directory).resolve() / file
        try:
            uri = f"{path.as_uri()}?mode=ro"
            with closing(sqlite3.connect(uri, uri=True, timeout=5)) as db:
                latest = _newest(db, table, keys, column)
        except sqlite3.Error as error:
            found.append(Status(name, None, {}, True, str(error)))
            continue
        if not latest:
            found.append(Status(name, None, {}, True, "行がありません"))
            continue
        firsts: dict[tuple[str, ...], int] = {}
        for group, value in latest.items():
            age = (now_ms - value) // 1000
            firsts[group[:1]] = min(age, firsts.get(group[:1], age))
        age = min(firsts.values())
        # 24時間配信の記録は、取引所ごとに古さを見ます。1つでも止まれば記録の止まりです
        stale = (
            tuple(sorted(group[0] for group, old in firsts.items() if old > max_age_s))
            if name in ALWAYS_LIVE
            else ()
        )
        missing = tuple(
            sorted(
                symbol
                for symbol in expected.get(name, ())
                if firsts.get((symbol,), max_age_s + 1) > max_age_s
            )
        )
        parts = []
        if missing:
            parts.append(f"保存がない銘柄: {' '.join(missing)}")
        if stale:
            parts.append(f"止まっている取引所: {' '.join(stale)}")
        error = " / ".join(parts)
        # 欠けは止まりに含めません。見張り(services watch)が、起動し直しを繰り返すためです
        stopped = age > max_age_s or bool(stale)
        found.append(Status(name, age, firsts, stopped, error, missing, stale))
    return found
