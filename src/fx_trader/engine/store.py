# {
#   "責務": {"store": "エンジンの結果の保存(sqlite)。日足・系列の状態・特徴・対の統計・採点・実行の記録。保存先は data/engine/engine.sqlite3(gitignore済みのdata配下)"},
#   "補足": ["特徴の値は、1特徴=1行のfloat32のBLOB(開始日つき)で持つ。差分更新では、変わった系列の特徴だけ置き換える"]
# }
import json
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

from fx_trader.engine.catalog import DAILY_COLS

SCHEMA = """
create table if not exists daily(name text, day integer, open real, high real, low real, close real, volume real, rv real, primary key(name, day)) without rowid;
create table if not exists series_state(name text primary key, grp text, freq text, kind text, extra_lag integer, confirm text, usable integer, first_day integer, last_day integer, rows integer, updated text);
create table if not exists feature_meta(feature text primary key, series text, family text, n_valid integer, first_day integer, last_day integer);
create table if not exists feature_blob(feature text primary key, day0 integer, n integer, data blob);
create table if not exists target_blob(target text primary key, day0 integer, n integer, data blob);
create table if not exists pair_stats(target text, feature text, method text, stat real, p real, q real, passed integer, n integer, primary key(target, feature, method)) without rowid;
create table if not exists scores(target text, feature text, rank integer, score real, agreement integer, detail text, primary key(target, feature)) without rowid;
create table if not exists interactions(target text, kind text, a text, b text, stat real, p real, q real, detail text);
create table if not exists causal_edges(src text, dst text, kind text, stat real, p real, detail text);
create table if not exists runs(run_id integer primary key autoincrement, started text, finished text, state text);
create table if not exists state(key text primary key, value text);
"""


# {
#   "責務": {"EngineStore": "エンジンのsqlite。日足・特徴・対の統計・採点・実行の状態を読み書きする"},
#   "フィールド": {"path": "sqlite3ファイルのパス", "con": "接続"}
# }
class EngineStore:
    # {
    #   "責務": {"__init__": "開く(なければ作る)。書き込みの待ちは60秒"},
    #   "引数": {"path": "sqlite3のパス"}
    # }
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.con = sqlite3.connect(path, timeout=60)
        self.con.executescript(SCHEMA)

    # {
    #   "責務": {"close": "閉じる(未コミットを確定)"}
    # }
    def close(self):
        self.con.commit()
        self.con.close()

    # {
    #   "責務": {"upsert_daily": "系列の日足を上書き保存する(同じ日は置き換える)"},
    #   "引数": {"name": "系列名", "df": "日足"}, "副作用": {"daily": "行の追加・置換"}
    # }
    def upsert_daily(self, name: str, df: pd.DataFrame) -> None:
        rows = [
            (name, int(d), *[None if pd.isna(v) else float(v) for v in r])
            for d, r in zip(df.index, df[list(DAILY_COLS)].to_numpy())
        ]
        self.con.executemany("insert or replace into daily values(?,?,?,?,?,?,?,?)", rows)
        self.con.commit()

    # {
    #   "責務": {"read_daily": "系列の日足を読む"}, "引数": {"name": "系列名"}, "戻り値": {"df": "DataFrame(index=day)"}
    # }
    def read_daily(self, name: str) -> pd.DataFrame:
        df = pd.read_sql_query(
            "select day, open, high, low, close, volume, rv from daily where name=? order by day",
            self.con,
            params=(name,),
        )
        return df.set_index("day")

    # {
    #   "責務": {"state_get": "状態(文字列)を読む"}, "引数": {"key": "鍵", "default": "なければ返す値"}, "戻り値": {"value": "文字列かdefault"}
    # }
    def state_get(self, key: str, default=None):
        r = self.con.execute("select value from state where key=?", (key,)).fetchone()
        return r[0] if r else default

    # {
    #   "責務": {"state_set": "状態を保存する"}, "引数": {"key": "鍵", "value": "値(文字列化する)"}
    # }
    def state_set(self, key: str, value) -> None:
        self.con.execute("insert or replace into state values(?,?)", (key, str(value)))
        self.con.commit()

    # {
    #   "責務": {"series_state": "全系列の状態(最終日・行数)を {名前: (last_day, rows)} で返す"}, "戻り値": {"d": "辞書"}
    # }
    def series_state(self) -> dict[str, tuple[int, int]]:
        return {
            n: (ld, rows)
            for n, ld, rows in self.con.execute("select name, last_day, rows from series_state")
        }

    # {
    #   "責務": {"put_blob": "特徴か目的変数の列(float32)を保存する"},
    #   "引数": {"table": "feature_blob か target_blob", "name": "名前", "day0": "先頭の日", "arr": "1次元配列"}
    # }
    def put_blob(self, table: str, name: str, day0: int, arr: np.ndarray) -> None:
        col = "feature" if table == "feature_blob" else "target"
        a = np.asarray(arr, dtype=np.float32)
        self.con.execute(
            f"insert or replace into {table}({col}, day0, n, data) values(?,?,?,?)",
            (name, int(day0), len(a), a.tobytes()),
        )

    # {
    #   "責務": {"read_blobs": "保存した列を、暦の日の格子(cal)に合わせた行列で読む"},
    #   "引数": {"table": "feature_blob か target_blob", "cal": "日の番号の配列", "names": "読む名前(Noneは全部)"},
    #   "戻り値": {"names": "名前", "mat": "float32行列(len(cal)×名前数)"}
    # }
    def read_blobs(
        self, table: str, cal: np.ndarray, names: list[str] | None = None
    ) -> tuple[list[str], np.ndarray]:
        col = "feature" if table == "feature_blob" else "target"
        rows = self.con.execute(
            f"select {col}, day0, n, data from {table} order by {col}"
        ).fetchall()
        if names is not None:
            keep = set(names)
            rows = [r for r in rows if r[0] in keep]
        mat = np.full((len(cal), len(rows)), np.nan, dtype=np.float32)
        for j, (_, d0, n, blob) in enumerate(rows):
            a = np.frombuffer(blob, dtype=np.float32)
            lo = max(d0, int(cal[0]))
            hi = min(d0 + n, int(cal[-1]) + 1)
            if hi > lo:
                mat[lo - int(cal[0]) : hi - int(cal[0]), j] = a[lo - d0 : hi - d0]
        return [r[0] for r in rows], mat

    # {
    #   "責務": {"replace_table": "表を空にして行を入れ直す(結果の更新用)"},
    #   "引数": {"table": "表名", "rows": "タプルの一覧", "ncol": "列数"}, "副作用": {"表": "全置換"}
    # }
    def replace_table(
        self, table: str, rows: list[tuple], ncol: int, where: str | None = None, args: tuple = ()
    ) -> None:
        self.con.execute(f"delete from {table}" + (f" where {where}" if where else ""), args)
        self.con.executemany(f"insert or replace into {table} values({','.join('?' * ncol)})", rows)
        self.con.commit()

    # {
    #   "責務": {"log_run": "実行の記録を1行追加し、その番号を返す"},
    #   "引数": {"started": "開始時刻の文字列", "state": "状態のdict"}, "戻り値": {"run_id": "番号"}
    # }
    def log_run(self, started: str, finished: str, state: dict) -> int:
        cur = self.con.execute(
            "insert into runs(started, finished, state) values(?,?,?)",
            (started, finished, json.dumps(state, ensure_ascii=False)),
        )
        self.con.commit()
        return int(cur.lastrowid)
