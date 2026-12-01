# {
#   "責務": {"binance_check": "Binanceの保存先の時系列の欠け、時刻の単位、取り込みの失敗を調べる"},
#   "補足": [
#     "読み取り専用で開きます。取り込みが動いている間も使えます",
#     "取引停止やメンテナンスで足がない分は、欠けとして数えます(推測で埋めません)",
#     "設計は docs/features/data-collection.md の「データ品質の検査」です"
#   ]
# }
import sqlite3
from dataclasses import dataclass
from pathlib import Path

# 検査できる表と、時系列の間隔(ミリ秒)
STEPS = {
    "spot_klines_1m": 60_000,
    "um_klines_1m": 60_000,
    "um_metrics_5m": 300_000,
    "um_premium_1m": 60_000,
    "um_bookdepth_5m": 300_000,
    "spot_aggtrades_1m": 60_000,
}
# 2015-01-01と2100-01-01(UTCのミリ秒)。時刻の単位の取り違え(秒やマイクロ秒)を見つける範囲
_MIN_TS_MS = 1_420_070_400_000
_MAX_TS_MS = 4_102_444_800_000
_MAX_LISTED_GAPS = 20


# {
#   "責務": {"SeriesCheck": "1銘柄1表の検査結果を表す"},
#   "フィールド": {
#     "table": "表", "symbol": "銘柄", "rows": "行数", "first_ms": "最初の時刻",
#     "last_ms": "最後の時刻",
#     "missing": "間隔の途中で欠けた行の数", "gaps": "最も長い欠けの(開始, 欠けた行数)。最大20件",
#     "bad_ts": "時刻の範囲外または間隔に合わない行の数"
#   }
# }
@dataclass(frozen=True)
class SeriesCheck:
    table: str
    symbol: str
    rows: int
    first_ms: int | None
    last_ms: int | None
    missing: int
    gaps: tuple[tuple[int, int], ...]
    bad_ts: int

    # {
    #   "責務": {"missing_ratio": "欠けの割合を返す"},
    #   "引数": {},
    #   "戻り値": {"ratio": "欠け/(行数+欠け)。行がなければ0"}
    # }
    def missing_ratio(self) -> float:
        total = self.rows + self.missing
        return self.missing / total if total else 0.0


# {
#   "責務": {"check_series": "1銘柄1表の時系列を調べる"},
#   "処理": [
#     "時刻の昇順に前の行との差を求め、間隔より大きければ欠けとして数える",
#     "時刻が範囲外か間隔の倍数でない行を数える"
#   ],
#   "引数": {"conn": "読み取りの接続", "table": "STEPSにある表", "symbol": "銘柄"},
#   "戻り値": {"check": "検査結果"},
#   "エラー": {"ValueError": "知らない表"}
# }
def check_series(conn: sqlite3.Connection, table: str, symbol: str) -> SeriesCheck:
    step = STEPS.get(table)
    if step is None:
        raise ValueError(f"検査できない表です: {table}")
    rows, first, last = conn.execute(
        f"SELECT COUNT(*), MIN(ts_ms), MAX(ts_ms) FROM {table} WHERE symbol = ?", (symbol,)
    ).fetchone()
    bad = conn.execute(
        f"SELECT COUNT(*) FROM {table} WHERE symbol = ? "
        "AND (ts_ms < ? OR ts_ms > ? OR ts_ms % ? != 0)",
        (symbol, _MIN_TS_MS, _MAX_TS_MS, step),
    ).fetchone()[0]
    gaps = conn.execute(
        f"SELECT prev, (ts_ms - prev) / ? - 1 FROM ("
        f"SELECT ts_ms, LAG(ts_ms) OVER (ORDER BY ts_ms) AS prev FROM {table} WHERE symbol = ?"
        f") WHERE prev IS NOT NULL AND ts_ms - prev > ? ORDER BY ts_ms",
        (step, symbol, step),
    ).fetchall()
    missing = sum(count for _, count in gaps)
    longest = sorted(((start + step, count) for start, count in gaps), key=lambda g: -g[1])
    return SeriesCheck(
        table, symbol, rows, first, last, missing, tuple(longest[:_MAX_LISTED_GAPS]), bad
    )


# {
#   "責務": {"check_database": "保存先の全表の全銘柄を調べ、取り込みの失敗の数も返す"},
#   "処理": ["読み取り専用で開く", "表ごとに銘柄を列挙して検査する",
#     "fetch_logのerrorの数を数える"],
#   "引数": {"path": "binance.sqlite3", "tables": "調べる表。省略は存在するSTEPSの全部"},
#   "戻り値": {"result": "(検査結果の一覧, 取り込みの失敗の数)"},
#   "エラー": {"sqlite3.Error": "開けない"}
# }
def check_database(
    path: Path, tables: tuple[str, ...] | None = None
) -> tuple[list[SeriesCheck], int]:
    conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=30)
    try:
        existing = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        results = []
        for table in tables or tuple(STEPS):
            if table not in existing:
                continue
            symbols = [r[0] for r in conn.execute(f"SELECT DISTINCT symbol FROM {table}")]
            results += [check_series(conn, table, symbol) for symbol in sorted(symbols)]
        errors = 0
        if "fetch_log" in existing:
            errors = conn.execute(
                "SELECT COUNT(*) FROM fetch_log WHERE status = 'error'"
            ).fetchone()[0]
        return results, errors
    finally:
        conn.close()
