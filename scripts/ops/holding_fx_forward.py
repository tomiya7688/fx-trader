# ruff: noqa: E501
# {
#   "責務": {"main": "版Bの持つ分(1306.T)の前向きの記録を、1回分だけ取り込み・照合・追記する"},
#   "処理": [
#     "1306.Tの日足を backfill-yahoo で取り込み直す(失敗なら何も書かず停止)",
#     "固定の設定の由来(版1の設定のSHA256)を確かめる",
#     "保存済みの行の買付と終値を取り込み直した足と照合し、一致した時だけ今日より前の新しい日を追記する"
#   ],
#   "引数": {"today": "今日(UTC、ISO形式)。省略時は実行時刻の日付。テストで固定する"},
#   "戻り値": ["終了コード(成功0、取り込み・照合・設定の不一致は1)"],
#   "副作用": ["results/holding_fx_forward/v1.jsonl に行を追記する", "yahoo_aux.sqlite3 を backfill-yahoo で更新する"],
#   "補足": ["開始日より前の足は読まない。売買はしない。定期実行の登録は daily_forward.py の1節だけ"]
# }
from __future__ import annotations

import datetime as dt
import hashlib
import json
import sqlite3
import subprocess
import sys
import tomllib
from pathlib import Path

import numpy as np

from fx_trader.predict.equity_units import load_split_events, lot_units_by_day
from fx_trader.predict.holding_fx_forward import buy_plan, check_frozen, extend

CONFIG = Path("config/holding_fx_forward.toml")
EPOCH = dt.date(1970, 1, 1)
MS_PER_DAY = 86_400_000


# {
#   "責務": {"day_number": "ISO形式の暦日を1970-01-01からの日数にする"},
#   "引数": {"text": "ISO形式の日付"},
#   "戻り値": "日数"
# }
def day_number(text: str) -> int:
    return (dt.date.fromisoformat(text) - EPOCH).days


# {
#   "責務": {"lot_overrides": "scoreboard.toml の単元の上書きを、最初に見つかった表から返す"},
#   "引数": {"node": "設定の辞書"},
#   "戻り値": "銘柄 → 口数の辞書(無ければ空)"
# }
def lot_overrides(node: dict) -> dict:
    if "lot_overrides" in node:
        return {k: float(v) for k, v in node["lot_overrides"].items()}
    for value in node.values():
        if isinstance(value, dict):
            found = lot_overrides(value)
            if found:
                return found
    return {}


# {
#   "責務": {"read_bars": "開始日から今日の前日までの1306.Tの日足を、読み取り専用で古い順に返す"},
#   "処理": ["yahoo_1d・1分足の枠の、取引の行(trade)だけを読む", "開始ms(UTC 0時)から暦日に直す"],
#   "引数": {"db": "yahoo_aux.sqlite3", "symbol": "銘柄", "start": "開始日", "today": "今日(UTC)。この日は含まない"},
#   "戻り値": "(日付, 寄値, 終値) の列"
# }
def read_bars(db: Path, symbol: str, start: str, today: str) -> list[tuple[str, float, float]]:
    lo = day_number(start) * MS_PER_DAY
    hi = day_number(today) * MS_PER_DAY
    con = sqlite3.connect(f"file:{db.as_posix()}?mode=ro", uri=True)
    try:
        rows = con.execute(
            "SELECT start_ms, open, close FROM bars WHERE source='yahoo_1d' AND symbol=? "
            "AND timeframe='1m' AND price_type='trade' AND start_ms>=? AND start_ms<? ORDER BY start_ms",
            (symbol, lo, hi),
        ).fetchall()
    finally:
        con.close()
    return [
        ((EPOCH + dt.timedelta(days=int(ms // MS_PER_DAY))).isoformat(), float(o), float(c))
        for ms, o, c in rows
    ]


# {
#   "責務": {"read_rows": "保存済みの行(JSON Lines)を古い順に読む。無ければ空"},
#   "引数": {"path": "行のファイル"},
#   "戻り値": "行の辞書の列"
# }
def read_rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


# {
#   "責務": {"main": "取り込み・設定の確認・照合・追記を1回分行い、終了コードを返す"},
#   "処理": ["取り込みに失敗したら、何も書かずに1を返す", "設定の由来のハッシュが違えば1を返す", "新しい行が無ければ0を返す"],
#   "引数": {},
#   "戻り値": ["終了コード"],
#   "副作用": ["取り込みの子プロセスを起動する", "出力ファイルに追記する"]
# }
def main(today: str | None = None) -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    cfg = tomllib.loads(CONFIG.read_text(encoding="utf-8"))
    symbol = cfg["etf"]["symbol"]
    today = today or dt.datetime.now(dt.UTC).date().isoformat()

    ingest = subprocess.run(
        [
            sys.executable,
            "-m",
            "fx_trader",
            "backfill-yahoo",
            "--interval",
            "1d",
            "--symbol",
            symbol,
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if ingest.returncode != 0:
        print(f"取り込み失敗({symbol}、終了コード {ingest.returncode}): 何も書きません")
        return 1

    source = Path(cfg["source_config"])
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    if digest != cfg["source_sha256"]:
        print(f"固定の由来が変わりました({source}): 規則を確かめるまで停止します")
        return 1

    db = Path(cfg["paths"]["db"])
    out = Path(cfg["paths"]["out"])
    bars = read_bars(db, symbol, cfg["start"], today)
    rows = read_rows(out)
    try:
        check_frozen(rows, bars)
    except ValueError as e:
        print(f"照合に失敗: {e}")
        return 1

    cost_side = cfg["cost"]["fee_per_side"] + cfg["cost"]["spread_rate"] / 2
    scoreboard = tomllib.loads(Path(cfg["etf"]["scoreboard_file"]).read_text(encoding="utf-8"))
    lots = lot_overrides(scoreboard)
    splits_all = Path(cfg["etf"]["splits_file"])

    def make_buy(day: str, opened: float) -> dict:
        # 単元は買付日までに分かっている分割だけで決める(固定の規則と同じ)
        splits, _ = load_split_events(splits_all, day, day_number)
        step = float(
            lot_units_by_day(
                np.array([day_number(day)]),
                cfg["etf"]["default_lot"],
                symbol,
                lots,
                splits.get(symbol, []),
                1.0,
            )[0]
        )
        return buy_plan(day, opened, cfg["etf"]["budget_jpy"], cost_side, step)

    new = extend(rows, bars, cfg["start"], today, make_buy)
    if not new:
        print(f"新しい行はありません(今日より前、開始 {cfg['start']} 以後の足が無い)")
        return 0
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("a", encoding="utf-8") as f:
        for row in new:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    last = new[-1]
    print(
        f"追記 {len(new)}行 最後 {last['date']} 売った場合の円 {last['cumulative_sell_now_yen']:+.0f}"
        f" 最高からの下げ {last['drawdown_yen']:.0f}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
