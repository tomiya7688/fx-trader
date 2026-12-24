"""日の局面の欠けの閾値について、旧版(全期間の中央値)と今の因果版の局面の列を比べます。

旧版は git の履歴から読みます。2026-08-29以降の行は使いません。
記録は docs/verification/20261224-regime-causal-default.md です。
"""

import argparse
import json
import sqlite3
import subprocess
import sys
import types
from pathlib import Path

import numpy as np

from fx_trader.integration import regime
from fx_trader.integration.market_context import align

sys.path.insert(0, str(Path(__file__).parent))
import regime_alloc_run as base_run  # noqa: E402

OLD_REF = "034b343b~1:src/fx_trader/integration/regime.py"  # 閾値を直す前の版


# {
#   "責務": {"load_old": "git の履歴から、閾値を直す前の局面の部品を読む"},
#   "処理": ["git show で旧版の原文を取り出し、別のモジュールとして実行する"],
#   "引数": [],
#   "戻り値": {"module": "旧版の daily_features と causal_labels を持つモジュール"}
# }
def load_old() -> types.ModuleType:
    source = subprocess.run(
        ["git", "show", OLD_REF], capture_output=True, check=True, encoding="utf-8"
    ).stdout
    module = types.ModuleType("regime_old")
    exec(compile(source, OLD_REF, "exec"), module.__dict__)
    return module


# {
#   "責務": {"five_minute_close": "1銘柄の1分足を、打ち切りの日までの5分の格子の終値にする"},
#   "処理": ["1分足を時刻順に読み、同じ格子では後の足を残す"],
#   "引数": {"con": "価格のデータベース接続", "key": "source、symbol、price_type の組"},
#   "戻り値": {"grid": "最初の足の時刻と終値の列の組。行がなければ None"}
# }
def five_minute_close(con, key):
    rows = con.execute(
        "select start_ms, cast(close as real) from bars where source=? and symbol=? "
        "and price_type=? and timeframe='1m' and start_ms<? order by start_ms",
        (*key, (base_run.CUT + 1) * base_run.DAY_MS),
    )
    a = np.fromiter(rows, dtype=np.dtype([("t", "i8"), ("c", "f8")]))
    if len(a) == 0:
        return None
    t0 = (a["t"][0] // base_run.BAR_MS) * base_run.BAR_MS
    slot = (a["t"] - t0) // base_run.BAR_MS
    close = np.full(int(slot[-1]) + 1, np.nan)
    close[slot] = a["c"]
    return t0, close


# {
#   "責務": {"compare": "1銘柄の実現変動と6場面を旧版と因果版で比べる"},
#   "処理": ["両版で日ごとの値を作る", "違う日を数え、配分が局面を使う最初の日以降の分も数える"],
#   "引数": {"old": "旧版のモジュール", "t0": "最初の足の時刻", "close": "5分の終値"},
#   "戻り値": {"row": "日数と違う日の数、違う日の日付(場面)の最後、配分の区間で違う日の数"}
# }
def compare(old, t0, close) -> dict:
    days, old_rv, _, old_eff = old.daily_features(t0, base_run.BAR_MS, close)
    new_days, new_rv, _, new_eff = regime.daily_features(t0, base_run.BAR_MS, close)
    if not np.array_equal(days, new_days):
        raise SystemExit("旧版と因果版で日の並びが違います")
    old_label, _ = old.causal_labels(old_rv, old_eff)
    new_label, _ = regime.causal_labels(new_rv, new_eff)
    differ = old_label != new_label
    last = days[differ][-1] if differ.any() else None
    return {
        "days": int(len(days)),
        "rv_diff_days": int(np.sum(~((old_rv == new_rv) | (np.isnan(old_rv) & np.isnan(new_rv))))),
        "label6_diff_days": int(differ.sum()),
        "label6_last_diff": None if last is None else str(np.datetime64(int(last), "D")),
        "label6_diff_days_in_alloc": int(np.sum(differ & (days >= base_run.FIRST))),
    }


# {
#   "責務": {"allocation_columns": "配分の測定が使うBTCの局面の列(L1とL2)が、両版で同じかを確かめる"},
#   "処理": ["BTCの日ごとの局面を作る", "局面を使う区間の暦の日へそろえて比べる"],
#   "引数": {"old": "旧版のモジュール", "t0": "最初の足の時刻", "close": "BTCの5分の終値"},
#   "戻り値": {"row": "区間の日数と、L1・L2の列が完全に同じかの真偽"}
# }
def allocation_columns(old, t0, close) -> dict:
    span = np.arange(base_run.FIRST, base_run.CUT + 1)
    columns = []
    for module in (old, regime):
        days, rv, _, eff = module.daily_features(t0, base_run.BAR_MS, close)
        label6, _ = module.causal_labels(rv, eff)
        level = np.where(label6 == 0, 0, (label6 - 1) // 2 + 1)
        columns.append((align(days, level, span), align(days, label6, span)))
    return {
        "days": int(len(span)),
        "L1_equal": bool(np.array_equal(columns[0][0], columns[1][0])),
        "L2_equal": bool(np.array_equal(columns[0][1], columns[1][1])),
    }


# {
#   "責務": {"main": "銘柄ごとの差と、配分が使う列の一致を測って保存する"},
#   "引数": [],
#   "戻り値": [],
#   "副作用": ["JSONを書きます", "標準出力へ要約を書きます"]
# }
def main() -> None:
    ap = argparse.ArgumentParser(description="旧版と因果版の局面の列を比べる")
    ap.add_argument("--db", type=Path, default=Path("data/fx_trader.sqlite3"))
    ap.add_argument(
        "--series",
        type=Path,
        default=Path("results/integration/causal-remeasure/label_compare.json"),
        help="比べる銘柄の一覧(キーが source/symbol/price_type のJSON)",
    )
    ap.add_argument("--out", type=Path, default=Path("results/integration/causal-remeasure"))
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    keys = list(json.loads(args.series.read_text(encoding="utf-8")))
    old = load_old()
    con = sqlite3.connect(f"file:{args.db.as_posix()}?mode=ro", uri=True)
    result = {}
    for name in keys:
        grid = five_minute_close(con, name.split("/"))
        result[name] = {"skip": "no 1m rows"} if grid is None else compare(old, *grid)
        print(name, result[name], flush=True)
    columns = allocation_columns(old, *five_minute_close(con, ("gmo_crypto", "BTC", "trade")))
    con.close()
    print("配分の列", columns)
    args.out.mkdir(parents=True, exist_ok=True)
    for file, body in (("label_compare.json", result), ("allocation_columns.json", columns)):
        (args.out / file).write_text(
            json.dumps(body, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
        )


if __name__ == "__main__":
    main()
