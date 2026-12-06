"""判断の単位の表を作り、規則ごとの費用の前・費用・費用の後(bp)と円の合計を出す。

設計: docs/features/evolved-experts.md の実装の順序1。
使い方: python scripts/research/units_table_run.py --disc <disc3_trades_all.csv> [他の表]
"""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from disc3_canonical_rescore import DELAY_MS, load  # noqa: E402
from disc3_margin_alloc import TABLE_COST_BP  # noqa: E402
from disc3_yen import HOLD_MIN, p99_concurrent  # noqa: E402

from fx_trader.costs import load_cost_model  # noqa: E402
from fx_trader.evolve import units  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]


# {
#   "責務": {"main": "判断の単位の表を作り、規則ごとの集計をJSONへ書く"},
#   "引数": [],
#   "戻り値": [],
#   "副作用": {"ファイル": "--out に集計を書く(表の本体はGit管理に入れない)"}
# }
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--disc", type=Path, nargs="+", required=True)
    ap.add_argument("--before", default="2026-08-29")
    ap.add_argument("--delay", default="5分")
    ap.add_argument("--capital", type=float, default=100_000)
    ap.add_argument("--lev", type=float, default=2.0)
    ap.add_argument("--out", type=Path, default=ROOT / "results/evolve/units_summary.json")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    cut = pd.Timestamp(args.before, tz="UTC").value // 10**6
    raw = load(args.disc, args.delay, 0, cut)
    hold = raw["rule"].map(HOLD_MIN) * 60_000
    k, _ = p99_concurrent(raw["ts"].to_numpy(), hold.to_numpy())
    notional = args.lev * args.capital / k
    model = load_cost_model()

    # 正本の費用(価格差は中央値の版)
    def cost(sym, entry, hold_ms, size):
        return model.table(sym, entry, hold_ms, size, quantile="median")["total_bp"].to_numpy()

    t = units.build_units(raw, HOLD_MIN, TABLE_COST_BP, DELAY_MS, cost, notional)
    rows = {}
    for rule, g in t.groupby("rule"):
        rows[rule] = {
            "件数": int(len(g)),
            "費用の前bp": round(float(g["gross_bp"].mean()), 3),
            "費用bp": round(float(g["cost_bp"].mean()), 3),
            "費用の後bp": round(float(g["net_bp"].mean()), 3),
            "円の合計": round(float(g["yen"].sum())),
        }
    out = {
        "期間": [int(t["ts"].min()), int(t["ts"].max())],
        "同時の上限k": int(k),
        "建玉円": round(notional),
        "全体": {
            "件数": int(len(t)),
            "費用の前bp": round(float(t["gross_bp"].mean()), 3),
            "費用の後bp": round(float(t["net_bp"].mean()), 3),
            "円の合計": round(float(t["yen"].sum())),
        },
        "規則": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
