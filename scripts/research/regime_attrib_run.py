"""局面別の配分の版と基準の円の差を、束と局面へ分けて保存します。

局面、版、期間は regime_alloc_run.py と同じです。帰無は回しません(記述の分解です)。
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from fx_trader.integration import regime_alloc as ra
from fx_trader.integration.admissibility import keep_columns
from fx_trader.integration.market_context import align
from fx_trader.integration.regime_attrib import difference_table

sys.path.insert(0, str(Path(__file__).parent))
import regime_alloc_run as base_run  # noqa: E402


# {
#   "責務": {"main": "15の版の、束×局面の円の差をCSVへ保存する"},
#   "引数": [],
#   "戻り値": [],
#   "副作用": ["CSVを書きます", "標準出力へ版ごとの差の合計を書きます"]
# }
def main() -> None:
    ap = argparse.ArgumentParser(description="局面別の配分の差の分解")
    ap.add_argument("--folder", type=Path, default=Path("results/streams"))
    ap.add_argument("--db", type=Path, default=Path("data/fx_trader.sqlite3"))
    ap.add_argument("--pool", choices=("clean", "strict"), default="clean")
    ap.add_argument("--out", type=Path, default=Path("results/integration"))
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    integrate = base_run.load_script("streams_integrate")
    cache = integrate.matrix_cache(args.folder, 200)
    # 控えは本体の測定が手元で書いたファイルだけを読む(外部から受け取らない)
    if not cache.exists():
        raise SystemExit("行列の控えがありません。先に regime_alloc_run.py を実行します")
    full = pd.read_pickle(cache).sort_index()
    full = full[keep_columns(full.columns, args.pool)]
    full = full[full.index <= base_run.CUT]
    mean = ra.overall_mean(full.to_numpy())
    at = full.index >= base_run.FIRST
    m, mean, days = full.to_numpy()[at], mean[at], full.index.to_numpy()[at]
    bdays, level, label6, trend = base_run.btc_context(args.db)
    fdays, fx = base_run.fx_context(args.db)
    labels = {
        "L1": align(bdays, level, days),
        "L2": align(bdays, label6, days),
        "L3": align(fdays, fx, days),
        "L4": align(bdays, trend, days),
        "L5": ra.weekend_labels(days),
    }
    bundles = full.columns.str.split("|").str[0].to_numpy()
    start = int(np.searchsorted(days, base_run.START))
    out = []
    for kind, label in labels.items():
        stats = ra.group_stats(m, label)
        base = ra.weights("Fu", m, label, mean=mean)
        for v in ra.VARIANTS:
            other = ra.weights(v, m, label, mean=mean, stats=stats)
            rows = difference_table(m, base, other, bundles, label, start=start)
            for r in rows:
                for key in ("base", "other", "diff"):
                    r[key] = round(r[key] * base_run.YEN_PER_BP, 1)
                out.append({"variant": f"{kind}-{v}", **r})
            print(f"{kind}-{v} 差{sum(r['diff'] for r in rows):+.0f}円")
    args.out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(out).to_csv(args.out / f"regime_attrib_{args.pool}.csv", index=False)


if __name__ == "__main__":
    main()
