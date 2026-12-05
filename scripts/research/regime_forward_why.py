"""続く流れで基準の配分が負ける理由を、束と年へ分けて保存します(記述の分解です)。

流れの版、期間、続く流れの定義は regime_forward_run.py と同じです。
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from fx_trader.integration import regime_alloc as ra
from fx_trader.integration.admissibility import POOLS, apply_pool
from fx_trader.integration.regime_attrib import bundle_pnl
from fx_trader.integration.regime_forward import continuing

sys.path.insert(0, str(Path(__file__).parent))
import regime_alloc_run as base_run  # noqa: E402


# {
#   "責務": {"main": "束ごとに、Fuの円の寄与、等配分の1日の円、取引1回の損益を、年ごとに出してCSVへ保存する"},
#   "引数": [],
#   "戻り値": [],
#   "副作用": ["CSVを書きます", "標準出力へ要約を書きます"]
# }
def main() -> None:
    ap = argparse.ArgumentParser(description="続く流れの基準の配分の分解")
    ap.add_argument("--folder", type=Path, default=Path("results/streams"))
    ap.add_argument("--pool", choices=POOLS, default="strict")
    ap.add_argument("--out", type=Path, default=Path("results/integration/sized"))
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    integrate = base_run.load_script("streams_integrate")
    cache = integrate.matrix_cache(args.folder, 200)
    tcache = cache.with_name(f"{cache.stem}_trades.pkl")
    # 控えは本体の測定が手元で書いたファイルだけを読む(外部から受け取らない)
    if not (cache.exists() and tcache.exists()):
        raise SystemExit("行列の控えがありません。先に regime_forward_run.py を実行します")
    raw = pd.read_pickle(cache).sort_index()
    whole = apply_pool(raw, args.pool)
    alive = continuing(whole, base_run.CUT)
    full = whole.loc[whole.index <= base_run.CUT, alive]
    trades = apply_pool(pd.read_pickle(tcache).reindex(raw.index)[raw.columns], "all")
    trades = trades.reindex(index=full.index, columns=full.columns).where(full.notna())
    m = full.to_numpy()
    w, denom = ra.weights("Fu", m, np.zeros(len(m), dtype=int))
    bundles = full.columns.str.split("|").str[0].to_numpy()
    names, part = bundle_pnl(m, w, denom, bundles)
    ev = full.index.to_numpy() >= base_run.START
    years = pd.to_datetime(full.index.to_numpy()[ev], unit="D").year
    rows = []
    for j, name in enumerate(names):
        cols = full.loc[:, bundles == name].to_numpy()[ev]
        count = trades.loc[:, bundles == name].to_numpy()[ev]
        for y in sorted(set(years)):
            x, c = cols[years == y], count[years == y]
            have = np.isfinite(x)
            if not have.any():
                continue
            rows.append(
                {
                    "bundle": str(name),
                    "streams": int(cols.shape[1]),
                    "year": int(y),
                    "fu_yen": float(part[ev][years == y, j].sum() * base_run.YEN_PER_BP),
                    "equal_yen_per_stream_day": float(x[have].mean() * base_run.YEN_PER_BP),
                    "trades_per_stream_day": float(np.nansum(c) / have.sum()),
                    "bp_per_trade": float(x[have].sum() / np.nansum(c)) if np.nansum(c) else np.nan,
                }
            )
    table = pd.DataFrame(rows)
    args.out.mkdir(parents=True, exist_ok=True)
    table.round(3).to_csv(args.out / f"regime_forward_why_{args.pool}.csv", index=False)
    total = table.groupby("bundle")["fu_yen"].sum().sort_values()
    print(table.groupby("year")["fu_yen"].sum().round(0).to_string())
    print(total.round(0).to_string())


if __name__ == "__main__":
    main()
