"""続く流れの基準の配分(Fu)の円を、束ごとに費用の前と費用に分けて保存します(記述の分解です)。

重みは差し引きの成績で作ったFuのままです。費用を引かない成績で重みを作り直しません。
流れの版、期間、続く流れの定義は regime_forward_run.py と同じで、行列の控えを先に作る必要があります。
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from fx_trader.integration import regime_alloc as ra
from fx_trader.integration.admissibility import POOLS, apply_pool, size_factor
from fx_trader.integration.regime_attrib import bundle_pnl
from fx_trader.integration.regime_forward import continuing
from fx_trader.integration.stream_cost import fee_bp

sys.path.insert(0, str(Path(__file__).parent))
import regime_alloc_run as base_run  # noqa: E402


# {
#   "責務": {"main": "束ごとの差し引きの円、費用の円、費用の前の円を、評価の期間で出してCSVへ保存する"},
#   "引数": [],
#   "戻り値": [],
#   "副作用": ["CSVを書きます", "標準出力へ要約を書きます"],
#   "エラー": {"SystemExit": "行列の控えがない場合"}
# }
def main() -> None:
    ap = argparse.ArgumentParser(description="続く流れの基準の配分の費用の分解")
    ap.add_argument("--folder", type=Path, default=Path("results/streams"))
    ap.add_argument("--pool", choices=POOLS, default="strict")
    ap.add_argument("--out", type=Path, default=Path("results/integration/sized"))
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    integrate = base_run.load_script("streams_integrate")
    cache = integrate.matrix_cache(args.folder, 200)
    tcache = cache.with_name(f"{cache.stem}_trades.pkl")
    if not (cache.exists() and tcache.exists()):
        raise SystemExit("行列の控えがありません。先に regime_forward_run.py を実行します")
    # 控え(pickle)は本体の測定が手元で書いたファイルだけを読む(外部から受け取らない)
    raw = pd.read_pickle(cache).sort_index()
    whole = apply_pool(raw, args.pool)
    alive = continuing(whole, base_run.CUT)
    full = whole.loc[whole.index <= base_run.CUT, alive]
    m = full.to_numpy()
    w, denom = ra.weights("Fu", m, np.zeros(len(m), dtype=int))
    count = pd.read_pickle(tcache).reindex(raw.index)[raw.columns]
    count = count.reindex(index=full.index, columns=full.columns).where(full.notna()).fillna(0)
    # 費用は取引数×1取引の費用で、流れの建玉の係数を掛ける。分からない流れは欠けにする
    fees = np.array([np.nan if fee_bp(c) is None else fee_bp(c) for c in full.columns])
    scale = np.array([size_factor(c) for c in full.columns])
    cost = np.where(full.notna(), count.to_numpy() * np.nan_to_num(fees) * scale, np.nan)
    bundles = full.columns.str.split("|").str[0].to_numpy()
    names, net = bundle_pnl(m, w, denom, bundles)
    _, paid = bundle_pnl(cost, w, denom, bundles)
    ev = full.index.to_numpy() >= base_run.START
    rows = []
    for j, name in enumerate(names):
        cols = bundles == name
        known = bool(np.isfinite(fees[cols]).all())
        n = float(net[ev, j].sum() * base_run.YEN_PER_BP)
        c = float(paid[ev, j].sum() * base_run.YEN_PER_BP) if known else np.nan
        rows.append(
            {
                "bundle": str(name),
                "streams": int(cols.sum()),
                "net_yen": n,
                "cost_yen": c,
                "gross_yen": n + c,
            }
        )
    table = pd.DataFrame(rows).sort_values("net_yen")
    args.out.mkdir(parents=True, exist_ok=True)
    table.round(1).to_csv(args.out / f"regime_cost_split_{args.pool}.csv", index=False)
    print(table.round(0).to_string(index=False))
    print("合計", round(float(table.net_yen.sum())), "費用が分かる束の計")
    print(
        table.dropna()[["streams", "net_yen", "cost_yen", "gross_yen"]].sum().round(0).to_string()
    )


if __name__ == "__main__":
    main()
