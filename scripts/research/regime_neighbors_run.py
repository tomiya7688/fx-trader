"""合格した局面別の配分の版を、設定の周辺でずらして測ります(結果を見た後の確認)。

同じ版を、基準の平均の行数、局面を探す行数、稼働日の下限を変えて測り、
差の円、日シャープの差、年ごとの符号、HACのt値、定常ブートストラップの区間を保存します。
版 clean では、差を「strictにもある流れ」と「cleanだけの流れ」へ分けます。
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import regime_alloc_run as base_run  # noqa: E402
from fx_trader.analysis.inference_overfit import hac_tstat, stationary_bootstrap_ci  # noqa: E402
from fx_trader.integration import regime_alloc as ra  # noqa: E402
from fx_trader.integration.admissibility import apply_pool  # noqa: E402
from fx_trader.integration.market_context import align  # noqa: E402
from fx_trader.integration.regime_attrib import bundle_pnl  # noqa: E402

WINDOWS = (250, 500, 750)
MIN_DAYS = (15, 30, 60)
MEAN_WINDOWS = (125, 250, 500)
LONGEST = max(WINDOWS)


# {
#   "責務": {"measure": "1つの設定の、版と基準の差の成績を返す"},
#   "引数": {"m": "日×流れの損益", "mean": "基準の平均", "label": "日ごとの局面", "days": "日番号",
#            "kind": "版(V1、V2、V3)", "window": "局面を探す行数", "min_days": "稼働日の下限"},
#   "戻り値": {"row": "基準と版の円、差の円、日シャープの差、正の年、t値、差の区間(円/年)"}
# }
def measure(m, mean, label, days, kind: str, window: int, min_days: int) -> dict:
    stats = ra.group_stats(m, label, window=window)
    ev = days >= base_run.START
    base = ra.portfolio(m, *ra.weights("Fu", m, label, mean=mean))[ev]
    other = ra.portfolio(m, *ra.weights(kind, m, label, mean=mean, stats=stats, min_days=min_days))[
        ev
    ]
    diff = (other - base) * base_run.YEN_PER_BP
    years = pd.to_datetime(days[ev], unit="D").year
    wins = [
        ra.sharpe(other[years == y]) - ra.sharpe(base[years == y]) > 0 for y in sorted(set(years))
    ]
    low, high = stationary_bootstrap_ci(diff, b=4000)["ci"]
    return {
        "base_yen": float(base.sum() * base_run.YEN_PER_BP),
        "other_yen": float(other.sum() * base_run.YEN_PER_BP),
        "diff_yen": float(diff.sum()),
        "sharpe_diff": ra.sharpe(other) - ra.sharpe(base),
        "years_positive": int(sum(wins)),
        "years": len(wins),
        "hac_t": float(hac_tstat(diff)["t"]),
        "per_year_low_yen": float(low * 365),
        "per_year_high_yen": float(high * 365),
    }


# {
#   "責務": {"main": "周辺の設定の表と、版cleanの差の流れの群への分解を保存する"},
#   "引数": [],
#   "戻り値": [],
#   "副作用": ["CSVを書きます", "標準出力へ要約を書きます"]
# }
def main() -> None:
    ap = argparse.ArgumentParser(description="局面別の配分の周辺の確認")
    ap.add_argument("--folder", type=Path, default=Path("results/streams"))
    ap.add_argument("--db", type=Path, default=Path("data/fx_trader.sqlite3"))
    ap.add_argument("--variant", default="L1-V3")
    ap.add_argument("--out", type=Path, default=Path("results/integration/sized"))
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    kind_label, kind = args.variant.split("-")
    integrate = base_run.load_script("streams_integrate")
    cache = integrate.matrix_cache(args.folder, 200)
    if not cache.exists():  # 控えは本体の測定が手元で書いたファイルだけを読む
        raise SystemExit("行列の控えがありません。先に regime_alloc_run.py を実行します")
    raw = pd.read_pickle(cache).sort_index()
    raw = raw[raw.index <= base_run.CUT]
    first = base_run.START - LONGEST
    bdays, level, label6, trend = base_run.btc_context(args.db)
    fdays, fx = base_run.fx_context(args.db)
    rows, matrices = [], {}
    for pool in ("clean", "strict"):
        full = apply_pool(raw, pool)
        at = full.index >= first
        m, days = full.to_numpy()[at], full.index.to_numpy()[at]
        labels = {
            "L1": align(bdays, level, days),
            "L2": align(bdays, label6, days),
            "L3": align(fdays, fx, days),
            "L4": align(bdays, trend, days),
            "L5": ra.weekend_labels(days),
        }
        label = labels[kind_label]
        for mean_window in MEAN_WINDOWS:
            mean = full.rolling(mean_window, min_periods=ra.MINP).mean().shift(1).to_numpy()[at]
            for window in WINDOWS:
                for min_days in MIN_DAYS:
                    row = measure(m, mean, label, days, kind, window, min_days)
                    rows.append(
                        {
                            "pool": pool,
                            "variant": args.variant,
                            "mean_window": mean_window,
                            "regime_window": window,
                            "min_days": min_days,
                            **row,
                        }
                    )
        mean = ra.overall_mean(full.to_numpy())[at]
        matrices[pool] = (full.columns, m, mean, label, days)
    table = pd.DataFrame(rows)
    args.out.mkdir(parents=True, exist_ok=True)
    table.round(5).to_csv(args.out / f"regime_neighbors_{args.variant}.csv", index=False)
    for pool, g in table.groupby("pool"):
        print(
            f"{pool}: 差の円 中央{g['diff_yen'].median():+.0f} 最小{g['diff_yen'].min():+.0f} "
            f"最大{g['diff_yen'].max():+.0f} 正の設定{int((g['diff_yen'] > 0).sum())}/{len(g)} "
            f"版の円が正{int((g['other_yen'] > 0).sum())}/{len(g)}"
        )
        base = g[(g.mean_window == ra.WIN) & (g.regime_window == 500) & (g.min_days == 30)]
        print(base.iloc[0].to_string())

    # 版cleanの差を、strictにもある流れと、cleanだけの流れへ分ける
    names, m, mean, label, days = matrices["clean"]
    only = np.where(names.isin(matrices["strict"][0]), "strictにもある", "cleanだけ")
    ev = days >= base_run.START
    groups, a = bundle_pnl(m, *ra.weights("Fu", m, label, mean=mean), only)
    _, b = bundle_pnl(m, *ra.weights(kind, m, label, mean=mean), only)
    split = pd.DataFrame(
        {
            "group": groups,
            "streams": [int((only == g).sum()) for g in groups],
            "base_yen": a[ev].sum(axis=0) * base_run.YEN_PER_BP,
            "other_yen": b[ev].sum(axis=0) * base_run.YEN_PER_BP,
        }
    )
    split["diff_yen"] = split["other_yen"] - split["base_yen"]
    split.round(1).to_csv(args.out / f"regime_pool_split_{args.variant}.csv", index=False)
    print(split.to_string(index=False))


if __name__ == "__main__":
    main()
