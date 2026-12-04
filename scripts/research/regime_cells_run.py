"""束×局面の得意不得意が、偶然でないか、後の半分へ持ち越すかを測ります(記述の分析)。

束は稼働する流れの等配分です。局面ごとの成績は、束の全体の日平均を引いた値(局面の上乗せ)で見ます。
評価の期間を前半と後半に分け、上乗せの順位相関と符号の一致を保存します。
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).parent))
import regime_alloc_run as base_run  # noqa: E402
from fx_trader.analysis.inference_overfit import benjamini_hochberg, hac_tstat  # noqa: E402
from fx_trader.integration import regime_alloc as ra  # noqa: E402
from fx_trader.integration.admissibility import apply_pool  # noqa: E402
from fx_trader.integration.market_context import align  # noqa: E402

MIN_CELL = 60  # 全期間で表に出す日数の下限
MIN_HALF = 30  # 半分ごとの日数の下限


# {
#   "責務": {"contrast_t": "局面の日の平均と、それ以外の日の平均の差のt値を、日の順を保ったHACで返す"},
#   "処理": ["両方の平均の差の影響関数を日ごとに作る", "差を足した系列にHACのt値を当てる"],
#   "引数": {"x": "日ごとの値(欠けなし、日の順)", "inside": "局面の日の真偽"},
#   "戻り値": {"t": "t値。上乗せ(局面の日平均−全体の日平均)は差の定数倍なので同じ値"},
#   "補足": ["全体の平均を定数とみなすと、日数の多い局面でt値が小さく出ます"]
# }
def contrast_t(x: np.ndarray, inside: np.ndarray) -> float:
    share = inside.mean()
    gap = x[inside].mean() - x[~inside].mean()
    pull = np.where(
        inside, (x - x[inside].mean()) / share, -(x - x[~inside].mean()) / (1.0 - share)
    )
    return float(hac_tstat(gap + pull)["t"])


# {
#   "責務": {"cells": "束×局面の、上乗せの円(局面の日平均−束の日平均)とt値と、半分ごとの上乗せを返す"},
#   "処理": ["毎日ほぼ同じ値の束は、費用だけで揺れがないので除く",
#            "局面の内と外の差のt値を出す(全部の日が同じ局面なら除く)", "前半と後半は、それぞれの束の日平均を引く"],
#   "引数": {"daily": "日×束の損益(円)", "labels": "局面名から日ごとの局面への辞書"},
#   "戻り値": {"table": "束、局面の種類、局面、日数、上乗せ、t値、水準、半分ごとの上乗せと水準"}
# }
def cells(daily: pd.DataFrame, labels: dict) -> pd.DataFrame:
    half = np.arange(len(daily)) < len(daily) // 2
    rows = []
    for bundle in daily.columns:
        x = daily[bundle].to_numpy()
        have = np.isfinite(x)
        if have.sum() < MIN_CELL or x[have].std() <= 1e-9 * max(abs(x[have].mean()), 1.0):
            continue
        for kind, label in labels.items():
            for g in np.unique(label[label > 0]):
                at = have & (label == g)
                if at.sum() < MIN_CELL or x[at].std() <= 1e-9 * max(abs(x[at].mean()), 1.0):
                    continue
                if at.sum() == have.sum():
                    continue
                excess = x[at] - x[have].mean()
                t = contrast_t(x[have], at[have])
                row = [bundle, kind, int(g), int(at.sum()), excess.mean(), t]
                row.append(x[at].mean())
                up, level = [], []
                for part in (half, ~half):
                    both = at & part
                    enough = both.sum() >= MIN_HALF
                    level.append(x[both].mean() if enough else np.nan)
                    up.append(level[-1] - x[have & part].mean() if enough else np.nan)
                rows.append(row + up + level)
    columns = ["bundle", "kind", "regime", "days", "excess_yen", "t", "level_yen"]
    columns += ["first_half", "second_half", "first_level", "second_level"]
    return pd.DataFrame(rows, columns=columns)


# {
#   "責務": {"main": "版ごとの束×局面の表を保存し、多重性の補正と持ち越しを表示する"},
#   "引数": [],
#   "戻り値": [],
#   "副作用": ["CSVを書きます", "標準出力へ要約を書きます"]
# }
def main() -> None:
    ap = argparse.ArgumentParser(description="束×局面の得意不得意の持ち越し")
    ap.add_argument("--folder", type=Path, default=Path("results/streams"))
    ap.add_argument("--db", type=Path, default=Path("data/fx_trader.sqlite3"))
    ap.add_argument("--out", type=Path, default=Path("results/integration/sized"))
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    integrate = base_run.load_script("streams_integrate")
    cache = integrate.matrix_cache(args.folder, 200)
    if not cache.exists():  # 控えは本体の測定が手元で書いたファイルだけを読む
        raise SystemExit("行列の控えがありません。先に regime_alloc_run.py を実行します")
    raw = pd.read_pickle(cache).sort_index()
    raw = raw[raw.index <= base_run.CUT]
    bdays, level, label6, trend = base_run.btc_context(args.db)
    fdays, fx = base_run.fx_context(args.db)
    for pool in ("clean", "strict"):
        full = apply_pool(raw, pool)
        full = full[full.index >= base_run.START]
        days = full.index.to_numpy()
        labels = {
            "L1": align(bdays, level, days),
            "L2": align(bdays, label6, days),
            "L3": align(fdays, fx, days),
            "L4": align(bdays, trend, days),
            "L5": ra.weekend_labels(days),
        }
        bundles = full.columns.str.split("|").str[0]
        daily = pd.DataFrame(
            {
                b: full.loc[:, bundles == b].mean(axis=1) * base_run.YEN_PER_BP
                for b in sorted(set(bundles))
            }
        )
        table = cells(daily, labels)
        p = 2 * stats.norm.sf(table["t"].abs().to_numpy())
        table["p"] = p
        table["fdr10"] = benjamini_hochberg(p, 0.10)["reject"]
        args.out.mkdir(parents=True, exist_ok=True)
        table.round(4).to_csv(args.out / f"regime_cells_{pool}.csv", index=False)
        usable = table[table.fdr10 & (table.first_level > 0) & (table.second_level > 0)]
        both = table.dropna(subset=["first_half", "second_half"])
        agree = float((np.sign(both.first_half) == np.sign(both.second_half)).mean())
        corr = both[["first_half", "second_half"]].corr(method="spearman").iloc[0, 1]
        print(
            f"{pool}: 升 {len(table)} |t|>2 {int((table.t.abs() > 2).sum())} "
            f"FDR10%通過 {int(table.fdr10.sum())} 持ち越し {len(both)}升 "
            f"符号一致 {agree:.1%} 順位相関 {corr:+.3f}"
        )
        print(f"  FDR通過で前半も後半も局面の水準が正の升 {len(usable)}")
        top = usable.sort_values("level_yen", ascending=False).head(12)
        print(top[["bundle", "kind", "regime", "days", "level_yen", "t"]].round(2).to_string())
        for kind, g in both.groupby("kind"):
            a = float((np.sign(g.first_half) == np.sign(g.second_half)).mean())
            c = g[["first_half", "second_half"]].corr(method="spearman").iloc[0, 1]
            print(f"  {kind}: {len(g)}升 符号一致 {a:.1%} 順位相関 {c:+.3f}")


if __name__ == "__main__":
    main()
