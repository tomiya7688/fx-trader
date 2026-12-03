"""3規則の『信号の強さ』が自信として使えるか(較正・順位力・過信)を測る(探索)。

- 入力: results/discovery/disc3_trades_all.csv(強さ列つき。遅れ5分)。
- 規則ごとに、強さの順位と費用後損益の順位相関を、全体・前半・後半で出し、強さの3分位ごとの平均を出す。
- 自信の使い道: 強さで建玉を変える(下位1/3=0.5、中=1、上位1/3=1.5。分位は直前までの強さの分布)と、日の平均・最悪日が一定の建玉よりどうなるか。
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from fx_trader.integration import reliability_axes as ra


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trades", type=Path, default=Path("results/discovery/disc3_trades_all.csv"))
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    t = pd.read_csv(args.trades)
    t = t[(t["delay"] == "5分") & (t["強さ"] > 0)].sort_values("ts").reset_index(drop=True)
    for rule, g in t.groupby("rule"):
        g = g.sort_values("ts").reset_index(drop=True)
        n = len(g)
        h = n // 2
        cor = lambda d: ra._spearman(d["強さ"].to_numpy(), d["net"].to_numpy())  # noqa: E731
        # 強さの3分位(直前までの強さの分布で決める。最初の200件は一定)
        s = g["強さ"]
        q1 = s.shift(1).expanding(200).quantile(1 / 3)
        q2 = s.shift(1).expanding(200).quantile(2 / 3)
        size = np.where(q1.isna(), 1.0, np.where(s <= q1, 0.5, np.where(s <= q2, 1.0, 1.5)))
        g["size"] = size
        day = (g["ts"] + 2 * 3600 * 1000) // 86_400_000
        base = g.groupby(day)["net"].sum()
        sized = (g["net"] * g["size"]).groupby(day).sum()
        tert = pd.qcut(s, 3, labels=["弱", "中", "強"])
        by = g.groupby(tert, observed=True)["net"].agg(["mean", "count"])
        print(
            f"{rule}: 強さと損益の順位相関 全体{cor(g):+.3f} 前半{cor(g.iloc[:h]):+.3f} 後半{cor(g.iloc[h:]):+.3f}"
        )
        print(
            "  3分位の平均bp:",
            {k: round(float(v["mean"]), 1) for k, v in by.iterrows()},
            "件数",
            dict(by["count"]),
        )
        print(
            f"  一定の建玉 日平均{base.mean():+.1f} 最悪日{base.min():+.0f} / 強さで建玉 日平均{sized.mean():+.1f}(平均建玉{g['size'].mean():.2f}) 最悪日{sized.min():+.0f}"
        )


if __name__ == "__main__":
    main()
