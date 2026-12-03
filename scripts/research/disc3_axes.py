"""3規則の判断の記録(disc3_trades_all.csv)から、規則×荒さごとの信頼の軸を出す(探索)。

- 入力: disc3_forward_run.py が書く results/discovery/disc3_trades_all.csv(遅れ5分の行を使う)。
- 自信は規則に無いので定数(自信の軸は0扱い)。判断の確定時刻は、保有の終わりまでを切り上げた1日後とする。
- 出力: results/discovery/disc3_axes.json(規則×荒さごとの軸のベクトル)。
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from fx_trader.integration import reliability_axes as ra


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trades", type=Path, default=Path("results/discovery/disc3_trades_all.csv"))
    ap.add_argument("--out", type=Path, default=Path("results/discovery/disc3_axes.json"))
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    t = pd.read_csv(args.trades)
    t = t[t["delay"] == "5分"].sort_values("ts")
    out = {}
    for rule, g in t.groupby("rule"):
        for reg, h in [("全体", g), *[(str(k), v) for k, v in g.groupby("荒さ")]]:
            tab = {
                "ts": h["ts"].to_numpy(float),
                "dir": h["dir"].to_numpy(float),
                "conf": np.full(len(h), 0.5),
                "net": h["net"].to_numpy(float),
                "decided": h["ts"].to_numpy(float) + 86_400_000.0,
            }
            a = ra.axes_at(tab, now=float(h["ts"].max()) + 86_400_000.0)
            out[f"{rule}|{reg}"] = a
            print(
                f"{rule:14s} {reg:3s} n={a['n']:5d} 的中{a['hit']:.2f} 誤判定{a['misjudge']:.2f}"
                f" 大失敗平均{a['big_fail_mean']:7.1f} 損益比{a['payoff']:.2f} 期待{a['expectancy']:+.1f}"
                f" 前後一致{a['half_sign_agree']:.0f} 劣化{a['drift']:+.1f} 損失集中{a['loss_concentration']:.2f}"
            )
    args.out.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
