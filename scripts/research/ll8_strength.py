# レバレッジ取引(ll8)の取引を、合図の強さz・銘柄・時間帯で分けて、1回の損益と日勝率を測る(提案P18・P19)
import sys

import numpy as np
import pandas as pd

from fx_trader.integration.metrics import daily_metrics

d = pd.read_csv(sys.argv[1])
lag = int(sys.argv[2])
fee = float(sys.argv[3])
d = d[d.lag == lag].copy()
d["pnl"] = d.pnl_bp - fee
d["day"] = ((d.ts_s + 7200) // 86400).astype(int)
print(f"取引{len(d)} 遅れ{lag}s 手数料{fee}bp")
qs = np.quantile(d.z, [0, 0.5, 0.75, 0.9, 0.97, 1.0])
for lo, hi in zip(qs[:-1], qs[1:], strict=True):
    g = d[(d.z >= lo) & (d.z <= hi)]
    day = g.groupby("day").pnl.sum()
    m = daily_metrics(day.values, np.ones(len(day), bool))
    print(
        f"z {lo:5.1f}〜{hi:5.1f}: 取引{len(g):5d} 平均{g.pnl.mean():+6.2f}bp 勝ち取引{(g.pnl > 0).mean() * 100:3.0f}% 日勝率{m['win_rate'] * 100:3.0f}% 日平均{m['mean_bp']:+.0f}"
    )
for thr in (4, 5, 6, 8, 10):
    g = d[d.z >= thr]
    day = g.groupby("day").pnl.sum()
    if len(day) < 10:
        continue
    m = daily_metrics(day.values, np.ones(len(day), bool))
    print(
        f"z>={thr}: 取引{len(g)} 平均{g.pnl.mean():+.2f}bp 日{len(day)} 日勝率{m['win_rate'] * 100:.0f}%(下限{m['win_low'] * 100:.0f}) 日平均{m['mean_bp']:+.0f} 最悪{m['worst_bp']:+.0f}"
    )
for s, g in d.groupby("sym"):
    print(
        s,
        f"取引{len(g)} 平均{g.pnl.mean():+.2f}bp",
        "z>=6:",
        f"{g[g.z >= 6].pnl.mean():+.2f}bp({(g.z >= 6).sum()}件)",
    )
