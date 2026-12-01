# 先行遅行の改善1: 基準の再現、(b)変動での建玉・閾値、(c)実効スプレッド、(d)出口、(e)同時建玉の上限
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, "/home/user/fx-trader/scripts/research")
from llref_lib import load_signals, simulate, windows, show, metrics, day_index

F = sys.argv[1]
df, bn, gb, gs = load_signals(F)
print("合図", len(df), "日数", df.date.nunique(), df.groupby("sym").size().to_dict())
rows = []
# 基準: 遅れ1/2/3、保有30
for lag in (1, 2, 3):
    t = simulate(df, bn, gb, gs, lag=lag, hold=30)
    rows += windows(t, label=f"基準 遅れ{lag} 保有30")[:1]
    if lag == 1:
        base = t
        for sym in ("BTC", "ETH", "SOL"):
            rows.append(metrics(t[t.sym == sym], label=f"  基準lag1 {sym}"))
show(rows)
print("\n== 基準(遅れ1,保有30)の窓別")
show(windows(base, label="基準"))
