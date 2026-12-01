# 先行遅行の追試3: 約定の遅れ(0.5秒刻み)の感度。経路を0.5秒刻みで取った期間(llref_extract_h.py)で、凍結した仕様と基準を、追加の遅延0〜3秒で測る
# 追加の遅延Lは、合図の秒が確定した時点(合図の秒の1秒後)からの遅れ。L=0が、これまでの『遅れ1秒』
# 使い方: python llref_f3.py 0.5秒刻みのnpzフォルダ
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, "/home/user/fx-trader/scripts/research")
from llref_lib import load_signals, simulate, metrics

F = sys.argv[1]
df, bn, gb, gs = load_signals(F)
bn, gb, gs = bn, gb, gs
catch = df["dir"].values * (df.pw_bp.values - df.g_move.values)
rows = []
for L in (0.0, 0.5, 1.0, 1.5, 2.0, 3.0):
    lag_s = 1.0 + L
    for name, kw in (("基準", {}), ("凍結", {"mask": catch >= 2, "target": 4, "revert": 2})):
        t = simulate(df, bn, gb, gs, lag=lag_s, hold=30, step=0.5, bn_causal=True, **kw)
        if len(t) == 0:
            continue
        size = np.clip(df.z.values[t.i] / 4.0, 0, 3) if name == "凍結" else np.ones(len(t))
        r = metrics(t, size=size, label=f"{name} 追加の遅延{L}秒")
        r["trades_day"] = r["n"] / r["days"]
        rows.append(r)
d = pd.DataFrame(rows)
cols = [
    "label",
    "n",
    "trades_day",
    "per_trade",
    "per_trade_w",
    "trade_win",
    "days",
    "day_win",
    "day_win_lo",
    "day_sharpe",
    "worst_day",
]
pd.set_option("display.width", 250)
print(d[cols].round(3).to_string(index=False))
