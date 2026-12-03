# {
#   "責務": {"adaptive_gate_check": "『前半の結果を後半に使えていないから効きが縮んで見えるのでは』という疑いを確かめる。ボラ高の逆張りを、固定のままと、直近の成績で自動調整(直近N日の費用後平均が正の時だけ建てる)した版で、期間別に比べる"},
#   "補足": ["調整は過去の確定した損益だけを使う(保有hold日の遅れを入れる)。固定版との差が、調整の効果。使い方: python scripts/research/adaptive_gate_check.py"]
# }
import numpy as np
import pandas as pd
from catalog_regime import regimes
from catalog_run import PERIODS, load_daily, signals

o, h, lo, c, cost = load_daily("crypto")
sig = signals(o, h, lo, c)
rg = regimes(c)["vol_hi"].shift(1)
costs = pd.Series(cost)[c.columns].to_numpy()[None, :]
for name, hold in (("M_rev_1", 1), ("M_rev_1", 5), ("V_volratio_hi_fade_1.5", 1)):
    pos = sig[name].shift(1)
    pos = pos.where(pos != 0).where(rg)
    ret = np.log(c.shift(-(hold - 1)) / o) * 1e4
    net = pos * ret - costs
    day = net.mean(axis=1)  # 銘柄平均の日ごとの費用後(建てない日はNaN)
    print(name, "保有", hold)
    for win in (60, 120, 250):
        # その日までに決済済みの損益だけで、直近win回の平均が正なら建てる
        known = day.shift(hold)
        gate = known.rolling(win, min_periods=max(10, win // 4)).mean().gt(0)
        adj = day.where(gate)
        row = []
        for per, (s0, s1) in PERIODS["crypto"].items():
            f, a = day.loc[s0:s1].dropna(), adj.loc[s0:s1].dropna()
            row.append(
                f"{per}: 固定 {f.mean():+.1f}bp(n={len(f)}) / 調整 {a.mean():+.1f}bp(n={len(a)})"
            )
        print(f"  直近{win}回の平均>0で建てる |", " | ".join(row))
