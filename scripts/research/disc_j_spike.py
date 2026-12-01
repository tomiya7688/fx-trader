# 見つけた規則の厳密な検証(未来を使わない版): 出来高・値幅が直近の異常(銘柄ごとに過去90日の分位を超える)の時、直近の動きの逆に建てる(行き過ぎの戻り)
# 分位の基準は、各銘柄の直前2160行(約90日)だけ。今の行は含めない
import numpy as np
import pandas as pd
from disc_load import load_ds
from fx_trader.discovery.stats import bonferroni_z, record_trials, total_trials
from fx_trader.discovery.validate import evaluate
from fx_trader.discovery.export import position_streams, save

ds = load_ds()
nm = ds.names


def col(n):
    return ds.X[:, nm.index(n)].astype(float)


def trailing_flag(feat, q, win=2160, minp=500):
    flag = np.zeros(len(feat), bool)
    for s in range(4):
        m = np.flatnonzero(ds.sym == s)
        ser = pd.Series(feat[m])
        thr = ser.shift(1).rolling(win, min_periods=minp).quantile(q)
        flag[m] = (ser > thr).to_numpy()
    return flag


specs = []
ntr = 0
res = {}
for fname in ("own_lvol_mean_24", "own_rng_mean_12"):
    f = col(fname)
    for q in (0.95, 0.98):
        fl = trailing_flag(f, q)
        for H, dn in ((12, "own_rg_sum_12"), (48, "own_rg_sum_48")):
            d = col(dn)
            pos = np.where(fl & np.isfinite(d), -np.sign(d), 0.0)
            rep = evaluate(ds, pos, (H, 1))
            ntr += 1
            res[(fname, q, H)] = pos
            print(fname, f"q={q}", f"H={H}", rep.line(), flush=True)
record_trials(
    "j_spike_fade_validate", ntr, "出来高/値幅の異常の逆張り(特徴2×分位2×H2、過去90日の分位)"
)
by, tot = total_trials()
print("試した数の合計", tot, "Bonferroni z(片側5%)", round(bonferroni_z(tot), 2))
# 採用候補を流れにする: 出来高上位2%、60分
pos = res[("own_lvol_mean_24", 0.98, 12)]
st = position_streams(ds, pos, (12, 1), "disc_spike_fade60", "disc_spike", 2.0)
pos2 = res[("own_rng_mean_12", 0.98, 48)]
st += position_streams(ds, pos2, (48, 1), "disc_spike_fade240", "disc_spike", 2.0)
import sys

out = "/tmp/claude-0/-home-user/542180d4-9a8c-552a-9dd0-a147fbbb56de/scratchpad/disc_spike.csv"
save(st, out)
print("保存", out, [s.name for s in st])
