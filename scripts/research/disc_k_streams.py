# 見つけた3規則を、未来を使わない版(過去90日の分位・過去30日のz)で流れにし、CSVに保存する
#  (1) 出来高の異常の逆張り(60分)  (2) 高ボラ×安値圏の買い(60分、反発)  (3) 買い偏り(ロング/ショート比)の逆張り(240分)
import numpy as np
import pandas as pd
from disc_load import load_ds
from fx_trader.discovery.export import position_streams, save
from fx_trader.discovery.stats import record_trials
from fx_trader.discovery.validate import evaluate

SP = "/tmp/claude-0/-home-user/542180d4-9a8c-552a-9dd0-a147fbbb56de/scratchpad/"
ds = load_ds()
nm = ds.names
col = lambda n: ds.X[:, nm.index(n)].astype(float)


def trailing_thr(feat, q, win=2160, minp=500):
    thr = np.full(len(feat), np.nan)
    for s in range(4):
        m = np.flatnonzero(ds.sym == s)
        thr[m] = pd.Series(feat[m]).shift(1).rolling(win, min_periods=minp).quantile(q).to_numpy()
    return thr


spike = trailing_thr(col("own_lvol_mean_24"), 0.98)
d = col("own_rg_sum_12")
pos_spike = np.where((col("own_lvol_mean_24") > spike) & np.isfinite(d), -np.sign(d), 0.0)
hi = col("own_rg_std_96") > trailing_thr(col("own_rg_std_96"), 0.8)
lo = col("own_up_96") < trailing_thr(col("own_up_96"), 0.2)
pos_bounce = np.where(hi & lo, 1.0, 0.0)
z = np.load(SP + "gl_z.npy")
pos_crowd = np.where(z >= 1.0, -1.0, np.where(z <= -1.0, 1.0, 0.0))
out = []
rules = (
    ("disc_spike60", "disc_spike", pos_spike, (12, 1)),
    ("disc_bounce60", "disc_bounce", pos_bounce, (12, 1)),
    ("disc_crowd240", "disc_crowd", pos_crowd, (48, 1)),
)
for name, grp, pos, key in rules:
    rep = evaluate(ds, pos, key)
    record_trials("k_final_rules", 1, name)
    print(name, rep.line())
    out += position_streams(ds, pos, key, name, grp, 2.0)
save(out, SP + "disc_streams.csv")
print("保存", SP + "disc_streams.csv", len(out), "本")
