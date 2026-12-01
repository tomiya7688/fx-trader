# 見つけた規則の厳密な検証: Binance先物の『全体のロング/ショート比(x2_gl)』が高い=買いに偏る→先240分は下がる(逆張り)
# 銘柄ごとに、過去30日(720行)の平均・標準偏差でz化(未来を使わない)、zの絶対値がqを超えたら逆向きに建てる
import sys
import numpy as np
from disc_load import load_ds
from fx_trader.discovery.stats import record_trials, total_trials, bonferroni_z
from fx_trader.discovery.validate import evaluate

ds = load_ds()
gl = ds.X[:, ds.names.index("x2_gl")].astype(float)
SYM = ["BTC", "ETH", "XRP", "SOL"]
z = np.full(len(gl), np.nan)
for s in range(4):
    m = np.flatnonzero(ds.sym == s)
    v = gl[m]
    ok = np.isfinite(v)
    import pandas as pd

    ser = pd.Series(np.where(ok, v, np.nan))
    mu = ser.rolling(720, min_periods=300).mean().shift(1)
    sd = ser.rolling(720, min_periods=300).std().shift(1)
    z[m] = ((ser - mu) / sd).to_numpy()
np.save("/tmp/claude-0/-home-user/542180d4-9a8c-552a-9dd0-a147fbbb56de/scratchpad/gl_z.npy", z)
ntr = 0
for key in ((48, 1), (12, 1)):
    for q in (0.5, 1.0, 1.5):
        pos = np.where(z >= q, -1.0, np.where(z <= -q, 1.0, 0.0))
        rep = evaluate(ds, pos, key)
        ntr += 1
        print(key, f"q={q}", rep.line(), flush=True)
pos = np.where(z >= 1.0, -1.0, np.where(z <= -1.0, 1.0, 0.0))
print("銘柄別(q=1.0, 先240分)")
for s in range(4):
    p = np.where(ds.sym == s, pos, 0.0)
    rep = evaluate(ds, p, (48, 1))
    ntr += 1
    print(SYM[s], rep.line())
print("売りだけ / 買いだけ")
for nm, p in (
    ("売りのみ(gl高)", np.where(pos < 0, pos, 0.0)),
    ("買いのみ(gl低)", np.where(pos > 0, pos, 0.0)),
):
    print(nm, evaluate(ds, p, (48, 1)).line())
    ntr += 1
record_trials("h_crowd_validate", ntr, "x2_gl逆張りの仕様検証(q3×H2+銘柄4+売買2)")
by, tot = total_trials()
print("試した数の合計", tot, "Bonferroni z", round(bonferroni_z(tot), 2))
