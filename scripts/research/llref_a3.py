# 先行遅行の改善3: (b)変動での大きさ・閾値(P15)、(c)実効スプレッド(P17)、(d)出口と入り、(e)同時建玉の上限(P22)、時間帯・曜日(P23)
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, "/home/user/fx-trader/scripts/research")
from llref_lib import load_signals, simulate, windows, show, metrics, limit_concurrency

F = sys.argv[1]
df, bn, gb, gs = load_signals(F)
base = simulate(df, bn, gb, gs, lag=1, hold=30)
X = df.loc[base.i].reset_index(drop=True)
day = base.day.values
WARM = 7  # 過去の分位に使う日数(最初の数日は比べない)
ev = day >= np.sort(np.unique(day))[WARM]
b = base[ev].reset_index(drop=True)
sec = []
sec.append(("基準", windows(b, label="基準")))


# 過去だけで決める分位: 同じ銘柄の、その日より前の全取引の中での順位(0..1)
def past_rank(v, key="sym"):
    r = np.full(len(v), np.nan)
    for s in np.unique(X[key]):
        ix = np.where(X[key].values == s)[0]
        for d in np.unique(day[ix]):
            cur = ix[day[ix] == d]
            hist = v[ix[day[ix] < d]]
            hist = hist[~np.isnan(hist)]
            if len(hist) >= 50:
                r[cur] = np.searchsorted(np.sort(hist), v[cur]) / len(hist)
    return r


# ---- (b) P15 変動
sd = X.sd_bp.values
rk = past_rank(sd)
print("== (b) 直近1時間の変動(sd)の過去順位の五分位ごとの平均損益(bp)・取引数")
q = np.where(np.isnan(rk), -1, np.minimum((rk * 5).astype(int), 4))
print(
    pd.DataFrame({"q": q[ev], "p": b.pnl})
    .groupby("q")
    .p.agg(["mean", "count"])
    .round(2)
    .T.to_string()
)
rows = []
vm = pd.Series(sd).groupby(X.sym.values).transform(lambda s: s.expanding().median().shift(1)).values
for name, size in (
    ("変動の逆数(過去の中央値比)", np.clip(vm / sd, 0.2, 3)),
    ("変動に比例", np.clip(sd / vm, 0.2, 3)),
):
    s = np.where(np.isnan(size), 1.0, size)
    s = s / s[ev].mean()
    rows += windows(b, size=s[ev], label=f"P15 大きさ {name}")[:1]
for lo in (0.2, 0.4):
    sel = (rk >= lo) | np.isnan(rk)
    rows.append(metrics(b[sel[ev]], label=f"P15 変動の下位{int(lo * 100)}%は見送り"))
for hi in (0.8, 0.9):
    sel = (rk <= hi) | np.isnan(rk)
    rows.append(metrics(b[sel[ev]], label=f"P15 変動の上位{int((1 - hi) * 100)}%は見送り"))
# 閾値を変動で動かす: 荒い(順位>0.7)時は z>=4、静か(<0.3)は z>=3
for zh in (4.0, 5.0):
    sel = ~((rk > 0.7) & (X.z.values < zh))
    rows.append(metrics(b[sel[ev]], label=f"P15 荒い時はz>={zh}"))
sec.append(("P15", rows))

# ---- (c) P17 スプレッド
esp, rng = X.g_esp.values, X.g_rng.values
print("\n== (c) 実効スプレッド代理(esp)の過去順位の五分位ごとの平均損益(bp)")
re_ = past_rank(esp)
q = np.where(np.isnan(re_), -1, np.minimum((re_ * 5).astype(int), 4))
print(
    pd.DataFrame({"q": q[ev], "p": b.pnl})
    .groupby("q")
    .p.agg(["mean", "count"])
    .round(2)
    .T.to_string()
)
rr = past_rank(rng)
q = np.where(np.isnan(rr), -1, np.minimum((rr * 5).astype(int), 4))
print("価格の幅(rng)の五分位:")
print(
    pd.DataFrame({"q": q[ev], "p": b.pnl})
    .groupby("q")
    .p.agg(["mean", "count"])
    .round(2)
    .T.to_string()
)
rows = []
for hi in (0.5, 0.7, 0.9):
    sel = (re_ <= hi) | np.isnan(re_)
    rows.append(metrics(b[sel[ev]], label=f"P17 esp順位<={hi}だけ建てる"))
for hi in (0.5, 0.7, 0.9):
    sel = (rr <= hi) | np.isnan(rr)
    rows.append(metrics(b[sel[ev]], label=f"P17 rng順位<={hi}だけ建てる"))
sec.append(("P17", rows))

# ---- (P23) 時間帯・曜日
hr = (((X.ts.values + 9 * 3600) % 86400) // 3600).astype(int)
wdk = pd.to_datetime(X.ts.values + 9 * 3600, unit="s").dayofweek
print("\n== P23 時間帯(JST、3時間区切り)別 平均損益(bp)・取引数")
g3 = hr // 3
print(
    pd.DataFrame({"h": g3[ev] * 3, "p": b.pnl})
    .groupby("h")
    .p.agg(["mean", "count"])
    .round(2)
    .T.to_string()
)
print("曜日別(0=月)")
print(
    pd.DataFrame({"w": wdk[ev], "p": b.pnl})
    .groupby("w")
    .p.agg(["mean", "count"])
    .round(2)
    .T.to_string()
)

# ---- (d) 出口と入り
rows = []
for lag in (1, 2, 3):
    t = simulate(df, bn, gb, gs, lag=lag, hold=30)
    rows += windows(t[t.day >= b.day.min()], label=f"入り 遅れ{lag} 保有30")[:1]
for h in (10, 20, 30, 60):
    t = simulate(df, bn, gb, gs, lag=1, hold=h)
    rows += windows(t[t.day >= b.day.min()], label=f"保有{h}")[:1]
for tg in (2, 4, 6, 10):
    t = simulate(df, bn, gb, gs, lag=1, hold=30, target=tg)
    rows += windows(t[t.day >= b.day.min()], label=f"利確{tg}bp(保有30上限)")[:1]
for rv in (1, 2, 4):
    t = simulate(df, bn, gb, gs, lag=1, hold=30, revert=rv)
    rows += windows(t[t.day >= b.day.min()], label=f"Binance戻り{rv}bpで出る")[:1]
for st in (5, 10):
    t = simulate(df, bn, gb, gs, lag=1, hold=30, stop=st)
    rows += windows(t[t.day >= b.day.min()], label=f"損切り{st}bp")[:1]
sec.append(("出口と入り", rows))

# ---- (e) P22 同時建玉
rows = []
for L in (1, 2, 3):
    t = limit_concurrency(base, L)
    t = t[t.day >= b.day.min()]
    rows += windows(t, label=f"P22 同じ向きの同時建玉<={L}")[:1]
rows += windows(b, label="P22 上限なし")[:1]
sec.append(("P22", rows))
for name, r in sec:
    print(f"\n#### {name}")
    show(r)
