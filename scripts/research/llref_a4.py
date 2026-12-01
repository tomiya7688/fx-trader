# 先行遅行の改善4: 新しい提案(P26追随残量・P27他銘柄の同時確認・P28追いつき率で出る・P29当日の利益確定/損失上限)と、
# (g)組み合わせの最良を前半で決めて後半で測る
import itertools
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, "/home/user/fx-trader/scripts/research")
from llref_lib import (
    load_signals,
    simulate,
    windows,
    show,
    metrics,
    wilson_lower,
    limit_concurrency,
)

F = sys.argv[1]
df, bn, gb, gs = load_signals(F)
days_all = np.sort(np.unique(((df.ts.values - 22 * 3600) // 86400).astype(int)))
WARM = 7
df["catch"] = df["dir"] * (df.pw_bp - df.g_move)  # Binanceの動きのうち、GMOがまだ追っていない量(bp)
# 他銘柄の同時確認: 同じ向きの合図が、他の銘柄で直前10秒以内にあった数
ts, sy, dr = df.ts.values, df.sym.values, df["dir"].values
nconf = np.zeros(len(df))
for s in np.unique(sy):
    for o in np.unique(sy):
        if o == s:
            continue
        a, b = np.where(sy == s)[0], np.where(sy == o)[0]
        tb, db = ts[b], dr[b]
        for i in a:
            lo, hi = np.searchsorted(tb, ts[i] - 10), np.searchsorted(tb, ts[i] + 1)
            nconf[i] += (db[lo:hi] == dr[i]).any()
df["nconf"] = nconf
# 過去だけの順位(銘柄ごと・その日より前)
dayv = ((df.ts.values - 22 * 3600) // 86400).astype(int)


def past_rank(v):
    r = np.full(len(v), np.nan)
    for s in np.unique(sy):
        ix = np.where(sy == s)[0]
        for d in np.unique(dayv[ix]):
            cur = ix[dayv[ix] == d]
            hist = v[ix[dayv[ix] < d]]
            hist = hist[~np.isnan(hist)]
            if len(hist) >= 200:
                r[cur] = np.searchsorted(np.sort(hist), v[cur]) / len(hist)
    return r


df["esp_rk"] = past_rank(df.g_esp.values)
df["gap_rk"] = past_rank(df.g_gap.values)
ev0 = days_all[WARM]


def run(mask=None, **kw):
    t = simulate(df, bn, gb, gs, lag=1, hold=30, mask=mask, **kw)
    return t[t.day >= ev0]


rows = [*windows(run(), label="基準")[:1]]
print("== 新しい提案: 単独の効果")
# P26 追随残量
print("追随残量(catch,bp)の五分位ごとの平均損益(基準の取引):")
t0 = simulate(df, bn, gb, gs, lag=1, hold=30)
c = df.catch.values[t0.i]
q = pd.qcut(c, 5, labels=False, duplicates="drop")
print(
    pd.DataFrame({"q": q, "p": t0.pnl, "c": c})
    .groupby("q")
    .agg(pnl=("p", "mean"), n=("p", "size"), catch=("c", "mean"))
    .round(2)
    .T.to_string()
)
for cm in (2, 4, 6):
    rows += windows(run(mask=(df.catch.values >= cm)), label=f"P26 追随残量>={cm}bp")[:1]
# P27 他銘柄の同時確認
for k in (0, 1):
    rows += windows(
        run(mask=(df.nconf.values >= 1) if k else (df.nconf.values == 0)),
        label=f"P27 他銘柄の同時確認{'あり' if k else 'なし'}",
    )[:1]
print(
    "基準の取引の、同時確認あり/なしの平均損益:",
    pd.Series(t0.pnl.values)
    .groupby(df.nconf.values[t0.i] >= 1)
    .agg(["mean", "count"])
    .round(2)
    .to_dict("index"),
)
# P28 追いつき率で出る: 利確を|pw|の割合にする(合図の動きの何割をGMOが追ったら出る)
for f in (0.3, 0.5, 0.8):
    tt = []
    for tg in (None,):
        pass
    # 利確幅を合図ごとに変える近似: 取引ごとに simulate を1件ずつ呼ばず、経路から直接
    out = []
    for r in t0.itertuples():
        pass
    rows.append({"label": f"P28 追いつき率{f}は下で計算"})
rows = [r for r in rows if "は下で" not in r["label"]]


# 経路から、利確幅を合図の動きの割合にして出る
def sim_rel(f, mask=None):
    res, last = [], {}
    d_, K = df["dir"].values.astype(int), gb.shape[1]
    for i in range(len(df)):
        if mask is not None and not mask[i]:
            continue
        s = sy[i]
        if ts[i] - last.get(s, -1e9) < 36:
            continue
        ent = gb[i, 1] if d_[i] > 0 else gs[i, 1]
        if np.isnan(ent):
            continue
        opp = gs[i] if d_[i] > 0 else gb[i]
        same = gb[i] if d_[i] > 0 else gs[i]
        kf = 1
        while kf + 1 < K and same[kf + 1] == ent:
            kf += 1
        if kf + 30 >= K:
            continue
        ks = np.arange(kf + 1, kf + 31)
        path = (opp[ks] - ent) * d_[i]
        tgt = f * abs(df.pw_bp.values[i])
        j = np.where(~np.isnan(path) & (path >= tgt))[0]
        k = ks[j[0]] if len(j) else ks[-1]
        pe = opp[k]
        if np.isnan(pe):
            v = opp[k:][~np.isnan(opp[k:])]
            if len(v) == 0:
                continue
            pe = v[0]
        res.append((i, s, ts[i], d_[i], (pe - ent) * d_[i], k))
        last[s] = ts[i]
    t = pd.DataFrame(res, columns=["i", "sym", "ts", "dir", "pnl", "exit_k"])
    t["day"] = ((t.ts - 22 * 3600) // 86400).astype(int)
    return t[t.day >= ev0]


for f in (0.3, 0.5, 0.8):
    rows += windows(sim_rel(f), label=f"P28 動きの{f}倍で利確")[:1]


# P29 当日の利益確定/損失上限(日内のロック): 当日の累計が+Yに達したら止める、-Xに達したら止める
def daily_lock(t, win, loss):
    t = t.sort_values("ts")
    keep, cum, cd = [], 0.0, None
    for r in t.itertuples():
        if r.day != cd:
            cd, cum, stopped = r.day, 0.0, False
        if cum >= win or cum <= -loss:
            keep.append(False)
            continue
        keep.append(True)
        cum += r.pnl
    return t[np.array(keep)]


b0 = run()
for win, loss in ((20, 1e9), (40, 1e9), (1e9, 40), (40, 40), (20, 20)):
    rows += windows(daily_lock(b0, win, loss), label=f"P29 当日の利確{win:g}/損失上限{loss:g}bp")[
        :1
    ]
show(rows)

# ===== (g) 組み合わせ: 前半で選び、後半で測る =====
print("\n== (g) 組み合わせ(前半で決め後半で測る)")
mid = ev0 + (days_all[-1] - ev0) // 2
gates = {
    "なし": np.ones(len(df), bool),
    "esp<=0.7": ~(df.esp_rk.values > 0.7),
    "catch>=2": df.catch.values >= 2,
    "z>=4": df.z.values >= 4,
    "esp<=0.7&catch>=2": ~(df.esp_rk.values > 0.7) & (df.catch.values >= 2),
    "esp<=0.7&z>=4": ~(df.esp_rk.values > 0.7) & (df.z.values >= 4),
}
exits = {
    "保有30": {},
    "利確4": {"target": 4},
    "戻り2": {"revert": 2},
    "利確4+戻り2": {"target": 4, "revert": 2},
    "利確6+戻り2": {"target": 6, "revert": 2},
    "利確4+戻り2+損切20": {"target": 4, "revert": 2, "stop": 20},
}
sizes = {"等倍": None, "z比例": "z"}
cands = []
for (gn, gm), (en, ek), (sn, sk) in itertools.product(gates.items(), exits.items(), sizes.items()):
    t = simulate(df, bn, gb, gs, lag=1, hold=30, mask=gm, **ek)
    t = t[t.day >= ev0]
    size = None
    if sk == "z":
        zz = df.z.values[t.i]
        size = np.clip(zz / zz[t.day < mid].mean(), 0, 3)
    cands.append((f"{gn} | {en} | {sn}", t, size))
print("試した構成数:", len(cands))
sel_rows = []
for name, t, size in cands:
    f = t[t.day < mid]
    sz = None if size is None else size[(t.day < mid).values]
    m = metrics(f, size=sz, label=name)
    sel_rows.append((name, m))
dm = pd.DataFrame([m for _, m in sel_rows])
dm = dm[dm.n >= 300]
# 複数指標の順位の平均(1つの指標で決めない): 1回の損益(費用後)・日勝率の下限・日シャープ・最悪の日・ソルティノ
rk = pd.concat(
    [
        dm.per_trade.rank(),
        dm.day_win_lo.rank(),
        dm.day_sharpe.rank(),
        dm.worst_day.rank(),
        dm.sortino.rank(),
    ],
    axis=1,
).mean(axis=1)
dm["順位平均"] = rk
dm = dm.sort_values("順位平均", ascending=False)
print("前半の上位5(順位平均):")
show(dm.head(5).to_dict("records"))
best = dm.head(3).label.tolist()
rows = []
for name, t, size in cands:
    if name in best or name.startswith("なし | 保有30 | 等倍"):
        for lab, sel in (("前半", t.day < mid), ("後半", t.day >= mid)):
            sz = None if size is None else size[sel.values]
            rows.append(metrics(t[sel], size=sz, label=f"{name} [{lab}]"))
show(rows)
