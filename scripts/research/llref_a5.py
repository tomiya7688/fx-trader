# 先行遅行の改善5(g): 組み合わせを、週ごとに『その週より前の直近45日だけ』で選び直す逐次の成績(未来を使わない)
# 構成の一覧と準備は llref_a4.py の前半と同じ(合図の特徴・追随残量・過去順位)
import sys

src = (
    open("/home/user/fx-trader/scripts/research/llref_a4.py")
    .read()
    .split("rows = [*windows(run()")[0]
)
exec(src)
import itertools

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
cands = {}
for (gn, gm), (en, ek), sn in itertools.product(gates.items(), exits.items(), ("等倍", "z比例")):
    t = simulate(df, bn, gb, gs, lag=1, hold=30, mask=gm, **ek)
    t = t[t.day >= ev0].copy()
    t["size"] = (
        1.0 if sn == "等倍" else np.clip(df.z.values[t.i] / 4.0, 0, 3)
    )  # 大きさ=z/4(上限3)。過去の平均で正規化はしない
    cands[f"{gn} | {en} | {sn}"] = t
alld = np.arange(ev0, days_all[-1] + 1)
WALK0, LOOK, STEP = ev0 + 28, 45, 7
chosen, log = [], []
for d0 in range(WALK0, days_all[-1] + 1, STEP):
    rows_ = []
    for name, t in cands.items():
        h = t[(t.day < d0) & (t.day >= d0 - LOOK)]
        if len(h) < 300:
            continue
        m = metrics(h, size=h["size"].values, label=name)
        rows_.append(m)
    dm = pd.DataFrame(rows_)
    rk = pd.concat(
        [
            dm.per_trade_w.rank(),
            dm.day_win_lo.rank(),
            dm.day_sharpe.rank(),
            dm.worst_day.rank(),
            dm.sortino.rank(),
        ],
        axis=1,
    ).mean(axis=1)
    best = dm.label[rk.idxmax()]
    log.append((d0, best))
    t = cands[best]
    chosen.append(t[(t.day >= d0) & (t.day < d0 + STEP)])
w = pd.concat(chosen)
print("週ごとの選択(先頭と、選ばれた回数):")
print(pd.Series([b for _, b in log]).value_counts().head(6).to_string())
base = cands["なし | 保有30 | 等倍"]
base = base[base.day >= WALK0]
print(f"評価期間: {w.day.nunique()}日 (暖機後。基準も同じ日で比較)")
show(
    windows(base, label="基準(保有30・等倍)", size=np.ones(len(base)))
    + windows(w, size=w["size"].values, label="逐次の選択")
)
