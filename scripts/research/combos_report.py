# 型ごとの要約表(試した数、補正後の通過数、最良、歩進の選択)を作る
# 使い方: python combos_report.py cr
import pickle, sys
import numpy as np, pandas as pd

sys.path.insert(0, "/home/user/fx-trader/src")
from fx_trader.predict import combos as C

KIND = sys.argv[1]
SD = "/tmp/claude-0/-home-user/542180d4-9a8c-552a-9dd0-a147fbbb56de/scratchpad/"
P = pickle.load(open(SD + f"combo/scan_{KIND}.pkl", "rb"))
R, DAILY, CNT, dq = P["R"], P["DAILY"].astype(float), P["CNT"].astype(float), P["dq"]
K = len(R)
R["p"] = [C.bonferroni_p(t, K) for t in R.dt.fillna(-9)]
R["fam2"] = R.fam.str.replace(r"_(wf|full)(_|$)", lambda m: "_" + m.group(1) + "|", regex=True)
R["grp"] = R.fam.map(lambda f: "c_stack_" + f.split("_")[-1] if f.startswith("c_stack") else f)
R["consist"] = (R.h1 > 0) & (R.h2 > 0) & (R.yrpos >= 0.75)
R["pass"] = (R.p < 0.05) & R.consist & R.ok


def fmt(r):
    return f"{r.label[:60]} | n={r.n} cov={r['cov'] * 100:.1f}% hit={r.hit * 100:.1f}% net={r.net:+.1f} dwin={r.dwin * 100:.0f}% dsh={r.dsharpe:.2f} worst={r.dworst:.0f} h1/h2={r.h1:+.1f}/{r.h2:+.1f} yr={r.yrpos:.2f} d0/d3={r.net_d0:+.1f}/{r.net_d3:+.1f} up={r.uplift:+.1f}"


print(
    "試した数",
    K,
    "有効(150件以上)",
    int(R.ok.sum()),
    "補正p<0.05",
    int((R.p < 0.05).sum()),
    "さらに前半後半+年別も満たす",
    int(R["pass"].sum()),
)
rows = []
for g, d in R.groupby("grp"):
    v = d[d.ok]
    # 歩進の選択: 型の中で、各四半期に過去の日シャープが最良の候補を選ぶ
    ii = d.index[d.ok & (d.ddays >= 60)].values
    wfs = {}
    if len(ii) >= 2:
        pnl, cnt, pk = C.walk_forward_pick(DAILY[ii], CNT[ii], dq, 20, 4)
        tm = np.isin(dq, [q for q, j in pk.items() if j >= 0]) & (cnt > 0)
        x = pnl[tm]
        wfs = dict(
            wf_days=len(x),
            wf_win=(x > 0).mean() if len(x) else np.nan,
            wf_sh=x.mean() / x.std(ddof=1) if len(x) > 3 else np.nan,
            wf_mean=x.mean() if len(x) else np.nan,
        )
    b = v.sort_values("dt", ascending=False).head(1)
    rows.append(
        dict(
            grp=g,
            tried=len(d),
            valid=len(v),
            bonf=int((d.p < 0.05).sum()),
            passed=int(d["pass"].sum()),
            best=fmt(b.iloc[0]) if len(b) else "",
            best_p=float(b.p.iloc[0]) if len(b) else np.nan,
            med_uplift=float(v.uplift.median()) if v.uplift.notna().any() else np.nan,
            **wfs,
        )
    )
T = pd.DataFrame(rows)
pd.set_option("display.width", 250)
pd.set_option("display.max_colwidth", 200)
print(T.drop(columns="best").to_string(float_format=lambda x: f"{x:.3f}"))
for r in rows:
    print("\n[", r["grp"], "] 最良:", r["best"], " 補正p=", f"{r['best_p']:.3g}")
print("\n=== 補正後も通過した上位 ===")
for _, r in R[R["pass"]].sort_values("dt", ascending=False).head(15).iterrows():
    print(fmt(r), f"p={r.p:.2g}")
print("\n=== 誤りの相関と順位平均の上積み(c_rankavg2) ===")
c = R[(R.grp == "c_rankavg2") & R.ok].copy()
c["ecbin"] = pd.cut(c.ec, [-1, -0.05, 0, 0.05, 0.15, 0.4, 1])
print(
    c.groupby("ecbin")
    .agg(n=("net", "size"), net=("net", "mean"), uplift=("uplift", "mean"), dwin=("dwin", "mean"))
    .to_string(float_format=lambda x: f"{x:.3f}")
)
print("\n=== 単独(上位) ===")
for _, r in R[(R.grp == "single") & R.ok].sort_values("net", ascending=False).head(8).iterrows():
    print(fmt(r))
print("\n=== 学習による合成 ===")
for _, r in R[R.grp.str.startswith("c_stack") & R.ok].iterrows():
    print(r.label, "|", fmt(r).split("|", 1)[1], f"p={r.p:.2g}")
print("\n=== メタラベル: 全期間当てはめ vs 歩進(上位10) ===")
m = R[R.grp.str.startswith("d_meta") & R.ok]
print(
    m.groupby(m.fam.str.contains("wf").map({True: "歩進", False: "全期間"}))
    .agg(
        n=("net", "size"),
        net=("net", "mean"),
        best=("net", "max"),
        dwin=("dwin", "mean"),
        up=("uplift", "mean"),
    )
    .to_string(float_format=lambda x: f"{x:.3f}")
)
for _, r in m.sort_values("net", ascending=False).head(10).iterrows():
    print(fmt(r), f"[{r.fam}] p={r.p:.2g}")
R.to_pickle(SD + f"combo/report_{KIND}.pkl")
