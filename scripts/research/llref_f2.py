# 先行遅行の追試2: 試した72構成について、Deflated Sharpe(DSR)とFDR(Benjamini-Hochberg/Yekutieli)で、選んだ構成の補正後の有意性を出す
# 構成の一覧と日損益は llref_a5.py と同じ(元の測定期間 2025-06〜08)。比較は『基準に対する日損益の差』と『日損益そのもの』の両方
import sys

sys.argv = [sys.argv[0], sys.argv[1]]
from fx_trader.analysis.inference_overfit import (
    benjamini_hochberg,
    benjamini_yekutieli,
    dsr,
    hac_tstat,
    hansen_spa,
    moments,
    psr,
    sharpe_ratio,
    expected_max_sharpe,
)

src = open("/home/user/fx-trader/scripts/research/llref_a5.py").read().split("alld = np.arange")[0]
exec(src)

alldays = np.arange(ev0, days_all[-1] + 1)
names = list(cands)
daily = {}
for n_, t in cands.items():
    s_ = (t.pnl * t["size"]).groupby(t.day).sum().reindex(alldays).fillna(0.0)
    daily[n_] = s_.values
M = np.array([daily[n_] for n_ in names]).T  # 日×構成
base = daily["なし | 保有30 | 等倍"]
chosen = "catch>=2 | 利確4+戻り2 | z比例"
ci = names.index(chosen)
print("構成数", len(names), "日数", len(alldays))
srs = np.array([sharpe_ratio(M[:, k]) for k in range(M.shape[1])])
var_sr = float(srs.var(ddof=1))
sk, ku = moments(M[:, ci])
print(
    f"選んだ構成 {chosen}: 日シャープ{srs[ci]:.3f} 歪度{sk:.2f} 尖度{ku:.2f}  試行間のシャープの分散{var_sr:.4f}"
)
print(f"帰無での最大シャープの期待値(72試行) {expected_max_sharpe(len(names), var_sr):.3f}")
print(f"PSR(補正なし、基準0) {psr(srs[ci], 0.0, len(alldays), sk, ku):.4f}")
print(f"DSR(72試行) {dsr(srs[ci], len(names), var_sr, len(alldays), sk, ku):.4f}")
# 基準の日シャープとの差も
sb = sharpe_ratio(base)
print(f"基準の日シャープ{sb:.3f}")
# FDR: 各構成の日損益の平均>0のHAC片側p値、基準との差のp値
p_mean = np.array([hac_tstat(M[:, k])["p_one_sided"] for k in range(M.shape[1])])
p_diff = np.array([hac_tstat(M[:, k] - base)["p_one_sided"] for k in range(M.shape[1])])
for lab, p in (("日損益の平均>0", p_mean), ("基準との差>0", p_diff)):
    bh, by = benjamini_hochberg(p, 0.05), benjamini_yekutieli(p, 0.05)
    print(
        f"[{lab}] 選んだ構成の素のp={p[ci]:.2e} BH調整p={bh['adj_p'][ci]:.2e} BY調整p={by['adj_p'][ci]:.2e}  BHで棄却{int(bh['reject'].sum())}/{len(p)} BYで棄却{int(by['reject'].sum())}/{len(p)}"
    )
d = M - base[:, None]
sp = hansen_spa(d, b=2000, mean_block=5.0)
print(
    "SPA(基準に勝つ構成があるか): p_consistent",
    round(sp["p_consistent"], 4),
    "p_upper",
    round(sp["p_upper"], 4),
    "最良=",
    names[sp["best"]],
)
# 日勝率そのものの検定: 日勝率>50%の二項検定(日の独立を仮定)と、72構成でのBonferroni
from scipy import stats

wins = (M > 0).sum(0)
pb = np.array(
    [stats.binomtest(int(w), len(alldays), 0.5, alternative="greater").pvalue for w in wins]
)
print(
    f"日勝率>50%の二項検定: 選んだ構成 {wins[ci]}/{len(alldays)} p={pb[ci]:.2e} Bonferroni(72)={min(1, pb[ci] * 72):.2e}"
)
rk = pd.Series(srs, index=names).sort_values(ascending=False)
print("日シャープの上位5:", rk.head(5).round(3).to_dict())
