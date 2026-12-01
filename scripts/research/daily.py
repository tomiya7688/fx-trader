# 勝率=その日の合計が正の日の割合(取引日は日本時間7時区切り)。予想の自信の範囲ごとに、日の勝率・平均・最悪の日・最大ドローダウンを測る
import numpy as np, sys

D = "/tmp/claude-0/-home-user/542180d4-9a8c-552a-9dd0-a147fbbb56de/scratchpad/scan/"
kind = sys.argv[1]
COST = 2.0 if kind == "cr" else 1.0
H = int(sys.argv[2]) if len(sys.argv) > 2 else 12
B = 300000
DELAY = 1
z = np.load(D + f"pred_{kind}_{H}.npz", allow_pickle=True)
Y, T, S = z["Y"], z["T"], z["S"]
p = (z["logit"] + z["gbm"]) / 2
ok = np.isfinite(p)
Y, T, S, p = Y[ok], T[ok], S[ok], p[ok]
conf = np.abs(p - 0.5)
sg = np.where(p > 0.5, 1, -1)
# 約定の遅れ(1本)後に建てた損益
G = {s: np.load(D + f"{s}.npz") for s in set(S)}
net = np.full(len(Y), np.nan)
for s in set(S):
    lc = np.log(G[s]["close"])
    t0 = int(G[s]["t0"])
    sel = np.where(S == s)[0]
    i = ((T[sel] - t0) // B).astype(int) + DELAY
    good = i + H < len(lc)
    r = np.full(len(sel), np.nan)
    r[good] = (lc[i[good] + H] - lc[i[good]]) * sg[sel][good] * 1e4 - COST
    net[sel] = r
day = (T + 2 * 3600000) // 86400000  # 日本時間7時区切りの取引日(UTC 22時が境界)
alld = np.unique(day)
print(f"{kind} 先{H * 5}分 全{len(alld)}取引日(検証期間)")
print(
    " 範囲   件数/日  取引のある日の勝率  全日の勝率  平均損益/日  最悪日  最大ドローダウン  日の損益のt値  年別の日勝率"
)
for cov in (0.02, 0.05, 0.10, 0.20, 0.35, 0.50):
    m = (conf >= np.quantile(conf, 1 - cov)) & np.isfinite(net)
    d = day[m]
    ud, inv = np.unique(d, return_inverse=True)
    pnl = np.bincount(inv, net[m])
    cnt = np.bincount(inv)
    allpnl = np.zeros(len(alld))
    allpnl[np.searchsorted(alld, ud)] = pnl
    yr = (ud * 86400000 // (86400000 * 365.25) + 1970).astype(int)
    wy = " ".join(f"{y}:{(pnl[yr == y] > 0).mean() * 100:.0f}%" for y in sorted(set(yr)))
    cum = np.cumsum(allpnl)
    dd = (np.maximum.accumulate(cum) - cum).max()
    t = pnl.mean() / (pnl.std(ddof=1) / np.sqrt(len(pnl)))
    print(
        f" {cov:>4.0%} {cnt.mean():7.1f}  {(pnl > 0).mean() * 100:10.0f}%  {(allpnl > 0).mean() * 100:9.0f}%  {pnl.mean():+9.1f}bp {pnl.min():+7.0f}  {dd:9.0f}bp  {t:+7.1f}  {wy}"
    )
