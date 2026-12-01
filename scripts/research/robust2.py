# 約定の遅れを入れた再評価: 予測した時点の次の足(5分後)、その次(10分後)から建てた場合の損益
import numpy as np

D = "/tmp/claude-0/-home-user/542180d4-9a8c-552a-9dd0-a147fbbb56de/scratchpad/scan/"
B = 300000
COST = 2.0
for h in (12, 48):
    z = np.load(D + f"pred_cr_{h}.npz", allow_pickle=True)
    Y, T, S = z["Y"], z["T"], z["S"]
    p = (z["logit"] + z["gbm"]) / 2
    ok = np.isfinite(p)
    Y, T, S, p = Y[ok], T[ok], S[ok], p[ok]
    conf = np.abs(p - 0.5)
    sg = np.where(p > 0.5, 1, -1)
    cl = {s: np.load(D + f"{s}.npz") for s in set(S)}
    for cov in (0.10, 0.05):
        m = conf >= np.quantile(conf, 1 - cov)
        line = []
        for d in (0, 1, 2, 3):
            g = []
            for s in sorted(set(S[m])):
                zz = cl[s]
                lc = np.log(zz["close"])
                t0 = int(zz["t0"])
                sel = m & (S == s)
                i = ((T[sel] - t0) // B).astype(int) + d
                good = i + h < len(lc)
                i = i[good]
                r = (lc[i + h] - lc[i]) * sg[sel][good] * 1e4
                g.append(r[np.isfinite(r)])
            g = np.concatenate(g)
            line.append(
                f"遅れ{d * 5}分: n={len(g)} {g.mean() - COST:+.2f}bp 勝率{(g > 0).mean():.3f}"
            )
        print(f"先{h * 5}分 上位{cov:.0%} avg: " + " | ".join(line))
