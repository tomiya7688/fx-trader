# 何が効いているか: 自分の急落/急騰と、BTCの動きの組み合わせ別の、先60分の平均(費用前bp)。前半/後半
import numpy as np

D = "/tmp/claude-0/-home-user/542180d4-9a8c-552a-9dd0-a147fbbb56de/scratchpad/scan/"
B = 300000
H = 12


def z(lc, k):
    r1 = np.r_[np.nan, np.diff(lc)]
    c = np.nancumsum(np.nan_to_num(r1**2))
    sd = np.sqrt((c[288:] - c[:-288]) / 288)
    sd = np.r_[np.full(288, np.nan), sd][: len(lc)]
    sd = np.r_[np.nan, sd[:-1]]
    p = np.r_[np.full(k, np.nan), lc[k:] - lc[:-k]]
    return p / (sd * np.sqrt(k))


btc = np.load(D + "BTC.npz")
lb = np.log(btc["close"])
tb = int(btc["t0"])
zb = {k: z(lb, k) for k in (3, 36)}
for s in ("ETH", "XRP", "SOL", "BTC"):
    d = np.load(D + f"{s}.npz")
    lc = np.log(d["close"])
    t0 = int(d["t0"])
    n = len(lc)
    own = {k: z(lc, k) for k in (3, 36)}
    off = (t0 - tb) // B
    mb = {k: np.full(n, np.nan) for k in (3, 36)}
    a = max(0, -off)
    e = min(n, len(lb) - off)
    for k in (3, 36):
        mb[k][a:e] = zb[k][a + off : e + off]
    fw = np.r_[lc[H:] - lc[:-H], np.full(H, np.nan)] * 1e4
    ts = t0 + np.arange(n) * B
    idx = np.arange(n) % 6 == 0
    half = ts >= np.median(ts[np.isfinite(fw)])
    print(f"\n== {s}")

    def row(name, m):
        m = m & idx & np.isfinite(fw)
        a = fw[m & ~half]
        b = fw[m & half]
        if len(a) < 30 or len(b) < 30:
            return
        print(
            f"  {name:36s} n={m.sum():6d} 前半{a.mean():+6.1f} 後半{b.mean():+6.1f}bp 平均{fw[m].mean():+6.1f} 上げ率{(fw[m] > 0).mean():.3f}"
        )

    row("全体", np.ones(n, bool))
    for lab, cond in (
        ("自分が急落(z3<-1.5)", own[3] < -1.5),
        ("自分が急騰(z3>1.5)", own[3] > 1.5),
        ("自分が急落かつBTCも急落", (own[3] < -1.5) & (mb[3] < -1.5)),
        ("自分が急落でBTCは落ちていない", (own[3] < -1.5) & (mb[3] > -0.5)),
        ("BTCが急落(自分は未反応 |z3|<0.5)", (mb[3] < -1.5) & (np.abs(own[3]) < 0.5)),
        ("BTCが急騰(自分は未反応)", (mb[3] > 1.5) & (np.abs(own[3]) < 0.5)),
        ("自分が3時間で大幅下落(z36<-2)", own[36] < -2),
        ("自分が3時間で大幅上昇(z36>2)", own[36] > 2),
        ("急落z3<-1.5かつ3時間下落z36<-1.5", (own[3] < -1.5) & (own[36] < -1.5)),
        ("急騰z3>1.5かつ3時間上昇z36>1.5", (own[3] > 1.5) & (own[36] > 1.5)),
    ):
        row(lab, cond)
