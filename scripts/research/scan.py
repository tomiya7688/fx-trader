# 構造の走査: 時間帯、場面別の反転と継続、先行遅行、横断の相対強度。前半で見つけ、後半で確かめる
import numpy as np, glob, os, sys

D = "/tmp/claude-0/-home-user/542180d4-9a8c-552a-9dd0-a147fbbb56de/scratchpad/scan/"
FX = ["USD_JPY", "EUR_JPY", "GBP_JPY", "AUD_JPY", "CAD_JPY", "NZD_JPY"]
CR = ["BTC", "ETH", "XRP", "SOL", "DOGE", "LTC"]
B = 300000


def load(s):
    p = D + f"{s}.npz"
    if not os.path.exists(p):
        return None
    z = np.load(p)
    return int(z["t0"]), np.log(z["close"])


def fwd(lc, h):
    f = np.full(len(lc), np.nan)
    f[:-h] = lc[h:] - lc[:-h]
    return f


def past(lc, l):
    p = np.full(len(lc), np.nan)
    p[l:] = lc[l:] - lc[:-l]
    return p


def ratio(vals, mask, day):
    # 条件付き平均(bp)と、日ごとにまとめた標準誤差から作るt値
    m = mask & np.isfinite(vals)
    n = m.sum()
    if n < 200:
        return np.nan, np.nan, int(n)
    d = day[m]
    v = vals[m] * 1e4
    ud, inv = np.unique(d, return_inverse=True)
    s = np.bincount(inv, v)
    k = np.bincount(inv).astype(float)
    mu = v.mean()
    e = s - mu * k
    se = np.sqrt((e**2).sum()) / n
    return mu, mu / se if se > 0 else np.nan, int(n)


def halves(vals, mask, day, half):
    out = []
    for h in (half < 1, half >= 1):
        out.append(ratio(vals, mask & h, day))
    return out


def fmt(r):
    return f"{r[0]:+6.2f}bp t={r[1]:+5.1f} n={r[2]}"


data = {s: load(s) for s in FX + CR}
H = {12: "60分", 48: "240分"}


def setup(t0, lc):
    ts = t0 + np.arange(len(lc)) * B
    day = (ts + 9 * 3600000) // 86400000
    hour = ((ts // 3600000) + 9) % 24
    mid = (ts[0] + ts[-1]) // 2
    half = (ts >= mid).astype(int)
    return ts, day, hour, half


print("=== 1. 時間帯(日本時間、開始の時刻)ごとの先の平均リターン。前半/後半で同じ向きか ===")
for s in FX + CR:
    if data[s] is None:
        continue
    t0, lc = data[s]
    ts, day, hour, half = setup(t0, lc)
    for h, nm in H.items():
        f = fwd(lc, h)
        rows = []
        for hr in range(24):
            m = (hour == hr) & ((ts // 300000) % 12 == 0)  # 毎時0分開始のみ
            a, b = halves(f, m, day, half)
            rows.append((hr, a, b))
        hit = [
            r
            for r in rows
            if np.isfinite(r[1][1])
            and np.isfinite(r[2][1])
            and abs(r[1][1]) > 2.5
            and np.sign(r[1][0]) == np.sign(r[2][0])
            and abs(r[2][1]) > 1.5
        ]
        print(f"{s} 先{nm}: 前半で|t|>2.5かつ後半も同じ向きでt>1.5 → {len(hit)}/24時間帯")
        for r in hit:
            print(f"   {r[0]:02d}時 前半 {fmt(r[1])} | 後半 {fmt(r[2])}")
print(
    "\n=== 2. 場面別: 直近60分の動きの大きさ(自分の過去の変動で割る)ごとの、先の平均リターン(買い方向が正) ==="
)
bins = [-99, -2.5, -1.5, -0.5, 0.5, 1.5, 2.5, 99]
for s in FX + CR:
    if data[s] is None:
        continue
    t0, lc = data[s]
    ts, day, hour, half = setup(t0, lc)
    r1 = np.r_[np.nan, np.diff(lc)]
    vol = np.sqrt(np.convolve(np.nan_to_num(r1**2), np.ones(288) / 288, mode="same"))  # 約1日の変動
    vol = np.r_[np.full(288, np.nan), vol[:-288]]  # 過去だけ
    p = past(lc, 12)
    z = p / (vol * np.sqrt(12))
    for h, nm in H.items():
        f = fwd(lc, h)
        line = []
        for lo, hi in zip(bins[:-1], bins[1:]):
            m = (z >= lo) & (z < hi)
            a, b = halves(f, m, day, half)
            line.append(f"[{lo:+.1f},{hi:+.1f}) {a[0]:+5.1f}/{b[0]:+5.1f}")
        print(f"{s} 先{nm} 前半/後半: " + " ".join(line))
print(
    "\n=== 3. 先行遅行: 先頭(BTC/USD_JPY)の過去k本(5分)の動きと、他の銘柄の次の本(5分)の動き。相関 前半/後半 ==="
)


def lead(lead_s, others):
    L = data[lead_s]
    if L is None:
        return
    for o in others:
        if data[o] is None or o == lead_s:
            continue
        t0a, la = L
        t0b, lb = data[o]
        t0 = max(t0a, t0b)
        end = min(t0a + len(la) * B, t0b + len(lb) * B)
        n = int((end - t0) // B)
        a = la[(t0 - t0a) // B : (t0 - t0a) // B + n]
        b = lb[(t0 - t0b) // B : (t0 - t0b) // B + n]
        ts, day, hour, half = setup(t0, a)
        ra = np.r_[np.nan, np.diff(a)]
        rb = np.r_[np.nan, np.diff(b)]
        out = []
        for k in (1, 2, 3, 6, 12):
            x = np.r_[np.full(k, np.nan), ra[:-k]]
            cs = []
            for hh in (0, 1):
                m = (half == hh) & np.isfinite(x) & np.isfinite(rb)
                cs.append(np.corrcoef(x[m], rb[m])[0, 1] if m.sum() > 1000 else np.nan)
            out.append(f"k={k}:{cs[0]:+.3f}/{cs[1]:+.3f}")
        print(f"{lead_s}→{o} " + " ".join(out))


lead("BTC", CR[1:])
lead("USD_JPY", FX[1:])
lead("EUR_JPY", ["USD_JPY", "GBP_JPY"])
print(
    "\n=== 4. 横断の相対強度: 同じ群の平均を引いた、過去の動き(残差)と先の動きの順位相関。前半/後半 ==="
)
from scipy.stats import spearmanr


def cross(group, nm):
    avail = [s for s in group if data[s] is not None]
    t0 = max(data[s][0] for s in avail)
    end = min(data[s][0] + len(data[s][1]) * B for s in avail)
    n = int((end - t0) // B)
    L = np.array([data[s][1][(t0 - data[s][0]) // B : (t0 - data[s][0]) // B + n] for s in avail])
    ts, day, hour, half = setup(t0, L[0])
    for l in (12, 48, 288):
        P = np.array([past(x, l) for x in L])
        P = P - np.nanmean(P, axis=0)
        for h in (12, 48):
            F = np.array([fwd(x, h) for x in L])
            res = []
            for hh in (0, 1):
                sel = np.where((half == hh) & (np.arange(n) % 12 == 0))[0]
                xs = P[:, sel].ravel()
                ys = F[:, sel].ravel()
                ok = np.isfinite(xs) & np.isfinite(ys)
                ic = spearmanr(xs[ok], ys[ok])[0]
                # 上位と下位の差(費用前bp): 最も強い銘柄を売り、最も弱い銘柄を買う
                sp = []
                for j in sel:
                    p = P[:, j]
                    f = F[:, j]
                    if np.isfinite(p).all() and np.isfinite(f).all():
                        o = np.argsort(p)
                        sp.append((f[o[0]] - f[o[-1]]) * 1e4 / 2)
                res.append(f"IC{ic:+.3f} 差{np.mean(sp):+.2f}bp(n={len(sp)})")
            print(f"{nm} 過去{l * 5}分→先{h * 5}分: 前半 {res[0]} | 後半 {res[1]}")


cross(FX, "JPY6通貨")
cross(CR, "暗号")
print("=== 完了 ===")
