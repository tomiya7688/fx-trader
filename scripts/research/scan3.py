# 文献の仮説の一括検証: 各仮説は(建てる位置, 向き, 保有本数)の組。費用を引き、日ごとにまとめたt値と前半/後半で見る
import os
from datetime import UTC, datetime
from zoneinfo import ZoneInfo

import numpy as np

D = "/tmp/claude-0/-home-user/542180d4-9a8c-552a-9dd0-a147fbbb56de/scratchpad/scan/"
B = 300000
FX = ["USD_JPY", "EUR_JPY", "GBP_JPY", "AUD_JPY", "CAD_JPY", "NZD_JPY"]
CR = ["BTC", "ETH", "XRP", "SOL"]
COST = {"fx": 1.0, "cr": 2.0}
RES = []


def load(s):
    p = D + f"{s}.npz"
    if not os.path.exists(p):
        return None
    z = np.load(p)
    d = {k: z[k] for k in z.files}
    d["t0"] = int(d["t0"])
    d["lc"] = np.log(d["close"])
    return d


def local_offsets(ts, tz):
    # 各時刻の現地とUTCの差(分)。日ごとに1回だけ引く
    days = ts // 86400000
    u = np.unique(days)
    z = ZoneInfo(tz)
    off = {
        d: datetime.fromtimestamp(d * 86400 + 43200, UTC).astimezone(z).utcoffset().total_seconds()
        // 60
        for d in u
    }
    return np.array([off[d] for d in days])


def test(name, kind, ts, idx, sign, h, lc):
    # idx: 建てる位置(格子の番号)、sign: +1買い/-1売り、h: 保有本数。損益はbp
    idx = np.asarray(idx)
    sign = np.asarray(sign, float)
    ok = (idx + h < len(lc)) & (sign != 0)
    idx = idx[ok]
    sign = sign[ok]
    g = (lc[idx + h] - lc[idx]) * sign * 1e4
    f = np.isfinite(g)
    g = g[f]
    idx = idx[f]
    if len(g) < 100:
        return
    net = g - COST[kind]
    day = (ts[idx] + 9 * 3600000) // 86400000
    mid = (ts[0] + ts[-1]) // 2
    half = ts[idx] >= mid

    def stat(x, d):
        n = len(x)
        if n < 30:
            return (np.nan, np.nan, n)
        ud, inv = np.unique(d, return_inverse=True)
        s = np.bincount(inv, x)
        k = np.bincount(inv)
        mu = x.mean()
        e = s - mu * k
        se = np.sqrt((e**2).sum()) / n
        return (mu, mu / se if se > 0 else np.nan, n)

    a = stat(net, day)
    gross = g.mean()
    b1 = stat(net[~half], day[~half])
    b2 = stat(net[half], day[half])
    RES.append((name, gross, a, b1, b2))


def run_fx():
    for s in FX:
        d = load(s)
        if d is None:
            continue
        lc = d["lc"]
        ts = d["t0"] + np.arange(len(lc)) * B
        mins = (ts // 60000) % 1440
        for tz in ("Europe/London", "America/New_York", "Europe/Berlin"):
            off = local_offsets(ts, tz)
            loc = (mins + off) % 1440
            # 日中モメンタム: 現地の開始から30分(6本) → 終わりの30分
            for open_h, last_h, tag in ((8, 16.5, "開始8:00→16:30"), (8, 12.5, "開始8:00→12:30")):
                start = np.where(loc == int(open_h * 60))[0]
                a = start
                fr = lc[a + 6] - lc[a]
                last = a + int((last_h - open_h) * 12)
                test(
                    f"FX {s} 日中モメンタム {tz.split('/')[1]} {tag}",
                    "fx",
                    ts,
                    last,
                    np.sign(fr),
                    6,
                    lc,
                )
            # フィキシング(ロンドン16:00、ベルリン14:15): 前の30分は買い、後の30分は売り(ドル/円ペアを買う向き)
            if tz == "Europe/London":
                fixm = 16 * 60
            elif tz == "Europe/Berlin":
                fixm = 14 * 60 + 15
            else:
                continue
            e = np.where(loc == fixm)[0]
            test(
                f"FX {s} フィキシング前30分 買い {tz.split('/')[1]}",
                "fx",
                ts,
                e - 6,
                np.ones(len(e)),
                6,
                lc,
            )
            test(
                f"FX {s} フィキシング後30分 売り {tz.split('/')[1]}",
                "fx",
                ts,
                e,
                -np.ones(len(e)),
                6,
                lc,
            )
        # 東京9:55フィキシング
        loc = (mins + 540) % 1440
        e = np.where(loc == 9 * 60 + 55)[0]
        test(f"FX {s} 東京9:55前25分 買い", "fx", ts, e - 5, np.ones(len(e)), 5, lc)
        test(f"FX {s} 東京9:55後30分 売り", "fx", ts, e, -np.ones(len(e)), 6, lc)
        # 五十日(5,10,15,20,25,30日)の東京フィキシング前だけ
        dom = np.array([datetime.fromtimestamp((t + 9 * 3600000) / 1000, UTC).day for t in ts[e]])
        g = np.isin(dom, [5, 10, 15, 20, 25, 30])
        test(f"FX {s} 東京9:55前 五十日のみ 買い", "fx", ts, (e - 5)[g], np.ones(g.sum()), 5, lc)
        # 時間帯別(日本時間の毎時)の先1時間: 保有1時間、全24時間帯を買い/売りで
        hr = ((ts // 3600000) + 9) % 24
        mm = (ts // 60000) % 60
        for h_ in range(24):
            e = np.where((hr == h_) & (mm == 0))[0]
            test(f"FX {s} 時間帯{h_:02d}時JST 買い 1時間", "fx", ts, e, np.ones(len(e)), 12, lc)
            test(f"FX {s} 時間帯{h_:02d}時JST 売り 1時間", "fx", ts, e, -np.ones(len(e)), 12, lc)


def run_cr():
    for s in CR:
        d = load(s)
        if d is None:
            continue
        lc = d["lc"]
        ts = d["t0"] + np.arange(len(lc)) * B
        vol = d["volume"]
        mins = (ts // 60000) % 1440
        # 日中モメンタム: UTC 0時から30分 → 24時間後の最後の30分、8時間窓(8時開始→15:30)
        for st, L, tag in (
            (0, 24, "UTC0時→23:30"),
            (0, 8, "UTC0時→7:30"),
            (8, 8, "UTC8時→15:30"),
            (16, 8, "UTC16時→23:30"),
            (13 * 60 + 30, 8, "UTC13:30→21:00"),
        ):
            a = (
                np.where(mins == (st * 60 if st < 24 else st))[0]
                if st < 24
                else np.where(mins == st)[0]
            )
            a = np.where(mins == (st * 60 if st < 24 * 60 and st < 100 else st))[0]
            fr = lc[np.minimum(a + 6, len(lc) - 1)] - lc[a]
            test(f"暗号 {s} 日中モメンタム {tag}", "cr", ts, a + L * 12 - 6, np.sign(fr), 6, lc)
        # 出来高条件付き反転: 過去12本(60分)の動き、相対出来高(過去1日の中央値に対する)
        v = np.where(np.isfinite(vol), vol, 0.0)
        vs = np.convolve(v, np.ones(12), "full")[: len(v)]  # 直近60分の出来高
        med = np.full(len(v), np.nan)
        step = 12
        past = lc - np.r_[np.full(12, np.nan), lc[:-12]]
        # 過去288本(1日)の60分出来高の中央値を、12本ごとに計算
        idx_all = np.arange(300, len(lc) - 60, 12)
        rel = np.full(len(lc), np.nan)
        for i in idx_all:
            w = vs[i - 288 : i : 12]
            m = np.median(w)
            rel[i] = vs[i] / m if m > 0 else np.nan
        sd = np.nanstd(past[np.isfinite(past)][:200000])
        for h in (12, 48):
            sel = idx_all[np.isfinite(rel[idx_all]) & np.isfinite(past[idx_all])]
            for tag, m in (
                ("低出来高", rel[sel] < 0.7),
                ("高出来高", rel[sel] > 1.5),
                ("全体", rel[sel] > 0),
            ):
                i = sel[m]
                test(
                    f"暗号 {s} 反転(60分)×{tag} 先{h * 5}分", "cr", ts, i, -np.sign(past[i]), h, lc
                )
                test(f"暗号 {s} 継続(60分)×{tag} 先{h * 5}分", "cr", ts, i, np.sign(past[i]), h, lc)
            # 出来高で重みを付けた符号は、符号だけ使う代わりに上位三分の一の大きな動きだけ
            big = np.abs(past[sel]) > np.nanquantile(np.abs(past[sel]), 0.9)
            i = sel[big]
            test(
                f"暗号 {s} 大きな動き(上位10%)の反転 先{h * 5}分",
                "cr",
                ts,
                i,
                -np.sign(past[i]),
                h,
                lc,
            )
            test(
                f"暗号 {s} 大きな動き(上位10%)の継続 先{h * 5}分",
                "cr",
                ts,
                i,
                np.sign(past[i]),
                h,
                lc,
            )
            for rv, tag in ((rel[sel] < 0.7, "低出来高"), (rel[sel] > 1.5, "高出来高")):
                i = sel[big & rv]
                test(
                    f"暗号 {s} 大きな動き×{tag} の反転 先{h * 5}分",
                    "cr",
                    ts,
                    i,
                    -np.sign(past[i]),
                    h,
                    lc,
                )
                test(
                    f"暗号 {s} 大きな動き×{tag} の継続 先{h * 5}分",
                    "cr",
                    ts,
                    i,
                    np.sign(past[i]),
                    h,
                    lc,
                )
        # 時間帯(UTC)別の1時間: 買い/売り
        hr = (ts // 3600000) % 24
        mm = (ts // 60000) % 60
        for h_ in range(24):
            e = np.where((hr == h_) & (mm == 0))[0]
            test(f"暗号 {s} 時間帯UTC{h_:02d}時 買い 1時間", "cr", ts, e, np.ones(len(e)), 12, lc)
            test(f"暗号 {s} 時間帯UTC{h_:02d}時 売り 1時間", "cr", ts, e, -np.ones(len(e)), 12, lc)
    # BTC主導: BTCの直近k本の動きの向きで、他銘柄を次のh本建てる
    b = load("BTC")
    for s in CR[1:]:
        d = load(s)
        if b is None or d is None:
            continue
        t0 = max(b["t0"], d["t0"])
        end = min(b["t0"] + len(b["lc"]) * B, d["t0"] + len(d["lc"]) * B)
        n = int((end - t0) // B)
        la = b["lc"][(t0 - b["t0"]) // B :][:n]
        lb = d["lc"][(t0 - d["t0"]) // B :][:n]
        ts = t0 + np.arange(n) * B
        for k in (1, 3, 6):
            p = la - np.r_[np.full(k, np.nan), la[:-k]]
            sd = np.nanstd(p)
            for h in (1, 3, 6):
                i = np.where(np.isfinite(p) & (np.abs(p) > 1.5 * sd) & (np.arange(n) % h == 0))[0]
                test(
                    f"暗号 BTC主導→{s} 過去{k * 5}分の大きな動きに順張り 先{h * 5}分",
                    "cr",
                    ts,
                    i,
                    np.sign(p[i]),
                    h,
                    lb,
                )


run_fx()
run_cr()
N = len(RES)
# 試した数Nの補正: ボンフェローニ(片側5%をNで割った正規分布の点)
from statistics import NormalDist

tcrit = NormalDist().inv_cdf(1 - 0.05 / N / 2)
print(f"試した仮説の数 N={N}、補正後の|t|の基準={tcrit:.2f}")
print("\n=== 費用後の平均が正で、前半と後半の両方が正のもの(t順) ===")
rows = [r for r in RES if np.isfinite(r[2][1]) and r[2][0] > 0 and r[3][0] > 0 and r[4][0] > 0]
rows.sort(key=lambda r: -r[2][1])
for r in rows[:30]:
    print(
        f"{r[0]:62s} 費用前{r[1]:+6.2f} 費用後{r[2][0]:+6.2f}bp t={r[2][1]:+5.2f} n={r[2][2]} 前半{r[3][0]:+6.2f}(t{r[3][1]:+.1f}) 後半{r[4][0]:+6.2f}(t{r[4][1]:+.1f})"
    )
print(
    f"\n補正後の基準を超えたもの: {sum(1 for r in RES if np.isfinite(r[2][1]) and r[2][1] > tcrit)}件"
)
print("\n=== 費用前の平均が大きい順(費用の壁との距離を見る)、前半/後半が同じ向きのもの ===")
rows = [
    r
    for r in RES
    if np.isfinite(r[3][0])
    and np.isfinite(r[4][0])
    and np.sign(r[3][0] + COST["fx"]) == np.sign(r[4][0] + COST["fx"])
    and r[1] > 0
]
rows.sort(key=lambda r: -r[1])
for r in rows[:20]:
    print(f"{r[0]:62s} 費用前{r[1]:+6.2f} 費用後{r[2][0]:+6.2f}bp t={r[2][1]:+5.2f} n={r[2][2]}")
import pickle

pickle.dump(RES, open(D + "scan3.pkl", "wb"))
