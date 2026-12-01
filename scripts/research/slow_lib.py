# ruff: noqa: E501
# 遅延に強い先行遅行の共通部品: 日のnpz(slow_extract.pyの出力)を読み、先行元の1秒の価格・追随側の約定を取り出し、遅れ別の応答と取引の再現を行う
import glob
import os

import numpy as np

SYMS = ["BTC", "ETH", "XRP", "SOL", "DOGE", "LTC", "ADA", "DOT", "LINK", "ATOM", "XLM", "BCH"]
# 遅れの区間(秒)。応答は先行元の直近10秒の動きに対する、追随側の価格の動き
LAG_EDGES = [
    (-10, 0),
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 5),
    (5, 10),
    (10, 20),
    (20, 30),
    (30, 60),
    (60, 120),
    (120, 300),
]
CUM_H = [1, 2, 3, 5, 10, 20, 30, 60, 120, 300]  # 累積応答の長さ(秒)
HY_LAGS = [0, 1, 2, 3, 5, 10, 20, 30, 60, 120, 300]
# 手数料(片道bp、テイカー)。GMOの公開ページ(coin.z.com/jp/corp/guide/fees/ 、2026-12-01に取得)の抽出: レバレッジはBTC・ETH・XRP・LTC・BCHが無料、他は0.03%(=3bp。利用者の情報のSOL 3bpとも一致)。現物はBTC・ETH・XRPが0.05%、他は0.09%
# ページの抽出は小さなモデルによる要約で、銘柄の区分に曖昧さがあるため、運用前に公式で再確認する
FEE_LEV = {"BTC": 0.0, "ETH": 0.0, "XRP": 0.0, "LTC": 0.0, "BCH": 0.0}
FEE_LEV_DEFAULT = 3.0
FEE_SPOT = {"BTC": 5.0, "ETH": 5.0, "XRP": 5.0}
FEE_SPOT_DEFAULT = 9.0


# {
#   "責務": {"fee_one_way": "追随側の商品の片道手数料(bp)を返す(仮定の表)"},
#   "引数": {"sym": "銘柄", "kind": "'JPY'=レバレッジ、'S'=現物"},
#   "戻り値": "片道のbp"
# }
def fee_one_way(sym, kind):
    return FEE_SPOT.get(sym, FEE_SPOT_DEFAULT) if kind == "S" else FEE_LEV.get(sym, FEE_LEV_DEFAULT)


# {
#   "責務": {"list_days": "出力フォルダのnpzの日付を昇順で返す"},
#   "引数": {"folder": "slow_extract.pyの出力フォルダ"},
#   "戻り値": "日付文字列の一覧"
# }
def list_days(folder):
    return sorted(os.path.basename(f)[:-4] for f in glob.glob(f"{folder}/*.npz"))


# {
#   "責務": {"Day": "1日分のデータ。先行元の1秒の価格(bp)と、追随側の約定の配列を持つ"},
#   "フィールド": {"t0": "その日の開始(UTC秒)", "lead": "先行元の名前→86400本の価格(bp)", "gmo": "(銘柄,'JPY'|'S')→(t,p,side,q)"}
# }
class Day:
    # {
    #   "責務": {"__init__": "npzを読み、先行元と追随側に分ける。合成の先行元(BTCとETHの平均など)も作る"},
    #   "引数": {"path": "npzのパス"}
    # }
    def __init__(self, path):
        z = np.load(path)
        self.date = os.path.basename(path)[:-4]
        self.t0 = float(z["t0"])
        self.lead = {}
        for k in z.files:
            if k[:3] in ("bs_", "bp_", "by_") and not k.endswith("_p0"):
                self.lead[k] = z[k].astype(np.float64)
        self.gmo = {}
        for k in z.files:
            if k.startswith("g_") and k.endswith("_t"):
                _, kind, sym = k[:-2].split("_")
                self.gmo[(sym, kind)] = (z[k], z[k[:-2] + "_p"], z[k[:-2] + "_s"], z[k[:-2] + "_q"])
        # GMOの大型(BTC・ETHのレバレッジ)の1秒の価格も先行元の候補にする
        for sym in ("BTC", "ETH"):
            if (sym, "JPY") in self.gmo:
                t, p, _, _ = self.gmo[(sym, "JPY")]
                self.lead[f"gm_{sym}"] = grid_from_ticks(t, p, self.t0)
        if "bs_BTC" in self.lead and "bs_ETH" in self.lead:
            self.lead["mkt"] = 0.5 * (self.lead["bs_BTC"] + self.lead["bs_ETH"])  # 大型2つの平均
        pb = [self.lead[k] for k in ("bs_BTC", "bp_BTC", "by_BTC") if k in self.lead]
        if len(pb) >= 2:
            self.lead["comp_BTC"] = np.mean(pb, axis=0)  # 複数の取引所のBTCの合成(P1)


# {
#   "責務": {"grid_from_ticks": "約定(時刻秒, 価格)を1秒ごとの最後の価格(最初の価格からの対数の差、bp)に直す"},
#   "引数": {"t": "時刻秒", "p": "価格", "t0": "開始(UTC秒)"},
#   "戻り値": "86400本の配列"
# }
def grid_from_ticks(t, p, t0):
    import pandas as pd

    idx = np.floor(t - t0).astype(int)
    ok = (idx >= 0) & (idx < 86400)
    s = np.full(86400, np.nan)
    s[idx[ok]] = np.log(p[ok])
    s = pd.Series(s).ffill().bfill().values
    return (s - s[0]) * 1e4


# {
#   "責務": {"ret_window": "1秒の価格(bp)から、直近w秒の変化(bp)を返す。先頭のw本は0"},
#   "引数": {"g": "価格の配列", "w": "窓(秒)"},
#   "戻り値": "同じ長さの配列(時刻sの値は g[s]-g[s-w])"
# }
def ret_window(g, w):
    r = np.zeros_like(g)
    r[w:] = g[w:] - g[:-w]
    return r


# {
#   "責務": {"last_price_at": "約定の列から、時刻x以前の最後の約定価格(対数、bp)を返す。無ければnan"},
#   "引数": {"t": "約定の時刻(昇順)", "lp": "約定価格の対数(bp)", "x": "問い合わせの時刻の配列"},
#   "戻り値": "配列"
# }
def last_price_at(t, lp, x):
    i = np.searchsorted(t, x, side="right") - 1
    out = np.where(i >= 0, lp[np.clip(i, 0, None)], np.nan)
    return out


# {
#   "責務": {"hour_group": "時刻(UTC秒)を日本時間の6時間ごとの群(0:0-6,1:6-12,2:12-18,3:18-24時)にする"},
#   "戻り値": "整数の配列"
# }
def hour_group(ts):
    return (((np.asarray(ts) + 9 * 3600) % 86400) // 21600).astype(int)


# {
#   "責務": {"response_stats": "先行元・追随側の1組について、1日分の応答の十分統計量と、大きな動きの後の条件付き応答を返す"},
#   "処理": ["10秒ごとの時刻tで、先行元の直近10秒の動きLを取る", "追随側の最後の約定価格の動きFを各遅れの区間で測る", "L×F・L²・F²・件数を時間帯群ごとに足す", "|L|が当日のL標準偏差のk倍(k=2.5)以上の時は、向き×F(0,h)の累積と件数も足す"],
#   "引数": {"lead": "先行元の1秒の価格(bp)", "ft": "追随側の約定の時刻", "fp": "約定価格", "t0": "その日の開始"},
#   "戻り値": "(stat[遅れ区間,時間帯群,4], cond[累積h,時間帯群,3], pre[時間帯群,3], 先行元の標準偏差, reg[累積h,時間帯群,6]) のタプル。無ければNone"
# }
def response_stats(lead, ft, fp, t0, w=10, step=10, k=2.5):
    if len(ft) < 30:
        return None
    lp = np.log(fp) * 1e4
    ts = np.arange(300 + w, 86400 - 300, step)  # 標本の秒(先行元の格子の添字)
    L = lead[ts] - lead[ts - w]
    x0 = t0 + ts + 1.0  # 秒sの値は(s+1)秒に確定する。確定した時刻を基準にする
    base = last_price_at(ft, lp, x0)
    hg = hour_group(x0)
    stat = np.zeros((len(LAG_EDGES), 4, 4))
    for j, (a, b) in enumerate(LAG_EDGES):
        F = last_price_at(ft, lp, x0 + b) - last_price_at(ft, lp, x0 + a)
        ok = np.isfinite(F) & np.isfinite(L)
        for g in range(4):
            m = ok & (hg == g)
            stat[j, g] = [np.sum(L[m] * F[m]), np.sum(L[m] ** 2), np.sum(F[m] ** 2), m.sum()]
    sd = np.std(L)
    big = np.abs(L) >= k * sd if sd > 0 else np.zeros(len(L), bool)
    d = np.sign(L)
    cond = np.zeros((len(CUM_H), 4, 3))
    for j, h in enumerate(CUM_H):
        F = d * (last_price_at(ft, lp, x0 + h) - base)
        ok = big & np.isfinite(F)
        for g in range(4):
            m = ok & (hg == g)
            cond[j, g] = [F[m].sum(), m.sum(), np.abs(L[m]).sum()]
    # 先行元自身のその後の動きLf(0,h)を調整した、純粋な遅れの応答: F(0,h)をLとLfに回帰するための和
    reg = np.zeros((len(CUM_H), 4, 6))
    for j, h in enumerate(CUM_H):
        Lf = lead[ts + h] - lead[ts]
        F = last_price_at(ft, lp, x0 + h) - base
        ok = np.isfinite(F) & np.isfinite(L)
        for g in range(4):
            m = ok & (hg == g)
            reg[j, g] = [
                np.sum(L[m] ** 2),
                np.sum(L[m] * Lf[m]),
                np.sum(Lf[m] ** 2),
                np.sum(L[m] * F[m]),
                np.sum(Lf[m] * F[m]),
                m.sum(),
            ]
    Fpre = d * (base - last_price_at(ft, lp, x0 - w))
    ok = big & np.isfinite(Fpre)
    pre = np.zeros((4, 3))
    for g in range(4):
        m = ok & (hg == g)
        pre[g] = [Fpre[m].sum(), m.sum(), np.abs(L[m]).sum()]
    return stat, cond, pre, float(sd), reg


# {
#   "責務": {"hy_corr": "Hayashi-Yoshida: 追随側の約定の間隔ごとの変化と、先行元を遅れlagだけ前にずらした同じ間隔の変化の積の和を、遅れ別に返す"},
#   "引数": {"lead": "先行元の1秒の価格(bp)", "ft/fp": "追随側の約定", "t0": "その日の開始", "lags": "遅れ(秒)の一覧"},
#   "戻り値": "(各遅れの共分散の和, 追随側の変化の2乗和, 先行元の1秒の変化の2乗和)。約定が少なければNone"
# }
def hy_corr(lead, ft, fp, t0, lags=HY_LAGS):
    if len(ft) < 30:
        return None
    lp = np.log(fp) * 1e4
    rF = np.diff(lp)
    ta, tb = ft[:-1] - t0, ft[1:] - t0
    keep = (tb - ta < 600) & (ta > 400) & (tb < 86400 - 5)  # 10分以上空いた間隔は除く(夜間の欠測)
    rF, ta, tb = rF[keep], ta[keep], tb[keep]
    grid = np.arange(86400) + 1.0  # 秒sの値は(s+1)秒に確定
    out = []
    for lg in lags:
        La = np.interp(ta - lg, grid, lead)
        Lb = np.interp(tb - lg, grid, lead)
        out.append(float(np.sum(rF * (Lb - La))))
    return np.array(out), float(np.sum(rF**2)), float(np.sum(np.diff(lead) ** 2))


# {
#   "責務": {"make_signals": "先行元の1秒の価格から、窓w秒の動きが合図の条件(絶対量A bp以上、かつ直前1時間の同じ動きの標準偏差のzm倍以上)を満たす秒を、重なりを避けて返す"},
#   "引数": {"lead": "1秒の価格(bp)", "w": "窓", "A": "絶対量の下限(bp)", "zm": "標準偏差の倍数", "gap": "次の合図までの最小の間隔(秒)", "T": "直前の標準偏差を測る長さ(秒)"},
#   "戻り値": "(合図の秒の添字, 向き, 動き(bp), z)。直前の標準偏差は、その秒より前の値だけで測る"
# }
def make_signals(lead, w, A, zm, gap, T=3600):
    r = ret_window(lead, w)
    c = np.concatenate([[0.0], np.cumsum(r)])
    c2 = np.concatenate([[0.0], np.cumsum(r * r)])
    n = len(r)
    idx = np.arange(n)
    lo = np.clip(idx - T, 0, None)
    cnt = np.maximum(idx - lo, 1)
    mean = (c[idx] - c[lo]) / cnt
    var = (c2[idx] - c2[lo]) / cnt - mean**2
    sd = np.sqrt(np.maximum(var, 1e-12))  # 時刻idxの手前までの区間(idx自身は含めない)
    z = r / sd
    cond = (np.abs(r) >= A) & (np.abs(z) >= zm) & (idx >= T)
    cand = np.where(cond)[0]
    keep, last = [], -(10**9)
    for i in cand:
        if i - last >= gap:
            keep.append(i)
            last = i
    keep = np.array(keep, dtype=int)
    return keep, np.sign(r[keep]).astype(int), r[keep], z[keep]


# {
#   "責務": {"simulate_follow": "合図ごとに、追随側へ遅れdelay秒後以降の同じ向きの最初の約定で入り、hold秒後以降の逆向きの最初の約定で出る取引を再現する(約定価格にスプレッドが入っている)"},
#   "引数": {"t0": "その日の開始", "sig_i": "合図の秒の添字", "dirn": "向き", "gmo": "(t,p,side,q)", "delay": "合図の秒が確定してからの遅れ(秒)", "hold": "保有(秒)", "max_wait": "入りを待つ上限(秒)", "slip_bp": "入りの不利(bp)", "fee": "片道の手数料(bp)"},
#   "戻り値": "(入りの時刻, 損益bp(費用後), 合図の番号, 入りの約定の添字, 出の約定の添字) の配列5つ",
#   "補足": "重なりは合図の間隔(make_signalsのgap)と、建玉がある間の合図の破棄で避ける。入れなかった合図は捨てる(再挑戦しない)"
# }
def simulate_follow(t0, sig_i, dirn, gmo, delay, hold, max_wait=30.0, slip_bp=0.0, fee=0.0):
    t, p, s, _ = gmo
    e = np.array([], dtype=float)
    ei_ = np.array([], dtype=int)
    if len(sig_i) == 0 or len(t) < 10:
        return e, e, ei_, ei_, ei_
    tsig = t0 + sig_i + 1.0 + delay  # 秒sの値は(s+1)秒に確定し、そこからdelay後
    buy = np.where(s > 0)[0]
    sell = np.where(s < 0)[0]
    lp = np.log(p)
    ent_i = np.full(len(sig_i), -1)
    ex_i = np.full(len(sig_i), -1)
    for dsg, ent_pool, ex_pool in (
        (1, buy, sell),
        (-1, sell, buy),
    ):  # 買いで入るなら、買い手の約定(不利側)の価格で入り、売り手の約定で出る
        m = np.where(dirn == dsg)[0]
        if len(m) == 0 or len(ent_pool) == 0 or len(ex_pool) == 0:
            continue
        te, tx = t[ent_pool], t[ex_pool]
        k = np.searchsorted(te, tsig[m])
        okk = k < len(te)
        kk = np.minimum(k, len(te) - 1)
        okk &= (te[kk] - tsig[m]) <= max_wait
        ei = ent_pool[kk]
        k2 = np.searchsorted(tx, t[ei] + hold)
        okk &= k2 < len(tx)
        xi = ex_pool[np.minimum(k2, len(tx) - 1)]
        ent_i[m[okk]], ex_i[m[okk]] = ei[okk], xi[okk]
    ok = ent_i >= 0
    # 建玉がある間に出た合図は捨てる(判断部品と同じ。薄い追随側で出が遅れた時に重ならないようにする)
    busy_until = -1e18
    for n in np.where(ok)[0]:
        if t0 + sig_i[n] + 1.0 <= busy_until:
            ok[n] = False
        else:
            busy_until = t[ex_i[n]]
    g = (lp[ex_i[ok]] - lp[ent_i[ok]]) * dirn[ok] * 1e4
    return t[ent_i[ok]], g - slip_bp - 2 * fee, np.where(ok)[0], ent_i[ok], ex_i[ok]


# {
#   "責務": {"day_index": "UTC秒から、日本時間7:00区切りの日番号を返す"},
#   "戻り値": "整数"
# }
def day_index(ts):
    return np.floor((np.asarray(ts) - 22 * 3600) / 86400).astype(int)


# {
#   "責務": {"wilson_lo": "日勝率(勝ち日/日数)のWilson 95%下限を返す"},
#   "戻り値": "下限(0〜1)"
# }
def wilson_lo(k, n, z=1.96):
    if n == 0:
        return 0.0
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    r = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return float((c - r) / d)


# {
#   "責務": {"summarize": "取引の(時刻,損益bp)から、日損益に直して複数の指標(1回bp・日勝率と下限・日シャープ・最悪の日・取引/日・勝ち取引率)を返す"},
#   "引数": {"ts": "入りの時刻(UTC秒)", "pnl": "損益bp", "all_days": "全日の日番号(取引の無い日を0として数える)"},
#   "戻り値": "辞書"
# }
def summarize(ts, pnl, all_days):
    ts, pnl = np.asarray(ts), np.asarray(pnl)
    nd = len(all_days)
    if len(pnl) == 0 or nd == 0:
        return dict(
            n=0,
            per_trade=0.0,
            win_rate=0.0,
            daywin=0.0,
            lo=0.0,
            sharpe=0.0,
            worst=0.0,
            tpd=0.0,
            days=nd,
        )
    day = day_index(ts)
    pos = {d: i for i, d in enumerate(all_days)}
    daily = np.zeros(nd)
    for d, v in zip(day, pnl):
        if d in pos:
            daily[pos[d]] += v
    sd = daily.std(ddof=1) if nd > 1 else 0.0
    k = int((daily > 0).sum())
    return dict(
        n=len(pnl),
        per_trade=float(pnl.mean()),
        win_rate=float((pnl > 0).mean()),
        daywin=k / nd,
        lo=wilson_lo(k, nd),
        sharpe=float(daily.mean() / sd) if sd > 0 else 0.0,
        worst=float(daily.min()),
        tpd=len(pnl) / nd,
        days=nd,
        daily=daily,
    )
