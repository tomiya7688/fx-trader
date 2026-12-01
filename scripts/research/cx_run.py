# 暗号資産の先行遅行の型の一括試験: cx_cache.py のキャッシュを読み、型×設定ごとの取引(時刻・損益bp)を保存する
# 型: 先行側(bn_spot/bn_perp/bybit/okx/multi)の窓の動き(jump)、約定の買い売りの偏り(flow)、
#     jumpに板の偏りの一致を足したもの(jumpbook)
# 使い方: python cx_run.py キャッシュ 開始日 終了日 出力pkl 銘柄 [grid=full|fixed]
#   fixed は cx_fixed.json の設定だけを測る(設計の月で選んだ設定を別の月へ当てる)
import datetime as dt
import itertools
import json
import os
import pickle
import sys

import numpy as np
import pandas as pd

CACHE, START, END, OUT, SYMS = sys.argv[1:6]
MODE = sys.argv[6] if len(sys.argv) > 6 else "full"
TRAIL = 3600
d0, d1 = dt.date.fromisoformat(START), dt.date.fromisoformat(END)


def day_start(d):
    return int(dt.datetime(d.year, d.month, d.day, tzinfo=dt.timezone.utc).timestamp())


T0 = day_start(d0 - dt.timedelta(days=1)) + 21 * 3600
T1 = day_start(d1) + 21 * 3600
N = T1 - T0


# {
#   "責務": {"load_leader": "先行側の1秒の配列(価格・買い額・売り額)を、GMOの期間に合わせてつなぐ"},
#   "引数": {"src": "取得元", "sym": "銘柄"},
#   "戻り値": {"arrays": "(価格(欠けはnan), 買い額, 売り額)。1日も無ければNone"}
# }
def load_leader(src, sym):
    px, bv, sv, got = np.full(N, np.nan), np.zeros(N, np.float32), np.zeros(N, np.float32), 0
    d = d0 - dt.timedelta(days=1)
    while d <= d1 + dt.timedelta(days=1):
        f = f"{CACHE}/l_{src}_{sym}_{d}.npz"
        if os.path.exists(f):
            z = np.load(f)
            s = int(z["start"]) - T0
            a, b = max(s, 0), min(s + 86400, N)
            if b > a:
                px[a:b], bv[a:b], sv[a:b] = (
                    z["p"][a - s : b - s],
                    z["bv"][a - s : b - s],
                    z["sv"][a - s : b - s],
                )
                got += 1
        d += dt.timedelta(days=1)
    return (px, bv, sv) if got else None


def load_gmo(sym):
    ts, ps, ss = [], [], []
    d = d0
    while d <= d1:
        f = f"{CACHE}/g_{sym}_{d}.npz"
        if os.path.exists(f):
            z = np.load(f)
            ts.append(z["t"])
            ps.append(z["p"])
            ss.append(z["s"])
        d += dt.timedelta(days=1)
    if not ts:
        return None
    t, p, s = np.concatenate(ts), np.concatenate(ps), np.concatenate(ss)
    o = np.argsort(t, kind="stable")
    return t[o], p[o], s[o]


# {
#   "責務": {"load_book": "板の偏り(-1%側と+1%側の厚みの差/和)を1秒の系列にする(直前の値を持ち越す)"},
#   "引数": {"sym": "銘柄"},
#   "戻り値": {"imb": "長さNの配列(欠けは0)"}
# }
def load_book(sym):
    imb = np.full(N, np.nan)
    d = d0 - dt.timedelta(days=1)
    while d <= d1:
        f = f"{CACHE}/bd_{sym}_{d}.npz"
        if os.path.exists(f):
            z = np.load(f)
            pct = list(z["pct"])
            if -1 in pct and 1 in pct:
                v = z["v"]
                b, a = v[:, pct.index(-1)], v[:, pct.index(1)]
                i = z["t"] - T0
                ok = (i >= 0) & (i < N)
                imb[i[ok]] = ((b - a) / (b + a))[ok]
        d += dt.timedelta(days=1)
    return pd.Series(imb).ffill(limit=120).fillna(0).values


def ffill_log(px):
    return np.log(pd.Series(px).ffill().values)


def window_sig(lp, W, thr):
    pw = np.r_[np.full(W, np.nan), lp[W:] - lp[:-W]]
    sd = pd.Series(pw).rolling(TRAIL, min_periods=TRAIL).std().shift(1).values
    sig = np.where(np.abs(pw) > thr * sd, np.sign(pw), 0)
    sig[np.isnan(sd) | np.isnan(pw)] = 0
    return sig.astype(np.int8)


def flow_sig(net, W, thr):
    cs = np.cumsum(net.astype(np.float64))
    nw = np.r_[np.full(W, np.nan), cs[W:] - cs[:-W]]
    sd = pd.Series(nw).rolling(TRAIL, min_periods=TRAIL).std().shift(1).values
    sig = np.where(np.abs(nw) > thr * sd, np.sign(nw), 0)
    sig[np.isnan(sd) | np.isnan(nw)] = 0
    return sig.astype(np.int8)


# {
#   "責務": {"simulate": "合図の列からGMOの約定の向きの価格で入り、保有後に逆向きの約定で出る取引の一覧を作る"},
#   "引数": {"sig": "秒ごとの向き(-1,0,1)", "g": "GMOの(時刻,価格,向き)", "lag": "遅れ秒", "hold": "保有秒"},
#   "戻り値": {"trades": "(出の時刻, 損益bp)の配列"}
# }
def simulate(sig, gsplit, lag, hold):
    tb, pb, ts_, ps_ = gsplit
    out_t, out_p, last = [], [], -1e9
    for i in np.flatnonzero(sig):
        if i - last < hold + lag + 5:
            continue
        te = T0 + i + lag
        up = sig[i] > 0
        at, ap = (tb, pb) if up else (ts_, ps_)
        k = np.searchsorted(at, te)
        if k >= len(at) or at[k] - te > 5:
            continue
        entry, tx = ap[k], at[k] + hold
        ot, op = (ts_, ps_) if up else (tb, pb)
        m = np.searchsorted(ot, tx)
        if m >= len(ot) or ot[m] - tx > 5:
            continue
        out_t.append(ot[m])
        out_p.append(np.log(op[m] / entry) * sig[i] * 1e4)
        last = i
    return np.array(out_t), np.array(out_p)


def build_sigs(sym, lead, book, cfgs):
    # cfgs: (型, 先行側, W, thr)の一覧 -> 合図の配列の辞書
    cache, res = {}, {}
    for kind, src, W, thr in cfgs:
        if src == "multi":
            names = [s for s in ("bn_spot", "bn_perp", "bybit") if s in lead]
        else:
            names = [src] if src in lead else []
        if not names:
            continue
        key = (kind, src, W, thr)
        if kind in ("jump", "jumpbook"):
            lps = cache.setdefault(
                ("lp", src), np.mean([ffill_log(lead[s][0]) for s in names], axis=0)
            )
            sg = window_sig(lps, W, thr)
            if kind == "jumpbook":
                sg = np.where(np.sign(book) == sg, sg, 0).astype(np.int8)
        else:
            net = cache.setdefault(
                ("net", src), sum(lead[s][1].astype(np.float64) - lead[s][2] for s in names)
            )
            sg = flow_sig(net, W, thr)
        res[key] = sg
    return res


FULL = []
for src in ("bn_spot", "bn_perp", "bybit", "okx", "multi"):
    for W, thr in itertools.product((5, 10, 20), (3.0, 4.0)):
        FULL.append(("jump", src, W, thr))
for src in ("multi", "bn_perp"):
    for W, thr in itertools.product((10, 30), (3.0, 4.0)):
        FULL.append(("flow", src, W, thr))
for src in ("multi", "bn_perp"):
    for W, thr in ((10, 3.0), (10, 4.0)):
        FULL.append(("jumpbook", src, W, thr))
LAGS_HOLDS = list(itertools.product((1, 3), (15, 30, 60)))

if __name__ == "__main__":
    out = {}
    for sym in SYMS.split(","):
        g = load_gmo(sym)
        if g is None:
            print(sym, "GMOなし")
            continue
        t, p, s = g
        gsplit = (t[s > 0], p[s > 0], t[s < 0], p[s < 0])
        lead = {
            src: x
            for src in ("bn_spot", "bn_perp", "bybit", "okx")
            if (x := load_leader(src, sym)) is not None
        }
        book = load_book(sym)
        if MODE == "fixed":
            fx = json.load(open(os.path.join(os.path.dirname(__file__), "cx_fixed.json")))
            todo = [(tuple(c["sig"]), c["lag"], c["hold"]) for c in fx if c["sym"] == sym]
            cfgs = sorted({c[0] for c in todo})
        else:
            cfgs = FULL
            todo = [(c, lg, h) for c in cfgs for lg, h in LAGS_HOLDS]
        sigs = build_sigs(sym, lead, book, cfgs)
        for key, lg, h in todo:
            if key not in sigs:
                continue
            tt, pp = simulate(sigs[key], gsplit, lg, h)
            out[(sym, *key, lg, h)] = (tt, pp)
        print(sym, "done", len(out), flush=True)
    pickle.dump(out, open(OUT, "wb"))
