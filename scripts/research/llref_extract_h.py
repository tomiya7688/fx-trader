# 先行遅行の特徴・経路の抽出(0.5秒刻み版。約定の遅れ0.5・1.5秒の感度用): 日ごとにGMOとBinanceの約定を取り、合図ごとの特徴と、合図後の価格の経路をnpzに保存する
# 合図は ll6.py と同じ(窓10秒・変動の3倍)。合図の秒を全部記録し(約定が無くて見送った合図の次の秒の再挑戦も再現するため)、保有・遅れ・重なりの選択は分析側で行う
# 価格は、合図の直前のGMOの約定価格(g_px)からの対数の差(bp)で持つ(単精度でも誤差を小さくするため)
# 経路のBinanceは、時刻tに分かっている値だけ(llref_lib.simulate の bn_causal=True で使う)
# 使い方: LL_GMO_SUFFIX=_JPY python llref_extract_h.py 開始日 終了日 出力フォルダ [作業フォルダ]
import datetime as dt
import io
import os
import subprocess
import sys
import zipfile

import numpy as np
import pandas as pd

START, END, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
WORK = sys.argv[4] if len(sys.argv) > 4 else "/tmp/llref_w"
SYMS = os.environ.get("LL_SYMS", "BTC,ETH,SOL").split(",")
SUFFIX = os.environ.get("LL_GMO_SUFFIX", "")
os.makedirs(WORK, exist_ok=True)
os.makedirs(OUT, exist_ok=True)
W, THR, TRAIL, GAP, K = (
    10,
    3.0,
    3600,
    1,
    151,
)  # 経路は合図から0..75秒を0.5秒刻み(k番目=合図の秒+0.5k秒)
STEP = 0.5


# {
#   "責務": {"fetch": "URLを取得して保存する。既にあれば再取得しない"},
#   "引数": {"url": "取得先", "path": "保存先"},
#   "戻り値": "取得できたらTrue",
#   "副作用": "curlでファイルを書く"
# }
def fetch(url, path):
    if os.path.exists(path) and os.path.getsize(path) > 1000:
        return True
    subprocess.run(
        ["curl", "-s", "-m", "300", "-A", "fx-trader-research", "-o", path, url], check=False
    )
    return os.path.exists(path) and os.path.getsize(path) > 1000


def tsec(x):
    return pd.to_datetime(x).dt.floor("ms").astype("datetime64[ms]").astype("int64") / 1e3


# {
#   "責務": {"load": "1日分のGMOとBinanceの約定を読み、取得したファイルは消す"},
#   "引数": {"sym": "銘柄", "d": "日付"},
#   "戻り値": "(GMOのt,price,side(+1/-1), Binanceのt,price,qty,売り手が板側のフラグ)。取れなければNone",
#   "副作用": "ダウンロードと削除"
# }
def load(sym, d):
    gp, bp = f"{WORK}/g_{sym}_{d}.csv.gz", f"{WORK}/b_{sym}_{d}.zip"
    if not fetch(
        f"https://api.coin.z.com/data/trades/{sym}{SUFFIX}/{d:%Y/%m}/{d:%Y%m%d}_{sym}{SUFFIX}.csv.gz",
        gp,
    ):
        return None
    if not fetch(
        f"https://data.binance.vision/data/spot/daily/aggTrades/{sym}USDT/{sym}USDT-aggTrades-{d}.zip",
        bp,
    ):
        return None
    g = pd.read_csv(gp)
    g["t"] = tsec(g["timestamp"])
    g = g.sort_values("t")
    b = pd.read_csv(
        io.BytesIO(zipfile.ZipFile(bp).read(f"{sym}USDT-aggTrades-{d}.csv")), header=None
    )
    if not str(b.iloc[0, 0]).isdigit():
        b = b.iloc[1:].astype(float)
    tt = b[5].astype(float)
    bt = np.where(tt > 1e14, tt / 1e6, tt / 1e3)
    o = np.argsort(bt, kind="stable")
    ismk = b[6].astype(str).str.lower().isin(["true", "1", "1.0"]).values
    os.remove(gp)
    os.remove(bp)
    return (
        g.t.values,
        g.price.values.astype(float),
        np.where(g.side.values == "BUY", 1, -1),
        bt[o],
        b[1].astype(float).values[o],
        b[2].astype(float).values[o],
        ismk[o],
    )


# {
#   "責務": {"extract": "1銘柄1日の合図ごとに、特徴と経路(Binanceの動き・GMOの買い/売りの最初の約定価格)を作る"},
#   "戻り値": "(特徴の行の一覧, 経路の配列3つ)。無ければ空"
# }
def extract(gt, gp, gs, bt, bpx, bq, bmk):
    t0 = int(max(gt.min(), bt.min())) + 1
    t1 = int(min(gt.max(), bt.max())) - 1
    n = t1 - t0
    if n < 3 * TRAIL:
        return [], None
    idx = (bt - t0).astype(int)
    ok = (idx >= 0) & (idx < n)
    s = np.full(n, np.nan)
    s[idx[ok]] = np.log(bpx[ok])
    bp = pd.Series(s).ffill().values
    # 秒ごとのBinanceの出来高・件数・買い手(taker買い=売り手が板側でない)の出来高
    vol = np.bincount(idx[ok], weights=bq[ok], minlength=n)
    cnt = np.bincount(idx[ok], minlength=n).astype(float)
    tbv = np.bincount(idx[ok], weights=bq[ok] * (~bmk[ok]), minlength=n)
    cv = lambda x, w: pd.Series(x).rolling(w, min_periods=w).sum().values
    pw = np.r_[np.full(W, np.nan), bp[W:] - bp[:-W]]
    sd = pd.Series(pw).rolling(TRAIL, min_periods=TRAIL).std().shift(1).values
    sig = np.where(np.abs(pw) > THR * sd, np.sign(pw), 0)
    sig[np.isnan(sd)] = 0
    v10, c10, tb10 = cv(vol, 10), cv(cnt, 10), cv(tbv, 10)
    vbase = pd.Series(v10).rolling(TRAIL, min_periods=600).mean().shift(10).values
    cbase = pd.Series(c10).rolling(TRAIL, min_periods=600).mean().shift(10).values
    buy = gs > 0
    tb, pb, ts_, ps_ = gt[buy], gp[buy], gt[~buy], gp[~buy]
    rows, bn_path, gb_path, gs_path = [], [], [], []
    last = -1e9
    ks = np.arange(K) * STEP
    for i in np.where(sig != 0)[0]:
        if i - last < GAP or i + 80 >= n:
            continue
        T = t0 + i  # 合図の秒
        d = int(sig[i])
        # Binanceの秒jは(j+1)秒に確定する。時刻tに分かっているのは秒floor(t)-1まで(t<1は未知なので0)
        bpath = (bp[i + np.maximum(np.floor(ks).astype(int) - 1, 0)] - bp[i]) * 1e4
        kb = np.searchsorted(tb, T + ks)
        okb = (kb < len(tb)) & (tb[np.minimum(kb, len(tb) - 1)] - (T + ks) <= 5)
        pbk = np.where(okb, pb[np.minimum(kb, len(pb) - 1)], np.nan)
        ksl = np.searchsorted(ts_, T + ks)
        oks = (ksl < len(ts_)) & (ts_[np.minimum(ksl, len(ts_) - 1)] - (T + ks) <= 5)
        psk = np.where(oks, ps_[np.minimum(ksl, len(ps_) - 1)], np.nan)
        # GMO側の直前の特徴(合図の秒T以前の約定だけ使う)
        a = np.searchsorted(gt, T, side="right")
        a30 = np.searchsorted(gt, T - 30)
        a10 = np.searchsorted(gt, T - 10)
        a60 = np.searchsorted(gt, T - 60)
        pr, sd_ = gp[a30:a], gs[a30:a]
        mid = pr.mean() if len(pr) else np.nan
        bm = pr[sd_ > 0].mean() if (sd_ > 0).any() else np.nan
        sm = pr[sd_ < 0].mean() if (sd_ < 0).any() else np.nan
        # 実効スプレッドの代理: 直近30秒の買い約定の平均と売り約定の平均の差(bp)
        esp = (bm - sm) / mid * 1e4 if len(pr) and not np.isnan(bm) and not np.isnan(sm) else np.nan
        rng = (pr.max() - pr.min()) / mid * 1e4 if len(pr) > 1 else np.nan
        gap = T - gt[a - 1] if a > 0 else np.nan
        gmo_last = gp[a - 1] if a > 0 else np.nan
        # 直前の最後の買い約定価格(=売り気配の代理)と売り約定価格(=買い気配の代理)
        ib = np.searchsorted(tb, T, side="right")
        isl = np.searchsorted(ts_, T, side="right")
        lb = pb[ib - 1] if ib > 0 else np.nan
        ls = ps_[isl - 1] if isl > 0 else np.nan
        gmo_prev = gp[max(np.searchsorted(gt, T - W, side="right") - 1, 0)]
        gmo_move = np.log(gmo_last / gmo_prev) * 1e4 if a > 0 else np.nan
        ref = np.log(gmo_last) if a > 0 else np.nan
        pbk = (np.log(pbk) - ref) * 1e4
        psk = (np.log(psk) - ref) * 1e4
        lb = (np.log(lb) - ref) * 1e4
        ls = (np.log(ls) - ref) * 1e4
        rows.append(
            {
                "ts": T,
                "dir": d,
                "z": abs(pw[i]) / sd[i],
                "pw_bp": pw[i] * 1e4,
                "sd_bp": sd[i] * 1e4,
                "vsurge": v10[i] / vbase[i] if vbase[i] > 0 else np.nan,
                "csurge": c10[i] / cbase[i] if cbase[i] > 0 else np.nan,
                "tbratio": tb10[i] / v10[i] if v10[i] > 0 else np.nan,
                "g_gap": gap,
                "g_n10": a - a10,
                "g_n60": a - a60,
                "g_esp": esp,
                "g_rng": rng,
                "g_move": gmo_move,
                "g_px": gmo_last,
                "g_lb": lb,
                "g_ls": ls,
            }
        )
        bn_path.append(bpath)
        gb_path.append(pbk.astype(np.float32))
        gs_path.append(psk.astype(np.float32))
        last = i
    if not rows:
        return [], None
    return rows, (
        np.array(bn_path, np.float32),
        np.array(gb_path, np.float32),
        np.array(gs_path, np.float32),
    )


d = dt.date.fromisoformat(START)
end = dt.date.fromisoformat(END)
while d <= end:
    for sym in SYMS:
        fn = f"{OUT}/{sym}_{d}.npz"
        if os.path.exists(fn):
            continue
        r = load(sym, d)
        if r is None:
            print(d, sym, "データなし", flush=True)
            continue
        rows, paths = extract(*r)
        if paths is None:
            print(d, sym, 0, flush=True)
            continue
        df = pd.DataFrame(rows)
        np.savez_compressed(
            fn,
            bn=paths[0],
            gb=paths[1],
            gs=paths[2],
            cols=np.array(df.columns),
            vals=df.values.astype(float),
        )
        print(d, sym, len(df), flush=True)
    d += dt.timedelta(days=1)
