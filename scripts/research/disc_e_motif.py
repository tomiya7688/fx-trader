# 探索(e): 似た形の後の動き。1時間足の直近w本の形(Zで正規化)の近傍を、過去(結果が分かっている分)だけから探し、近傍の先の動きを予想にする
# (1) stumpyの行列プロファイル(左近傍=過去の最近傍1本) (2) 四半期ごとに学習側の窓からkNN(k=30、ユークリッド)。DTWは計算量のため未実施
import numpy as np
import stumpy
from sklearn.neighbors import NearestNeighbors

from disc_load import ROOT, load_ds
from fx_trader.discovery.panel import BIN_MS, SYMBOLS, T0_MS, load_panel
from fx_trader.discovery.stats import record_trials
from fx_trader.discovery.validate import evaluate, quarter_id

ds = load_ds()
pan = load_panel(ROOT)
import pandas as pd

key = (12, 1)
y = ds.y[key]
H = 1  # 1時間足で1本先(=60分)
pos_by = {}
ntr = 0
# 銘柄ごとの1時間の終値(判断時点=毎時0分の5分足の終値)
for w in (12, 24, 72):
    pos_mp = np.zeros(len(y))
    pos_knn = np.zeros(len(y))
    for si, s in enumerate(SYMBOLS):
        c = pd.Series(pan["gmo_close"][si]).ffill().to_numpy()
        hr = np.log(c[11::12])  # 各時間の最後の5分足(index 11, 23, ...)
        # 判断時点i(5分足の番号。毎時の最終足の番号=12k+11 がdsのidxに対応)
        rows = np.flatnonzero((ds.sym == si) & (ds.idx % 12 == 11))
        if len(rows) == 0:
            rows = np.flatnonzero(ds.sym == si)
        hidx = ds.idx[rows] // 12
        ret = np.r_[np.diff(hr), 0.0]  # 1時間リターン
        # --- 行列プロファイル(左近傍)。hr全体に対し、窓w本の形
        mp = stumpy.stump(np.diff(hr[:]).astype(float), m=w, normalize=True)
        left = mp[:, 2].astype(int)
        dist = mp[:, 0].astype(float)
        # 窓の開始iの終わりは i+w-1(=リターン添字)。判断はその直後(リターンの添字 i+w-1 まで知る)。近傍の先の1本= left+w
        for r, h in zip(rows, hidx, strict=True):
            i = h - w  # この判断時点で終わる窓の開始(リターンの添字h-1が窓の最後)
            if i < 0 or i >= len(left):
                continue
            nb = left[i]
            if nb < 0 or nb + w + H > i + w - 1 - H:  # 近傍の結果が、今までに確定している分だけ
                continue
            nxt = ret[nb + w : nb + w + H].sum()
            pos_mp[r] = np.sign(nxt) if dist[i] < 0.9 * np.sqrt(2 * w) * 0.5 else 0.0
        # --- kNN: 四半期ごと
        rets = np.diff(hr)
        Wm = np.full((len(rets), w), np.nan)
        for k in range(w):
            Wm[w - 1 :, k] = rets[k : len(rets) - w + 1 + k] if len(rets) - w + 1 > 0 else np.nan
        # 窓(リターンの添字 j-w+1..j)。判断時点hはリターンの添字h-1が最新
        q = quarter_id(ds.ts_ms[rows])
        uq = np.unique(q)
        fwd = np.r_[rets[H:], np.zeros(H)]  # リターンj+1..j+Hの合計(Hが1なら次の1本)
        for qi in range(6, len(uq)):
            te = rows[q == uq[qi]]
            t0 = ds.ts_ms[te].min()
            tr_h = np.arange(w, len(rets) - H)
            ok = np.isfinite(Wm[tr_h]).all(1)
            # 学習窓: 窓の最後の時刻が四半期の開始の8時間前より前
            tt = T0_MS + (tr_h * 12 + 11) * BIN_MS
            ok &= tt < t0 - 8 * 3_600_000
            ok &= tt > T0_MS + 12 * 3_600_000
            if ok.sum() < 3000:
                continue
            Wt = Wm[tr_h][ok]
            Wt = (Wt - Wt.mean(1, keepdims=True)) / (Wt.std(1, keepdims=True) + 1e-9)
            ft = fwd[tr_h][ok]
            nn = NearestNeighbors(n_neighbors=30).fit(Wt)
            hq = ds.idx[te] // 12
            Wq = Wm[hq - 1] if (hq - 1 >= 0).all() else None
            if Wq is None:
                continue
            okq = np.isfinite(Wq).all(1)
            Wq = (Wq - Wq.mean(1, keepdims=True)) / (Wq.std(1, keepdims=True) + 1e-9)
            d, ix = nn.kneighbors(np.nan_to_num(Wq))
            sc = ft[ix].mean(1)
            thr = np.quantile(np.abs(sc), 0.8)
            pos_knn[te] = np.where(okq & (np.abs(sc) >= thr), np.sign(sc), 0.0)
    ntr += 2
    record_trials(
        "e_motif", 2, f"窓{w}: 行列プロファイル左近傍とkNN(k=30)。全銘柄まとめて1試行扱い×2"
    )
    print(f"窓{w}本 行列プロファイル(左近傍)", evaluate(ds, pos_mp, key).line())
    print(f"窓{w}本 kNN(k=30, 逐次, |予想|上位20%)", evaluate(ds, pos_knn, key).line(), flush=True)
