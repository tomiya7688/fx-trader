# ruff: noqa: E501
# {
#   "責務": {
#     "dynamic": "値動きから、過去の窓だけで資産の群(動的なグループ)を求める部品。ローリング相関の階層クラスタ、ベータ・変動・出来高の帯、先行/追随の役割、トレンド型/往復型、危険回避時の動きの帯"
#   },
#   "補足": [
#     "第t行の群は、第t行より前(t-window〜t-1)の行だけで決める(未来を使わない)。再計算は every 行ごと(日ごと・週ごと)、間は前の群を持ち越す",
#     "帯の境目は、過去に求めた推定値(全資産・過去の再計算分)の分位。件数が少ない間は、その時点の資産間の分位を使う",
#     "群の番号は 0=未確定、1以上=群。番号の意味は帯なら小さい順(1=低い、n=高い)。クラスタは番号が再計算ごとに入れ替わりうるので、同じ時点の『同じ群かどうか』にだけ意味がある",
#     "入力 R は (行, 資産) の対数収益。欠けはnan。返す labels は (行, 資産) のint配列"
#   ]
# }
from __future__ import annotations

import numpy as np

KINDS = ("cluster", "beta", "vol", "lead", "trend", "riskoff", "liquidity")


# {
#   "責務": {"_corr": "窓の相関行列(nanを含む列は対ごとの有効な行だけで計算)を返す"},
#   "引数": {"w": "窓の収益(行, 資産)", "min_obs": "最小の共通の行数"}, "戻り値": {"c": "(資産, 資産)の相関。足りない対はnan"}
# }
def _corr(w: np.ndarray, min_obs: int = 20) -> np.ndarray:
    n = w.shape[1]
    ok = np.isfinite(w)
    x = np.where(ok, w, 0.0)
    cnt = ok.T.astype(float) @ ok.astype(float)
    sx = x.T @ ok.astype(float)  # sx[i,j] = sum of x_i over rows where j ok
    sxx = (x**2).T @ ok.astype(float)
    sxy = x.T @ x
    with np.errstate(invalid="ignore", divide="ignore"):
        mi = sx / cnt
        mj = sx.T / cnt
        cov = sxy / cnt - mi * mj
        vi = sxx / cnt - mi**2
        vj = sxx.T / cnt - mj**2
        c = cov / np.sqrt(vi * vj)
    c[cnt < min_obs] = np.nan
    np.fill_diagonal(c, 1.0)
    return np.clip(c, -1.0, 1.0) if n else c


# {
#   "責務": {"cluster_partition": "相関から、平均連結の階層クラスタリングで、資産を群に分ける(距離 = sqrt((1-相関)/2))"},
#   "引数": {"c": "相関行列", "n_clusters": "群の数", "min_valid": "有効な相関が1つも無い資産は0(未確定)"},
#   "戻り値": {"lab": "(資産,)のint。1以上=群、0=未確定"}
# }
def cluster_partition(c: np.ndarray, n_clusters: int = 4) -> np.ndarray:
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import squareform

    n = len(c)
    good = np.isfinite(c).sum(1) >= max(3, n // 2)
    lab = np.zeros(n, dtype=np.int64)
    idx = np.nonzero(good)[0]
    if len(idx) < 3:
        return lab
    cc = np.nan_to_num(c[np.ix_(idx, idx)], nan=0.0)
    d = np.sqrt(np.clip((1 - cc) / 2, 0, None))
    np.fill_diagonal(d, 0.0)
    d = (d + d.T) / 2
    z = linkage(squareform(d, checks=False), method="average")
    f = fcluster(z, t=min(n_clusters, len(idx)), criterion="maxclust")
    # 群を、最小の資産番号の順に番号付け(再現性)
    order = {}
    for k in f:
        order.setdefault(k, len(order) + 1)
    lab[idx] = [order[k] for k in f]
    return lab


# {
#   "責務": {"hayashi_yoshida": "非同期の2つの価格系列の共分散(Hayashi-Yoshida推定)を返す。bの時刻を lag だけ遅らせると、aが先でbが遅れる向きの共分散になる"},
#   "引数": {"ta": "aの時刻(昇順)", "pa": "aの対数価格", "tb": "bの時刻", "pb": "bの対数価格", "lag": "bの時刻を後ろへずらす量(時刻と同じ単位)"},
#   "戻り値": {"cov": "重なる区間の増分の積の合計"}
# }
def hayashi_yoshida(ta, pa, tb, pb, lag: float = 0.0) -> float:
    ta, tb = np.asarray(ta, float), np.asarray(tb, float) + lag
    da, db = np.diff(np.asarray(pa, float)), np.diff(np.asarray(pb, float))
    i = j = 0
    s = 0.0
    na, nb = len(da), len(db)
    while i < na and j < nb:
        # 区間 (ta[i], ta[i+1]] と (tb[j], tb[j+1]] が重なるか
        if min(ta[i + 1], tb[j + 1]) > max(ta[i], tb[j]):
            s += da[i] * db[j]
        if ta[i + 1] < tb[j + 1]:
            i += 1
        else:
            j += 1
    return float(s)


# {
#   "責務": {"lead_scores": "先行の度合いを返す。各資産について、1行遅れの相関の非対称(自分が先に動き相手が遅れて動く相関 − その逆)の、他の資産への平均"},
#   "引数": {"w": "窓の収益(行, 資産)"}, "戻り値": {"score": "(資産,) 大きいほど先行(リーダー)、小さいほど追随"}
# }
def lead_scores(w: np.ndarray) -> np.ndarray:
    n = w.shape[1]
    a, b = w[:-1], w[1:]
    ok = np.isfinite(a).all(1) & np.isfinite(b).all(1)
    if ok.sum() < 20:
        return np.full(n, np.nan)
    a, b = a[ok], b[ok]
    a = (a - a.mean(0)) / (a.std(0) + 1e-12)
    b = (b - b.mean(0)) / (b.std(0) + 1e-12)
    c1 = a.T @ b / len(a)  # c1[i,j] = corr(r_i[t-1], r_j[t])
    asym = c1 - c1.T
    np.fill_diagonal(asym, 0.0)
    return asym.sum(1) / max(n - 1, 1)


# {
#   "責務": {"variance_ratio": "分散比 VR(q) = var(q日の合計) / (q × var(1日))。1超=トレンド型(順張り)、1未満=往復型(逆張り)"},
#   "引数": {"w": "窓の収益(行, 資産)", "q": "集計の長さ"}, "戻り値": {"vr": "(資産,)"}
# }
def variance_ratio(w: np.ndarray, q: int = 5) -> np.ndarray:
    out = np.full(w.shape[1], np.nan)
    for j in range(w.shape[1]):
        x = w[:, j]
        x = x[np.isfinite(x)]
        if len(x) < 4 * q:
            continue
        s = np.convolve(x, np.ones(q), mode="valid")
        out[j] = s.var() / (q * x.var() + 1e-18)
    return out


# {
#   "責務": {"hurst_agg": "集計分散法のハースト指数(分散が m^(2H-2) で減ることから推定)。0.5超=トレンド型、0.5未満=往復型"},
#   "引数": {"w": "窓の収益", "ms": "集計の長さの一覧"}, "戻り値": {"h": "(資産,)"}
# }
def hurst_agg(w: np.ndarray, ms=(1, 2, 4, 8)) -> np.ndarray:
    out = np.full(w.shape[1], np.nan)
    for j in range(w.shape[1]):
        x = w[:, j]
        x = x[np.isfinite(x)]
        if len(x) < 8 * max(ms):
            continue
        v = []
        for m in ms:
            k = len(x) // m
            v.append(x[: k * m].reshape(k, m).mean(1).var())
        slope = np.polyfit(np.log(ms), np.log(np.array(v) + 1e-18), 1)[0]
        out[j] = 1 + slope / 2
    return out


# {
#   "責務": {"_estimate": "窓から、種類ごとの資産ごとの推定値(帯にする元の値)を返す"},
#   "引数": {"kind": "beta/vol/lead/trend/riskoff/liquidity", "w": "窓の収益", "side": "窓の補助の系列(beta=市場の収益、riskoff=VIXの変化、liquidity=売買代金の窓(行,資産))", "q": "分散比の集計長"},
#   "戻り値": {"v": "(資産,)"}
# }
def _estimate(kind: str, w: np.ndarray, side=None, q: int = 5) -> np.ndarray:
    n = w.shape[1]
    if kind == "vol":
        return np.nanstd(w, axis=0)
    if kind == "lead":
        return lead_scores(w)
    if kind == "trend":
        return variance_ratio(w, q)
    if kind == "liquidity":
        return np.nanmean(np.log(np.where(side > 0, side, np.nan)), axis=0)
    # beta・riskoff: side との回帰の傾き
    out = np.full(n, np.nan)
    m = side
    for j in range(n):
        ok = np.isfinite(w[:, j]) & np.isfinite(m)
        if ok.sum() < 20:
            continue
        mm, xx = m[ok], w[ok, j]
        v = mm.var()
        if v > 0:
            out[j] = ((mm - mm.mean()) * (xx - xx.mean())).mean() / v
    return out


# {
#   "責務": {"_to_band": "推定値を、境目の分位で n_bands 個の帯(1=低い〜n=高い)にする"},
#   "引数": {"v": "推定値(資産,)", "hist": "過去の推定値の一覧(境目の元)", "n_bands": "帯の数"},
#   "戻り値": {"lab": "(資産,)のint(nanは0)"}
# }
def _to_band(v: np.ndarray, hist: np.ndarray, n_bands: int) -> np.ndarray:
    ok = np.isfinite(v)
    lab = np.zeros(len(v), dtype=np.int64)
    ref = hist[np.isfinite(hist)] if len(hist) >= 20 else v[ok]
    if ok.sum() == 0 or len(ref) < n_bands:
        return lab
    cuts = np.quantile(ref, np.linspace(0, 1, n_bands + 1)[1:-1])
    lab[ok] = np.searchsorted(cuts, v[ok], side="right") + 1
    return lab


# {
#   "責務": {"dynamic_labels": "動的な群を、行ごとに返す。第t行の群は第t行より前の窓だけで決め、every行ごとに再計算する"},
#   "引数": {
#     "kind": "cluster/beta/vol/lead/trend/riskoff/liquidity",
#     "R": "(行, 資産)の対数収益", "window": "窓の行数", "every": "再計算の間隔(行)", "n_bands": "帯の数(clusterでは群の数)",
#     "side": "kindごとの補助: beta=市場の収益(行,)、riskoff=VIXの変化(行,)、liquidity=売買代金(行,資産)", "q": "trendの集計長", "min_rows": "最初の群を出すまでの行数(省略は window)"
#   },
#   "戻り値": {"labels": "(行, 資産)のint。窓が足りない間は0"},
#   "エラー": "未知の kind、side が要るのに無い、は ValueError"
# }
def dynamic_labels(
    kind, R, window=120, every=5, n_bands=3, side=None, q=5, min_rows=None
) -> np.ndarray:
    if kind not in KINDS:
        raise ValueError(f"未知の動的な分類: {kind}")
    if kind in ("beta", "riskoff", "liquidity") and side is None:
        raise ValueError(f"{kind} には side が要ります")
    R = np.asarray(R, dtype=float)
    t_n, n = R.shape
    out = np.zeros((t_n, n), dtype=np.int8)
    hist: list[np.ndarray] = []
    cur = np.zeros(n, dtype=np.int64)
    start = min_rows or window
    for t in range(start, t_n):
        if (t - start) % every == 0:
            lo = max(0, t - window)
            w = R[lo:t]  # 第t行は含まない
            if kind == "cluster":
                cur = cluster_partition(_corr(w), n_clusters=n_bands)
            else:
                s = None if side is None else (side[lo:t])
                v = _estimate(kind, w, s, q)
                h = np.concatenate(hist) if hist else np.array([])
                cur = _to_band(v, h, n_bands)
                hist.append(v[np.isfinite(v)])
        out[t] = cur
    return out


# {
#   "責務": {"roles_from_lead": "先行の帯(1=追随、n=先行)を、役割の名前(follower/neutral/leader)にする対応を返す"},
#   "戻り値": {"names": "帯の番号→名前"}
# }
def lead_role_names(n_bands: int = 3) -> dict[int, str]:
    if n_bands == 3:
        return {0: "unknown", 1: "follower", 2: "neutral", 3: "leader"}
    return {0: "unknown", **{i: f"band{i}" for i in range(1, n_bands + 1)}}
