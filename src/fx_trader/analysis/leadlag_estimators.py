# ruff: noqa: E501
# {
#   "責務": {"leadlag_estimators": "非同期な約定データの先行遅行と相関の推定。Hayashi-Yoshida(HY)共分散、遅れを動かした相関の曲線と最適な遅れ(Hoffmann-Rosenbaum-Yoshida型の対照関数)、時間ブロックのブートストラップ区間、Epps効果の曲線、累積応答を純粋関数で提供する"},
#   "補足": [
#     "出典: Hayashi & Yoshida 2005 (非同期な拡散過程の共分散。補間なしで不偏)、Hoffmann, Rosenbaum & Yoshida 2013 (先行遅行の推定と遅れの対照関数)、Epps 1979 (標本間隔が短いほど相関が下がる現象)",
#     "遅れθ>0は『Xが先で、YがθのあとにXと同じ動きをする』を表します。Yの時刻を-θずらして重なりを数えます",
#     "価格は対数価格を渡します。同じ時刻の約定は最後の価格に集約します(同時刻の複数約定でゼロ幅の区間ができるのを避ける)",
#     "ブロックごとの項を持つので、時間ブロックの再抽出(ブートストラップ)で遅れの区間が出せます"
#   ]
# }
import numpy as np


# {
#   "責務": {"dedupe_ticks": "時刻が同じ約定を、最後の価格に集約して時刻の昇順にそろえる"},
#   "引数": {"t": "時刻(秒、実数)", "p": "対数価格"},
#   "戻り値": {"series": "(時刻, 価格) 重複なし"}
# }
def dedupe_ticks(t, p) -> tuple[np.ndarray, np.ndarray]:
    t, p = np.asarray(t, float), np.asarray(p, float)
    o = np.argsort(t, kind="stable")
    t, p = t[o], p[o]
    last = np.r_[t[1:] != t[:-1], True]
    return t[last], p[last]


# {
#   "責務": {"_overlap_terms": "HY共分散の、外側の区間ごとの項(増分×重なる相手の増分の和)と、その区間の開始時刻を返す内部関数。短い系列を外側にする"},
#   "引数": {"ta": "外側の時刻", "pa": "外側の価格", "tb": "相手の時刻(遅れ分を引いた後)", "pb": "相手の価格"},
#   "戻り値": {"terms": "区間ごとの項", "starts": "区間の開始時刻"}
# }
def _overlap_terms(ta, pa, tb, pb) -> tuple[np.ndarray, np.ndarray]:
    da, db = np.diff(pa), np.diff(pb)
    cs = np.r_[0.0, np.cumsum(db)]
    lo = (
        np.searchsorted(tb, ta[:-1], side="right") - 1
    )  # 区間の終わりが開始より後の最初の相手の区間
    hi = np.searchsorted(tb, ta[1:], side="left") - 1  # 開始が終わりより前の最後の相手の区間
    lo = np.clip(lo, 0, len(db))
    hi = np.clip(hi, -1, len(db) - 1)
    ok = hi >= lo
    rng = np.where(ok, cs[np.clip(hi + 1, 0, len(db))] - cs[np.clip(lo, 0, len(db))], 0.0)
    return da * rng, ta[:-1]


# {
#   "責務": {"hy_covariance": "Hayashi-Yoshida共分散。重なる区間の増分の積の総和。補間も同期もしないので、Epps効果で下に偏らない"},
#   "引数": {"tx": "Xの時刻", "x": "Xの対数価格", "ty": "Yの時刻", "y": "Yの対数価格", "lag": "遅れθ(秒)。正でXが先行"},
#   "戻り値": {"cov": "共分散(区間の和)"}
# }
def hy_covariance(tx, x, ty, y, lag: float = 0.0) -> float:
    tx, x = dedupe_ticks(tx, x)
    ty, y = dedupe_ticks(ty, y)
    ty = ty - lag
    if len(tx) <= len(ty):
        terms, _ = _overlap_terms(tx, x, ty, y)
    else:
        terms, _ = _overlap_terms(ty, y, tx, x)
    return float(terms.sum())


# {
#   "責務": {"hy_correlation": "HY相関 = HY共分散 ÷ √(Xの実現分散 × Yの実現分散)。遅れθを指定できる"},
#   "引数": {"tx": "Xの時刻", "x": "Xの対数価格", "ty": "Yの時刻", "y": "Yの対数価格", "lag": "遅れθ(秒)"},
#   "戻り値": {"corr": "相関(-1から1の目安。有限標本で超えることがある)"}
# }
def hy_correlation(tx, x, ty, y, lag: float = 0.0) -> float:
    tx, x = dedupe_ticks(tx, x)
    ty, y = dedupe_ticks(ty, y)
    den = np.sqrt(np.sum(np.diff(x) ** 2) * np.sum(np.diff(y) ** 2))
    return hy_covariance(tx, x, ty, y, lag) / den if den > 0 else 0.0


# {
#   "責務": {"hy_lag_blocks": "遅れの格子ごと・時間ブロックごとの、HY共分散の項を返す。ブロックの和が全体の共分散になる(ブートストラップ用)"},
#   "引数": {"tx": "Xの時刻", "x": "Xの対数価格", "ty": "Yの時刻", "y": "Yの対数価格", "lags": "遅れの格子(秒)", "n_blocks": "時間ブロックの数"},
#   "戻り値": {"result": "cov(遅れ×ブロック)、rvx(ブロックごとのXの実現分散)、rvy(同Y)"}
# }
def hy_lag_blocks(tx, x, ty, y, lags, n_blocks: int = 12) -> dict:
    tx, x = dedupe_ticks(tx, x)
    ty, y = dedupe_ticks(ty, y)
    t0, t1 = max(tx[0], ty[0]), min(tx[-1], ty[-1])
    edges = np.linspace(t0, t1, n_blocks + 1)

    # {"責務": {"blk": "区間の開始時刻をブロック番号にする"}}
    def blk(starts):
        return np.clip(np.searchsorted(edges, starts, side="right") - 1, 0, n_blocks - 1)

    rvx = np.bincount(blk(tx[:-1]), np.diff(x) ** 2, n_blocks)
    rvy = np.bincount(blk(ty[:-1]), np.diff(y) ** 2, n_blocks)
    out = np.zeros((len(lags), n_blocks))
    x_outer = len(tx) <= len(ty)
    for i, lag in enumerate(lags):
        if x_outer:
            terms, st = _overlap_terms(tx, x, ty - lag, y)
        else:
            # Yが外側: Xの時刻を+θずらして同じ重なりを数える(Yの時刻-θと等価)。区間の開始はYの元の時刻に戻す
            terms, st = _overlap_terms(ty - lag, y, tx, x)
            st = st + lag
        out[i] = np.bincount(blk(st), terms, n_blocks)
    return {"cov": out, "rvx": rvx, "rvy": rvy, "edges": edges}


# {
#   "責務": {"default_lag_grid": "先行遅行の探索に使う遅れの格子(秒)。短い遅れは細かく、長い遅れは粗くする"},
#   "戻り値": {"lags": "秒の配列"}
# }
def default_lag_grid() -> np.ndarray:
    return np.unique(np.round(np.r_[np.arange(-3, -0.5, 0.5), np.arange(-0.5, 5.01, 0.1),
                                    np.arange(6, 30.1, 1.0), np.arange(35, 60.1, 5.0)], 3))  # fmt: skip


# {
#   "責務": {"estimate_lead_lag": "HY相関の曲線から、最適な遅れ(最大の相関)と強さを推定し、時間ブロックのブートストラップで遅れの区間を出す"},
#   "引数": {"tx": "先行候補Xの時刻", "x": "Xの対数価格", "ty": "追随候補Yの時刻", "y": "Yの対数価格", "lags": "遅れの格子(Noneで既定)", "n_blocks": "ブロック数", "n_boot": "再抽出回数", "seed": "乱数の種"},
#   "戻り値": {"result": "lags、corr(曲線)、cov、best_lag(放物線で補間)、best_corr、corr0(遅れ0)、lag_ci(95%)、corr_ci、cum_share(正の遅れの応答のうち、各遅れまでの累積割合)"}
# }
def estimate_lead_lag(
    tx, x, ty, y, lags=None, n_blocks: int = 12, n_boot: int = 300, seed: int = 0
) -> dict:
    lags = default_lag_grid() if lags is None else np.asarray(lags, float)
    b = hy_lag_blocks(tx, x, ty, y, lags, n_blocks)
    cov_b, rvx, rvy = b["cov"], b["rvx"], b["rvy"]

    # {"責務": {"curve": "ブロックの重みから相関の曲線を作る"}}
    def curve(w):
        den = np.sqrt(np.sum(rvx * w) * np.sum(rvy * w))
        return (cov_b * w).sum(1) / den if den > 0 else np.zeros(len(lags))

    # {"責務": {"peak": "曲線の最大と、放物線で補間した頂点を返す"}}
    def peak(c):
        i = int(np.argmax(c))
        if 0 < i < len(c) - 1 and lags[i - 1] != lags[i + 1]:
            # 3点の放物線で頂点を補間(格子が等間隔でなくても二次式で解く)
            a = np.polyfit(lags[i - 1 : i + 2], c[i - 1 : i + 2], 2)
            if a[0] < 0:
                v = -a[1] / (2 * a[0])
                if lags[i - 1] <= v <= lags[i + 1]:
                    return float(v), float(np.polyval(a, v))
        return float(lags[i]), float(c[i])

    base = curve(np.ones(n_blocks))
    lag_hat, corr_hat = peak(base)
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        w = np.bincount(rng.integers(0, n_blocks, n_blocks), minlength=n_blocks).astype(float)
        boots.append(peak(curve(w)))
    bl = np.array(boots)
    pos = lags >= 0
    cov_tot = cov_b.sum(1)
    cum = np.cumsum(np.where(pos, np.maximum(cov_tot, 0.0), 0.0))
    return {
        "lags": lags, "corr": base, "cov": cov_tot, "best_lag": lag_hat, "best_corr": corr_hat,
        "corr0": float(base[int(np.argmin(np.abs(lags)))]),
        "lag_ci": (float(np.quantile(bl[:, 0], 0.025)), float(np.quantile(bl[:, 0], 0.975))),
        "corr_ci": (float(np.quantile(bl[:, 1], 0.025)), float(np.quantile(bl[:, 1], 0.975))),
        "cum_share": cum / cum[-1] if cum[-1] > 0 else cum,
    }  # fmt: skip


# {
#   "責務": {"previous_tick_sample": "前の約定の価格を格子の時刻に持ち越した(previous-tick)価格を返す"},
#   "引数": {"t": "時刻", "p": "対数価格", "grid": "格子の時刻"},
#   "戻り値": {"p_grid": "格子の価格(最初の約定より前はNaN)"}
# }
def previous_tick_sample(t, p, grid) -> np.ndarray:
    t, p = dedupe_ticks(t, p)
    i = np.searchsorted(t, grid, side="right") - 1
    return np.where(i >= 0, p[np.clip(i, 0, len(p) - 1)], np.nan)


# {
#   "責務": {"epps_curve": "Epps効果の曲線。前の約定を持ち越して等間隔に直した収益率の相関を、標本間隔ごとに出し、HY相関と並べる。間隔が短いほど相関が下がれば、同期化の偏りがある"},
#   "引数": {"tx": "Xの時刻", "x": "Xの対数価格", "ty": "Yの時刻", "y": "Yの対数価格", "deltas": "標本間隔(秒)の一覧", "lag": "Yの時刻に足す遅れ(秒)の補正"},
#   "戻り値": {"result": "deltas、corr(各間隔の相関)、hy(HY相関)"}
# }
def epps_curve(tx, x, ty, y, deltas=(1, 2, 5, 10, 30, 60, 300), lag: float = 0.0) -> dict:
    t0 = max(np.min(tx), np.min(ty) - lag)
    t1 = min(np.max(tx), np.max(ty) - lag)
    cs = []
    for d in deltas:
        g = np.arange(t0, t1, d)
        rx = np.diff(previous_tick_sample(tx, x, g))
        ry = np.diff(previous_tick_sample(ty, y, g + lag))
        ok = np.isfinite(rx) & np.isfinite(ry)
        cs.append(float(np.corrcoef(rx[ok], ry[ok])[0, 1]) if ok.sum() > 10 else float("nan"))
    return {
        "deltas": np.asarray(deltas, float),
        "corr": np.array(cs),
        "hy": hy_correlation(tx, x, ty, y, lag),
    }
