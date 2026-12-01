# ruff: noqa: E501
# {
#   "責務": {"cross_section": "暗号資産・株・商品の横断面。市場因子(平均か主成分1)と固有の動きへの分解、相対強弱の順位、横断面のモメンタム/反転の得点"},
#   "補足": ["市場因子の主成分は、各ブロックの先頭までの指数減衰の共分散だけから求める(未来を使わない)", "betaは直前までの指数移動の共分散から求め、1本ずらして使う"]
# }
import numpy as np

from fx_trader.relative.strength import rank_scores


# {
#   "責務": {"market_factor": "収益の横断面から市場因子の収益を作る"},
#   "引数": {"ret": "(T,N)収益(nan可)", "method": "mean(平均)かpc1(主成分1)", "half_life": "pc1の共分散の半減期(本数)", "block": "pc1の負荷を更新する間隔(本数)", "min_obs": "pc1を始めるまでの本数"},
#   "戻り値": {"f": "(T,)市場因子", "load": "(T,N)使った負荷(合計1)"}
# }
def market_factor(
    ret, method: str = "mean", half_life: float = 2000.0, block: int = 24, min_obs: int = 500
):
    ret = np.asarray(ret, dtype=float)
    t_len, n = ret.shape
    ok = ~np.isnan(ret)
    if method == "mean":
        load = ok / np.maximum(ok.sum(1, keepdims=True), 1)
        return np.nansum(ret * load, axis=1), load
    lam = 0.5 ** (1.0 / half_life)
    cov = np.zeros((n, n))
    wsum = 0.0
    load = np.zeros((t_len, n))
    cur = np.full(n, 1.0 / n)
    x = np.nan_to_num(ret)
    for t in range(t_len):
        if t % block == 0 and t >= min_obs and wsum > 0:
            c = cov / wsum
            vals, vecs = np.linalg.eigh(c)
            v = vecs[:, -1]
            if v.sum() < 0:
                v = -v
            v = np.clip(v, 0, None)
            cur = v / v.sum() if v.sum() > 0 else np.full(n, 1.0 / n)
        load[t] = cur  # 負荷は時刻tより前のデータだけで決まっている
        cov = lam * cov + np.outer(x[t], x[t])
        wsum = lam * wsum + 1.0
    lw = load * ok
    s = lw.sum(1, keepdims=True)
    lw = np.where(s > 0, lw / np.where(s > 0, s, 1), 0.0)
    return np.nansum(ret * lw, axis=1), lw


# {
#   "責務": {"ew_beta": "各資産の、市場因子への感応度を、直前までの指数移動で求める(1本ずらすので未来を使わない)"},
#   "引数": {"ret": "(T,N)", "f": "(T,)", "half_life": "半減期(本数)"},
#   "戻り値": {"beta": "(T,N)。時刻tの値は、t-1までのデータから"}
# }
def ew_beta(ret, f, half_life: float) -> np.ndarray:
    a = 1.0 - 0.5 ** (1.0 / half_life)
    ret = np.asarray(ret, dtype=float)
    t_len, n = ret.shape
    out = np.full((t_len, n), np.nan)
    mf = 0.0
    vf = 0.0
    mr = np.zeros(n)
    cr = np.zeros(n)
    started = False
    for t in range(t_len):
        out[t] = cr / vf if (started and vf > 1e-18) else np.nan
        r = np.nan_to_num(ret[t])
        if not started:
            mf, mr, started = f[t], r.copy(), True
            continue
        df = f[t] - mf
        dr = r - mr
        mf += a * df
        mr += a * dr
        vf = (1 - a) * (vf + a * df * df)
        cr = (1 - a) * (cr + a * dr * df)
    return out


# {
#   "責務": {"idiosyncratic": "収益を、市場因子で説明される部分と、固有の動き(残差)に分ける"},
#   "引数": {"ret": "(T,N)", "f": "(T,)", "beta": "(T,N)"},
#   "戻り値": {"idio": "(T,N)固有の収益"}
# }
def idiosyncratic(ret, f, beta) -> np.ndarray:
    return np.asarray(ret, dtype=float) - np.nan_to_num(beta, nan=1.0) * np.asarray(f)[:, None]


# {
#   "責務": {"window_sum": "収益を窓の本数ぶん足し合わせる(窓の終わりが時刻t。時刻tはt以前のみ)"},
#   "引数": {"x": "(T,N)", "w": "窓の本数"},
#   "戻り値": {"s": "(T,N)。最初のw-1本はnan"}
# }
def window_sum(x, w: int) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    c = np.cumsum(np.nan_to_num(x), axis=0)
    out = np.full(x.shape, np.nan)
    out[w:] = c[w:] - c[:-w]
    return out


# {
#   "責務": {"xs_scores": "横断面のモメンタム/反転の得点: 窓の固有の動きの順位を[-1,+1]にする。反転は符号を逆にする"},
#   "引数": {"idio": "(T,N)", "w": "窓の本数", "reversal": "Trueで反転(負けた資産が高得点)"},
#   "戻り値": {"score": "(T,N)"}
# }
def xs_scores(idio, w: int, reversal: bool = False) -> np.ndarray:
    sc = rank_scores(window_sum(idio, w))
    return -sc if reversal else sc
