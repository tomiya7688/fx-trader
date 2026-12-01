# ruff: noqa: E501
# {
#   "責務": {"inference_forecast": "予測の評価に使う統計手法の集まり。予測の優劣の検定(Diebold-Mariano、Giacomini-White)、効率性の検定(Mincer-Zarnowitz)、適切なスコア(Brier、対数損失、CRPS)、Murphy図、確率の較正(等温回帰、Platt、Beta)、情報係数と方向の検定を純粋関数で提供する"},
#   "補足": [
#     "出典: Diebold & Mariano 1995, Harvey-Leybourne-Newbold 1997(小標本補正), Giacomini & White 2006",
#     "出典: Mincer & Zarnowitz 1969, Gneiting & Raftery 2007(適切なスコア、CRPS), Ehm et al. 2016(Murphy図)",
#     "出典: Platt 1999, Zadrozny & Elkan 2002(等温回帰), Kull et al. 2017(Beta較正), Pesaran & Timmermann 1992",
#     "損失の差d = 損失1 - 損失2 の平均が負なら、予測1のほうが良いことを表します"
#   ]
# }
import math

import numpy as np
from scipy import optimize, stats


# {
#   "責務": {"_lrv": "Bartlett核の長期分散(遅れlagsまで)。DMやGWの内部で使う"},
#   "引数": {"x": "系列(T×q可)", "lags": "遅れの数"},
#   "戻り値": {"omega": "長期共分散(q×q、またはスカラー)"}
# }
def _lrv(x: np.ndarray, lags: int):
    one = x.ndim == 1
    x = x[:, None] if one else x
    t = x.shape[0]
    e = x - x.mean(0)
    v = e.T @ e / t
    for k in range(1, lags + 1):
        g = e[k:].T @ e[:-k] / t
        v = v + (1.0 - k / (lags + 1.0)) * (g + g.T)
    return float(v[0, 0]) if one else v


# {
#   "責務": {"diebold_mariano": "Diebold-Mariano検定。2つの予測の損失の平均が等しいかを、長期分散(h-1次の遅れ)で検定。Harvey-Leybourne-Newboldの小標本補正とt分布を使う"},
#   "引数": {"e1": "予測1の誤差", "e2": "予測2の誤差", "h": "予測の先の数(重なりで自己相関が出る遅れ数h-1)", "power": "損失のべき(2で二乗誤差、1で絶対誤差)", "loss_diff": "誤差でなく損失の差を直接渡す時の配列"},
#   "戻り値": {"result": "統計量dm、p値(両側)、平均の差。負は予測1が良い"}
# }
def diebold_mariano(e1=None, e2=None, h: int = 1, power: float = 2.0, loss_diff=None) -> dict:
    if loss_diff is None:
        d = np.abs(np.asarray(e1, float)) ** power - np.abs(np.asarray(e2, float)) ** power
    else:
        d = np.asarray(loss_diff, float)
    t = len(d)
    var = _lrv(d, h - 1) / t
    if var <= 0:
        return {"dm": 0.0, "p": 1.0, "mean_diff": float(d.mean())}
    dm = float(d.mean() / math.sqrt(var))
    adj = math.sqrt((t + 1 - 2 * h + h * (h - 1) / t) / t)
    dm *= adj
    return {"dm": dm, "p": float(2 * stats.t.sf(abs(dm), t - 1)), "mean_diff": float(d.mean())}


# {
#   "責務": {"mincer_zarnowitz": "Mincer-Zarnowitz回帰 y = a + b f。予測が不偏(a=0, b=1)かを、HAC標準誤差のWald検定で調べる"},
#   "引数": {"y": "実現値", "f": "予測値", "lags": "HACの遅れ数"},
#   "戻り値": {"result": "a、b、R2、Wald統計量、p値(χ2(2))"}
# }
def mincer_zarnowitz(y, f, lags: int = 0) -> dict:
    y, f = np.asarray(y, float), np.asarray(f, float)
    x = np.column_stack([np.ones_like(f), f])
    beta, *_ = np.linalg.lstsq(x, y, rcond=None)
    u = y - x @ beta
    t = len(y)
    xtx_inv = np.linalg.inv(x.T @ x / t)
    s = _lrv(x * u[:, None], lags)
    cov = xtx_inv @ s @ xtx_inv / t
    r = beta - np.array([0.0, 1.0])
    w = float(r @ np.linalg.solve(cov, r))
    r2 = 1.0 - float(u @ u) / float(((y - y.mean()) ** 2).sum())
    return {"a": float(beta[0]), "b": float(beta[1]), "r2": r2, "wald": w,
            "p": float(stats.chi2.sf(w, 2))}  # fmt: skip


# {
#   "責務": {"giacomini_white": "Giacomini-White(2006)の条件付き予測能力の検定。損失の差dが、道具変数(定数と前日のd等)で予測できないかをχ2で調べる"},
#   "引数": {"d": "損失の差(長さT)", "instruments": "T×qの道具変数(時刻t-1までの情報)。Noneで定数と前期のd", "h": "予測の先の数"},
#   "戻り値": {"result": "統計量、自由度、p値"}
# }
def giacomini_white(d, instruments=None, h: int = 1) -> dict:
    d = np.asarray(d, float)
    if instruments is None:
        h_t = np.column_stack([np.ones(len(d) - 1), d[:-1]])
        d = d[1:]
    else:
        h_t = np.asarray(instruments, float)
        h_t = h_t[:, None] if h_t.ndim == 1 else h_t
    z = h_t * d[:, None]
    t, q = z.shape
    zbar = z.mean(0)
    omega = np.atleast_2d(_lrv(z, h - 1))
    stat = float(t * zbar @ np.linalg.solve(omega, zbar))
    return {"stat": stat, "df": q, "p": float(stats.chi2.sf(stat, q))}


# {
#   "責務": {"brier_score": "Brier score(確率予測の二乗誤差の平均)"},
#   "引数": {"y": "0/1の結果", "p": "予測確率"},
#   "戻り値": {"score": "値(小さいほど良い)"}
# }
def brier_score(y, p) -> float:
    return float(np.mean((np.asarray(p, float) - np.asarray(y, float)) ** 2))


# {
#   "責務": {"log_loss": "対数損失(確率予測の負の対数尤度の平均)"},
#   "引数": {"y": "0/1の結果", "p": "予測確率", "eps": "0と1を避ける下駄"},
#   "戻り値": {"score": "値(小さいほど良い)"}
# }
def log_loss(y, p, eps: float = 1e-12) -> float:
    y = np.asarray(y, float)
    p = np.clip(np.asarray(p, float), eps, 1 - eps)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


# {
#   "責務": {"brier_decomposition": "BrierスコアのMurphy分解 = 信頼性(reliability) - 解像度(resolution) + 不確実性(uncertainty)"},
#   "引数": {"y": "0/1の結果", "p": "予測確率", "bins": "確率の区間の数"},
#   "戻り値": {"result": "reliability(小さいほど良い)、resolution(大きいほど良い)、uncertainty、brier(区間で丸めた分解の和)"}
# }
def brier_decomposition(y, p, bins: int = 10) -> dict:
    y, p = np.asarray(y, float), np.asarray(p, float)
    k = np.clip((p * bins).astype(int), 0, bins - 1)
    base = y.mean()
    rel = res = 0.0
    for b in range(bins):
        m = k == b
        if m.any():
            nk, pk, ok = m.sum(), p[m].mean(), y[m].mean()
            rel += nk * (pk - ok) ** 2
            res += nk * (ok - base) ** 2
    n = len(y)
    unc = base * (1 - base)
    return {"reliability": rel / n, "resolution": res / n, "uncertainty": unc,
            "brier": rel / n - res / n + unc}  # fmt: skip


# {
#   "責務": {"crps_gaussian": "正規分布の予測のCRPS(連続ランク確率スコア)の閉形式"},
#   "引数": {"y": "実現値", "mu": "予測の平均", "sigma": "予測の標準偏差"},
#   "戻り値": {"crps": "各点のCRPS(小さいほど良い)"}
# }
def crps_gaussian(y, mu, sigma):
    z = (np.asarray(y, float) - mu) / sigma
    return sigma * (
        z * (2 * stats.norm.cdf(z) - 1) + 2 * stats.norm.pdf(z) - 1 / math.sqrt(math.pi)
    )


# {
#   "責務": {"crps_ensemble": "標本(アンサンブル)の予測のCRPS。E|X-y| - 0.5 E|X-X'|"},
#   "引数": {"y": "実現値(スカラー)", "samples": "予測の標本"},
#   "戻り値": {"crps": "値"}
# }
def crps_ensemble(y: float, samples) -> float:
    s = np.sort(np.asarray(samples, float))
    n = len(s)
    term1 = np.mean(np.abs(s - y))
    # 全対の差の和を、順位つきの和で O(n log n) で出す
    w = (2 * np.arange(1, n + 1) - n - 1) * s
    term2 = w.sum() / (n * n)
    return float(term1 - term2)


# {
#   "責務": {"murphy_diagram": "Murphy図(Ehm et al. 2016)。平均の予測の基本スコア S_θ=|y-θ|·1{min(f,y)<θ≤max(f,y)} の平均を、しきいθごとに返す。2つの予測の曲線の上下で、全ての適切なスコアでの優劣が分かる"},
#   "引数": {"y": "実現値", "f": "予測値", "thetas": "しきいの配列"},
#   "戻り値": {"scores": "θごとの平均基本スコア(小さいほど良い)"}
# }
def murphy_diagram(y, f, thetas) -> np.ndarray:
    y, f = np.asarray(y, float), np.asarray(f, float)
    lo, hi = np.minimum(f, y), np.maximum(f, y)
    out = []
    for th in thetas:
        m = (lo < th) & (th <= hi)
        out.append(float(np.mean(np.abs(y - th) * m)))
    return np.array(out)


# {
#   "責務": {"isotonic_calibrate": "等温回帰(PAV法)で、スコアから確率への単調な写像を学習する(Zadrozny-Elkan)"},
#   "引数": {"score": "予測のスコア", "y": "0/1の結果"},
#   "戻り値": {"fn": "新しいスコアを較正済みの確率にする関数(区間ごとの階段、端は丸める)"}
# }
def isotonic_calibrate(score, y):
    s, y = np.asarray(score, float), np.asarray(y, float)
    order = np.argsort(s, kind="stable")
    xs, ys = s[order], y[order]
    # Pool Adjacent Violators: 区間の平均と重みを積み、逆転したら併合
    vals, wts, ends = [], [], []
    for i in range(len(ys)):
        vals.append(ys[i])
        wts.append(1.0)
        ends.append(xs[i])
        while len(vals) > 1 and vals[-2] > vals[-1]:
            w = wts[-2] + wts[-1]
            v = (vals[-2] * wts[-2] + vals[-1] * wts[-1]) / w
            e = ends[-1]
            vals[-2:], wts[-2:], ends[-2:] = [v], [w], [e]
    ends_a, vals_a = np.array(ends), np.array(vals)

    # {"責務": {"fn": "学習した較正の写像を新しい値に適用する"}}
    def fn(x):
        i = np.searchsorted(ends_a, np.asarray(x, float), side="left")
        return vals_a[np.clip(i, 0, len(vals_a) - 1)]

    return fn


# {
#   "責務": {"_fit_logistic": "特徴行列Xでの二値ロジスティック回帰(切片つき)を、準ニュートン法で当てはめる内部関数"},
#   "引数": {"x": "n×d", "y": "0/1"},
#   "戻り値": {"coef": "切片+係数(d+1)"}
# }
def _fit_logistic(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    xa = np.column_stack([np.ones(len(x)), x])

    # {"責務": {"nll": "最適化の目的関数(負の対数尤度)"}}
    def nll(w):
        z = xa @ w
        return float(np.sum(np.logaddexp(0, z) - y * z))

    # {"責務": {"grad": "最適化の勾配"}}
    def grad(w):
        return xa.T @ (1 / (1 + np.exp(-(xa @ w))) - y)

    res = optimize.minimize(nll, np.zeros(xa.shape[1]), jac=grad, method="BFGS")
    return res.x


# {
#   "責務": {"platt_scaling": "Platt scaling。確率 = sigmoid(a·score + b) を学習する(Platt 1999)"},
#   "引数": {"score": "予測のスコア(対数オッズなど)", "y": "0/1の結果"},
#   "戻り値": {"fn": "スコアを確率にする関数", "coef": "(b, a)"}
# }
def platt_scaling(score, y):
    w = _fit_logistic(np.asarray(score, float)[:, None], np.asarray(y, float))
    return (lambda s: 1 / (1 + np.exp(-(w[0] + w[1] * np.asarray(s, float))))), w


# {
#   "責務": {"beta_calibration": "Beta較正(Kull et al. 2017)。確率 = sigmoid(c + a·ln p - b·ln(1-p))。Plattより柔軟で、恒等写像を含む"},
#   "引数": {"p": "元の予測確率", "y": "0/1の結果"},
#   "戻り値": {"fn": "元の確率を較正する関数", "coef": "(c, a, b)"}
# }
def beta_calibration(p, y):
    # {"責務": {"feats": "確率を対数の特徴に直す"}}
    def feats(q):
        q = np.clip(np.asarray(q, float), 1e-6, 1 - 1e-6)
        return np.column_stack([np.log(q), -np.log1p(-q)])

    w = _fit_logistic(feats(p), np.asarray(y, float))
    return (lambda q: 1 / (1 + np.exp(-(w[0] + feats(q) @ w[1:])))), w


# {
#   "責務": {"expected_calibration_error": "ECE。確率の区間ごとの、予測平均と実際の率の差の、件数で重みづけした平均"},
#   "引数": {"y": "0/1", "p": "予測確率", "bins": "区間数"},
#   "戻り値": {"ece": "値(小さいほど良い)"}
# }
def expected_calibration_error(y, p, bins: int = 10) -> float:
    y, p = np.asarray(y, float), np.asarray(p, float)
    k = np.clip((p * bins).astype(int), 0, bins - 1)
    return float(sum(abs(p[k == b].mean() - y[k == b].mean()) * (k == b).mean()
                     for b in range(bins) if (k == b).any()))  # fmt: skip


# {
#   "責務": {"ic_test_fisher_z": "情報係数(予測と結果の相関)が0かをFisher zで検定し、信頼区間を返す。2つ目のICとの差の検定も可能"},
#   "引数": {"ic": "相関係数", "n": "標本数(独立とみなす数)", "ic2": "比べる相関(任意)", "n2": "その標本数"},
#   "戻り値": {"result": "z、p値(両側)、95%区間。ic2があれば差のz・p"}
# }
def ic_test_fisher_z(ic: float, n: int, ic2: float | None = None, n2: int | None = None) -> dict:
    z = math.atanh(ic)
    se = 1 / math.sqrt(n - 3)
    out = {"z": z / se, "p": float(2 * stats.norm.sf(abs(z / se))),
           "ci": (math.tanh(z - 1.96 * se), math.tanh(z + 1.96 * se))}  # fmt: skip
    if ic2 is not None:
        se2 = math.sqrt(1 / (n - 3) + 1 / (n2 - 3))
        dz = (z - math.atanh(ic2)) / se2
        out["diff_z"], out["diff_p"] = dz, float(2 * stats.norm.sf(abs(dz)))
    return out


# {
#   "責務": {"pesaran_timmermann": "Pesaran-Timmermann(1992)の方向の検定。予測の符号と実現の符号の一致が、独立な場合の一致率より多いか"},
#   "引数": {"y": "実現値", "f": "予測値"},
#   "戻り値": {"result": "一致率、独立の期待一致率、統計量(標準正規)、片側p値"}
# }
def pesaran_timmermann(y, f) -> dict:
    y, f = np.asarray(y, float), np.asarray(f, float)
    n = len(y)
    py, pf = (y > 0).mean(), (f > 0).mean()
    p_hat = float(np.mean((y > 0) == (f > 0)))
    p_star = py * pf + (1 - py) * (1 - pf)
    v_hat = p_star * (1 - p_star) / n
    v_star = (
        (2 * py - 1) ** 2 * pf * (1 - pf) / n
        + (2 * pf - 1) ** 2 * py * (1 - py) / n
        + 4 * py * pf * (1 - py) * (1 - pf) / n**2
    )
    denom = v_hat - v_star
    z = (p_hat - p_star) / math.sqrt(denom) if denom > 0 else 0.0
    return {"hit": p_hat, "expected": p_star, "z": z, "p": float(stats.norm.sf(z))}


# {
#   "責務": {"hit_rate_binom_test": "的中率が基準p0(既定0.5)を超えるかの二項検定(片側)と、Clopper-Pearsonの95%区間"},
#   "引数": {"hits": "的中数", "n": "試行数", "p0": "帰無の的中率"},
#   "戻り値": {"result": "的中率、片側p値、両側p値、区間"}
# }
def hit_rate_binom_test(hits: int, n: int, p0: float = 0.5) -> dict:
    r = stats.binomtest(hits, n, p0, alternative="greater")
    two = stats.binomtest(hits, n, p0)
    ci = r.proportion_ci(confidence_level=0.95, method="exact")
    return {"rate": hits / n, "p_greater": float(r.pvalue), "p_two": float(two.pvalue),
            "ci": (float(ci.low), float(ci.high))}  # fmt: skip
