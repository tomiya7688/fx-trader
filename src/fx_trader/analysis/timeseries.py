# ruff: noqa: E501
# {
#   "責務": {"timeseries": "時系列と構造の統計手法の集まり。長期記憶(Hurst/DFA)、分散比、自己相関、単位根・共和分、GARCH系、HAR-RV、Hawkes、HMM/Markov-switching、変化点(PELT/CUSUM/Bai-Perron)、Kalman、スペクトルとウェーブレット、主成分/ICA、Granger、転送エントロピー、相互情報量を提供する"},
#   "補足": [
#     "出典: Hurst 1951, Peng et al. 1994 (DFA), Lo & MacKinlay 1988 (分散比), Ljung & Box 1978",
#     "出典: Dickey-Fuller 1979, Kwiatkowski et al. 1992 (KPSS), Engle & Granger 1987, Johansen 1991 (statsmodels の実装を呼ぶ)",
#     "出典: Bollerslev 1986 (GARCH), Nelson 1991 (EGARCH), Corsi 2009 (HAR-RV), Hawkes 1971, Ogata 1981 (尤度)",
#     "出典: Rabiner 1989 (HMM), Hamilton 1989 (Markov-switching), Killick et al. 2012 (PELT), Ploberger & Kramer 1992 (OLS-CUSUM), Bai & Perron 1998",
#     "出典: Kalman 1960 (局所水準モデルは Durbin & Koopman 2012), Hyvarinen 1999 (FastICA), Granger 1969, Schreiber 2000 (転送エントロピー), Kraskov et al. 2004 (KSG)",
#     "statsmodels, arch, scikit-learn は関数の中で読み込みます(optional-dependencies の stats)"
#   ]
# }
import math

import numpy as np
from scipy import optimize, signal, special, stats
from scipy.spatial import cKDTree


# {
#   "責務": {"hurst_rs": "R/S解析によるHurst指数(0.5で無相関、超えると持続、下回ると反転)"},
#   "引数": {"x": "増分(収益率)の系列", "min_chunk": "最小の窓長"},
#   "戻り値": {"h": "Hurst指数。小標本では0.5より少し高く出る偏りがあります"}
# }
def hurst_rs(x, min_chunk: int = 8) -> float:
    x = np.asarray(x, float)
    n = len(x)
    sizes = np.unique(
        np.floor(np.logspace(math.log10(min_chunk), math.log10(n // 2), 15)).astype(int)
    )
    rs = []
    for s in sizes:
        k = n // s
        seg = x[: k * s].reshape(k, s)
        dev = np.cumsum(seg - seg.mean(1, keepdims=True), 1)
        r = dev.max(1) - dev.min(1)
        sd = seg.std(1, ddof=0)
        ok = sd > 0
        rs.append(np.mean(r[ok] / sd[ok]))
    return float(np.polyfit(np.log(sizes), np.log(rs), 1)[0])


# {
#   "責務": {"hurst_dfa": "DFA(トレンド除去ゆらぎ解析、Peng 1994)のスケーリング指数α。増分の系列に対し、無相関で0.5"},
#   "引数": {"x": "増分の系列", "order": "トレンド除去の多項式の次数", "scales": "窓長の配列(Noneで自動)"},
#   "戻り値": {"alpha": "ゆらぎの傾き"}
# }
def hurst_dfa(x, order: int = 1, scales=None) -> float:
    x = np.asarray(x, float)
    y = np.cumsum(x - x.mean())
    n = len(y)
    if scales is None:
        scales = np.unique(
            np.floor(np.logspace(math.log10(10), math.log10(n // 4), 16)).astype(int)
        )
    f = []
    for s in scales:
        k = n // s
        seg = y[: k * s].reshape(k, s)
        t = np.arange(s)
        v = np.vander(t, order + 1)
        coef = np.linalg.lstsq(v, seg.T, rcond=None)[0]
        res = seg.T - v @ coef
        f.append(math.sqrt(np.mean(res**2)))
    return float(np.polyfit(np.log(scales), np.log(f), 1)[0])


# {
#   "責務": {"variance_ratio": "Lo-MacKinlay(1988)の分散比検定。VR(q)=1が無相関。同分散のz値と、不均一分散に頑健なz*を返す"},
#   "引数": {"r": "1期間の対数収益率", "q": "集約の期間数"},
#   "戻り値": {"result": "vr、z、z_star、p(z*の両側)"}
# }
def variance_ratio(r, q: int) -> dict:
    r = np.asarray(r, float)
    t = len(r)
    mu = r.mean()
    s_a = float(np.sum((r - mu) ** 2) / (t - 1))
    cs = np.cumsum(np.r_[0.0, r])
    rq = cs[q:] - cs[:-q] - q * mu
    m = q * (t - q + 1) * (1 - q / t)
    s_c = float(np.sum(rq**2) / m)
    vr = s_c / s_a
    phi = 2 * (2 * q - 1) * (q - 1) / (3 * q)
    z = math.sqrt(t) * (vr - 1) / math.sqrt(phi)
    e2 = (r - mu) ** 2
    denom = float(e2.sum() ** 2)
    theta = 0.0
    for j in range(1, q):
        delta = t * float(np.sum(e2[j:] * e2[:-j])) / denom
        theta += (2 * (q - j) / q) ** 2 * delta
    zs = math.sqrt(t) * (vr - 1) / math.sqrt(theta)
    return {"vr": vr, "z": z, "z_star": zs, "p": float(2 * stats.norm.sf(abs(zs)))}


# {
#   "責務": {"ljung_box": "Ljung-Box検定。遅れlagsまでの自己相関がすべて0か"},
#   "引数": {"x": "系列", "lags": "遅れの数", "dof_adj": "モデルで推定した係数の数(自由度から引く)"},
#   "戻り値": {"result": "Q統計量、p値、各遅れの自己相関"}
# }
def ljung_box(x, lags: int = 10, dof_adj: int = 0) -> dict:
    x = np.asarray(x, float)
    n = len(x)
    e = x - x.mean()
    d = float(e @ e)
    rho = np.array([float(e[k:] @ e[:-k]) / d for k in range(1, lags + 1)])
    q = n * (n + 2) * float(np.sum(rho**2 / (n - np.arange(1, lags + 1))))
    return {"q": q, "p": float(stats.chi2.sf(q, lags - dof_adj)), "acf": rho}


# {
#   "責務": {"adf_test": "拡張Dickey-Fuller検定(statsmodels)。帰無は単位根"},
#   "引数": {"x": "系列", "regression": "c(定数)、ct(定数+傾き)、n(なし)", "autolag": "AIC等の遅れ選択", "maxlag": "遅れの上限(速さのため既定10)"},
#   "戻り値": {"result": "統計量、p値、使った遅れ、臨界値"}
# }
def adf_test(x, regression: str = "c", autolag: str = "AIC", maxlag: int = 10) -> dict:
    from statsmodels.tsa.stattools import adfuller

    r = adfuller(np.asarray(x, float), maxlag=maxlag, regression=regression, autolag=autolag)
    return {"stat": float(r[0]), "p": float(r[1]), "lags": int(r[2]), "crit": r[4]}


# {
#   "責務": {"kpss_test": "KPSS検定(statsmodels)。帰無は定常(ADFと逆)"},
#   "引数": {"x": "系列", "regression": "c(水準定常)かct(トレンド定常)"},
#   "戻り値": {"result": "統計量、p値(表の範囲で丸め)、遅れ"}
# }
def kpss_test(x, regression: str = "c") -> dict:
    import warnings

    from statsmodels.tsa.stattools import kpss

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        s, p, lags, _ = kpss(np.asarray(x, float), regression=regression, nlags="auto")
    return {"stat": float(s), "p": float(p), "lags": int(lags)}


# {
#   "責務": {"engle_granger": "Engle-Granger共和分検定(statsmodels.coint)と、回帰の傾き(ヘッジ比)・残差の半減期"},
#   "引数": {"y": "従属の価格(対数)", "x": "説明の価格(対数)"},
#   "戻り値": {"result": "統計量、p値、ヘッジ比beta、残差のAR(1)から出した半減期"}
# }
def engle_granger(y, x) -> dict:
    from statsmodels.tsa.stattools import coint

    y, x = np.asarray(y, float), np.asarray(x, float)
    stat, p, _ = coint(y, x, trend="c", maxlag=10, autolag="aic")
    a = np.column_stack([np.ones_like(x), x])
    coef = np.linalg.lstsq(a, y, rcond=None)[0]
    res = y - a @ coef
    phi = float(res[1:] @ res[:-1] / (res[:-1] @ res[:-1]))
    half = -math.log(2) / math.log(phi) if 0 < phi < 1 else float("inf")
    return {"stat": float(stat), "p": float(p), "beta": float(coef[1]), "half_life": half}


# {
#   "責務": {"johansen_trace": "Johansen共和分のトレース検定(statsmodels)。共和分の階数ごとに統計量と95%臨界値を返す"},
#   "引数": {"data": "T×kの価格(対数)", "det_order": "-1なし、0定数、1トレンド", "k_ar_diff": "差分の遅れ数"},
#   "戻り値": {"result": "trace統計量、95%臨界値、階数(95%で棄却できた数)"}
# }
def johansen_trace(data, det_order: int = 0, k_ar_diff: int = 1) -> dict:
    from statsmodels.tsa.vector_ar.vecm import coint_johansen

    r = coint_johansen(np.asarray(data, float), det_order, k_ar_diff)
    trace, crit = r.lr1, r.cvt[:, 1]
    rank = 0
    for t, c in zip(trace, crit, strict=True):
        if t > c:
            rank += 1
        else:
            break
    return {"trace": trace, "crit95": crit, "rank": rank, "eigenvectors": r.evec}


# {
#   "責務": {"garch_fit": "GARCH/EGARCH/GJR-GARCH(arch)を最尤で当てはめ、条件付き変動と持続性を返す"},
#   "引数": {"r": "収益率(%や、bpなど数十程度の単位が収束しやすい)", "kind": "GARCH、EGARCH、GJR", "dist": "normal、t"},
#   "戻り値": {"result": "params、loglik、aic、bic、cond_vol、persistence(GARCHはα+β)"}
# }
def garch_fit(r, kind: str = "GARCH", dist: str = "t") -> dict:
    from arch import arch_model

    kw = {"GARCH": {}, "EGARCH": {"o": 0}, "GJR": {"o": 1}}[kind]
    vol = "EGARCH" if kind == "EGARCH" else "GARCH"
    am = arch_model(np.asarray(r, float), mean="Constant", vol=vol, p=1, q=1, dist=dist, **kw)
    res = am.fit(disp="off")
    p = res.params
    if kind == "GARCH":
        pers = float(p["alpha[1]"] + p["beta[1]"])
    elif kind == "GJR":
        pers = float(p["alpha[1]"] + 0.5 * p["gamma[1]"] + p["beta[1]"])
    else:
        pers = float(p["beta[1]"])
    return {"params": dict(p), "loglik": float(res.loglikelihood), "aic": float(res.aic),
            "bic": float(res.bic), "cond_vol": np.asarray(res.conditional_volatility),
            "persistence": pers}  # fmt: skip


# {
#   "責務": {"har_rv": "HAR-RV(Corsi 2009)。翌日のRVを、日・週(5日)・月(22日)の平均RVで回帰し、Newey-Westのt値を返す"},
#   "引数": {"rv": "日ごとの実現分散(または実現変動)"},
#   "戻り値": {"result": "係数(const, d, w, m)、NWのt値、R2、1日先の予測"}
# }
def har_rv(rv) -> dict:
    rv = np.asarray(rv, float)
    cs = np.cumsum(np.r_[0.0, rv])
    n = len(rv)
    idx = np.arange(21, n - 1)
    d = rv[idx]
    w = (cs[idx + 1] - cs[idx - 4]) / 5
    m = (cs[idx + 1] - cs[idx - 21]) / 22
    y = rv[idx + 1]
    x = np.column_stack([np.ones(len(idx)), d, w, m])
    beta = np.linalg.lstsq(x, y, rcond=None)[0]
    u = y - x @ beta
    t = len(y)
    bread = np.linalg.inv(x.T @ x / t)
    g = x * u[:, None]
    s = g.T @ g / t
    lags = 5
    for k in range(1, lags + 1):
        gk = g[k:].T @ g[:-k] / t
        s += (1 - k / (lags + 1)) * (gk + gk.T)
    se = np.sqrt(np.diag(bread @ s @ bread / t))
    r2 = 1 - float(u @ u) / float(((y - y.mean()) ** 2).sum())
    last = np.array([1.0, rv[-1], rv[-5:].mean(), rv[-22:].mean()])
    return {"coef": beta, "t": beta / se, "r2": r2, "forecast": float(last @ beta)}


# {
#   "責務": {"hawkes_loglik": "指数核の1変量Hawkes過程の対数尤度(Ogata 1981の再帰、O(n))。強度 λ(t)=μ+αβΣexp(-β(t-ti))"},
#   "引数": {"times": "昇順の事象時刻", "mu": "背景強度", "alpha": "分岐比(0から1)", "beta": "減衰率", "t_end": "観測の終わり"},
#   "戻り値": {"ll": "対数尤度"}
# }
def hawkes_loglik(times, mu: float, alpha: float, beta: float, t_end: float) -> float:
    t = np.asarray(times, float)
    dt = np.diff(t)
    a = np.zeros(len(t))
    for i in range(1, len(t)):
        a[i] = math.exp(-beta * dt[i - 1]) * (1.0 + a[i - 1])
    lam = mu + alpha * beta * a
    comp = mu * t_end + alpha * np.sum(1.0 - np.exp(-beta * (t_end - t)))
    return float(np.sum(np.log(lam)) - comp)


# {
#   "責務": {"hawkes_fit": "指数核の1変量Hawkes過程を最尤で当てはめる"},
#   "引数": {"times": "昇順の事象時刻", "t_end": "観測の終わり(Noneで最後の事象)"},
#   "戻り値": {"result": "mu、alpha(分岐比)、beta、loglik、半減期ln2/beta"}
# }
def hawkes_fit(times, t_end: float | None = None) -> dict:
    t = np.asarray(times, float)
    t = t - t[0]
    end = float(t[-1]) if t_end is None else float(t_end - times[0])
    rate = len(t) / end

    # {"責務": {"nll": "最適化の目的関数(負の対数尤度)"}}
    def nll(p):
        mu, al, be = math.exp(p[0]), 1 / (1 + math.exp(-p[1])), math.exp(p[2])
        return -hawkes_loglik(t, mu, al, be, end)

    best = None
    for b0 in (0.5 * rate, 2.0 * rate, 10.0 * rate):
        x0 = [math.log(rate * 0.5), 0.0, math.log(b0)]
        r = optimize.minimize(
            nll, x0, method="Nelder-Mead", options={"xatol": 1e-6, "fatol": 1e-8, "maxiter": 2000}
        )
        if best is None or r.fun < best.fun:
            best = r
    mu, al, be = math.exp(best.x[0]), 1 / (1 + math.exp(-best.x[1])), math.exp(best.x[2])
    return {"mu": mu, "alpha": al, "beta": be, "loglik": -float(best.fun),
            "half_life": math.log(2) / be}  # fmt: skip


# {
#   "責務": {"gaussian_hmm": "1次元の正規分布のHMMを、Baum-Welch(EM)で当てはめる(複数の初期値)。状態は分散の小さい順に並べる"},
#   "引数": {"x": "観測の系列", "k": "状態の数", "n_init": "初期値の数", "n_iter": "EMの最大回数", "seed": "乱数の種"},
#   "戻り値": {"result": "means、vars、trans(遷移行列)、start、loglik、bic、smoothed(各時刻の状態確率T×k)、viterbi(最尤の状態列)"}
# }
def gaussian_hmm(x, k: int = 2, n_init: int = 5, n_iter: int = 200, seed: int = 0) -> dict:
    x = np.asarray(x, float)
    n = len(x)
    rng = np.random.default_rng(seed)
    best = None
    for _init in range(n_init):
        # 初期値: 分位で分けた平均と分散に少し揺らぎを足す
        qs = np.quantile(x, np.linspace(0.1, 0.9, k))
        mu = qs + rng.normal(0, x.std() * 0.1, k)
        var = np.full(k, x.var()) * rng.uniform(0.3, 1.5, k)
        a = np.full((k, k), 0.1 / max(k - 1, 1)) + np.eye(k) * (0.9 - 0.1 / max(k - 1, 1))
        pi = np.full(k, 1.0 / k)
        prev = -np.inf
        for _ in range(n_iter):
            logb = -0.5 * (np.log(2 * np.pi * var) + (x[:, None] - mu) ** 2 / var)
            m = logb.max(1, keepdims=True)
            b = np.exp(logb - m)
            alpha = np.zeros((n, k))
            c = np.zeros(n)
            alpha[0] = pi * b[0]
            c[0] = alpha[0].sum()
            alpha[0] /= c[0]
            for t in range(1, n):
                alpha[t] = (alpha[t - 1] @ a) * b[t]
                c[t] = alpha[t].sum()
                alpha[t] /= c[t]
            ll = float(np.sum(np.log(c)) + m.sum())
            beta = np.ones((n, k))
            for t in range(n - 2, -1, -1):
                beta[t] = (a @ (b[t + 1] * beta[t + 1])) / c[t + 1]
            gamma = alpha * beta
            gamma /= gamma.sum(1, keepdims=True)
            xi = (
                alpha[:-1, :, None] * a[None] * (b[1:] * beta[1:])[:, None, :] / c[1:, None, None]
            ).sum(0)
            pi = gamma[0]
            a = xi / xi.sum(1, keepdims=True)
            w = gamma.sum(0)
            mu = (gamma * x[:, None]).sum(0) / w
            var = np.maximum(
                (gamma * (x[:, None] - mu) ** 2).sum(0) / w, 1e-12 * max(x.var(), 1e-300)
            )
            if abs(ll - prev) < 1e-7 * max(1.0, abs(ll)):
                break
            prev = ll
        if best is None or ll > best["loglik"]:
            best = {
                "means": mu,
                "vars": var,
                "trans": a,
                "start": pi,
                "loglik": ll,
                "smoothed": gamma,
            }
    order = np.argsort(best["vars"])
    for key in ("means", "vars", "start"):
        best[key] = best[key][order]
    best["trans"] = best["trans"][np.ix_(order, order)]
    best["smoothed"] = best["smoothed"][:, order]
    npar = k * k - 1 + 2 * k
    best["bic"] = float(-2 * best["loglik"] + npar * math.log(n))
    # Viterbi
    logb = -0.5 * (
        np.log(2 * np.pi * best["vars"]) + (x[:, None] - best["means"]) ** 2 / best["vars"]
    )
    la = np.log(np.maximum(best["trans"], 1e-300))
    dp = np.log(np.maximum(best["start"], 1e-300)) + logb[0]
    back = np.zeros((n, k), dtype=int)
    for t in range(1, n):
        cand = dp[:, None] + la
        back[t] = cand.argmax(0)
        dp = cand.max(0) + logb[t]
    path = np.zeros(n, dtype=int)
    path[-1] = dp.argmax()
    for t in range(n - 1, 0, -1):
        path[t - 1] = back[t, path[t]]
    best["viterbi"] = path
    return best


# {
#   "責務": {"markov_switching": "Hamilton(1989)のMarkov-switching回帰(statsmodels)。平均と分散が状態で切り替わる"},
#   "引数": {"x": "系列", "k": "状態の数"},
#   "戻り値": {"result": "smoothed(状態確率)、params、loglik、bic、expected_duration(各状態の平均滞在期間)"}
# }
def markov_switching(x, k: int = 2) -> dict:
    from statsmodels.tsa.regime_switching.markov_regression import MarkovRegression

    res = MarkovRegression(np.asarray(x, float), k_regimes=k, switching_variance=True).fit(
        disp=False
    )
    return {"smoothed": np.asarray(res.smoothed_marginal_probabilities), "params": np.asarray(res.params),
            "loglik": float(res.llf), "bic": float(res.bic),
            "expected_duration": np.asarray(res.expected_durations)}  # fmt: skip


# {
#   "責務": {"pelt": "PELT(Killick 2012)による変化点検出。平均が変わる点を、L2費用とペナルティで厳密に求める"},
#   "引数": {"x": "系列", "penalty": "変化点1つの罰(Noneで 2·σ²·ln n、σは差分のMADから)", "min_size": "区間の最小長"},
#   "戻り値": {"cps": "変化点の位置(区間の終わりの添字。系列の最後を含まない昇順)"}
# }
def pelt(x, penalty: float | None = None, min_size: int = 2) -> list[int]:
    x = np.asarray(x, float)
    n = len(x)
    if penalty is None:
        sig = np.median(np.abs(np.diff(x))) / 0.6745 / math.sqrt(2)
        penalty = 2.0 * sig**2 * math.log(n)
    c1, c2 = np.r_[0.0, np.cumsum(x)], np.r_[0.0, np.cumsum(x**2)]

    # {"責務": {"cost": "区間の二乗誤差(累積和から出す)"}}
    def cost(a, b):
        return c2[b] - c2[a] - (c1[b] - c1[a]) ** 2 / (b - a)

    f = np.full(n + 1, np.inf)
    f[0] = -penalty
    last = np.zeros(n + 1, dtype=int)
    cand = [0]
    for t in range(min_size, n + 1):
        s_new = t - min_size
        if s_new > 0 and s_new not in cand:
            cand.append(s_new)
        ss = np.array(cand)
        vals = f[ss] + np.array([cost(int(s), t) for s in ss]) + penalty
        j = int(vals.argmin())
        f[t], last[t] = vals[j], ss[j]
        # 枝刈り: f(s)+C(s,t) が f(t) を超える候補は、今後も最適にならない
        cand = [int(s) for s, v in zip(ss, vals - penalty, strict=True) if v <= f[t]]
    cps = []
    t = n
    while t > 0:
        s = int(last[t])
        if s > 0:
            cps.append(s)
        t = s
    return sorted(cps)


# {
#   "責務": {"ols_cusum": "OLS-CUSUM検定(Ploberger-Kramer 1992)。平均の構造変化の有無を、残差の累積和の最大で検定する"},
#   "引数": {"x": "系列"},
#   "戻り値": {"result": "統計量(sup|W|)、p値(Kolmogorov分布)、最大の位置"}
# }
def ols_cusum(x) -> dict:
    x = np.asarray(x, float)
    n = len(x)
    e = x - x.mean()
    sd = math.sqrt(float(e @ e) / (n - 1))
    w = np.cumsum(e) / (sd * math.sqrt(n))
    stat = float(np.abs(w).max())
    p = float(special.kolmogorov(stat))
    return {"stat": stat, "p": p, "argmax": int(np.abs(w).argmax())}


# {
#   "責務": {"bai_perron_mean": "Bai-Perron(1998)型の平均の複数の構造変化。動的計画で最大m個の最適な分割を求め、BICで個数を選ぶ"},
#   "引数": {"x": "系列", "max_breaks": "最大の変化点数", "min_size": "区間の最小長"},
#   "戻り値": {"result": "n_breaks(BIC最小)、breaks(位置の昇順)、bic(個数ごと)、ssr"}
# }
def bai_perron_mean(x, max_breaks: int = 5, min_size: int = 30) -> dict:
    x = np.asarray(x, float)
    n = len(x)
    c1, c2 = np.r_[0.0, np.cumsum(x)], np.r_[0.0, np.cumsum(x**2)]
    a = np.arange(n + 1)
    # cost[a,b]: 区間[a,b)の二乗誤差。長さがmin_size未満は無限大
    cost = (c2[None, :] - c2[:, None]) - (c1[None, :] - c1[:, None]) ** 2 / np.maximum(
        a[None, :] - a[:, None], 1
    )
    cost = np.where(a[None, :] - a[:, None] >= min_size, cost, np.inf)
    best = [cost[0]]  # 分割数0: [0,b)
    arg = [None]
    for _m in range(1, max_breaks + 1):
        prev = best[-1]
        cand = prev[:, None] + cost  # prev[a]+cost[a,b]
        best.append(cand.min(0))
        arg.append(cand.argmin(0))
    ssr = np.array([b[n] for b in best])
    bic = n * np.log(np.maximum(ssr, 1e-300) / n) + (np.arange(max_breaks + 1) * 2 + 1) * math.log(
        n
    )
    m = int(np.nanargmin(np.where(np.isfinite(ssr), bic, np.nan)))
    cps, t = [], n
    for j in range(m, 0, -1):
        t = int(arg[j][t])
        cps.append(t)
    return {"n_breaks": m, "breaks": sorted(cps), "bic": bic, "ssr": ssr}


# {
#   "責務": {"kalman_local_level": "局所水準モデル(ランダムウォーク+雑音)のKalmanフィルタ。2つの分散を最尤で推定し、フィルタ後の水準を返す(Durbin-Koopman)"},
#   "引数": {"y": "観測の系列"},
#   "戻り値": {"result": "level(フィルタ後の水準)、sigma_obs2、sigma_level2、q(信号雑音比)、loglik"}
# }
def kalman_local_level(y) -> dict:
    y = np.asarray(y, float)
    v0 = float(np.var(np.diff(y)))

    # {"責務": {"run": "フィルタを走らせて対数尤度と水準を返す"}}
    def run(s_e, s_h):
        a, p = y[0], 1e7 * max(v0, 1e-12)
        ll, lev = 0.0, np.empty(len(y))
        for t, yt in enumerate(y):
            f = p + s_e
            if t > 0:
                ll += -0.5 * (math.log(2 * math.pi * f) + (yt - a) ** 2 / f)
            k = p / f
            a = a + k * (yt - a)
            p = p * (1 - k)
            lev[t] = a
            p = p + s_h
        return ll, lev

    # {"責務": {"nll": "最適化の目的関数(負の対数尤度)"}}
    def nll(p):
        return -run(math.exp(p[0]), math.exp(p[1]))[0]

    r = optimize.minimize(
        nll, [math.log(v0 / 2 + 1e-12), math.log(v0 / 4 + 1e-12)], method="Nelder-Mead"
    )
    se, sh = math.exp(r.x[0]), math.exp(r.x[1])
    ll, lev = run(se, sh)
    return {"level": lev, "sigma_obs2": se, "sigma_level2": sh, "q": sh / se, "loglik": ll}


# {
#   "責務": {"periodogram_peak": "ピリオドグラム(scipy.signal)の最大成分と、Fisherのg検定のp値(周期性の有無)"},
#   "引数": {"x": "系列", "fs": "標本化周波数"},
#   "戻り値": {"result": "peak_freq、peak_period、g、p(Fisher g の近似p値)"}
# }
def periodogram_peak(x, fs: float = 1.0) -> dict:
    x = np.asarray(x, float)
    f, pxx = signal.periodogram(x - x.mean(), fs=fs, window="boxcar")
    f, pxx = f[1:], pxx[1:]
    if len(pxx) and pxx[-1] and len(x) % 2 == 0:
        f, pxx = f[:-1], pxx[:-1]
    m = len(pxx)
    g = float(pxx.max() / pxx.sum())
    # Fisherのg: P(G>g)=Σ(-1)^(j-1) C(m,j)(1-jg)^(m-1)
    p = 0.0
    for j in range(1, int(1 / g) + 1):
        p += (-1) ** (j - 1) * math.comb(m, j) * (1 - j * g) ** (m - 1)
    return {"peak_freq": float(f[pxx.argmax()]), "peak_period": float(1 / f[pxx.argmax()]),
            "g": g, "p": float(min(max(p, 0.0), 1.0))}  # fmt: skip


# {
#   "責務": {"haar_wavelet_variance": "Haarウェーブレット(離散)で、スケールごとの分散の寄与を返す。ホワイトノイズなら全スケールの分散が等しい"},
#   "引数": {"x": "系列(長さは2のべきに切り詰める)", "levels": "レベルの数"},
#   "戻り値": {"result": "scale(2^j)、variance(各レベルの詳細係数の分散。1/2^j補正前の平均二乗)、share(寄与の割合)"}
# }
def haar_wavelet_variance(x, levels: int = 8) -> dict:
    x = np.asarray(x, float)
    n = 1 << int(math.log2(len(x)))
    a = x[:n] - x[:n].mean()
    var, scale = [], []
    for j in range(1, levels + 1):
        if len(a) < 4:
            break
        d = (a[0::2] - a[1::2]) / math.sqrt(2)
        a = (a[0::2] + a[1::2]) / math.sqrt(2)
        # 単位幅あたりに直す: 係数の二乗平均を 2^j で割ってスケール不変にする
        var.append(float(np.mean(d**2)))
        scale.append(2**j)
    v = np.array(var)
    return {"scale": np.array(scale), "variance": v, "share": v / v.sum()}


# {
#   "責務": {"pca_analysis": "主成分分析。標準化した収益率の固有値・寄与率・第1〜k成分の負荷量を返す"},
#   "引数": {"r": "T×Nの収益率", "standardize": "標準化するか(相関行列で分析)"},
#   "戻り値": {"result": "eigenvalues、explained(寄与率)、loadings(N×N、列が成分)、scores(T×N)"}
# }
def pca_analysis(r, standardize: bool = True) -> dict:
    r = np.asarray(r, float)
    z = r - r.mean(0)
    if standardize:
        z = z / z.std(0, ddof=1)
    cov = np.cov(z, rowvar=False)
    w, v = np.linalg.eigh(cov)
    o = np.argsort(w)[::-1]
    w, v = w[o], v[:, o]
    # 符号を、第1成分が正の和になるようにそろえる
    v = v * np.where(v.sum(0) < 0, -1.0, 1.0)
    return {"eigenvalues": w, "explained": w / w.sum(), "loadings": v, "scores": z @ v}


# {
#   "責務": {"currency_strength": "通貨ペアの収益率から、通貨ごとの強弱を最小二乗で分解する。r(BASE/QUOTE)=s_BASE-s_QUOTE、強弱の合計は0に固定"},
#   "引数": {"r": "T×Pのペア収益率", "pairs": "(基軸, 決済)の一覧", "currencies": "通貨名の一覧"},
#   "戻り値": {"result": "strength(T×通貨の強弱の時系列)、fit_r2(分解の説明率)"}
# }
def currency_strength(r, pairs, currencies) -> dict:
    r = np.asarray(r, float)
    c = len(currencies)
    a = np.zeros((len(pairs), c))
    for i, (b, q) in enumerate(pairs):
        a[i, currencies.index(b)] = 1.0
        a[i, currencies.index(q)] = -1.0
    a_full = np.vstack([a, np.ones((1, c)) * 10.0])  # 合計0の制約(重く罰する)
    rhs = np.vstack([r.T, np.zeros((1, r.shape[0]))])
    s = np.linalg.lstsq(a_full, rhs, rcond=None)[0]
    fit = a @ s
    r2 = 1.0 - float(((r.T - fit) ** 2).sum()) / float((r**2).sum())
    return {"strength": s.T, "fit_r2": r2}


# {
#   "責務": {"ica_components": "FastICA(scikit-learn)で独立成分を取り出す(通貨の強弱の独立な駆動要因を探す)"},
#   "引数": {"r": "T×Nの収益率", "n_components": "成分数", "seed": "乱数の種"},
#   "戻り値": {"result": "sources(T×k)、mixing(N×k)、尖度(各成分。正規から遠いほど独立成分らしい)"}
# }
def ica_components(r, n_components: int = 3, seed: int = 0) -> dict:
    from sklearn.decomposition import FastICA

    ica = FastICA(
        n_components=n_components, random_state=seed, whiten="unit-variance", max_iter=1000
    )
    s = ica.fit_transform(np.asarray(r, float))
    return {"sources": s, "mixing": ica.mixing_, "kurtosis": stats.kurtosis(s, axis=0)}


# {
#   "責務": {"granger_causality": "Granger因果のF検定。xの過去がyの予測を改善するか(遅れp、OLS)"},
#   "引数": {"y": "被説明", "x": "説明の候補", "lags": "遅れの数p"},
#   "戻り値": {"result": "F統計量、p値、自由度"}
# }
def granger_causality(y, x, lags: int = 1) -> dict:
    y, x = np.asarray(y, float), np.asarray(x, float)
    n = len(y)
    yt = y[lags:]
    ones = np.ones((n - lags, 1))
    ylag = np.column_stack([y[lags - k : n - k] for k in range(1, lags + 1)])
    xlag = np.column_stack([x[lags - k : n - k] for k in range(1, lags + 1)])
    r = np.hstack([ones, ylag])
    u = np.hstack([ones, ylag, xlag])

    # {"責務": {"ssr": "回帰の残差二乗和"}}
    def ssr(a):
        b = np.linalg.lstsq(a, yt, rcond=None)[0]
        e = yt - a @ b
        return float(e @ e)

    s_r, s_u = ssr(r), ssr(u)
    df2 = len(yt) - u.shape[1]
    f = ((s_r - s_u) / lags) / (s_u / df2)
    return {"f": float(f), "p": float(stats.f.sf(f, lags, df2)), "df": (lags, df2)}


# {
#   "責務": {"_quantile_bins": "系列を分位でq個の整数の階級に分ける内部関数"},
#   "引数": {"x": "系列", "q": "階級の数"},
#   "戻り値": {"bins": "0からq-1の整数配列"}
# }
def _quantile_bins(x: np.ndarray, q: int) -> np.ndarray:
    edges = np.quantile(x, np.linspace(0, 1, q + 1)[1:-1])
    return np.searchsorted(edges, x, side="right")


# {
#   "責務": {"transfer_entropy": "転送エントロピー TE(X→Y)(Schreiber 2000)を、分位で離散化した遷移の頻度から求め、Xを並べ替えた帰無で有意性を調べる"},
#   "引数": {"x": "原因の候補", "y": "結果の系列", "q": "階級数", "n_perm": "並べ替えの回数", "seed": "乱数の種"},
#   "戻り値": {"result": "te(nats)、p(並べ替えの片側p値)、null_mean"}
# }
def transfer_entropy(x, y, q: int = 3, n_perm: int = 200, seed: int = 0) -> dict:
    xb, yb = _quantile_bins(np.asarray(x, float), q), _quantile_bins(np.asarray(y, float), q)

    # {"責務": {"te": "離散化した遷移から転送エントロピーを出す"}}
    def te(xs):
        y1, y0, x0 = yb[1:], yb[:-1], xs[:-1]
        idx = (y1 * q + y0) * q + x0
        p = np.bincount(idx, minlength=q**3).reshape(q, q, q).astype(float) / len(y1)  # [y1,y0,x0]
        p_y0x0 = p.sum(0)
        p_y1y0 = p.sum(2)
        p_y0 = p.sum((0, 2))
        num = p * p_y0[None, :, None]
        den = p_y1y0[:, :, None] * p_y0x0[None, :, :]
        m = p > 0
        return float(np.sum(p[m] * np.log(num[m] / den[m])))

    obs = te(xb)
    rng = np.random.default_rng(seed)
    null = np.array([te(rng.permutation(xb)) for _ in range(n_perm)])
    return {
        "te": obs,
        "p": float((1 + np.sum(null >= obs)) / (n_perm + 1)),
        "null_mean": float(null.mean()),
    }


# {
#   "責務": {"mutual_information": "相互情報量(nats)。method='ksg'はKraskov-Stoegbauer-Grassberger(2004)のk近傍法(アルゴリズム1)、'hist'は等頻度の階級での推定"},
#   "引数": {"x": "系列1", "y": "系列2", "method": "ksg か hist", "k": "近傍数", "bins": "histの階級数"},
#   "戻り値": {"mi": "相互情報量(nats)"}
# }
def mutual_information(x, y, method: str = "ksg", k: int = 5, bins: int = 10) -> float:
    x, y = np.asarray(x, float), np.asarray(y, float)
    n = len(x)
    if method == "hist":
        xb, yb = _quantile_bins(x, bins), _quantile_bins(y, bins)
        p = np.bincount(xb * bins + yb, minlength=bins * bins).reshape(bins, bins) / n
        px, py = p.sum(1, keepdims=True), p.sum(0, keepdims=True)
        m = p > 0
        return float(np.sum(p[m] * np.log(p[m] / (px @ py)[m])))
    # 同順位の雑音(ごく小さい)を足して、距離の同点を避ける
    rng = np.random.default_rng(0)
    pts = np.column_stack([x, y]) + rng.normal(0, 1e-10, (n, 2)) * np.array([x.std(), y.std()])
    tree = cKDTree(pts)
    d, _ = tree.query(pts, k=k + 1, p=np.inf)
    eps = d[:, -1]
    tx, ty = cKDTree(pts[:, :1]), cKDTree(pts[:, 1:])
    nx = np.array(
        [len(tx.query_ball_point(pts[i, :1], eps[i] - 1e-15, p=np.inf)) - 1 for i in range(n)]
    )
    ny = np.array(
        [len(ty.query_ball_point(pts[i, 1:], eps[i] - 1e-15, p=np.inf)) - 1 for i in range(n)]
    )
    return float(
        special.digamma(k)
        + special.digamma(n)
        - np.mean(special.digamma(nx + 1) + special.digamma(ny + 1))
    )
