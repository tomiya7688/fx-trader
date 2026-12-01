# ruff: noqa: E501
# {
#   "責務": {"portfolio_stats": "ポートフォリオと日勝率の統計手法の集まり。HRP、リスクパリティ、Ledoit-Wolf縮小とMarchenko-Pasturのノイズ除去、Kelly/分数Kelly、CVaR最適化、日損益の分布当てはめ(Student-t/正規混合)による日勝率の理論値、有効な独立本数(Meucci)を提供する"},
#   "補足": [
#     "出典: Lopez de Prado 2016 (HRP), Maillard-Roncalli-Teiletche 2010 / Spinu 2013 (等リスク寄与), Ledoit & Wolf 2004, Laloux et al. 1999 / LdP 2018 (MPのノイズ除去)",
#     "出典: Kelly 1956, Thorp 2006 (分数Kelly), Rockafellar & Uryasev 2000 (CVaRの線形計画), Meucci 2009 (Effective Number of Bets)",
#     "日勝率の理論値は、日損益が正の確率を当てはめた分布から出します。正規近似はΦ(日シャープ)です"
#   ]
# }
import math

import numpy as np
from scipy import optimize, stats
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import squareform


# {
#   "責務": {"ledoit_wolf_cov": "Ledoit-Wolf(2004)の縮小共分散。標本共分散を、平均分散×単位行列へ最適な強さで縮める"},
#   "引数": {"x": "T×Nの収益率"},
#   "戻り値": {"result": "cov(縮小後)、shrinkage(強さ0から1)"}
# }
def ledoit_wolf_cov(x) -> dict:
    x = np.asarray(x, float)
    t, n = x.shape
    xc = x - x.mean(0)
    s = xc.T @ xc / t
    mu = np.trace(s) / n
    d2 = float(np.sum((s - mu * np.eye(n)) ** 2)) / n
    b2 = sum(float(np.sum((np.outer(r, r) - s) ** 2)) for r in xc) / (t * t * n)
    b2 = min(b2, d2)
    sh = b2 / d2 if d2 > 0 else 0.0
    return {"cov": sh * mu * np.eye(n) + (1 - sh) * s, "shrinkage": float(sh)}


# {
#   "責務": {"mp_denoise_corr": "Marchenko-Pastur分布の上端を超えない固有値を平均に置き換えて、相関行列のノイズを除く(LdP 2018、定数残差法)"},
#   "引数": {"corr": "N×Nの相関行列", "q": "T/N(標本数÷変数数)"},
#   "戻り値": {"result": "corr(ノイズ除去後)、n_signal(信号の固有値の数)、lambda_max(MPの上端)"}
# }
def mp_denoise_corr(corr, q: float) -> dict:
    corr = np.asarray(corr, float)
    w, v = np.linalg.eigh(corr)
    o = np.argsort(w)[::-1]
    w, v = w[o], v[:, o]
    lam_max = (1 + math.sqrt(1 / q)) ** 2  # 分散1のとき
    k = int(np.sum(w > lam_max))
    w2 = w.copy()
    if k < len(w):
        w2[k:] = w[k:].mean()
    c = v @ np.diag(w2) @ v.T
    d = np.sqrt(np.diag(c))
    return {"corr": c / np.outer(d, d), "n_signal": k, "lambda_max": lam_max}


# {
#   "責務": {"hrp_weights": "階層的リスクパリティ(HRP、LdP 2016)。相関距離の単連結クラスタ→準対角化→再帰的二分(逆分散)で、共分散の逆行列を使わず重みを決める"},
#   "引数": {"cov": "N×Nの共分散行列"},
#   "戻り値": {"w": "重み(合計1、すべて正)", "order": "準対角化した並び"}
# }
def hrp_weights(cov) -> dict:
    cov = np.asarray(cov, float)
    n = len(cov)
    sd = np.sqrt(np.diag(cov))
    corr = np.clip(cov / np.outer(sd, sd), -1, 1)
    dist = np.sqrt((1 - corr) / 2)
    np.fill_diagonal(dist, 0.0)
    order = list(leaves_list(linkage(squareform(dist, checks=False), "single")))

    # {"責務": {"cluster_var": "クラスタの逆分散重みでの分散"}}
    def cluster_var(items):
        sub = cov[np.ix_(items, items)]
        ivp = 1 / np.diag(sub)
        ivp /= ivp.sum()
        return float(ivp @ sub @ ivp)

    w = np.ones(n)
    groups = [order]
    while groups:
        nxt = []
        for g in groups:
            if len(g) < 2:
                continue
            h = len(g) // 2
            a, b = g[:h], g[h:]
            va, vb = cluster_var(a), cluster_var(b)
            alpha = 1 - va / (va + vb)
            w[a] *= alpha
            w[b] *= 1 - alpha
            nxt += [a, b]
        groups = nxt
    return {"w": w / w.sum(), "order": order}


# {
#   "責務": {"risk_parity_weights": "等リスク寄与(ERC)の重み。 0.5 w'Σw - (1/N)Σ ln w_i の最小化(Spinu 2013)の解を、合計1にする"},
#   "引数": {"cov": "共分散行列"},
#   "戻り値": {"w": "重み(合計1)"}
# }
def risk_parity_weights(cov) -> np.ndarray:
    cov = np.asarray(cov, float)
    n = len(cov)
    scale = float(np.mean(np.diag(cov)))
    c = cov / scale

    # {"責務": {"f": "最適化の目的関数"}}
    def f(w):
        return 0.5 * w @ c @ w - np.log(w).sum() / n

    # {"責務": {"g": "最適化の勾配"}}
    def g(w):
        return c @ w - 1.0 / (n * w)

    r = optimize.minimize(f, np.full(n, 1 / math.sqrt(n)), jac=g, bounds=[(1e-9, None)] * n, method="L-BFGS-B",
                          options={"ftol": 1e-14, "gtol": 1e-10, "maxiter": 1000})  # fmt: skip
    return r.x / r.x.sum()


# {
#   "責務": {"risk_contributions": "重みごとのリスク寄与の割合(w_i (Σw)_i / w'Σw)"},
#   "引数": {"w": "重み", "cov": "共分散行列"},
#   "戻り値": {"rc": "寄与の割合(合計1)"}
# }
def risk_contributions(w, cov) -> np.ndarray:
    w = np.asarray(w, float)
    m = w * (np.asarray(cov, float) @ w)
    return m / m.sum()


# {
#   "責務": {"kelly_binary": "二値の賭けのKelly比率 f* = p - (1-p)/b(bは勝った時の利得÷賭け金)"},
#   "引数": {"p": "勝率", "b": "オッズ(損失1に対する利得)"},
#   "戻り値": {"f": "最適な賭け比率(負は賭けない)"}
# }
def kelly_binary(p: float, b: float) -> float:
    return p - (1 - p) / b


# {
#   "責務": {"kelly_from_returns": "損益の標本から、期待対数成長 E[ln(1+f r)] を最大にする比率fを数値で求める。fractionで分数Kellyにする"},
#   "引数": {"r": "1回ごとの収益率(-1より大きい)", "fraction": "分数Kellyの係数(0.5で半分)", "f_max": "探索の上限"},
#   "戻り値": {"result": "full(フルKelly)、used(分数を掛けた値)、growth(usedでの期待対数成長)"}
# }
def kelly_from_returns(r, fraction: float = 1.0, f_max: float = 50.0) -> dict:
    r = np.asarray(r, float)
    hi = min(f_max, 0.999 / max(-r.min(), 1e-12)) if r.min() < 0 else f_max
    res = optimize.minimize_scalar(
        lambda f: -np.mean(np.log1p(f * r)), bounds=(0.0, hi), method="bounded"
    )
    full = float(res.x) if -res.fun > 0 else 0.0
    used = full * fraction
    return {"full": full, "used": used, "growth": float(np.mean(np.log1p(used * r)))}


# {
#   "責務": {"kelly_multi_gaussian": "多資産のKelly(連続近似)。最適な保有 f = Σ⁻¹μ(Merton)。縮小共分散との併用を想定"},
#   "引数": {"mu": "期待収益率", "cov": "共分散行列", "fraction": "分数Kelly"},
#   "戻り値": {"f": "資産ごとの比率"}
# }
def kelly_multi_gaussian(mu, cov, fraction: float = 1.0) -> np.ndarray:
    return fraction * np.linalg.solve(np.asarray(cov, float), np.asarray(mu, float))


# {
#   "責務": {"cvar": "履歴のVaRとCVaR(期待ショートフォール)。損失を正で返す"},
#   "引数": {"r": "損益の標本", "alpha": "裾の確率(0.05で下位5%)"},
#   "戻り値": {"result": "var、cvar(損失の大きさ)"}
# }
def cvar(r, alpha: float = 0.05) -> dict:
    r = np.sort(np.asarray(r, float))
    k = max(int(math.ceil(alpha * len(r))), 1)
    return {"var": float(-np.quantile(r, alpha)), "cvar": float(-r[:k].mean())}


# {
#   "責務": {"cvar_optimize": "Rockafellar-Uryasev(2000)の線形計画でCVaRを最小にする重みを求める(ロングのみ、合計1、平均収益の下限つき)"},
#   "引数": {"r": "T×Nのシナリオ損益", "alpha": "裾の確率", "min_return": "平均収益の下限(Noneで制約なし)"},
#   "戻り値": {"result": "w(重み)、cvar(最適値)、var(VaRに相当するζ)"},
#   "エラー": {"ValueError": "解が得られない時"}
# }
def cvar_optimize(r, alpha: float = 0.05, min_return: float | None = None) -> dict:
    r = np.asarray(r, float)
    t, n = r.shape
    # 変数: w(n), zeta(1), u(t)。目的: zeta + 1/(alpha t) Σu
    c = np.r_[np.zeros(n), 1.0, np.full(t, 1.0 / (alpha * t))]
    a_ub = np.hstack([-r, -np.ones((t, 1)), -np.eye(t)])  # -r·w - zeta - u <= 0
    b_ub = np.zeros(t)
    if min_return is not None:
        a_ub = np.vstack([a_ub, np.r_[-r.mean(0), 0.0, np.zeros(t)]])
        b_ub = np.r_[b_ub, -min_return]
    a_eq = np.r_[np.ones(n), 0.0, np.zeros(t)][None, :]
    bounds = [(0, 1)] * n + [(None, None)] + [(0, None)] * t
    res = optimize.linprog(
        c, A_ub=a_ub, b_ub=b_ub, A_eq=a_eq, b_eq=[1.0], bounds=bounds, method="highs"
    )
    if not res.success:
        raise ValueError("CVaR最適化が解けませんでした: " + str(res.message))
    return {"w": res.x[:n], "cvar": float(res.fun), "var": float(res.x[n])}


# {
#   "責務": {"fit_normal_mixture": "1次元の2成分の正規混合をEMで当てはめる(日損益のように裾が重い分布の近似)"},
#   "引数": {"x": "標本", "n_iter": "EMの回数", "seed": "乱数の種"},
#   "戻り値": {"result": "weights、means、sds、loglik"}
# }
def fit_normal_mixture(x, n_iter: int = 300, seed: int = 0) -> dict:
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    q1, q3 = np.quantile(x, [0.25, 0.75])
    inits = [  # 平均を離した初期値と、狭い・広い分散の初期値の2通りを試して、尤度の高いほうを採る
        (np.array([q1, q3]), np.array([x.std() * 0.5, x.std() * 0.5])),
        (
            np.array([x.mean(), x.mean()]) + rng.normal(0, 0.01 * x.std(), 2),
            np.array([x.std() * 0.6, x.std() * 2.0]),
        ),
    ]
    best = None
    for mu, sd in inits:
        w = np.array([0.5, 0.5])
        ll_prev = -np.inf
        for _ in range(n_iter):
            pdf = w * stats.norm.pdf(x[:, None], mu, sd)
            tot = pdf.sum(1)
            ll = float(np.sum(np.log(np.maximum(tot, 1e-300))))
            g = pdf / np.maximum(tot, 1e-300)[:, None]
            nk = g.sum(0)
            w = nk / len(x)
            mu = (g * x[:, None]).sum(0) / nk
            sd = np.sqrt(np.maximum((g * (x[:, None] - mu) ** 2).sum(0) / nk, 1e-6 * x.var()))
            if abs(ll - ll_prev) < 1e-9 * abs(ll):
                break
            ll_prev = ll
        if best is None or ll > best["loglik"]:
            best = {"weights": w, "means": mu, "sds": sd, "loglik": ll}
    return best


# {
#   "責務": {"daily_win_rate_theory": "日損益の標本から、日の勝率(損益>0の確率)の理論値を、正規・Student-t・正規混合の当てはめで出し、実測と並べる。正規近似は裾の重さを無視する"},
#   "引数": {"x": "日損益(稼働日のみ)"},
#   "戻り値": {"result": "empirical、normal、student_t(df, loc, scale つき)、mixture、skew、kurtosis、aic(各分布)"}
# }
def daily_win_rate_theory(x) -> dict:
    x = np.asarray(x, float)
    mu, sd = x.mean(), x.std(ddof=1)
    df, loc, sc = stats.t.fit(x)
    mix = fit_normal_mixture(x)
    ll_n = float(np.sum(stats.norm.logpdf(x, mu, sd)))
    ll_t = float(np.sum(stats.t.logpdf(x, df, loc, sc)))
    return {
        "empirical": float((x > 0).mean()),
        "normal": float(stats.norm.cdf(mu / sd)),
        "student_t": float(stats.t.sf(0.0, df, loc, sc)), "t_df": float(df),
        "mixture": float(np.sum(mix["weights"] * stats.norm.cdf(mix["means"] / mix["sds"]))),
        "skew": float(stats.skew(x)), "kurtosis": float(stats.kurtosis(x, fisher=False)),
        "aic": {"normal": 4 - 2 * ll_n - 2, "student_t": 6 - 2 * ll_t, "mixture": 10 - 2 * mix["loglik"]},
    }  # fmt: skip


# {
#   "責務": {"effective_n_corr": "相関行列から、有効な独立本数 (Σλ)²/Σλ²(固有値の参加比)を返す。全部が同じ動きなら1、独立ならN"},
#   "引数": {"corr": "N×Nの相関行列"},
#   "戻り値": {"n_eff": "有効な独立本数"}
# }
def effective_n_corr(corr) -> float:
    w = np.clip(np.linalg.eigvalsh(np.asarray(corr, float)), 0, None)
    return float(w.sum() ** 2 / np.sum(w**2))


# {
#   "責務": {"effective_number_of_bets": "Meucci(2009)のEffective Number of Bets。重みつきポートフォリオのリスクを主成分に分け、その寄与の割合pのエントロピーexp(-Σp ln p)を返す"},
#   "引数": {"w": "重み", "cov": "共分散行列"},
#   "戻り値": {"result": "enb(有効な賭けの数)、contributions(主成分ごとのリスク寄与の割合)"}
# }
def effective_number_of_bets(w, cov) -> dict:
    w = np.asarray(w, float)
    val, vec = np.linalg.eigh(np.asarray(cov, float))
    o = np.argsort(val)[::-1]
    val, vec = val[o], vec[:, o]
    expo = vec.T @ w  # 主成分への露出
    p = expo**2 * val
    p = p / p.sum()
    pos = p[p > 1e-15]
    return {"enb": float(np.exp(-np.sum(pos * np.log(pos)))), "contributions": p}


# {
#   "責務": {"streams_needed_for_win_rate": "日シャープsr_eachの流れを、平均相関rhoで足す時に、日勝率targetに要る本数(正規近似)。合算のシャープ = sr·√n/√(1+(n-1)ρ)。相関があると上限sr/√ρで頭打ち"},
#   "引数": {"sr_each": "1本の日シャープ", "rho": "流れ同士の平均相関", "target": "目標の日勝率"},
#   "戻り値": {"n": "必要な本数(届かないなら無限大)", "sr_limit": "本数を無限にした時のシャープの上限"}
# }
def streams_needed_for_win_rate(sr_each: float, rho: float, target: float = 0.8) -> dict:
    need = float(stats.norm.ppf(target))
    limit = sr_each / math.sqrt(rho) if rho > 0 else float("inf")
    if sr_each <= 0 or need >= limit:
        return {"n": float("inf"), "sr_limit": limit}
    # sr² n/(1+(n-1)rho) = need²  →  n = need²(1-rho)/(sr² - need² rho)
    n = need**2 * (1 - rho) / (sr_each**2 - need**2 * rho)
    return {"n": max(1.0, float(n)), "sr_limit": limit}
