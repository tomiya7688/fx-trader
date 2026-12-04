# ruff: noqa: E501
# {
#   "責務": {"inference_overfit": "過学習と多重検定を扱う統計手法の集まり。シャープの確率的評価(PSR/DSR/MinTRL)、バックテスト過学習確率(CSCV)、多重比較の検定(Reality Check/SPA/Romano-Wolf/FDR)、時系列の再抽出と頑健な分散を、純粋関数で提供する"},
#   "補足": [
#     "出典: Bailey & Lopez de Prado 2012 (PSR, MinTRL), 2014 (DSR), Bailey-Borwein-LdP-Zhu 2017 (PBO/CSCV)",
#     "出典: White 2000 (Reality Check), Hansen 2005 (SPA), Romano & Wolf 2005 (stepdown), Benjamini-Hochberg 1995, Benjamini-Yekutieli 2001",
#     "出典: Harvey-Liu-Zhu 2016 (シャープのhaircut), Politis & Romano 1994 (stationary bootstrap), Newey & West 1987 (HAC), Lopez de Prado 2018 (Purged/Combinatorial Purged CV)",
#     "シャープは年換算しない1期間の値(平均/標準偏差)で扱います。尖度は正規で3の値(超過ではない)です"
#   ]
# }
import math
from collections.abc import Iterator
from itertools import combinations

import numpy as np
from scipy import stats

EULER_GAMMA = 0.5772156649015329


# {
#   "責務": {"sharpe_ratio": "1期間のシャープ(平均÷標準偏差。不偏標準偏差)を返す"},
#   "引数": {"x": "期間ごとの損益または収益率の配列"},
#   "戻り値": {"sr": "シャープ。標準偏差が0なら0"}
# }
def sharpe_ratio(x) -> float:
    x = np.asarray(x, dtype=float)
    sd = x.std(ddof=1) if len(x) > 1 else 0.0
    return float(x.mean() / sd) if sd > 0 else 0.0


# {
#   "責務": {"moments": "損益の歪度と尖度(正規で3)を返す"},
#   "引数": {"x": "損益の配列"},
#   "戻り値": {"skew": "歪度", "kurt": "尖度(raw)"}
# }
def moments(x) -> tuple[float, float]:
    x = np.asarray(x, dtype=float)
    return float(stats.skew(x)), float(stats.kurtosis(x, fisher=False))


# {
#   "責務": {"psr": "Probabilistic Sharpe Ratio。真のシャープが基準値sr_starを超える確率を、歪度・尖度・標本数で補正して返す(Bailey-LdP 2012)"},
#   "引数": {"sr_hat": "推定したシャープ(1期間)", "sr_star": "基準のシャープ", "n": "標本数", "skew": "歪度", "kurt": "尖度(正規で3)"},
#   "戻り値": {"prob": "確率(0から1)"}
# }
def psr(sr_hat: float, sr_star: float, n: int, skew: float = 0.0, kurt: float = 3.0) -> float:
    var = 1.0 - skew * sr_hat + (kurt - 1.0) / 4.0 * sr_hat**2
    if var <= 0 or n < 2:
        return float("nan")
    return float(stats.norm.cdf((sr_hat - sr_star) * math.sqrt(n - 1) / math.sqrt(var)))


# {
#   "責務": {"psr_from_returns": "損益の列から、歪度・尖度を測って PSR を返す"},
#   "引数": {"x": "損益の配列", "sr_star": "基準のシャープ(1期間)"},
#   "戻り値": {"prob": "PSR"}
# }
def psr_from_returns(x, sr_star: float = 0.0) -> float:
    x = np.asarray(x, dtype=float)
    sk, ku = moments(x)
    return psr(sharpe_ratio(x), sr_star, len(x), sk, ku)


# {
#   "責務": {"expected_max_sharpe": "無関係な試行n_trials個の最大シャープの期待値(帰無でのE[max]、Bailey-LdP 2014)"},
#   "引数": {"n_trials": "独立な試行数", "var_sr": "試行間のシャープの分散"},
#   "戻り値": {"emax": "最大シャープの期待値。n_trialsが1以下なら0"}
# }
def expected_max_sharpe(n_trials: int, var_sr: float) -> float:
    if n_trials <= 1:
        return 0.0
    a = stats.norm.ppf(1.0 - 1.0 / n_trials)
    b = stats.norm.ppf(1.0 - 1.0 / (n_trials * math.e))
    return float(math.sqrt(var_sr) * ((1.0 - EULER_GAMMA) * a + EULER_GAMMA * b))


# {
#   "責務": {"dsr": "Deflated Sharpe Ratio。試行回数で膨らむ最大シャープを基準にしたPSR(Bailey-LdP 2014)"},
#   "引数": {"sr_hat": "選んだ試行のシャープ", "n_trials": "試した数", "var_sr": "試行間のシャープの分散", "n": "標本数", "skew": "歪度", "kurt": "尖度(正規で3)"},
#   "戻り値": {"prob": "偶然の最大を超えた確率"}
# }
def dsr(sr_hat: float, n_trials: int, var_sr: float, n: int, skew=0.0, kurt=3.0) -> float:
    return psr(sr_hat, expected_max_sharpe(n_trials, var_sr), n, skew, kurt)


# {
#   "責務": {"dsr_breakeven_trials": "DSRが基準以上に残る最大の試行数を返す。試した数が確定できない時に、どこまでなら結論が保つかを示す"},
#   "処理": ["試行1つで基準に届かなければ0", "上限の本数でも残れば無限大", "試行数が増えるとDSRが下がることを使い、二分探索する"],
#   "引数": {"sr_hat": "選んだ試行のシャープ", "var_sr": "試行間のシャープの分散", "n": "標本数", "skew": "歪度", "kurt": "尖度(正規で3)", "level": "DSRの基準"},
#   "戻り値": {"count": "最大の試行数(整数)。届かなければ0、1兆でも残れば無限大"}
# }
def dsr_breakeven_trials(sr_hat, var_sr, n, skew=0.0, kurt=3.0, level=0.95) -> float:
    def passes(count: int) -> bool:
        return dsr(sr_hat, count, var_sr, n, skew, kurt) >= level  # NaNは不合格

    if not passes(1):
        return 0
    low, high = 1, 10**12
    if passes(high):
        return math.inf
    while high - low > 1:
        middle = (low + high) // 2
        low, high = (middle, high) if passes(middle) else (low, middle)
    return low


# {
#   "責務": {"min_track_record_length": "Minimum Track Record Length。シャープがsr_starを信頼度1-alphaで超えたと言うのに要る標本数(Bailey-LdP 2012)"},
#   "引数": {"sr_hat": "推定シャープ", "sr_star": "基準", "skew": "歪度", "kurt": "尖度(正規で3)", "alpha": "有意水準(片側)"},
#   "戻り値": {"n_min": "必要な標本数。sr_hatがsr_star以下なら無限大"}
# }
def min_track_record_length(sr_hat, sr_star=0.0, skew=0.0, kurt=3.0, alpha=0.05) -> float:
    if sr_hat <= sr_star:
        return float("inf")
    z = stats.norm.ppf(1.0 - alpha)
    var = 1.0 - skew * sr_hat + (kurt - 1.0) / 4.0 * sr_hat**2
    return float(1.0 + var * (z / (sr_hat - sr_star)) ** 2)


# {
#   "責務": {"cscv_pbo": "CSCV(組合せ対称交差検証)で、バックテスト過学習確率PBOを求める(Bailey et al. 2017)"},
#   "引数": {"m": "時間×試行の損益行列", "n_splits": "時間の分割数S(偶数、既定16)", "metric": "sharpe か mean"},
#   "戻り値": {"result": "pbo(標本内最良が標本外で中央値以下になる確率)、logits、標本内外の成績の傾き、組合せ数"},
#   "エラー": {"ValueError": "分割数が奇数、行が足りない、試行が2未満の時"}
# }
def cscv_pbo(m, n_splits: int = 16, metric: str = "sharpe") -> dict:
    m = np.asarray(m, dtype=float)
    t, n = m.shape
    if n_splits % 2 or n_splits < 4 or t < n_splits * 2 or n < 2:
        raise ValueError("分割数は4以上の偶数で、行は分割数の2倍以上、試行は2以上が要ります")
    size = t // n_splits
    blocks = m[: size * n_splits].reshape(n_splits, size, n)
    s1, s2 = blocks.sum(1), (blocks**2).sum(1)  # ブロックごとの和と二乗和
    combos = np.array(list(combinations(range(n_splits), n_splits // 2)))
    full = np.arange(n_splits)

    # {"責務": {"perf": "組合せごとの標本内(外)の成績を、ブロックの和から出す"}}
    def perf(idx: np.ndarray) -> np.ndarray:
        cnt = idx.shape[1] * size
        a, b = s1[idx].sum(1), s2[idx].sum(1)
        mean = a / cnt
        if metric == "mean":
            return mean
        var = np.maximum(b / cnt - mean**2, 1e-300) * cnt / (cnt - 1)
        return mean / np.sqrt(var)

    comp = np.array([np.setdiff1d(full, c) for c in combos])
    is_p, oos_p = perf(combos), perf(comp)
    best = is_p.argmax(1)
    rows = np.arange(len(combos))
    # 標本外での、標本内最良の相対順位(1が最下位、nが最上位)
    rank = (oos_p < oos_p[rows, best][:, None]).sum(1) + 1
    w = rank / (n + 1.0)
    logit = np.log(w / (1.0 - w))
    x, y = is_p[rows, best], oos_p[rows, best]
    slope = float(np.polyfit(x, y, 1)[0]) if np.ptp(x) > 0 else float("nan")
    return {
        "pbo": float((logit <= 0).mean()), "logits": logit, "n_combinations": len(combos),
        "is_oos_slope": slope, "prob_loss": float((y < 0).mean()),
        "median_oos_of_best": float(np.median(y)),
    }  # fmt: skip


# {
#   "責務": {"stationary_bootstrap_indices": "Politis-Romanoの定常ブートストラップの添字行列を作る(平均ブロック長の幾何分布)"},
#   "引数": {"n": "系列の長さ", "mean_block": "平均ブロック長", "b": "再抽出の回数", "rng": "numpyの乱数生成器"},
#   "戻り値": {"idx": "b×nの整数配列(円環で折り返す)"}
# }
def stationary_bootstrap_indices(n: int, mean_block: float, b: int, rng) -> np.ndarray:
    p = 1.0 / max(mean_block, 1.0)
    idx = np.empty((b, n), dtype=np.int64)
    idx[:, 0] = rng.integers(0, n, b)
    new = rng.random((b, n)) < p
    starts = rng.integers(0, n, (b, n))
    for t in range(1, n):
        idx[:, t] = np.where(new[:, t], starts[:, t], (idx[:, t - 1] + 1) % n)
    return idx


# {
#   "責務": {"stationary_bootstrap_ci": "統計量の定常ブートストラップ信頼区間と標準誤差を返す"},
#   "引数": {"x": "1次元の系列", "stat": "配列→数値の関数(既定は平均)", "mean_block": "平均ブロック長", "b": "回数", "level": "信頼水準", "seed": "乱数の種"},
#   "戻り値": {"result": "推定値、標準誤差、(下限, 上限)"}
# }
def stationary_bootstrap_ci(x, stat=np.mean, mean_block=10.0, b=2000, level=0.95, seed=0):
    x = np.asarray(x, dtype=float)
    idx = stationary_bootstrap_indices(len(x), mean_block, b, np.random.default_rng(seed))
    vals = np.array([stat(x[i]) for i in idx])
    lo, hi = np.quantile(vals, [(1 - level) / 2, 1 - (1 - level) / 2])
    return {"estimate": float(stat(x)), "se": float(vals.std(ddof=1)), "ci": (float(lo), float(hi))}


# {
#   "責務": {"_check_sharpe_diff_inputs": "シャープ差の検定の入力(形・有限・長さ・回数・水準)を検査し、不適合はValueErrorにする"},
#   "処理": ["系列長の一致と2以上を確かめる", "非有限値を拒否する", "再抽出の回数・平均ブロック長・水準の範囲を確かめる"],
#   "引数": {"x": "T か T×K の配列", "base": "長さTの配列", "mean_block": "平均ブロック長", "b": "再抽出の回数", "level": "信頼水準"},
#   "戻り値": []
# }
def _check_sharpe_diff_inputs(x, base, mean_block, b, level) -> None:
    if base.ndim != 1 or x.ndim not in (1, 2) or x.shape[0] != base.shape[0]:
        raise ValueError(
            "x は長さT(またはT×K)、base は長さTの1次元で、時間軸(先頭)の長さをそろえてください"
        )
    if base.shape[0] < 2:
        raise ValueError("系列長は2以上が必要です")
    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(base))):
        raise ValueError("非有限値(NaN/Inf)を含みます")
    if b < 1 or mean_block < 1 or not 0 < level < 1:
        raise ValueError("b>=1、mean_block>=1、0<level<1 が必要です")


# {
#   "責務": {"sharpe_diff_test": "2系列の(日の)シャープ比の差を、組にした定常ブートストラップで検定する"},
#   "処理": ["差の推定値と、再抽出した差の区間を出す", "再抽出した差を中心化して、差が0以下という帰無の片側p値を出す"],
#   "引数": {"a": "比べる側の日の損益", "base": "基準の日の損益", "mean_block": "平均ブロック長", "b": "再抽出の回数", "level": "信頼水準", "seed": "乱数の種"},
#   "戻り値": {"result": "diff(日のシャープの差)、diff_annual(年率換算)、ci(区間)、p_one_sided(片側p値)"}
# }
def sharpe_diff_test(a, base, mean_block: float = 10.0, b: int = 2000, level=0.95, seed=0) -> dict:
    a = np.asarray(a, dtype=float)
    base = np.asarray(base, dtype=float)
    _check_sharpe_diff_inputs(a, base, mean_block, b, level)

    def sr(x):
        s = x.std(axis=-1, ddof=1)
        return np.where(s > 0, x.mean(axis=-1) / np.where(s > 0, s, 1.0), 0.0)

    est = float(sr(a) - sr(base))
    idx = stationary_bootstrap_indices(len(a), mean_block, b, np.random.default_rng(seed))
    vals = sr(a[idx]) - sr(base[idx])
    lo, hi = np.quantile(vals, [(1 - level) / 2, 1 - (1 - level) / 2])
    p = float((np.sum(vals - vals.mean() >= est) + 1) / (b + 1))
    return {"diff": est, "diff_annual": est * math.sqrt(365.0), "ci": (float(lo), float(hi)),
            "p_one_sided": p}  # fmt: skip


# {
#   "責務": {"sharpe_diff_family": "複数の方式のシャープ差を、基準に対して同時に検定し、方式の数を考慮した調整後のp値(最大統計量の再標本)を返す"},
#   "処理": ["列ごとに日のシャープと基準との差を出す", "同じ再標本の添字で全列の差を再計算し、中心化した最大値の分布から調整後p値を出す"],
#   "引数": {"x": "T×Kの日の損益(比べる側)", "base": "長さTの基準の日の損益", "mean_block": "平均ブロック長", "b": "再抽出の回数", "level": "信頼水準", "seed": "乱数の種"},
#   "戻り値": {"result": "diff・diff_annual・ci_lo・ci_hi・p_raw・p_adj の各K個の配列"}
# }
def sharpe_diff_family(
    x, base, mean_block: float = 10.0, b: int = 2000, level=0.95, seed=0
) -> dict:
    x = np.asarray(x, dtype=float)
    base = np.asarray(base, dtype=float)
    _check_sharpe_diff_inputs(x, base, mean_block, b, level)

    def sr(m):  # 時間軸は先頭(m は T か T×K)
        s = m.std(axis=0, ddof=1)
        return np.where(s > 0, m.mean(axis=0) / np.where(s > 0, s, 1.0), 0.0)

    est = sr(x) - sr(base)
    idx = stationary_bootstrap_indices(len(base), mean_block, b, np.random.default_rng(seed))
    vals = np.stack([sr(x[i]) - sr(base[i]) for i in idx])  # b×K
    lo, hi = np.quantile(vals, [(1 - level) / 2, 1 - (1 - level) / 2], axis=0)
    c = vals - vals.mean(0)
    p_raw = (np.sum(c >= est, axis=0) + 1) / (b + 1)
    mx = c.max(axis=1)
    p_adj = np.array([(np.sum(mx >= e) + 1) / (b + 1) for e in est])
    return {"diff": est, "diff_annual": est * math.sqrt(365.0), "ci_lo": lo, "ci_hi": hi,
            "p_raw": p_raw, "p_adj": p_adj}  # fmt: skip


# {
#   "責務": {"newey_west_variance": "平均の長期分散(Bartlett核のNewey-West)を返す"},
#   "引数": {"x": "系列", "lags": "遅れの数(Noneで Andrews/NW の 4(T/100)^(2/9))"},
#   "戻り値": {"var": "x の長期分散(平均の分散は var/T)"}
# }
def newey_west_variance(x, lags: int | None = None) -> float:
    x = np.asarray(x, dtype=float)
    t = len(x)
    if lags is None:
        lags = int(math.floor(4.0 * (t / 100.0) ** (2.0 / 9.0)))
    lags = min(lags, t - 1)
    e = x - x.mean()
    v = float(e @ e) / t
    for k in range(1, lags + 1):
        v += 2.0 * (1.0 - k / (lags + 1.0)) * float(e[k:] @ e[:-k]) / t
    return v


# {
#   "責務": {"hac_tstat": "平均が0かどうかのNewey-West t値と両側p値(自己相関に頑健)"},
#   "引数": {"x": "系列", "lags": "遅れの数(Noneで自動)"},
#   "戻り値": {"result": "平均、t値、p値(正規近似の両側)、片側p値"}
# }
def hac_tstat(x, lags: int | None = None) -> dict:
    x = np.asarray(x, dtype=float)
    var = newey_west_variance(x, lags)
    if var <= 0:
        return {"mean": float(x.mean()), "t": 0.0, "p": 1.0, "p_one_sided": 1.0}
    t = float(x.mean() / math.sqrt(var / len(x)))
    return {"mean": float(x.mean()), "t": t, "p": float(2 * stats.norm.sf(abs(t))),
            "p_one_sided": float(stats.norm.sf(t))}  # fmt: skip


# {
#   "責務": {"hac_effective_n": "自己相関を考えた独立な観測の数を返す。PSRとDSRは独立を仮定するので、標本数の代わりに渡す"},
#   "処理": ["独立を仮定した分散とNewey-Westの分散の比を、標本数に掛ける", "元の標本数より多くは数えない"],
#   "引数": {"x": "系列", "lags": "遅れの数(Noneで自動)"},
#   "戻り値": {"n": "実効の標本数(整数、2以上、元の数以下)"}
# }
def hac_effective_n(x, lags: int | None = None) -> int:
    x = np.asarray(x, dtype=float)
    long_run = newey_west_variance(x, lags)
    if long_run <= 0:
        return len(x)
    return int(max(2, min(len(x), len(x) * x.var() / long_run)))


# {
#   "責務": {"_boot_means": "比較の差(時間×モデル)の定常ブートストラップ平均を、bごとに返す内部関数"},
#   "引数": {"d": "T×Kの差", "b": "回数", "mean_block": "平均ブロック長", "seed": "乱数の種"},
#   "戻り値": {"means": "b×Kの再抽出平均"}
# }
def _boot_means(d: np.ndarray, b: int, mean_block: float, seed: int) -> np.ndarray:
    idx = stationary_bootstrap_indices(d.shape[0], mean_block, b, np.random.default_rng(seed))
    return np.stack([d[i].mean(0) for i in idx])


# {
#   "責務": {"whites_reality_check": "White(2000)のReality Check。K個の手法の中の最良が、基準(差0)に勝つのは偶然かの検定"},
#   "引数": {"d": "T×Kの、基準に対する日ごとの成績の差(大きいほど良い)", "b": "再抽出の回数", "mean_block": "平均ブロック長", "seed": "乱数の種"},
#   "戻り値": {"result": "統計量V=max √T 平均、p値、最良の列番号"}
# }
def whites_reality_check(d, b: int = 2000, mean_block: float = 10.0, seed: int = 0) -> dict:
    d = np.asarray(d, dtype=float)
    t = d.shape[0]
    dbar = d.mean(0)
    v = float(np.sqrt(t) * dbar.max())
    boot = _boot_means(d, b, mean_block, seed)
    vstar = np.sqrt(t) * (boot - dbar).max(1)
    return {"stat": v, "p": float((vstar >= v).mean()), "best": int(dbar.argmax())}


# {
#   "責務": {"hansen_spa": "Hansen(2005)のSuperior Predictive Ability検定。下に外れた手法の影響を除いた、スチューデント化したReality Check。p値は下限・一貫・上限の3種を返す"},
#   "引数": {"d": "T×Kの基準との差(大きいほど良い)", "b": "再抽出の回数", "mean_block": "平均ブロック長", "seed": "乱数の種"},
#   "戻り値": {"result": "統計量とp値(lower, consistent, upper)と最良の列"}
# }
def hansen_spa(d, b: int = 2000, mean_block: float = 10.0, seed: int = 0) -> dict:
    d = np.asarray(d, dtype=float)
    t, k = d.shape
    dbar = d.mean(0)
    boot = _boot_means(d, b, mean_block, seed)
    omega = np.sqrt(t) * boot.std(0, ddof=1)
    omega = np.where(omega > 0, omega, np.inf)
    tstat = float(max(np.max(np.sqrt(t) * dbar / omega), 0.0))
    thresh = -math.sqrt(2.0 * math.log(math.log(max(t, 3))))
    mu = {
        "lower": np.minimum(dbar, 0.0),
        "consistent": np.where(np.sqrt(t) * dbar / omega <= thresh, dbar, 0.0),
        "upper": np.zeros_like(dbar),  # 最も不利な帰無(全手法の平均が0)。再抽出は必ず中心化する
    }
    out = {"stat": tstat, "best": int(dbar.argmax())}
    for name, m in mu.items():
        z = np.sqrt(t) * (boot - dbar + m) / omega
        stat_star = np.maximum(z.max(1), 0.0)
        out[f"p_{name}"] = float((stat_star > tstat).mean())
    return out


# {
#   "責務": {"romano_wolf": "Romano-Wolf(2005)のstepdown。K個の手法それぞれの平均が0以下という帰無を、家族誤り率を保って検定し、調整p値を返す"},
#   "引数": {"d": "T×Kの成績(大きいほど良い)", "b": "再抽出の回数", "mean_block": "平均ブロック長", "seed": "乱数の種"},
#   "戻り値": {"result": "adj_p(調整後p値の配列)、raw_p(スチューデント化した片側の素のp値)、t(統計量)"},
#   "補足": ["各再抽出のスチューデント化には、全再抽出から出した共通の標準誤差を使う近似です"]
# }
def romano_wolf(d, b: int = 2000, mean_block: float = 10.0, seed: int = 0) -> dict:
    d = np.asarray(d, dtype=float)
    t, k = d.shape
    dbar = d.mean(0)
    boot = _boot_means(d, b, mean_block, seed)
    se = boot.std(0, ddof=1)
    se = np.where(se > 0, se, np.inf)
    tstat = dbar / se
    tstar = (boot - dbar) / se
    order = np.argsort(-tstat)
    adj = np.empty(k)
    prev = 0.0
    for j, i in enumerate(order):
        rest = order[j:]
        p = float((tstar[:, rest].max(1) >= tstat[i]).mean())
        prev = max(prev, p)
        adj[i] = prev
    raw = (tstar >= tstat).mean(0)
    return {"adj_p": adj, "raw_p": raw, "t": tstat}


# {
#   "責務": {"_step_up_down": "BH/BYの共通部分。p値を昇順に並べ、k/m×q以下の最大kまでを棄却する"},
#   "引数": {"p": "p値の配列", "q": "FDR水準", "c": "BYの補正係数(BHは1)"},
#   "戻り値": {"result": "reject(棄却の真偽)、adj_p(調整p値)"}
# }
def _step_up(p: np.ndarray, q: float, c: float) -> dict:
    m = len(p)
    order = np.argsort(p)
    ps = p[order]
    adj_sorted = np.minimum.accumulate((ps * m * c / np.arange(1, m + 1))[::-1])[::-1]
    adj = np.empty(m)
    adj[order] = np.minimum(adj_sorted, 1.0)
    return {"reject": adj <= q, "adj_p": adj}


# {
#   "責務": {"benjamini_hochberg": "Benjamini-Hochberg(1995)のFDR制御。独立か正の依存の下で有効"},
#   "引数": {"p": "p値の配列", "q": "FDR水準"},
#   "戻り値": {"result": "reject(棄却の真偽)、adj_p(調整p値)"}
# }
def benjamini_hochberg(p, q: float = 0.05) -> dict:
    return _step_up(np.asarray(p, dtype=float), q, 1.0)


# {
#   "責務": {"benjamini_yekutieli": "Benjamini-Yekutieli(2001)のFDR制御。任意の依存の下で有効(係数 Σ1/i を掛ける)"},
#   "引数": {"p": "p値の配列", "q": "FDR水準"},
#   "戻り値": {"result": "reject、adj_p"}
# }
def benjamini_yekutieli(p, q: float = 0.05) -> dict:
    p = np.asarray(p, dtype=float)
    return _step_up(p, q, float(np.sum(1.0 / np.arange(1, len(p) + 1))))


# {
#   "責務": {"holm": "Holm(1979)のstepdown。家族誤り率(FWER)を制御する(Bonferroniより強い)"},
#   "引数": {"p": "p値の配列", "alpha": "有意水準"},
#   "戻り値": {"result": "reject、adj_p"}
# }
def holm(p, alpha: float = 0.05) -> dict:
    p = np.asarray(p, dtype=float)
    m = len(p)
    order = np.argsort(p)
    adj_sorted = np.maximum.accumulate(p[order] * (m - np.arange(m)))
    adj = np.empty(m)
    adj[order] = np.minimum(adj_sorted, 1.0)
    return {"reject": adj <= alpha, "adj_p": adj}


# {
#   "責務": {"bonferroni": "Bonferroni補正。p値にmを掛ける"},
#   "引数": {"p": "p値の配列", "alpha": "有意水準"},
#   "戻り値": {"result": "reject、adj_p"}
# }
def bonferroni(p, alpha: float = 0.05) -> dict:
    adj = np.minimum(np.asarray(p, dtype=float) * len(p), 1.0)
    return {"reject": adj <= alpha, "adj_p": adj}


# {
#   "責務": {"hlz_haircut": "Harvey-Liu-Zhu(2016)のシャープのhaircut。多重検定で調整したp値に対応するt値から、調整後のシャープと削減率を出す"},
#   "引数": {"p_values": "全試行の素の両側p値", "target": "対象の試行の添字", "sharpe": "対象のシャープ(任意の単位)", "method": "bonferroni, holm, bhy"},
#   "戻り値": {"result": "adj_p、adj_t、adj_sharpe、haircut(削減率、0から1)"},
#   "エラー": {"ValueError": "methodが未知の時"}
# }
def hlz_haircut(p_values, target: int, sharpe: float, method: str = "bhy") -> dict:
    p = np.asarray(p_values, dtype=float)
    fn = {"bonferroni": bonferroni, "holm": holm, "bhy": benjamini_yekutieli}.get(method)
    if fn is None:
        raise ValueError("methodは bonferroni, holm, bhy のどれかです")
    adj_p = float(fn(p)["adj_p"][target])
    t_raw = stats.norm.isf(max(p[target], 1e-300) / 2.0)
    adj_t = float(stats.norm.isf(max(min(adj_p, 1.0), 1e-300) / 2.0))
    ratio = min(max(adj_t / t_raw, 0.0), 1.0) if t_raw > 0 else 0.0
    return {"adj_p": adj_p, "adj_t": adj_t, "adj_sharpe": sharpe * ratio, "haircut": 1.0 - ratio}


# {
#   "責務": {"cpcv_n_paths": "Combinatorial Purged CVで作れる、標本外の経路の数 φ = k/N × C(N,k)"},
#   "引数": {"n_groups": "群の数N", "n_test": "検証に使う群の数k"},
#   "戻り値": {"paths": "経路の数"}
# }
def cpcv_n_paths(n_groups: int, n_test: int) -> int:
    return math.comb(n_groups, n_test) * n_test // n_groups


# {
#   "責務": {"purged_train_mask": "検証の区間と重なるラベルを持つ学習の行(パージ。検証の前と後の両側)と、その後の禁止期間(エンバーゴ)を除いた、学習の行の真偽を返す"},
#   "引数": {"n": "行数", "test_ranges": "検証の区間[(開始, 終了)]の一覧(終了は含まない)", "label_end": "各行のラベルが終わる行の番号", "embargo": "検証の直後に除く行数"},
#   "戻り値": {"mask": "学習に使える行がTrueの配列"}
# }
def purged_train_mask(n: int, test_ranges, label_end, embargo: int = 0) -> np.ndarray:
    idx = np.arange(n)
    end = np.asarray(label_end)
    mask = np.ones(n, dtype=bool)
    for s, e in test_ranges:
        mask &= ~((idx < e) & (end >= s))  # 区間が検証と重なる行を除く
        # 検証のラベルが届く最後の行まで(後ろ側の重なり)と、その後のエンバーゴを除く
        last = max(e - 1, int(end[s:e].max())) if e > s else e - 1
        mask &= ~((idx >= e) & (idx <= last + embargo))
        mask[s:e] = False
    return mask


# {
#   "責務": {"purged_kfold": "Purged K-Fold(LdP 2018)。連続したK個の検証区間ごとに、パージとエンバーゴをした学習の行を返す"},
#   "引数": {"n": "行数", "n_splits": "分割数", "label_end": "各行のラベル終了の行番号(Noneなら自分自身)", "embargo": "エンバーゴの行数"},
#   "戻り値": {"folds": "(学習の添字, 検証の添字) を返す反復"}
# }
def purged_kfold(n: int, n_splits: int, label_end=None, embargo: int = 0) -> Iterator:
    end = np.arange(n) if label_end is None else np.asarray(label_end)
    bounds = np.linspace(0, n, n_splits + 1).astype(int)
    for a, b in zip(bounds[:-1], bounds[1:], strict=True):
        mask = purged_train_mask(n, [(a, b)], end, embargo)
        yield np.where(mask)[0], np.arange(a, b)


# {
#   "責務": {"combinatorial_purged_cv": "Combinatorial Purged CV(LdP 2018)。N群からk群を検証に選ぶ全組合せで、パージとエンバーゴをした学習と検証の添字を返す"},
#   "引数": {"n": "行数", "n_groups": "群の数N", "n_test": "検証の群の数k", "label_end": "各行のラベル終了の行番号", "embargo": "エンバーゴの行数"},
#   "戻り値": {"splits": "(学習の添字, 検証の添字, 検証の群番号) を返す反復。C(N,k)個"}
# }
def combinatorial_purged_cv(n, n_groups, n_test, label_end=None, embargo=0) -> Iterator:
    end = np.arange(n) if label_end is None else np.asarray(label_end)
    bounds = np.linspace(0, n, n_groups + 1).astype(int)
    for grp in combinations(range(n_groups), n_test):
        ranges = [(bounds[g], bounds[g + 1]) for g in grp]
        mask = purged_train_mask(n, ranges, end, embargo)
        test = np.concatenate([np.arange(a, b) for a, b in ranges])
        yield np.where(mask)[0], test, grp
