# ruff: noqa: E501
# {
#   "責務": {
#     "capital_metrics": "日の損益(bp。予算1あたり)から、元手に対する成績(複利の伸び・年率シャープ・最大ドローダウン・カルマー・破産確率)を出す。目標の年率変動に建玉をそろえる"
#   },
#   "補足": [
#     "設計は docs/features/method-reliability-axes.md、使う場面は scripts/research/robust_tests.py",
#     "日の損益は、その日の予算1あたりのbp。建玉の倍率は、目標の年率変動(既定20%)と、日の損益の標準偏差から決める(過去の標準偏差を使うため、評価の先読みを含む。倍率の上限で抑える)",
#     "年率換算は365日(暗号資産は毎日取引できる)。稼働しない日は損益0の日として含める"
#   ]
# }
import numpy as np

DAYS = 365.0


# {
#   "責務": {"scale_to_vol": "日の損益のbpを、目標の年率変動に合わせた倍率にして、元手に対する日の収益率にする"},
#   "引数": {"pnl_bp": "日の損益(bp)", "target_vol": "目標の年率変動(0.2なら20%)", "max_lev": "倍率の上限"},
#   "戻り値": ["(日の収益率の配列, 倍率)"]
# }
def scale_to_vol(pnl_bp, target_vol: float = 0.20, max_lev: float = 5.0):
    x = np.asarray(pnl_bp, dtype=float) / 1e4
    sd = x.std(ddof=1)
    lev = 0.0 if sd <= 0 else min(max_lev, target_vol / (sd * np.sqrt(DAYS)))
    return x * lev, float(lev)


# {
#   "責務": {"max_drawdown": "収益率の列から、最大ドローダウン(比率)と回復までの日数(未回復ならNone)を返す"},
#   "引数": {"r": "日の収益率"},
#   "戻り値": ["(最大ドローダウン(0以上の比率), 最大ドローダウンの谷から回復までの日数)"]
# }
def max_drawdown(r):
    eq = np.cumprod(1.0 + np.asarray(r, dtype=float))
    peak = np.maximum.accumulate(eq)
    dd = 1.0 - eq / peak
    k = int(dd.argmax())
    rec = np.nonzero(eq[k:] >= peak[k])[0]
    return float(dd[k]), (int(rec[0]) if rec.size else None)


# {
#   "責務": {"ruin_probability": "日の収益率を、ブロックごと(平均ブロック長)に再標本して1年を作り、元手が下限を割る確率を返す"},
#   "引数": {"r": "日の収益率", "floor": "破産とみなす元手の割合(0.5なら半分)", "b": "再標本の回数", "mean_block": "平均ブロック長(日)", "seed": "乱数の種"},
#   "戻り値": ["1年のうちに元手が下限を割る確率"]
# }
def ruin_probability(
    r, floor: float = 0.5, b: int = 2000, mean_block: float = 10.0, seed: int = 0
) -> float:
    r = np.asarray(r, dtype=float)
    n = len(r)
    rng = np.random.default_rng(seed)
    p = 1.0 / mean_block
    hit = 0
    for _ in range(b):
        idx = np.empty(int(DAYS), dtype=int)
        idx[0] = rng.integers(n)
        for t in range(1, len(idx)):
            idx[t] = rng.integers(n) if rng.random() < p else (idx[t - 1] + 1) % n
        eq = np.cumprod(1.0 + r[idx])
        hit += bool(eq.min() <= floor)
    return hit / b


# {
#   "責務": {"capital_metrics": "日の損益(bp)から、元手に対する成績をまとめて返す"},
#   "引数": {"pnl_bp": "日の損益(bp)", "target_vol": "目標の年率変動", "capital": "元手(円)"},
#   "戻り値": ["{lev, cagr, sharpe, max_dd, recovery_days, calmar, ruin_p, final_yen, worst_day}"]
# }
def capital_metrics(pnl_bp, target_vol: float = 0.20, capital: float = 100_000.0) -> dict:
    r, lev = scale_to_vol(pnl_bp, target_vol)
    n = len(r)
    eq = np.cumprod(1.0 + r)
    years = n / DAYS
    cagr = float(eq[-1] ** (1.0 / years) - 1.0) if eq[-1] > 0 and years > 0 else -1.0
    sharpe = float(r.mean() / r.std(ddof=1) * np.sqrt(DAYS)) if r.std(ddof=1) > 0 else 0.0
    dd, rec = max_drawdown(r)
    return {
        "lev": lev,
        "cagr": cagr,
        "sharpe": sharpe,
        "max_dd": dd,
        "recovery_days": rec,
        "calmar": float(cagr / dd) if dd > 0 else 0.0,
        "ruin_p": ruin_probability(r),
        "final_yen": float(capital * eq[-1]),
        "worst_day": float(r.min()),
    }
