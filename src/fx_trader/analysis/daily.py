# ruff: noqa: E501
# {
#   "責務": {"daily": "日単位の分析。日勝率とWilson区間、日損益の自己相関、日シャープ、最悪の日、ドローダウンの深さ・期間・回復、ブロック再抽出の区間"},
#   "補足": ["日の境界は日本時間7:00。取引の無い日は数えません"]
# }
import numpy as np

from fx_trader.analysis.core import block_bootstrap, day_index, drawdown, group_sum, pearson, wilson


# {
#   "責務": {"daily_series": "取引を取引日ごとに合計し、(日の番号, 損益, 件数)を返す"},
#   "引数": {"ts_ms": "時刻", "net": "費用後損益"},
#   "戻り値": {"result": "(days, pnl, count)"}
# }
def daily_series(ts_ms, net):
    return group_sum(net, day_index(ts_ms))


# {
#   "責務": {"autocorr": "系列のラグ1〜max_lagの自己相関を返す"},
#   "引数": {"x": "系列", "max_lag": "最大のラグ"},
#   "戻り値": {"rho": "ラグ1からの相関の配列(辞書 lag→値)"}
# }
def autocorr(x, max_lag: int = 3) -> dict[int, float]:
    x = np.asarray(x, dtype=float)
    return {
        k: pearson(x[:-k], x[k:]) if len(x) > k + 3 else float("nan") for k in range(1, max_lag + 1)
    }


# {
#   "責務": {"daily_report": "日損益の系列から、日の勝率(Wilson区間・再抽出区間)、シャープ、自己相関、最悪の日、ドローダウンをまとめる"},
#   "引数": {"days": "日の番号(昇順)", "pnl": "日損益bp", "runs": "再抽出の回数", "seed": "乱数の種"},
#   "戻り値": {"result": "指標の辞書"}
# }
def daily_report(days, pnl, runs: int = 1000, seed: int = 0) -> dict:
    d = np.asarray(days, dtype=np.int64)
    x = np.asarray(pnl, dtype=float)
    n = len(x)
    if n == 0:
        return {"n_days": 0}
    wins = int((x > 0).sum())
    lo, hi = wilson(wins, n)
    sd = float(x.std(ddof=1)) if n > 1 else float("nan")
    order = np.argsort(x)[:5]
    wr_lo, wr_hi = block_bootstrap(x, lambda v: float((v > 0).mean()), runs=runs, seed=seed)
    return {
        "n_days": n, "win_rate": wins / n, "win_wilson": [lo, hi], "win_block_ci": [wr_lo, wr_hi],
        "mean": float(x.mean()), "std": sd, "sharpe": float(x.mean() / sd) if sd and sd > 0 else float("nan"),
        "autocorr": autocorr(x), "worst_days": [{"day": int(d[i]), "pnl": float(x[i])} for i in order],
        "best_day": float(x.max()), "drawdown": drawdown(d, x),
    }  # fmt: skip
