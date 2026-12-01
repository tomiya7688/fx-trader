# ruff: noqa: E501
# {
#   "責務": {"measures": "予測の質の指標。自信別の正解率、較正(十分位・Brier・ECE・傾き)、情報係数(IC・順位IC・減衰)"},
#   "補足": ["確率pは『上がる確率』または『その向きが当たる確率』。呼び出し側が結果(0/1)と対にします"]
# }
from math import ceil

import numpy as np

from fx_trader.analysis.core import pearson, spearman

COVERAGES = (1.0, 0.5, 0.2, 0.1, 0.05, 0.02)


# {
#   "責務": {"accuracy_by_coverage": "自信の高い順に上位 c の割合だけ取った時の正解率と(あれば)費用後の平均損益を返す"},
#   "引数": {"conf": "自信(大きいほど強い)", "correct": "当たりなら1", "net": "費用後損益bp(任意)", "coverages": "割合の並び"},
#   "戻り値": {"rows": "coverage, n, accuracy, net_mean_bp を持つ辞書の配列"}
# }
def accuracy_by_coverage(conf, correct, net=None, coverages=COVERAGES) -> list[dict]:
    conf = np.asarray(conf, dtype=float)
    correct = np.asarray(correct, dtype=float)
    ok = np.isfinite(conf) & np.isfinite(correct)
    order = np.argsort(-conf[ok], kind="stable")
    c = correct[ok][order]
    nt = None if net is None else np.asarray(net, dtype=float)[ok][order]
    rows = []
    for cov in coverages:
        k = max(1, ceil(cov * len(c))) if len(c) else 0
        if k == 0:
            rows.append(
                {"coverage": cov, "n": 0, "accuracy": float("nan"), "net_mean_bp": float("nan")}
            )
            continue
        rows.append({
            "coverage": cov, "n": int(k), "accuracy": float(c[:k].mean()),
            "net_mean_bp": float(nt[:k].mean()) if nt is not None else float("nan"),
        })  # fmt: skip
    return rows


# {
#   "責務": {"calibration_slope": "結果を logit(p) で説明するロジスティック回帰の傾きと切片を返す(1が理想)"},
#   "処理": ["pを(1e-6,1-1e-6)に切る", "ニュートン法を最大30回"],
#   "引数": {"p": "確率", "o": "結果0/1"},
#   "戻り値": {"result": "(傾き, 切片)。結果が全部同じならnan"}
# }
def calibration_slope(p, o) -> tuple[float, float]:
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    o = np.asarray(o, dtype=float)
    if len(o) < 10 or o.min() == o.max():
        return (float("nan"), float("nan"))
    x = np.log(p / (1 - p))
    X = np.stack([np.ones_like(x), x], 1)
    b = np.array([0.0, 1.0])
    for _ in range(30):
        mu = 1 / (1 + np.exp(-(X @ b)))
        w = mu * (1 - mu) + 1e-12
        H = X.T @ (X * w[:, None]) + 1e-9 * np.eye(2)
        step = np.linalg.solve(H, X.T @ (o - mu))
        b = b + step
        if np.abs(step).max() < 1e-9:
            break
    return (float(b[1]), float(b[0]))


# {
#   "責務": {"calibration": "較正を測る。予測確率を件数が等しい十分位に分け、予測の平均と実際の率、Brier、ECE、傾きを返す"},
#   "引数": {"p": "予測確率", "o": "結果0/1", "bins": "分割数(既定10)"},
#   "戻り値": {"result": "deciles(分位ごとの n, p_mean, rate)、brier、ece、slope、intercept、n"}
# }
def calibration(p, o, bins: int = 10) -> dict:
    p = np.asarray(p, dtype=float)
    o = np.asarray(o, dtype=float)
    m = np.isfinite(p) & np.isfinite(o)
    p, o = p[m], o[m]
    n = len(p)
    if n < bins:
        return {
            "n": n,
            "deciles": [],
            "brier": float("nan"),
            "ece": float("nan"),
            "slope": float("nan"),
            "intercept": float("nan"),
        }
    order = np.argsort(p, kind="stable")
    rows, ece = [], 0.0
    for idx in np.array_split(order, bins):
        pm, r = float(p[idx].mean()), float(o[idx].mean())
        rows.append({"n": int(len(idx)), "p_mean": pm, "rate": r})
        ece += len(idx) / n * abs(pm - r)
    slope, icpt = calibration_slope(p, o)
    return {
        "n": n,
        "deciles": rows,
        "brier": float(((p - o) ** 2).mean()),
        "ece": float(ece),
        "slope": slope,
        "intercept": icpt,
    }


# {
#   "責務": {"information_coefficient": "予測(p-0.5)と先のリターンの、ピアソン相関(IC)と順位相関(順位IC)を返す"},
#   "引数": {"p": "上がる確率", "y": "先のリターン"},
#   "戻り値": {"result": "ic, rank_ic, n"}
# }
def information_coefficient(p, y) -> dict:
    p = np.asarray(p, dtype=float)
    return {"ic": pearson(p - 0.5, y), "rank_ic": spearman(p, y), "n": int(len(p))}


# {
#   "責務": {"ic_decay": "予測から m 行遅れて始まる先のリターンとの順位ICを、同じ銘柄の中で測り、予測の効きの減衰を返す"},
#   "引数": {"p": "確率(銘柄・時刻順)", "y": "結果", "s": "銘柄", "step_ms": "1行の間隔", "lags": "行数の並び"},
#   "戻り値": {"rows": "lag_rows, lag_min, rank_ic の辞書の配列"}
# }
def ic_decay(p, y, s, step_ms: int, lags=(0, 1, 2, 4, 8, 16)) -> list[dict]:
    p = np.asarray(p, dtype=float)
    y = np.asarray(y, dtype=float)
    s = np.asarray(s)
    out = []
    for m in lags:
        if m >= len(p):
            continue
        a, b = p[: len(p) - m], y[m:]
        same = s[: len(p) - m] == s[m:]
        out.append(
            {
                "lag_rows": int(m),
                "lag_min": float(m * step_ms / 60_000),
                "rank_ic": spearman(a[same], b[same]),
            }
        )
    return out
