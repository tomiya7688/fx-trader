# {
#   "責務": {"metrics": "日の損益の系列から、日の勝率とその信頼区間、日のシャープ、最悪の日、最大ドローダウンを測る"},
#   "補足": [
#     "日の勝率は、稼働した日のうち、その日の合計が正の日の割合です(取引の無い日は数えません)",
#     "日の勝率w(正規近似)に必要な日のシャープは Φ^-1(w) です。80%で約0.84です"
#   ]
# }
from collections.abc import Mapping
from statistics import NormalDist
from typing import Any

import numpy as np


# {
#   "責務": {"required_sharpe": "日の勝率の目標に必要な、日の損益の平均÷標準偏差(正規近似)を返す"},
#   "引数": {"win_rate": "目標の日の勝率(0〜1)"},
#   "戻り値": {"sharpe": "必要な日のシャープ"}
# }
def required_sharpe(win_rate: float) -> float:
    return NormalDist().inv_cdf(win_rate)


# {
#   "責務": {"wilson": "割合のWilson信頼区間を返す(日の勝率の不確かさ)"},
#   "引数": {"wins": "勝った日数", "n": "稼働日数", "z": "区間の幅(既定1.96)"},
#   "戻り値": {"interval": "(下限, 上限)"}
# }
def wilson(wins: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 1.0)
    p = wins / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (float(c - h), float(c + h))


# {
#   "責務": {"daily_metrics": "稼働日の損益から、統合の評価の指標を出す"},
#   "引数": {"pnl": "日の損益(bp)", "active": "その日に建てたか(Falseの日は数えない)"},
#   "戻り値": {"metrics": "days、win_rate、win_low、win_high、mean_bp、sharpe、worst_bp、max_dd_bp、profit_factor、abstain_days"}
# }
def daily_metrics(pnl, active) -> dict[str, Any]:
    pnl = np.asarray(pnl, dtype=float)
    act = np.asarray(active, dtype=bool)
    x = pnl[act]
    n = len(x)
    if n == 0:
        return {
            "days": 0, "abstain_days": int((~act).sum()), "win_rate": None, "win_low": None,
            "win_high": None, "mean_bp": None, "sharpe": None, "worst_bp": None,
            "max_dd_bp": None, "profit_factor": None,
        }  # fmt: skip
    wins = int((x > 0).sum())
    lo, hi = wilson(wins, n)
    eq = np.cumsum(x)
    dd = float((np.maximum.accumulate(eq) - eq).max())
    loss = -x[x < 0].sum()
    return {
        "days": n, "abstain_days": int((~act).sum()), "win_rate": wins / n, "win_low": lo,
        "win_high": hi, "mean_bp": float(x.mean()), "sharpe": float(x.mean() / (x.std() + 1e-12)),
        "worst_bp": float(x.min()), "max_dd_bp": dd,
        "profit_factor": float(x[x > 0].sum() / loss) if loss > 0 else None,
    }  # fmt: skip


# {
#   "責務": {"block_bootstrap_win": "日の勝率を、連続する日のまとまりで再抽出して区間を出す(日の相関に強い)"},
#   "引数": {"x": "稼働日の損益", "block": "まとまりの長さ", "runs": "回数", "seed": "乱数の種"},
#   "戻り値": {"interval": "(5%点, 95%点)"}
# }
def block_bootstrap_win(x, block: int = 5, runs: int = 2000, seed: int = 0) -> tuple[float, float]:
    x = np.asarray(x, dtype=float)
    n = len(x)
    if n < block * 2:
        return (0.0, 1.0)
    rng = np.random.default_rng(seed)
    nb = int(np.ceil(n / block))
    starts = rng.integers(0, n - block + 1, size=(runs, nb))
    idx = (starts[:, :, None] + np.arange(block)).reshape(runs, -1)[:, :n]
    w = (x[idx] > 0).mean(1)
    return (float(np.quantile(w, 0.05)), float(np.quantile(w, 0.95)))


# {
#   "責務": {"format_row": "指標を1行の日本語にする"},
#   "引数": {"name": "表の見出し", "m": "daily_metricsの結果"},
#   "戻り値": {"line": "1行の文字列"}
# }
def format_row(name: str, m: Mapping[str, Any]) -> str:
    if not m["days"]:
        return f"{name}: 稼働日なし(見送り{m['abstain_days']}日)"
    pf = "-" if m["profit_factor"] is None else f"{m['profit_factor']:.2f}"
    return (
        f"{name}: 稼働{m['days']}日 日勝率{m['win_rate'] * 100:.1f}%"
        f"(95%区間{m['win_low'] * 100:.0f}〜{m['win_high'] * 100:.0f}%) 平均{m['mean_bp']:+.1f}bp/日 "
        f"日シャープ{m['sharpe']:+.2f} 最悪{m['worst_bp']:+.0f} 最大DD{m['max_dd_bp']:.0f} PF{pf} "
        f"見送り{m['abstain_days']}日"
    )


# {
#   "責務": {"recent_windows": "全期間と、直近の窓(日数)ごとの指標を返す(古い期間と今の差を見落とさないため)"},
#   "引数": {"pnl": "日損益", "active": "稼働の印", "windows": "直近の日数の一覧"},
#   "戻り値": {"rows": "{名前: daily_metrics}。窓は全体の日の位置で数える"}
# }
def recent_windows(pnl, active, windows=(90, 180, 365)) -> dict[str, Any]:
    pnl = np.asarray(pnl, dtype=float)
    act = np.asarray(active, dtype=bool)
    out = {"全期間": daily_metrics(pnl, act)}
    for w in windows:
        if len(pnl) > w:
            out[f"直近{w}日"] = daily_metrics(pnl[-w:], act[-w:])
    return out


# {
#   "責務": {"extended_metrics": "日損益から、日勝率や日シャープ以外の指標も一緒に出す(1つの指標で選ばない)"},
#   "処理": [
#     "ソルティノ(下側の標準偏差)、CVaR5%(最悪5%の日の平均)、歪度、尖度、テール比(上位5%÷下位5%の大きさ)",
#     "潰瘍指数(ドローダウンの二乗平均の平方根)、カルマー(平均÷最大ドローダウン)、勝ち日と負け日の平均の比",
#     "日損益の1次の自己相関、最長の連敗日数、前半と後半の平均の符号の一致"
#   ],
#   "引数": {"pnl": "稼働日の損益"},
#   "戻り値": {"metrics": "指標の辞書。日数が足りなければ空"}
# }
def extended_metrics(pnl) -> dict[str, Any]:
    x = np.asarray(pnl, dtype=float)
    n = len(x)
    if n < 10:
        return {}
    sd = x.std() + 1e-12
    down = np.sqrt(np.mean(np.minimum(x, 0.0) ** 2)) + 1e-12
    q5, q95 = np.quantile(x, [0.05, 0.95])
    tail = x[x <= q5]
    eq = np.cumsum(x)
    dd = np.maximum.accumulate(eq) - eq
    z = (x - x.mean()) / sd
    wins, losses = x[x > 0], x[x < 0]
    run = best = 0
    for v in x:
        run = run + 1 if v <= 0 else 0
        best = max(best, run)
    half = n // 2
    return {
        "sortino": float(x.mean() / down),
        "cvar5_bp": float(tail.mean()),
        "skew": float((z**3).mean()),
        "kurtosis": float((z**4).mean()),
        "tail_ratio": float(abs(q95) / (abs(q5) + 1e-12)),
        "ulcer_bp": float(np.sqrt(np.mean(dd**2))),
        "calmar": float(x.mean() * n / (dd.max() + 1e-12)),
        "win_loss_ratio": float(wins.mean() / abs(losses.mean()))
        if len(wins) and len(losses)
        else None,
        "autocorr1": float(np.corrcoef(x[:-1], x[1:])[0, 1]) if n > 3 else 0.0,
        "max_losing_streak": int(best),
        "halves_agree": bool(np.sign(x[:half].mean()) == np.sign(x[half:].mean())),
    }
