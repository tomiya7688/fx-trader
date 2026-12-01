# {
#   "責務": {"criteria": "手法・版・銘柄・流れの評価、選択、採用、重み付けに使う、複数指標の計算と集約の共通部品"},
#   "補足": [
#     "利用者の指定(docs/requirements.md 項9): 1つの指標だけで決めない。必須条件(足切り)、パレート前線、順位の集約、重みづけ合成を使う",
#     "日損益の指標は integration.metrics の daily_metrics と extended_metrics を再利用する",
#     "指標の行列は『行=候補、列=指標』で、全て大きいほど良い向きにそろえる。nanは最下位として扱う"
#   ]
# }
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from statistics import NormalDist
from typing import Any

import numpy as np

from fx_trader.integration.metrics import daily_metrics, extended_metrics

# 既定の指標の組。向きは全て大きいほど良い(最大DDや費用感度は負の値にして渡す)
DEFAULT_COLUMNS = ("mean_bp", "win_low", "sharpe", "sortino", "neg_cvar_bp", "neg_dd_bp")


# {
#   "責務": {"pnl_metrics": "日損益から、期待値・日勝率とWilson下限・日シャープ・ソルティノ・CVaR・最大DD・損益の比・前半後半と直近の一致・標本数を1つの辞書で返す"},
#   "処理": [
#     "daily_metrics(日勝率、下限、シャープ、最悪、最大DD、PF)と extended_metrics(ソルティノ、CVaR、勝敗の比、前半後半)を合わせる",
#     "直近の窓(全体の4分の1以上かつ5日以上)の平均の符号が全体と同じかを recent_agrees に入れる",
#     "選択用の列を作る: neg_cvar_bp、neg_dd_bp(大きいほど良い向き)"
#   ],
#   "引数": {"pnl": "稼働日の損益(bp)", "recent_share": "直近の窓の割合(既定0.25)"},
#   "戻り値": {"metrics": "指標の辞書。n(標本数)が0なら空の指標。日数10未満は拡張指標を含まない(nan扱い)"}
# }
def pnl_metrics(pnl, *, recent_share: float = 0.25) -> dict[str, Any]:
    x = np.asarray(pnl, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    base = daily_metrics(x, np.ones(n, dtype=bool))
    out: dict[str, Any] = {"n": n} | base
    out |= extended_metrics(x)
    out["neg_cvar_bp"] = -out["cvar5_bp"] if "cvar5_bp" in out else None
    out["neg_dd_bp"] = -base["max_dd_bp"] if base["max_dd_bp"] is not None else None
    # 直近の窓の平均の符号が、全体と合うか
    window = max(5, int(n * recent_share))
    if n >= window * 2:
        out["recent_agrees"] = bool(np.sign(x[-window:].mean()) == np.sign(x.mean()))
    return out


# {
#   "責務": {"_recalibration_slope": "結果を対数オッズにロジスティック回帰(ニュートン法)した傾きを返す"},
#   "引数": {"logit": "予測の対数オッズ", "y": "結果(0/1)"},
#   "戻り値": {"slope": "傾き。対数オッズが一定、または結果が片方だけならNone"}
# }
def _recalibration_slope(logit: np.ndarray, y: np.ndarray) -> float | None:
    if logit.std() == 0 or y.min() == y.max():
        return None
    beta = np.array([0.0, 1.0])
    x = np.column_stack([np.ones(len(logit)), logit])
    for _ in range(25):
        q = 1 / (1 + np.exp(-np.clip(x @ beta, -30, 30)))
        w = np.maximum(q * (1 - q), 1e-9)
        step = np.linalg.solve(x.T @ (x * w[:, None]) + 1e-9 * np.eye(2), x.T @ (y - q))
        beta = beta + step
        if np.abs(step).max() < 1e-8:
            break
    return float(beta[1])


# {
#   "責務": {"calibration_metrics": "確率予測の較正の指標(Brier、ECE、傾き)と、正解率・自信別の正解率を返す"},
#   "処理": [
#     "Brier=(確率-結果)^2の平均、ECE=確率の等幅の箱ごとの|平均確率-実現率|の件数加重平均",
#     "傾き=結果を確率の対数オッズにロジスティック回帰した傾き(1が較正済み)",
#     "正解率=確率0.5を境にした的中、自信別=確率が0.5から離れた上位半分の正解率"
#   ],
#   "引数": {"probability": "上がる確率(0〜1)", "outcome": "実際に上がったか(0/1)", "bins": "ECEの箱の数"},
#   "戻り値": {"metrics": "brier、ece、slope、accuracy、confident_accuracy、n。nが5未満なら空の値"}
# }
def calibration_metrics(probability, outcome, *, bins: int = 10) -> dict[str, Any]:
    p = np.asarray(probability, dtype=float)
    y = np.asarray(outcome, dtype=float)
    ok = np.isfinite(p) & np.isfinite(y)
    p, y = np.clip(p[ok], 1e-6, 1 - 1e-6), y[ok]
    n = len(p)
    if n < 5:
        return {"n": n, "brier": None, "ece": None, "slope": None, "accuracy": None,
                "confident_accuracy": None}  # fmt: skip
    edges = np.minimum((p * bins).astype(int), bins - 1)
    ece = 0.0
    for b in range(bins):
        m = edges == b
        if m.any():
            ece += m.mean() * abs(p[m].mean() - y[m].mean())
    logit = np.log(p / (1 - p))
    slope = _recalibration_slope(logit, y)
    hit = (p > 0.5) == (y > 0.5)
    far = np.abs(p - 0.5)
    top = far >= np.median(far)
    return {
        "n": n, "brier": float(((p - y) ** 2).mean()), "ece": float(ece), "slope": slope,
        "accuracy": float(hit.mean()),
        "confident_accuracy": float(hit[top].mean()) if top.any() else None,
    }  # fmt: skip


# {
#   "責務": {"max_abs_correlation": "候補の日損益と、他の流れの日損益との相関の最大絶対値を返す(重複の目安)"},
#   "引数": {"pnl": "候補の日損益", "others": "他の流れの日損益の一覧(同じ長さの日で並べたもの)"},
#   "戻り値": {"corr": "最大の|相関|。比べられなければ0"}
# }
def max_abs_correlation(pnl, others: Sequence[Sequence[float]]) -> float:
    x = np.asarray(pnl, dtype=float)
    best = 0.0
    for other in others:
        y = np.asarray(other, dtype=float)
        if len(y) != len(x) or len(x) < 3 or x.std() == 0 or y.std() == 0:
            continue
        best = max(best, abs(float(np.corrcoef(x, y)[0, 1])))
    return best


# {
#   "責務": {"cost_sensitivity": "往復の費用や約定の遅れで1取引あたりの損益がbp単位で減る時の、平均損益の残りを返す"},
#   "引数": {"mean_bp": "1取引の費用後の平均(bp)", "extra_cost_bp": "追加の費用または遅れの損失(bp)"},
#   "戻り値": {"stressed_bp": "追加後の平均。プラスなら費用・遅れに耐える"}
# }
def cost_sensitivity(mean_bp: float, extra_cost_bp: float) -> float:
    return float(mean_bp - extra_cost_bp)


# {
#   "責務": {"mean_significance": "平均が0より大きいことの片側p値を、検定の数で補正して返す"},
#   "処理": ["t値=平均÷(標準偏差÷√n)を正規近似でp値にし、検定の数(試した候補数)を掛ける(Bonferroni、1で頭打ち)"],
#   "引数": {"pnl": "日損益", "tests": "同時に試した候補の数"},
#   "戻り値": {"p": "補正後のp値。標本が3未満なら1"}
# }
def mean_significance(pnl, tests: int = 1) -> float:
    x = np.asarray(pnl, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) < 3 or x.std(ddof=1) == 0:
        return 1.0
    t = x.mean() / (x.std(ddof=1) / math.sqrt(len(x)))
    return float(min(1.0, (1 - NormalDist().cdf(t)) * max(1, tests)))


# {
#   "責務": {"passes_gate": "必須条件(足切り)を満たすかを返す: 標本数の下限と、補正後の有意性"},
#   "処理": ["n が min_n 以上、かつ(alpha が指定されたら)補正後p値が alpha 以下を要求する", "足切りは合成や順位の前に使い、満たさない候補は選ばない"],
#   "引数": {"pnl": "日損益", "min_n": "標本数の下限", "alpha": "補正後p値の上限。Noneは有意性を問わない", "tests": "試した候補数"},
#   "戻り値": {"ok": "通ったか"}
# }
def passes_gate(pnl, *, min_n: int, alpha: float | None = None, tests: int = 1) -> bool:
    x = np.asarray(pnl, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) < min_n:
        return False
    return alpha is None or mean_significance(x, tests) <= alpha


# {
#   "責務": {"to_matrix": "行ごとの指標の辞書から、指定の列の行列を作る。欠けた値と非有限の値はnanにする"},
#   "引数": {"rows": "指標の辞書の並び", "columns": "列の名前"},
#   "戻り値": {"matrix": "行数×列数のfloat配列"}
# }
def to_matrix(rows: Sequence[Mapping[str, Any]], columns: Sequence[str]) -> np.ndarray:
    out = np.full((len(rows), len(columns)), np.nan)
    for i, row in enumerate(rows):
        for j, name in enumerate(columns):
            value = row.get(name)
            if value is not None and np.isfinite(value):
                out[i, j] = float(value)
    return out


# {
#   "責務": {"pareto_front": "どの列でも劣らず、1列以上で勝つ候補がない行(パレート前線)の印を返す"},
#   "引数": {"matrix": "行=候補、列=指標(大きいほど良い)。nanは最悪として扱う"},
#   "戻り値": {"front": "前線ならTrueの配列"}
# }
def pareto_front(matrix) -> np.ndarray:
    m = np.nan_to_num(np.asarray(matrix, dtype=float), nan=-np.inf)
    front = np.ones(len(m), dtype=bool)
    for i in range(len(m)):
        dominated = (m >= m[i]).all(axis=1) & (m > m[i]).any(axis=1)
        front[i] = not dominated.any()
    return front


# {
#   "責務": {"column_ranks": "列ごとの順位(1が最良。同値は平均順位。nanは最下位)を返す"},
#   "引数": {"matrix": "行=候補、列=指標(大きいほど良い)"},
#   "戻り値": {"ranks": "行列と同じ形の順位"}
# }
def column_ranks(matrix) -> np.ndarray:
    m = np.nan_to_num(np.asarray(matrix, dtype=float), nan=-np.inf)
    ranks = np.empty_like(m)
    for j in range(m.shape[1]):
        col = m[:, j]
        ranks[:, j] = [(col > v).sum() + ((col == v).sum() + 1) / 2 for v in col]
    return ranks


# {
#   "責務": {"borda_score": "順位の集約(Borda): 列ごとの順位から、候補ごとの点(大きいほど良い)を返す"},
#   "処理": ["点=(候補数-順位)の列の(重み付き)平均。重みなしは均等"],
#   "引数": {"matrix": "行=候補、列=指標", "weights": "列の重み。Noneは均等"},
#   "戻り値": {"score": "候補ごとの点"}
# }
def borda_score(matrix, weights=None) -> np.ndarray:
    ranks = column_ranks(matrix)
    w = np.ones(ranks.shape[1]) if weights is None else np.asarray(weights, dtype=float)
    return ((len(ranks) - ranks) * w).sum(axis=1) / w.sum()


# {
#   "責務": {"geometric_rank_score": "順位の幾何平均の逆数を返す(1列だけ極端に悪い候補を強く下げる)"},
#   "引数": {"matrix": "行=候補、列=指標", "weights": "列の重み。Noneは均等"},
#   "戻り値": {"score": "大きいほど良い点"}
# }
def geometric_rank_score(matrix, weights=None) -> np.ndarray:
    ranks = column_ranks(matrix)
    w = np.ones(ranks.shape[1]) if weights is None else np.asarray(weights, dtype=float)
    return -((np.log(ranks) * w).sum(axis=1) / w.sum())


# {
#   "責務": {"weighted_composite": "各列を順位に直して(外れ値に強い)重みを付けて合成する点を返す"},
#   "引数": {"matrix": "行=候補、列=指標", "weights": "列の重み。Noneは均等"},
#   "戻り値": {"score": "0〜1の点。大きいほど良い"}
# }
def weighted_composite(matrix, weights=None) -> np.ndarray:
    n = max(len(matrix), 1)
    return borda_score(matrix, weights) / max(n - 1, 1)


# {
#   "責務": {"select_multi": "足切りを通った候補を、複数指標(パレート前線→Borda順位)で並べ、順に候補の番号を返す"},
#   "処理": [
#     "足切り(keep=False)の候補は最後に回す",
#     "残りでパレート前線を求め、前線の候補を先に、各々Borda点の大きい順に並べる(前線の外も同様に続ける)",
#     "同点は元の並びの順(安定)"
#   ],
#   "引数": {"matrix": "行=候補、列=指標(大きいほど良い)", "keep": "足切りを通ったか(Noneは全て通る)", "weights": "列の重み"},
#   "戻り値": {"order": "良い順の行番号の並び"}
# }
def select_multi(matrix, keep=None, weights=None) -> list[int]:
    m = np.asarray(matrix, dtype=float)
    n = len(m)
    ok = np.ones(n, dtype=bool) if keep is None else np.asarray(keep, dtype=bool)
    idx = np.flatnonzero(ok)
    order: list[int] = []
    if len(idx):
        sub = m[idx]
        front = pareto_front(sub)
        score = borda_score(sub, weights)
        key = sorted(range(len(idx)), key=lambda k: (not front[k], -score[k], k))
        order = [int(idx[k]) for k in key]
    return order + [int(i) for i in np.flatnonzero(~ok)]
