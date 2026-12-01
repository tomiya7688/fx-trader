# {
#   "責務": {"stats": "探索の多重検定(Bonferroni、FDR)、日でまとめたt値、試した数の記録を持つ"},
#   "補足": [
#     "試した数は data/discovery/trials.jsonl に1行ずつ追記する。全探索の合計がBonferroniの分母",
#     "日の中の行は強く相関する(同じ日の他の銘柄・時間)ので、t値は日ごとに足した値で出す"
#   ]
# }
import json
import time
from pathlib import Path

import numpy as np
from scipy import stats as st

_TRIALS = Path(__file__).resolve().parents[3] / "data" / "discovery" / "trials.jsonl"


# {
#   "責務": {"record_trials": "探索で試した数を記録する"},
#   "引数": {"kind": "探索の種類", "n": "試した数(式・規則・特徴・組合せの数)", "note": "補足"},
#   "副作用": {"ファイル": "trials.jsonl に追記"}
# }
def record_trials(kind: str, n: int, note: str = "") -> None:
    _TRIALS.parent.mkdir(parents=True, exist_ok=True)
    with _TRIALS.open("a", encoding="utf-8") as f:
        f.write(
            json.dumps(
                {"t": time.strftime("%Y-%m-%dT%H:%M:%S"), "kind": kind, "n": int(n), "note": note},
                ensure_ascii=False,
            )
            + "\n"
        )


# {
#   "責務": {"total_trials": "記録した試した数の、種類ごとと合計"},
#   "戻り値": {"by_kind": "dict", "total": "int"}
# }
def total_trials() -> tuple[dict, int]:
    by: dict = {}
    if _TRIALS.exists():
        for ln in _TRIALS.read_text(encoding="utf-8").splitlines():
            r = json.loads(ln)
            by[r["kind"]] = by.get(r["kind"], 0) + r["n"]
    return by, sum(by.values())


# {
#   "責務": {"day_sums": "行ごとの値を、日ごとに足す(列ごと)"},
#   "引数": {"v": "行×(列)の値(欠けは0として足す)", "day": "行の日番号"},
#   "戻り値": {"sums": "日×(列)", "ud": "日の一覧"}
# }
def day_sums(v: np.ndarray, day: np.ndarray):
    ud, inv = np.unique(day, return_inverse=True)
    if v.ndim == 1:
        return np.bincount(inv, weights=np.nan_to_num(v), minlength=len(ud)), ud
    out = np.zeros((len(ud), v.shape[1]))
    np.add.at(out, inv, np.nan_to_num(v))
    return out, ud


# {
#   "責務": {"day_t": "日ごとの損益の平均が0かのt値(日の値は、行の損益を日ごとに足した値)"},
#   "引数": {"pnl": "行の損益(bp)", "day": "日番号", "all_days": "全期間の日の一覧(取引の無い日を0として数える)"},
#   "戻り値": {"mean_day": "日の平均", "t": "t値", "n_days": "日数"}
# }
def day_t(pnl: np.ndarray, day: np.ndarray, all_days: np.ndarray | None = None):
    s, ud = day_sums(pnl, day)
    if all_days is not None:
        full = np.zeros(len(all_days))
        full[np.searchsorted(all_days, ud)] = s
        s = full
    n = len(s)
    sd = s.std(ddof=1) if n > 2 else np.nan
    return float(s.mean()), float(s.mean() / (sd / np.sqrt(n))) if sd and sd > 0 else 0.0, n


# {
#   "責務": {"bonferroni_z": "試した数nでの片側の有意水準(0.05)に対応するz値"},
#   "引数": {"n": "試した数", "alpha": "水準"},
#   "戻り値": {"z": "z値"}
# }
def bonferroni_z(n: int, alpha: float = 0.05) -> float:
    return float(st.norm.isf(alpha / max(n, 1)))


# {
#   "責務": {"bh_fdr": "Benjamini-Hochbergで、FDR水準qで棄却するp値の印を返す"},
#   "引数": {"p": "p値の配列", "q": "FDR水準"},
#   "戻り値": {"reject": "bool配列", "padj": "調整後p値"}
# }
def bh_fdr(p: np.ndarray, q: float = 0.05):
    p = np.asarray(p, dtype=float)
    n = len(p)
    order = np.argsort(p)
    ranked = p[order] * n / (np.arange(n) + 1)
    adj = np.minimum.accumulate(ranked[::-1])[::-1]
    padj = np.empty(n)
    padj[order] = np.minimum(adj, 1.0)
    return padj <= q, padj


# {
#   "責務": {"winsor": "外れ値を分位で切る(行の損益の裾の影響を抑える)"},
#   "引数": {"y": "配列", "q": "片側の分位"},
#   "戻り値": {"y2": "切った配列"}
# }
def winsor(y: np.ndarray, q: float = 0.001) -> np.ndarray:
    lo, hi = np.nanquantile(y, [q, 1 - q])
    return np.clip(y, lo, hi)
