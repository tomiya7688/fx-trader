# {
#   "責務": {"rules": "ルール探索(サブグループ発見)。特徴の両端(下位・上位20%)を項目にして、1つ・2つの条件の組すべてを総当たりで測る"},
#   "補足": [
#     "項目は『特徴fが下位20%』『特徴fが上位20%』の2つ。2条件の組は、行列積で全組の件数と先の損益の合計を一度に出す",
#     "試した数 = 項目数の組合せ(2条件)×目標数。日の相関を除いた検証は validate.evaluate で行う"
#   ]
# }
import numpy as np
from scipy.stats import rankdata


# {
#   "責務": {"make_items": "特徴を順位にして、両端の項目(行×項目の0/1)と項目名を作る"},
#   "引数": {"X": "特徴(行×特徴)", "names": "特徴名", "edge": "端の割合", "min_rows": "有効な行の下限"},
#   "戻り値": {"A": "float32の行列", "item_names": "項目名"}
# }
def make_items(X: np.ndarray, names: list, edge: float = 0.2, min_rows: int = 20000):
    cols, nm = [], []
    for j in range(X.shape[1]):
        col = X[:, j]
        ok = np.isfinite(col)
        if ok.sum() < min_rows or np.unique(col[ok][:50000]).size < 8:
            continue
        r = np.full(len(col), 0.5)
        r[ok] = rankdata(col[ok]) / ok.sum()
        cols.append((r <= edge) & ok)
        nm.append(f"{names[j]}<=P{int(edge * 100)}")
        cols.append((r >= 1 - edge) & ok)
        nm.append(f"{names[j]}>=P{int((1 - edge) * 100)}")
    return np.column_stack(cols).astype(np.float32), nm


# {
#   "責務": {"pair_stats": "全項目の1条件と2条件の、件数と先の損益の合計・2乗和を出す"},
#   "引数": {"A": "項目行列(行×項目)", "y": "先の損益(行、欠けは0にして渡す)", "valid": "yが有効な行"},
#   "戻り値": {"n": "項目×項目の件数", "s": "項目×項目の合計", "q": "項目×項目の2乗和"}
# }
def pair_stats(A: np.ndarray, y: np.ndarray, valid: np.ndarray):
    v = valid.astype(np.float32)
    Av = A * v[:, None]
    n = Av.T @ A
    s = (A * (y * v)[:, None]).T @ A
    q = (A * (y * y * v)[:, None]).T @ A
    return n.astype(np.float64), s.astype(np.float64), q.astype(np.float64)


# {
#   "責務": {"pair_t": "件数・合計・2乗和から、平均が0かのt値を出す(行が独立と仮定した甘い値。選抜用で、最終判定は日でまとめる)"},
#   "引数": {"n,s,q": "pair_statsの結果", "cost": "往復費用(bp)。符号は後で決めるので、|平均|-費用で見る"},
#   "戻り値": {"mean": "平均", "t": "t値"}
# }
def pair_t(n, s, q):
    with np.errstate(all="ignore"):
        m = s / n
        var = q / n - m * m
        t = m / np.sqrt(var / n)
    return m, t


# {
#   "責務": {"rule_position": "項目の組(1つまたは2つ)から、位置(符号×該当)を作る"},
#   "引数": {"A": "項目行列", "idx": "項目の添字の列", "sign": "+1か-1"},
#   "戻り値": {"pos": "位置"}
# }
def rule_position(A: np.ndarray, idx: tuple, sign: float) -> np.ndarray:
    m = np.ones(A.shape[0], dtype=bool)
    for i in idx:
        m &= A[:, i] > 0
    return np.where(m, sign, 0.0)
