# {
#   "責務": {"methods": "関連の測り方の部品。距離相関・相互情報量(KSG)・転送エントロピー・グレンジャー・木とGBMの重要度・順列重要度・SHAP(標本法)・安定性選択"},
#   "補足": [
#     "帰無分布は、目的変数を円環状にずらした(ブロックを保つ)データでの値から作ります。時間の並びの相関を壊さない並べ替えです",
#     "入力の行列は、目的変数が有効な行だけに絞った float64 で、欠損はNaNです(木・GBMはNaNをそのまま扱い、他は中央値で埋めます)"
#   ]
# }
import numpy as np
from scipy import stats
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.feature_selection import mutual_info_regression
from sklearn.linear_model import Lasso

MIN_ROWS = 300


# {
#   "責務": {"fill_median": "列ごとの中央値で欠損を埋める(中央値が無い列は0)"},
#   "引数": {"X": "行列"}, "戻り値": {"Xf": "埋めた行列"}
# }
def fill_median(X: np.ndarray) -> np.ndarray:
    med = np.nanmedian(np.where(np.isfinite(X), X, np.nan), axis=0)
    med = np.nan_to_num(med)
    return np.where(np.isfinite(X), X, med)


# {
#   "責務": {"shift_null": "目的変数を円環状にずらした系列の一覧を返す(自己相関を保った帰無)"},
#   "引数": {"y": "1次元", "k": "個数", "rng": "乱数", "min_shift": "最小のずらし幅"}, "戻り値": {"ys": "k個の配列"}
# }
def shift_null(
    y: np.ndarray, k: int, rng: np.random.Generator, min_shift: int = 60
) -> list[np.ndarray]:
    n = len(y)
    if n < 3 * min_shift:
        return []
    return [np.roll(y, int(rng.integers(min_shift, n - min_shift))) for _ in range(k)]


# {
#   "責務": {"_dcor": "距離相関(標本の2乗版の平方根)。双方の距離行列を二重中心化して求める"},
#   "引数": {"A": "yの二重中心化済み距離行列", "x": "1次元の特徴"}, "戻り値": {"dcor": "0〜1"}
# }
def _dcor(A: np.ndarray, x: np.ndarray, vA: float) -> float:
    b = np.abs(x[:, None] - x[None, :])
    B = b - b.mean(0, keepdims=True) - b.mean(1, keepdims=True) + b.mean()
    vB = (B * B).mean()
    if vA <= 0 or vB <= 0:
        return 0.0
    return float(np.sqrt(max((A * B).mean(), 0) / np.sqrt(vA * vB)))


# {
#   "責務": {"dcor_scan": "候補の特徴ごとに距離相関と、ずらし帰無に対する経験p値を返す"},
#   "処理": ["行を等間隔に最大1500行へ間引く(時間の並びは保つ)", "yの距離行列は1回だけ作る", "帰無はyを6回ずらし、全特徴の値をまとめた分布で経験p値を出す"],
#   "引数": {"Xf": "欠損を埋めた(n×k)", "y": "n", "rng": "乱数"}, "戻り値": {"stat": "k個の距離相関", "p": "k個の経験p値(下限は帰無の個数の逆数)"}
# }
def dcor_scan(
    Xf: np.ndarray, y: np.ndarray, rng: np.random.Generator, max_rows: int = 1500, nulls: int = 6
):
    n = len(y)
    idx = np.linspace(0, n - 1, min(n, max_rows)).astype(int)
    Xs, ys = Xf[idx], y[idx]

    def center(v):
        a = np.abs(v[:, None] - v[None, :])
        return a - a.mean(0, keepdims=True) - a.mean(1, keepdims=True) + a.mean()

    def run(yv):
        A = center(yv)
        vA = (A * A).mean()
        return np.array([_dcor(A, Xs[:, j], vA) for j in range(Xs.shape[1])])

    obs = run(ys)
    null = np.concatenate([run(yn[idx]) for yn in shift_null(y, nulls, rng)] or [np.array([])])
    p = (
        np.array([(1 + (null >= o).sum()) / (1 + len(null)) for o in obs])
        if len(null)
        else np.full(len(obs), np.nan)
    )
    return obs, p


# {
#   "責務": {"ksg_mi_scan": "候補の特徴ごとにKSG型の相互情報量(近傍数3)と、ずらし帰無に対する経験p値を返す"},
#   "補足": ["sklearn.feature_selection.mutual_info_regression はKSG推定量(Kraskov-Stoegbauer-Grassberger)を使う"],
#   "引数": {"Xf": "n×k", "y": "n", "rng": "乱数", "max_rows": "最大行数(等間隔に間引く)", "nulls": "帰無の個数"},
#   "戻り値": {"stat": "k個のMI(nats)", "p": "k個の経験p値"}
# }
def ksg_mi_scan(
    Xf: np.ndarray, y: np.ndarray, rng: np.random.Generator, max_rows: int = 2000, nulls: int = 4
):
    n = len(y)
    idx = np.linspace(0, n - 1, min(n, max_rows)).astype(int)
    Xs, ys = Xf[idx], y[idx]
    seed = int(rng.integers(1 << 30))
    obs = mutual_info_regression(Xs, ys, n_neighbors=3, random_state=seed)
    null = []
    for yn in shift_null(y, nulls, rng):
        null.append(mutual_info_regression(Xs, yn[idx], n_neighbors=3, random_state=seed))
    null = np.concatenate(null) if null else np.array([])
    p = (
        np.array([(1 + (null >= o).sum()) / (1 + len(null)) for o in obs])
        if len(null)
        else np.full(len(obs), np.nan)
    )
    return obs, p


# {
#   "責務": {"_te_stat": "3分位に区切った特徴xと目的変数yの、条件付き相互情報量 I(y_t ; x_t | y_{t-1}) (転送エントロピーの1次の版)"},
#   "引数": {"xb": "xの3値", "yb": "yの3値", "yl": "y_{t-1}の3値"}, "戻り値": {"te": "nats"}
# }
def _te_stat(xb: np.ndarray, yb: np.ndarray, yl: np.ndarray) -> float:
    n = len(xb)
    c = np.bincount(xb * 9 + yb * 3 + yl, minlength=27).reshape(3, 3, 3).astype(float) / n
    pyl = c.sum((0, 1))
    pxyl = c.sum(1)
    pyyl = c.sum(0)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = c * np.log(c * pyl[None, None, :] / (pxyl[:, None, :] * pyyl[None, :, :]))
    return float(np.nansum(t))


# {
#   "責務": {"_tercile": "1次元を3分位の整数(0,1,2)にする。同値が多い時も、順位で分ける"}, "引数": {"v": "1次元"}, "戻り値": {"b": "整数配列"}
# }
def _tercile(v: np.ndarray) -> np.ndarray:
    r = stats.rankdata(v, method="ordinal")
    return np.minimum((3 * (r - 1) // len(v)).astype(int), 2)


# {
#   "責務": {"te_scan": "候補の特徴ごとに転送エントロピー(特徴x→目的変数y、yの1日前で条件づけ)と、円環ずらしの帰無に対する経験p値を返す"},
#   "引数": {"Xf": "n×k(時間順)", "y": "n(時間順)", "rng": "乱数", "nulls": "帰無の個数"}, "戻り値": {"stat": "TE", "p": "経験p値"}
# }
def te_scan(Xf: np.ndarray, y: np.ndarray, rng: np.random.Generator, nulls: int = 100):
    yb, yl = _tercile(y[1:]), _tercile(y[:-1])
    xb = np.stack([_tercile(Xf[1:, j]) for j in range(Xf.shape[1])], axis=1)
    obs = np.array([_te_stat(xb[:, j], yb, yl) for j in range(xb.shape[1])])
    shifts = [int(rng.integers(60, len(yb) - 60)) for _ in range(nulls)] if len(yb) > 200 else []
    null = np.array(
        [
            [_te_stat(xb[:, j], np.roll(yb, s), np.roll(yl, s)) for j in range(xb.shape[1])]
            for s in shifts
        ]
    ).ravel()
    p = (
        np.array([(1 + (null >= o).sum()) / (1 + len(null)) for o in obs])
        if len(null)
        else np.full(len(obs), np.nan)
    )
    return obs, p


# {
#   "責務": {"granger_scan": "候補の特徴ごとに、y_t を y_{t-1},y_{t-2} で説明する式に x_t,x_{t-1} を足した時のF検定のp値を返す"},
#   "補足": ["特徴x_tは既に『t-1日までの情報』なので、x_tを含める。完全な行だけを使う"],
#   "引数": {"Xf": "n×k(時間順)", "y": "n"}, "戻り値": {"stat": "F値", "p": "p値"}
# }
def granger_scan(Xf: np.ndarray, y: np.ndarray):
    n = len(y)
    base = np.column_stack([np.ones(n - 2), y[1:-1], y[:-2]])
    yy = y[2:]
    rss0 = float(((yy - base @ np.linalg.lstsq(base, yy, rcond=None)[0]) ** 2).sum())
    Fs, ps = [], []
    for j in range(Xf.shape[1]):
        full = np.column_stack([base, Xf[2:, j], Xf[1:-1, j]])
        rss1 = float(((yy - full @ np.linalg.lstsq(full, yy, rcond=None)[0]) ** 2).sum())
        df2 = len(yy) - full.shape[1]
        f = ((rss0 - rss1) / 2) / (rss1 / df2) if rss1 > 0 and df2 > 0 else np.nan
        Fs.append(f)
        ps.append(float(stats.f.sf(f, 2, df2)) if np.isfinite(f) else np.nan)
    return np.array(Fs), np.array(ps)


# {
#   "責務": {"tree_importances": "候補の特徴について、(1)ランダムフォレストの不純度重要度、(2)GBMの時間順ホールドアウトでの順列重要度、(3)GBMのSHAP(標本法)の平均絶対値、を返す"},
#   "処理": ["前70%で学習、後30%で順列重要度(5回)を測る(未来を使わない)", "順列重要度の上位に対し、標本法のShapley値(24回の並べ替え×最大150行)を計算する"],
#   "引数": {"X": "n×k(NaNあり。木はNaNを扱う)", "y": "n", "rng": "乱数", "shap_top": "SHAPを計算する特徴数"},
#   "戻り値": {"rf": "k", "perm": "k(損失の増加。正で重要)", "perm_z": "k(増加÷標準誤差)", "shap": "k(計算しない特徴は0)"}
# }
def tree_importances(
    X: np.ndarray, y: np.ndarray, rng: np.random.Generator, shap_top: int = 15, n_est: int = 60
):
    n, k = X.shape
    cut = int(n * 0.7)
    seed = int(rng.integers(1 << 30))
    rf = RandomForestRegressor(
        n_estimators=n_est,
        max_depth=4,
        min_samples_leaf=50,
        max_features=0.5,
        random_state=seed,
        n_jobs=1,
    )
    rf.fit(X[:cut], y[:cut])
    gb = HistGradientBoostingRegressor(
        max_iter=120,
        learning_rate=0.05,
        max_depth=3,
        min_samples_leaf=40,
        l2_regularization=1.0,
        random_state=seed,
    )
    gb.fit(X[:cut], y[:cut])
    Xt, yt = X[cut:], y[cut:]
    base = float(((yt - gb.predict(Xt)) ** 2).mean())
    drops = np.zeros((5, k))
    for j in range(k):
        for r in range(5):
            Xp = Xt.copy()
            Xp[:, j] = Xp[rng.permutation(len(Xp)), j]
            drops[r, j] = float(((yt - gb.predict(Xp)) ** 2).mean()) - base
    perm = drops.mean(0)
    perm_z = perm / (drops.std(0, ddof=1) / np.sqrt(5) + 1e-12)
    shap = np.zeros(k)
    top = np.argsort(-perm)[:shap_top]
    rows = rng.choice(len(Xt), size=min(150, len(Xt)), replace=False)
    bg = X[rng.choice(cut, size=min(100, cut), replace=False)]
    for j in top:
        shap[j] = _shap_one(gb, Xt[rows], bg, j, rng, 24)
    return rf.feature_importances_, perm, perm_z, shap


# {
#   "責務": {"_shap_one": "1つの特徴のShapley値の絶対値の平均を、並べ替えの標本で近似する(ランダムな並びで、その特徴の前の特徴だけ観測値・残りは背景値にした時の差)"},
#   "引数": {"model": "予測器", "rows": "説明する行", "bg": "背景の行の集合", "j": "特徴の番号", "rng": "乱数", "perms": "並べ替えの回数"},
#   "戻り値": {"v": "mean|phi_j|"}
# }
def _shap_one(
    model, rows: np.ndarray, bg: np.ndarray, j: int, rng: np.random.Generator, perms: int
) -> float:
    k = rows.shape[1]
    phi = np.zeros(len(rows))
    for _ in range(perms):
        order = rng.permutation(k)
        pos = int(np.where(order == j)[0][0])
        before = order[:pos]
        b = bg[rng.integers(len(bg), size=len(rows))].copy()
        with_j = b.copy()
        with_j[:, before] = rows[:, before]
        with_j[:, j] = rows[:, j]
        without = b
        without[:, before] = rows[:, before]
        phi += model.predict(with_j) - model.predict(without)
    return float(np.abs(phi / perms).mean())


# {
#   "責務": {"stability_selection": "ブロック・ブートストラップ(20日ブロック、半分の標本)を繰り返し、Lassoが選ぶ特徴の頻度(安定性選択)を返す"},
#   "引数": {"Xf": "n×k(欠損は埋めてある)", "y": "n", "rng": "乱数", "boots": "繰り返し回数"}, "戻り値": {"freq": "k(0〜1)"}
# }
def stability_selection(
    Xf: np.ndarray, y: np.ndarray, rng: np.random.Generator, boots: int = 30
) -> np.ndarray:
    n, k = Xf.shape
    Z = (Xf - Xf.mean(0)) / (Xf.std(0) + 1e-12)
    yc = (y - y.mean()) / (y.std() + 1e-12)
    amax = np.abs(Z.T @ yc).max() / n
    alpha = 0.35 * amax
    cnt = np.zeros(k)
    blocks = max(n // 20, 1)
    for _ in range(boots):
        pick = rng.choice(blocks, size=max(blocks // 2, 1), replace=False)
        idx = np.concatenate([np.arange(b * 20, min(b * 20 + 20, n)) for b in pick])
        m = Lasso(alpha=alpha, max_iter=300, tol=1e-3).fit(Z[idx], yc[idx])
        cnt += m.coef_ != 0
    return cnt / boots
