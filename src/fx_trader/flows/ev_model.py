# {
#   "責務": {"ev_model": "合図ごとの費用後の値幅(期待値)を、成績・値動き・外部要因の特徴量から前向きに予想し、建てるかを決める"},
#   "補足": [
#     "学習は、予想する月より前に決済した取引だけを使う。特徴量は合図の秒までの値だけ",
#     "モデルは減衰つきのリッジ回帰(閉じた式)。木のモデルは別の版として未実装"
#   ]
# }
import numpy as np


# {
#   "責務": {"trailing_performance": "銘柄ごとに、合図の秒より前に決済した取引の、直近の費用後の値幅の平均と件数を返す"},
#   "処理": [
#     "決済の秒(建てた秒+保有)で並べ、合図の秒以前に決済した取引だけを使う",
#     "直近 window 件の平均。無ければ0、件数も返す"
#   ],
#   "引数": {
#     "symbol": "銘柄の番号の列", "signal_s": "合図の秒", "close_s": "決済の秒", "net_bp": "費用後の値幅",
#     "window": "平均にする直近の件数"
#   },
#   "戻り値": ["平均の列", "件数の列(window以下)"]
# }
def trailing_performance(
    symbol: np.ndarray, signal_s: np.ndarray, close_s: np.ndarray, net_bp: np.ndarray, window: int
) -> tuple[np.ndarray, np.ndarray]:
    mean = np.zeros(signal_s.size)
    count = np.zeros(signal_s.size)
    for s in np.unique(symbol):
        ids = np.where(symbol == s)[0]
        order = ids[np.argsort(close_s[ids], kind="stable")]
        closes = close_s[order]
        csum = np.concatenate([[0.0], np.cumsum(net_bp[order])])
        k = np.searchsorted(closes, signal_s[ids], side="right")
        lo = np.maximum(k - window, 0)
        n = k - lo
        mean[ids] = np.where(n > 0, (csum[k] - csum[lo]) / np.maximum(n, 1), 0.0)
        count[ids] = n
    return mean, count


# {
#   "責務": {"fit_ridge": "重みをかけたリッジ回帰を閉じた式で当てはめる"},
#   "引数": {"x": "特徴量(行×列)", "y": "目的", "w": "行の重み", "alpha": "リッジの強さ"},
#   "戻り値": ["中心(列の平均)", "尺度(列の標準偏差)", "係数", "切片"]
# }
def fit_ridge(x: np.ndarray, y: np.ndarray, w: np.ndarray, alpha: float):
    wsum = w.sum()
    center = (x * w[:, None]).sum(0) / wsum
    scale = np.sqrt((((x - center) ** 2) * w[:, None]).sum(0) / wsum)
    scale = np.where(scale > 1e-12, scale, 1.0)
    z = (x - center) / scale
    ybar = (y * w).sum() / wsum
    a = (z * w[:, None]).T @ z + alpha * np.eye(x.shape[1])
    b = (z * w[:, None]).T @ (y - ybar)
    coef = np.linalg.solve(a, b)
    return center, scale, coef, ybar


# {
#   "責務": {"predict_ridge": "当てはめたリッジ回帰で予想する"},
#   "引数": {"model": "fit_ridgeの戻り値", "x": "特徴量"},
#   "戻り値": ["予想(行ごと)"]
# }
def predict_ridge(model, x: np.ndarray) -> np.ndarray:
    center, scale, coef, ybar = model
    return ((x - center) / scale) @ coef + ybar


# {
#   "責務": {"walk_forward": "月ごとに、その月より前に決済した取引だけで学習し、その月の取引を予想する"},
#   "処理": [
#     "月の開始より前に決済した取引を学習に使う(新しい取引ほど重く、半減期は halflife_days)",
#     "学習の取引が min_train 件に満たない月は予想を作らない(NaN)"
#   ],
#   "引数": {
#     "x": "特徴量", "y": "費用後の値幅", "signal_s": "合図の秒", "close_s": "決済の秒",
#     "month_edges": "月の境の秒の昇順の列", "alpha": "リッジの強さ", "halflife_days": "重みの半減期",
#     "min_train": "学習の最小件数"
#   },
#   "戻り値": ["予想(行ごと。作れない行はNaN)"]
# }
def walk_forward(
    x, y, signal_s, close_s, month_edges, alpha: float, halflife_days: float, min_train: int
) -> np.ndarray:
    pred = np.full(y.size, np.nan)
    for lo, hi in zip(month_edges[:-1], month_edges[1:], strict=True):
        test = (signal_s >= lo) & (signal_s < hi)
        train = close_s < lo
        if not test.any() or train.sum() < min_train:
            continue
        age_days = (lo - close_s[train]) / 86400.0
        w = 0.5 ** (age_days / halflife_days)
        pred[test] = predict_ridge(fit_ridge(x[train], y[train], w, alpha), x[test])
    return pred


# {
#   "責務": {"take_first": "予想が基準を超えた合図を、時刻順に、建玉の無い間だけ建てた取引の位置を返す"},
#   "処理": [
#     "合図の秒の昇順(同じ秒は予想の大きい順)に見る",
#     "予想が margin を超え、建玉が空いていれば建てる。空くのは決済の秒の後"
#   ],
#   "引数": {"pred": "予想", "signal_s": "合図の秒", "close_s": "決済の秒", "margin": "基準(bp)"},
#   "戻り値": ["建てた取引の位置の列"]
# }
def take_first(pred, signal_s, close_s, margin: float) -> np.ndarray:
    order = np.lexsort((-np.nan_to_num(pred, nan=-1e9), signal_s))
    free = -1
    taken = []
    for i in order:
        if not np.isfinite(pred[i]) or pred[i] <= margin or signal_s[i] < free:
            continue
        taken.append(i)
        free = close_s[i]
    return np.array(taken, dtype=np.int64)
