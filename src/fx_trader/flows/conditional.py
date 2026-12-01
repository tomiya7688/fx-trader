"""過去だけで学ぶ線形の期待損益と、建てる量です。"""

import numpy as np

# 重みの半減期(日)。Noneは全部同じ重み。縮めの強さは大きいほど平均の予想に近づきます
HALF_LIVES = (365.0, 1095.0, None)
ALPHAS = (10.0, 100.0, 1000.0, 1e12)


# {
#   "責務": {"_fit_predict": "重みつきの縮めた線形回帰を学び、予想を返す"},
#   "処理": [
#     "学習の重みつきの平均と幅で、列をそろえる。欠けは平均にする",
#     "切片は縮めずに解く",
#     "予想の列に同じそろえ方を当てる"
#   ],
#   "引数": {
#     "x": "学習の材料", "y": "学習の目的", "w": "重み", "alpha": "縮めの強さ", "z": "予想する材料"
#   },
#   "戻り値": {"pred": "予想"}
# }
def _fit_predict(x, y, w, alpha: float, z) -> np.ndarray:
    seen = np.isfinite(x)
    weight = w[:, None] * seen
    total = np.maximum(weight.sum(axis=0), 1e-12)
    mean = (np.where(seen, x, 0.0) * weight).sum(axis=0) / total
    var = (np.where(seen, x - mean, 0.0) ** 2 * weight).sum(axis=0) / total
    scale = np.where(var > 0, np.sqrt(var), 1.0)

    def tidy(m: np.ndarray) -> np.ndarray:
        return np.where(np.isfinite(m), np.clip((m - mean) / scale, -4, 4), 0.0)

    a, b = tidy(x), tidy(z)
    level = float((w * y).sum() / w.sum())
    gram = a.T @ (a * w[:, None]) + alpha * np.eye(a.shape[1])
    coef = np.linalg.solve(gram, a.T @ (w * (y - level)))
    return level + b @ coef


# {
#   "責務": {"_weights": "新しい日ほど重い重みを返す"},
#   "処理": ["半減期があれば、最後の日からの古さで半分ずつにする"],
#   "引数": {"days": "日の番号", "half_life": "半減期(日)かNone"},
#   "戻り値": {"w": "重み"}
# }
def _weights(days: np.ndarray, half_life: float | None) -> np.ndarray:
    if half_life is None:
        return np.ones(days.size)
    return 0.5 ** ((days.max() - days) / half_life)


# {
#   "責務": {"walk_forward": "区切りごとに過去だけで学び、次の区切りを予想する"},
#   "処理": [
#     "区切りの開始より前の行だけを学習にする",
#     "学習の前75%で半減期と縮めの候補を学び、後25%の二乗誤差で選ぶ",
#     "選んだ設定で学習の全部を学び直して予想する"
#   ],
#   "引数": {
#     "x": "行×列の材料", "y": "損益", "days": "日の番号(昇順)",
#     "warm_days": "最初の学習に使う日数", "step_days": "学び直しの間隔(日)"
#   },
#   "戻り値": {"pred": "予想。学習の前はNaN"}
# }
def walk_forward(
    x: np.ndarray, y: np.ndarray, days: np.ndarray, warm_days: int, step_days: int
) -> np.ndarray:
    pred = np.full(y.size, np.nan)
    if y.size == 0:
        return pred
    start = days[0] + warm_days
    while start <= days[-1]:
        past = np.flatnonzero((days < start) & np.isfinite(y))
        ahead = np.flatnonzero((days >= start) & (days < start + step_days))
        if past.size >= 100 and ahead.size:
            cut = int(past.size * 0.75)
            fit, check = past[:cut], past[cut:]
            scores = []
            for half_life in HALF_LIVES:
                w = _weights(days[fit], half_life)
                for alpha in ALPHAS:
                    guess = _fit_predict(x[fit], y[fit], w, alpha, x[check])
                    scores.append((float(((guess - y[check]) ** 2).mean()), half_life, alpha))
            _, half_life, alpha = min(scores, key=lambda s: s[0])
            w = _weights(days[past], half_life)
            pred[ahead] = _fit_predict(x[past], y[past], w, alpha, x[ahead])
        start += step_days
    return pred


# {
#   "責務": {"size_from_prediction": "期待損益の予想から、建てる量を決める"},
#   "処理": ["予想が正の時だけ、予想を基準で割った量を建てる。上限で止める"],
#   "引数": {"pred": "予想", "scale": "量1にする予想の大きさ", "cap": "量の上限"},
#   "戻り値": {"size": "建てる量"}
# }
def size_from_prediction(pred: np.ndarray, scale, cap: float = 2.0) -> np.ndarray:
    positive = np.where(np.isfinite(pred), np.maximum(pred, 0.0), 0.0)
    return np.minimum(positive / scale, cap)
