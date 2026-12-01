# {
#   "責務": {
#     "linear": "線形の予測(Ridge)の縮めの強さを、学習に使わない後ろの行のAUCで選び、線形の複数手法を平均する"
#   },
#   "補足": [
#     "診断の既定のRidgeは、縮めを行数に比例(0.03×行数)させた固定値で、特徴が多い時に強すぎる場合がある",
#     "ここでは候補の縮めを、学習の最後の20%(隙間を空けて)のAUCで選び、全学習の行で学び直す",
#     "設計は docs/features/method-improvements.md の「Ridgeの縮め」"
#   ]
# }
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score

# 縮めの候補(標準化した特徴での、行数に依らない値)
ALPHA_GRID = (10.0, 100.0, 1_000.0, 10_000.0, 100_000.0)


# {
#   "責務": {"select_alpha": "後ろの行のAUCが最大(0.001以内)で最も弱い縮めを選ぶ"},
#   "引数": {
#     "x": "標準化した学習の特徴(時間順)", "z": "目標(変動で割った先のリターン)",
#     "up": "上がったか(1/0)", "gap": "前の部分と後ろの部分の間に空ける行数", "grid": "縮めの候補",
#     "holdout": "後ろの割合"
#   },
#   "戻り値": {"alpha": "選んだ縮め"},
#   "エラー": {"ValueError": "後ろの行に上と下の両方がない"}
# }
def select_alpha(x, z, up, gap: int = 0, grid=ALPHA_GRID, holdout: float = 0.2) -> float:
    n = len(z)
    cut = int(n * (1 - holdout))
    head = max(cut - gap, 10)
    if len(set(np.asarray(up)[cut:].tolist())) < 2:
        raise ValueError("後ろの行に上と下の両方が要ります")
    aucs = [
        roc_auc_score(up[cut:], Ridge(alpha=a).fit(x[:head], z[:head]).predict(x[cut:]))
        for a in grid
    ]
    # AUCは縮めを強くしても(向きが同じなら)ほぼ変わらない。最大から0.001以内で、最も弱い縮めを選ぶ
    top = max(aucs)
    return float(min(a for a, auc in zip(grid, aucs, strict=True) if auc >= top - 1e-3))


# {
#   "責務": {"fit_tuned_ridge": "縮めを選んでから、全学習の行でRidgeを学ぶ"},
#   "引数": {"x": "標準化した特徴(時間順)", "z": "目標", "up": "上がったか", "gap": "隙間の行数"},
#   "戻り値": {"model": "学習済みのRidge(alpha_属性に選んだ縮め)"}
# }
def fit_tuned_ridge(x, z, up, gap: int = 0) -> Ridge:
    alpha = select_alpha(x, z, up, gap)
    model = Ridge(alpha=alpha).fit(x, z)
    model.alpha_ = alpha
    return model


# {
#   "責務": {"standardized_mean": "複数の手法のスコアを、それぞれの標準偏差で割って平均する"},
#   "引数": {"scores": "手法ごとのスコア(同じ長さ)"},
#   "戻り値": {"score": "平均のスコア"}
# }
def standardized_mean(scores) -> np.ndarray:
    return np.mean([s / (np.std(s) + 1e-12) for s in scores], axis=0)
