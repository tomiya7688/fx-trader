# ruff: noqa: E501
# {
#   "責務": {"importance": "特徴の重要度と選択の手法の集まり。順列重要度、MDI/MDA/SFI(Lopez de Prado)、Shapley値(標本法)、特徴のクラスタリングと群単位の重要度、Boruta を提供する"},
#   "補足": [
#     "出典: Breiman 2001 (順列重要度), Lopez de Prado 2018 ch.8 (MDI/MDA/SFIとクラスタ化MDA), Strumbelj & Kononenko 2014 (Shapley標本法), Lundberg & Lee 2017 (SHAPの定義)",
#     "出典: Kursa & Rudnicki 2010 (Boruta), Lopez de Prado 2016 (HRPの距離 d=sqrt((1-rho)/2))",
#     "モデルは scikit-learn 型(fit, predict_proba/predict)を受け取ります。スコアは大きいほど良い値にそろえます"
#   ]
# }
from collections.abc import Callable

import numpy as np
from scipy import stats
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

from fx_trader.analysis.inference_overfit import purged_kfold


# {
#   "責務": {"neg_log_loss_score": "分類モデルの負の対数損失(大きいほど良い)。MDAの既定のスコア"},
#   "引数": {"model": "predict_probaを持つ学習済みモデル", "x": "特徴", "y": "0/1の正解"},
#   "戻り値": {"score": "負の対数損失"}
# }
def neg_log_loss_score(model, x, y) -> float:
    p = np.clip(model.predict_proba(x)[:, 1], 1e-9, 1 - 1e-9)
    y = np.asarray(y, float)
    return float(np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


# {
#   "責務": {"permutation_importance": "順列重要度。検証データで1つの特徴(または特徴の群)を並べ替え、スコアの低下を重要度とする(学習済みモデルに適用)"},
#   "引数": {"model": "学習済みモデル", "x": "検証の特徴(n×d)", "y": "正解", "score": "score(model, x, y) の関数(大きいほど良い)", "n_repeats": "並べ替えの回数", "groups": "特徴の群のリスト(Noneなら1列ずつ)", "seed": "乱数の種"},
#   "戻り値": {"result": "mean(群ごとの低下量の平均)、std、base(元のスコア)"}
# }
def permutation_importance(model, x, y, score: Callable = neg_log_loss_score, n_repeats: int = 5,
                           groups=None, seed: int = 0) -> dict:  # fmt: skip
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    groups = [[j] for j in range(x.shape[1])] if groups is None else groups
    base = score(model, x, y)
    drops = np.zeros((len(groups), n_repeats))
    for gi, cols in enumerate(groups):
        for r in range(n_repeats):
            xp = x.copy()
            xp[:, cols] = x[rng.permutation(len(x))][:, cols]
            drops[gi, r] = base - score(model, xp, y)
    return {"mean": drops.mean(1), "std": drops.std(1, ddof=1) if n_repeats > 1 else np.zeros(len(groups)),
            "base": base}  # fmt: skip


# {
#   "責務": {"mdi_importance": "MDI(平均不純度減少)。木の集まりの特徴重要度を、木ごとの平均と標準誤差で返す。LdPに従い、各分岐で1特徴だけ見る設定(max_features=1)も選べる"},
#   "引数": {"x": "特徴", "y": "0/1", "n_estimators": "木の数", "max_features": "分岐ごとの候補特徴数(1でLdP推奨)", "seed": "乱数の種"},
#   "戻り値": {"result": "mean、se(木のばらつきから出した標準誤差)、合計1に正規化済み"}
# }
def mdi_importance(x, y, n_estimators: int = 200, max_features=1, seed: int = 0) -> dict:
    from sklearn.ensemble import RandomForestClassifier

    rf = RandomForestClassifier(n_estimators=n_estimators, max_features=max_features,
                                min_samples_leaf=5, random_state=seed, n_jobs=1)  # fmt: skip
    rf.fit(np.asarray(x, float), np.asarray(y))
    per_tree = np.array([t.feature_importances_ for t in rf.estimators_])
    return {"mean": per_tree.mean(0), "se": per_tree.std(0, ddof=1) / np.sqrt(len(per_tree))}


# {
#   "責務": {"mda_importance": "MDA(平均精度低下)。Purged K-Foldで学習・検証し、検証の特徴(または群)を並べ替えたスコアの低下を、折りの平均で返す(LdP 2018)"},
#   "引数": {"x": "特徴", "y": "0/1", "make_model": "未学習のモデルを作る関数", "n_splits": "折り数", "label_end": "ラベル終了の行番号", "embargo": "エンバーゴ", "groups": "特徴の群(Noneで1列ずつ)", "seed": "乱数の種"},
#   "戻り値": {"result": "mean、se(折り間)、cv_score(並べ替え前の平均スコア)"}
# }
def mda_importance(x, y, make_model: Callable, n_splits: int = 5, label_end=None, embargo: int = 0,
                   groups=None, seed: int = 0) -> dict:  # fmt: skip
    x, y = np.asarray(x, float), np.asarray(y)
    groups = [[j] for j in range(x.shape[1])] if groups is None else groups
    imps, base = [], []
    for k, (tr, te) in enumerate(purged_kfold(len(x), n_splits, label_end, embargo)):
        m = make_model().fit(x[tr], y[tr])
        pi = permutation_importance(m, x[te], y[te], groups=groups, n_repeats=3, seed=seed + k)
        imps.append(pi["mean"])
        base.append(pi["base"])
    imps = np.array(imps)
    return {
        "mean": imps.mean(0),
        "se": imps.std(0, ddof=1) / np.sqrt(len(imps)),
        "cv_score": float(np.mean(base)),
    }


# {
#   "責務": {"sfi_importance": "SFI(単一特徴の重要度)。1特徴だけで学習・検証したスコアを返す。特徴の代替効果に影響されない(LdP 2018)"},
#   "引数": {"x": "特徴", "y": "0/1", "make_model": "未学習のモデルを作る関数", "n_splits": "折り数", "label_end": "ラベル終了の行番号", "embargo": "エンバーゴ"},
#   "戻り値": {"result": "mean(特徴ごとの検証スコアの平均)、se"}
# }
def sfi_importance(
    x, y, make_model: Callable, n_splits: int = 5, label_end=None, embargo: int = 0
) -> dict:
    x, y = np.asarray(x, float), np.asarray(y)
    sc = np.zeros((x.shape[1], n_splits))
    for k, (tr, te) in enumerate(purged_kfold(len(x), n_splits, label_end, embargo)):
        for j in range(x.shape[1]):
            m = make_model().fit(x[tr][:, [j]], y[tr])
            sc[j, k] = neg_log_loss_score(m, x[te][:, [j]], y[te])
    return {"mean": sc.mean(1), "se": sc.std(1, ddof=1) / np.sqrt(n_splits)}


# {
#   "責務": {"shapley_values": "Shapley値の標本法(Strumbelj-Kononenko)。1つの入力について、特徴を並べ替えた順に背景データの値へ置き換えた予測の差の平均で、各特徴の寄与を出す(SHAPの定義と同じ。木に特化したTreeSHAPではない)"},
#   "引数": {"predict": "n×d→n の予測関数", "x_row": "説明する1行(d)", "background": "背景データ(m×d)", "n_perm": "並べ替えの回数", "seed": "乱数の種"},
#   "戻り値": {"phi": "各特徴の寄与(d)。合計はほぼ 予測(x)-平均予測(背景)"}
# }
def shapley_values(
    predict: Callable, x_row, background, n_perm: int = 200, seed: int = 0
) -> np.ndarray:
    x_row = np.asarray(x_row, float)
    bg = np.asarray(background, float)
    d = len(x_row)
    rng = np.random.default_rng(seed)
    phi = np.zeros(d)
    for _ in range(n_perm):
        order = rng.permutation(d)
        z = bg[rng.integers(0, len(bg))].copy()
        prev = float(predict(z[None, :])[0])
        for j in order:
            z[j] = x_row[j]
            cur = float(predict(z[None, :])[0])
            phi[j] += cur - prev
            prev = cur
    return phi / n_perm


# {
#   "責務": {"mean_abs_shap": "複数行のShapley値の絶対値の平均(グローバルな重要度)"},
#   "引数": {"predict": "予測関数", "x": "説明する行(r×d)", "background": "背景", "n_perm": "並べ替え回数", "seed": "乱数の種"},
#   "戻り値": {"imp": "特徴ごとの平均|φ|"}
# }
def mean_abs_shap(predict: Callable, x, background, n_perm: int = 50, seed: int = 0) -> np.ndarray:
    x = np.asarray(x, float)
    return np.mean(
        [np.abs(shapley_values(predict, r, background, n_perm, seed + i)) for i, r in enumerate(x)],
        0,
    )


# {
#   "責務": {"cluster_features": "特徴を、相関の距離 sqrt((1-ρ)/2) の階層クラスタリング(平均連結)で群にする。群ごとに重要度を測れば、似た特徴の分散を防げる"},
#   "引数": {"x": "特徴(n×d)", "threshold": "切る距離(0から1)"},
#   "戻り値": {"groups": "特徴の添字のリストの一覧"}
# }
def cluster_features(x, threshold: float = 0.5) -> list[list[int]]:
    corr = np.corrcoef(np.asarray(x, float), rowvar=False)
    dist = np.sqrt(np.clip((1 - corr) / 2, 0, 1))
    np.fill_diagonal(dist, 0.0)
    labels = fcluster(linkage(squareform(dist, checks=False), "average"), threshold, "distance")
    return [list(np.where(labels == c)[0]) for c in np.unique(labels)]


# {
#   "責務": {"boruta_selection": "Boruta(Kursa-Rudnicki 2010)。各特徴に並べ替えた影の特徴を足し、森の重要度が影の最大を超えた回数を二項検定(Bonferroni補正)で、確定・保留・棄却に分ける"},
#   "引数": {"x": "特徴", "y": "0/1", "n_iter": "反復数", "alpha": "有意水準", "n_estimators": "木の数", "seed": "乱数の種"},
#   "戻り値": {"result": "confirmed、tentative、rejected(特徴の添字)、hits(各特徴が影の最大を超えた回数)"}
# }
def boruta_selection(
    x, y, n_iter: int = 30, alpha: float = 0.05, n_estimators: int = 100, seed: int = 0
) -> dict:
    from sklearn.ensemble import RandomForestClassifier

    x, y = np.asarray(x, float), np.asarray(y)
    n, d = x.shape
    rng = np.random.default_rng(seed)
    hits = np.zeros(d, dtype=int)
    for it in range(n_iter):
        shadow = np.column_stack([rng.permutation(x[:, j]) for j in range(d)])
        rf = RandomForestClassifier(
            n_estimators=n_estimators, min_samples_leaf=5, random_state=seed + it, n_jobs=1
        )
        rf.fit(np.hstack([x, shadow]), y)
        imp = rf.feature_importances_
        hits += imp[:d] > imp[d:].max()
    a = alpha / d  # 特徴数でBonferroni
    confirmed, rejected, tentative = [], [], []
    for j in range(d):
        p_up = stats.binom.sf(hits[j] - 1, n_iter, 0.5)
        p_down = stats.binom.cdf(hits[j], n_iter, 0.5)
        (confirmed if p_up < a else rejected if p_down < a else tentative).append(j)
    return {"confirmed": confirmed, "tentative": tentative, "rejected": rejected, "hits": hits}
