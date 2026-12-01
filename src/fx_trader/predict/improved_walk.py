# {
#   "責務": {
#     "improved_walk": "60分予測の改善案(時間減衰・値幅の重み・小さな動きのラベルの除外・期待値順位)を、四半期ごとの歩進で測る部品"
#   },
#   "補足": [
#     "分解(error_decomp)で分かった外れの原因に対する直し。原因: 方向の当たりは自信と合うが、費用(2bp)に対して総損益が小さい。値幅が小さい足では必ず負け、大きい足でだけ勝つ",
#     "各四半期は、検証の開始より先の幅の2倍だけ前までのデータで学ぶ(未来を使わない)",
#     "『全期間使用可』の版は、全行で1回だけ学ぶ。学習に検証の期間を含むので成績は過大で、前向きの成績ではない(参考値)"
#   ]
# }
from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import QuantileTransformer

_BAR_MS = 300_000
_DAY_MS = 86_400_000


# {
#   "責務": {"Variant": "改善案1つの設定"},
#   "フィールド": {
#     "name": "名前",
#     "half_life_days": "時間減衰の半減期(日)。0は減衰なし",
#     "payoff_weight": "損益の大きさ(変動で割った値の絶対値)を重みにするか",
#     "min_abs_z": "この値より小さい動きの行を学習から外す(変動で割った単位。0は外さない)",
#     "cap": "学習の最大行数(時間方向に等間隔で間引く)"
#   }
# }
@dataclass(frozen=True)
class Variant:
    name: str
    half_life_days: float = 0.0
    payoff_weight: bool = False
    min_abs_z: float = 0.0
    cap: int = 60000


# {
#   "責務": {"sample_weights": "学習の行の重み(時間減衰×値幅の重み)を作る"},
#   "引数": {"t": "学習の行の時刻ms", "z": "変動で割った先のリターン", "t_end": "検証の開始時刻ms", "v": "Variant"},
#   "戻り値": {"w": "重み(平均1に正規化)"}
# }
def sample_weights(t: np.ndarray, z: np.ndarray, t_end: int, v: Variant) -> np.ndarray:
    w = np.ones(len(t))
    if v.half_life_days > 0:
        age_days = (t_end - t) / _DAY_MS
        w *= 0.5 ** (np.maximum(age_days, 0) / v.half_life_days)
    if v.payoff_weight:
        w *= np.clip(np.abs(z), 0.2, 3.0)
    return w / w.mean()


# {
#   "責務": {"fit_predict": "1つの検証期間について、上がる確率と期待値幅を学び、検証の行のスコアを返す"},
#   "処理": [
#     "分位変換(正規分布)を学習の特徴で学ぶ",
#     "小さな動きの行を外し(min_abs_z)、重みを付けてロジスティック回帰で上がる確率を学ぶ",
#     "log(|先のリターン|bp+1) を重み付きRidgeで学び、期待値幅(bp)にする"
#   ],
#   "引数": {"xtr,ytr,ztr,ttr": "学習の特徴・先のリターン・変動で割った値・時刻", "xte": "検証の特徴", "t_end": "検証の開始ms", "v": "Variant"},
#   "戻り値": {"p": "上がる確率-0.5", "ev": "(2p-1)×期待値幅(bp)。符号が向き、大きさが期待される総損益"}
# }
def fit_predict(xtr, ytr, ztr, ttr, xte, t_end, v: Variant):
    qt = QuantileTransformer(
        n_quantiles=200, output_distribution="normal", subsample=60000, random_state=0
    ).fit(xtr)
    a, b = np.clip(qt.transform(xtr), -4, 4), np.clip(qt.transform(xte), -4, 4)
    keep = np.abs(ztr) >= v.min_abs_z if v.min_abs_z > 0 else np.ones(len(ztr), dtype=bool)
    w = sample_weights(ttr, ztr, t_end, v)
    clf = LogisticRegression(C=0.05, max_iter=300).fit(
        a[keep], (ytr[keep] > 0).astype(int), sample_weight=w[keep]
    )
    p = clf.predict_proba(b)[:, 1]
    mu, sd = xtr.mean(0), xtr.std(0) + 1e-9
    rg = Ridge(alpha=1000.0).fit(
        np.clip((xtr - mu) / sd, -6, 6), np.log(np.abs(ytr) * 1e4 + 1.0), sample_weight=w
    )
    mag = np.exp(rg.predict(np.clip((xte - mu) / sd, -6, 6)))
    return p - 0.5, (2 * p - 1) * mag


# {
#   "責務": {"walk_variants": "四半期ごとの歩進で、複数の改善案のスコアを作る"},
#   "処理": [
#     "各四半期の検証より、先の幅の2倍だけ前までを学習に使う",
#     "学習が5000行未満、検証が200行未満の四半期は飛ばす",
#     "学習が上限を超えたら、時間方向に等間隔で間引く"
#   ],
#   "引数": {"x,y,z,t": "行の特徴・先のリターン・変動で割った値・時刻", "h": "先の幅", "variants": "Variantの一覧", "q_skip": "学習だけに使う最初の四半期数", "full": "Trueなら全行で1回だけ学ぶ(参考値)"},
#   "戻り値": {"out": "名前→(p, ev)。検証外はnan"}
# }
def walk_variants(x, y, z, t, h, variants, q_skip=6, full=False):
    q = t // (_DAY_MS * 91)
    out = {v.name: (np.full(len(y), np.nan), np.full(len(y), np.nan)) for v in variants}
    for fq in np.unique(q):
        if fq < q.min() + q_skip:
            continue
        te = q == fq
        tr = np.ones(len(y), dtype=bool) if full else t < t[te].min() - h * _BAR_MS * 2
        if tr.sum() < 5000 or te.sum() < 200:
            continue
        itr_all = np.where(tr)[0]
        for v in variants:
            itr = itr_all
            if len(itr) > v.cap:
                itr = itr[np.linspace(0, len(itr) - 1, v.cap).astype(int)]
            p, ev = fit_predict(x[itr], y[itr], z[itr], t[itr], x[te], int(t[te].min()), v)
            out[v.name][0][te] = p
            out[v.name][1][te] = ev
    return out
