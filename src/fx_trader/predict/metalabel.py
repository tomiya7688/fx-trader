# {
#   "責務": {
#     "metalabel": "一段目の予測の向きが当たるかを二段目の模型で学び、当たる確率を『自信』にする(メタラベリング)"
#   },
#   "補足": [
#     "二段目は、一段目の学習に使わなかった(後ろの)行の予測と結果だけで学ぶ",
#     "向きは一段目のまま、自信だけを置き換える。自信の順位が正解率に結びつくかを測る手法",
#     "設計は docs/features/method-improvements.md の「メタラベリング」"
#   ]
# }
from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import LogisticRegression


# {
#   "責務": {"_inputs": "二段目の入力(一段目の自信の大きさと、補助の列)を作る"},
#   "引数": {"score": "一段目のスコア", "aux": "補助の列(行×列)"},
#   "戻り値": {"x": "行×(1+列)"}
# }
def _inputs(score: np.ndarray, aux: np.ndarray) -> np.ndarray:
    return np.column_stack([np.abs(score), aux])


# {
#   "責務": {"MetaLabeler": "二段目の模型(標準化とロジスティック回帰)"},
#   "フィールド": {"mean": "入力の平均", "spread": "入力の標準偏差", "model": "学習した模型"}
# }
@dataclass
class MetaLabeler:
    mean: np.ndarray
    spread: np.ndarray
    model: LogisticRegression

    # {
    #   "責務": {"fit": "一段目のスコアと結果から、向きが当たったかを学ぶ"},
    #   "引数": {
    #     "score": "一段目のスコア(符号が向き)", "aux": "補助の列", "up": "実際に上がったか(1/0)", "c": "正則化の強さ",
    #     "sample_weight": "行ごとの時間減衰の重み(省略は全部同じ)。直近の当たり外れを重く学ぶ"
    #   },
    #   "戻り値": {"labeler": "MetaLabeler"},
    #   "エラー": {"ValueError": "当たりと外れの両方がない"}
    # }
    @classmethod
    def fit(
        cls,
        score: np.ndarray,
        aux: np.ndarray,
        up: np.ndarray,
        c: float = 0.1,
        sample_weight: np.ndarray | None = None,
    ) -> MetaLabeler:
        right = ((np.asarray(score) > 0) == (np.asarray(up) == 1)).astype(int)
        if right.min() == right.max():
            raise ValueError("当たりと外れの両方が要ります")
        x = _inputs(np.asarray(score, dtype=np.float64), np.asarray(aux, dtype=np.float64))
        mean, spread = x.mean(axis=0), x.std(axis=0) + 1e-9
        return cls(
            mean,
            spread,
            LogisticRegression(C=c, max_iter=300).fit(
                (x - mean) / spread, right, sample_weight=sample_weight
            ),
        )

    # {
    #   "責務": {"confidence": "向きが当たる確率を返す"},
    #   "引数": {"score": "一段目のスコア", "aux": "補助の列"},
    #   "戻り値": {"p": "当たる確率"}
    # }
    def confidence(self, score: np.ndarray, aux: np.ndarray) -> np.ndarray:
        x = _inputs(np.asarray(score, dtype=np.float64), np.asarray(aux, dtype=np.float64))
        return self.model.predict_proba((x - self.mean) / self.spread)[:, 1]

    # {
    #   "責務": {"rescore": "向きは一段目のまま、大きさを当たる確率に置き換えたスコアを返す"},
    #   "引数": {"score": "一段目のスコア", "aux": "補助の列"},
    #   "戻り値": {"score": "符号=一段目の向き、大きさ=当たる確率"}
    # }
    def rescore(self, score: np.ndarray, aux: np.ndarray) -> np.ndarray:
        return np.sign(score) * self.confidence(score, aux)
