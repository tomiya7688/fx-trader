# {
#   "責務": {
#     "expected_value": "上がる確率(順位変換したロジット)と予想される値幅(Ridge)の積で、期待値(bp)の大きさを順位にする"
#   },
#   "補足": [
#     "費用が一定なので、値幅が大きい局面ほど、同じ正解率でも費用の比が小さい。確率だけで順位を付けるより、費用後の平均が高い",
#     "値幅は log(|先のリターン|bp+1) をRidgeで回帰し、expで戻す。縮めは行数に比例(0.03×行数)",
#     "設計は docs/features/method-improvements.md の「期待値で順位を付ける」"
#   ]
# }
from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import QuantileTransformer

# 縮めの強さ(行数に比例)。diagnoseのRidgeと同じ
RIDGE_PER_ROW = 0.03
# 特徴の標準化の外れ値の切り(標準偏差の倍数)
_CLIP = 6.0


# {
#   "責務": {"ExpectedValueModel": "向き(確率)と値幅の2つの模型を持ち、期待値の大きさ(bp、符号つき)を返す"},
#   "フィールド": {
#     "ranker": "順位変換(正規分布)", "direction": "上がる確率のロジスティック回帰",
#     "mean": "特徴の平均", "spread": "特徴の標準偏差", "magnitude": "log(値幅bp+1)のRidge"
#   }
# }
@dataclass
class ExpectedValueModel:
    ranker: QuantileTransformer
    direction: LogisticRegression
    mean: np.ndarray
    spread: np.ndarray
    magnitude: Ridge

    # {
    #   "責務": {"fit": "特徴と先のリターン(bp)から、向きと値幅の模型を学ぶ"},
    #   "引数": {
    #     "x": "行×特徴(欠けは呼ぶ側で埋める)", "ret_bp": "先のリターン(bp)", "c": "ロジットの縮め(Cの値)",
    #     "sample_weight": "行ごとの時間減衰の重み(省略は全部同じ。順位変換は重みなし)"
    #   },
    #   "戻り値": {"model": "ExpectedValueModel"},
    #   "エラー": {"ValueError": "上と下の両方がない"}
    # }
    @classmethod
    def fit(
        cls,
        x: np.ndarray,
        ret_bp: np.ndarray,
        c: float = 0.05,
        sample_weight: np.ndarray | None = None,
    ) -> ExpectedValueModel:
        up = (np.asarray(ret_bp) > 0).astype(int)
        if up.min() == up.max():
            raise ValueError("上と下の両方の行が要ります")
        x = np.asarray(x, dtype=np.float64)
        ranker = QuantileTransformer(
            n_quantiles=min(200, len(x)), output_distribution="normal",
            subsample=60_000, random_state=0,
        ).fit(x)  # fmt: skip
        direction = LogisticRegression(C=c, max_iter=300).fit(
            cls._rank(ranker, x), up, sample_weight=sample_weight
        )
        mean, spread = x.mean(axis=0), x.std(axis=0) + 1e-9
        target = np.log(np.abs(ret_bp) + 1.0)
        magnitude = Ridge(alpha=RIDGE_PER_ROW * len(x)).fit(
            cls._std(mean, spread, x), target, sample_weight=sample_weight
        )
        return cls(ranker, direction, mean, spread, magnitude)

    @staticmethod
    def _rank(ranker, x):
        return np.clip(ranker.transform(x), -4, 4)

    @staticmethod
    def _std(mean, spread, x):
        return np.clip((x - mean) / spread, -_CLIP, _CLIP)

    # {
    #   "責務": {"probability": "上がる確率を返す"},
    #   "引数": {"x": "行×特徴"},
    #   "戻り値": {"p": "上がる確率"}
    # }
    def probability(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        return self.direction.predict_proba(self._rank(self.ranker, x))[:, 1]

    # {
    #   "責務": {"score": "期待値の大きさ(bp)を、向きの符号つきで返す"},
    #   "処理": ["(2p-1)×予想される値幅(bp)"],
    #   "引数": {"x": "行×特徴"},
    #   "戻り値": {"ev": "符号が向き、大きさが期待値の目安"}
    # }
    def score(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        move = np.exp(self.magnitude.predict(self._std(self.mean, self.spread, x)))
        return (2 * self.probability(x) - 1) * move
