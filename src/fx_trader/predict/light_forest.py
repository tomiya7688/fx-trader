# {
#   "責務": {"light_forest": "LightGBMのランダムフォレストを、scikit-learnと同じ呼び方で使う"},
#   "補足": [
#     "為替と暗号資産の実データ(1、4、24時間先)で、速さは数倍です",
#     "順位の良さと誤差は、同じ水準でした",
#     "信号が強い合成データでは、回帰の誤差がscikit-learnより約7%大きくなります",
#     "本番の既定です。FX_TRADER_FOREST=sklearnで、元の版に戻せます",
#     "GPU(GTX 1080、OpenCL)はCPUより遅かったので、CPUで学びます",
#     "設定は、木の本数、深さ、葉の最小行数をscikit-learnと同じにします",
#     "行の抽出は重複なしの63.2%、分岐ごとの特徴は分類が平方根の数、回帰は指定の割合です",
#     "同じ乱数の種なら、同じ森になる指定にします",
#     "分岐できない木は0を返すので、目的から平均を引いて学び、予想で足します",
#     "分類は0と1の回帰にします。葉の値は上の割合で、scikit-learnのジニ係数の森と同じ考えです",
#     "このモジュールは、LightGBMがある環境でだけ読み込みます"
#   ]
# }
from typing import Self

import lightgbm
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin

# 1本の木が使う行の割合(重複ありの抽出で現れる行の割合に合わせる)
_ROW_SHARE = 0.632


# {
#   "責務": {"_Forest": "ランダムフォレストの共通の学習と予測"},
#   "フィールド": {
#     "n_estimators": "木の本数", "max_depth": "深さ", "min_samples_leaf": "葉の最小行数",
#     "max_features": "分岐ごとに調べる特徴の割合。Noneは特徴の数の平方根の分",
#     "n_jobs": "並列の数", "random_state": "乱数の種", "booster_": "学んだ森",
#     "mean_": "学んだ目的の平均"
#   }
# }
class _Forest(BaseEstimator):
    # {
    #   "責務": {"__init__": "設定を保持する"},
    #   "引数": {
    #     "n_estimators": "本数", "max_depth": "深さ", "min_samples_leaf": "葉の行数",
    #     "max_features": "特徴の割合", "n_jobs": "並列", "random_state": "種"
    #   },
    #   "戻り値": []
    # }
    def __init__(
        self,
        n_estimators: int = 100,
        max_depth: int = 10,
        min_samples_leaf: int = 100,
        max_features: float | None = None,
        n_jobs: int = 4,
        random_state: int = 0,
    ) -> None:
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.n_jobs = n_jobs
        self.random_state = random_state

    # {
    #   "責務": {"_train": "森を学ぶ"},
    #   "引数": {"x": "行×特徴", "y": "目的", "sample_weight": "行ごとの重み(Noneは全部同じ)"},
    #   "戻り値": [],
    #   "副作用": {"booster_": "学んだ森を置き換える", "mean_": "目的の平均を置き換える"}
    # }
    def _train(self, x: np.ndarray, y: np.ndarray, sample_weight=None) -> None:
        x = np.asarray(x)
        y = np.asarray(y, dtype=np.float64)
        mean = float(np.average(y, weights=sample_weight))
        features = x.shape[1]
        share = self.max_features
        if share is None:
            share = np.sqrt(features) / features
        settings = {
            "boosting": "rf",
            "objective": "regression",
            "num_leaves": 2**self.max_depth,
            "max_depth": self.max_depth,
            "min_data_in_leaf": self.min_samples_leaf,
            "bagging_fraction": _ROW_SHARE,
            "bagging_freq": 1,
            "feature_fraction_bynode": float(share),
            "lambda_l2": 0.0,
            "seed": self.random_state,
            "deterministic": True,
            "force_row_wise": True,
            "num_threads": self.n_jobs,
            "verbosity": -1,
        }
        data = lightgbm.Dataset(x, label=y - mean, weight=sample_weight, params={"verbosity": -1})
        self.booster_ = lightgbm.train(settings, data, num_boost_round=self.n_estimators)
        self.mean_ = mean

    # {
    #   "責務": {"_output": "森の出力を返す"},
    #   "引数": {"x": "行×特徴"},
    #   "戻り値": {"out": "行ごとの値"}
    # }
    def _output(self, x: np.ndarray) -> np.ndarray:
        return self.mean_ + self.booster_.predict(np.asarray(x), num_threads=self.n_jobs)


# {
#   "責務": {"LightForestClassifier": "2つに分けるランダムフォレスト"},
#   "フィールド": {"classes_": "学んだ2つの値"}
# }
class LightForestClassifier(ClassifierMixin, _Forest):
    # {
    #   "責務": {"fit": "2つの値を学ぶ"},
    #   "引数": {"x": "行×特徴", "y": "2種類の値", "sample_weight": "行ごとの重み(Noneは全部同じ)"},
    #   "戻り値": {"model": "自分"},
    #   "エラー": {"ValueError": "値が2種類でない"}
    # }
    def fit(self, x: np.ndarray, y: np.ndarray, sample_weight=None) -> Self:
        classes, labels = np.unique(np.asarray(y), return_inverse=True)
        if len(classes) != 2:
            raise ValueError(f"分ける値は2種類です: {len(classes)}種類")
        self._train(x, labels, sample_weight)
        self.classes_ = classes
        return self

    # {
    #   "責務": {"predict_proba": "2つの値それぞれの確率を返す"},
    #   "引数": {"x": "行×特徴"},
    #   "戻り値": {"chance": "行×2"}
    # }
    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        up = np.clip(self._output(x), 0.0, 1.0)
        return np.column_stack((1.0 - up, up))

    # {
    #   "責務": {"predict": "確率の高い方の値を返す"},
    #   "引数": {"x": "行×特徴"},
    #   "戻り値": {"labels": "行ごとの値"}
    # }
    def predict(self, x: np.ndarray) -> np.ndarray:
        return self.classes_[(self._output(x) > 0.5).astype(int)]


# {
#   "責務": {"LightForestRegressor": "値を予想するランダムフォレスト"},
#   "フィールド": {}
# }
class LightForestRegressor(RegressorMixin, _Forest):
    # {
    #   "責務": {"fit": "値を学ぶ"},
    #   "引数": {"x": "行×特徴", "y": "目的", "sample_weight": "行ごとの重み(Noneは全部同じ)"},
    #   "戻り値": {"model": "自分"}
    # }
    def fit(self, x: np.ndarray, y: np.ndarray, sample_weight=None) -> Self:
        self._train(x, y, sample_weight)
        return self

    # {
    #   "責務": {"predict": "値を予想する"},
    #   "引数": {"x": "行×特徴"},
    #   "戻り値": {"values": "行ごとの予想"}
    # }
    def predict(self, x: np.ndarray) -> np.ndarray:
        return self._output(x)
