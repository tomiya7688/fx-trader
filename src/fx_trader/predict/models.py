# {
#   "責務": {
#     "predict.models": "方向、値幅、大きさと変化の模型を学習し、自信を補正して予測にまとめる"
#   },
#   "補足": ["入力は行が時刻、列が特徴の行列です。正解が作れない行は呼ぶ側で除きます"]
# }
import math
import warnings
from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import (
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.exceptions import ConvergenceWarning
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# 表の特徴で単体で学習する手法と、その平均の組み合わせと時系列の手法を含む手法の全部
BASE_METHODS = ("logistic", "boosting", "random_forest", "extra_trees", "mlp")
# 1分足の並びを読む手法。模型はsequenceで作り、ensembleの部品にしない
SEQUENCE_METHOD = "tcn"
METHODS = (*BASE_METHODS, "ensemble", SEQUENCE_METHOD)
# 下側、中央、上側の分位点
_QUANTILES = (0.1, 0.5, 0.9)
# 値幅の自信で、予想の中央の大きさに対して許す残差の割合
_CONFIDENCE_BAND = 0.5
# 大きさと変化の学習で、目標の値を切る下側と上側の分位点
_CLIP_QUANTILES = (0.005, 0.995)
# 手法ごとの、木の組の分類と回帰のクラス
_FORESTS = {
    "random_forest": (RandomForestClassifier, RandomForestRegressor),
    "extra_trees": (ExtraTreesClassifier, ExtraTreesRegressor),
}
# 木の組の設定。学習の時間とメモリを抑える値
_FOREST_SETTINGS = {"n_estimators": 100, "max_depth": 10, "min_samples_leaf": 100, "n_jobs": 4}
# 回帰の木が、分岐ごとに調べる特徴の割合
_FOREST_REGRESSION_FEATURES = 1 / 3
# 小さなニューラルネットの設定
_MLP_SETTINGS = {
    "hidden_layer_sizes": (32, 16),
    "alpha": 1e-3,
    "max_iter": 50,
    "early_stopping": False,
}
_MLP_BATCH_ROWS = 512
# 模型の設定の組。defaultは従来の値、regularizedは独立な標本が少ない時のための強い正則化
MODEL_PROFILES: tuple[str, ...] = ("default", "regularized")
# 確率の補正の方式。isotonicは従来の単調回帰、sigmoidはPlattの補正(端の過学習が少ない)
CALIBRATIONS: tuple[str, ...] = ("isotonic", "sigmoid")
# regularizedの値。学習率を下げて回数を増やし、葉を減らし、葉の最小の行とL2を大きくする
_REGULARIZED_BOOSTING = {
    "learning_rate": 0.03,
    "max_iter": 300,
    "max_leaf_nodes": 8,
    "min_samples_leaf": 400,
    "l2_regularization": 10.0,
}
_REGULARIZED_FOREST = {"n_estimators": 200, "max_depth": 5, "min_samples_leaf": 400, "n_jobs": 4}
_REGULARIZED_MLP_ALPHA = 1e-1
_REGULARIZED_RIDGE_ALPHA = 100.0
_REGULARIZED_LOGISTIC_C = 0.05


# {
#   "責務": {"_Platt": "分類器の確率を、ロジスティック回帰(Platt)で補正する"},
#   "フィールド": {"_model": "学習済みのロジスティック回帰"},
#   "処理": ["確率をロジットにして1変数の回帰を学習する", "補正した確率を返す"],
#   "補足": ["単調回帰と同じくpredictで補正した確率を返すので、置き換えて使えます"]
# }
class _Platt:
    # {
    #   "責務": {"__init__": "未学習の状態にする"},
    #   "処理": ["回帰を作る"],
    #   "引数": {},
    #   "戻り値": []
    # }
    def __init__(self) -> None:
        self._model = LogisticRegression(C=1.0, max_iter=1000)

    # {
    #   "責務": {"_logit": "確率をロジットの1列にする"},
    #   "処理": ["0と1から少し離してからロジットにする"],
    #   "引数": {"p": "確率"},
    #   "戻り値": {"x": "1列の行列"}
    # }
    @staticmethod
    def _logit(p: np.ndarray) -> np.ndarray:
        q = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1 - 1e-6)
        return np.log(q / (1 - q)).reshape(-1, 1)

    # {
    #   "責務": {"fit": "補正の期間の確率と実績で学習する"},
    #   "処理": ["ロジットにして回帰を学習する"],
    #   "引数": {"p": "分類器の確率", "up": "上がったら1、下がったら0"},
    #   "戻り値": {"self": "自分"}
    # }
    def fit(self, p: np.ndarray, up: np.ndarray) -> _Platt:
        self._model.fit(self._logit(p), np.asarray(up))
        return self

    # {
    #   "責務": {"predict": "補正した上がる確率を返す"},
    #   "処理": ["ロジットにして回帰の確率を返す"],
    #   "引数": {"p": "分類器の確率"},
    #   "戻り値": {"probability": "補正した確率"}
    # }
    def predict(self, p: np.ndarray) -> np.ndarray:
        return self._model.predict_proba(self._logit(p))[:, 1]


# {
#   "責務": {"NotEnoughData": "学習か補正に必要なデータが足りないことを表す"},
#   "フィールド": {}
# }
class NotEnoughData(Exception):
    pass


# {
#   "責務": {"DirectionModel": "変化なしでない場合に上がる確率を予測し、自信を補正する"},
#   "フィールド": {
#     "kind": "模型の種類。BASE_METHODSのどれか", "seed": "乱数の種",
#     "_classifier": "学習済みの分類器。学習前はNone",
#     "_calibrator": "分類器の確率を補正する単調回帰。学習前はNone"
#   },
#   "処理": ["学習の期間で分類器を学習する", "学習に使わない期間で確率を補正する"]
# }
class DirectionModel:
    # {
    #   "責務": {"__init__": "模型の種類と乱数の種を決める"},
    #   "処理": ["種類を検査する", "値を保持する"],
    #   "引数": {
    #     "kind": "BASE_METHODSのどれか", "seed": "乱数の種",
    #     "profile": "模型の設定の組(MODEL_PROFILES)", "calibration": "補正の方式(CALIBRATIONS)"
    #   },
    #   "戻り値": [],
    #   "エラー": {"ValueError": "知らない種類、設定の組、補正の方式"}
    # }
    def __init__(
        self, kind: str, seed: int = 0, profile: str = "default", calibration: str = "isotonic"
    ) -> None:
        _check_kind(kind)
        _check_options(profile, calibration)
        self.kind = kind
        self.seed = seed
        self.profile = profile
        self.calibration = calibration
        self._classifier = None
        self._calibrator = None

    # {
    #   "責務": {"fit": "分類器を学習し、別の期間で確率を補正する"},
    #   "処理": [
    #     "学習と補正の両方から、変化なしの行を除く",
    #     "両方に上と下があることを調べる",
    #     "学習の行で分類器を学習する",
    #     "補正の行の確率と実績から、単調回帰を作る"
    #   ],
    #   "引数": {
    #     "x": "学習の特徴", "direction": "学習の方向(1、-1、0)",
    #     "x_calibrate": "補正の特徴", "direction_calibrate": "補正の方向"
    #   },
    #   "戻り値": [],
    #   "副作用": {"self": "分類器と単調回帰を置き換える。失敗した場合は変えない"},
    #   "エラー": {"NotEnoughData": "学習か補正に、上と下の片方しかないか、どちらもない"}
    # }
    def fit(
        self,
        x: np.ndarray,
        direction: np.ndarray,
        x_calibrate: np.ndarray,
        direction_calibrate: np.ndarray,
    ) -> None:
        x, up = _moved_rows(x, direction, "学習")
        x_calibrate, up_calibrate = _moved_rows(x_calibrate, direction_calibrate, "補正")
        # 以前に保存した模型には設定の組と補正の方式がないので、従来の値にする
        profile = getattr(self, "profile", "default")
        classifier = _fitted(self.kind, _classifier(self.kind, self.seed, len(up), profile), x, up)
        if getattr(self, "calibration", "isotonic") == "sigmoid":
            calibrator = _Platt()
        else:
            calibrator = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
        calibrator.fit(_raw_up(classifier, x_calibrate), up_calibrate)
        self._classifier, self._calibrator = classifier, calibrator

    # {
    #   "責務": {"probability_up": "変化なしでない場合に上がる確率を、補正して返す"},
    #   "処理": ["分類器の確率を求める", "単調回帰で補正する", "0から1の範囲にする"],
    #   "引数": {"x": "特徴(1行以上)"},
    #   "戻り値": {"probability": "行ごとの上がる確率"},
    #   "補足": ["学習した後に呼びます"]
    # }
    def probability_up(self, x: np.ndarray) -> np.ndarray:
        return np.clip(self._calibrator.predict(_raw_up(self._classifier, x)), 0.0, 1.0)


# {
#   "責務": {"RangeModel": "値の変化の下側、中央、上側の分位点を予測する"},
#   "フィールド": {"seed": "乱数の種", "_models": "分位点の順の3つの学習済みの回帰。学習前は空"},
#   "処理": ["3つの分位点を別々に学習する", "順序が逆の行は並べ替える"]
# }
class RangeModel:
    # {
    #   "責務": {"__init__": "乱数の種を決める"},
    #   "処理": ["値を保持する"],
    #   "引数": {"seed": "乱数の種"},
    #   "戻り値": []
    # }
    def __init__(self, seed: int = 0) -> None:
        self.seed = seed
        self._models = ()

    # {
    #   "責務": {"fit": "変化なしを含む全行で、3つの分位点を学習する"},
    #   "処理": ["分位点ごとに回帰を作って学習する"],
    #   "引数": {"x": "学習の特徴", "change": "値の変化。有限の値"},
    #   "戻り値": [],
    #   "副作用": {"self": "学習済みの回帰を置き換える"}
    # }
    def fit(self, x: np.ndarray, change: np.ndarray) -> None:
        self._models = tuple(
            HistGradientBoostingRegressor(
                loss="quantile", quantile=quantile, early_stopping=False, random_state=self.seed
            ).fit(x, change)
            for quantile in _QUANTILES
        )

    # {
    #   "責務": {"predict": "行ごとの下側10%、中央、上側90%の値を返す"},
    #   "処理": ["3つの回帰で予測する", "行ごとに小さい順に並べる"],
    #   "引数": {"x": "特徴(1行以上)"},
    #   "戻り値": ["下側の値", "中央の値", "上側の値"],
    #   "補足": ["学習した後に呼びます"]
    # }
    def predict(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        values = np.sort(np.stack([model.predict(x) for model in self._models]), axis=0)
        low, mid, high = values
        return low, mid, high


# {
#   "責務": {"MoveModel": "値の変化の大きさと、符号の付いた変化を予測する"},
#   "フィールド": {
#     "kind": "模型の種類。BASE_METHODSのどれか", "seed": "乱数の種",
#     "_size": "学習済みの大きさの回帰。学習前はNone",
#     "_change": "学習済みの変化の回帰。学習前はNone"
#   },
#   "処理": ["変化の絶対値と変化を、別々の回帰で学習する", "学習の目標の端の値は分位点で切る"]
# }
class MoveModel:
    # {
    #   "責務": {"__init__": "模型の種類と乱数の種を決める"},
    #   "処理": ["種類を検査する", "値を保持する"],
    #   "引数": {
    #     "kind": "BASE_METHODSのどれか", "seed": "乱数の種",
    #     "profile": "模型の設定の組(MODEL_PROFILES)"
    #   },
    #   "戻り値": [],
    #   "エラー": {"ValueError": "知らない種類か設定の組"}
    # }
    def __init__(self, kind: str, seed: int = 0, profile: str = "default") -> None:
        _check_kind(kind)
        _check_options(profile, "isotonic")
        self.kind = kind
        self.seed = seed
        self.profile = profile
        self._size = None
        self._change = None

    # {
    #   "責務": {"fit": "変化なしを含む全行で、大きさと変化の回帰を学習する"},
    #   "処理": [
    #     "行があるか調べる",
    #     "大きさの目標(変化の絶対値)と変化の目標を、それぞれの分位点で切る",
    #     "2つの回帰を学習する"
    #   ],
    #   "引数": {"x": "学習の特徴", "change": "値の変化。有限の値"},
    #   "戻り値": [],
    #   "副作用": {"self": "2つの回帰を置き換える。失敗した場合は変えない"},
    #   "エラー": {"NotEnoughData": "学習の行がない"}
    # }
    def fit(self, x: np.ndarray, change: np.ndarray) -> None:
        change = np.asarray(change, dtype=np.float64)
        if not len(change):
            raise NotEnoughData("大きさと変化の学習の行がありません")
        size, signed = (
            _fitted(
                self.kind,
                _regressor(self.kind, self.seed, len(change), getattr(self, "profile", "default")),
                x,
                _clipped(target),
            )
            for target in (np.abs(change), change)
        )
        self._size, self._change = size, signed

    # {
    #   "責務": {"predict": "行ごとの変化の大きさと変化を返す"},
    #   "処理": ["2つの回帰で予測する", "負になった大きさは0にする"],
    #   "引数": {"x": "特徴(1行以上)"},
    #   "戻り値": ["変化の大きさ(0以上の価格差、float64)", "変化(符号付きの価格差、float64)"],
    #   "補足": ["学習した後に呼びます"]
    # }
    def predict(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        size = np.maximum(self._size.predict(x).astype(np.float64), 0.0)
        return size, self._change.predict(x).astype(np.float64)


# {
#   "責務": {"EnsembleDirection": "学習済みの方向の模型の、上がる確率を平均する"},
#   "フィールド": {"kind": "常にensemble", "members": "学習済みの方向の模型の組"}
# }
class EnsembleDirection:
    kind = "ensemble"

    # {
    #   "責務": {"__init__": "平均する模型を決める"},
    #   "処理": ["組にして保持し、1つ以上あるか調べる"],
    #   "引数": {"members": "学習済みのDirectionModelの並び"},
    #   "戻り値": [],
    #   "エラー": {"ValueError": "部品がない"}
    # }
    def __init__(self, members: Iterable[DirectionModel]) -> None:
        self.members = _members(members)

    # {
    #   "責務": {"probability_up": "部品の上がる確率の平均を返す"},
    #   "処理": ["部品ごとの確率を求めて、行ごとに平均する"],
    #   "引数": {"x": "特徴(1行以上)"},
    #   "戻り値": {"probability": "行ごとの上がる確率"}
    # }
    def probability_up(self, x: np.ndarray) -> np.ndarray:
        return np.mean([member.probability_up(x) for member in self.members], axis=0)


# {
#   "責務": {"EnsembleMove": "学習済みの大きさと変化の模型の予測を平均する"},
#   "フィールド": {"members": "学習済みの大きさと変化の模型の組"}
# }
class EnsembleMove:
    # {
    #   "責務": {"__init__": "平均する模型を決める"},
    #   "処理": ["組にして保持し、1つ以上あるか調べる"],
    #   "引数": {"members": "学習済みのMoveModelの並び"},
    #   "戻り値": [],
    #   "エラー": {"ValueError": "部品がない"}
    # }
    def __init__(self, members: Iterable[MoveModel]) -> None:
        self.members = _members(members)

    # {
    #   "責務": {"predict": "部品の大きさと変化の平均を返す"},
    #   "処理": ["部品ごとに予測して、大きさと変化を行ごとに平均する"],
    #   "引数": {"x": "特徴(1行以上)"},
    #   "戻り値": ["変化の大きさ(0以上の価格差)", "変化(符号付きの価格差)"]
    # }
    def predict(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        sizes, changes = zip(*(member.predict(x) for member in self.members), strict=True)
        return np.mean(sizes, axis=0), np.mean(changes, axis=0)


# {
#   "責務": {"ModelBundle": "1つの銘柄と時間幅の版として保存する模型と補正の値を保持する"},
#   "フィールド": {
#     "direction": "学習済みの方向の模型", "range": "学習済みの値幅の模型",
#     "change_calibrate": "補正の期間の実績の変化", "median_calibrate": "補正の期間の予想の中央",
#     "move": "学習済みの大きさと変化の模型"
#   },
#   "補足": ["tcnの向きと大きさの模型はsequenceの形で、入力はSequenceInputです"]
# }
@dataclass(frozen=True, eq=False)
class ModelBundle:
    direction: DirectionModel | EnsembleDirection
    range: RangeModel
    change_calibrate: np.ndarray
    median_calibrate: np.ndarray
    move: MoveModel | EnsembleMove


# {
#   "責務": {"Prediction": "1つの予測の時刻の予測を表す"},
#   "フィールド": {
#     "ts_ms": "予測の時刻のUTCエポックミリ秒", "direction": "上が1、下が-1、どちらとも言えないが0",
#     "confidence": "上がる確率と下がる確率の高い方", "expected": "予想の変化(中央)",
#     "low": "下側10%の変化", "high": "上側90%の変化", "range_confidence": "値幅の自信",
#     "decision": "建てる判定の方式。DECISIONSのどれか。未設定は空",
#     "ev_direction_size": "方向と大きさから求めた期待値(価格差)。未設定はnan",
#     "ev_change": "変化の直接予測の期待値(価格差)。未設定はnan",
#     "cost": "往復の費用の見積もり(価格差)。未設定はnan",
#     "entry": "方式で決めた建てる向き。買いが1、売りが-1、建てないが0",
#     "weight": "建玉の重み。重み付けを使わない場合は1。建てない場合は0"
#   }
# }
@dataclass(frozen=True)
class Prediction:
    ts_ms: int
    direction: int
    confidence: float
    expected: float
    low: float
    high: float
    range_confidence: float
    decision: str = ""
    ev_direction_size: float = math.nan
    ev_change: float = math.nan
    cost: float = math.nan
    entry: int = 0
    weight: float = 1.0


# {
#   "責務": {"range_confidence": "予想の中央の大きさに近い範囲に、実績が入る割合を返す"},
#   "処理": [
#     "補正の期間の、実績と予想の中央の差の大きさを求めて並べる",
#     "行ごとに、差が予想の中央の大きさの半分以下の割合を数える",
#     "予想の中央が0の行は0にする"
#   ],
#   "引数": {
#     "median": "予想の中央", "change_calibrate": "補正の期間の実績の変化",
#     "median_calibrate": "補正の期間の予想の中央"
#   },
#   "戻り値": {"confidence": "medianと同じ長さの0から1の割合"},
#   "エラー": {"NotEnoughData": "補正の値がない"}
# }
def range_confidence(
    median: np.ndarray, change_calibrate: np.ndarray, median_calibrate: np.ndarray
) -> np.ndarray:
    residual = np.sort(np.abs(change_calibrate - median_calibrate))
    if not len(residual):
        raise NotEnoughData("値幅の自信に使う補正の値がありません")
    inside = np.searchsorted(residual, _CONFIDENCE_BAND * np.abs(median), side="right")
    return np.where(median == 0, 0.0, inside / len(residual))


# {
#   "責務": {"combine": "方向の確率と値幅を、時刻ごとの予測にまとめる"},
#   "処理": [
#     "上がる確率と下がる確率の高い方を自信にする",
#     "下限以上の側を方向にし、どちらも下限未満なら0にする",
#     "中央を予想の変化にする"
#   ],
#   "引数": {
#     "ts_ms": "予測の時刻", "prob_up": "上がる確率", "low": "下側の値", "mid": "中央の値",
#     "high": "上側の値", "rconf": "値幅の自信", "threshold": "方向を出すのに必要な確率の下限"
#   },
#   "戻り値": {"predictions": "入力と同じ順の予測"},
#   "エラー": {"ValueError": "配列の長さがそろわない"}
# }
def combine(
    ts_ms: np.ndarray,
    prob_up: np.ndarray,
    low: np.ndarray,
    mid: np.ndarray,
    high: np.ndarray,
    rconf: np.ndarray,
    threshold: float = 0.55,
) -> list[Prediction]:
    predictions = []
    for ts, up, lower, middle, upper, confidence in zip(
        ts_ms, prob_up, low, mid, high, rconf, strict=True
    ):
        # 記録に使えるように、numpyの値をPythonの型にする
        up = float(up)
        down = 1.0 - up
        direction = 1 if up >= threshold else -1 if down >= threshold else 0
        predictions.append(
            Prediction(
                int(ts),
                direction,
                max(up, down),
                float(middle),
                float(lower),
                float(upper),
                float(confidence),
            )
        )
    return predictions


# {
#   "責務": {"_check_kind": "単体の模型の種類かを調べる"},
#   "処理": ["BASE_METHODSにあるか調べる"],
#   "引数": {"kind": "模型の種類"},
#   "戻り値": [],
#   "エラー": {"ValueError": "知らない種類"}
# }
def _check_kind(kind: str) -> None:
    if kind not in BASE_METHODS:
        raise ValueError(f"模型の種類が不明です: {kind}")


# {
#   "責務": {"_check_options": "模型の設定の組と補正の方式を検査する"},
#   "処理": ["一覧にない値なら失敗にする"],
#   "引数": {"profile": "設定の組", "calibration": "補正の方式"},
#   "戻り値": [],
#   "エラー": {"ValueError": "知らない値"}
# }
def _check_options(profile: str, calibration: str) -> None:
    if profile not in MODEL_PROFILES:
        raise ValueError(f"模型の設定の組が不明です: {profile}")
    if calibration not in CALIBRATIONS:
        raise ValueError(f"補正の方式が不明です: {calibration}")


# {
#   "責務": {"_classifier": "指定の手法の、学習前の分類器を作る"},
#   "処理": ["手法ごとの設定で作り、乱数の種を渡す"],
#   "引数": {
#     "kind": "BASE_METHODSのどれか", "seed": "乱数の種", "rows": "学習する行の数",
#     "profile": "模型の設定の組。regularizedは強い正則化"
#   },
#   "戻り値": {"classifier": "学習前の分類器"}
# }
def _classifier(kind: str, seed: int, rows: int, profile: str = "default"):
    strong = profile == "regularized"
    if kind == "logistic":
        c = _REGULARIZED_LOGISTIC_C if strong else 1.0
        return make_pipeline(
            StandardScaler(), LogisticRegression(C=c, max_iter=1000, random_state=seed)
        )
    if kind == "boosting":
        # 早期終了は検証用の行を乱数で抜き出すので、使わない
        extra = _REGULARIZED_BOOSTING if strong else {}
        return HistGradientBoostingClassifier(early_stopping=False, random_state=seed, **extra)
    if kind in _FORESTS:
        settings = _REGULARIZED_FOREST if strong else _FOREST_SETTINGS
        return _FORESTS[kind][0](**settings, random_state=seed)
    mlp = {**_MLP_SETTINGS, "alpha": _REGULARIZED_MLP_ALPHA} if strong else _MLP_SETTINGS
    return make_pipeline(
        StandardScaler(),
        MLPClassifier(**mlp, batch_size=min(_MLP_BATCH_ROWS, rows), random_state=seed),
    )


# {
#   "責務": {"_regressor": "指定の手法の、学習前の回帰を作る"},
#   "処理": [
#     "手法ごとの設定で作り、乱数の種を渡す",
#     "mlpは、特徴に加えて目標も標準化する"
#   ],
#   "引数": {
#     "kind": "BASE_METHODSのどれか", "seed": "乱数の種", "rows": "学習する行の数",
#     "profile": "模型の設定の組。regularizedは強い正則化"
#   },
#   "戻り値": {"regressor": "学習前の回帰"}
# }
def _regressor(kind: str, seed: int, rows: int, profile: str = "default"):
    strong = profile == "regularized"
    if kind == "logistic":
        alpha = _REGULARIZED_RIDGE_ALPHA if strong else 1.0
        return make_pipeline(StandardScaler(), Ridge(alpha=alpha, random_state=seed))
    if kind == "boosting":
        extra = _REGULARIZED_BOOSTING if strong else {}
        return HistGradientBoostingRegressor(early_stopping=False, random_state=seed, **extra)
    if kind in _FORESTS:
        settings = _REGULARIZED_FOREST if strong else _FOREST_SETTINGS
        return _FORESTS[kind][1](
            **settings, max_features=_FOREST_REGRESSION_FEATURES, random_state=seed
        )
    mlp = {**_MLP_SETTINGS, "alpha": _REGULARIZED_MLP_ALPHA} if strong else _MLP_SETTINGS
    network = MLPRegressor(**mlp, batch_size=min(_MLP_BATCH_ROWS, rows), random_state=seed)
    return TransformedTargetRegressor(
        regressor=make_pipeline(StandardScaler(), network), transformer=StandardScaler()
    )


# {
#   "責務": {"_fitted": "分類器か回帰を学習して返す"},
#   "処理": [
#     "学習する。mlpは反復の上限で終える設定なので、収束の警告を表示しない",
#     "木の組は、学習の後に予測を1つの並列にする"
#   ],
#   "引数": {
#     "kind": "BASE_METHODSのどれか", "estimator": "学習前の分類器か回帰",
#     "x": "学習の特徴", "target": "学習の目標"
#   },
#   "戻り値": {"estimator": "学習済みの、渡したものと同じ分類器か回帰"},
#   "副作用": {"estimator": "学習した状態にする"}
# }
def _fitted(kind: str, estimator, x: np.ndarray, target: np.ndarray):
    with warnings.catch_warnings():
        if kind == "mlp":
            warnings.simplefilter("ignore", ConvergenceWarning)
        estimator.fit(x, target)
    if kind in _FORESTS:
        # 並列の予測は足し算の順序が毎回変わり、同じ入力でも端の桁が変わる
        estimator.set_params(n_jobs=1)
    return estimator


# {
#   "責務": {"_clipped": "学習の目標の端の値を、分位点の値に置き換える"},
#   "処理": ["下側と上側の分位点を求め、その範囲に切る"],
#   "引数": {"target": "学習の目標(1件以上)"},
#   "戻り値": {"clipped": "切った値の新しい配列"}
# }
def _clipped(target: np.ndarray) -> np.ndarray:
    return np.clip(target, *np.quantile(target, _CLIP_QUANTILES))


# {
#   "責務": {"_members": "組み合わせる模型を組にする"},
#   "処理": ["組にして、1つ以上あるか調べる"],
#   "引数": {"members": "模型の並び"},
#   "戻り値": {"members": "模型の組"},
#   "エラー": {"ValueError": "部品がない"}
# }
def _members(members: Iterable) -> tuple:
    members = tuple(members)
    if not members:
        raise ValueError("組み合わせる模型がありません")
    return members


# {
#   "責務": {"_moved_rows": "変化なしでない行の特徴と、上がったかの値を返す"},
#   "処理": ["方向が0の行を除く", "上と下の両方があることを調べる"],
#   "引数": {"x": "特徴", "direction": "方向(1、-1、0)", "part": "エラーに表示する期間の名前"},
#   "戻り値": ["残した行の特徴", "上が1、下が0の配列"],
#   "エラー": {"NotEnoughData": "上と下の片方しかないか、どちらもない"}
# }
def _moved_rows(x: np.ndarray, direction: np.ndarray, part: str) -> tuple[np.ndarray, np.ndarray]:
    moved = direction != 0
    up = (direction[moved] > 0).astype(np.int8)
    if not (up == 1).any() or not (up == 0).any():
        raise NotEnoughData(f"{part}の期間に、上と下の両方の行がありません")
    return x[moved], up


# {
#   "責務": {"_raw_up": "分類器の補正前の上がる確率を返す"},
#   "処理": ["上の分類の確率を取り出して、float64にする"],
#   "引数": {"classifier": "上が1、下が0で学習した分類器", "x": "特徴"},
#   "戻り値": {"probability": "行ごとの確率"}
# }
def _raw_up(classifier, x: np.ndarray) -> np.ndarray:
    # 分類は0と1の順なので、2列目が上
    return classifier.predict_proba(x)[:, 1].astype(np.float64)
