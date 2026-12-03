# {
#   "責務": {
#     "predict.models": "方向、値幅、大きさと変化の模型を学習し、自信を補正して予測にまとめる"
#   },
#   "補足": ["入力は行が時刻、列が特徴の行列です。正解が作れない行は呼ぶ側で除きます"]
# }
import math
import os
import warnings
from collections.abc import Iterable
from dataclasses import dataclass
from importlib.util import find_spec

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
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from fx_trader.predict.calibration import DEFAULT_KIND, Calibrator, apply_any
from fx_trader.predict.gpu_mlp import GpuMLPClassifier, GpuMLPRegressor, production_device
from fx_trader.predict.metrics import conformal_margin
from fx_trader.predict.timeweight import (
    fit_calibrator_weighted,
    sample_weight_kwargs,
    weighted_conformal_margin,
)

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
# 確率の補正の方式。plattとisotonicはcalibration.py、sigmoidは素のPlattの補正(_Platt)
CALIBRATIONS: tuple[str, ...] = ("platt", "isotonic", "sigmoid")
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
    #   "引数": {
    #     "p": "分類器の確率", "up": "上がったら1、下がったら0",
    #     "weight": "行ごとの重み(Noneは全部同じ)"
    #   },
    #   "戻り値": {"self": "自分"}
    # }
    def fit(self, p: np.ndarray, up: np.ndarray, weight: np.ndarray | None = None) -> _Platt:
        self._model.fit(self._logit(p), np.asarray(up), sample_weight=weight)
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
    #     "profile": "模型の設定の組(MODEL_PROFILES)",
    #     "calibration": "確率の補正の方式(CALIBRATIONS)。既定はplatt"
    #   },
    #   "戻り値": [],
    #   "エラー": {"ValueError": "知らない種類、設定の組、補正の方式"}
    # }
    def __init__(
        self, kind: str, seed: int = 0, profile: str = "default", calibration: str = DEFAULT_KIND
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
    #     "補正の行の確率と実績から、較正(既定はPlatt)を作る"
    #   ],
    #   "引数": {
    #     "x": "学習の特徴", "direction": "学習の方向(1、-1、0)",
    #     "x_calibrate": "補正の特徴", "direction_calibrate": "補正の方向",
    #     "sample_weight": "学習の行ごとの時間減衰の重み(省略は全部同じ)",
    #     "calibrate_weight": "補正の行ごとの重み(省略は全部同じ。新しい行を重くして直近で当てはめる)"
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
        sample_weight: np.ndarray | None = None,
        calibrate_weight: np.ndarray | None = None,
    ) -> None:
        x, up = _moved_rows(x, direction, "学習")
        x_calibrate, up_calibrate = _moved_rows(x_calibrate, direction_calibrate, "補正")
        # 時間減衰の標本重み(timeweight.decay_weights)。変化なしの行を除いた行に合わせる
        w = None if sample_weight is None else np.asarray(sample_weight)[direction != 0]
        # 以前に保存した模型には設定の組がないので、従来の値にする
        profile = getattr(self, "profile", "default")
        estimator = _classifier(self.kind, self.seed, len(up), profile)
        classifier = _fitted(self.kind, estimator, x, up, w)
        kind = getattr(self, "calibration", DEFAULT_KIND)
        wc = None
        if calibrate_weight is not None:
            wc = np.asarray(calibrate_weight)[direction_calibrate != 0]
        raw = _raw_up(classifier, x_calibrate)
        if kind == "sigmoid":
            calibrator = _Platt().fit(raw, up_calibrate, wc)
        elif wc is None:
            calibrator = Calibrator.fit(kind, raw, up_calibrate)
        else:
            calibrator = fit_calibrator_weighted(kind, raw, up_calibrate, wc)
        self._classifier, self._calibrator = classifier, calibrator

    # {
    #   "責務": {"probability_up": "変化なしでない場合に上がる確率を、補正して返す"},
    #   "処理": ["分類器の確率を求める", "単調回帰で補正する", "0から1の範囲にする"],
    #   "引数": {"x": "特徴(1行以上)"},
    #   "戻り値": {"probability": "行ごとの上がる確率"},
    #   "補足": ["学習した後に呼びます"]
    # }
    def probability_up(self, x: np.ndarray) -> np.ndarray:
        return apply_any(self._calibrator, _raw_up(self._classifier, x))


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
        self.margin = 0.0

    # {
    #   "責務": {"fit": "変化なしを含む全行で、3つの分位点を学習する"},
    #   "処理": ["分位点ごとに回帰を作って学習する"],
    #   "引数": {"x": "学習の特徴", "change": "値の変化。有限の値", "sample_weight": "行ごとの時間減衰の重み(省略は全部同じ)"},
    #   "戻り値": [],
    #   "副作用": {"self": "学習済みの回帰を置き換える"}
    # }
    def fit(
        self, x: np.ndarray, change: np.ndarray, sample_weight: np.ndarray | None = None
    ) -> None:
        self._models = tuple(
            HistGradientBoostingRegressor(
                loss="quantile", quantile=quantile, early_stopping=False, random_state=self.seed
            ).fit(x, change, sample_weight=sample_weight)
            for quantile in _QUANTILES
        )

    # {
    #   "責務": {"predict": "行ごとの下側10%、中央、上側90%の値を返す"},
    #   "処理": ["3つの回帰で予測する", "行ごとに小さい順に並べる", "共形化の広げ幅で下側と上側を広げる(中央は越えない)"],
    #   "引数": {"x": "特徴(1行以上)"},
    #   "戻り値": ["下側の値", "中央の値", "上側の値"],
    #   "補足": ["学習した後に呼びます"]
    # }
    def predict(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        values = np.sort(np.stack([model.predict(x) for model in self._models]), axis=0)
        low, mid, high = values
        # 保存済みの古い版はmarginを持たないので、0として扱う
        margin = getattr(self, "margin", 0.0)
        return np.minimum(low - margin, mid), mid, np.maximum(high + margin, mid)

    # {
    #   "責務": {"conformalize": "補正の期間の実績で、範囲の被覆を名目にそろえる広げ幅を求めて保存する(CQR)"},
    #   "処理": ["広げる前の範囲を求める", "metrics.conformal_marginで広げ幅を求める"],
    #   "引数": {"x": "補正の特徴", "change": "補正の期間の実際の変化", "target": "名目の被覆(既定0.8)", "sample_weight": "行ごとの時間減衰の重み。渡すと重みつきの共形化(直近の行を重く見る)"},
    #   "戻り値": [],
    #   "副作用": {"self.margin": "広げ幅を置き換える。負なら範囲を狭める"},
    #   "補足": ["補正の期間は学習に使っていない期間にします。方向と取引の判定は変わりません"]
    # }
    def conformalize(
        self,
        x: np.ndarray,
        change: np.ndarray,
        target: float = 0.8,
        sample_weight: np.ndarray | None = None,
    ) -> None:
        self.margin = 0.0
        low, _, high = self.predict(x)
        if sample_weight is None:
            margin = conformal_margin(low, high, change, target)
        else:
            margin = weighted_conformal_margin(low, high, change, target, sample_weight)
        self.margin = 0.0 if margin is None else float(margin)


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
        _check_options(profile, DEFAULT_KIND)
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
    #   "引数": {"x": "学習の特徴", "change": "値の変化。有限の値", "sample_weight": "行ごとの時間減衰の重み(省略は全部同じ)"},
    #   "戻り値": [],
    #   "副作用": {"self": "2つの回帰を置き換える。失敗した場合は変えない"},
    #   "エラー": {"NotEnoughData": "学習の行がない"}
    # }
    def fit(
        self, x: np.ndarray, change: np.ndarray, sample_weight: np.ndarray | None = None
    ) -> None:
        change = np.asarray(change, dtype=np.float64)
        if not len(change):
            raise NotEnoughData("大きさと変化の学習の行がありません")
        size, signed = (
            _fitted(
                self.kind,
                _regressor(self.kind, self.seed, len(change), getattr(self, "profile", "default")),
                x,
                _clipped(target),
                sample_weight,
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
#   "責務": {"WithSymbol": "銘柄をまとめて学んだ模型に、予測の時の銘柄の番号の列を足して渡す"},
#   "フィールド": {"model": "まとめて学んだ模型(向き、値幅、大きさのどれか)", "symbol_id": "この版の銘柄の番号"},
#   "処理": ["特徴の最後の列に銘柄の番号を足してから、元の模型で予測する", "他の属性(kind、marginなど)は元の模型へ渡す"],
#   "補足": ["まとめて学ぶ時の列と同じ並びです。使う側(予測、最終確認)は、特徴の列を変えずに済みます"]
# }
class WithSymbol:
    # {
    #   "責務": {"__init__": "模型と銘柄の番号を持つ"},
    #   "引数": {"model": "まとめて学んだ模型", "symbol_id": "銘柄の番号"},
    #   "戻り値": []
    # }
    def __init__(self, model, symbol_id: int) -> None:
        self.model = model
        self.symbol_id = int(symbol_id)

    # {
    #   "責務": {"__getattr__": "持っていない属性を元の模型から返す"},
    #   "引数": {"name": "属性の名前"},
    #   "戻り値": {"value": "元の模型の属性"},
    #   "エラー": {"AttributeError": "特殊な名前か、元の模型にもない"}
    # }
    def __getattr__(self, name: str):
        # 復元の途中でmodelが無い時の再帰を避ける
        if name.startswith("__") or name == "model":
            raise AttributeError(name)
        return getattr(self.model, name)

    # {
    #   "責務": {"_wide": "特徴の最後に銘柄の番号の列を足す"},
    #   "引数": {"x": "特徴(行×列)"},
    #   "戻り値": {"wide": "列が1つ増えた特徴"}
    # }
    def _wide(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x)
        return np.column_stack([x, np.full(len(x), self.symbol_id, dtype=x.dtype)])

    # {
    #   "責務": {"probability_up": "向きの模型の確率を、番号の列を足して返す"},
    #   "引数": {"x": "特徴"},
    #   "戻り値": {"probability": "上がる確率"}
    # }
    def probability_up(self, x: np.ndarray) -> np.ndarray:
        return self.model.probability_up(self._wide(x))

    # {
    #   "責務": {"predict": "値幅や大きさの模型の予測を、番号の列を足して返す"},
    #   "引数": {"x": "特徴"},
    #   "戻り値": {"values": "元の模型の予測そのまま"}
    # }
    def predict(self, x: np.ndarray):
        return self.model.predict(self._wide(x))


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
#   "責務": {"_forest_class": "木の組の手法の、分類と回帰のクラスを返す"},
#   "処理": [
#     "指定がなければ、LightGBMがある環境では速いLightGBMの版、ない環境ではscikit-learnにする",
#     "環境変数FX_TRADER_FORESTがlightgbmかsklearnなら、その版にする",
#     "ExtraTreesは切り替えない"
#   ],
#   "引数": {"kind": "_FORESTSのどれか", "position": "0は分類、1は回帰"},
#   "戻り値": {"model_class": "学習前の模型のクラス"},
#   "エラー": {"ValueError": "知らない指定", "ImportError": "指定したLightGBMがない"}
# }
def _forest_class(kind: str, position: int):
    setting = os.environ.get("FX_TRADER_FOREST", "").strip().lower()
    if setting not in ("", "lightgbm", "sklearn"):
        raise ValueError(f"FX_TRADER_FORESTはlightgbmかsklearnです: {setting}")
    if not setting:
        setting = "lightgbm" if find_spec("lightgbm") else "sklearn"
    if kind != "random_forest" or setting != "lightgbm":
        return _FORESTS[kind][position]
    from fx_trader.predict import light_forest

    return (light_forest.LightForestClassifier, light_forest.LightForestRegressor)[position]


# {
#   "責務": {"_gpu_mlp_settings": "GPUのニューラルネットに渡す、共通の設定を返す"},
#   "引数": {"mlp": "小さなニューラルネットの設定"},
#   "戻り値": {"settings": "層、罰、周回の上限"}
# }
def _gpu_mlp_settings(mlp: dict) -> dict:
    return {k: mlp[k] for k in ("hidden_layer_sizes", "alpha", "max_iter")}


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
        return _forest_class(kind, 0)(**settings, random_state=seed)
    mlp = {**_MLP_SETTINGS, "alpha": _REGULARIZED_MLP_ALPHA} if strong else _MLP_SETTINGS
    if production_device() == "cuda":
        # GPUではまとめる行を大きくするので、まとまりの大きさは指定しない
        return make_pipeline(
            StandardScaler(), GpuMLPClassifier(**_gpu_mlp_settings(mlp), random_state=seed)
        )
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
        return _forest_class(kind, 1)(
            **settings, max_features=_FOREST_REGRESSION_FEATURES, random_state=seed
        )
    mlp = {**_MLP_SETTINGS, "alpha": _REGULARIZED_MLP_ALPHA} if strong else _MLP_SETTINGS
    if production_device() == "cuda":
        network = GpuMLPRegressor(**_gpu_mlp_settings(mlp), random_state=seed)
    else:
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
#     "x": "学習の特徴", "target": "学習の目標", "sample_weight": "行ごとの重み(Noneは全部同じ)"
#   },
#   "戻り値": {"estimator": "学習済みの、渡したものと同じ分類器か回帰"},
#   "副作用": {"estimator": "学習した状態にする"}
# }
def _fitted(kind: str, estimator, x: np.ndarray, target: np.ndarray, sample_weight=None):
    with warnings.catch_warnings():
        if kind == "mlp":
            warnings.simplefilter("ignore", ConvergenceWarning)
        estimator.fit(x, target, **sample_weight_kwargs(estimator, sample_weight))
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
