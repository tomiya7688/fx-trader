# {
#   "責務": {
#     "calibration": "上がる確率の予測を、過去の結果で較正(Platt・isotonic)し、較正の良さ(ECE・傾き)を測る"
#   },
#   "補足": [
#     "較正は、学習に使わなかった(後ろの)行の予測と結果だけで作る。検証の行は使わない",
#     "返す値は、符号が向き(0.5を境に)、大きさが自信になる『確率-0.5』の形に揃える",
#     "設計は docs/features/method-improvements.md の「確率の較正」"
#   ]
# }
from dataclasses import dataclass

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

_EPS = 1e-6


# {
#   "責務": {"logit": "確率を対数オッズにする(端は切る)"},
#   "引数": {"p": "確率"},
#   "戻り値": {"values": "対数オッズ"}
# }
def logit(p: np.ndarray) -> np.ndarray:
    q = np.clip(np.asarray(p, dtype=np.float64), _EPS, 1 - _EPS)
    return np.log(q / (1 - q))


# {
#   "責務": {"Calibrator": "予測確率から実際に上がった率への単調な対応(Platt か isotonic)"},
#   "フィールド": {"kind": "platt か isotonic", "_model": "学習した対応"},
#   "補足": ["isotonicは平らな区間を作るため、同じ値が並ぶ(順位の細かさは減る)"]
# }
@dataclass
class Calibrator:
    kind: str
    _model: object
    constant: float | None = None

    # {
    #   "責務": {"fit": "予測確率と実際の上げ(1/0)から較正を作る"},
    #   "引数": {"kind": "platt か isotonic", "p": "予測確率", "up": "上がったか(1/0)"},
    #   "戻り値": {"calibrator": "Calibrator"},
    #   "エラー": {"ValueError": "kindが違う、または上下の片方しかない"},
    #   "補足": ["plattの傾きが0以下(順位が逆か無い)なら、向きを反転させないよう、上げ率の定数にする"]
    # }
    @classmethod
    def fit(cls, kind: str, p: np.ndarray, up: np.ndarray) -> Calibrator:
        up = np.asarray(up, dtype=int)
        if len(set(up.tolist())) < 2:
            raise ValueError("上と下の両方の行が要ります")
        if kind == "platt":
            model = LogisticRegression(C=1e6, max_iter=200).fit(logit(p)[:, None], up)
            # 順位に力が無い(傾きが0以下)時は、確率を上げ率の定数にして、逆向きの自信を作らない
            constant = None if model.coef_[0, 0] > 0 else float(up.mean())
            return cls(kind, model, constant)
        if kind == "isotonic":
            return cls(
                kind, IsotonicRegression(out_of_bounds="clip", y_min=0.01, y_max=0.99).fit(p, up)
            )
        raise ValueError(f"知らない較正です: {kind}")

    # {
    #   "責務": {"apply": "予測確率を較正した確率にする"},
    #   "引数": {"p": "予測確率"},
    #   "戻り値": {"calibrated": "較正した上がる確率"}
    # }
    def apply(self, p: np.ndarray) -> np.ndarray:
        if self.constant is not None:
            return np.full(len(np.asarray(p)), self.constant, dtype=np.float64)
        if self.kind == "platt":
            return self._model.predict_proba(logit(p)[:, None])[:, 1]
        return self._model.predict(np.asarray(p, dtype=np.float64))


# {
#   "責務": {"ece": "期待較正誤差(10区画の、予測の平均と実際の率の差の、件数の重み付き平均)"},
#   "引数": {"p": "予測確率", "up": "上がったか(1/0)", "bins": "区画数"},
#   "戻り値": {"ece": "0に近いほど較正されている"}
# }
def ece(p: np.ndarray, up: np.ndarray, bins: int = 10) -> float:
    p = np.asarray(p, dtype=np.float64)
    up = np.asarray(up, dtype=np.float64)
    index = np.minimum((p * bins).astype(int), bins - 1)
    total = 0.0
    for k in range(bins):
        m = index == k
        if m.any():
            total += abs(p[m].mean() - up[m].mean()) * m.mean()
    return float(total)


# {
#   "責務": {"slope": "実際の上げを、予測の対数オッズで回帰した傾き(1が較正済み、1未満は自信過剰)"},
#   "引数": {"p": "予測確率", "up": "上がったか(1/0)"},
#   "戻り値": {"slope": "傾き"}
# }
def slope(p: np.ndarray, up: np.ndarray) -> float:
    model = LogisticRegression(C=1e6, max_iter=200).fit(
        logit(p)[:, None], np.asarray(up, dtype=int)
    )
    return float(model.coef_[0, 0])


# 既定の較正の方法。isotonicは端の値がノイズに合って過信になる(実測の傾き0.4)ため、Plattにする
DEFAULT_KIND = "platt"


# {
#   "責務": {"apply_any": "Calibratorでも、従来のisotonic回帰(保存済みの版)でも、較正した確率にする"},
#   "引数": {"calibrator": "CalibratorかIsotonicRegression", "p": "予測確率"},
#   "戻り値": {"calibrated": "0から1に収めた、較正した上がる確率"},
#   "補足": ["保存済みの版の互換のために、applyを持たない回帰はpredictで求める"]
# }
def apply_any(calibrator: object, p: np.ndarray) -> np.ndarray:
    if hasattr(calibrator, "apply"):
        return np.clip(calibrator.apply(p), 0.0, 1.0)
    return np.clip(calibrator.predict(p), 0.0, 1.0)
