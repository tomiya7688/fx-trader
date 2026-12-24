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
    shrink: float = 1.0
    base: float = 0.5

    # {
    #   "責務": {"fit": "予測確率と実際の上げ(1/0)から較正を作る"},
    #   "引数": {"kind": "platt か isotonic", "p": "予測確率", "up": "上がったか(1/0)"},
    #   "戻り値": {"calibrator": "Calibrator"},
    #   "エラー": {"ValueError": "kindが違う、または上下の片方しかない"},
    #   "補足": [
    #     "plattの傾きが0以下(順位が逆か無い)なら、向きを反転させないよう、上げ率の定数にする",
    #     "plattは、補正の期間の前半で当てはめ後半で測った傾き(時間が進むと傾きが下がる非定常性)で、対数オッズを上げ率の側へ縮める。入力は時間順にする"
    #   ]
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
            return cls(kind, model, constant, _shrink_factor(p, up), float(up.mean()))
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
            if self.shrink >= 1.0:
                return self._model.predict_proba(logit(p)[:, None])[:, 1]
            base = float(logit(np.array([self.base]))[0])
            z = self._model.decision_function(logit(p)[:, None])
            return 1.0 / (1.0 + np.exp(-(self.shrink * z + (1.0 - self.shrink) * base)))
        return self._model.predict(np.asarray(p, dtype=np.float64))


# 傾きを測るのに必要な、補正の行の最小の数(前半の当てはめと後半の測定の両方)
_MIN_SPLIT_ROWS = 200
# 補正の期間の前半の割合
_SPLIT_SHARE = 0.6


# {
#   "責務": {"_shrink_factor": "補正の期間の中で、前半で当てはめた較正の、後半での傾きを返す(0から1)"},
#   "処理": [
#     "時間順の行を前半と後半に分け、前半でPlattを当てはめる",
#     "後半で、実際の上げを較正後の対数オッズで回帰した傾きに標準誤差の2倍を足した値を、0から1に収めて返す(雑音だけで縮めない)"
#   ],
#   "引数": {"p": "予測確率(時間順)", "up": "上がったか(1/0)"},
#   "戻り値": {"factor": "1なら縮めない。行が足りない、片方の向きしかない、前半の傾きが0以下なら1"},
#   "補足": ["補正の期間と検証の期間の間でも、傾きは下がる(実測で約0.4から0.7)ので、同じ縮めを当てる"]
# }
def _shrink_factor(p: np.ndarray, up: np.ndarray) -> float:
    p, up = np.asarray(p, dtype=np.float64), np.asarray(up, dtype=int)
    cut = int(len(p) * _SPLIT_SHARE)
    if min(cut, len(p) - cut) < _MIN_SPLIT_ROWS:
        return 1.0
    if len(set(up[:cut].tolist())) < 2 or len(set(up[cut:].tolist())) < 2:
        return 1.0
    first = LogisticRegression(C=1e6, max_iter=200).fit(logit(p[:cut])[:, None], up[:cut])
    if not first.coef_[0, 0] > 0:
        return 1.0
    z = first.decision_function(logit(p[cut:])[:, None])
    later = LogisticRegression(C=1e6, max_iter=200).fit(z[:, None], up[cut:])
    # 傾きの標準誤差(情報量の平方根の逆数)。雑音で1未満に出ただけの時は縮めない
    q = later.predict_proba(z[:, None])[:, 1]
    information = float((q * (1 - q) * (z - z.mean()) ** 2).sum())
    error = 1.0 / np.sqrt(information) if information > 0 else 0.0
    return float(min(1.0, max(0.0, later.coef_[0, 0] + 2.0 * error)))


# {
#   "責務": {"ece": "期待較正誤差(10区画の、予測の平均と実際の率の差の、件数の重み付き平均)"},
#   "処理": [
#     "予測と結果の両方が有限の行だけを使う(非有限の行は区画に入れず、分母の件数にも数えない)",
#     "残った行を区画に分け、区画ごとの差を残った件数の割合で重み付けして足す"
#   ],
#   "引数": {"p": "予測確率", "up": "上がったか(1/0)", "bins": "区画数"},
#   "戻り値": {"ece": "0に近いほど較正されている。有限の行が1つも無ければnan"},
#   "補足": ["非有限の行を分母に残すと、落とした分だけ誤差が過小に出るため、除いてから正規化する"]
# }
def ece(p: np.ndarray, up: np.ndarray, bins: int = 10) -> float:
    p = np.asarray(p, dtype=np.float64)
    up = np.asarray(up, dtype=np.float64)
    keep = np.isfinite(p) & np.isfinite(up)
    p, up = p[keep], up[keep]
    if len(p) == 0:
        return float("nan")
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
