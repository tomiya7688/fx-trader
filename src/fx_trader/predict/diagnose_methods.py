# {
#   "責務": {"diagnose_methods": "診断で比べる手法の登録(名前から、学習と予測の関数)を持つ"},
#   "補足": [
#     "手法は fit(frame, 学習の行) が predict(行) を返す形です。予測の符号が向き、大きさが強さです",
#     "標準化の平均と標準偏差、目的変数の切り落としの幅は、学習の行だけで決めます",
#     "外部の予想役(external/の8手法)は、名前に ext: を付けて登録します",
#     "必要な特徴の列がない手法は、MethodUnavailable で飛ばします"
#   ]
# }
from collections.abc import Callable, Iterable, Sequence

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge

from fx_trader.external.experts import external_inputs, external_names, fit_external_experts
from fx_trader.external.signals import SignalSettings
from fx_trader.predict.diagnose_frame import Frame

# 学習の行から作る予測関数。行の番号を受け取り、行ごとの予測(float64)を返す
Predict = Callable[[np.ndarray], np.ndarray]
# 学習の関数。frame と学習の行の番号から、予測関数を作る
Fit = Callable[[Frame, np.ndarray], Predict]
# 作り方。frame(外部の予想役の合図を作るための足を含む)から、学習の関数を作る
Make = Callable[[Frame], Fit]

EXTERNAL_PREFIX = "ext:"
# 縮めた線形の強さ。学習の行数に比例させる(行数が7万で約2000)
RIDGE_PER_ROW = 0.03
# 少数の特徴の線形に使う特徴(frameにある列だけを使う)
FEW = (
    "ret_5", "ret_15", "ret_60", "stoch", "rsi", "donchian", "day_low", "day_open",
    "round_gap", "atr_rate",
)  # fmt: skip
# 組み込みの手法の名前。順序は表示の順
DEFAULT_METHODS = ("reversal", "day_trend", "ridge_few", "ridge_all", "shallow_boost")
# 少数の線形に最低限必要な列の数
_MIN_FEW = 3


# {
#   "責務": {"MethodUnavailable": "手法を作るのに必要な材料(特徴の列、足)がないことを表す例外"},
#   "フィールド": {}
# }
class MethodUnavailable(ValueError):
    pass


# {
#   "責務": {"MethodRegistry": "手法の名前から、手法の作り方への登録を持つ"},
#   "フィールド": {"_makers": "名前から作り方の表。登録の順を保つ"},
#   "補足": ["テストや呼び出し側は、自分の登録を作って差し替えられます"]
# }
class MethodRegistry:
    # {
    #   "責務": {"__init__": "空の登録を作る"},
    #   "引数": {},
    #   "戻り値": []
    # }
    def __init__(self) -> None:
        self._makers: dict[str, Make] = {}

    # {
    #   "責務": {"register": "手法の作り方を、名前で登録する"},
    #   "引数": {"name": "手法の名前", "make": "frameから学習の関数を作る関数"},
    #   "戻り値": [],
    #   "副作用": {"登録": "名前を追加する"},
    #   "エラー": {"ValueError": "名前が空か、登録済み"}
    # }
    def register(self, name: str, make: Make) -> None:
        if not name or name in self._makers:
            raise ValueError(f"手法の名前が空か、登録済みです: {name!r}")
        self._makers[name] = make

    # {
    #   "責務": {"names": "登録した手法の名前を、登録の順で返す"},
    #   "引数": {},
    #   "戻り値": {"names": "名前の一覧"}
    # }
    def names(self) -> list[str]:
        return list(self._makers)

    # {
    #   "責務": {"build": "指定の手法を、frameで使える学習の関数にする"},
    #   "処理": ["登録にない名前は断る", "材料がない手法は、理由つきで飛ばす"],
    #   "引数": {"frame": "行", "names": "手法の名前"},
    #   "戻り値": {"used": "名前から学習の関数の表", "skipped": "飛ばした名前から理由の表"},
    #   "エラー": {"ValueError": "登録にない名前"}
    # }
    def build(self, frame: Frame, names: Iterable[str]) -> tuple[dict[str, Fit], dict[str, str]]:
        chosen = list(names)
        unknown = [name for name in chosen if name not in self._makers]
        if unknown:
            raise ValueError(f"知らない手法です: {unknown}。使える手法: {', '.join(self._makers)}")
        used: dict[str, Fit] = {}
        skipped: dict[str, str] = {}
        for name in chosen:
            try:
                used[name] = self._makers[name](frame)
            except MethodUnavailable as error:
                skipped[name] = str(error)
        return used, skipped


# {
#   "責務": {"resolve_names": "指定の手法の名前を、登録の名前にする"},
#   "処理": ["外部の予想役の素の名前にext:を付ける", "組み込みとext:付きはそのまま", "重複は除く"],
#   "引数": {"names": "指定の名前"},
#   "戻り値": {"names": "登録の名前(指定の順)"},
#   "エラー": {"ValueError": "知らない名前"}
# }
def resolve_names(names: Iterable[str]) -> list[str]:
    known = {*DEFAULT_METHODS, *(EXTERNAL_PREFIX + name for name in external_names())}
    resolved: list[str] = []
    for name in names:
        full = EXTERNAL_PREFIX + name if name in external_names() else name
        if full not in known:
            raise ValueError(f"知らない手法です: {name}。使える手法: {', '.join(sorted(known))}")
        if full not in resolved:
            resolved.append(full)
    return resolved


# {
#   "責務": {"default_registry": "組み込みの5手法と、外部の予想役の8手法を登録した登録を作る"},
#   "引数": {},
#   "戻り値": {"registry": "新しい登録(呼ぶたびに別のもの)"}
# }
def default_registry() -> MethodRegistry:
    registry = MethodRegistry()
    registry.register("reversal", _combo(("ret_15", "ret_60", "stoch"), -1.0))
    registry.register("day_trend", _combo(("day_low", "day_open"), 1.0))
    registry.register("ridge_few", _linear(FEW))
    registry.register("ridge_all", _linear(None))
    registry.register("shallow_boost", _boost)
    for name in external_names():
        registry.register(EXTERNAL_PREFIX + name, _external(name))
    return registry


# {
#   "責務": {"_standardizer": "学習の行だけで、列ごとの平均と標準偏差を求める"},
#   "引数": {"frame": "行", "rows": "学習の行", "columns": "列の位置"},
#   "戻り値": {"standardize": "行の番号から標準化した値を返す関数"}
# }
def _standardizer(frame: Frame, rows: np.ndarray, columns: Sequence[int]):
    train = frame.matrix[np.ix_(rows, columns)]
    mean, spread = train.mean(axis=0), train.std(axis=0) + 1e-9

    def standardize(selected: np.ndarray) -> np.ndarray:
        return (frame.matrix[np.ix_(selected, columns)] - mean) / spread

    return standardize


# {
#   "責務": {"_combo": "指定の特徴の標準化の平均に、符号を掛けた手法の作り方を返す"},
#   "引数": {"names": "特徴の名前", "sign": "掛ける符号(反転は-1)"},
#   "戻り値": {"make": "手法の作り方"},
#   "エラー": {"MethodUnavailable": "作る時に、列がない"}
# }
def _combo(names: Sequence[str], sign: float) -> Make:
    def make(frame: Frame) -> Fit:
        missing = [name for name in names if name not in frame.names]
        if missing:
            raise MethodUnavailable(f"特徴の列がありません(群が足りません): {missing}")
        columns = [frame.names.index(name) for name in names]

        def fit(_frame: Frame, rows: np.ndarray) -> Predict:
            standardize = _standardizer(frame, rows, columns)
            return lambda selected: sign * standardize(selected).mean(axis=1)

        return fit

    return make


# {
#   "責務": {"_target": "学習の行の結果を、学習期間の標準偏差の4倍で切って返す"},
#   "引数": {"frame": "行", "rows": "学習の行"},
#   "戻り値": {"target": "切った結果(bp)"}
# }
def _target(frame: Frame, rows: np.ndarray) -> np.ndarray:
    values = frame.ret_bp[rows]
    limit = 4.0 * float(values.std()) if len(values) > 1 else 0.0
    return np.clip(values, -limit, limit) if limit > 0 else values


# {
#   "責務": {"_linear": "縮めた線形(Ridge)の手法の作り方を返す"},
#   "引数": {"names": "使う特徴の名前。Noneなら全部"},
#   "戻り値": {"make": "手法の作り方"},
#   "エラー": {"MethodUnavailable": "作る時に、使える列が少ない"}
# }
def _linear(names: Sequence[str] | None) -> Make:
    def make(frame: Frame) -> Fit:
        chosen = frame.names if names is None else tuple(n for n in names if n in frame.names)
        if len(chosen) < _MIN_FEW:
            raise MethodUnavailable(f"使える特徴の列が{_MIN_FEW}本未満です")
        columns = [frame.names.index(name) for name in chosen]

        def fit(_frame: Frame, rows: np.ndarray) -> Predict:
            standardize = _standardizer(frame, rows, columns)
            model = Ridge(alpha=RIDGE_PER_ROW * len(rows)).fit(
                standardize(rows), _target(frame, rows)
            )
            return lambda selected: model.predict(standardize(selected))

        return fit

    return make


# {
#   "責務": {"_boost": "浅い勾配ブースティングの手法の作り方"},
#   "引数": {"frame": "行"},
#   "戻り値": {"fit": "学習の関数"}
# }
def _boost(frame: Frame) -> Fit:
    columns = list(range(len(frame.names)))

    def fit(_frame: Frame, rows: np.ndarray) -> Predict:
        standardize = _standardizer(frame, rows, columns)
        model = HistGradientBoostingRegressor(
            max_depth=3, max_iter=80, learning_rate=0.05, l2_regularization=50.0,
            min_samples_leaf=int(min(400, max(20, len(rows) // 20))), random_state=0,
        )  # fmt: skip
        model.fit(standardize(rows), _target(frame, rows))
        return lambda selected: model.predict(standardize(selected))

    return fit


# {
#   "責務": {"_external": "外部の予想役1つの手法の作り方を返す"},
#   "処理": [
#     "合図は、予測の時刻までに終わった足だけから作る(external_inputs)",
#     "学習の行だけで、合図からATRを1とした変化への対応を作る(fit_external_experts)"
#   ],
#   "引数": {"name": "外部の予想役の名前(ext:なし)"},
#   "戻り値": {"make": "手法の作り方"},
#   "エラー": {"MethodUnavailable": "作る時に、足か結果(ATR)がない"}
# }
def _external(name: str) -> Make:
    def make(frame: Frame) -> Fit:
        if frame.series is None or frame.pos is None or frame.atr_unit is None:
            raise MethodUnavailable("1分足がない行では、外部の予想役を使えません")
        inputs = external_inputs(
            frame.series, frame.pos, SignalSettings(bar_min=frame.step_min), [name]
        )
        values = inputs[name]

        def fit(_frame: Frame, rows: np.ndarray) -> Predict:
            maps = fit_external_experts(inputs, rows, frame.atr_unit)
            return lambda selected: maps[name].predict(values[selected])

        return fit

    return make
