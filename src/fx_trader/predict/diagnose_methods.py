# {
#   "責務": {"diagnose_methods": "診断で比べる手法の登録(名前から、学習と予測の関数)を持つ"},
#   "補足": [
#     "手法は fit(frame, 学習の行) が predict(行) を返す形です。予測の符号が向き、大きさが強さです",
#     "標準化の平均と標準偏差、目的変数の切り落としの幅は、学習の行だけで決めます",
#     "外部の予想役(external/の8手法)は、名前に ext: を付けて登録します",
#     "必要な特徴の列がない手法は、MethodUnavailable で飛ばします",
#     "新手法(NEW_METHODS)は DEFAULT_METHODS に入れず、--methods で足します"
#   ]
# }
from collections.abc import Callable, Iterable, Sequence

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import QuantileTransformer

from fx_trader.external.experts import external_inputs, external_names, fit_external_experts
from fx_trader.external.signals import SignalSettings
from fx_trader.predict import timeweight as tw
from fx_trader.predict.diagnose_capitulation import (
    FEATURE_NAMES,
    capitulation_features,
    capitulation_fit,
    pool_members,
)
from fx_trader.predict.diagnose_capitulation import (
    METHOD_NAME as CAPITULATION,
)
from fx_trader.predict.diagnose_extra import calendar_columns, lag_columns, range_change_column
from fx_trader.predict.diagnose_frame import Frame
from fx_trader.predict.expected_value import ExpectedValueModel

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
# 新手法の名前。登録の順
NEW_METHODS = ("calm_reversal", "reversal_tail", "pooled_ridge", "ridge_lags", "ridge_crypto")
# 暗号資産専用の手法の名前(既存の新手法の一覧は変えない)。診断の鍵と試した数は、指定した時だけ増える
CRYPTO_METHODS = (CAPITULATION,)
# 2026-12の改善で足した手法(既存の一覧は変えない)。診断の鍵と試した数は、指定した時だけ増える
IMPROVED_METHODS = ("logit_rank", "ridge_sign", "ev_rank")
# 予測が「上がる確率-0.5」の手法。較正(予測と実際の上げ率)を表に出す
PROBABILITY_METHODS = (CAPITULATION, "logit_rank")
# 予測0が「建てられない行」の手法。予測0の行を、分布と評価の対象から除く
ABSTAINING_METHODS = (CAPITULATION,)
# 反転の合図に使う特徴(標準化の平均に-1を掛ける)
_REVERSAL = ("ret_15", "ret_60", "stoch")
# トレンド日らしさに使う特徴と、方向の一貫性に使う特徴
_TREND = ("atr_rate", "vol_ratio", "adx")
_DIRECTION = ("ret_5", "ret_15", "ret_60", "ret_240", "ret_1440")
# 見送る閾値の候補(トレンド日らしさの学習の行の分位)。1.0は見送らない
_CALM_QUANTILES = (0.4, 0.6, 0.8, 1.0)
# 閾値を選ぶ時の、建てる行(反転の強さの絶対値が学習の行の上位の割合)
_CALM_TOP = 0.3
# 平均−尾の罰の、尾(下側5%点)の係数と分位、区画の件数が少ない時に0へ縮める件数
_TAIL_LAMBDA = 0.05
_TAIL_QUANTILE = 0.05
_CELL_N0 = 100.0
# 反転の強さの区画の境目(学習の行の絶対値の分位)と、トレンド日らしさの区画の境目
_STRENGTH_EDGES = (0.5, 0.8, 0.95)
_TREND_EDGES = (0.25, 0.5, 0.75)
# 他の銘柄の行が、これより少なければプールに入れない
_MIN_POOL_ROWS = 500
# 急落後の反発の学習に必要な行数の下限。これ未満なら予測は0(見送り)
_MIN_CAPITULATION_ROWS = 2000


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
    known = {
        *DEFAULT_METHODS, *NEW_METHODS, *CRYPTO_METHODS, *IMPROVED_METHODS,
        *(EXTERNAL_PREFIX + name for name in external_names())
    }  # fmt: skip
    resolved: list[str] = []
    for name in names:
        full = EXTERNAL_PREFIX + name if name in external_names() else name
        if full not in known:
            raise ValueError(f"知らない手法です: {name}。使える手法: {', '.join(sorted(known))}")
        if full not in resolved:
            resolved.append(full)
    return resolved


# {
#   "責務": {"default_registry": "組み込み5手法、新手法5つ、外部の予想役8手法を登録した登録を作る"},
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
    registry.register("calm_reversal", _calm_reversal)
    registry.register("reversal_tail", _reversal_tail)
    registry.register("pooled_ridge", _pooled_ridge)
    registry.register("ridge_lags", _extra_ridge(lag_columns))
    registry.register("ridge_crypto", _extra_ridge(_crypto_columns))
    registry.register(CAPITULATION, _capitulation_pool)
    registry.register("logit_rank", _logit_rank)
    registry.register("ridge_sign", _ridge_sign)
    registry.register("ev_rank", _ev_rank)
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
#   "責務": {"_weighted": "時間減衰の標本重み(半減期)つきで学習する。半減期は timeweight の既定(なし/日数/auto)に従う"},
#   "処理": [
#     "既定がなし(None)なら重みなしで学習する(従来と同じ)",
#     "autoなら、学習の行の内側の歩進(最後の3四半期)で候補の半減期を比べて選ぶ。基準は学習の行の最後の時刻で、未来を使わない",
#     "重みは学習の最後の時刻を基準に、新しい行ほど大きくする"
#   ],
#   "引数": {"frame": "行", "rows": "学習の行", "build": "build(学習の行, 重みかNone) が予測関数を返す関数"},
#   "戻り値": {"predict": "予測関数"}
# }
def _weighted(
    frame: Frame, rows: np.ndarray, build: Callable[[np.ndarray, np.ndarray | None], Predict]
) -> Predict:
    halflife = tw.default_halflife()
    ts = frame.ts_ms[rows]
    ref = float(ts.max())
    if halflife == "auto":
        gap = 2.0 * frame.horizon_min * 60_000.0

        def fit_score(train, w, val):
            return build(rows[train], w)(rows[val])

        halflife, _ = tw.select_halflife(ts, frame.ret_bp[rows] > 0, fit_score, ref, gap_ms=gap)
    weight = None if halflife is None else tw.decay_weights(ts, ref, halflife)
    return build(rows, weight)


# {
#   "責務": {"_fixed_halflife": "autoを使わない手法(プールする手法)用に、既定の半減期を日数かNoneで返す。autoは365日"},
#   "引数": {},
#   "戻り値": {"halflife_days": "日数かNone"}
# }
def _fixed_halflife() -> float | None:
    halflife = tw.default_halflife()
    return 365.0 if halflife == "auto" else halflife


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
            def build(sub: np.ndarray, w: np.ndarray | None) -> Predict:
                standardize = _standardizer(frame, sub, columns)
                model = Ridge(alpha=RIDGE_PER_ROW * len(sub)).fit(
                    standardize(sub), _target(frame, sub), sample_weight=w
                )
                return lambda selected: model.predict(standardize(selected))

            return _weighted(frame, rows, build)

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
        def build(sub: np.ndarray, w: np.ndarray | None) -> Predict:
            standardize = _standardizer(frame, sub, columns)
            model = HistGradientBoostingRegressor(
                max_depth=3, max_iter=80, learning_rate=0.05, l2_regularization=50.0,
                min_samples_leaf=int(min(400, max(20, len(sub) // 20))), random_state=0,
            )  # fmt: skip
            model.fit(standardize(sub), _target(frame, sub), sample_weight=w)
            return lambda selected: model.predict(standardize(selected))

        return _weighted(frame, rows, build)

    return fit


# {
#   "責務": {"_logit_rank": "ランク特徴(正規分布に変換)のロジスティック回帰の手法の作り方"},
#   "処理": [
#     "学習の行だけで、特徴を正規分布に変換する(分位変換)。外れ値の影響を減らす",
#     "上がるか(1/0)をロジスティック回帰(C=0.05)で学び、上がる確率-0.5を予測にする"
#   ],
#   "引数": {"frame": "行"},
#   "戻り値": {"fit": "学習の関数"},
#   "補足": [
#     "5分格子の歩進で、基準のロジットより正解率とAUCが少し高かった",
#     "docs/features/method-improvements.md"
#   ]
# }
def _logit_rank(frame: Frame) -> Fit:
    def fit(_frame: Frame, rows: np.ndarray) -> Predict:
        def build(sub: np.ndarray, w: np.ndarray | None) -> Predict:
            train = np.nan_to_num(frame.matrix[sub])
            transform = QuantileTransformer(
                n_quantiles=min(200, len(sub)), output_distribution="normal",
                subsample=60_000, random_state=0,
            ).fit(train)  # fmt: skip

            def ranked(selected: np.ndarray) -> np.ndarray:
                return np.clip(transform.transform(np.nan_to_num(frame.matrix[selected])), -4, 4)

            up = (frame.ret_bp[sub] > 0).astype(int)
            if up.min() == up.max():
                return lambda selected: np.zeros(len(selected))
            model = LogisticRegression(C=0.05, max_iter=300).fit(ranked(sub), up, sample_weight=w)
            return lambda selected: model.predict_proba(ranked(selected))[:, 1] - 0.5

        return _weighted(frame, rows, build)

    return fit


# {
#   "責務": {"_ridge_sign": "目標を向き(+1/-1)にしたRidgeの手法の作り方"},
#   "処理": ["標準化した全特徴で、先のリターンの符号を回帰する。大きな動きに引かれない"],
#   "引数": {"frame": "行"},
#   "戻り値": {"fit": "学習の関数"},
#   "補足": [
#     "既存のridge_all等は先のリターンそのもの(4σで切る)を回帰し、裾に引かれて順位が弱かった"
#   ]
# }
def _ridge_sign(frame: Frame) -> Fit:
    columns = list(range(len(frame.names)))

    def fit(_frame: Frame, rows: np.ndarray) -> Predict:
        def build(sub: np.ndarray, w: np.ndarray | None) -> Predict:
            standardize = _standardizer(frame, sub, columns)
            sign = np.where(frame.ret_bp[sub] > 0, 1.0, -1.0)
            model = Ridge(alpha=RIDGE_PER_ROW * len(sub)).fit(
                standardize(sub), sign, sample_weight=w
            )
            return lambda selected: model.predict(standardize(selected))

        return _weighted(frame, rows, build)

    return fit


# {
#   "責務": {"_ev_rank": "期待値(上がる確率×予想される値幅)で順位を付ける手法の作り方"},
#   "処理": [
#     "学習の行だけで、向き(順位変換のロジット)と値幅(Ridge)を学ぶ",
#     "予測は期待値の大きさ(bp、符号が向き)"
#   ],
#   "引数": {"frame": "行"},
#   "戻り値": {"fit": "学習の関数"},
#   "補足": [
#     "暗号資産の4時間先で、確率だけの順位より上位10%の費用後が+4.7bp(-1.0bpから)",
#     "docs/features/method-improvements.md"
#   ]
# }
def _ev_rank(frame: Frame) -> Fit:
    def fit(_frame: Frame, rows: np.ndarray) -> Predict:
        def build(sub: np.ndarray, w: np.ndarray | None) -> Predict:
            train = np.nan_to_num(frame.matrix[sub])
            try:
                model = ExpectedValueModel.fit(train, frame.ret_bp[sub], sample_weight=w)
            except ValueError:
                return lambda selected: np.zeros(len(selected))
            return lambda selected: model.score(np.nan_to_num(frame.matrix[selected]))

        return _weighted(frame, rows, build)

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


# {
#   "責務": {"_scaler": "学習の行だけで、列ごとの平均と標準偏差を求め、標準化する関数を返す"},
#   "処理": ["標準偏差が0の列は1として割る(one-hotの列が検証で初めて現れても振れない)"],
#   "引数": {"matrix": "行×列", "rows": "学習の行"},
#   "戻り値": {"standardize": "行の番号から標準化した値を返す関数"}
# }
def _scaler(matrix: np.ndarray, rows: np.ndarray):
    train = matrix[rows]
    mean, spread = train.mean(axis=0), train.std(axis=0)
    spread = np.where(spread > 1e-9, spread, 1.0)
    return lambda selected: (matrix[selected] - mean) / spread


# {
#   "責務": {"_need": "指定の特徴の列の位置を返す"},
#   "引数": {"frame": "行", "names": "特徴の名前"},
#   "戻り値": {"columns": "列の位置"},
#   "エラー": {"MethodUnavailable": "列がない"}
# }
def _need(frame: Frame, names: Sequence[str]) -> list[int]:
    missing = [name for name in names if name not in frame.names]
    if missing:
        raise MethodUnavailable(f"特徴の列がありません(群が足りません): {missing}")
    return [frame.names.index(name) for name in names]


# {
#   "責務": {"_trend_inputs": "反転の合図と、トレンド日らしさの材料を、行ごとの配列にする"},
#   "引数": {"frame": "行"},
#   "戻り値": {"reversal": "反転の3列", "trend": "atr_rate、vol_ratio、adxと方向の一貫性の4列"},
#   "補足": ["方向の一貫性は、あるret_5からret_1440の符号の平均の絶対値です(0から1)"],
#   "エラー": {"MethodUnavailable": "必要な列がない"}
# }
def _trend_inputs(frame: Frame) -> tuple[np.ndarray, np.ndarray]:
    reversal = frame.matrix[:, _need(frame, _REVERSAL)]
    parts = frame.matrix[:, _need(frame, _TREND)]
    direction = [frame.names.index(name) for name in _DIRECTION if name in frame.names]
    consistency = np.abs(np.sign(frame.matrix[:, direction]).mean(axis=1))
    return reversal, np.column_stack([parts, consistency])


# {
#   "責務": {"_reversal_and_trend": "学習の行で標準化し、反転の強さとトレンド日らしさを返す"},
#   "引数": {"reversal": "反転の3列", "trend": "トレンド日らしさの4列", "rows": "学習の行"},
#   "戻り値": {"score": "行の番号から(反転の強さ, トレンド日らしさ)を返す関数"}
# }
def _reversal_and_trend(reversal: np.ndarray, trend: np.ndarray, rows: np.ndarray):
    standardize_r, standardize_t = _scaler(reversal, rows), _scaler(trend, rows)

    def score(selected: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return -standardize_r(selected).mean(axis=1), standardize_t(selected).mean(axis=1)

    return score


# {
#   "責務": {"_penalized": "向きを揃えた損益の、平均−尾の罰(平均+係数×下側5%点)を返す"},
#   "引数": {"values": "向きを揃えた損益(bp)"},
#   "戻り値": {"value": "罰を引いた値。件数がなければ-inf"}
# }
def _penalized(values: np.ndarray) -> float:
    if not len(values):
        return float("-inf")
    return float(values.mean() + _TAIL_LAMBDA * np.quantile(values, _TAIL_QUANTILE))


# {
#   "責務": {"_calm_reversal": "トレンド日らしくない時だけ反転を建てる手法の作り方"},
#   "処理": [
#     "学習の行で、反転の強さとトレンド日らしさを標準化して求める",
#     "反転の強さが上位30%の行で、「平均−尾の罰」が最大の見送る閾値を選ぶ",
#     "予測は、閾値以下なら反転の強さ、超えたら0(見送り)"
#   ],
#   "引数": {"frame": "行"},
#   "戻り値": {"fit": "学習の関数"},
#   "エラー": {"MethodUnavailable": "作る時に、必要な列がない"}
# }
def _calm_reversal(frame: Frame) -> Fit:
    reversal, trend = _trend_inputs(frame)

    def fit(_frame: Frame, rows: np.ndarray) -> Predict:
        score = _reversal_and_trend(reversal, trend, rows)
        strength, state = score(rows)
        strong = np.abs(strength) >= np.quantile(np.abs(strength), 1.0 - _CALM_TOP)
        gross = np.sign(strength) * frame.ret_bp[rows]
        best, limit = float("-inf"), float("inf")
        for share in _CALM_QUANTILES:
            cut = float(np.quantile(state, share)) if share < 1.0 else float("inf")
            value = _penalized(gross[strong & (state <= cut) & np.isfinite(gross)])
            if value > best:
                best, limit = value, cut

        def predict(selected: np.ndarray) -> np.ndarray:
            strength, state = score(selected)
            return np.where(state <= limit, strength, 0.0)

        return predict

    return fit


# {
#   "責務": {"_reversal_tail": "反転の強さ×トレンド日らしさの区画ごとの「平均−尾の罰」で建てる"},
#   "処理": [
#     "学習の行で、反転の強さの絶対値とトレンド日らしさを、分位の境目で区画に分ける",
#     "区画ごとに、向きを揃えた損益の平均+0.05×下側5%点を、件数/(件数+100)で縮める",
#     "予測は、区画の値が正なら反転の向きに区画の値、0以下なら0(見送り)"
#   ],
#   "引数": {"frame": "行"},
#   "戻り値": {"fit": "学習の関数"},
#   "エラー": {"MethodUnavailable": "作る時に、必要な列がない"}
# }
def _reversal_tail(frame: Frame) -> Fit:
    reversal, trend = _trend_inputs(frame)

    def fit(_frame: Frame, rows: np.ndarray) -> Predict:
        score = _reversal_and_trend(reversal, trend, rows)
        strength, state = score(rows)
        strong_edges = np.quantile(np.abs(strength), _STRENGTH_EDGES)
        trend_edges = np.quantile(state, _TREND_EDGES)
        gross = np.sign(strength) * frame.ret_bp[rows]

        def cell(strength: np.ndarray, state: np.ndarray) -> np.ndarray:
            width = len(trend_edges) + 1
            return np.searchsorted(strong_edges, np.abs(strength)) * width + np.searchsorted(
                trend_edges, state
            )

        cells = cell(strength, state)
        table = np.zeros((len(strong_edges) + 1) * (len(trend_edges) + 1))
        for number in range(len(table)):
            inside = gross[(cells == number) & np.isfinite(gross)]
            if len(inside):
                value = _penalized(inside) * len(inside) / (len(inside) + _CELL_N0)
                table[number] = max(value, 0.0)

        def predict(selected: np.ndarray) -> np.ndarray:
            strength, state = score(selected)
            return np.sign(strength) * table[cell(strength, state)]

        return predict

    return fit


# {
#   "責務": {"_pooled_ridge": "銘柄ごとに標準化した特徴を1つのRidgeに合算して予測する"},
#   "処理": [
#     "学習の行は、対象の学習の行と、他の銘柄の「確定が学習の行の最大の確定時刻以前」の行",
#     "特徴は銘柄ごとに、その銘柄の学習の行の平均と標準偏差で標準化する",
#     "目的変数は先リターン(bp)÷予測の時刻のATR(bp)(切り落とす)。予測はATR(bp)を掛けてbpに戻す"
#   ],
#   "引数": {"frame": "行。peersに他の銘柄の行を持つ"},
#   "戻り値": {"fit": "学習の関数"},
#   "エラー": {"MethodUnavailable": "他の銘柄の行かATRがない、使える特徴が少ない"}
# }
def _pooled_ridge(frame: Frame) -> Fit:
    if not frame.peers or frame.atr_bp is None:
        raise MethodUnavailable("他の銘柄の行がありません(プールする銘柄がありません)")
    peers = dict(frame.peers)
    if any(item.atr_bp is None for item in peers.values()):
        raise MethodUnavailable("他の銘柄にATRがありません")
    shared = [
        name
        for name in FEW
        if name in frame.names and all(name in item.names for item in peers.values())
    ]
    if len(shared) < _MIN_FEW:
        raise MethodUnavailable(f"共通の特徴の列が{_MIN_FEW}本未満です")

    def table(item: Frame) -> np.ndarray:
        return item.matrix[:, [item.names.index(name) for name in shared]]

    def usable(item: Frame) -> np.ndarray:
        return np.isfinite(item.ret_bp) & np.isfinite(item.atr_bp) & (item.atr_bp > 0)

    def fit(_frame: Frame, rows: np.ndarray) -> Predict:
        cutoff, first = frame.avail_ms[rows].max(), frame.ts_ms[rows].min()
        own = rows[usable(frame)[rows]]
        parts = [(frame, own)]
        for item in peers.values():
            chosen = np.flatnonzero(
                (item.avail_ms <= cutoff) & (item.ts_ms >= first) & usable(item)
            )
            if len(chosen) >= _MIN_POOL_ROWS:
                parts.append((item, chosen))
        features = [_scaler(table(item), chosen)(chosen) for item, chosen in parts]
        y = np.concatenate([item.ret_bp[chosen] / item.atr_bp[chosen] for item, chosen in parts])
        limit = 4.0 * float(y.std()) if len(y) > 1 else 0.0
        y = np.clip(y, -limit, limit) if limit > 0 else y
        # 時間減衰の重み。基準は学習の行の最後(確定の時刻の最大)で、全銘柄の行に同じ基準を使う
        halflife = _fixed_halflife()
        weight = (
            None
            if halflife is None
            else tw.decay_weights(
                np.concatenate([item.ts_ms[chosen] for item, chosen in parts]),
                float(frame.ts_ms[rows].max()),
                halflife,
            )
        )
        model = Ridge(alpha=RIDGE_PER_ROW * len(y)).fit(
            np.vstack(features), y, sample_weight=weight
        )
        standardize = _scaler(table(frame), own)
        atr = np.where(np.isfinite(frame.atr_bp) & (frame.atr_bp > 0), frame.atr_bp, 0.0)
        return lambda selected: model.predict(standardize(selected)) * atr[selected]

    return fit


# {
#   "責務": {"_crypto_columns": "暗号資産に固有の特徴(時間帯、曜日、値動きの変化)の列を作る"},
#   "引数": {"frame": "足を持つ行"},
#   "戻り値": {"names": "列の名前", "matrix": "行×列"},
#   "エラー": {"ValueError": "足がない行"}
# }
def _crypto_columns(frame: Frame) -> tuple[tuple[str, ...], np.ndarray]:
    names, matrix = calendar_columns(frame)
    return (*names, "range_change"), np.column_stack([matrix, range_change_column(frame)])


# {
#   "責務": {"_extra_ridge": "ridge_fewの特徴に、diagnoseの中だけの追加の列を足したRidgeを作る"},
#   "引数": {"columns": "frameから(列の名前, 行列)を作る関数。足がなければValueError"},
#   "戻り値": {"make": "手法の作り方"},
#   "エラー": {"MethodUnavailable": "作る時に、足かATRがない、使える列が少ない"}
# }
def _extra_ridge(columns: Callable[[Frame], tuple[tuple[str, ...], np.ndarray]]) -> Make:
    def make(frame: Frame) -> Fit:
        chosen = [frame.names.index(name) for name in FEW if name in frame.names]
        if len(chosen) < _MIN_FEW:
            raise MethodUnavailable(f"使える特徴の列が{_MIN_FEW}本未満です")
        try:
            _, extra = columns(frame)
        except ValueError as error:
            raise MethodUnavailable(str(error)) from error
        matrix = np.column_stack([frame.matrix[:, chosen], extra])

        def fit(_frame: Frame, rows: np.ndarray) -> Predict:
            def build(sub: np.ndarray, w: np.ndarray | None) -> Predict:
                standardize = _scaler(matrix, sub)
                model = Ridge(alpha=RIDGE_PER_ROW * len(sub)).fit(
                    standardize(sub), _target(frame, sub), sample_weight=w
                )
                return lambda selected: model.predict(standardize(selected))

            return _weighted(frame, rows, build)

        return fit

    return make


# {
#   "責務": {"_capitulation_pool": "急落後の反発の作り方。4銘柄を合わせ、四半期ごとに学習し直す"},
#   "処理": [
#     "対象とpeersから、BTC、ETH、XRP、SOLの行を選び、各行の特徴を一度だけ作る(BTCの動きを渡す)",
#     "学習の行は、確定時刻が学習の時点以前の、4銘柄の行(銘柄を合わせる)",
#     "予測の行が学習の期間より後なら、その四半期の始まりまでに確定した行で学習し直す",
#     "ロジスティックと浅い勾配ブースティングの確率の平均から0.5を引いたものを予測にする"
#   ],
#   "引数": {"frame": "行。銘柄名、1分足、peers(他の銘柄の行)を持つ"},
#   "戻り値": {"fit": "学習の関数"},
#   "補足": [
#     "四半期ごとの学習は参照実装の歩進と同じです。学習の行は四半期の始まり以前に確定した行",
#     "特徴がnanの行(直前の1日に取引のない5分がある行など)は、予測0(建てない)で、学習にも使いません"
#   ],
#   "エラー": {"MethodUnavailable": "銘柄名や足がない、対象が4銘柄でない、BTCの足がない"}
# }
def _capitulation_pool(frame: Frame) -> Fit:
    try:
        members, lead = pool_members(frame)
    except ValueError as error:
        raise MethodUnavailable(str(error)) from error
    tables = {
        name: capitulation_features(item.series, lead, item.ts_ms, item.traded_ms)
        for name, item in members.items()
    }
    own = tables[frame.symbol]
    assert own.shape[1] == len(FEATURE_NAMES)

    def pooled(cutoff: int, first: int):
        parts = []
        for name, item in members.items():
            table = tables[name]
            keep = (
                (item.avail_ms <= cutoff)
                & (item.ts_ms >= first)
                & np.isfinite(table).all(axis=1)
                & np.isfinite(item.ret_bp)
            )
            parts.append((table[keep], item.ret_bp[keep] > 0, item.ts_ms[keep]))
        return (
            np.vstack([p[0] for p in parts]),
            np.concatenate([p[1] for p in parts]),
            np.concatenate([p[2] for p in parts]),
        )

    def fit(_frame: Frame, rows: np.ndarray) -> Predict:
        cutoff, first = int(frame.avail_ms[rows].max()), int(frame.ts_ms[rows].min())
        models: dict[int, Callable | None] = {}

        def model(at: int):
            if at not in models:
                matrix, up, when_rows = pooled(at, first)
                # 時間減衰の重み。基準はその四半期の学習の最後(at)。半減期なしなら重みなし
                halflife = _fixed_halflife()
                weight = None if halflife is None else tw.decay_weights(when_rows, at, halflife)
                models[at] = (
                    capitulation_fit(matrix, up.astype(int), weight)
                    if len(up) >= _MIN_CAPITULATION_ROWS
                    else None
                )
            return models[at]

        def score(selected: np.ndarray) -> np.ndarray:
            out = np.zeros(len(selected))
            # 学習の期間より後の行は、その四半期の始まりで学習し直した模型で予測する
            when = frame.ts_ms[selected]
            starts = np.where(when > cutoff, np.maximum(_quarter_start_ms(when), cutoff), cutoff)
            values = own[selected]
            good = np.isfinite(values).all(axis=1)
            for at in np.unique(starts):
                inside = good & (starts == at)
                predict = model(int(at))
                if inside.any() and predict is not None:
                    out[inside] = predict(values[inside])
            return out

        return score

    return fit


# {
#   "責務": {"_quarter_start_ms": "時刻を含む、暦の四半期(UTC)の始まりのミリ秒を返す"},
#   "引数": {"ts_ms": "時刻"},
#   "戻り値": {"starts": "四半期の始まり(ミリ秒)"}
# }
def _quarter_start_ms(ts_ms: np.ndarray) -> np.ndarray:
    months = np.asarray(ts_ms, dtype=np.int64).astype("datetime64[ms]").astype("datetime64[M]")
    first = (months.astype(np.int64) // 3 * 3).astype("datetime64[M]")
    return first.astype("datetime64[ms]").astype(np.int64)
