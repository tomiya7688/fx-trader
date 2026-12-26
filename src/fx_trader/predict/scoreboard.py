# {
#   "責務": {"scoreboard": "予想の変更を固定した同じ条件で測り、版どうしの差と採用の可否を出す"},
#   "補足": ["設計は docs/features/prediction-scoreboard.md。注文は送りません"]
# }
from collections.abc import Callable, Sequence
from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np

from fx_trader.models import MINUTE_MS
from fx_trader.predict import regime_parts
from fx_trader.predict.calibration import Calibrator
from fx_trader.predict.features import build_features
from fx_trader.predict.labels import make_labels
from fx_trader.predict.metrics import conformal_margin
from fx_trader.predict.series import Series
from fx_trader.predict.sessions import FX_CRYPTO_RULE
from fx_trader.predict.splits import walk_forward

_DAY_MS = 86_400_000
# 荒さを測る足の本数(1分足)
VOL_WINDOWS = (60, 240, 1440, 10080)
_SCALE_WINDOW = 1440
# 目的の外れ値を切る分位点(models.pyと同じ考え)
_CLIP = (0.005, 0.995)
_MIN_TRAIN_ROWS = 200
PRIMARY = ("size_err", "pinball", "brier", "money")


# {
#   "責務": {"Variant": "物差しで比べる1つの版の作り方"},
#   "フィールド": {
#     "name": "版の名前", "scale": "値幅と範囲の目的を直前の荒さで割る",
#     "vol_features": "荒さの材料を足す", "pooled": "市場の全銘柄をまとめて学ぶ",
#     "label_spreads": "向きの学習で、この倍のスプレッドを超える動きだけを使う",
#     "cross": "他の通貨・資産との関係の列を足す", "regime": "局面の列を足す",
#     "macro": "外部市場の日足の列(株価指数・VIX・金利・ドル・金・原油)を足す",
#     "btc": "為替の行にBTCの動きの列を足す",
#     "cot": "為替の行にCFTCの建玉の偏りの列を足す",
#     "trend": "為替の行に流れの列（残りの長さ・ペースの継続など4列）を足す",
#     "regime_parts": "局面の部品の列(日の局面、直前の変動の段階、暦と季節、VIXとS&P500の印)を足す",
#     "regime_parts_calendar": "局面の部品から暦の列を足すか(版11は外す。falseなら5列だけ)"
#   }
# }
@dataclass(frozen=True)
class Variant:
    name: str
    scale: bool = False
    vol_features: bool = False
    pooled: bool = False
    label_spreads: float = 1.0
    cross: bool = False
    regime: bool = False
    macro: bool = False
    btc: bool = False
    cot: bool = False
    trend: bool = False
    regime_parts: bool = False
    regime_parts_calendar: bool = True


# {
#   "責務": {"variant_from_spec": "設定の版の記述から、版を作る"},
#   "処理": ["判定の指定(targets、against)を除いて、版の作り方にする"],
#   "引数": {"spec": "設定の版の辞書"},
#   "戻り値": {"variant": "版"}
# }
def variant_from_spec(spec: dict) -> Variant:
    return Variant(**{k: v for k, v in spec.items() if k not in ("targets", "against")})


# {
#   "責務": {"FoldConfig": "歩進の分け方"},
#   "フィールド": {
#     "train_days": "学習の日数", "calibrate_days": "補正の日数", "test_days": "検証の日数"
#   }
# }
@dataclass(frozen=True)
class FoldConfig:
    train_days: int
    calibrate_days: int
    test_days: int


# {
#   "責務": {"CostConfig": "建てた時の費用の前提"},
#   "フィールド": {
#     "fee_per_side": "片道の手数料(値の比)", "slippage_spreads": "片道のすべり(スプレッドの倍)",
#     "holding_per_day": "1日持つ費用(値の比)"
#   }
# }
@dataclass(frozen=True)
class CostConfig:
    fee_per_side: float
    slippage_spreads: float
    holding_per_day: float


# {
#   "責務": {"Rows": "1銘柄の、予測の時刻ごとの材料と正解"},
#   "フィールド": {
#     "ts_ms": "予測の時刻", "x": "今の特徴", "vol": "荒さの材料", "change": "中値の変化(価格差)",
#     "close": "予測の時の中値", "spread": "予測の時のスプレッド", "scale": "直前の荒さ(価格差)",
#     "symbol": "銘柄の番号", "horizon_min": "時間幅", "step_min": "予測の間隔",
#     "cross": "他との関係の列(欠けはnan)。付けていなければNone", "regime": "局面の列。同じ扱い",
#     "macro": "外部市場の日足の列(時刻×列、欠けはnan)。付けていなければNone",
#     "btc": "為替の行に足すBTCの列(時刻×列、欠けはnan)。付けていなければNone",
#     "cot": "為替の行に足す建玉の偏りの列(時刻×1、欠けはnan)。付けていなければNone",
#     "trend": "為替の行に足す流れの列(時刻×4、欠けはnan)。付けていなければNone",
#     "regime_parts": "局面の部品の列(時刻×列、欠けはnan)。付けていなければNone"
#   }
# }
@dataclass(frozen=True, eq=False)
class Rows:
    ts_ms: np.ndarray
    x: np.ndarray
    vol: np.ndarray
    change: np.ndarray
    close: np.ndarray
    spread: np.ndarray
    scale: np.ndarray
    symbol: np.ndarray
    horizon_min: int
    step_min: int
    cross: np.ndarray | None = None
    regime: np.ndarray | None = None
    macro: np.ndarray | None = None
    btc: np.ndarray | None = None
    cot: np.ndarray | None = None
    trend: np.ndarray | None = None
    regime_parts: np.ndarray | None = None


# {
#   "責務": {"Predictions": "1つの版の、全分割の検証の行の予想"},
#   "フィールド": {
#     "ts_ms": "予測の時刻", "symbol": "銘柄の番号", "change": "実際の変化", "close": "中値",
#     "spread": "スプレッド", "p_up": "上がる確率", "size": "予想の大きさ(価格差)",
#     "low": "範囲の下側(価格差)", "high": "範囲の上側", "base_size": "模型なしの基準の大きさ",
#     "cost": "建てた時の費用(値の比)", "overlap": "同じ時に重なる建玉の数"
#   }
# }
@dataclass(frozen=True, eq=False)
class Predictions:
    ts_ms: np.ndarray
    symbol: np.ndarray
    change: np.ndarray
    close: np.ndarray
    spread: np.ndarray
    p_up: np.ndarray
    size: np.ndarray
    low: np.ndarray
    high: np.ndarray
    base_size: np.ndarray
    cost: np.ndarray
    overlap: int


# {
#   "責務": {"_squared_sum": "1分の対数変化の2乗の累積和を、先頭に0を足して返す"},
#   "引数": {"series": "1分足"},
#   "戻り値": {"total": "長さが足の数+1の累積和"}
# }
def _squared_sum(series: Series) -> np.ndarray:
    step = np.diff(np.log(series.close), prepend=np.log(series.close[:1]))
    return np.concatenate(([0.0], np.cumsum(step * step)))


# {
#   "責務": {"_recent_variance": "行ごとに、直前の本数の1分変化の2乗の平均を返す"},
#   "引数": {"total": "累積和", "index": "行ごとの最後の足の位置", "window": "本数"},
#   "戻り値": {"variance": "1分あたりの分散"}
# }
def _recent_variance(total: np.ndarray, index: np.ndarray, window: int) -> np.ndarray:
    first = np.maximum(index - window + 1, 1)
    return (total[index + 1] - total[first]) / np.maximum(index + 1 - first, 1)


# {
#   "責務": {"recent_scale": "直前の荒さから、時間幅の間に動く大きさの目安(価格差)を作る"},
#   "処理": [
#     "直前の足の1分変化の分散に時間幅を掛けて平方根を取り、中値を掛ける",
#     "スプレッドより小さくしない"
#   ],
#   "引数": {
#     "series": "1分足", "index": "行ごとの最後の足の位置", "horizon_min": "時間幅(分)",
#     "window": "足の本数"
#   },
#   "戻り値": {"scale": "行ごとの目安。正の値"}
# }
def recent_scale(
    series: Series, index: np.ndarray, horizon_min: int, window: int = _SCALE_WINDOW
) -> np.ndarray:
    variance = _recent_variance(_squared_sum(series), index, window)
    scale = series.close[index] * np.sqrt(np.maximum(variance, 0.0) * horizon_min)
    return np.maximum(scale, series.spread[index])


# {
#   "責務": {"volatility_columns": "荒さの材料(複数の窓と、1日前と1週前の同じ時間帯)を作る"},
#   "処理": [
#     "窓ごとの1分あたりの荒さを対数にする",
#     "予測の時刻の1日前と7日前から時間幅の間の荒さを求める。足が半分に満たなければnan"
#   ],
#   "引数": {"series": "1分足", "index": "行ごとの最後の足の位置", "horizon_min": "時間幅(分)"},
#   "戻り値": ["行×列の行列(float32)", "列の名前"]
# }
def volatility_columns(
    series: Series, index: np.ndarray, horizon_min: int
) -> tuple[np.ndarray, tuple[str, ...]]:
    total = _squared_sum(series)
    columns = [
        0.5 * np.log(_recent_variance(total, index, window) + 1e-14) for window in VOL_WINDOWS
    ]
    names = [f"vol_{window}" for window in VOL_WINDOWS]
    now = series.ts_ms[index] + MINUTE_MS
    for label, back in (("vol_prev_day", _DAY_MS), ("vol_prev_week", 7 * _DAY_MS)):
        first = np.searchsorted(series.ts_ms, now - back)
        stop = np.searchsorted(series.ts_ms, now - back + horizon_min * MINUTE_MS)
        count = stop - first
        found = count >= horizon_min / 2
        mean = (total[stop] - total[first]) / np.maximum(count, 1)
        columns.append(np.where(found, 0.5 * np.log(mean + 1e-14), np.nan))
        names.append(label)
    return np.column_stack(columns).astype(np.float32), tuple(names)


# {
#   "責務": {"make_rows": "1銘柄の足から、物差しの行を作る"},
#   "処理": ["今の特徴を作る", "正解が作れる行だけを残す", "荒さの目安と材料を付ける"],
#   "引数": {
#     "series": "1分足", "horizon_min": "時間幅(分)", "step_min": "予測の間隔(分)",
#     "groups": "追加の特徴の群", "market": "fxかcrypto", "symbol": "銘柄の番号",
#     "weekend_closed": "指標の条件で為替の週末を数えないか"
#   },
#   "戻り値": {"rows": "行"}
# }
def make_rows(
    series: Series,
    horizon_min: int,
    step_min: int,
    groups: Sequence[str],
    market: str,
    symbol: int,
    weekend_closed: bool = False,
) -> Rows:
    features = build_features(
        series, step_min=step_min, others={}, groups=groups, weekend_closed=weekend_closed
    )
    labels = make_labels(series, features.index, horizon_min, market=market)
    keep = labels.valid
    index = features.index[keep]
    return Rows(
        ts_ms=features.ts_ms[keep],
        x=features.matrix[keep],
        vol=volatility_columns(series, index, horizon_min)[0],
        change=labels.change[keep],
        close=series.close[index].copy(),
        spread=labels.spread[keep],
        scale=recent_scale(series, index, horizon_min),
        symbol=np.full(len(index), symbol, dtype=np.int16),
        horizon_min=horizon_min,
        step_min=step_min,
    )


# {
#   "責務": {"Learner": "全部の版で同じ学習の道具。GPUのXGBoost、なければscikit-learnの木"},
#   "フィールド": {"device": "指定の装置", "trees": "本数", "used": "実際に使った道具と装置"}
# }
class Learner:
    # {
    #   "責務": {"__init__": "装置と本数を決める"},
    #   "処理": ["装置の指定がcudaでXGBoostがあればXGBoostを使う"],
    #   "引数": {
    #     "device": "cudaかcpu", "trees": "木の本数", "depth": "深さ", "rate": "効き",
    #     "seed": "乱数の種"
    #   },
    #   "戻り値": []
    # }
    def __init__(
        self,
        device: str = "cuda",
        trees: int = 300,
        depth: int = 4,
        rate: float = 0.03,
        seed: int = 0,
    ):
        self.device, self.trees, self.depth, self.rate = device, trees, depth, rate
        self.seed = seed
        self._xgb = None
        if device == "cuda":
            try:
                import xgboost
            except ImportError:
                pass
            else:
                self._xgb = xgboost
        self.used = "xgboost-cuda" if self._xgb else "sklearn-cpu"

    # {
    #   "責務": {"_boost": "XGBoostで学び、予測の関数を返す"},
    #   "引数": {"x": "特徴", "y": "目的", "objective": "目的の種類と追加の設定"},
    #   "戻り値": {"predict": "特徴を受けて予測を返す関数"}
    # }
    def _boost(self, x: np.ndarray, y: np.ndarray, objective: dict) -> Callable:
        leaf = max(20.0, len(y) / 400)
        params = {
            "device": "cuda", "tree_method": "hist", "max_depth": self.depth, "eta": self.rate,
            "min_child_weight": leaf, "subsample": 0.8, "colsample_bytree": 0.8,
            "lambda": 5.0, "seed": self.seed, **objective,
        }  # fmt: skip
        model = self._xgb.train(params, self._xgb.QuantileDMatrix(x, y), self.trees)
        return lambda rows: np.asarray(model.inplace_predict(rows), dtype=np.float64)

    # {
    #   "責務": {"_sklearn": "scikit-learnの同じ形の木の設定を返す"},
    #   "引数": {"rows": "学習の行の数"},
    #   "戻り値": {"settings": "引数の辞書"}
    # }
    def _sklearn(self, rows: int) -> dict:
        return {
            "max_iter": self.trees, "max_depth": self.depth, "learning_rate": self.rate,
            "min_samples_leaf": max(20, rows // 400), "l2_regularization": 5.0,
            "early_stopping": False, "random_state": self.seed,
        }  # fmt: skip

    # {
    #   "責務": {"regress": "2乗誤差の回帰を学ぶ"},
    #   "引数": {"x": "特徴", "y": "目的"},
    #   "戻り値": {"predict": "予測の関数"}
    # }
    def regress(self, x: np.ndarray, y: np.ndarray) -> Callable:
        if self._xgb:
            return self._boost(
                x, y, {"objective": "reg:squarederror", "base_score": float(y.mean())}
            )
        from sklearn.ensemble import HistGradientBoostingRegressor

        return HistGradientBoostingRegressor(**self._sklearn(len(y))).fit(x, y).predict

    # {
    #   "責務": {"quantiles": "下側と上側の分位点の回帰を学ぶ"},
    #   "引数": {"x": "特徴", "y": "目的", "levels": "分位点の2つの値"},
    #   "戻り値": {"predict": "行×2の予測を返す関数"}
    # }
    def quantiles(self, x: np.ndarray, y: np.ndarray, levels=(0.1, 0.9)) -> Callable:
        if self._xgb:
            # 目的の大きさに左右されないよう、中央値と幅でそろえてから学ぶ
            middle = float(np.median(y))
            unit = float(np.quantile(np.abs(y - middle), 0.8)) or 1.0
            scaled = (y - middle) / unit
            models = [
                self._boost(
                    x,
                    scaled,
                    {"objective": "reg:quantileerror", "quantile_alpha": level, "base_score": 0.0},
                )  # fmt: skip
                for level in levels
            ]
            return lambda rows: np.column_stack([m(rows) for m in models]) * unit + middle
        from sklearn.ensemble import HistGradientBoostingRegressor

        models = [
            HistGradientBoostingRegressor(
                loss="quantile", quantile=level, **self._sklearn(len(y))
            ).fit(x, y)
            for level in levels
        ]
        return lambda rows: np.column_stack([m.predict(rows) for m in models])

    # {
    #   "責務": {"probability": "上がる確率の分類を学ぶ"},
    #   "引数": {"x": "特徴", "up": "上がったか(1/0)。両方を含む"},
    #   "戻り値": {"predict": "確率を返す関数"}
    # }
    def probability(self, x: np.ndarray, up: np.ndarray) -> Callable:
        if self._xgb:
            return self._boost(x, up.astype(np.float32), {"objective": "binary:logistic"})
        from sklearn.ensemble import HistGradientBoostingClassifier

        model = HistGradientBoostingClassifier(**self._sklearn(len(up))).fit(x, up)
        return lambda rows: model.predict_proba(rows)[:, 1]


# {
#   "責務": {"fit_size": "変化の大きさの模型を学ぶ"},
#   "処理": [
#     "荒さの目安があれば、大きさを割ってから学び、予測で掛けて戻す", "外れ値を分位点で切る"
#   ],
#   "引数": {"learner": "学習の道具", "x": "特徴", "change": "変化(価格差)", "scale": "目安かNone"},
#   "戻り値": {"predict": "(特徴, 目安かNone)を受けて大きさ(価格差、0以上)を返す関数"}
# }
def fit_size(
    learner: Learner, x: np.ndarray, change: np.ndarray, scale: np.ndarray | None
) -> Callable:
    target = np.abs(change) / (1.0 if scale is None else scale)
    model = learner.regress(x, np.clip(target, *np.quantile(target, _CLIP)))

    # {
    #   "責務": {"predict": "大きさを価格差で返す"},
    #   "引数": {"rows": "特徴", "unit": "目安かNone"},
    #   "戻り値": {"size": "大きさ"}
    # }
    def predict(rows: np.ndarray, unit: np.ndarray | None) -> np.ndarray:
        size = np.maximum(model(rows), 0.0)
        return size if scale is None else size * unit

    return predict


# {
#   "責務": {"_moved": "スプレッドの倍を超えて動いた行を選ぶ"},
#   "引数": {"change": "変化", "spread": "スプレッド", "multiple": "倍"},
#   "戻り値": {"mask": "動いた行はTrue"}
# }
def _moved(change: np.ndarray, spread: np.ndarray, multiple: float = 1.0) -> np.ndarray:
    return np.abs(change) > spread * multiple * (1 + 1e-9) + 1e-12


# {
#   "責務": {"_fit_predict": "1分割の1組(1銘柄か全銘柄)を学び、検証の行を予想する"},
#   "処理": [
#     "向きを動いた行で学び、補正の期間でPlattの補正をする",
#     "大きさと範囲を学び、範囲は補正の期間の実績で広げる",
#     "模型なしの基準は、学習の期間の中央の比に目安を掛ける"
#   ],
#   "引数": {
#     "data": "全銘柄を時刻順に並べた配列の辞書", "x": "版の特徴", "variant": "版",
#     "learner": "学習の道具", "train": "学習の行", "calibrate": "補正の行", "test": "検証の行"
#   },
#   "戻り値": ["p_up", "size", "low", "high", "base_size"]
# }
def _fit_predict(data, x, variant, learner, train, calibrate, test):
    change, spread, scale = data["change"], data["spread"], data["scale"]
    # 向き
    fit_rows = train[_moved(change[train], spread[train], variant.label_spreads)]
    cal_rows = calibrate[_moved(change[calibrate], spread[calibrate])]
    p_up = np.full(len(test), 0.5)
    if len(set((change[fit_rows] > 0).tolist())) == 2:
        direction = learner.probability(x[fit_rows], change[fit_rows] > 0)
        if len(set((change[cal_rows] > 0).tolist())) == 2:
            platt = Calibrator.fit("platt", direction(x[cal_rows]), change[cal_rows] > 0)
            p_up = platt.apply(direction(x[test]))
    # 大きさ
    units = scale if variant.scale else None
    size_model = fit_size(learner, x[train], change[train], None if units is None else units[train])
    size = size_model(x[test], None if units is None else units[test])
    # 範囲
    unit = np.ones(len(change)) if units is None else units
    target = change / unit
    low_high = learner.quantiles(
        x[train], np.clip(target[train], *np.quantile(target[train], _CLIP))
    )
    on_cal = low_high(x[calibrate])
    margin = conformal_margin(on_cal[:, 0], on_cal[:, 1], target[calibrate]) or 0.0
    on_test = low_high(x[test])
    bounds = np.column_stack([on_test[:, 0] - margin, on_test[:, 1] + margin])
    bounds = np.sort(bounds, axis=1) * unit[test][:, None]
    ratio = np.median(np.abs(change[train]) / scale[train])
    return p_up, size, bounds[:, 0], bounds[:, 1], ratio * scale[test]


# {
#   "責務": {"run_market": "1つの市場で、1つの版を歩進で学んで検証の予想を集める"},
#   "処理": [
#     "全銘柄の行を時刻順に並べる。分割は市場で共通にする",
#     "学習の行が足りる銘柄だけを使う。この条件は版によらないので、検証の行は版の間で同じになる",
#     "まとめる版は全銘柄を一度に、他は銘柄ごとに学ぶ",
#     "関係と局面の版は、付けた列を足す。欠けがあっても行は落とさないので、行は版の間で同じ"
#   ],
#   "引数": {
#     "parts": "銘柄ごとの行", "variant": "版", "folds": "分け方", "end_ms": "検証の終わり",
#     "cost": "費用", "learner": "学習の道具"
#   },
#   "戻り値": {"predictions": "検証の行の予想"},
#   "エラー": {"ValueError": "分割が作れない、版に要る列が行に付いていない"}
# }
def run_market(
    parts: Sequence[Rows],
    variant: Variant,
    folds: FoldConfig,
    end_ms: int,
    cost: CostConfig,
    learner: Learner,
) -> Predictions:
    horizon, step = parts[0].horizon_min, parts[0].step_min
    keys = ("ts_ms", "x", "vol", "change", "close", "spread", "scale", "symbol")
    extra = tuple(
        name
        for name in ("cross", "regime", "macro", "btc", "cot", "trend", "regime_parts")
        if getattr(variant, name)
    )
    for name in extra:
        if any(getattr(part, name) is None for part in parts):
            raise ValueError(f"版{variant.name}に要る{name}の列が行に付いていません")
    keys += extra
    data = {key: np.concatenate([getattr(part, key) for part in parts]) for key in keys}
    order = np.lexsort((data["symbol"], data["ts_ms"]))
    data = {key: value[order] for key, value in data.items()}
    # 版11は暦の列を外し、局面の部品の表を5列に絞る(他の版の列は変えない)
    if variant.regime_parts and not variant.regime_parts_calendar:
        data["regime_parts"] = regime_parts.without_calendar(data["regime_parts"])
    columns = [data["x"]]
    if variant.vol_features:
        columns.append(data["vol"])
    columns += [data[name] for name in extra]
    if variant.pooled:
        columns.append(data["symbol"][:, None].astype(np.float32))
    x = np.column_stack(columns).astype(np.float32)
    splits = walk_forward(
        data["ts_ms"],
        train_days=folds.train_days,
        calibrate_days=folds.calibrate_days,
        test_days=folds.test_days,
        embargo_min=horizon,
        holdout_start_ms=end_ms,
    )
    if not splits:
        raise ValueError("分割が作れる期間がありません")
    out = {key: [] for key in ("rows", "p_up", "size", "low", "high", "base_size")}
    for fold in splits:
        symbols = [
            name
            for name in np.unique(data["symbol"][fold.test])
            if np.sum(data["symbol"][fold.train] == name) >= _MIN_TRAIN_ROWS
        ]
        if not symbols:
            continue
        groups = [symbols] if variant.pooled else [[name] for name in symbols]
        for group in groups:
            train, calibrate, test = (
                rows[np.isin(data["symbol"][rows], group)]
                for rows in (fold.train, fold.calibrate, fold.test)
            )
            if not len(calibrate) or not len(test):
                continue
            found = _fit_predict(data, x, variant, learner, train, calibrate, test)
            for key, value in zip(out, (test, *found), strict=True):
                out[key].append(value)
    rows = np.concatenate(out["rows"])
    # 版の間で行の順をそろえる
    back = np.argsort(rows, kind="stable")
    rows = rows[back]
    spread, close = data["spread"][rows], data["close"][rows]
    return Predictions(
        ts_ms=data["ts_ms"][rows],
        symbol=data["symbol"][rows],
        change=data["change"][rows],
        close=close,
        spread=spread,
        **{
            key: np.concatenate(out[key])[back]
            for key in ("p_up", "size", "low", "high", "base_size")
        },
        cost=spread * (1 + 2 * cost.slippage_spreads) / close
        + 2 * cost.fee_per_side
        + cost.holding_per_day * horizon / 1440,
        overlap=max(1, horizon // step),
    )


# {
#   "責務": {"trade_pnl_bp": "期待値が費用を超える行だけ建てた時の、行ごとの損益(bp)を返す"},
#   "引数": {
#     "p_up": "上がる確率", "size": "予想の大きさ(値の比)", "ret": "実際の変化(値の比)",
#     "cost": "費用(値の比)", "overlap": "重なる建玉の数"
#   },
#   "戻り値": ["行ごとの損益(bp)。重なる数で割る", "建てた行はTrue"]
# }
def trade_pnl_bp(p_up, size, ret, cost, overlap: int) -> tuple[np.ndarray, np.ndarray]:
    edge = np.abs(2 * p_up - 1) * size
    position = np.where(edge > cost, np.sign(p_up - 0.5), 0.0)
    pnl = (position * ret - np.abs(position) * cost) * 1e4 / overlap
    return pnl, position != 0


# {
#   "責務": {"_row_metrics": "行ごとの損失と損益を作る"},
#   "引数": {"p": "予想"},
#   "戻り値": {"found": "指標の名前と行ごとの値。ブライアは動いていない行がnan"}
# }
def _row_metrics(p: Predictions) -> dict[str, np.ndarray]:
    actual = np.abs(p.change) / p.close * 1e4
    below, above = p.change - p.low, p.change - p.high
    pinball = (np.maximum(0.1 * below, -0.9 * below) + np.maximum(0.9 * above, -0.1 * above)) / 2
    moved = _moved(p.change, p.spread)
    pnl, traded = trade_pnl_bp(p.p_up, p.size / p.close, p.change / p.close, p.cost, p.overlap)
    return {
        "size_err": np.abs(p.size / p.close * 1e4 - actual),
        "base_err": np.abs(p.base_size / p.close * 1e4 - actual),
        "pinball": pinball / p.close * 1e4,
        "brier": np.where(moved, (p.p_up - (p.change > 0)) ** 2, np.nan),
        "money": pnl,
        "traded": traded.astype(np.float64),
    }


# {
#   "責務": {"daily_metrics": "取引日ごとの指標を作る"},
#   "処理": ["損失は日の行の平均にする", "損益は銘柄ごとの日の合計を、銘柄の平均にする"],
#   "引数": {"p": "予想"},
#   "戻り値": {"daily": "day、size_err、base_err、pinball、brier、money、tradesの配列"}
# }
def daily_metrics(p: Predictions) -> dict[str, np.ndarray]:
    found = _row_metrics(p)
    days, at = np.unique(FX_CRYPTO_RULE.trading_day(p.ts_ms), return_inverse=True)
    daily = {"day": days}
    for name in ("size_err", "base_err", "pinball", "brier"):
        value = found[name]
        ok = np.isfinite(value)
        total = np.bincount(at[ok], value[ok], minlength=len(days))
        count = np.bincount(at[ok], minlength=len(days))
        daily[name] = np.where(count > 0, total / np.maximum(count, 1), np.nan)
    pairs = np.unique(np.column_stack([at, p.symbol]), axis=0)
    symbols = np.bincount(pairs[:, 0], minlength=len(days))
    daily["money"] = np.bincount(at, found["money"], minlength=len(days)) / np.maximum(symbols, 1)
    daily["trades"] = np.bincount(at, found["traded"], minlength=len(days))
    return daily


# {
#   "責務": {"_wilson_low": "割合の95%区間の下限を返す"},
#   "引数": {"share": "割合", "count": "数"},
#   "戻り値": {"low": "下限。数が0なら0"}
# }
def _wilson_low(share: float, count: int) -> float:
    if not count:
        return 0.0
    z = 1.96
    middle = share + z * z / (2 * count)
    width = z * np.sqrt(share * (1 - share) / count + z * z / (4 * count * count))
    return float((middle - width) / (1 + z * z / count))


# {
#   "責務": {"_window": "選んだ日の指標をまとめる"},
#   "引数": {"daily": "日ごとの指標", "keep": "使う日"},
#   "戻り値": {"found": "値の辞書"}
# }
def _window(daily: dict, keep: np.ndarray) -> dict:
    money, trades = daily["money"][keep], daily["trades"][keep]
    traded = money[trades > 0]
    curve = np.cumsum(money)
    share = float((traded > 0).mean()) if len(traded) else 0.0
    error = float(np.nanmean(daily["size_err"][keep]))
    base = float(np.nanmean(daily["base_err"][keep]))
    return {
        "days": int(keep.sum()),
        "size_err": error,
        "size_skill": 1 - error / base,
        "pinball": float(np.nanmean(daily["pinball"][keep])),
        "brier": float(np.nanmean(daily["brier"][keep])),
        "money_per_day_bp": float(money.mean()),
        "traded_days": int(len(traded)),
        "win_days": share,
        "win_days_low": _wilson_low(share, len(traded)),
        "daily_sharpe": float(money.mean() / money.std()) if money.std() > 0 else 0.0,
        "max_drawdown_bp": float((np.maximum.accumulate(np.maximum(curve, 0)) - curve).max()),
        "trades": int(trades.sum()),
    }


# {
#   "責務": {
#     "confidence_calibration": "自信と実際に上がった割合を、確率の順の10区間で突き合わせる"
#   },
#   "処理": [
#     "動いた行だけを使う", "区間ごとの予想の平均、実際の割合、行数を出す",
#     "平均のずれ(ECE)を行数の重みで出す"
#   ],
#   "引数": {"p_up": "上がる確率", "up": "上がったか(True/False)"},
#   "戻り値": {"found": "bins(区間の一覧)とece(平均のずれ)。行が10に満たなければ空"}
# }
def confidence_calibration(p_up: np.ndarray, up: np.ndarray) -> dict:
    if len(p_up) < 10:
        return {"bins": [], "ece": float("nan")}
    order = np.argsort(p_up, kind="stable")
    bins, gap = [], 0.0
    for part in np.array_split(order, 10):
        mean_p, share = float(p_up[part].mean()), float(up[part].mean())
        bins.append({"p": mean_p, "up": share, "n": int(len(part))})
        gap += len(part) * abs(mean_p - share)
    return {"bins": bins, "ece": float(gap / len(order))}


# {
#   "責務": {
#     "yen_windows": "日の損益(bp)を、元手と倍率の円の損益にして、全期間と直近の窓で出す"
#   },
#   "処理": [
#     "建玉は元手×倍率で毎回同じ(複利にしない)",
#     "全期間と直近90、180、365日の合計、最悪の日、最大の落ち込みを円で出す"
#   ],
#   "引数": {"daily": "日ごとの指標", "capital_jpy": "元手(円)", "multiple": "建玉÷元手"},
#   "戻り値": {"found": "窓の名前(all, 90, 180, 365)ごとの円の成績"}
# }
def yen_windows(daily: dict, capital_jpy: float, multiple: float) -> dict:
    from fx_trader.flows.capital import yen_summary

    found = {}
    for name, span in (("all", None), ("90", 90), ("180", 180), ("365", 365)):
        keep = (
            np.ones(len(daily["day"]), bool)
            if span is None
            else daily["day"] > daily["day"][-1] - span
        )
        got = yen_summary(daily["day"][keep], daily["money"][keep], capital_jpy, multiple, 20.0)
        found[name] = {k: got[k] for k in ("total_jpy", "worst_day_jpy", "max_drawdown_jpy")} | {
            "days": int(keep.sum())
        }
    return found


# {
#   "責務": {"summarize": "版の検証の成績を、全期間と直近の窓でまとめる"},
#   "引数": {"p": "予想"},
#   "戻り値": {"summary": "指標の辞書"}
# }
def summarize(p: Predictions) -> dict:
    from sklearn.metrics import roc_auc_score

    daily = daily_metrics(p)
    summary = _window(daily, np.ones(len(daily["day"]), bool))
    moved = _moved(p.change, p.spread)
    up = p.change[moved] > 0
    chance = p.p_up[moved]
    top = np.argsort(-np.abs(chance - 0.5), kind="stable")[: max(1, len(chance) // 10)]
    size_rank = np.argsort(np.argsort(p.size / p.close))
    real_rank = np.argsort(np.argsort(np.abs(p.change) / p.close))
    summary.update(
        rows=int(len(p.ts_ms)),
        coverage=float(np.mean((p.change >= p.low) & (p.change <= p.high))),
        auc=float(roc_auc_score(up, chance)) if len(set(up.tolist())) == 2 else 0.5,
        top10_accuracy=float(np.mean((chance[top] > 0.5) == up[top])),
        size_rank_corr=float(np.corrcoef(size_rank, real_rank)[0, 1]),
        calibration=confidence_calibration(chance, up),
        recent={
            str(span): _window(daily, daily["day"] > daily["day"][-1] - span)
            for span in (90, 180, 365)
        },
    )
    return summary


# {
#   "責務": {"paired_block_interval": "日ごとの差の平均と95%区間を、かたまりの再標本化で出す"},
#   "引数": {"diff": "日ごとの差", "block": "かたまりの日数", "draws": "回数", "seed": "乱数の種"},
#   "戻り値": ["平均", "下限", "上限"],
#   "エラー": {"ValueError": "有限の値がない"}
# }
def paired_block_interval(
    diff: np.ndarray, block: int = 20, draws: int = 2000, seed: int = 0
) -> tuple[float, float, float]:
    values = np.asarray(diff, dtype=np.float64)
    values = values[np.isfinite(values)]
    if not len(values):
        raise ValueError("差の値がありません")
    block = min(block, len(values))
    count = int(np.ceil(len(values) / block))
    rng = np.random.default_rng(seed)
    # 端をつないで、どの日も同じ回数選ばれるようにする
    ring = np.concatenate([values, values[: block - 1]])
    sums = np.convolve(ring, np.ones(block), "valid") / block
    means = sums[rng.integers(0, len(values), (draws, count))].mean(axis=1)
    low, high = np.quantile(means, (0.025, 0.975))
    return float(values.mean()), float(low), float(high)


# {
#   "責務": {"compare": "同じ日の指標の差(正なら挑戦する版が良い)を、区間と直近365日つきで出す"},
#   "引数": {"champion": "今の版の日ごとの指標", "challenger": "挑戦する版"},
#   "戻り値": {"table": "指標ごとのmean、low、high、recent"},
#   "エラー": {"ValueError": "日がそろわない"}
# }
def compare(champion: dict, challenger: dict) -> dict:
    if not np.array_equal(champion["day"], challenger["day"]):
        raise ValueError("版の間で日がそろっていません")
    recent = champion["day"] > champion["day"][-1] - 365
    table = {}
    for name in PRIMARY:
        diff = champion[name] - challenger[name]
        if name == "money":
            diff = -diff
        mean, low, high = paired_block_interval(diff)
        table[name] = {
            "mean": mean,
            "low": low,
            "high": high,
            "recent": float(np.nanmean(diff[recent])),
        }
    return table


# {
#   "責務": {"decide": "全部の市場の差から、挑戦する版を採用するかを決める"},
#   "処理": [
#     "狙う指標のどれかが、全部の市場で区間の下限が0より大きく、直近も改善していることを求める",
#     "どの市場のどの主な指標にも、区間の上限が0より小さい悪化がないことを求める"
#   ],
#   "引数": {"by_market": "市場ごとのcompareの結果", "targets": "狙う指標"},
#   "戻り値": ["採用ならTrue", "理由の一覧"]
# }
def decide(by_market: dict, targets: Sequence[str]) -> tuple[bool, list[str]]:
    reasons = []
    won = [
        name
        for name in targets
        if all(t[name]["low"] > 0 and t[name]["recent"] > 0 for t in by_market.values())
    ]
    if not won:
        reasons.append(f"狙った指標({', '.join(targets)})が、全部の市場では改善していません")
    for market, table in by_market.items():
        for name in PRIMARY:
            if table[name]["high"] < 0:
                reasons.append(f"{market}の{name}が悪化しました")
    if not reasons:
        reasons.append(f"改善した指標: {', '.join(won)}")
        return True, reasons
    return False, reasons


# {
#   "責務": {"_subset": "予想の指定の行を取り出す"},
#   "引数": {"p": "予想", "mask": "残す行はTrue"},
#   "戻り値": {"part": "残した行の予想"}
# }
def _subset(p: Predictions, mask: np.ndarray) -> Predictions:
    arrays = {f.name: getattr(p, f.name)[mask] for f in fields(p) if f.name != "overlap"}
    return Predictions(**arrays, overlap=p.overlap)


# {
#   "責務": {"split_added": "候補の予想を、今の版にもある行と足した行に分ける"},
#   "処理": ["時刻と銘柄の組が同じ行を、同じ行とする"],
#   "引数": {"base": "今の版の予想(時刻と銘柄の順)", "candidate": "候補の予想(同じ順)"},
#   "戻り値": ["両方にある行の今の版", "両方にある行の候補", "候補だけの行"]
# }
def split_added(base: Predictions, candidate: Predictions):
    kind = [("t", np.int64), ("s", np.int64)]

    def keys(p: Predictions) -> np.ndarray:
        found = np.empty(len(p.ts_ms), dtype=kind)
        found["t"], found["s"] = p.ts_ms, p.symbol
        return found

    old, new = keys(base), keys(candidate)
    shared = np.isin(new, old)
    return _subset(base, np.isin(old, new)), _subset(candidate, shared), _subset(candidate, ~shared)


# {
#   "責務": {"_interval": "日ごとの差の平均と95%区間を辞書にする"},
#   "引数": {"diff": "日ごとの差(正なら良い)"},
#   "戻り値": {"found": "mean、low、high"}
# }
def _interval(diff: np.ndarray) -> dict:
    mean, low, high = paired_block_interval(diff)
    return {"mean": mean, "low": low, "high": high}


# {
#   "責務": {"coverage_report": "行を足す直しを、設計書の「週明けの行」の決まりで判定する"},
#   "処理": [
#     "両方にある行で、主な指標の差の区間(全期間と直近365日)が、全体で悪化側にないことを求める",
#     "足した行は、大きさの誤差が基準より小さく、ブライアが半々の予想より悪くないことを求める",
#     "足した行で建てるのは、上を満たし、日の損益の区間の下限が0より大きい時だけにする"
#   ],
#   "引数": {"base": "今の版の予想", "candidate": "行を足した候補の予想"},
#   "戻り値": {"report": "rows、common、added、add_rows、trade_added、reasons"},
#   "エラー": {"ValueError": "足した行がない"}
# }
def coverage_report(base: Predictions, candidate: Predictions) -> dict:
    old, common, added = split_added(base, candidate)
    if not len(added.ts_ms) or not len(old.ts_ms):
        raise ValueError("共通の行か足した行がありません")
    before, after = daily_metrics(old), daily_metrics(common)
    table = compare(before, after)
    recent = before["day"] > before["day"][-1] - 365
    reasons = []
    for name in PRIMARY:
        diff = before[name] - after[name]
        if name == "money":
            diff = -diff
        table[name]["recent_interval"] = _interval(diff[recent])
        if table[name]["high"] < 0:
            reasons.append(f"共通の行の{name}が悪化しました")
        if table[name]["recent_interval"]["high"] < 0:
            reasons.append(f"直近365日の共通の行の{name}が悪化しました")
    daily = daily_metrics(added)
    found = {
        "size_vs_base": _interval(daily["base_err"] - daily["size_err"]),
        "brier_vs_half": _interval(0.25 - daily["brier"]),
        "money": _interval(daily["money"]),
    }
    if not found["size_vs_base"]["low"] > 0:
        reasons.append("足した行の大きさの誤差が、基準より小さいと言えません")
    if found["brier_vs_half"]["high"] < 0:
        reasons.append("足した行のブライアが、半々の予想より悪いです")
    ok = not reasons
    return {
        "rows": {
            "common": len(common.ts_ms),
            "added": len(added.ts_ms),
            "dropped": len(base.ts_ms) - len(old.ts_ms),
        },
        "common": table,
        "added": found,
        "add_rows": ok,
        "trade_added": bool(ok and found["money"]["low"] > 0),
        "reasons": reasons,
    }


# {
#   "責務": {"_group_stats": "建てた行を、グループごとに費用の前後の損益と当たりの割合で集計する"},
#   "引数": {
#     "keys": "行ごとのグループの値", "gross": "費用の前の損益(bp)", "cost": "費用(bp)",
#     "hit": "当たりか"
#   },
#   "戻り値": {"table": "グループの値(文字列)から集計への辞書。件数順ではなくキー順"}
# }
def _group_stats(keys: np.ndarray, gross: np.ndarray, cost: np.ndarray, hit: np.ndarray) -> dict:
    table = {}
    for key in np.unique(keys):
        pick = keys == key
        table[str(key)] = {
            "n": int(pick.sum()),
            "gross_bp": float(gross[pick].mean()),
            "cost_bp": float(cost[pick].mean()),
            "net_bp": float((gross[pick] - cost[pick]).mean()),
            "hit": float(hit[pick].mean()),
        }
    return table


# {
#   "責務": {
#     "decompose": "建てた行の損益を、費用の前後、時刻、曜日、荒さ、建てる条件、年、銘柄に分ける"
#   },
#   "処理": [
#     "建てる条件は物差しと同じ(期待値が費用を超えた行)。重なる分の割り算はしない",
#     "費用を1倍、1.5倍、2倍にした時の費用後の平均も出す(遅れと滑りの代わり)",
#     "荒さは、予想した大きさの3分位(小さい、中、大きい)で分ける"
#   ],
#   "引数": {"p": "予想", "cost_multiples": "費用の倍率"},
#   "戻り値": {
#     "found": "total、by_cost、hour、weekday、size_tercile、edge_over_cost、year、symbolの辞書"
#   }
# }
def decompose(p: Predictions, cost_multiples: Sequence[float] = (1.0, 1.5, 2.0)) -> dict:
    ret = p.change / p.close
    edge = np.abs(2 * p.p_up - 1) * p.size / p.close
    position = np.where(edge > p.cost, np.sign(p.p_up - 0.5), 0.0)
    pick = position != 0
    gross = (position * ret * 1e4)[pick]
    cost = (p.cost * 1e4)[pick]
    hit = (position * ret > 0)[pick]
    empty = {"n": 0}
    if not pick.any():
        return {"total": empty, "by_cost": {}}
    day_ms = 86_400_000
    ts = p.ts_ms[pick]
    size = (p.size / p.close)[pick]
    cut = np.quantile(size, (1 / 3, 2 / 3))
    ratio = (edge / p.cost)[pick]
    ratio_bins = np.digitize(ratio, (1.5, 2.0, 3.0))
    ratio_names = np.array(["1.0-1.5", "1.5-2", "2-3", "3-"])
    years = np.array([str(np.datetime64(int(t), "ms").astype("datetime64[Y]")) for t in ts])
    groups = {
        "hour": (ts // 3_600_000) % 24,
        "weekday": (ts // day_ms + 3) % 7,
        "size_tercile": np.digitize(size, cut),
        "edge_over_cost": ratio_names[ratio_bins],
        "year": years,
        "symbol": p.symbol[pick],
    }
    return {
        "total": _group_stats(np.zeros(len(gross), int), gross, cost, hit)["0"],
        "by_cost": {str(m): float((gross - m * cost).mean()) for m in cost_multiples},
        **{name: _group_stats(key, gross, cost, hit) for name, key in groups.items()},
    }


# {
#   "責務": {"save_predictions": "版の検証の予想を、後の分解と再利用のためにファイルへ控える"},
#   "引数": {"path": "保存先(.npz)", "p": "予想"},
#   "戻り値": [],
#   "副作用": {"path": "圧縮したnpzを書く"}
# }
def save_predictions(path: Path, p: Predictions) -> None:
    np.savez_compressed(path, **{f.name: getattr(p, f.name) for f in fields(p)})


# {
#   "責務": {"load_predictions": "控えた予想を読み戻す"},
#   "引数": {"path": "控えのファイル"},
#   "戻り値": {"p": "予想"}
# }
def load_predictions(path: Path) -> Predictions:
    with np.load(path) as saved:
        values = {f.name: saved[f.name] for f in fields(Predictions)}
    values["overlap"] = int(values["overlap"])
    return Predictions(**values)
