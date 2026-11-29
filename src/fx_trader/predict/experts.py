# {
#   "責務": {"experts": "指標の予想役を作る。指標の値から、値の変化の期待値への対応を学習する"},
#   "補足": [
#     "対応は、学習の行だけで作ります。検証の行の結果は使いません",
#     "対応はATRを1とした変化で作り、予想はATRを掛けて価格差にします",
#     "板と約定の予想役は、記録がたまってから足します"
#   ]
# }
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from fx_trader.predict.features import Features

# 区切りの数の初期値
DEFAULT_BINS = 10
_DAY_MS = 86_400_000
_MINUTE_MS = 60_000
_JST_MS = 9 * 3_600_000
# 仲値(日本時間9時55分)までの、9時からの分
_FIXING_FROM_MIN = 9 * 60
_FIXING_TO_MIN = 9 * 60 + 55
# 予想役の群の名前の表示
GROUP_LABELS = {
    "trend": "順張り",
    "reversal": "逆張り",
    "breakout": "節目抜け",
    "calendar": "時間の癖",
}


# {
#   "責務": {"ExpertSpec": "指標の予想役1つの名前と群と対応の種類を保持する"},
#   "フィールド": {
#     "name": "予想役の名前。入力の名前と同じ", "group": "GROUP_LABELSの群",
#     "kind": "binnedは値の区切りごとの平均、categoryは整数の区分ごとの平均"
#   }
# }
@dataclass(frozen=True)
class ExpertSpec:
    name: str
    group: str
    kind: str


# 指標の予想役。順張りはADXを、移動平均の交差の向きに掛けて向きを持たせる
INDICATOR_EXPERTS: tuple[ExpertSpec, ...] = (
    ExpertSpec("ma_cross", "trend", "binned"),
    ExpertSpec("macd", "trend", "binned"),
    ExpertSpec("adx", "trend", "binned"),
    ExpertSpec("rsi", "reversal", "binned"),
    ExpertSpec("stoch", "reversal", "binned"),
    ExpertSpec("bollinger", "reversal", "binned"),
    ExpertSpec("donchian", "breakout", "binned"),
    ExpertSpec("calendar_hour", "calendar", "category"),
    ExpertSpec("calendar_weekday", "calendar", "category"),
    ExpertSpec("calendar_fixing", "calendar", "category"),
)

# 入力に使う特徴の列の名前。予想役の名前と違うものだけ
_COLUMNS = {"macd": "macd_hist"}


# {
#   "責務": {"ExpertMap": "指標の値から、ATRを1とした変化の期待値への対応を保持する"},
#   "フィールド": {
#     "kind": "binnedかcategory", "edges": "binnedの区切りの値(昇順)。categoryは区分の値",
#     "values": "binnedは区切りごと、categoryは区分ごとの平均", "default": "知らない区分の値"
#   }
# }
@dataclass(frozen=True, eq=False)
class ExpertMap:
    kind: str
    edges: np.ndarray
    values: np.ndarray
    default: float

    # {
    #   "責務": {"predict": "指標の値から、ATRを1とした変化の期待値を返す"},
    #   "処理": [
    #     "binnedは、範囲の外の値を端の区切りにする。有限でない値はnan",
    #     "categoryは、知らない区分を既定の値にする"
    #   ],
    #   "引数": {"x": "指標の値"},
    #   "戻り値": {"y": "xと同じ長さの期待値"}
    # }
    def predict(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        if self.kind == "binned":
            found = self.values[np.searchsorted(self.edges, x, side="right")]
            return np.where(np.isfinite(x), found, np.nan)
        if not len(self.edges):
            return np.where(np.isfinite(x), self.default, np.nan)
        position = np.minimum(np.searchsorted(self.edges, x), len(self.edges) - 1)
        found = np.where(self.edges[position] == x, self.values[position], self.default)
        return np.where(np.isfinite(x), found, np.nan)


# {
#   "責務": {"expert_inputs": "特徴から、指標の予想役ごとの入力の値を作る"},
#   "処理": [
#     "指標の列はそのまま使う。ADXは移動平均の交差の符号を掛ける",
#     "時間の癖は、予測の時刻の日本時間の時、曜日、仲値(9時55分)の前の9時台から作る"
#   ],
#   "引数": {"features": "特徴"},
#   "戻り値": {"inputs": "予想役の名前と、特徴の行と同じ長さの配列の対応"}
# }
def expert_inputs(features: Features) -> dict[str, np.ndarray]:
    def column(name: str) -> np.ndarray:
        return features.matrix[:, features.names.index(name)].astype(np.float64)

    local = features.ts_ms + _JST_MS
    minute = (local % _DAY_MS) // _MINUTE_MS
    inputs: dict[str, np.ndarray] = {}
    for spec in INDICATOR_EXPERTS:
        if spec.group == "calendar":
            continue
        inputs[spec.name] = column(_COLUMNS.get(spec.name, spec.name))
    inputs["adx"] = inputs["adx"] * np.sign(inputs["ma_cross"])
    inputs["calendar_hour"] = (local % _DAY_MS) // 3_600_000
    # 1970年1月1日は木曜日。月曜日を0にする
    inputs["calendar_weekday"] = (local // _DAY_MS + 3) % 7
    inputs["calendar_fixing"] = ((minute >= _FIXING_FROM_MIN) & (minute < _FIXING_TO_MIN)).astype(
        np.int64
    )
    return inputs


# {
#   "責務": {"fit_map": "指標の値と変化から、値ごとの変化の平均の対応を作る"},
#   "処理": [
#     "値と変化がどちらも有限な行だけを使う",
#     "binnedは、値の分位点で区切って、区切りごとの平均にする",
#     "categoryは、区分ごとの平均にする。知らない区分は0"
#   ],
#   "引数": {
#     "kind": "binnedかcategory", "x": "指標の値", "y": "ATRを1とした変化",
#     "bins": "区切りの数"
#   },
#   "戻り値": {"mapping": "対応"},
#   "エラー": {"ValueError": "知らない種類"}
# }
def fit_map(kind: str, x: np.ndarray, y: np.ndarray, bins: int = DEFAULT_BINS) -> ExpertMap:
    if kind not in ("binned", "category"):
        raise ValueError(f"知らない対応の種類です: {kind!r}")
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    keep = np.isfinite(x) & np.isfinite(y)
    x, y = x[keep], y[keep]
    if kind == "category":
        keys = np.unique(x)
        means = np.array([y[x == key].mean() for key in keys])
        return ExpertMap(kind, keys, means, 0.0)
    if not len(x):
        return ExpertMap(kind, np.empty(0), np.zeros(1), 0.0)
    edges = np.unique(np.quantile(x, np.linspace(0, 1, bins + 1)[1:-1]))
    index = np.searchsorted(edges, x, side="right")
    means = np.zeros(len(edges) + 1)
    for number in range(len(means)):
        inside = index == number
        if inside.any():
            means[number] = y[inside].mean()
    return ExpertMap(kind, edges, means, 0.0)


# {
#   "責務": {"fit_indicator_experts": "全部の指標の予想役の対応を、指定の行だけで作る"},
#   "処理": ["予想役ごとに、入力と目標の指定の行から対応を作る"],
#   "引数": {
#     "inputs": "expert_inputsの結果", "rows": "学習に使う行の番号",
#     "target": "行ごとの、ATRを1とした変化。結果がない行はnan", "bins": "区切りの数"
#   },
#   "戻り値": {"maps": "予想役の名前と対応"}
# }
def fit_indicator_experts(
    inputs: Mapping[str, np.ndarray],
    rows: Sequence[int] | np.ndarray,
    target: np.ndarray,
    bins: int = DEFAULT_BINS,
) -> dict[str, ExpertMap]:
    rows = np.asarray(rows, dtype=np.int64)
    return {
        spec.name: fit_map(spec.kind, inputs[spec.name][rows], target[rows], bins)
        for spec in INDICATOR_EXPERTS
    }


# {
#   "責務": {"forecast_indicators": "指定の行の、指標の予想役ごとの期待値(価格差)を求める"},
#   "処理": ["対応で、ATRを1とした期待値を求め、行のATRを掛ける"],
#   "引数": {
#     "maps": "fit_indicator_expertsの結果", "inputs": "expert_inputsの結果",
#     "rows": "予想する行の番号", "atr": "行ごとのATR。ない行はnan"
#   },
#   "戻り値": {"forecasts": "行×予想役の期待値。INDICATOR_EXPERTSの順。ATRがない行はnan"}
# }
def forecast_indicators(
    maps: Mapping[str, ExpertMap],
    inputs: Mapping[str, np.ndarray],
    rows: Sequence[int] | np.ndarray,
    atr: np.ndarray,
) -> np.ndarray:
    rows = np.asarray(rows, dtype=np.int64)
    scale = np.where(np.asarray(atr)[rows] > 0, np.asarray(atr)[rows], np.nan)
    columns = [
        maps[spec.name].predict(inputs[spec.name][rows]) * scale for spec in INDICATOR_EXPERTS
    ]
    return np.column_stack(columns) if columns else np.empty((len(rows), 0))
