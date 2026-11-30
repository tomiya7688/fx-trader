# {
#   "責務": {"experts": "公開されている手法を、合算に渡す予想役にする"},
#   "補足": [
#     "各予想役は、予測の時刻までに終わった足だけから合図(向きと強さの1つの値)を作ります",
#     "合図は、学習の行だけで、ATRを1とした変化の期待値へ対応させます(predict.experts と同じ対応)",
#     "対応を学習するので、手法の本来の向きが逆でも、逆の向きを学習します。向きは結果に任せます",
#     "出典ごとの版とライセンスは EXTERNAL_EXPERTS に持ちます。コードは写さず書き直しています",
#     "設計は docs/features/external-experts-open-source.md です"
#   ]
# }
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from fx_trader.external import signals
from fx_trader.external.signals import SignalSettings
from fx_trader.models import MINUTE_MS
from fx_trader.predict.experts import DEFAULT_BINS, ExpertMap, fit_map
from fx_trader.predict.series import Series, resample

# 合算に渡す時の、予想役の名前の前に付ける印
COLUMN_PREFIX = "ext:"
# 予想役の群の名前の表示。predict.experts.GROUP_LABELS に無い群だけ
GROUP_LABELS = {"pattern": "足型", "regime": "場面切り替え"}


# {
#   "責務": {"ExternalSpec": "外部の手法を元にした予想役1つの名前と出典を保持する"},
#   "フィールド": {
#     "name": "予想役の名前", "group": "群(trend、reversal、breakout、pattern、regime)",
#     "kind": "binnedかcategory", "source": "出典の名前と場所",
#     "version": "確認した版か日付", "license": "出典のライセンス",
#     "method": "取り入れた手法の要点"
#   }
# }
@dataclass(frozen=True)
class ExternalSpec:
    name: str
    group: str
    kind: str
    source: str
    version: str
    license: str
    method: str


EXTERNAL_EXPERTS: tuple[ExternalSpec, ...] = (
    ExternalSpec(
        "alpha158_slope",
        "trend",
        "binned",
        "Microsoft Qlib Alpha158 (https://github.com/microsoft/qlib)",
        "pyqlib 0.9.7 (PyPI)",
        "MIT",
        "終値の直線回帰の傾き(BETA)を決定係数(RSQR)で重み付けする",
    ),
    ExternalSpec(
        "candle_patterns",
        "pattern",
        "category",
        "TA-Lib candlestick patterns (https://ta-lib.org/)",
        "TA-Lib 0.8.3 (PyPI)",
        "BSD-3-Clause",
        "包み足、ハンマー系、明けと宵の明星、三兵と三羽の合計点",
    ),
    ExternalSpec(
        "supertrend",
        "trend",
        "binned",
        "Supertrend (Olivier Seban, TradingView)。freqtradeの公開戦略の多くが使う指標",
        "指標の定義のみ。コードは写していない",
        "指標の定義は公開。freqtrade-strategiesはGPL-3.0のためコードは取り込まない",
        "中値±倍率×ATRの帯と終値の位置から作る線までの距離",
    ),
    ExternalSpec(
        "ibs_reversion",
        "reversal",
        "binned",
        "IBS(内部の足の位置)。Larry Connorsらの短期の逆張り",
        "指標の定義のみ",
        "指標の定義は公開",
        "直近の足の終値が高値と安値の間のどこにあるか。安値圏は上、高値圏は下",
    ),
    ExternalSpec(
        "tsmom",
        "trend",
        "binned",
        "Moskowitz, Ooi, Pedersen, Time Series Momentum, J. Financial Economics 2012",
        "論文の再実装",
        "論文(コードなし)",
        "複数の期間の変化を変動で割って平均する",
    ),
    ExternalSpec(
        "variance_ratio",
        "regime",
        "binned",
        "Lo and MacKinlay, Stock Market Prices Do Not Follow Random Walks, RFS 1988",
        "論文の再実装",
        "論文(コードなし)",
        "分散比が1を超えれば順張り、下回れば逆張りに切り替えた直近の変化",
    ),
    ExternalSpec(
        "autocorr_momentum",
        "regime",
        "binned",
        "tsfresh autocorrelation / catch22 CO系 (https://github.com/blue-yonder/tsfresh)",
        "tsfresh 0.21.2 (PyPI)",
        "MIT(tsfresh)。catch22本体(pycatch22)はGPL-3.0のためコードは見ていない",
        "変化率の1つ前との自己相関に、最後の変化を掛ける",
    ),
    ExternalSpec(
        "range_breakout",
        "breakout",
        "binned",
        "ロンドン・ブレイクアウト系のEAと、Opening Range Breakout (Crabel 1990)",
        "手法の定義のみ",
        "手法の定義は公開",
        "東京時間の高値と安値の範囲を、欧州時間に抜けた強さ",
    ),
)

# 予想役の名前から、合図を作る関数
_SIGNALS: dict[str, Callable[[Series, SignalSettings], np.ndarray]] = {
    "alpha158_slope": signals.alpha158_slope,
    "candle_patterns": signals.candle_patterns,
    "supertrend": signals.supertrend,
    "ibs_reversion": signals.ibs_reversion,
    "tsmom": signals.tsmom,
    "variance_ratio": signals.variance_ratio,
    "autocorr_momentum": signals.autocorr_momentum,
    "range_breakout": signals.range_breakout,
}


# {
#   "責務": {"external_names": "外部の予想役の名前を、定義の順で返す"},
#   "戻り値": {"names": "名前の並び"}
# }
def external_names() -> tuple[str, ...]:
    return tuple(spec.name for spec in EXTERNAL_EXPERTS)


# {
#   "責務": {"external_inputs": "指定の行の、外部の予想役ごとの合図を作る"},
#   "処理": [
#     "1分足を、設定の分でまとめる(全部の分がそろう足だけ)",
#     "足ごとの合図を作る",
#     "行ごとに、予測の時刻(使う最後の1分足の終わり)までに終わった、最後のまとめた足の合図を取る",
#     "最後のまとめた足が1本分より古い(途中の足が欠けた)行はnan"
#   ],
#   "引数": {
#     "series": "1分足", "index": "各行で使う最後の1分足の、系列内の位置",
#     "settings": "合図の設定", "names": "作る予想役の名前。なければ全部"
#   },
#   "戻り値": {"inputs": "予想役の名前と、indexと同じ長さの配列の対応"},
#   "エラー": {"ValueError": "知らない予想役の名前"},
#   "補足": [
#     "合図は予測の時刻までの足だけで決まります。系列の後ろを足し引きしても行の値は変わりません"
#   ]
# }
def external_inputs(
    series: Series,
    index: np.ndarray,
    settings: SignalSettings | None = None,
    names: Sequence[str] | None = None,
) -> dict[str, np.ndarray]:
    settings = settings or SignalSettings()
    chosen = tuple(names) if names is not None else external_names()
    unknown = [name for name in chosen if name not in _SIGNALS]
    if unknown:
        raise ValueError(f"知らない外部の予想役です: {unknown}")
    index = np.asarray(index, dtype=np.int64)
    bars = resample(series, settings.bar_min)
    width = settings.bar_min * MINUTE_MS
    predicted = series.ts_ms[index] + MINUTE_MS
    ends = bars.ts_ms + width
    last = np.searchsorted(ends, predicted, side="right") - 1
    if len(ends):
        fresh = (last >= 0) & (predicted - ends[np.maximum(last, 0)] < width)
    else:
        fresh = np.zeros(len(index), dtype=bool)
    inputs: dict[str, np.ndarray] = {}
    for name in chosen:
        per_bar = _SIGNALS[name](bars, settings) if len(bars.ts_ms) else np.empty(0)
        values = np.full(len(index), np.nan)
        if len(per_bar):
            values[fresh] = per_bar[last[fresh]]
        inputs[name] = values
    return inputs


# {
#   "責務": {"fit_external_experts": "外部の予想役の対応を、指定の行だけで作る"},
#   "引数": {
#     "inputs": "external_inputsの結果", "rows": "学習に使う行の番号",
#     "target": "行ごとの、ATRを1とした変化。結果がない行はnan", "bins": "区切りの数"
#   },
#   "戻り値": {"maps": "予想役の名前と対応"},
#   "エラー": {"KeyError": "知らない予想役"}
# }
def fit_external_experts(
    inputs: Mapping[str, np.ndarray],
    rows: Sequence[int] | np.ndarray,
    target: np.ndarray,
    bins: int = DEFAULT_BINS,
) -> dict[str, ExpertMap]:
    rows = np.asarray(rows, dtype=np.int64)
    kinds = {spec.name: spec.kind for spec in EXTERNAL_EXPERTS}
    return {
        name: fit_map(kinds[name], values[rows], target[rows], bins)
        for name, values in inputs.items()
    }


# {
#   "責務": {"forecast_external": "指定の行の、外部の予想役ごとの期待値(価格差)を求める"},
#   "処理": ["対応で、ATRを1とした期待値を求め、行のATRを掛ける"],
#   "引数": {
#     "maps": "fit_external_expertsの結果", "inputs": "external_inputsの結果",
#     "rows": "予想する行の番号", "atr": "行ごとのATR。ない行はnan"
#   },
#   "戻り値": {
#     "forecasts": "行×予想役の期待値。mapsの順。ATRがない行、合図がない行はnan"
#   }
# }
def forecast_external(
    maps: Mapping[str, ExpertMap],
    inputs: Mapping[str, np.ndarray],
    rows: Sequence[int] | np.ndarray,
    atr: np.ndarray,
) -> np.ndarray:
    rows = np.asarray(rows, dtype=np.int64)
    atr = np.asarray(atr, dtype=np.float64)
    scale = np.where(atr[rows] > 0, atr[rows], np.nan)
    columns = [maps[name].predict(inputs[name][rows]) * scale for name in maps]
    return np.column_stack(columns) if columns else np.empty((len(rows), 0))
