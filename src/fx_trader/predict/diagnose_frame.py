# {
#   "責務": {"diagnose_frame": "診断の1行ごとの材料(特徴、結果、費用、結果が確定する時刻)を作る"},
#   "補足": [
#     "特徴は build_features が作ります。予測の時刻までに終わった足だけを使います",
#     "結果は make_labels の正解の終わりまでの変化で、確定する時刻は正解の終わりです",
#     "費用は decision.entry_cost と同じ式です。固定の値は使いません",
#     "終わりの時刻を渡すと、それ以後の足は行を作る前に切り落とします(最終確認の境目を守る)"
#   ]
# }
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

import numpy as np

from fx_trader.predict.backtest import Costs
from fx_trader.predict.decision import entry_cost
from fx_trader.predict.features import build_features
from fx_trader.predict.labels import make_labels
from fx_trader.predict.series import Series
from fx_trader.predict.sessions import FX_CRYPTO_RULE, SessionRule

_JST_HOURS_MS = 9 * 3_600_000
_HOUR_MS = 3_600_000


# {
#   "責務": {"Frame": "予測の時刻ごとの特徴、結果、費用、結果の確定時刻を配列で保持する"},
#   "フィールド": {
#     "ts_ms": "予測の時刻(昇順)", "names": "特徴の名前", "matrix": "行×特徴(float64)",
#     "ret_bp": "時間幅の先までの対数リターン(bp)。結果がない行はnan",
#     "cost_bp": "往復の費用(bp)", "spread_bp": "予測の時のスプレッド(bp)",
#     "avail_ms": "結果が確定する時刻。この時刻以後にだけ結果を使える",
#     "year": "UTCの年", "month": "UTCの年月(年×100+月)", "hour": "日本時間の時(0から23)",
#     "horizon_min": "時間幅", "step_min": "予測の間隔",
#     "pos": "各行で使う最後の1分足の位置(外部の予想役に使う)。合成の行ではNone",
#     "series": "1分足(境目で切った後)。合成の行ではNone",
#     "atr_unit": "ATRを1とした結果。外部の予想役の学習に使う。なければNone",
#     "atr_bp": "予測の時刻のATR(bp)", "peers": "他の銘柄の行(銘柄をプールする手法用)",
#     "symbol": "銘柄名。プールする手法が対象を見分けるのに使う。なければNone",
#     "traded_ms": "取引があった1分足の開始時刻(埋めた足を除く)。なければNone"
#   }
# }
@dataclass(frozen=True, eq=False)
class Frame:
    ts_ms: np.ndarray
    names: tuple[str, ...]
    matrix: np.ndarray
    ret_bp: np.ndarray
    cost_bp: np.ndarray
    spread_bp: np.ndarray
    avail_ms: np.ndarray
    year: np.ndarray
    month: np.ndarray
    hour: np.ndarray
    horizon_min: int
    step_min: int
    pos: np.ndarray | None = None
    series: Series | None = None
    atr_unit: np.ndarray | None = None
    atr_bp: np.ndarray | None = None
    peers: Mapping[str, Frame] | None = None
    symbol: str | None = None
    traded_ms: np.ndarray | None = None

    # {
    #   "責務": {"make": "時刻から年、年月、日本時間の時を求めて、行を作る"},
    #   "引数": {
    #     "ts_ms": "予測の時刻", "names": "特徴の名前", "matrix": "特徴の行列",
    #     "ret_bp": "結果(bp)", "cost_bp": "費用(bp)", "avail_ms": "結果の確定時刻",
    #     "horizon_min": "時間幅", "step_min": "予測の間隔", "spread_bp": "スプレッド(bp)",
    #     "pos": "足の位置", "series": "1分足", "atr_unit": "ATRを1とした結果",
    #     "atr_bp": "予測の時刻のATR(bp)", "peers": "他の銘柄の行", "symbol": "銘柄名"
    #   },
    #   "戻り値": {"frame": "行"}
    # }
    @classmethod
    def make(
        cls, ts_ms, names, matrix, ret_bp, cost_bp, avail_ms, *, horizon_min, step_min,
        spread_bp=None, pos=None, series=None, atr_unit=None, atr_bp=None, peers=None,
        symbol=None, traded_ms=None,
    ):  # fmt: skip
        ts_ms = np.asarray(ts_ms, dtype=np.int64)
        months = ts_ms.astype("datetime64[ms]").astype("datetime64[M]")
        years = months.astype("datetime64[Y]").astype(int) + 1970
        month = years * 100 + (months.astype(int) % 12) + 1
        hour = ((ts_ms + _JST_HOURS_MS) // _HOUR_MS % 24).astype(int)
        return cls(
            ts_ms, tuple(names), np.asarray(matrix, dtype=np.float64),
            np.asarray(ret_bp, dtype=np.float64), np.asarray(cost_bp, dtype=np.float64),
            np.zeros(len(ts_ms)) if spread_bp is None else np.asarray(spread_bp, dtype=np.float64),
            np.asarray(avail_ms, dtype=np.int64), years, month, hour, int(horizon_min),
            int(step_min), pos, series, atr_unit, atr_bp, peers, symbol, traded_ms,
        )  # fmt: skip

    # {
    #   "責務": {"column": "特徴の名前から、列を返す"},
    #   "引数": {"name": "特徴の名前"},
    #   "戻り値": {"values": "行ごとの値"},
    #   "エラー": {"KeyError": "その特徴がない"}
    # }
    def column(self, name: str) -> np.ndarray:
        return self.matrix[:, self.names.index(name)]


# {
#   "責務": {"clip_series": "指定の時刻以後の足を切り落とす"},
#   "引数": {"series": "1分足", "end_ms": "終わり(含まない)。Noneなら切らない"},
#   "戻り値": {"series": "終わりより前の足"}
# }
def clip_series(series: Series, end_ms: int | None) -> Series:
    if end_ms is None:
        return series
    size = int(np.searchsorted(series.ts_ms, end_ms, side="left"))
    if size == len(series.ts_ms):
        return series
    return Series(
        *(
            getattr(series, name)[:size]
            for name in ("ts_ms", "open", "high", "low", "close", "spread")
        )
    )


# {
#   "責務": {"build_frame": "1分足から、診断の行を作る"},
#   "処理": [
#     "終わりの時刻以後の足を切る",
#     "build_features で特徴を作り、規則で予想する時刻だけを残す",
#     "正解の終わりまでの対数リターン(bp)と、確定する時刻を求める",
#     "費用を、entry_cost の式で価格に対するbpにする",
#     "開始の時刻より前の行を除き、行数の上限があれば新しい方から残す"
#   ],
#   "引数": {
#     "series": "1分足(開始より前の足を含めてよい)", "horizon_min": "時間幅(分)",
#     "step_min": "予測の間隔(分)", "costs": "手数料とすべり", "groups": "特徴の追加の群",
#     "rule": "取引日の規則", "market": "fxかcrypto。1日後の時間幅だけ必要",
#     "from_ms": "行の開始(含む)", "end_ms": "価格を読む終わり(含まない)",
#     "max_rows": "行数の上限。新しい方から残す", "atr_multiple": "損切りの倍率(ATRを求める)",
#     "symbol": "銘柄名(行に持たせる)",
#     "traded_ms": "取引があった1分足の開始時刻(埋める前の足。行に持たせる)"
#   },
#   "戻り値": {"frame": "行。条件を満たす時刻がなければ0行"},
#   "補足": ["最終確認の境目は、呼ぶ側が end_ms に渡します"]
# }
def build_frame(
    series: Series,
    *,
    horizon_min: int,
    step_min: int,
    costs: Costs,
    groups: Iterable[str] = (),
    rule: SessionRule = FX_CRYPTO_RULE,
    market: str | None = None,
    from_ms: int = 0,
    end_ms: int | None = None,
    max_rows: int | None = None,
    atr_multiple: float = 2.0,
    symbol: str | None = None,
    traded_ms: np.ndarray | None = None,
) -> Frame:
    series = clip_series(series, end_ms)
    features = build_features(series, step_min=step_min, others={}, groups=groups, rule=rule)
    keep = (features.ts_ms >= from_ms) & np.asarray(
        rule.prediction_window(features.ts_ms, horizon_min, market), dtype=bool
    )
    if max_rows is not None and max_rows > 0 and keep.sum() > max_rows:
        keep &= np.cumsum(keep[::-1])[::-1] <= max_rows
    ts_ms, matrix, pos = features.ts_ms[keep], features.matrix[keep], features.index[keep]
    labels = make_labels(series, pos, horizon_min, rule, market=market)
    close = series.close[pos]
    ret_bp = np.full(len(pos), np.nan)
    ret_bp[labels.valid] = np.log1p(labels.change[labels.valid] / close[labels.valid]) * 1e4
    avail_ms = np.asarray(rule.label_end_ms(ts_ms, horizon_min, market), dtype=np.int64)
    cost_bp = entry_cost(close, series.spread[pos], costs) / close * 1e4
    atr_unit, atr_bp = _atr_unit(series, pos, labels, horizon_min, rule, atr_multiple)
    return Frame.make(
        ts_ms, features.names, matrix, ret_bp, cost_bp, avail_ms, horizon_min=horizon_min,
        step_min=step_min, spread_bp=series.spread[pos] / close * 1e4, pos=pos, series=series,
        atr_unit=atr_unit, atr_bp=atr_bp, symbol=symbol,
        traded_ms=traded_ms,
    )  # fmt: skip


# {
#   "責務": {"_atr_unit": "結果を、ATRを1とした変化にする(外部の予想役の学習の目的変数)"},
#   "引数": {
#     "series": "1分足", "pos": "足の位置", "labels": "正解", "horizon_min": "時間幅",
#     "rule": "規則", "atr_multiple": "損切りの倍率"
#   },
#   "戻り値": {"values": "行ごとの値", "atr_bp": "行ごとのATR(bp)。なければnan"}
# }
def _atr_unit(series, pos, labels, horizon_min, rule, atr_multiple):
    from fx_trader.predict.evaluate import stop_widths

    stop = stop_widths(series, rule.stop_basis_min(horizon_min), atr_multiple)
    atr = stop[pos] / atr_multiple
    usable = labels.valid & (atr > 0)
    unit = np.where(usable, labels.change / np.where(atr > 0, atr, 1.0), np.nan)
    close = series.close[pos]
    return unit, np.where(atr > 0, atr / close * 1e4, np.nan)
