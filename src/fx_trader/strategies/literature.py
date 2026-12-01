# {
#   "責務": {"literature": "文献と公開手法の売買ルールを、足の配列から『持つ向き』の配列にする"},
#   "補足": [
#     "どの関数も、足(Series)を受け取り、足ごとの向き(買い1、売り-1、持たない0)を返す",
#     "位置iの向きは、位置iの終値までに分かる値だけで決まる。次の足の損益に使う",
#     "出典と版とライセンスは LITERATURE_SPECS にある。定義だけを書き直し、コードは写さない",
#     "値の初期値は出典の標準で、結果を見て選ばない。変えると試した数が増える",
#     "設計と実測は docs/features/literature-methods.md にある"
#   ]
# }
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from fx_trader.predict.indicators import atr, rsi, sma
from fx_trader.predict.series import Series

_TINY = 1e-12


# {
#   "責務": {"LiteratureSpec": "文献の手法1つの名前と出典を保持する"},
#   "フィールド": {
#     "name": "手法の名前", "group": "群(trend、reversion)", "source": "出典の名前と場所",
#     "version": "確認した版か年", "license": "出典のライセンス", "method": "取り入れた手法の要点",
#     "evidence": "実測の要約(設計書の表が正本)"
#   }
# }
@dataclass(frozen=True)
class LiteratureSpec:
    name: str
    group: str
    source: str
    version: str
    license: str
    method: str
    evidence: str


LITERATURE_SPECS: tuple[LiteratureSpec, ...] = (
    LiteratureSpec(
        "donchian_turtle",
        "trend",
        "Faith, Way of the Turtle (2007)。20本の高安の突破で建て、10本の反対側で手仕舞い",
        "2007",
        "手法の定義は公開(コードの写しなし)",
        "直前n本の高値を終値が超えたら買い、安値を割ったら売り。短い反対側の突破で手仕舞い",
        "BTCとETHの日足(2015年以降)で、固定の値のまま補正後も有意",
    ),
    LiteratureSpec(
        "supertrend_trend",
        "trend",
        "Supertrend(freqtrade-strategies の Supertrend.py の定義。GPL-3.0のためコードは写さない)",
        "2026-12",
        "定義は公開",
        "ATRの帯(中値±倍率×ATR)を終値が抜けた向きを持つ",
        "BTCとETHの日足(2015年以降)で、固定の値のまま補正後も有意",
    ),
    LiteratureSpec(
        "ichimoku_cloud",
        "trend",
        "一目均衡表(細田悟一、1969)。公開の指標の定義",
        "1969",
        "定義は公開",
        "価格が雲の上で転換線が基準線の上なら買い、雲の下で転換線が下なら売り、他は持たない",
        "BTCとETHの日足(2015年以降)で、固定の値のまま補正後も有意",
    ),
    LiteratureSpec(
        "rsi2_connors",
        "reversion",
        "Connors, Alvarez, Short Term Trading Strategies That Work (2008)。公開の解説(StockCharts)",
        "2008",
        "定義は公開",
        "200本平均の上でRSI(2)が低ければ買い、下で高ければ売り。5本平均を越えたら手仕舞い",
        "ETFの日足で固定の値のまま補正後も有意(実測は設計書)",
    ),
    LiteratureSpec(
        "ibs_reversion",
        "reversion",
        "IBS(Internal Bar Strength)。Connors系の公開の指標",
        "2026-12",
        "定義は公開",
        "終値が足の下端に近ければ買い、上端に近ければ売る。1本だけ持つ",
        "株価指数の日足で、固定・全期間・逐次のどれも補正後も有意",
    ),
)
LITERATURE_NAMES: tuple[str, ...] = tuple(s.name for s in LITERATURE_SPECS)


# {
#   "責務": {"LiteratureSettings": "各手法の本数や閾値の初期値を保持する。値は出典の標準"},
#   "フィールド": {
#     "donchian_n": "海亀の入りの本数", "donchian_exit": "出の本数",
#     "st_period": "SupertrendのATRの本数", "st_mult": "Supertrendの倍率",
#     "tenkan": "一目の転換線の本数", "kijun": "基準線の本数", "senkou_b": "先行スパンBの本数",
#     "rsi_n": "RSIの本数", "rsi_low": "買いのRSIの上限", "rsi_high": "売りのRSIの下限",
#     "rsi_trend": "トレンドを見る移動平均の本数", "rsi_exit": "手仕舞いの移動平均の本数",
#     "ibs_edge": "IBSの買い(下端)の閾値。売りは1-この値"
#   }
# }
@dataclass(frozen=True)
class LiteratureSettings:
    donchian_n: int = 20
    donchian_exit: int = 10
    st_period: int = 10
    st_mult: float = 3.0
    tenkan: int = 9
    kijun: int = 26
    senkou_b: int = 52
    rsi_n: int = 2
    rsi_low: float = 10.0
    rsi_high: float = 90.0
    rsi_trend: int = 200
    rsi_exit: int = 5
    ibs_edge: float = 0.2

    def __post_init__(self) -> None:
        counts = (
            "donchian_n", "donchian_exit", "st_period", "tenkan", "kijun", "senkou_b",
            "rsi_n", "rsi_trend", "rsi_exit",
        )  # fmt: skip
        for name in counts:
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f"{name} は1以上の整数にします: {value!r}")
        if not self.st_mult > 0:
            raise ValueError("st_mult は正の値にします")
        if not 0 < self.rsi_low < self.rsi_high < 100:
            raise ValueError("rsi_low < rsi_high を0から100の間で指定します")
        if not 0 < self.ibs_edge < 0.5:
            raise ValueError("ibs_edge は0より大きく0.5未満にします")


# {
#   "責務": {"_prior_extreme": "直前n本(その足を含まない)の高値の最大か安値の最小を返す"},
#   "引数": {"values": "高値か安値の列", "n": "本数", "use_max": "Trueなら最大、Falseなら最小"},
#   "戻り値": {"out": "位置iに、位置i-nからi-1までの極値。足りない先頭はnan"}
# }
def _prior_extreme(values: np.ndarray, n: int, use_max: bool) -> np.ndarray:
    out = np.full(len(values), np.nan)
    if len(values) > n:
        window = sliding_window_view(values[:-1], n)
        out[n:] = window.max(axis=1) if use_max else window.min(axis=1)
    return out


# {
#   "責務": {"donchian_turtle": "海亀の突破の売買。高安の突破で建て、短い反対側の突破で手仕舞う"},
#   "処理": [
#     "直前の入りの本数の高値と安値、直前の出の本数の高値と安値を求める",
#     "持たない時は、終値が入りの高値を超えたら買い、安値を割ったら売る",
#     "買い中は入りの安値を割れば売りに入れ替え、出の安値を割れば手仕舞う(売り中は逆)"
#   ],
#   "引数": {"bars": "まとめた足", "settings": "設定"},
#   "戻り値": {"direction": "足ごとの向き(1、0、-1)"}
# }
def donchian_turtle(bars: Series, settings: LiteratureSettings) -> np.ndarray:
    close = bars.close
    up = _prior_extreme(bars.high, settings.donchian_n, True)
    lo = _prior_extreme(bars.low, settings.donchian_n, False)
    exit_up = _prior_extreme(bars.high, settings.donchian_exit, True)
    exit_lo = _prior_extreme(bars.low, settings.donchian_exit, False)
    out = np.zeros(len(close))
    state = 0.0
    for i in range(len(close)):
        if np.isnan(up[i]) or np.isnan(lo[i]):
            continue
        if close[i] > up[i]:
            state = 1.0
        elif close[i] < lo[i]:
            state = -1.0
        elif state == 1.0 and close[i] < exit_lo[i]:
            state = 0.0
        elif state == -1.0 and close[i] > exit_up[i]:
            state = 0.0
        out[i] = state
    return out


# {
#   "責務": {"supertrend_trend": "Supertrendの向きを返す"},
#   "処理": [
#     "中値±倍率×ATRの帯を作り、上の帯は下がる方向にだけ、下の帯は上がる方向にだけ動かす",
#     "下の帯を終値が割れば売り、上の帯を超えれば買いに切り替える"
#   ],
#   "引数": {"bars": "まとめた足", "settings": "設定"},
#   "戻り値": {"direction": "足ごとの向き(1、-1)。ATRが無い先頭は0"}
# }
def supertrend_trend(bars: Series, settings: LiteratureSettings) -> np.ndarray:
    high, low, close = bars.high, bars.low, bars.close
    band = atr(high, low, close, settings.st_period)
    size = len(close)
    out = np.zeros(size)
    upper = np.full(size, np.nan)
    lower = np.full(size, np.nan)
    for i in range(1, size):
        if np.isnan(band[i]):
            continue
        mid = (high[i] + low[i]) / 2
        raw_up = mid + settings.st_mult * band[i]
        raw_lo = mid - settings.st_mult * band[i]
        if np.isnan(upper[i - 1]):
            upper[i], lower[i] = raw_up, raw_lo
            out[i] = 1.0 if close[i] > mid else -1.0
            continue
        upper[i] = (
            raw_up if (raw_up < upper[i - 1] or close[i - 1] > upper[i - 1]) else upper[i - 1]
        )
        lower[i] = (
            raw_lo if (raw_lo > lower[i - 1] or close[i - 1] < lower[i - 1]) else lower[i - 1]
        )
        if out[i - 1] >= 0:
            out[i] = -1.0 if close[i] < lower[i] else 1.0
        else:
            out[i] = 1.0 if close[i] > upper[i] else -1.0
    return out


# {
#   "責務": {"_mid_range": "直近n本の高値の最大と安値の最小の中央を返す"},
#   "引数": {"high": "高値", "low": "安値", "n": "本数"},
#   "戻り値": {"out": "中央。有効なのは位置n-1から"}
# }
def _mid_range(high: np.ndarray, low: np.ndarray, n: int) -> np.ndarray:
    out = np.full(len(high), np.nan)
    if len(high) >= n:
        out[n - 1 :] = (
            sliding_window_view(high, n).max(axis=1) + sliding_window_view(low, n).min(axis=1)
        ) / 2
    return out


# {
#   "責務": {"ichimoku_cloud": "一目均衡表の雲と転換線・基準線から向きを返す"},
#   "処理": [
#     "転換線、基準線、先行スパンAとBを求める。雲は基準線の本数だけ前に計算した値",
#     "終値が雲の上で転換線が基準線より上なら買い、雲の下で下なら売り、他は持たない"
#   ],
#   "引数": {"bars": "まとめた足", "settings": "設定"},
#   "戻り値": {"direction": "足ごとの向き(1、0、-1)"}
# }
def ichimoku_cloud(bars: Series, settings: LiteratureSettings) -> np.ndarray:
    high, low, close = bars.high, bars.low, bars.close
    tenkan = _mid_range(high, low, settings.tenkan)
    kijun = _mid_range(high, low, settings.kijun)
    span_a_raw = (tenkan + kijun) / 2
    span_b_raw = _mid_range(high, low, settings.senkou_b)
    shift = settings.kijun
    span_a = np.full(len(close), np.nan)
    span_b = np.full(len(close), np.nan)
    if len(close) > shift:
        span_a[shift:] = span_a_raw[:-shift]
        span_b[shift:] = span_b_raw[:-shift]
    with np.errstate(invalid="ignore"):
        top = np.fmax(span_a, span_b)
        bottom = np.fmin(span_a, span_b)
        long = (close > top) & (tenkan > kijun)
        short = (close < bottom) & (tenkan < kijun)
    return long.astype(float) - short.astype(float)


# {
#   "責務": {"rsi2_connors": "ConnorsのRSI(2)の逆張り。トレンド平均の側で売られすぎを買う"},
#   "処理": [
#     "RSIが下限未満で終値がトレンド平均より上なら買い、上限超えでトレンド平均より下なら売る",
#     "買い中は終値が短い平均を超えたら、売り中は割ったら手仕舞う"
#   ],
#   "引数": {"bars": "まとめた足", "settings": "設定"},
#   "戻り値": {"direction": "足ごとの向き(1、0、-1)"}
# }
def rsi2_connors(bars: Series, settings: LiteratureSettings) -> np.ndarray:
    close = bars.close
    value = rsi(close, settings.rsi_n)
    trend = sma(close, settings.rsi_trend)
    fast = sma(close, settings.rsi_exit)
    out = np.zeros(len(close))
    state = 0.0
    for i in range(len(close)):
        if np.isnan(value[i]) or np.isnan(fast[i]) or np.isnan(trend[i]):
            continue
        if state == 0.0:
            if value[i] < settings.rsi_low and close[i] > trend[i]:
                state = 1.0
            elif value[i] > settings.rsi_high and close[i] < trend[i]:
                state = -1.0
        elif state == 1.0 and close[i] > fast[i]:
            state = 0.0
        elif state == -1.0 and close[i] < fast[i]:
            state = 0.0
        out[i] = state
    return out


# {
#   "責務": {"ibs_reversion": "IBS(足の中の終値の位置)の逆張り。次の1本だけ持つ"},
#   "処理": ["(終値-安値)÷(高値-安値)が閾値未満なら買い、1-閾値より大きければ売る"],
#   "引数": {"bars": "まとめた足", "settings": "設定"},
#   "戻り値": {"direction": "足ごとの向き(1、0、-1)。高安が同じ足は0"}
# }
def ibs_reversion(bars: Series, settings: LiteratureSettings) -> np.ndarray:
    span = bars.high - bars.low
    ibs = np.where(span > _TINY, (bars.close - bars.low) / np.maximum(span, _TINY), 0.5)
    edge = settings.ibs_edge
    return np.where(ibs < edge, 1.0, np.where(ibs > 1 - edge, -1.0, 0.0))


_FUNCTIONS = {
    "donchian_turtle": donchian_turtle,
    "supertrend_trend": supertrend_trend,
    "ichimoku_cloud": ichimoku_cloud,
    "rsi2_connors": rsi2_connors,
    "ibs_reversion": ibs_reversion,
}


# {
#   "責務": {"literature_positions": "名前の手法ごとに、足ごとの向きを返す"},
#   "引数": {"bars": "まとめた足", "names": "手法の名前(省略で全部)", "settings": "設定"},
#   "戻り値": {"positions": "名前→向きの配列"},
#   "エラー": {"ValueError": "知らない名前"}
# }
def literature_positions(
    bars: Series,
    names: Sequence[str] | None = None,
    settings: LiteratureSettings | None = None,
) -> dict[str, np.ndarray]:
    chosen = tuple(names) if names is not None else LITERATURE_NAMES
    unknown = [n for n in chosen if n not in _FUNCTIONS]
    if unknown:
        raise ValueError(f"知らない手法です: {unknown!r}")
    cfg = settings or LiteratureSettings()
    return {name: _FUNCTIONS[name](bars, cfg) for name in chosen}


# {
#   "責務": {"position_pnl_bp": "足の終値で決めた向きを次の足に持った時の、費用後の損益(bp)を返す"},
#   "処理": [
#     "位置iの向きを、位置i+1の足の対数の変化(bp)に掛ける",
#     "向きが変わるたびに、変化量×片道の費用を引く"
#   ],
#   "引数": {"close": "終値", "direction": "足ごとの向き", "cost_bp": "片道の費用(bp)"},
#   "戻り値": {"pnl": "足ごとの損益。位置iは、位置i-1の向きで持った足iの損益。先頭は0"}
# }
def position_pnl_bp(close: np.ndarray, direction: np.ndarray, cost_bp: float) -> np.ndarray:
    change = np.zeros(len(close))
    if len(close) > 1:
        change[1:] = np.diff(np.log(close)) * 1e4
    held = np.concatenate([[0.0], direction[:-1]])
    before = np.concatenate([[0.0], held[:-1]])
    return held * np.nan_to_num(change) - cost_bp * np.abs(held - before)
