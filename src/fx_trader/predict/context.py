"""他の通貨・資産との関係(cross)、局面(regime)、為替に足すBTCの列(btc)を60分格子から作る部品。

設計は docs/features/prediction-scoreboard.md の版5と版7。時刻tの値は、tまでに終わった足だけで決まる。
"""

import warnings
from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np

from fx_trader.models import MINUTE_MS
from fx_trader.predict.series import Series
from fx_trader.relative.cross_section import ew_beta, idiosyncratic, market_factor, window_sum
from fx_trader.relative.strength import CURRENCIES, pair_index, rank_scores, strength_changes

_HOUR_MS = 60 * MINUTE_MS
# これより古い終値は欠けにする
_STALE_MS = 3 * _HOUR_MS
# 変化を見る窓(格子の本数)
CROSS_WINDOWS = (24, 120, 480)
_BETA_HALF_LIFE = 480
# 荒れ具合の順位を取る過去の本数と、順位を出すのに要る本数
_RANK_HISTORY = 2880
_RANK_MIN = 480
_VOL_RANK_WINDOWS = (24, 120)
_RUN_WINDOWS = (24, 120)
# 為替の行に足すBTCの変化を見る窓(格子の本数)
BTC_WINDOWS = (1, 4, 24, 120)


# {
#   "責務": {"MarketContext": "1市場の、格子の時刻×銘柄の関係と局面の列"},
#   "フィールド": {
#     "grid_ms": "格子の時刻(昇順)", "cross": "時刻×銘柄×列の関係の値",
#     "cross_names": "関係の列の名前", "regime": "時刻×銘柄×列の局面の値",
#     "regime_names": "局面の列の名前"
#   }
# }
@dataclass(frozen=True, eq=False)
class MarketContext:
    grid_ms: np.ndarray
    cross: np.ndarray
    cross_names: tuple[str, ...]
    regime: np.ndarray
    regime_names: tuple[str, ...]


# {
#   "責務": {"hourly_closes": "どれかの銘柄の足がある時間だけの60分格子と、各時刻の終値を作る"},
#   "処理": [
#     "足の終わりを次の正時に切り上げて格子にする(後の足は過去の格子を増やさない)",
#     "各時刻までに終わった最後の足の終値を使い、3時間より古ければ欠けにする"
#   ],
#   "引数": {"series": "銘柄ごとの1分足"},
#   "戻り値": ["格子の時刻", "時刻×銘柄の終値"]
# }
def hourly_closes(series: Sequence[Series]) -> tuple[np.ndarray, np.ndarray]:
    ends = [s.ts_ms + MINUTE_MS for s in series]
    grid = np.unique(
        np.concatenate([np.unique(-(-end // _HOUR_MS)) * _HOUR_MS for end in ends])
    ).astype(np.int64)
    close = np.full((len(grid), len(series)), np.nan)
    for i, (s, end) in enumerate(zip(series, ends, strict=True)):
        if not len(end):
            continue
        at = np.searchsorted(end, grid, side="right") - 1
        fresh = (at >= 0) & (grid - end[np.maximum(at, 0)] <= _STALE_MS)
        close[fresh, i] = s.close[at[fresh]]
    return grid, close


# {
#   "責務": {"_window_change": "窓の両端の対数価格の差を作る"},
#   "引数": {"logp": "時刻×銘柄の対数価格", "w": "窓の本数"},
#   "戻り値": {"change": "同じ形。端が欠けならnan"}
# }
def _window_change(logp: np.ndarray, w: int) -> np.ndarray:
    out = np.full(logp.shape, np.nan)
    out[w:] = logp[w:] - logp[:-w]
    return out


# {
#   "責務": {"_idio_sums": "因子に対する固有の動きを、窓ごとに足し合わせる"},
#   "処理": ["直前までの感応度で固有の収益を作り、窓で足す"],
#   "引数": {"ret": "時刻×銘柄の収益", "factor": "因子の収益"},
#   "戻り値": {"sums": "窓ごとの時刻×銘柄の辞書"}
# }
def _idio_sums(ret: np.ndarray, factor: np.ndarray) -> dict:
    factor = np.nan_to_num(factor)
    idio = idiosyncratic(ret, factor, ew_beta(ret, factor, _BETA_HALF_LIFE))
    return {w: np.where(np.isnan(ret), np.nan, window_sum(idio, w)) for w in CROSS_WINDOWS}


# {
#   "責務": {"_cross_columns": "市場の銘柄どうしの関係の列を作る"},
#   "処理": [
#     "為替は組から通貨の強弱を分解し、組の基準と相手、ドル、円の変化を出す",
#     "暗号資産は市場の平均とBTCの変化、BTCに対する残り(BTC自身は0)を出す",
#     "両方に、散らばり、市場因子に対する固有の動き、銘柄の間の順位を足す"
#   ],
#   "引数": {"market": "fxかcrypto", "symbols": "銘柄", "logp": "時刻×銘柄の対数価格"},
#   "戻り値": ["時刻×銘柄×列", "列の名前"]
# }
def _cross_columns(market: str, symbols: Sequence[str], logp: np.ndarray):
    n = logp.shape[1]
    ret = np.full(logp.shape, np.nan)
    ret[1:] = logp[1:] - logp[:-1]
    factor, _ = market_factor(ret, "mean")
    own = _idio_sums(ret, factor)
    columns: dict[str, np.ndarray] = {}
    if market == "fx":
        base, quote = pair_index(symbols)
        found = strength_changes(logp, base, quote, len(CURRENCIES), CROSS_WINDOWS)
        for w in CROSS_WINDOWS:
            s = found["change"][w]
            columns[f"base_{w}"] = s[:, base]
            columns[f"quote_{w}"] = s[:, quote]
            for code in ("USD", "JPY"):
                columns[f"{code.lower()}_{w}"] = np.repeat(
                    s[:, CURRENCIES.index(code)][:, None], n, axis=1
                )
            columns[f"disp_{w}"] = np.repeat(found["disp"][w][:, None], n, axis=1)
    else:
        btc = next(i for i, symbol in enumerate(symbols) if symbol.startswith("BTC"))
        against_btc = _idio_sums(ret, ret[:, btc])
        for w in CROSS_WINDOWS:
            change = _window_change(logp, w)
            columns[f"market_{w}"] = np.repeat(np.nanmean(change, axis=1)[:, None], n, axis=1)
            columns[f"btc_{w}"] = np.repeat(change[:, btc][:, None], n, axis=1)
            resid = against_btc[w].copy()
            resid[:, btc] = np.where(np.isnan(resid[:, btc]), np.nan, 0.0)
            columns[f"btc_resid_{w}"] = resid
            columns[f"disp_{w}"] = np.repeat(np.nanstd(change, axis=1)[:, None], n, axis=1)
    for w in CROSS_WINDOWS:
        columns[f"idio_{w}"] = own[w]
        columns[f"rank_{w}"] = rank_scores(_window_change(logp, w))
    matrix = np.stack(list(columns.values()), axis=2).astype(np.float32)
    return matrix, tuple(columns)


# {
#   "責務": {"_trailing_sum": "各時刻で終わる窓の合計(欠けは0)を作る"},
#   "引数": {"x": "1次元の値", "w": "窓の本数"},
#   "戻り値": {"total": "同じ長さ。窓がそろわない先頭はnan"}
# }
def _trailing_sum(x: np.ndarray, w: int) -> np.ndarray:
    return window_sum(x[:, None], w)[:, 0]


# {
#   "責務": {"_past_rank": "直前の過去の値の中で、今の値以下の割合を返す"},
#   "処理": ["今より前の本数だけを比べる。比べる値が足りなければnan"],
#   "引数": {"value": "1次元の値"},
#   "戻り値": {"rank": "0から1"}
# }
def _past_rank(value: np.ndarray) -> np.ndarray:
    padded = np.concatenate([np.full(_RANK_HISTORY, np.nan), value])
    past = np.lib.stride_tricks.sliding_window_view(padded, _RANK_HISTORY)[: len(value)]
    out = np.full(len(value), np.nan)
    for first in range(0, len(value), 4096):
        part = past[first : first + 4096]
        now = value[first : first + 4096]
        count = np.isfinite(part).sum(axis=1)
        below = (part <= now[:, None]).sum(axis=1)
        ok = (count >= _RANK_MIN) & np.isfinite(now)
        out[first : first + 4096][ok] = below[ok] / count[ok]
    return out


# {
#   "責務": {"_run_age": "同じ向きが何本続いたかを数える"},
#   "引数": {"sign": "向き(-1,0,1)の列"},
#   "戻り値": {"age": "今の向きが始まってからの本数。向きが無ければ0"}
# }
def _run_age(sign: np.ndarray) -> np.ndarray:
    at = np.arange(len(sign))
    changed = np.concatenate(([True], sign[1:] != sign[:-1]))
    start = np.maximum.accumulate(np.where(changed, at, 0))
    return np.where(sign != 0, at - start + 1, 0)


# {
#   "責務": {"_regime_columns": "1銘柄の局面の列を作る"},
#   "処理": [
#     "荒れ具合の順位は、直前の過去の荒さの中の位置にする",
#     "流れの強さは、符号つきの効率比と、荒さで割った変化にする",
#     "流れの向きが続いた長さと、始まりからの1本あたりの速さ(荒さで割る)を出す"
#   ],
#   "引数": {"logp": "1銘柄の格子の対数価格"},
#   "戻り値": {"columns": "列の名前と値の辞書"}
# }
def _regime_columns(logp: np.ndarray) -> dict:
    ret = np.zeros(len(logp))
    ret[1:] = np.nan_to_num(logp[1:] - logp[:-1])
    seen = np.isfinite(logp).astype(np.float64)
    sigma = np.sqrt(np.maximum(_trailing_sum(ret * ret, _BETA_HALF_LIFE), 0) / _BETA_HALF_LIFE)
    sigma = np.where(sigma > 0, sigma, np.nan)
    columns: dict[str, np.ndarray] = {}
    for w in _VOL_RANK_WINDOWS:
        variance = np.where(
            _trailing_sum(seen, w) >= w / 2, _trailing_sum(ret * ret, w) / w, np.nan
        )
        columns[f"vol_rank_{w}"] = _past_rank(variance)
    for w in CROSS_WINDOWS:
        total = _trailing_sum(ret, w)
        path = _trailing_sum(np.abs(ret), w)
        square = _trailing_sum(ret * ret, w)
        columns[f"efficiency_{w}"] = np.where(path > 0, total / np.where(path > 0, path, 1), np.nan)
        columns[f"trend_{w}"] = np.where(
            square > 0, total / np.sqrt(np.where(square > 0, square, 1)), np.nan
        )
    at = np.arange(len(logp))
    for w in _RUN_WINDOWS:
        sign = np.sign(np.nan_to_num(_window_change(logp[:, None], w)[:, 0]))
        age = _run_age(sign)
        first = np.maximum(at - age, 0)
        columns[f"run_age_{w}"] = sign * age
        columns[f"run_speed_{w}"] = np.where(
            age > 0, (logp - logp[first]) / np.maximum(age, 1) / sigma, np.nan
        )
    for name, value in columns.items():
        columns[name] = np.where(np.isfinite(logp), value, np.nan)
    return columns


# {
#   "責務": {"market_context": "1市場の全銘柄の足から、関係と局面の列を作る"},
#   "処理": ["60分格子の終値を作り、対数にする", "関係の列と銘柄ごとの局面の列を作る"],
#   "引数": {"market": "fxかcrypto", "symbols": "銘柄", "series": "銘柄ごとの1分足(同じ順)"},
#   "戻り値": {"context": "市場の列"}
# }
def market_context(market: str, symbols: Sequence[str], series: Sequence[Series]) -> MarketContext:
    grid, close = hourly_closes(series)
    logp = np.log(close)
    with warnings.catch_warnings():
        # 全部の銘柄が欠けた時刻の平均と散らばりは、欠けのままでよい
        warnings.simplefilter("ignore", RuntimeWarning)
        cross, cross_names = _cross_columns(market, symbols, logp)
        per_symbol = [_regime_columns(logp[:, i]) for i in range(logp.shape[1])]
    names = tuple(per_symbol[0])
    regime = np.stack(
        [np.column_stack([found[name] for name in names]) for found in per_symbol], axis=1
    ).astype(np.float32)
    return MarketContext(grid, cross, cross_names, regime, names)


# {
#   "責務": {"attach": "各銘柄の行に、予測の時刻以前の最後の格子の列を付ける"},
#   "処理": ["行の時刻以前の最後の格子を引く。格子が無い行は欠けにする"],
#   "引数": {"parts": "銘柄ごとの行(銘柄の順)", "context": "市場の列"},
#   "戻り値": {"parts": "crossとregimeを持つ行"}
# }
def attach(parts: Sequence, context: MarketContext) -> list:
    out = []
    for i, part in enumerate(parts):
        at = np.searchsorted(context.grid_ms, part.ts_ms, side="right") - 1
        found = {}
        for name, values in (("cross", context.cross), ("regime", context.regime)):
            taken = values[np.maximum(at, 0), i].copy()
            taken[at < 0] = np.nan
            found[name] = taken
        out.append(replace(part, **found))
    return out


# {
#   "責務": {"btc_columns": "為替の時刻の格子で、BTCの動きと円を除いたBTCの動きを作る"},
#   "処理": [
#     "為替の足がある時間だけの60分格子を作る(週末のBTCの動きは次の格子の変化に入る)",
#     "各時刻までに終わったBTC_JPYの最後の足の終値を使い、3時間より古ければ欠けにする",
#     "窓ごとにBTC_JPYの対数の変化と、そこからUSD_JPYの変化を引いた値を出す"
#   ],
#   "引数": {
#     "symbols": "為替の組(USD_JPYを含む)", "fx": "組ごとの1分足(同じ順)",
#     "btc": "BTC_JPYの1分足"
#   },
#   "戻り値": ["格子の時刻", "時刻×列の値(欠けはnan)", "列の名前"]
# }
def btc_columns(
    symbols: Sequence[str], fx: Sequence[Series], btc: Series
) -> tuple[np.ndarray, np.ndarray, tuple[str, ...]]:
    grid, close = hourly_closes(fx)
    usd = np.log(close[:, list(symbols).index("USD_JPY")])
    at = np.searchsorted(btc.ts_ms + MINUTE_MS, grid, side="right") - 1
    fresh = (at >= 0) & (grid - (btc.ts_ms[np.maximum(at, 0)] + MINUTE_MS) <= _STALE_MS)
    logp = np.full(len(grid), np.nan)
    logp[fresh] = np.log(btc.close[at[fresh]])
    columns: dict[str, np.ndarray] = {}
    for w in BTC_WINDOWS:
        change = _window_change(logp[:, None], w)[:, 0]
        columns[f"btc_{w}"] = change
        columns[f"btcusd_{w}"] = change - _window_change(usd[:, None], w)[:, 0]
    return grid, np.column_stack(list(columns.values())).astype(np.float32), tuple(columns)


# {
#   "責務": {"attach_btc": "各銘柄の行に、予測の時刻以前の最後の格子のBTCの列を付ける"},
#   "処理": ["全部の組に同じ値を付ける。格子が無い行は欠けにし、行は落とさない"],
#   "引数": {"parts": "銘柄ごとの行", "grid_ms": "格子の時刻", "values": "時刻×列の値"},
#   "戻り値": {"parts": "btcを持つ行"}
# }
def attach_btc(parts: Sequence, grid_ms: np.ndarray, values: np.ndarray) -> list:
    out = []
    for part in parts:
        at = np.searchsorted(grid_ms, part.ts_ms, side="right") - 1
        taken = values[np.maximum(at, 0)].copy()
        taken[at < 0] = np.nan
        out.append(replace(part, btc=taken))
    return out
