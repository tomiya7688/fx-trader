"""建てる前に分かる値です。約定する分の価格は使いません。"""

import numpy as np

from fx_trader.flows.prices import MIN_MS, Quotes, asof_index

_DAY_MIN = 1440
_RANGE_DAYS = 20


# {
#   "責務": {"_range_bp": "指定の時刻までの24時間の中値の値幅を返す"},
#   "処理": ["区間の中値の最大と最小の差を、最後の中値で割る。60分に満たない区間は欠け"],
#   "引数": {"quotes": "Quotes", "mid": "中値", "ends": "区間の終わりの時刻(含む)の列"},
#   "戻り値": {"found": "値幅(bp)の列"}
# }
def _range_bp(quotes: Quotes, mid: np.ndarray, ends: np.ndarray) -> np.ndarray:
    stop = np.searchsorted(quotes.ts, ends, side="right")
    begin = np.searchsorted(quotes.ts, ends - _DAY_MIN * MIN_MS, side="right")
    found = np.full(ends.shape, np.nan)
    for k, (a, b) in enumerate(zip(begin, stop, strict=True)):
        if b - a >= 60:
            part = mid[a:b]
            found[k] = (part.max() - part.min()) / part[-1] * 1e4
    return found


# {
#   "責務": {"entry_features": "入りの1分前までの価格だけで、条件の値を作る"},
#   "処理": [
#     "1分前の中値と、60分、180分、1日、5日の前の中値の比を取る",
#     "直前24時間の値幅と、その前の20日の値幅の中央値との比を取る",
#     "1分前の価格差をbpにする"
#   ],
#   "引数": {"quotes": "Quotes", "entry_ms": "入りの時刻の列"},
#   "戻り値": {"found": "名前と値の列の辞書"},
#   "補足": ["約定する分の価格を使うと、約定の価格の揺れが戻りに見えるため、1分前で止めます"]
# }
def entry_features(quotes: Quotes, entry_ms: np.ndarray) -> dict[str, np.ndarray]:
    mid = quotes.mid
    seen = entry_ms - MIN_MS

    def at(times: np.ndarray, stale: int) -> np.ndarray:
        index = asof_index(quotes, times, stale)
        return np.where(index >= 0, mid[index], np.nan)

    now = at(seen, 30)
    found = {}
    for name, minutes, stale in (
        ("runup_60", 60, 30),
        ("runup_180", 180, 30),
        ("move_1d", _DAY_MIN, 3 * _DAY_MIN),
        ("move_5d", 5 * _DAY_MIN, 3 * _DAY_MIN),
    ):
        found[name] = (now / at(seen - minutes * MIN_MS, stale) - 1) * 1e4
    found["range_1d"] = _range_bp(quotes, mid, seen)
    past = np.stack(
        [_range_bp(quotes, mid, seen - k * _DAY_MIN * MIN_MS) for k in range(1, _RANGE_DAYS + 1)]
    )
    # 週末の欠けを除いた中央値。全部欠ける行はNaNにします
    usable = np.isfinite(past).any(axis=0)
    typical = np.full(seen.shape, np.nan)
    typical[usable] = np.nanmedian(past[:, usable], axis=0)
    found["range_ratio"] = found["range_1d"] / typical
    index = asof_index(quotes, seen, 30)
    spread = (quotes.ask[index] - quotes.bid[index]) / mid[index] * 1e4
    found["spread"] = np.where(index >= 0, spread, np.nan)
    return found
