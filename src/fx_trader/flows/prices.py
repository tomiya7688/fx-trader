"""1分足の買値と売値の始値を持ち、時刻の列に当てます。"""

import sqlite3
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

import numpy as np

MIN_MS = 60_000


# {
#   "責務": {"Quotes": "1分ごとの買値と売値の始値"},
#   "フィールド": {"ts": "足の始まりのUTCミリ秒(昇順)", "bid": "買値(bid)", "ask": "売値(ask)"}
# }
@dataclass(frozen=True)
class Quotes:
    ts: np.ndarray
    bid: np.ndarray
    ask: np.ndarray

    # {
    #   "責務": {"mid": "中値を返す"},
    #   "処理": ["買値と売値の平均を取る"],
    #   "引数": {},
    #   "戻り値": {"mid": "中値の列"}
    # }
    @property
    def mid(self) -> np.ndarray:
        return (self.bid + self.ask) / 2


# {
#   "責務": {"lookup": "指定の分ちょうどの買値と売値を返す"},
#   "処理": ["時刻を二分探索する", "分が無い所はNaNにする"],
#   "引数": {"quotes": "Quotes", "times": "足の始まりの時刻の列"},
#   "戻り値": ["買値", "売値"]
# }
def lookup(quotes: Quotes, times: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if quotes.ts.size == 0:
        empty = np.full(np.shape(times), np.nan)
        return empty, empty.copy()
    at = np.minimum(np.searchsorted(quotes.ts, times), quotes.ts.size - 1)
    found = quotes.ts[at] == times
    return np.where(found, quotes.bid[at], np.nan), np.where(found, quotes.ask[at], np.nan)


# {
#   "責務": {"asof_index": "指定の時刻以前の最後の分の位置を返す"},
#   "処理": ["二分探索し、古すぎる場合と、前に分が無い場合は-1にする"],
#   "引数": {"quotes": "Quotes", "times": "時刻の列", "max_stale_min": "許す古さ(分)"},
#   "戻り値": {"index": "位置の列。無ければ-1"}
# }
def asof_index(quotes: Quotes, times: np.ndarray, max_stale_min: int) -> np.ndarray:
    if quotes.ts.size == 0:
        return np.full(np.shape(times), -1)
    at = np.searchsorted(quotes.ts, times, side="right") - 1
    stale = times - quotes.ts[np.maximum(at, 0)]
    return np.where((at >= 0) & (stale <= max_stale_min * MIN_MS), at, -1)


# {
#   "責務": {"load_quotes": "保存した価格から、買値と売値がそろう分の始値を読む"},
#   "処理": [
#     "控えがあれば控えを読む",
#     "買値と売値を別々に読み、両方にある分を残す",
#     "控えを書く"
#   ],
#   "補足": ["控えは取得元、銘柄、期間で見分けます。中身を後から直した時は控えを消します"],
#   "引数": {
#     "db": "価格の保存先", "source": "取得元", "symbol": "銘柄",
#     "start_ms": "開始(含む)", "end_ms": "終了(含まない)", "cache": "控えのフォルダ。無ければNone"
#   },
#   "戻り値": {"quotes": "Quotes"},
#   "副作用": ["cacheを指定するとnpzを書きます"]
# }
def load_quotes(
    db: Path, source: str, symbol: str, start_ms: int, end_ms: int, cache: Path | None = None
) -> Quotes:
    path = None
    if cache is not None:
        path = cache / f"{source}-{symbol}-{start_ms}-{end_ms}.npz"
        if path.exists():
            saved = np.load(path)
            return Quotes(saved["ts"], saved["bid"], saved["ask"])
    sides = {}
    with closing(sqlite3.connect(f"file:{db.as_posix()}?mode=ro", uri=True)) as link:
        for side in ("bid", "ask"):
            rows = link.execute(
                "SELECT start_ms, CAST(open AS REAL) FROM bars WHERE source=? AND symbol=? "
                "AND timeframe='1m' AND price_type=? AND start_ms>=? AND start_ms<? "
                "ORDER BY start_ms",
                (source, symbol, side, start_ms, end_ms),
            )
            sides[side] = np.fromiter(rows, dtype=[("ts", np.int64), ("open", np.float64)])
    ts, left, right = np.intersect1d(
        sides["bid"]["ts"], sides["ask"]["ts"], assume_unique=True, return_indices=True
    )
    quotes = Quotes(ts, sides["bid"]["open"][left], sides["ask"]["open"][right])
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, ts=quotes.ts, bid=quotes.bid, ask=quotes.ask)
    return quotes
