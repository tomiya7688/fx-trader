"""レバレッジの価格と現物の価格の差を、時刻の決まりで測れる形にします。"""

import sqlite3
from contextlib import closing
from pathlib import Path

import numpy as np

from fx_trader.flows.prices import Quotes, asof_index

DAY_MS = 86_400_000


# {
#   "責務": {"load_trades": "約定の1分足の始値を、時刻の順に読む"},
#   "処理": ["控えがあれば控えを読む", "無ければ読み、控えを書く"],
#   "補足": ["控えは取得元、銘柄、期間で見分けます。中身を後から直した時は控えを消します"],
#   "引数": {
#     "db": "価格の保存先", "source": "取得元", "symbol": "銘柄",
#     "start_ms": "開始(含む)", "end_ms": "終了(含まない)", "cache": "控えのフォルダ。無ければNone"
#   },
#   "戻り値": ["時刻の列", "始値の列"],
#   "副作用": ["cacheを指定するとnpzを書きます"]
# }
def load_trades(
    db: Path, source: str, symbol: str, start_ms: int, end_ms: int, cache: Path | None = None
) -> tuple[np.ndarray, np.ndarray]:
    path = None
    if cache is not None:
        path = cache / f"{source}-{symbol}-trade-{start_ms}-{end_ms}.npz"
        if path.exists():
            saved = np.load(path)
            return saved["ts"], saved["price"]
    with closing(sqlite3.connect(f"file:{db.as_posix()}?mode=ro", uri=True)) as link:
        rows = link.execute(
            "SELECT start_ms, CAST(open AS REAL) FROM bars WHERE source=? AND symbol=? "
            "AND timeframe='1m' AND price_type='trade' AND start_ms>=? AND start_ms<? "
            "ORDER BY start_ms",
            (source, symbol, start_ms, end_ms),
        )
        found = np.fromiter(rows, dtype=[("ts", np.int64), ("open", np.float64)])
    ts, price = found["ts"].copy(), found["open"].copy()
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, ts=ts, price=price)
    return ts, price


# {
#   "責務": {"with_cost": "約定の価格に、往復の費用を半分ずつ付けて買値と売値にする"},
#   "引数": {"ts": "時刻の列", "price": "価格の列", "cost_bp": "往復の費用(bp)"},
#   "戻り値": {"quotes": "Quotes"}
# }
def with_cost(ts: np.ndarray, price: np.ndarray, cost_bp: float) -> Quotes:
    half = cost_bp / 2e4
    return Quotes(ts, price * (1 - half), price * (1 + half))


# {
#   "責務": {"basis": "レバレッジの価格を現物の価格で割った比を、レバレッジの分ごとに作る"},
#   "処理": ["現物は、その分以前の直近の値を使う", "指定より古ければ、その分を除く"],
#   "引数": {
#     "leverage": "(時刻, 価格)", "spot": "(時刻, 価格)", "max_stale_min": "現物の許す古さ(分)"
#   },
#   "戻り値": {"quotes": "買値と売値が同じ比のQuotes"}
# }
def basis(
    leverage: tuple[np.ndarray, np.ndarray],
    spot: tuple[np.ndarray, np.ndarray],
    max_stale_min: int = 3,
) -> Quotes:
    source = Quotes(spot[0], spot[1], spot[1])
    at = asof_index(source, leverage[0], max_stale_min)
    ok = at >= 0
    ratio = leverage[1][ok] / spot[1][at[ok]]
    return Quotes(leverage[0][ok], ratio, ratio)


# {
#   "責務": {"premium": "指定の時刻の上乗せが、前の日までの同じ時刻に比べてどれだけ高いかを返す"},
#   "処理": [
#     "各時刻の直近3分以内の比を引く",
#     "1日ずつ前の同じ時刻の比を、指定の日数ぶん引き、中央値を基準にする",
#     "基準に足りる数が無ければ欠けにする"
#   ],
#   "引数": {
#     "ratio": "basisのQuotes", "times": "時刻の列", "lookback": "基準にする過去の日数",
#     "need": "最低限そろう日数"
#   },
#   "戻り値": {"found": "基準との差(bp)"}
# }
def premium(ratio: Quotes, times: np.ndarray, lookback: int = 30, need: int = 20) -> np.ndarray:
    shifts = np.arange(lookback + 1, dtype=np.int64) * DAY_MS
    wanted = times[:, None] - shifts[None, :]
    at = asof_index(ratio, wanted, 3)
    values = np.where(at >= 0, ratio.mid[np.maximum(at, 0)], np.nan)
    now, past = values[:, 0], values[:, 1:]
    found = np.full(times.size, np.nan)
    enough = np.isfinite(past).sum(axis=1) >= need
    found[enough] = (now[enough] / np.nanmedian(past[enough], axis=1) - 1) * 1e4
    return found
