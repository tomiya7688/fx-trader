"""経済指標・政策会合の発表時刻の暦を読み、発表の前後の窓にいるかを判定する(点検D2)。

暦は data/external.sqlite3 の events 表(日銀・FOMC・ECB・英中銀・米雇用統計・米CPI、2012〜2028年)。
公表時刻が名目(正午JSTなど)のものがあるため、窓は余裕を持たせて使う。
"""

import sqlite3
from pathlib import Path

import numpy as np


# {
#   "責務": {"load_event_times": "events表から、指定の種類の発表時刻(UNIX秒)を昇順で読む"},
#   "処理": ["ts_ms を1000で割って秒にする", "種類は kind 列で絞る"],
#   "引数": {"db": "external.sqlite3のパス", "kinds": "種類の列(nfp, us_cpi, fomc, boj, ecb, boe)"},
#   "戻り値": ["昇順のint64配列(UNIX秒)"]
# }
def load_event_times(db: Path, kinds=("nfp", "us_cpi", "fomc", "boj", "ecb", "boe")) -> np.ndarray:
    con = sqlite3.connect(db)
    marks = ",".join("?" * len(kinds))
    rows = con.execute(
        f"select ts_ms from events where kind in ({marks}) order by ts_ms", tuple(kinds)
    ).fetchall()
    con.close()
    return np.array([r[0] // 1000 for r in rows], dtype=np.int64)


# {
#   "責務": {"near_event": "各時刻が、発表の前 before_s 秒から後 after_s 秒の窓に入るかを返す"},
#   "処理": ["発表時刻の配列に対して二分探索し、直前以降で最も近い発表との差を見る"],
#   "引数": {"ts": "UNIX秒の配列", "times": "昇順の発表時刻", "before_s": "発表の前の窓(秒)", "after_s": "発表の後の窓(秒)"},
#   "戻り値": ["bool配列(窓の中ならTrue)"]
# }
def near_event(ts, times, before_s: int, after_s: int) -> np.ndarray:
    ts = np.asarray(ts, dtype=np.int64)
    times = np.asarray(times, dtype=np.int64)
    if times.size == 0:
        return np.zeros(ts.size, dtype=bool)
    # 発表が ts より後ろにある最初の位置(before_s 以内か)と、直前の発表(after_s 以内か)を見る
    i = np.searchsorted(times, ts, side="left")
    nxt = np.where(
        i < times.size, times[np.minimum(i, times.size - 1)] - ts, np.iinfo(np.int64).max
    )
    prv = np.where(i > 0, ts - times[np.maximum(i - 1, 0)], np.iinfo(np.int64).max)
    return (nxt <= before_s) | (prv <= after_s)
