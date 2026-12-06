"""局面の記述子と、先読みを防ぐ学習の分割。

設計は docs/features/evolved-experts.md の実装の順序2。記述子は判断の時刻(ts)だけから作り、
約定や保有の終わり(end)、結果の列は使いません。学習の行は、判断の時点の区切りより前に
結果が確定したものだけを使います。
"""

import numpy as np
import pandas as pd

HOUR_MS = 3_600_000
DAY_MS = 86_400_000
# 1970-01-01(UTC)は木曜。Python の weekday() と合わせるため 0=月曜 に直す
_EPOCH_WEEKDAY = 3


# {
#   "責務": {"describe": "判断の時刻から、局面の記述子(時間帯、曜日、荒さ)の表を作る"},
#   "処理": [
#     "時間帯はUTCの時(0〜23)",
#     "曜日は月曜を0とする",
#     "荒さは表の値をそのまま使う"
#   ],
#   "引数": {"table": "ts(判断の時刻ms)と荒さの列を持つ表"},
#   "戻り値": {"descriptors": "時間帯、曜日、荒さの列を持つ表。行の順は入力どおり"},
#   "副作用": {"結果の列": "end、net、yen等は読まない"}
# }
def describe(table: pd.DataFrame) -> pd.DataFrame:
    ts = table["ts"].to_numpy(dtype=np.int64)
    days = ts // DAY_MS
    out = pd.DataFrame(
        {
            "時間帯": (ts % DAY_MS) // HOUR_MS,
            "曜日": (days + _EPOCH_WEEKDAY) % 7,
            "荒さ": table["荒さ"].to_numpy(),
        },
        index=table.index,
    )
    return out


# {
#   "責務": {"train_mask": "判断の時刻cutより前に結果が確定した行の真偽を返す(先読みを防ぐ)"},
#   "処理": ["行の終わり(end)が cut より前の行だけを真にする"],
#   "引数": {"table": "ts と end を持つ表", "cut_ms": "学習の打ち切りの時刻(ms)"},
#   "戻り値": {"mask": "学習に使える行の真偽の配列"}
# }
def train_mask(table: pd.DataFrame, cut_ms: int) -> np.ndarray:
    return table["end"].to_numpy(dtype=np.int64) < cut_ms


# {
#   "責務": {"walk_cutoffs": "打ち切りの時刻の列が増加し重複しないことを確かめて返す"},
#   "引数": {"cuts": "打ち切りの時刻(ms)の列"},
#   "戻り値": {"cuts": "検査済みの配列"},
#   "エラー": ["増加しない時はValueError"]
# }
def walk_cutoffs(cuts) -> np.ndarray:
    arr = np.asarray(cuts, dtype=np.int64)
    if arr.size and not np.all(np.diff(arr) > 0):
        raise ValueError("打ち切りの時刻は増加して重複しないこと")
    return arr
