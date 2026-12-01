"""流れごとの損益の幅を、過去の日だけでそろえます。"""

from dataclasses import replace

import numpy as np

from fx_trader.integration.streams import StreamBook


# {
#   "責務": {"scale_book": "各流れの建てる量を、直近の取引日の変動が同じ目標になるように変えた表を返す"},
#   "処理": [
#     "第t日の倍率は、第t日より前の直近の期間の、取引した日の損益の標準偏差だけで決める",
#     "倍率は目標÷標準偏差で、上限で止める。建てる量が増えれば費用も同じ割合で増えるので、取引数にも掛ける",
#     "取引した日が足りない流れは、その日は使わない(損益0、稼働なし)"
#   ],
#   "引数": {
#     "book": "StreamBook", "target_bp": "取引した日の標準偏差の目標(bp)",
#     "lookback": "変動を測る直近の日数", "min_active": "必要な取引日数",
#     "cap": "倍率の上限(借りて建てる倍率の上限)", "floor_bp": "標準偏差の下限(bp)"
#   },
#   "戻り値": {"book": "倍率を掛けたStreamBook"},
#   "エラー": {"ValueError": "目標、上限、日数が範囲外の時"}
# }
def scale_book(
    book: StreamBook,
    target_bp: float,
    lookback: int = 120,
    min_active: int = 20,
    cap: float = 5.0,
    floor_bp: float = 1.0,
) -> StreamBook:
    if target_bp <= 0 or cap <= 0 or min_active < 2 or lookback < min_active:
        raise ValueError("target_bp/cap/min_active/lookbackが範囲外です")
    days, streams = book.pnl.shape
    factor = np.zeros((days, streams))
    for t in range(min_active, days):
        lo = max(0, t - lookback)
        act = book.active[lo:t]
        values = np.where(act, book.pnl[lo:t], 0.0)
        count = act.sum(axis=0)
        mean = values.sum(axis=0) / np.maximum(count, 1)
        square = np.where(act, (values - mean) ** 2, 0.0).sum(axis=0)
        spread = np.sqrt(square / np.maximum(count - 1, 1))
        ready = count >= min_active
        factor[t, ready] = np.minimum(cap, target_bp / np.maximum(spread[ready], floor_bp))
    trades = None if book.trades is None else book.trades * factor
    return replace(book, pnl=book.pnl * factor, active=book.active & (factor > 0), trades=trades)
