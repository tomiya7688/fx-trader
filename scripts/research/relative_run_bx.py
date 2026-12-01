# ruff: noqa: E501
# {
#   "責務": {"relative_run_bx": "PR6: 暗号資産の直近の動き(BTCと14銘柄平均の1時間・4時間・1日の収益)を、円クロスの予測の特徴に足す(BX)。同じ行(2022-06以降)で、基準B(BX無し)と比べる。時間の相互相関で、BTCが1時間先行して円の強弱に効く(-0.08)ため"},
#   "補足": ["使い方: relative_run_bx.py データのフォルダ 暗号のdb 出力のフォルダ"]
# }
import sys
from pathlib import Path

import numpy as np
from relative_lib import (
    BAR,
    CRYPTO,
    JPY_PAIRS,
    PAIRS,
    T0_CR,
    fx_relative_block,
    fx_target_features,
    hour_rows,
    load_crypto,
    load_fx,
    window_ret,
)
from relative_run_pred import HORIZONS, run_one

if __name__ == "__main__":
    data, db, outd = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    outd.mkdir(parents=True, exist_ok=True)
    t0, lfx, n = load_fx(data)
    lcr, ncr = load_crypto(data, db)
    rows = hour_rows(t0, n)
    rows = rows[(rows >= 1000) & (rows + 288 < n)]
    ts = t0 + (rows + 1) * BAR
    keep = ts >= T0_CR + 2000 * BAR
    rows, ts = rows[keep], ts[keep]
    blk = fx_relative_block(lfx, rows)
    kcr = (ts - T0_CR) // BAR - 1
    cols, names = [], []
    for w, wn in ((12, "1h"), (48, "4h"), (288, "1d")):
        r = window_ret(lcr, kcr, w)
        cols += [r[:, CRYPTO.index("BTC")], np.nanmean(r, axis=1)]
        names += [f"btc_{wn}", f"mkt_{wn}"]
    xc = np.stack(cols, axis=1)
    first = int(np.datetime64("2023-06-01", "ms").astype(np.int64))
    for pair in JPY_PAIRS:
        j = PAIRS.index(pair)
        xb, xr, nb, nr = fx_target_features(j, lfx, rows, blk, ts)
        fwd = {
            hn: np.where(
                np.isfinite(lfx[rows + h, j] - lfx[rows, j]),
                1e4 * (lfx[rows + h, j] - lfx[rows, j]),
                np.nan,
            )
            for hn, h in HORIZONS.items()
        }
        variants = {"B": (xb, 0.05), "BX": (np.concatenate([xb, xc], axis=1), 0.05)}
        run_one(pair, variants, ts, fwd, outd, first, {"1h": 2, "4h": 3, "1d": 9})
