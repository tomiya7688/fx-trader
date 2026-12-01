# ruff: noqa: E501
# {
#   "責務": {"relative_ic": "相対値の特徴ごとに、先のH後の収益との順位相関(IC)を、全期間・前半・後半・直近365日で測る(円クロス6本と暗号資産6銘柄の平均)。特徴を足す前に、1つずつの情報量を見る"},
#   "補足": ["使い方: relative_ic.py データのフォルダ 暗号のdb", "単変量の順位相関なので、符号は特徴の向きのまま(ICが正なら、特徴が大きいほど先が上がる)"]
# }
import sys
from pathlib import Path

import numpy as np
from relative_lib import (
    BAR,
    CRYPTO,
    GMO_CRYPTO,
    JPY_PAIRS,
    PAIRS,
    T0_CR,
    crypto_relative_block,
    crypto_target_features,
    fx_relative_block,
    fx_target_features,
    hour_rows,
    load_crypto,
    load_fx,
)
from scipy.stats import spearmanr


# {
#   "責務": {"ic_row": "1つの特徴と先の収益の順位相関を、期間ごとに返す"},
#   "引数": {"x": "(N,)", "f": "(N,)先の収益", "ts": "時刻"}, "戻り値": {"ics": "(全期間, 前半, 後半, 直近365日)"}
# }
def ic_row(x, f, ts):
    ok = np.isfinite(x) & np.isfinite(f) & (f != 0)
    x, f, ts = x[ok], f[ok], ts[ok]
    n = len(x)
    if n < 500:
        return (np.nan,) * 4
    cut = ts[-1] - 365 * 86_400_000
    sl = (slice(0, n), slice(0, n // 2), slice(n // 2, n), ts >= cut)
    return tuple(float(spearmanr(x[s], f[s])[0]) for s in sl)


if __name__ == "__main__":
    data, db = Path(sys.argv[1]), Path(sys.argv[2])
    t0, lfx, n = load_fx(data)
    rows = hour_rows(t0, n)
    rows = rows[(rows >= 1000) & (rows + 288 < n)]
    ts = t0 + (rows + 1) * BAR
    blk = fx_relative_block(lfx, rows)
    res = {}
    for pair in JPY_PAIRS:
        j = PAIRS.index(pair)
        xb, xr, nb, nr = fx_target_features(j, lfx, rows, blk, ts)
        names = nb + nr
        x = np.concatenate([xb, xr], axis=1)
        base, quote = pair[:3], "JPY"
        diffs = {}
        for wn in ("5m", "15m", "1h", "4h", "1d"):
            ib, iq = nr.index(f"s_{base}_{wn}"), nr.index(f"s_{quote}_{wn}")
            diffs[f"強弱差(基準-円)_{wn}"] = xr[:, ib] - xr[:, iq]
            diffs[f"順位差_{wn}"] = (
                xr[:, nr.index(f"rank_b_{wn}")] - xr[:, nr.index(f"rank_q_{wn}")]
            )
            diffs[f"残差_{wn}"] = xr[:, nr.index(f"resid_{wn}")]
            diffs[f"散らばり_{wn}"] = xr[:, nr.index(f"disp_{wn}")]
            diffs[f"自分の収益_{wn}"] = xb[:, nb.index(f"own_{wn}")]
        for h in (6, 24, 120):
            diffs[f"減衰水準差_{h}h"] = (
                xr[:, nr.index(f"dec_{base}_{h}h")] - xr[:, nr.index(f"dec_{quote}_{h}h")]
            )
        diffs["三角|z|平均"] = xr[:, nr.index("tri_absz_mean")]
        for hn, h in (("4h", 48), ("1d", 288)):
            f = 1e4 * (lfx[rows + h, j] - lfx[rows, j])
            for k, v in diffs.items():
                res.setdefault(("fx", hn, k), []).append(ic_row(v, f, ts))
    lcr, ncr = load_crypto(data, db)
    rows = hour_rows(T0_CR, ncr)
    rows = rows[(rows >= 1000) & (rows + 288 < ncr)]
    ts = T0_CR + (rows + 1) * BAR
    cblk = crypto_relative_block(lcr, rows)
    for c in GMO_CRYPTO:
        j = CRYPTO.index(c)
        xb, xr, nb, nr = crypto_target_features(j, lcr, rows, cblk, ts, None)
        feats = {
            k: xr[:, nr.index(k)]
            for k in (
                "raw_1h",
                "raw_4h",
                "raw_24h",
                "idio_1h",
                "idio_4h",
                "idio_24h",
                "idio_72h",
                "idio_168h",
                "rank_mom_4h",
                "rank_mom_24h",
                "mkt_4h",
                "mkt_24h",
                "disp_24h",
                "beta",
            )
        }
        feats.update({f"自分の収益_{k}": xb[:, nb.index(f"own_{k}")] for k in ("1h", "4h", "1d")})
        for hn, h in (("4h", 48), ("1d", 288)):
            f = 1e4 * (lcr[rows + h, j] - lcr[rows, j])
            for k, v in feats.items():
                res.setdefault(("cr", hn, k), []).append(ic_row(v, f, ts))
    print("| 市場 | 先 | 特徴 | IC全期間 | 前半 | 後半 | 直近365日 |")
    print("| --- | --- | --- | --- | --- | --- | --- |")
    for (kind, hn, k), v in res.items():
        a = np.nanmean(np.array(v), axis=0)
        print(f"| {kind} | {hn} | {k} | {a[0]:+.4f} | {a[1]:+.4f} | {a[2]:+.4f} | {a[3]:+.4f} |")
