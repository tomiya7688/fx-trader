# {
#   "責務": {"source_check": "測定に使うFXCMの1時間足が、取引するGMOコインFXの気配と同じ動きかを、重なる3か月で確かめる(1時間収益の相関と差の大きさ)"},
#   "補足": ["期間は2026-05-30〜08-28。GMOは1分足の気配(bid/ask)の中値の各時間の最後、FXCMは1時間足の中値の終値。使い方: .venv/Scripts/python.exe scripts/research/source_check.py"]
# }
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

from catalog_run import CACHE, FX

ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    con = sqlite3.connect(
        f"file:{(ROOT / 'data' / 'fx_trader.sqlite3').as_posix()}?mode=ro", uri=True
    )
    a = int(pd.Timestamp("2026-05-30").timestamp() * 1000)
    b = int(pd.Timestamp("2026-08-29").timestamp() * 1000)
    for s in FX:
        df = pd.read_sql(
            "select start_ms, price_type, close from bars where source='gmo_fx' and symbol=? and timeframe='1m' and start_ms>=? and start_ms<?",
            con,
            params=(s, a, b),
        )
        p = df.pivot_table(index="start_ms", columns="price_type", values="close", aggfunc="last")
        p = p.astype(float).dropna()
        mid = (p["ask"] + p["bid"]) / 2
        mid.index = pd.to_datetime(mid.index, unit="ms")
        g = mid.groupby(mid.index.floor("h")).last()
        bz, az = np.load(CACHE / f"fxcm_{s}_bid_1h.npz"), np.load(CACHE / f"fxcm_{s}_ask_1h.npz")
        f = pd.Series((bz["c"] + az["c"]) / 2, index=pd.to_datetime(bz["t"], unit="ms"))
        f = f[~f.index.duplicated()]
        j = pd.concat([g, f], axis=1, keys=["gmo", "fxcm"]).dropna()
        j = j.loc["2026-05-30":"2026-08-28"]
        r = np.log(j).diff().dropna() * 1e4
        d = r["gmo"] - r["fxcm"]
        print(
            s,
            "n",
            len(r),
            "相関",
            round(float(r.corr().iloc[0, 1]), 4),
            "差のsd(bp)",
            round(float(d.std()), 2),
            "gmoのsd",
            round(float(r["gmo"].std()), 2),
        )


if __name__ == "__main__":
    main()
