# {
#   "責務": {"prereg_relation_b": "事前登録した規則B(VIXが低い局面で米2年金利の5日変化が正→暗号資産を売り、5日保有)を、固定した条件で評価する。過去の再現と前向きの期間を分けて出す"},
#   "補足": [
#     "規則は docs/features/prereg-relations.md に固定。公表は1日遅れ(日dの判断には日d-1までの値)。VIX低=過去252営業日の下位3分の1。建てるのは判断の翌日の始値、5日目の終値で決済。銘柄はBTC/ETH。費用は往復4bpと8bp",
#     "重なる保有は、毎日の新規を1/5の大きさで重ねた日損益で評価する",
#     "使い方: python scripts/research/prereg_relation_b.py --start 2026-12-04"
#   ]
# }
import argparse
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

from fx_trader.analysis.inference_overfit import hac_tstat

ROOT = Path(__file__).resolve().parents[2]
CACHE = Path("E:/program_files/soft/claude/tmp/fx_cache")
HOLDOUT = pd.Timestamp("2026-08-29")
HOLD = 5


def fred(con: sqlite3.Connection, sid: str) -> pd.Series:
    rows = con.execute(
        "select date, value from series where source='fred' and series_id=? order by date", (sid,)
    ).fetchall()
    s = pd.Series({pd.Timestamp(d): v for d, v in rows}, dtype=float)
    return s.dropna()


def daily(sym: str) -> tuple[pd.Series, pd.Series]:
    z = np.load(CACHE / f"gmo_crypto_{sym}_trade_1h.npz")
    d = pd.DataFrame({"o": z["o"], "c": z["c"]}, index=pd.to_datetime(z["t"], unit="ms"))
    g = d.groupby(d.index.floor("D"))
    return g["o"].first(), g["c"].last()


def evaluate(start: pd.Timestamp, end: pd.Timestamp, past_only: bool) -> list[dict]:
    con = sqlite3.connect(
        f"file:{(ROOT / 'data' / 'external.sqlite3').as_posix()}?mode=ro", uri=True
    )
    vix, y2 = fred(con, "VIXCLS"), fred(con, "DGS2")
    days = pd.date_range("2021-04-01", pd.Timestamp("2026-12-31"), freq="D")
    v = vix.reindex(days).ffill().shift(1)  # 1日遅れで公表
    y = y2.reindex(days).ffill().shift(1)
    low = v < v.rolling(252, min_periods=120).quantile(1 / 3)
    rise = (y - y.shift(5)) > 0
    sig = (low & rise).astype(float) * -1.0  # 売り
    out = []
    for sym in ("BTC_JPY", "ETH_JPY"):
        o, c = daily(sym)
        full = pd.date_range("2021-04-01", c.index.max(), freq="D")
        o, c = o.reindex(full), c.reindex(full)
        # 建てる日=判断の翌日。判断日dのsigをd+1の始値から使うので、1日ずらす
        gross = np.log(c.shift(-HOLD) / o.shift(-1)) * 1e4 * sig.reindex(full)
        g = gross.dropna()
        g = g[g.index < HOLDOUT] if past_only else g
        g = g[(g.index + pd.Timedelta(days=1) >= start) & (g.index + pd.Timedelta(days=1) < end)]
        g = g[sig.reindex(g.index) != 0]
        if len(g) < 10:
            out.append({"symbol": sym, "n": int(len(g))})
            continue
        row = {
            "symbol": sym,
            "n": int(len(g)),
            "hit": round(float((g > 0).mean()), 4),
            "gross_bp": round(float(g.mean()), 1),
        }
        for cost in (4.0, 8.0):
            x = g - cost
            ht = hac_tstat(x.to_numpy(), lags=HOLD)
            row[f"net_bp_cost{int(cost)}"] = round(float(x.mean()), 1)
            row[f"t_cost{int(cost)}"] = round(float(ht["t"]), 2)
        out.append(row)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2026-12-04")
    ap.add_argument("--end", default="2100-01-01")
    a = ap.parse_args()
    print("過去の再現(2021-04〜2026-08-28、全期間):")
    for r in evaluate(pd.Timestamp("2021-04-01"), HOLDOUT, True):
        print(" ", r)
    for nm, (s, e) in {
        "前半(〜2023-06)": ("2021-04-01", "2023-07-01"),
        "後半(2023-07〜)": ("2023-07-01", "2026-08-29"),
    }.items():
        print(nm)
        for r in evaluate(pd.Timestamp(s), pd.Timestamp(e), True):
            print(" ", r)
    print(f"前向き({a.start}〜):")
    for r in evaluate(pd.Timestamp(a.start), pd.Timestamp(a.end), False):
        print(" ", r)


if __name__ == "__main__":
    main()
