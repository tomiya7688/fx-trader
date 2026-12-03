# {
#   "責務": {"macro_rules_gate": "暗号資産の3規則(bounce60・spike60・crowd240)の取引を、予想した翌日の荒さ(自分と市場の荒さの状態だけ)の三分位で分け、費用後損益が荒さで変わるかを測る"},
#   "補足": [
#     "事前の仮説(結果を見る前に固定): 3規則は大きな動きの後の反発・続伸なので、荒い日ほど1回あたりの優位が大きい(高区分で平均が高い)。逆なら、荒い日は見送る。低区分が負なら見送る価値がある",
#     "予想は macro_gate.walk_pred(自分の荒さ+市場全体の荒さの状態、拡大窓、60日ごとに学び直し)。区分は拡大窓の三分位で、前日までの値を当日の取引に使う",
#     "取引は results/discovery/disc3_trades_all.csv(netは費用後bp)。2026-08-29以降は使わない。セル=規則x遅れx三分位=18。発見でBH(q=0.1)。日ごとに平均してHAC t",
#     "使い方: .venv/Scripts/python.exe scripts/research/macro_rules_gate.py。結果 results/layers/macro_rules_gate.json"
#   ]
# }
import json
from math import erfc, sqrt
from pathlib import Path

import numpy as np
import pandas as pd

from catalog_run import load_daily
from fx_trader.analysis.inference_overfit import benjamini_hochberg, hac_tstat
from macro_factory import make_targets, own_state, price_state
from macro_gate import MKT, OWN, walk_pred
from macro_map import SPLIT

ROOT = Path(__file__).resolve().parents[2]
SYMS = ("BTC", "ETH", "XRP", "SOL")


def main() -> None:
    split = {k: (pd.Timestamp(a), pd.Timestamp(b)) for k, (a, b) in SPLIT["crypto"].items()}
    o, h, lo, c, _ = load_daily("crypto")
    fam = price_state(c, h, lo, list(c.columns))
    FM = pd.DataFrame(fam).replace([np.inf, -np.inf], np.nan)
    T = {}
    for s in SYMS:
        col = f"{s}_JPY"
        y = make_targets(o[col], h[col], lo[col], c[col])["range1"]
        own = pd.DataFrame(own_state(c[col], h[col], lo[col])).replace([np.inf, -np.inf], np.nan)
        X = pd.concat([FM[list(MKT)], own[list(OWN)]], axis=1)
        P = walk_pred(X, y)
        q1 = P.expanding(min_periods=300).quantile(1 / 3)
        q2 = P.expanding(min_periods=300).quantile(2 / 3)
        t = pd.Series(np.nan, index=P.index)
        t[P <= q1] = 0
        t[(P > q1) & (P <= q2)] = 1
        t[P > q2] = 2
        T[s] = t.shift(1)
    d = pd.read_csv(ROOT / "results" / "discovery" / "disc3_trades_all.csv")
    d["t"] = pd.to_datetime(d["ts"], unit="ms")
    d = d[d["t"] < pd.Timestamp("2026-08-29")].copy()
    d["date"] = d["t"].dt.floor("D")
    d["terc"] = [T[s].get(dt, np.nan) for s, dt in zip(d["sym"], d["date"], strict=True)]
    d["delay"] = d["delay"].str.extract(r"(\d+)")[0].astype(int)
    cells = []
    for (rule, delay), g in d.groupby(["rule", "delay"]):
        for t in (0, 1, 2, None):
            sub = g if t is None else g[g["terc"] == t]
            row = {"rule": rule, "delay": int(delay), "terc": t if t is not None else "all"}
            for per, (a, b) in split.items():
                s = sub[(sub["date"] >= a) & (sub["date"] < b)]
                day = s.groupby("date")["net"].mean()
                if len(day) < 40:
                    row[per] = None
                    continue
                row[per] = {
                    "mean": float(s["net"].mean()),
                    "t": float(hac_tstat(day.to_numpy(), lags=3)["t"]),
                    "n": int(len(s)),
                }
            cells.append(row)
    pool = [r for r in cells if r["terc"] != "all" and r["disc"]]
    p = np.array([erfc(abs(r["disc"]["t"]) / sqrt(2)) for r in pool])
    rej = benjamini_hochberg(p, 0.1)["reject"]
    for r, k in zip(pool, rej, strict=True):
        r["bh"] = bool(k)
    for r in cells:
        f = lambda q: f"{q['mean']:+.1f}/{q['t']:+.1f}/{q['n']}" if q else "NA"  # noqa: E731
        print(
            r["rule"],
            r["delay"],
            r["terc"],
            f(r["disc"]),
            f(r["conf"]),
            f(r["recent"]),
            "BH" if r.get("bh") else "",
        )

    # 高区分と、それ以外の差(確認+直近、日ごとの平均の差のHAC t)。日ごとに「高の平均-その他の平均」を取る
    diffs = {}
    for (rule, delay), g in d.groupby(["rule", "delay"]):
        g = g[(g["date"] >= split["conf"][0]) & g["terc"].notna()]
        hi = g[g["terc"] == 2].groupby("date")["net"].mean()
        ot = g[g["terc"] != 2].groupby("date")["net"].mean()
        j = pd.concat([hi, ot], axis=1, keys=["hi", "ot"]).dropna()
        x = (j["hi"] - j["ot"]).to_numpy()
        diffs[f"{rule}|{delay}"] = {
            "days": int(len(x)),
            "diff": float(x.mean()),
            "t": float(hac_tstat(x, lags=3)["t"]),
        }
        print("高-その他", rule, delay, diffs[f"{rule}|{delay}"])
    out = ROOT / "results" / "layers" / "macro_rules_gate.json"
    out.write_text(
        json.dumps({"cells": cells, "diffs": diffs}, ensure_ascii=False, default=float),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
