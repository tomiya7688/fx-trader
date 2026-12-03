# {
#   "責務": {"catalog_regime": "手法目録の価格だけの手法(294通り)を、局面(ボラの高低、トレンドの強さ、全体の荒れ)ごとに分けて測る。発見期間で強い局面を選び、確認・直近で複製するかを見る(手法×局面の表)"},
#   "補足": [
#     "局面は過去の値だけで作る。ボラ=20日の標準偏差の過去500日の中の順位(3分割)、トレンド=60日の動き/標準偏差(しきい値1・2)、全体の荒れ=銘柄平均のボラの過去順位(3分割)",
#     "試したセル数(手法294×局面9)をすべて数え、発見期間でBenjamini-Hochberg補正をする。局面で絞った後の確認・直近の複製を見る",
#     "使い方: python scripts/research/catalog_regime.py --group fx|crypto"
#   ]
# }
import argparse
import json
import math

import numpy as np
import pandas as pd
from catalog_run import OUT, PERIODS, load_daily, signals, stats4

from fx_trader.analysis.inference_overfit import benjamini_hochberg


def regimes(c: pd.DataFrame) -> dict[str, pd.DataFrame]:
    lc = np.log(c)
    r = lc.diff()
    v20 = r.rolling(20).std()
    vr = v20.rolling(500, min_periods=250).rank(pct=True)
    tr = (lc - lc.shift(60)).abs() / (r.rolling(60).std() * math.sqrt(60))
    mv = v20.mean(axis=1)
    mrank = mv.rolling(500, min_periods=250).rank(pct=True)
    mk = pd.DataFrame(
        np.repeat(mrank.to_numpy()[:, None], c.shape[1], axis=1), index=c.index, columns=c.columns
    )
    out = {}
    for nm, x, th in (
        ("vol", vr, (1 / 3, 2 / 3)),
        ("trend", tr, (1.0, 2.0)),
        ("mkt", mk, (1 / 3, 2 / 3)),
    ):
        for k, lab in enumerate(("lo", "mid", "hi")):
            lo_t = -np.inf if k == 0 else th[k - 1]
            hi_t = np.inf if k == 2 else th[k]
            out[f"{nm}_{lab}"] = ((x >= lo_t) & (x < hi_t)) if k < 2 else (x >= lo_t)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", choices=("fx", "crypto"), required=True)
    a = ap.parse_args()
    o, h, lo, c, cost = load_daily(a.group)
    sig = signals(o, h, lo, c)
    rg = {k: v.shift(1) for k, v in regimes(c).items()}  # 前日の終値までの局面で、当日に建てる
    costs = pd.Series(cost)[c.columns].to_numpy()[None, :]
    cells = []
    for hold in (1, 5, 20):
        ret = np.log(c.shift(-(hold - 1)) / o) * 1e4
        for name, pos in sig.items():
            pos = pos.shift(1)
            pos = pos.where(pos != 0)
            for rn, m in rg.items():
                p = pos.where(m)
                gross = p * ret
                net = gross - costs
                row = {"method": name, "hold": hold, "regime": rn}
                for per, (s0, s1) in PERIODS[a.group].items():
                    row[per] = stats4(
                        gross.loc[s0:s1].dropna(how="all"), net.loc[s0:s1].dropna(how="all"), hold
                    )
                cells.append(row)
    pv = np.array([x["disc"]["p"] if x["disc"] else 1.0 for x in cells])
    bh = benjamini_hochberg(pv, 0.05)
    for x, rej in zip(cells, bh["reject"], strict=True):
        x["disc_bh_reject"] = bool(rej)
    (OUT / f"catalog_regime_{a.group}.json").write_text(
        json.dumps({"n_trials": len(cells), "cells": cells}, ensure_ascii=False, default=float),
        encoding="utf-8",
    )
    ok = [x for x in cells if x["disc"] and x["disc"]["L2_net_bp"] > 0 and x["disc"]["t"] >= 2]
    rep = [x for x in ok if x["conf"] and x["conf"]["L2_net_bp"] > 0]
    both = [x for x in rep if x["recent"] and x["recent"]["L2_net_bp"] > 0]
    print(
        a.group,
        "セル",
        len(cells),
        "発見で正かつt>=2",
        len(ok),
        "確認も正",
        len(rep),
        "直近も正",
        len(both),
        "BH通過",
        sum(x["disc_bh_reject"] for x in cells),
    )
    for x in both[:10]:
        print(
            " ",
            x["method"],
            x["hold"],
            x["regime"],
            x["disc"]["L2_net_bp"],
            x["conf"]["L2_net_bp"],
            x["recent"]["L2_net_bp"],
            x["disc_bh_reject"],
        )


if __name__ == "__main__":
    main()
