# {
#   "責務": {"state_map": "値段帯(価格の位置、他の銘柄との比較)と、急落・急騰からの経過日数ごとに、その後の1・5・20日の動きの平均を測る(方向を決めずに、状態ごとの平均の違いを見る)"},
#   "補足": [
#     "状態は過去の値だけで作る。位置=過去252日の高安の範囲の中の位置、銘柄間順位=その位置の銘柄間の順位、落差=60日高値からの下落/60日の標準偏差、反発=60日安値からの上昇/同、経過日=60日高値・安値からの日数",
#     "各状態を5つの箱(固定のしきい値)に分け、翌日の始値から保有日数後の終値までの平均bpと、日ごとの銘柄平均のHAC t値を出す。発見・確認・直近で同じ向きかを見る",
#     "使い方: python scripts/research/state_map.py --group fx|crypto"
#   ]
# }
import argparse
import json
import math

import numpy as np
import pandas as pd
from catalog_run import OUT, PERIODS, load_daily

from fx_trader.analysis.inference_overfit import benjamini_hochberg, hac_tstat


def states(o, h, lo, c) -> dict[str, pd.DataFrame]:
    lc = np.log(c)
    r = lc.diff()
    sd = r.rolling(60).std()
    hi252, lo252 = c.rolling(252).max(), c.rolling(252).min()
    lvl = (c - lo252) / (hi252 - lo252)
    hi60, lo60 = c.rolling(60).max(), c.rolling(60).min()
    dd = np.log(c / hi60) / (sd * math.sqrt(60))
    ru = np.log(c / lo60) / (sd * math.sqrt(60))

    def since(x, ext):
        # 窓内の極値からの日数
        return x.rolling(60).apply(
            lambda a: len(a) - 1 - (np.argmax(a) if ext == "max" else np.argmin(a)), raw=True
        )

    return {
        "level252": lvl,
        "level_xrank": lvl.rank(axis=1, pct=True),
        "drawdown60": dd,
        "runup60": ru,
        "days_since_high": since(c, "max"),
        "days_since_low": since(c, "min"),
    }


BINS = {
    "level252": (0.2, 0.4, 0.6, 0.8),
    "level_xrank": (0.2, 0.4, 0.6, 0.8),
    "drawdown60": (-3.0, -1.5, -0.7, -0.2),
    "runup60": (0.2, 0.7, 1.5, 3.0),
    "days_since_high": (2, 8, 20, 40),
    "days_since_low": (2, 8, 20, 40),
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", choices=("fx", "crypto"), required=True)
    a = ap.parse_args()
    o, h, lo, c, cost = load_daily(a.group)
    st = states(o, h, lo, c)
    cells = []
    for name, x in st.items():
        th = BINS[name]
        box = pd.DataFrame(np.digitize(x.to_numpy(), th), index=x.index, columns=x.columns).where(
            x.notna()
        )
        for hold in (1, 5, 20):
            fwd = np.log(c.shift(-hold) / o.shift(-1)) * 1e4  # 翌日始値→hold日後終値
            for b in range(5):
                m = box.shift(0) == b  # その日の終値で決めた状態。fwdは翌日始値から
                row = {"state": name, "bin": b, "hold": hold}
                for per, (s0, s1) in PERIODS[a.group].items():
                    f = fwd.where(m).loc[s0:s1]
                    d = f.mean(axis=1).dropna()
                    if len(d) < 60:
                        row[per] = None
                        continue
                    ht = hac_tstat(d.to_numpy(), lags=max(5, hold))
                    row[per] = {
                        "n": int(f.notna().sum().sum()),
                        "mean_bp": round(float(f.stack().mean()), 2),
                        "t": round(ht["t"], 2),
                        "p": ht["p"],
                    }
                cells.append(row)
    pv = np.array([c_["disc"]["p"] if c_["disc"] else 1.0 for c_ in cells])
    bh = benjamini_hochberg(pv, 0.05)
    for c_, rej in zip(cells, bh["reject"], strict=True):
        c_["disc_bh_reject"] = bool(rej)
    (OUT / f"state_map_{a.group}.json").write_text(
        json.dumps(
            {"n_trials": len(cells), "cells": cells}, ensure_ascii=False, indent=1, default=float
        ),
        encoding="utf-8",
    )
    ok = [x for x in cells if x["disc_bh_reject"]]
    print(a.group, "試したセル", len(cells), "BH通過", len(ok))
    for x in ok:
        sg = lambda p: (x[p]["mean_bp"], x[p]["t"]) if x[p] else None  # noqa: E731
        print(
            " ",
            x["state"],
            x["bin"],
            x["hold"],
            "disc",
            sg("disc"),
            "conf",
            sg("conf"),
            "recent",
            sg("recent"),
        )


if __name__ == "__main__":
    main()
