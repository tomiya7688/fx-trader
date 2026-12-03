# {
#   "責務": {"wf_select": "実運用と同じ形で測る。毎月初に、その時点までの全データ(決済済みの損益だけ)で、手法×局面×保有の約7,900通りから成績の良い組を選び、翌月だけそれで建てる。ずっと拡大していく窓で、前半の結果を後半の判断に使う"},
#   "補足": [
#     "選び方: 決済済みの日損益の平均が正で、t値(重なる保有は有効な件数=件数/保有)がしきい値以上の組から、t値の大きい順にk個。しきい値は2・3・4の3通りを試す(試した数に入れる)",
#     "比較の基準: 全部の組の平均、ランダムにk個選んだ平均(200回)。選んだ組の日損益は、毎日の新規を1/保有の大きさで重ねた費用後bpで、建てた日に計上する",
#     "使い方: python scripts/research/wf_select.py --group fx|crypto"
#   ]
# }
import argparse
import json

import numpy as np
import pandas as pd
from catalog_regime import regimes
from catalog_run import OUT, load_daily, signals

from fx_trader.analysis.inference_overfit import hac_tstat

START_MONTHS_MIN = 12  # 最初の判断までに必要な履歴(月)


def cell_matrix(group: str):
    o, h, lo, c, cost = load_daily(group)
    sig = signals(o, h, lo, c)
    rg = {k: v.shift(1) for k, v in regimes(c).items()}
    costs = pd.Series(cost)[c.columns].to_numpy()[None, :]
    names, holds, rows = [], [], []
    for hold in (1, 5, 20):
        ret = np.log(c.shift(-(hold - 1)) / o) * 1e4
        for nm, pos in sig.items():
            pos = pos.shift(1)
            pos = pos.where(pos != 0)
            for rn, m in rg.items():
                net = pos.where(m) * ret - costs
                rows.append((net.mean(axis=1) / hold).to_numpy(dtype=np.float32))
                names.append(f"{nm}|{rn}|h{hold}")
                holds.append(hold)
    return c.index, np.array(rows), np.array(holds), names


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", choices=("fx", "crypto"), required=True)
    ap.add_argument("--k", type=int, default=10)
    a = ap.parse_args()
    idx, X, holds, names = cell_matrix(a.group)
    n_cell, T = X.shape
    valid = ~np.isnan(X)
    Z = np.where(valid, X, 0.0).astype(np.float64)
    cs, cc, cq = np.cumsum(Z, 1), np.cumsum(valid, 1), np.cumsum(Z**2, 1)
    months = pd.Series(idx.to_period("M")).drop_duplicates()
    month_start = {m: int(np.searchsorted(idx, m.to_timestamp())) for m in months}
    rng = np.random.default_rng(0)
    res = {}
    first = idx[0] + pd.DateOffset(months=START_MONTHS_MIN)
    for thr in (2.0, 3.0, 4.0):
        day_sel, day_rand, day_all = np.full(T, np.nan), np.full(T, np.nan), np.full(T, np.nan)
        picked = 0
        ml = list(months)
        for i, m in enumerate(ml):
            s = month_start[m]
            e = month_start[ml[i + 1]] if i + 1 < len(ml) else T
            if idx[s] < first:
                continue
            # 各組の、決済が済んだ日(sから保有日を引いた日)までの統計
            last = s - 1 - holds
            ok = last >= 0
            li = np.where(ok, last, 0)
            n = cc[np.arange(n_cell), li]
            mean = np.where(n > 0, cs[np.arange(n_cell), li] / np.maximum(n, 1), 0.0)
            var = np.where(n > 1, cq[np.arange(n_cell), li] / np.maximum(n, 1) - mean**2, np.nan)
            neff = n / holds
            t = mean / (np.sqrt(var / np.maximum(neff, 1)) + 1e-12)
            cand = ok & (neff >= 30) & (mean > 0) & (t >= thr)
            sel = np.flatnonzero(cand)
            if len(sel) == 0:
                continue
            sel = sel[np.argsort(-t[sel])][: a.k]
            picked += 1
            day_sel[s:e] = np.nanmean(np.where(valid[sel, s:e], X[sel, s:e], np.nan), axis=0)
            rand = []
            for _ in range(200):
                r = rng.choice(n_cell, size=len(sel), replace=False)
                rand.append(np.nanmean(np.where(valid[r, s:e], X[r, s:e], np.nan), axis=0))
            day_rand[s:e] = np.nanmean(rand, axis=0)
            day_all[s:e] = np.nanmean(np.where(valid[:, s:e], X[:, s:e], np.nan), axis=0)
        ser = pd.Series(day_sel, index=idx)
        base = pd.Series(day_rand, index=idx)
        allc = pd.Series(day_all, index=idx)
        out = {"picked_months": picked}
        for nm, s in (("selected", ser), ("random_k", base), ("all_cells", allc)):
            x = s.dropna()
            if len(x) < 30:
                out[nm] = None
                continue
            ht = hac_tstat(x.to_numpy(), lags=20)
            out[nm] = {
                "days": int(len(x)),
                "mean_bp_per_day": round(float(x.mean()), 3),
                "t": round(ht["t"], 2),
                "day_win": round(float((x > 0).mean()), 4),
            }
        # 年別(選んだ組)
        y = ser.dropna()
        out["by_year"] = {
            str(k): round(float(v), 2) for k, v in y.groupby(y.index.year).mean().items()
        }
        res[str(thr)] = out
        print(a.group, "t>=", thr, json.dumps(out, ensure_ascii=False))
    (OUT / f"wf_select_{a.group}.json").write_text(
        json.dumps({"n_cells": n_cell, "k": a.k, "res": res}, ensure_ascii=False, indent=1),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
