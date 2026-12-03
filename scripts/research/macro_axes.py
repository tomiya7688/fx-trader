# {
#   "責務": {"macro_axes": "外部要因が、向き以外にも効くかを多軸で測る。軸=翌日・翌5日の向き、荒さ(|収益|)、日中の値幅、大きな動きの確率、5日の荒さの変化、為替の連動(平均の相関)。変換=5日・20日変化と水準のz、極端な上下10%のときだけの効果"},
#   "補足": [
#     "向きだけで『関連なし』と言わない(利用者の指摘)。軸ごとに測り、軸ごとに多重検定(BH)をかける",
#     "特徴は1日遅らせ済み(macro_map.load_external)。目的変数は日dの判断→翌日以降。期間はmacro_mapと同じ分割、2026-08-29以降は使わない",
#     "各セル: 発見・確認・直近のHAC t。発見でBHを通り、確認で同じ向きかつ|t|>=2なら複製。試したセルをすべて数える",
#     "使い方: .venv/Scripts/python.exe scripts/research/macro_axes.py --group fx|crypto。結果 results/layers/macro_axes_{group}.json"
#   ]
# }
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from catalog_run import load_daily
from fx_trader.analysis.inference_overfit import benjamini_hochberg, hac_tstat
from macro_map import SPLIT, load_external, zscore_change

OUT = Path(__file__).resolve().parents[2] / "results" / "layers"


# {
#   "責務": {"targets": "銘柄1本の、軸ごとの目的変数(日dの判断から先)を作る"},
#   "引数": {"o": "始値", "h": "高値", "lo": "安値", "c": "終値"},
#   "戻り値": {"T": "軸名→(系列, 保有日数)"}
# }
def targets(o, h, lo, c) -> dict:
    r = np.log(c / c.shift(1))
    sd = r.rolling(60, min_periods=30).std().shift(1)
    rng = np.log(h / lo)
    rng_m = rng.rolling(60, min_periods=30).mean().shift(1)
    fwd1 = np.log(c.shift(-1) / c) / sd.shift(-1)
    fwd5 = np.log(c.shift(-5) / c) / (sd.shift(-1) * np.sqrt(5))
    absr = np.log((r.shift(-1).abs() + 1e-9) / sd.shift(-1))
    rngx = np.log(rng.shift(-1) / rng_m.shift(-1))
    tail = (r.shift(-1).abs() > 2 * sd.shift(-1)).astype(float).where(sd.shift(-1).notna())
    rv5 = r.pow(2).rolling(5).sum().shift(-5)
    rv20 = r.pow(2).rolling(20).sum().shift(1)
    dvol = np.log((rv5 / 5 + 1e-12) / (rv20 / 20 + 1e-12))
    return {
        "dir1": (fwd1, 1),
        "dir5": (fwd5, 5),
        "abs1": (absr, 1),
        "range1": (rngx, 1),
        "tail1": (tail, 1),
        "dvol5": (dvol, 5),
    }


# {
#   "責務": {"cell": "特徴xと目的yの、期間ごとのHAC tと極端な上下10%のときの差を返す"},
#   "引数": {"x": "特徴", "y": "目的", "lag": "重なる日数", "split": "期間の辞書"},
#   "戻り値": {"row": "期間ごとの(t, n)と、極端局面の差のt"}
# }
def cell(x: pd.Series, y: pd.Series, lag: int, split: dict) -> dict:
    d = pd.concat([x, y], axis=1, keys=["x", "y"]).dropna()
    out = {}
    for name, (a, b) in split.items():
        s = d[(d.index >= a) & (d.index < b)]
        if len(s) < 150 or s["x"].std() == 0 or s["y"].std() == 0:
            out[name] = None
            continue
        zx = (s["x"] - s["x"].mean()) / s["x"].std()
        zy = (s["y"] - s["y"].mean()) / s["y"].std()
        lin = hac_tstat((zx * zy).to_numpy(), lags=lag)["t"]
        # 極端: 特徴が上下10%の日の目的の平均 - 中央80%の平均
        q_lo, q_hi = s["x"].quantile([0.1, 0.9])
        ex = s["y"].where((s["x"] <= q_lo) | (s["x"] >= q_hi))
        mid = s["y"].where((s["x"] > q_lo) & (s["x"] < q_hi))
        dd = ex.dropna().mean() - mid.dropna().mean() if ex.notna().sum() > 30 else np.nan
        out[name] = {
            "t": round(float(lin), 2),
            "n": int(len(s)),
            "ext_diff_sd": round(float(dd / s["y"].std()), 3) if np.isfinite(dd) else None,
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", default="fx")
    g = ap.parse_args().group
    split = {k: (pd.Timestamp(a), pd.Timestamp(b)) for k, (a, b) in SPLIT[g].items()}
    o, h, lo, c, _ = load_daily(g)
    wide, _cot = load_external(c.index)
    feats = {}
    for sid in wide.columns:
        v = wide[sid]
        if v.notna().sum() < 1000:
            continue
        feats[f"{sid}|d5"] = zscore_change(v, 5)
        feats[f"{sid}|d20"] = zscore_change(v, 20)
        feats[f"{sid}|lvl"] = (v - v.rolling(252, min_periods=120).mean()) / v.rolling(
            252, min_periods=120
        ).std()
    rows = []
    for s in c.columns:
        tg = targets(o[s], h[s], lo[s], c[s])
        for ax, (y, lag) in tg.items():
            for fn, x in feats.items():
                rows.append({"sym": s, "axis": ax, "feat": fn, **cell(x, y, lag, split)})
    # 市場全体の連動(平均の相関)の変化: 銘柄をまたぐ1本の目的
    ret = np.log(c / c.shift(1))
    cm = ret.rolling(20).corr(ret.mean(axis=1)).mean(axis=1)
    cmx = ret.rolling(5).corr(ret.mean(axis=1)).mean(axis=1).shift(-5) - cm
    for fn, x in feats.items():
        rows.append({"sym": "ALL", "axis": "corr5", "feat": fn, **cell(x, cmx, 5, split)})
    # 軸ごとにBH(発見のp)
    from math import erfc, sqrt

    res = {}
    for ax in sorted({r["axis"] for r in rows}):
        sub = [r for r in rows if r["axis"] == ax and r.get("disc")]
        p = [erfc(abs(r["disc"]["t"]) / sqrt(2)) for r in sub]
        keep = benjamini_hochberg(p, q=0.1)["reject"] if sub else []
        rep = tot = 0
        top = []
        for r, k in zip(sub, keep, strict=False):
            if not k:
                continue
            tot += 1
            cf, rc = r.get("conf"), r.get("recent")
            ok = cf and np.sign(cf["t"]) == np.sign(r["disc"]["t"]) and abs(cf["t"]) >= 2
            rep += int(bool(ok))
            top.append(
                (r["sym"], r["feat"], r["disc"]["t"], cf and cf["t"], rc and rc["t"], bool(ok))
            )
        top.sort(key=lambda z: -abs(z[2]))
        res[ax] = {
            "cells": len(sub),
            "bh_pass": tot,
            "replicated": rep,
            "chance_cells_t2": round(len(sub) * 0.0455, 1),
            "top": top[:8],
        }
        print(
            ax,
            res[ax]["cells"],
            "BH通過",
            tot,
            "複製",
            rep,
            "偶然の目安",
            res[ax]["chance_cells_t2"],
        )
        for t in top[:4]:
            print("   ", t)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"macro_axes_{g}.json").write_text(
        json.dumps({"summary": res, "cells": rows}, ensure_ascii=False), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
