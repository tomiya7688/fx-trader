# {
#   "責務": {"macro_gate": "予想した翌日の値幅(外部要因あり・なし・直近の荒さだけ)の三分位で、価格だけの294の信号(保有1日)の費用後損益を分けて測る。費用は一定なので、値幅が大きい日だけ建てれば費用負けが減るかを確かめる"},
#   "補足": [
#     "予想は歩進: 日dの判断には、dより前に目的変数が確定した行だけで学習した線形(リッジ)を使う。60日ごとに学び直し。特徴は結果を見る前に固定した10本",
#     "三分位の境目は、その時点までの予想の分布(拡大窓)。局面の定義を結果で調整しない",
#     "セル=信号x三分位x予想の種類。発見でBH、確認・直近で費用後が正かつ確認でt>=2を合格とする。比較のため、全日(ゲートなし)も数える",
#     "使い方: .venv/Scripts/python.exe scripts/research/macro_gate.py --group fx。結果 results/layers/macro_gate_{group}.json"
#   ]
# }
import argparse
import json
from math import erfc, sqrt
from pathlib import Path

import numpy as np
import pandas as pd

from catalog_run import load_daily, signals
from fx_trader.analysis.inference_overfit import benjamini_hochberg, hac_tstat
from macro_factory import make_targets, own_state, price_state, transforms
from macro_map import SPLIT, load_external

OUT = Path(__file__).resolve().parents[2] / "results" / "layers"
EXT = ("VIXCLS|ru", "VIXCLS|d20", "VIXCLS|dd", "NFCI|d20", "OVXCLS|ru")
MKT = ("mkt|since_big", "mkt|vterm", "mkt|avgcorr20", "mkt|rngexp")
OWN = ("own|vterm", "own|rngexp", "own|er20")


# {
#   "責務": {"walk_pred": "拡大窓のリッジで翌日の値幅を歩進予想する(60日ごとに学び直し)"},
#   "引数": {"X": "特徴", "y": "目的変数(日dの値は日d+1の値幅)"},
#   "戻り値": {"p": "日ごとの予想"}
# }
def walk_pred(X: pd.DataFrame, y: pd.Series) -> pd.Series:
    out = pd.Series(np.nan, index=X.index)
    Xv = X.to_numpy()
    yv = y.to_numpy()
    ok = np.isfinite(Xv).all(axis=1)
    beta = None
    for i in range(len(X)):
        if i >= 500 and (beta is None or i % 60 == 0):
            tr = np.where(ok[: i - 1] & np.isfinite(yv[: i - 1]))[0]
            if len(tr) > 300:
                A = Xv[tr]
                mu, sd = A.mean(0), A.std(0) + 1e-9
                Z = np.c_[np.ones(len(tr)), (A - mu) / sd]
                R = np.eye(Z.shape[1]) * 50.0
                R[0, 0] = 0
                beta = (mu, sd, np.linalg.solve(Z.T @ Z + R, Z.T @ yv[tr]))
        if beta is not None and ok[i]:
            mu, sd, b = beta
            out.iloc[i] = b[0] + ((Xv[i] - mu) / sd) @ b[1:]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", default="fx")
    g = ap.parse_args().group
    split = {k: (pd.Timestamp(a), pd.Timestamp(b)) for k, (a, b) in SPLIT[g].items()}
    o, h, lo, c, cost = load_daily(g)
    wide, _ = load_external(c.index)
    jpy = [s for s in c.columns if s.endswith("_JPY")]
    fam = {}
    for sid in ("VIXCLS", "NFCI", "OVXCLS"):
        fam.update(transforms(wide[sid], sid))
    fam.update(price_state(c, h, lo, jpy))
    FM = pd.DataFrame(fam).replace([np.inf, -np.inf], np.nan)
    sig = signals(o, h, lo, c)
    costs = pd.Series(cost)[c.columns]
    ret = np.log(c / o) * 1e4
    preds = {
        k: pd.DataFrame(index=c.index, columns=c.columns, dtype=float)
        for k in ("ext", "own", "none")
    }
    for s in c.columns:
        y = make_targets(o[s], h[s], lo[s], c[s])["range1"]
        own = pd.DataFrame(own_state(c[s], h[s], lo[s])).replace([np.inf, -np.inf], np.nan)
        base = pd.concat([FM[list(MKT)], own[list(OWN)]], axis=1)
        full = pd.concat([FM[list(EXT)], base], axis=1)
        preds["ext"][s] = walk_pred(full, y)
        preds["own"][s] = walk_pred(base, y)
        preds["none"][s] = 0.0
    # 三分位(その時点までの予想の分布)
    terc = {}
    for k, P in preds.items():
        if k == "none":
            terc[k] = pd.DataFrame(1, index=P.index, columns=P.columns)
            continue
        q1 = P.expanding(min_periods=300).quantile(1 / 3)
        q2 = P.expanding(min_periods=300).quantile(2 / 3)
        T = pd.DataFrame(np.nan, index=P.index, columns=P.columns)
        T[P <= q1] = 0
        T[(P > q1) & (P <= q2)] = 1
        T[P > q2] = 2
        terc[k] = T
    cells = []
    for name, pos in sig.items():
        pos = pos.shift(1).where(lambda x: x != 0)
        gross = pos * ret
        net = gross - costs.to_numpy()[None, :]
        for k, T in terc.items():
            Tn = T.shift(1)  # 前日の終値で決めた区分を当日に使う
            for t in (0, 1, 2) if k != "none" else (1,):
                m = Tn == t if k != "none" else Tn.notna()
                nt = net.where(m)
                row = {"method": name, "pred": k, "tercile": t}
                for per, (a, b) in split.items():
                    day = nt.loc[a:b].mean(axis=1, skipna=True).dropna()
                    if len(day) < 100:
                        row[per] = None
                        continue
                    ht = hac_tstat(day.to_numpy(), lags=5)
                    row[per] = {"mean": float(day.mean()), "t": float(ht["t"]), "n": int(len(day))}
                cells.append(row)
    ok = [c_ for c_ in cells if c_["disc"]]
    p = np.array([erfc(abs(c_["disc"]["t"]) / sqrt(2)) for c_ in ok])
    # BHは正の側だけを見るので、符号が正のものだけを候補にする
    rej = benjamini_hochberg(p, 0.05)["reject"]
    summary = {}
    for k in ("none", "own", "ext"):
        for t in (0, 1, 2):
            sub = [
                (c_, r)
                for c_, r in zip(ok, rej, strict=True)
                if c_["pred"] == k and c_["tercile"] == t
            ]
            if not sub:
                continue
            pos_all = [
                c_
                for c_, _ in sub
                if all(c_[x] and c_[x]["mean"] > 0 for x in ("disc", "conf", "recent"))
            ]
            strict = [c_ for c_ in pos_all if c_["disc"]["t"] >= 2 and c_["conf"]["t"] >= 2]
            allneg = np.mean([c_["conf"]["mean"] for c_, _ in sub if c_["conf"]])
            summary[f"{k}_t{t}"] = {
                "cells": len(sub),
                "3期間とも費用後が正": len(pos_all),
                "さらに発見・確認でt>=2": len(strict),
                "確認期間の平均(全信号)": round(float(allneg), 3),
                "最良": sorted(
                    [
                        (c_["method"], round(c_["conf"]["mean"], 2), round(c_["conf"]["t"], 1))
                        for c_ in strict
                    ],
                    key=lambda z: -z[2],
                )[:3],
            }
            print(k, t, summary[f"{k}_t{t}"])
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"macro_gate_{g}.json").write_text(
        json.dumps({"summary": summary}, ensure_ascii=False, default=float), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
