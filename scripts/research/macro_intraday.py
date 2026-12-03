# {
#   "責務": {"macro_intraday": "1時間足の逆張り・順張りを、予想した翌日の荒さの三分位(外部要因あり・なし・ゲートなし)で分けて、実スプレッドの費用後に測る。荒さを取る取引が、荒さの予想で選べるかを確かめる"},
#   "補足": [
#     "事前の仮説(結果を見る前に固定): (1)直前の1時間が大きく動いた後は戻る(逆張り)。荒い日ほど過剰反応で効く。(2)荒い日は動きが続く(順張り)。仮説は互いに逆なので、どちらが三分位のどこで効くかをすべて数える",
#     "セル=方向{逆張り,順張り}x閾値k{1.5,2.0}x三分位{低,中,高}x予想{ext,own,none}。none は三分位の区別なし。発見期間でBH(q=0.05)、確認でも同符号かつt>=2を合格とする",
#     "建てるのは、足の開始が01〜18時(UTC)の足だけ(19時までに決済、ロールオーバーを避ける)。直前の足の終値で判断し次の足を保有。費用は1回ごとに銘柄の一定スプレッド(往復)",
#     "日の損益は、その日の全銘柄・全取引の費用後損益の合計を銘柄数で割った値(bp)。HAC t(ラグ5)",
#     "使い方: .venv/Scripts/python.exe scripts/research/macro_intraday.py --group fx。結果 results/layers/macro_intraday_fx.json"
#   ]
# }
import argparse
import json
from math import erfc, sqrt
from pathlib import Path

import numpy as np
import pandas as pd

from catalog_run import CACHE, FX, HOLDOUT, load_daily
from fx_trader.analysis.inference_overfit import benjamini_hochberg, hac_tstat
from macro_factory import make_targets, own_state, price_state, transforms
from macro_gate import EXT, MKT, OWN, walk_pred
from macro_map import SPLIT, load_external
from macro_size import FLAT

OUT = Path(__file__).resolve().parents[2] / "results" / "layers"


# {
#   "責務": {"hourly": "銘柄1本の1時間足(中値)の始値・終値を返す"},
#   "引数": {"s": "銘柄名"},
#   "戻り値": {"d": "始値o・終値cの表(HOLDOUT前まで)"}
# }
def hourly(s: str) -> pd.DataFrame:
    b, a = np.load(CACHE / f"fxcm_{s}_bid_1h.npz"), np.load(CACHE / f"fxcm_{s}_ask_1h.npz")
    db = pd.DataFrame({k: b[k] for k in "oc"}, index=pd.to_datetime(b["t"], unit="ms"))
    da = pd.DataFrame({k: a[k] for k in "oc"}, index=pd.to_datetime(a["t"], unit="ms"))
    both = db.index.intersection(da.index)
    d = (db.loc[both] + da.loc[both]) / 2
    return d[d.index < HOLDOUT]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", default="fx")
    g = ap.parse_args().group
    split = {k: (pd.Timestamp(a), pd.Timestamp(b)) for k, (a, b) in SPLIT[g].items()}
    o, h, lo, c, _ = load_daily(g, 19)
    wide, _ = load_external(c.index)
    jpy = [s for s in c.columns if s.endswith("_JPY")]
    fam = {}
    for sid in ("VIXCLS", "NFCI", "OVXCLS"):
        fam.update(transforms(wide[sid], sid))
    fam.update(price_state(c, h, lo, jpy))
    FM = pd.DataFrame(fam).replace([np.inf, -np.inf], np.nan)
    terc = {}
    for kind in ("ext", "own"):
        P = pd.DataFrame(index=c.index, columns=c.columns, dtype=float)
        for s in c.columns:
            y = make_targets(o[s], h[s], lo[s], c[s])["range1"]
            own = pd.DataFrame(own_state(c[s], h[s], lo[s])).replace([np.inf, -np.inf], np.nan)
            base = pd.concat([FM[list(MKT)], own[list(OWN)]], axis=1)
            X = base if kind == "own" else pd.concat([FM[list(EXT)], base], axis=1)
            P[s] = walk_pred(X, y)
        q1 = P.expanding(min_periods=300).quantile(1 / 3)
        q2 = P.expanding(min_periods=300).quantile(2 / 3)
        T = pd.DataFrame(np.nan, index=P.index, columns=P.columns)
        T[P <= q1] = 0
        T[(P > q1) & (P <= q2)] = 1
        T[P > q2] = 2
        terc[kind] = T.shift(1)  # 前日の終値で決めた区分を当日に使う
    # 1時間足の取引(銘柄ごと): 損益(bp)の系列を、方向x閾値で作る
    trades = {}
    for s in FX:
        d = hourly(s)
        r = np.log(d["c"] / d["o"]) * 1e4
        sd = r.rolling(240, min_periods=120).std().shift(1)
        z = r / sd
        nxt = r.shift(-1)  # 次の足の収益
        nxt_hour = pd.Series(d.index.hour, index=d.index).shift(-1)
        ok = (
            (nxt_hour >= 1)
            & (nxt_hour <= 18)
            & (d.index.to_series().diff().shift(-1) == pd.Timedelta(hours=1))
        )
        for k in (1.5, 2.0):
            big = (z.abs() > k) & ok
            for name, sgn in (("fade", -1), ("follow", 1)):
                pnl = (sgn * np.sign(r) * nxt - FLAT[s]).where(big)
                trades[(s, name, k)] = pnl
    cells = []
    for name in ("fade", "follow"):
        for k in (1.5, 2.0):
            for pk in ("none", "own", "ext"):
                for t in (1,) if pk == "none" else (0, 1, 2):
                    cols = []
                    for s in FX:
                        pnl = trades[(s, name, k)]
                        day = pnl.index.floor("D")
                        if pk == "none":
                            m = pd.Series(True, index=pnl.index)
                        else:
                            tt = terc[pk][s].reindex(day).to_numpy()
                            m = pd.Series(tt == t, index=pnl.index)
                        cols.append(pnl.where(m).groupby(day).sum(min_count=1))
                    daily = pd.concat(cols, axis=1).sum(axis=1, min_count=1) / len(FX)
                    cnt = sum(trades[(s, name, k)].notna().sum() for s in FX)
                    row = {"dir": name, "k": k, "pred": pk, "tercile": t, "trades": int(cnt)}
                    for per, (a, b) in split.items():
                        x = daily.loc[a:b].dropna()
                        # 取引の無い日は0。同じ日数の物差しで測る
                        full = (
                            daily.loc[a:b]
                            .reindex(pd.date_range(a, b, freq="D", inclusive="left"))
                            .fillna(0.0)
                        )
                        full = full[full.index.day_of_week < 5]
                        if len(x) < 100:
                            row[per] = None
                            continue
                        ht = hac_tstat(full.to_numpy(), lags=5)
                        row[per] = {
                            "mean": float(full.mean()),
                            "t": float(ht["t"]),
                            "n": int(len(x)),
                        }
                    cells.append(row)
    ok_c = [c_ for c_ in cells if c_["disc"]]
    p = np.array([erfc(abs(c_["disc"]["t"]) / sqrt(2)) for c_ in ok_c])
    rej = benjamini_hochberg(p, 0.05)["reject"]
    for c_, r_ in zip(ok_c, rej, strict=True):
        c_["bh"] = bool(r_)
    for c_ in sorted(ok_c, key=lambda z: -(z["disc"]["t"])):
        pr = [c_[x] for x in ("disc", "conf", "recent")]
        print(
            c_["dir"],
            c_["k"],
            c_["pred"],
            c_["tercile"],
            c_["trades"],
            " ".join(f"{q['mean']:+.2f}/{q['t']:+.1f}" if q else "NA" for q in pr),
            "BH" if c_["bh"] else "",
        )
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"macro_intraday_{g}.json").write_text(
        json.dumps({"cells": cells}, ensure_ascii=False, default=float), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
