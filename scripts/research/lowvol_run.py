# 低ボラの日に絞った日足の規則(docs/features/lowvol-methods.md の固定の仮説)を測り、results/lowvol/ に書く
# 使い方: PYTHONPATH=src python scripts/research/lowvol_run.py
# データ: data/yahoo_aux.sqlite3 の日足(読み取りのみ)、results/streams/ll25_lev_sp0.csv.gz(相関用)
import itertools
import json
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

from fx_trader.analysis.inference_overfit import benjamini_hochberg, hac_tstat, whites_reality_check
from fx_trader.analysis.lowvol import GATES, RULES, build_frame, rule_pnl
from fx_trader.flows.capital import yen_summary

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "lowvol"
SYMBOLS = ["^GSPC", "^IXIC", "^N225", "GC=F", "CL=F", "SPY", "QQQ", "IWM"]
LAST = pd.Timestamp("2026-11-27")


# {
#   "責務": {"load_daily": "Yahoo日足を銘柄ごとに読む(読み取り専用)"},
#   "引数": {"sym": "銘柄"},
#   "戻り値": {"df": "列 date,o,h,l,c"}
# }
def load_daily(sym: str) -> pd.DataFrame:
    con = sqlite3.connect(f"file:{ROOT / 'data' / 'yahoo_aux.sqlite3'}?mode=ro", uri=True)
    df = pd.read_sql(
        "select start_ms, cast(open as real) o, cast(high as real) h, cast(low as real) l, cast(close as real) c from bars where source='yahoo_1d' and symbol=? order by start_ms",
        con,
        params=(sym,),
    )
    df["date"] = pd.to_datetime(df["start_ms"], unit="ms").dt.normalize()
    return df[["date", "o", "h", "l", "c"]]


# {
#   "責務": {"metrics": "1本の損益の列(稼働日だけ)の指標を出す"},
#   "引数": {"x": "稼働日の費用後bp(日付の添字)", "n_all": "全営業日数"},
#   "戻り値": {"m": "指標の辞書"}
# }
def metrics(x: pd.Series, n_all: int) -> dict:
    x = x.dropna()
    if len(x) < 20:
        return {"n": int(len(x))}
    sd = x.std(ddof=1)
    h = hac_tstat(x.to_numpy())
    out = {
        "n": int(len(x)),
        "active_frac": len(x) / n_all,
        "mean_bp": float(x.mean()),
        "sharpe_active": float(x.mean() / sd) if sd > 0 else 0.0,
        "sharpe_all": float(
            x.sum() / n_all / np.sqrt(((x**2).sum() / n_all) - (x.sum() / n_all) ** 2)
        ),
        "win": float((x > 0).mean()),
        "t": h["t"],
        "p": h["p"],
        "worst_bp": float(x.min()),
    }
    for w in (90, 180, 365):
        y = x[x.index > LAST - pd.Timedelta(days=w)]
        out[f"mean_{w}"] = float(y.mean()) if len(y) else None
        out[f"n_{w}"] = int(len(y))
        out[f"sh_{w}"] = (
            float(y.mean() / y.std(ddof=1)) if len(y) > 5 and y.std(ddof=1) > 0 else None
        )
    yr = x.groupby(x.index.year).mean()
    out["pos_year_frac"] = float((yr > 0).mean())
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    frames = {s: build_frame(load_daily(s)) for s in SYMBOLS}
    vix = load_daily("^VIX").set_index("date")["c"]
    vix_prev = vix.shift(1)
    q1 = vix_prev.expanding(250).quantile(1 / 3)
    q2 = vix_prev.expanding(250).quantile(2 / 3)
    vix_ter = pd.Series(
        np.where(vix_prev <= q1, 0.0, np.where(vix_prev <= q2, 1.0, 2.0)), index=vix_prev.index
    ).where(q1.notna())
    ll = pd.read_csv(ROOT / "results" / "streams" / "ll25_lev_sp0.csv.gz")
    ll = ll.groupby("day")["pnl_bp"].mean()
    ll.index = pd.to_datetime("1970-01-01") + pd.to_timedelta(ll.index, unit="D")
    streams, rows = {}, []
    for s, rule, gate in itertools.product(SYMBOLS, RULES, GATES):
        key = f"{s}|{rule}|{gate}"
        p = rule_pnl(frames[s], rule, gate)
        streams[key] = p
        m = metrics(p, len(frames[s]))
        m.update(sym=s, rule=rule, gate=gate, key=key)
        for scale, tag in ((0.0, "c0"), (2.0, "c2")):
            q = rule_pnl(frames[s], rule, gate, scale).dropna()
            m[f"mean_{tag}"] = float(q.mean()) if len(q) else None
        both = pd.concat([p.dropna(), ll], axis=1, join="inner").dropna()
        m["corr_ll"] = float(both.iloc[:, 0].corr(both.iloc[:, 1])) if len(both) >= 100 else None
        m["n_ll"] = int(len(both))
        rows.append(m)
    df = pd.DataFrame(rows)
    ok = df["p"].notna()
    # 片側(正)のp値でBH。HACの両側pをtの符号で片側に直す
    p1 = np.where(df.loc[ok, "t"] > 0, df.loc[ok, "p"] / 2, 1 - df.loc[ok, "p"] / 2)
    q = benjamini_hochberg(p1, 0.10)
    df.loc[ok, "p_one"] = p1
    df.loc[ok, "bh_reject"] = np.asarray(q["reject"]) if "reject" in q else None
    # 門つきの96本のReality Check(共通の日付、稼働なしは0)
    gated = [k for k in streams if not k.endswith("|ALL")]
    idx = sorted(set().union(*[streams[k].dropna().index for k in gated]))
    mat = np.column_stack([streams[k].reindex(idx).fillna(0.0).to_numpy() for k in gated])
    rc = whites_reality_check(mat, b=1000, mean_block=10.0, seed=1)
    rc["best_key"] = gated[rc["best"]]
    # 門の効果: 同じ規則・銘柄で ALL と比べた日シャープ(稼働日)
    piv = df.pivot_table(index=["sym", "rule"], columns="gate", values="sharpe_active")
    piv["lv1_minus_all"] = piv["LV1"] - piv["ALL"]
    piv["lv5_minus_all"] = piv["LV5"] - piv["ALL"]
    # 合否
    g = df["gate"] != "ALL"
    df["crit1"] = (df["sharpe_active"] >= 0.10) & (df["n"] >= 150)
    df["crit2"] = (df["mean_365"] > 0) & (df["mean_180"] > 0) & (df["n_180"] >= 20)
    df["crit4"] = df["mean_c2"] > 0
    df["crit5"] = df["corr_ll"].abs().le(0.2) | df["corr_ll"].isna()
    df["pass_all_but_3_6"] = df[["crit1", "crit2", "crit4", "crit5"]].all(axis=1)
    df.to_csv(OUT / "all_trials.csv", index=False)
    piv.to_csv(OUT / "gate_effect.csv")
    json.dump(rc, open(OUT / "reality_check.json", "w"), ensure_ascii=False, indent=1)
    print("trials", len(df), "BH reject", int(df["bh_reject"].fillna(False).astype(bool).sum()))
    print("RC", rc)
    cols = [
        "key",
        "n",
        "mean_bp",
        "sharpe_active",
        "win",
        "t",
        "mean_90",
        "mean_180",
        "mean_365",
        "mean_c2",
        "corr_ll",
    ]
    print(df.sort_values("sharpe_active", ascending=False)[cols].head(25).to_string())
    print("sharpe>=0.1 n>=150:", int(df["crit1"].sum()), " gated:", int((df["crit1"] & g).sum()))
    print("pass partial:", df.loc[df["pass_all_but_3_6"], "key"].tolist())
    print(
        "gate effect median LV1-ALL",
        piv["lv1_minus_all"].median(),
        "LV5-ALL",
        piv["lv5_minus_all"].median(),
        "share>0",
        (piv["lv1_minus_all"] > 0).mean(),
        (piv["lv5_minus_all"] > 0).mean(),
    )
    # 局面別(VIX三分位・200日線)を上位候補で
    top = df.sort_values("sharpe_active", ascending=False).head(15)["key"].tolist()
    reg = []
    for k in top:
        s, _, _ = k.split("|")
        x = streams[k].dropna()
        for name, lab in (
            ("vix_ter", vix_ter.reindex(x.index)),
            ("trend200", frames[s]["trend200"].shift(1).reindex(x.index)),
        ):
            for v, xx in x.groupby(lab):
                reg.append(
                    {
                        "key": k,
                        "regime": name,
                        "value": v,
                        "n": len(xx),
                        "mean_bp": xx.mean(),
                        "win": (xx > 0).mean(),
                    }
                )
    pd.DataFrame(reg).to_csv(OUT / "regimes_top15.csv", index=False)
    pd.concat({k: v for k, v in streams.items() if k in top}, axis=1, sort=True).to_csv(
        OUT / "streams_top15.csv"
    )
    # 円換算(元手10万円、倍率5)
    yen = {}
    for k in top[:5]:
        x = streams[k].dropna()
        days = np.array([(d - pd.Timestamp("1970-01-01")).days for d in x.index])
        yen[k] = yen_summary(days, x.to_numpy(), 100000, 5.0)
    json.dump(yen, open(OUT / "yen_top5.json", "w"), ensure_ascii=False, indent=1, default=str)


if __name__ == "__main__":
    main()
