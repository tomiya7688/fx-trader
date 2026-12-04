# ruff: noqa: E501
"""第2弾の流れ(newC_*.csv.gz)を集計し、補正(BH-FDR・DSR)、先行遅行との関係、前向き選択を出す。

使い方: .venv/bin/python scripts/research/newc_report.py
出力: results/new_methods_c/summary.csv(全流れの指標)、results/new_methods_c/forward_select.csv、results/streams/newC_fwd.csv.gz(族ごとの前向き選択の流れ)
"""

from __future__ import annotations

import math
import re
from pathlib import Path

import numpy as np
import pandas as pd

from fx_trader.analysis.new_methods import bh_fdr, compare_with, stream_metrics
from fx_trader.analysis.new_methods_c import deflated_sharpe

ROOT = Path(__file__).resolve().parents[2]
S = ROOT / "results" / "streams"
M = ROOT / "results" / "new_methods_c"


# {
#   "責務": {"forward_select": "族の中から、四半期ごとに『直前180日の半減期60日つきシャープ』が最大の1本を選び、次の91日だけその損益を流れにする(未来を使わない)"},
#   "引数": {"wide": "日×流れの損益表(稼働しない日はNaN)", "name": "出力の名前", "group": "仲間"},
#   "戻り値": {"df": "day, stream, group, pnl_bp, trades の表"}
# }
def forward_select(
    wide: pd.DataFrame, name: str, group: str, lb: int = 180, step: int = 91, hl: float = 60.0
) -> pd.DataFrame:
    out = []
    for start in range(int(wide.index.min()) + lb, int(wide.index.max()) + 1, step):
        sub = wide[(wide.index >= start - lb) & (wide.index < start)]
        act = sub.notna().sum()
        w = 0.5 ** ((start - 1 - sub.index.to_numpy()) / hl)
        x = sub.fillna(0.0)
        mu = (x.mul(w, axis=0)).sum() / w.sum()
        sd = np.sqrt((((x - mu) ** 2).mul(w, axis=0)).sum() / w.sum()).replace(0, np.nan)
        sh = (mu / sd)[act >= 20].dropna()
        if sh.empty or sh.max() <= 0:
            continue
        te = wide.loc[(wide.index >= start) & (wide.index < start + step), sh.idxmax()].dropna()
        out.append(
            pd.DataFrame(
                {
                    "day": te.index,
                    "stream": name,
                    "group": group,
                    "pnl_bp": te.to_numpy(),
                    "trades": 1,
                }
            )
        )
    return (
        pd.concat(out, ignore_index=True)
        if out
        else pd.DataFrame(columns=["day", "stream", "group", "pnl_bp", "trades"])
    )


ASSET_RE = re.compile(r"(BTC|ETH|XRP|SOL|DOGE|USD_JPY|EUR_JPY|GBP_JPY|AUD_JPY)(?=_|$)")


# {
#   "責務": {"make_pools": "同じ仮説を複数の銘柄で試した流れを、銘柄ごとの名前の最後の銘柄名をALLに置き換えた名前でまとめ、日ごとの平均を1本の流れ(プール)にする"},
#   "引数": {"df": "day,stream,group,pnl_bp,trades,fam の表"},
#   "戻り値": {"pool": "プールの流れの表(3銘柄以上が揃うものだけ)"},
#   "補足": "1つの仮説を1回の検定に数えるための部品。銘柄を横断して同じ向きに効くかを、標本を増やして測る"
# }
def make_pools(df: pd.DataFrame) -> pd.DataFrame:
    def key(s: str) -> str:
        ms = list(ASSET_RE.finditer(s))
        if not ms:
            return s
        m = ms[-1]
        return s[: m.start()] + "ALL" + s[m.end() :]

    names = df["stream"].drop_duplicates()
    k = names.map(key)
    mapping = dict(zip(names, k, strict=True))
    cnt = k.value_counts()
    ok = {n for n, kk in mapping.items() if kk != n and cnt[kk] >= 3}
    d = df[df["stream"].isin(ok)].copy()
    d["pool"] = d["stream"].map(mapping)
    g = d.groupby(["day", "pool"], as_index=False).agg(
        pnl_bp=("pnl_bp", "mean"), trades=("trades", "sum"), group=("fam", "first")
    )
    g = g.rename(columns={"pool": "stream"})
    g["group"] = "pool_" + g["group"].astype(str)
    g["fam"] = "pool"
    return g[["day", "stream", "group", "pnl_bp", "trades", "fam"]]


def main() -> None:
    M.mkdir(parents=True, exist_ok=True)
    fams = sorted(
        p
        for p in S.glob("newC_*.csv.gz")
        if "fwd" not in p.name and "ref" not in p.name and "pool" not in p.name
    )
    df = pd.concat(
        [pd.read_csv(p).assign(fam=p.name.split("_")[1].split(".")[0]) for p in fams],
        ignore_index=True,
    )
    pool = make_pools(df)
    pool.drop(columns="fam").to_csv(S / "newC_pool.csv.gz", index=False)
    df = pd.concat([df, pool], ignore_index=True)
    ll = pd.read_csv(S / "ll25_lev_sp0.csv.gz")
    llm = ll.groupby("day")["pnl_bp"].mean()
    recs = []
    for s, g in df.groupby("stream"):
        m = stream_metrics(g["day"].to_numpy(), g["pnl_bp"].to_numpy())
        if not m:
            continue
        m["stream"], m["group"], m["fam"] = s, g["group"].iloc[0], g["fam"].iloc[0]
        m["trades"] = int(g["trades"].sum())
        d0, d1 = int(g["day"].min()), int(g["day"].max())
        span = d1 - d0 + 1
        full = np.zeros(span)
        full[g["day"].to_numpy() - d0] = g["pnl_bp"].to_numpy()
        m["act"] = len(g) / span  # 稼働率(期間の中で取引のあった日の割合)
        m["sharpe_cal"] = (
            float(full.mean() / full.std(ddof=1)) if full.std(ddof=1) > 0 else 0.0
        )  # 取引の無い日を0として数えた日シャープ
        m["p_one"] = 0.5 * math.erfc(m["t"] / math.sqrt(2))
        c = compare_with(g.set_index("day")["pnl_bp"], llm)
        m.update({f"ll_{k}": v for k, v in c.items()})
        recs.append(m)
    res = pd.DataFrame(recs)
    res["q_bh"] = bh_fdr(res["p_one"].to_numpy())
    pm = res["fam"] == "pool"
    res["q_pool"] = np.nan
    res.loc[pm, "q_pool"] = bh_fdr(res.loc[pm, "p_one"].to_numpy())
    var = float(res["sharpe"].var())
    res["dsr"] = [
        deflated_sharpe(df.loc[df["stream"] == s, "pnl_bp"].to_numpy(), len(res), var)
        for s in res["stream"]
    ]
    res = res.sort_values("sharpe", ascending=False)
    res.to_csv(M / "summary.csv", index=False)
    print(
        "試した流れ数",
        len(res),
        "(うちプール",
        int(pm.sum()),
        ")",
        " q<0.1:",
        int((res.q_bh < 0.1).sum()),
        " 日シャープ>=0.1:",
        int((res.sharpe >= 0.1).sum()),
        " DSR>0.95:",
        int((res.dsr > 0.95).sum()),
    )
    print(
        res.groupby("fam")
        .agg(
            流れ=("stream", "count"),
            中央シャープ=("sharpe", "median"),
            最大=("sharpe", "max"),
            正の数=("sharpe", lambda x: int((x > 0).sum())),
            q01=("q_bh", lambda x: int((x < 0.1).sum())),
        )
        .round(3)
        .to_string()
    )
    pd.set_option("display.width", 250, "display.max_columns", 30, "display.max_rows", 100)
    cols = [
        "stream",
        "n",
        "mean_bp",
        "sharpe",
        "win",
        "wilson_lo",
        "sh90",
        "sh180",
        "sh365",
        "act",
        "sharpe_cal",
        "q_bh",
        "q_pool",
        "dsr",
        "ll_common",
        "ll_corr",
        "ll_win_when_base_loses",
        "ll_win_small_days",
    ]
    print(res.head(25)[cols].round(3).to_string(index=False))
    cand = res[(res.sharpe >= 0.05) & (res.n >= 150) & (res.sh90 > 0) & (res.sh365 > 0)]
    print("候補(日シャープ0.05以上・150日以上・直近90/365日が正):", len(cand))
    print(cand[cols].round(3).to_string(index=False))
    fw = []
    for fam, g in df[df["fam"] != "pool"].groupby("fam"):
        for grp, gg in g.groupby(
            g["group"].str.replace(r"_(BTC|ETH|XRP|SOL|DOGE)$", "", regex=True)
        ):
            if gg["stream"].nunique() < 4:
                continue
            wide = gg.pivot_table(index="day", columns="stream", values="pnl_bp", aggfunc="sum")
            f = forward_select(wide, f"fwd_{grp}", fam)
            if len(f):
                fw.append(f)
    fw = pd.concat(fw, ignore_index=True)
    fw.to_csv(S / "newC_fwd.csv.gz", index=False)
    rows = []
    for s, g in fw.groupby("stream"):
        m = stream_metrics(g["day"].to_numpy(), g["pnl_bp"].to_numpy())
        if m:
            c = compare_with(g.set_index("day")["pnl_bp"], llm)
            rows.append({"stream": s, **m, **{f"ll_{k}": v for k, v in c.items()}})
    fr = pd.DataFrame(rows).sort_values("sharpe", ascending=False)
    fr.to_csv(M / "forward_select.csv", index=False)
    print("前向き選択", len(fr), "本、日シャープ>0:", int((fr.sharpe > 0).sum()))
    print(
        fr[
            [
                "stream",
                "n",
                "mean_bp",
                "sharpe",
                "win",
                "wilson_lo",
                "sh90",
                "sh180",
                "sh365",
                "ll_common",
                "ll_corr",
                "ll_win_when_base_loses",
            ]
        ]
        .round(3)
        .head(20)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
