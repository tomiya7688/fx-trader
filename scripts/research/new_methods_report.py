# ruff: noqa: E501
"""新しい他の手法の流れ(newB_*.csv.gz)を集計し、補正・先行遅行との関係・前向き選択を出す。

使い方: .venv/bin/python scripts/research/new_methods_report.py
出力: results/new_methods/summary.csv(全流れの指標とq値)、results/streams/newB_fwd.csv.gz(族ごとの前向き選択の流れ)
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

from fx_trader.analysis.new_methods import bh_fdr, compare_with, stream_metrics

ROOT = Path(__file__).resolve().parents[2]
S = ROOT / "results" / "streams"
M = ROOT / "results" / "new_methods"


# {
#   "責務": {"forward_select": "族の中の流れから、四半期ごとに直前180日のシャープが最大の1本を選び、次の91日だけその損益を流れにする(未来を使わない)"},
#   "引数": {"wide": "日×流れの損益表(稼働しない日はNaN)", "name": "出力の流れの名前", "group": "仲間の名前"},
#   "戻り値": {"df": "day, stream, group, pnl_bp, trades の表"}
# }
def forward_select(
    wide: pd.DataFrame, name: str, group: str, lb: int = 180, step: int = 91
) -> pd.DataFrame:
    days = wide.index.to_numpy()
    out = []
    for start in range(int(days.min()) + lb, int(days.max()) + 1, step):
        tr = wide[(wide.index >= start - lb) & (wide.index < start)].fillna(0.0)
        act = wide[(wide.index >= start - lb) & (wide.index < start)].notna().sum()
        sh = tr.mean() / tr.std().replace(0, np.nan)
        sh = sh[act >= 20].dropna()
        if sh.empty or sh.max() <= 0:
            continue
        pick = sh.idxmax()
        te = wide.loc[(wide.index >= start) & (wide.index < start + step), pick].dropna()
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


def main():
    fams = sorted(p for p in S.glob("newB_*.csv.gz") if "fwd" not in p.name and "ref" not in p.name)
    df = pd.concat([pd.read_csv(p) for p in fams], ignore_index=True)
    ll = pd.read_csv(S / "ll25_lev_sp0.csv.gz")
    llm = ll.groupby("day")["pnl_bp"].mean()
    recs = []
    for s, g in df.groupby("stream"):
        m = stream_metrics(g["day"].to_numpy(), g["pnl_bp"].to_numpy())
        if not m:
            continue
        m["stream"], m["group"], m["trades"] = s, g["group"].iloc[0], int(g["trades"].sum())
        m["p_one"] = 0.5 * math.erfc(m["t"] / math.sqrt(2))
        c = compare_with(g.set_index("day")["pnl_bp"], llm)
        m.update({f"ll_{k}": v for k, v in c.items()})
        recs.append(m)
    res = pd.DataFrame(recs)
    res["q_bh"] = bh_fdr(res["p_one"].to_numpy())
    res = res.sort_values("sharpe", ascending=False)
    res.to_csv(M / "summary.csv", index=False)
    print(
        "試した流れ数",
        len(res),
        " q<0.1:",
        int((res.q_bh < 0.1).sum()),
        " 日シャープ>=0.1:",
        int((res.sharpe >= 0.1).sum()),
    )
    pd.set_option("display.width", 250, "display.max_columns", 30, "display.max_rows", 80)
    print(
        res.head(25)[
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
                "q_bh",
                "ll_common",
                "ll_corr",
                "ll_win_when_base_loses",
                "ll_win_small_days",
            ]
        ]
        .round(3)
        .to_string(index=False)
    )
    # 族ごとの前向き選択
    fw = []
    for grp, g in df.groupby(df["group"].str.replace(r"_(BTC|ETH|XRP|SOL|DOGE)$", "", regex=True)):
        wide = g.pivot_table(index="day", columns="stream", values="pnl_bp", aggfunc="sum")
        f = forward_select(wide, f"fwd_{grp}", grp)
        if len(f):
            fw.append(f)
    fw = pd.concat(fw, ignore_index=True)
    fw.to_csv(S / "newB_fwd.csv.gz", index=False)
    rows = []
    for s, g in fw.groupby("stream"):
        m = stream_metrics(g["day"].to_numpy(), g["pnl_bp"].to_numpy())
        if m:
            c = compare_with(g.set_index("day")["pnl_bp"], llm)
            rows.append({"stream": s, **m, **{f"ll_{k}": v for k, v in c.items()}})
    fr = pd.DataFrame(rows).sort_values("sharpe", ascending=False)
    fr.to_csv(M / "forward_select.csv", index=False)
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
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
