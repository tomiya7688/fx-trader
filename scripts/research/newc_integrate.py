# ruff: noqa: E501
"""第2弾の流れを先行遅行(ll25_lev_sp0)と同じ日(先行遅行の稼働日)に揃えて統合に入れ、前後を比べる。

使い方: nice -n 10 .venv/bin/python scripts/research/newc_integrate.py
統合: python -m fx_trader integrate --meta --warmup 20 --min-active 10 --lookback 60 --halflife 20
出力: results/new_methods_c/integrate.csv (構成ごとの等配分・統合の日勝率・平均・シャープ・最悪の日)
"""

from __future__ import annotations

import re
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
S = ROOT / "results" / "streams"
M = ROOT / "results" / "new_methods_c"
PAT = re.compile(
    r"稼働(\d+)日 日勝率([\d.]+)%\(95%区間(\d+)〜(\d+)%\) 平均([+-][\d.]+)bp/日 日シャープ([+-][\d.]+) 最悪(-?\d+)"
)


# {
#   "責務": {"run_case": "流れの表を一時CSVに書いて統合を実行し、等配分と統合の日勝率・下限・日平均・日シャープ・最悪の日を読み取る"},
#   "引数": {"df": "day,stream,group,pnl_bp,trades の表", "label": "構成名"},
#   "戻り値": {"rec": "構成名と指標の辞書"}
# }
def run_case(df: pd.DataFrame, label: str) -> dict:
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "s.csv"
        df.to_csv(p, index=False)
        out = subprocess.run(
            [
                sys.executable,
                "-m",
                "fx_trader",
                "integrate",
                "--streams",
                str(p),
                "--meta",
                "--warmup",
                "20",
                "--min-active",
                "10",
                "--lookback",
                "60",
                "--halflife",
                "20",
            ],
            capture_output=True,
            text=True,
            cwd=ROOT,
            timeout=1500,
        ).stdout
    rec = {"構成": label, "流れ数": df["stream"].nunique(), "日数": df["day"].nunique()}
    for line in out.splitlines():
        for key, tag in (("等配分", "[等配分]:"), ("統合", "[統合]:")):
            if line.startswith(tag):
                m = PAT.search(line)
                if m:
                    rec.update(
                        {
                            f"{key}_日勝率": float(m[2]),
                            f"{key}_下限": float(m[3]),
                            f"{key}_平均bp": float(m[5]),
                            f"{key}_シャープ": float(m[6]),
                            f"{key}_最悪bp": int(m[7]),
                        }
                    )
    return rec


def main() -> None:
    ll = pd.read_csv(S / "ll25_lev_sp0.csv.gz")
    days = set(ll["day"])
    res = pd.read_csv(M / "summary.csv")
    allc = pd.concat(
        [
            pd.read_csv(p)
            for p in S.glob("newC_*.csv.gz")
            if "fwd" not in p.name and "pool" not in p.name
        ],
        ignore_index=True,
    )
    allc = allc[allc["day"].isin(days)]
    fwd = pd.read_csv(S / "newC_fwd.csv.gz")
    fwd = fwd[fwd["day"].isin(days)]
    cand = res[
        (res.fam != "pool")
        & (res.n >= 150)
        & (res.sharpe >= 0.1)
        & (res.sh90 > 0)
        & (res.sh365 > 0)
    ]["stream"]
    top = res[(res.fam != "pool") & (res.q_bh < 0.1) & (res.n >= 150)]["stream"]
    cases = [
        ("先行遅行72本のみ", ll),
        (
            "＋新流れ候補(日シャープ0.1以上・直近90/365日正、全期間選択=後知恵)",
            pd.concat([ll, allc[allc["stream"].isin(cand)]]),
        ),
        ("＋q<0.1の新流れ(後知恵)", pd.concat([ll, allc[allc["stream"].isin(top)]])),
        ("＋族ごと前向き選択(未来を使わない)", pd.concat([ll, fwd])),
        ("＋新流れ全部(計算から外さない)", pd.concat([ll, allc])),
        ("新流れ候補のみ", allc[allc["stream"].isin(cand)]),
        ("前向き選択のみ", fwd),
    ]
    recs = []
    for label, d in cases:
        recs.append(run_case(d, label))
        print(recs[-1], flush=True)
    pd.DataFrame(recs).to_csv(M / "integrate.csv", index=False)


if __name__ == "__main__":
    main()
