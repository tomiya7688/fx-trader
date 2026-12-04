# {
#   "責務": {"idea_retest_all": "登録簿の事前登録された全試験(T系・S系)を1回の実行で測り、結果を results/ideas_runs.jsonl に追記し、指標表・補正表(FDR)を results/ideas/ に書く"},
#   "補足": ["重い処理: nice -n 10 と OMP_NUM_THREADS=1 を付け、同時に1件で実行する", "使い方: python scripts/research/idea_retest_all.py [試験番号 ...]"]
# }
import datetime as dt
import sys
import warnings
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from fx_trader.engine import registry as R  # noqa: E402
from fx_trader.engine import retests as X  # noqa: E402

warnings.filterwarnings("ignore")
OUT = ROOT / "results" / "ideas"
ORDER = [
    "T1",
    "T2",
    "T3",
    "T4",
    "T5",
    "T6",
    "T7",
    "T8",
    "T9",
    "T10",
    "T11",
    "T12",
    "T13",
    "T14",
    "T15",
    "T16",
    "T17",
    "T18",
    "T19",
    "S1",
    "S2",
    "S3",
    "S4",
    "S5",
    "S6",
    "S7",
    "S8",
    "S9",
    "S11",
    "S12",
]


# {
#   "責務": {"main": "試験を順に実行して追記し、全指標の表とFDRの表を書く"},
#   "引数": {"argv": "試験番号(省略で全部)"}, "副作用": {"files": "ideas_runs.jsonl、metrics.csv、fdr.csv"}
# }
def main(argv: list[str]) -> None:
    pre = R.load_prereg()
    days, slast = R.manifest_days(), R.stream_last_day()
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for exp in argv or ORDER:
        rec = R.RETESTS[exp](pre[exp], days, slast)
        R.append_run({"exp": exp, "date": dt.date.today().isoformat(), **rec}, pre)
        for spec, w in rec["metrics"].items():
            for win, m in w.items():
                rows.append({"exp": exp, "spec": spec, "window": win, **m})
        print(exp, "done", flush=True)
    df = pd.DataFrame(rows)
    old = OUT / "metrics.csv"
    if (
        argv and old.exists()
    ):  # 一部の試験だけ再実行した時は、他の試験の既存の指標を残して入れ替える
        df = pd.concat([pd.read_csv(old).query("exp not in @argv"), df], ignore_index=True)
    df.to_csv(OUT / "metrics.csv", index=False)
    a = df[
        (df.window == "all") & (~df.spec.str.startswith("B0:")) & (~df.spec.isin(["BASE"]))
    ].copy()
    a = a[a.exp != "S9"]
    p = a["p_vs_base"].where(a.exp.str.startswith("S"), a["p"]).fillna(1.0)
    a["p_primary"] = p
    a["q_bh"] = R.fdr_bh(list(p))
    a["p_own"] = a["p"].fillna(1.0)
    a["q_own"] = R.fdr_bh(list(a["p_own"]))
    if "p_vs_s2a" in a:
        a["p_vs_s2a"] = a["p_vs_s2a"].fillna(1.0)
        a["q_vs_s2a"] = R.fdr_bh(list(a["p_vs_s2a"]))
    cols = [
        c
        for c in [
            "exp",
            "spec",
            "days",
            "trades",
            "mean_day_bp",
            "win",
            "win_lo",
            "sharpe",
            "p_primary",
            "q_bh",
            "p_own",
            "q_own",
            "p_vs_s2a",
            "q_vs_s2a",
        ]
        if c in a
    ]
    a[cols].to_csv(OUT / "fdr.csv", index=False)
    print("specs tested:", len(a), "q<0.1:", int((a.q_bh < 0.1).sum()))


if __name__ == "__main__":
    main(sys.argv[1:])
