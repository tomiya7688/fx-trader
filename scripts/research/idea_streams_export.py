# {
#   "責務": {"idea_streams_export": "登録簿の試験で有望だった仕様(T15メタラベル・T3合意・T6戻り出口・T13b銘柄合意)を日損益の流れ(列 stream,group,day,pnl_bp,trades)にして results/streams/ideas_tick_streams.csv へ書き、S2aの合算に足した時の日勝率の変化(統合)を results/ideas/integrate.csv に出す"},
#   "補足": ["重い処理(ticks1sを月ごとに読む): nice -n 10 と OMP_NUM_THREADS=1 を付け、同時に1件で実行する"]
# }
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from fx_trader.engine import retests as X  # noqa: E402

warnings.filterwarnings("ignore")


# {
#   "責務": {"main": "流れの書き出しと、S2aへの追加の日勝率の比較"}, "副作用": {"files": "ideas_tick_streams.csv、integrate.csv"}
# }
def main() -> None:
    T, _ = X.tick_all()
    rows = []
    sel = {
        "T15meta:BTC": X.meta_label(T["B0:BTC"]),
        "T15meta:DOGE": X.meta_label(T["B0:DOGE"]),
        "T15meta:ETH": X.meta_label(T["B0:ETH"]),
        "T3agree:BTC": T["T3:BTC"],
        "T6revert:BTC": T["T6:BTC"],
        "T13b:DOGE": T["T13b:DOGE"],
        "B0:BTC": T["B0:BTC"],
    }
    daily = {}
    for k, df in sel.items():
        d = X.daily(df)
        n = pd.Series(1, index=X._day(df["t_in"].to_numpy())).groupby(level=0).sum()
        daily[k] = d
        rows += [
            ("ideas_tick:" + k, "ideas", int(day), float(v), int(n.get(day, 0)))
            for day, v in d.items()
        ]
    pd.DataFrame(rows, columns=["stream", "group", "day", "pnl_bp", "trades"]).to_csv(
        ROOT / "results" / "streams" / "ideas_tick_streams.csv", index=False
    )
    res = X.stream_all(*X.load_streams(exclude=X.ACAUSAL))
    s2a, act = res["S2a"]
    lo, hi = 20089, 20239
    idx = [i for i in s2a.index if lo <= i <= hi]
    base = s2a.reindex(idx).fillna(0)
    out = []

    def add(name, s, mask):
        w = X.windows(s[mask], 0)
        a = w["all"]
        out.append(
            {
                "config": name,
                "days": a["days"],
                "mean_day_bp": a["mean_day_bp"],
                "win": a["win"],
                "win_lo": a["win_lo"],
                "sharpe": a["sharpe"],
                "worst": a["worst"],
                "half1_win": w["half1"].get("win"),
                "half2_win": w["half2"].get("win"),
                "last90_win": w.get("last90", {}).get("win"),
            }
        )

    ab = act.reindex(idx).fillna(False)
    add("S2a alone", base, ab)
    for name, keys in (
        ("meta BTC+DOGE", ["T15meta:BTC", "T15meta:DOGE"]),
        ("meta BTC+DOGE+ETH", ["T15meta:BTC", "T15meta:DOGE", "T15meta:ETH"]),
        ("meta BTC", ["T15meta:BTC"]),
        (
            "meta+T3+T6+T13b",
            ["T15meta:BTC", "T15meta:DOGE", "T3agree:BTC", "T6revert:BTC", "T13b:DOGE"],
        ),
    ):
        t = pd.concat([daily[k].reindex(idx) for k in keys], axis=1)
        tm = t.fillna(0).mean(axis=1)  # 流れを等配分(取引の無い日は0)
        tact = t.notna().any(axis=1)
        add(f"{name} alone", tm, tact)
        k = 10
        comb = (base * k + tm * len(keys)) / (k + len(keys))
        add(f"S2a + {name} (equal per stream)", comb, ab | tact)
    pd.DataFrame(out).to_csv(ROOT / "results" / "ideas" / "integrate.csv", index=False)
    print(pd.DataFrame(out).round(3).to_string())


if __name__ == "__main__":
    main()
