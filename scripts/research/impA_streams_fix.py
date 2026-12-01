# 既存の流れ(板貼り・週末ギャップ・文献の手法・先行遅行)に、直前の荒さで量を決める変動目標を当てた版を作り、前後を同じ日で比べる
# 使い方: python scripts/research/impA_streams_fix.py 入力CSV 出力CSV [--lookback 60] [--min-trades 0]
# 出力: stream,group,day,pnl_bp,trades (groupに _vt を付ける。新しい流れとして results/streams/ に置く)
import argparse
import sys

import numpy as np
import pandas as pd
from scipy.stats import norm

sys.path.insert(0, __file__.rsplit("/", 2)[0] + "/../src")
from fx_trader.predict.error_decomp import window_stats  # noqa: E402
from fx_trader.predict.stream_sizing import vol_target  # noqa: E402


# {
#   "責務": {"main": "流れごとに変動目標を当て、前後の指標と、同じ日の差のt値(Bonferroni補正)を表示し、新しい流れを保存する"},
#   "引数": {},
#   "戻り値": [],
#   "副作用": {"出力CSV": "変動目標を当てた流れを書く"}
# }
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--lookback", type=int, default=60)
    ap.add_argument("--min-days", type=int, default=100)
    a = ap.parse_args()
    df = pd.read_csv(a.src)
    out, rows = [], []
    streams = [s for s, g in df.groupby("stream") if g.day.nunique() >= a.min_days]
    n_trials = len(streams)
    for s in streams:
        g = df[df.stream == s]
        d = g.groupby("day")["pnl_bp"].sum()
        tr = g.groupby("day")["trades"].sum()
        sc, scale = vol_target(d, lookback=a.lookback)
        # 同じ日で比べる(量が決まらない最初の日々は旧からも除く)
        old = d.loc[sc.index]
        z_new, z_old = sc / sc.std(), old / old.std()
        diff = z_new - z_old
        se = diff.std(ddof=1) / np.sqrt(len(diff))
        t = diff.mean() / se if se > 0 else np.nan
        padj = min(1.0, (1 - norm.cdf(t)) * n_trials)
        wo, wn = window_stats(old), window_stats(sc)
        rows.append(
            dict(
                流れ=s,
                日=len(sc),
                勝旧=wo["全期間"]["win"],
                勝新=wn["全期間"]["win"],
                Sh旧=wo["全期間"]["sharpe"],
                Sh新=wn["全期間"]["sharpe"],
                Sh90旧=wo["90"]["sharpe"],
                Sh90新=wn["90"]["sharpe"],
                Sh180旧=wo["180"]["sharpe"],
                Sh180新=wn["180"]["sharpe"],
                Sh365旧=wo["365"]["sharpe"],
                Sh365新=wn["365"]["sharpe"],
                下限新=wn["全期間"]["wilson"],
                t=t,
                補正p=padj,
            )
        )
        grp = g.group.iloc[0] + "_vt"
        out.append(
            pd.DataFrame(
                {
                    "stream": s + "_vt",
                    "group": grp,
                    "day": sc.index,
                    "pnl_bp": sc.values,
                    "trades": tr.reindex(sc.index).fillna(0).astype(int).values,
                }
            )
        )
    r = pd.DataFrame(rows)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print(f"## {a.src}: {len(r)}本 (試した数={n_trials}、窓={a.lookback}日)")
    num = r.drop(columns=["流れ"]).astype(float)
    print(
        num.describe()
        .loc[["mean", "50%", "min", "max"]]
        .to_string(float_format=lambda v: f"{v:.3f}")
    )
    print(
        f"補正後p<0.05で改善: {(r['補正p'] < 0.05).sum()}本、Sh新>Sh旧: {(r['Sh新'] > r['Sh旧']).sum()}本"
    )
    if len(r) <= 12:
        print(r.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    pd.concat(out).to_csv(a.dst, index=False)


if __name__ == "__main__":
    main()
