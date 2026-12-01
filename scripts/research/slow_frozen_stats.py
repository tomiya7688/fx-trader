# ruff: noqa: E501
# 凍結した7仕様の日損益に、HACのt・PSR・DSR(試行4,870)・BH/BYを当てる。検証B・Cと、全期間(開発+B+C)を出す
# 使い方: python slow_frozen_stats.py npzの出力フォルダ(fz_*.pklがある所)
import datetime as dt
import pickle  # 自分で書いた出力だけを読む(外部のpickleは読まない)
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "src"))
import slow_lib as sl  # noqa: E402
import slow_report_frozen as rf  # noqa: E402
from fx_trader.analysis.inference_overfit import (
    benjamini_hochberg,
    benjamini_yekutieli,
    dsr,
    hac_tstat,
    psr,
)  # noqa: E402

SPECS = [
    "S1_mkt_free",
    "S2_comp_alts",
    "S3_btc_btceth",
    "S4_mkt_free_wide",
    "S5_comp_alts_catch8",
    "S6_mkt_free_catch8",
    "S7_mkt_free_wide_catch8",
]
NTRIALS, VAR_SR = 4870, 0.306


# {
#   "責務": {"daily": "1仕様・1期間の追加遅延0の日損益(取引の無い日は0)と、その日の取引日の一覧を返す"},
#   "引数": {"folder": "fz_*.pklの場所", "spec": "仕様名", "per": "dev|B|C"},
#   "戻り値": "(日損益の配列, 取引日の配列)"
# }
def daily(folder, spec, per):
    c = pickle.load(open(f"{folder}/fz_{spec}_{per}.pkl", "rb"))
    dates = [d for d in sorted(c) if d != "2025-09-15" and (per != "dev" or d <= "2025-08-31")]
    days = sorted(
        {
            int(
                sl.day_index(
                    dt.datetime.fromisoformat(d).replace(tzinfo=dt.timezone.utc).timestamp() + 3600
                )
            )
            for d in dates
        }
    )
    o = rf.collect(c, dates)
    m = sl.summarize(o[0.0]["ts"], o[0.0]["gross"] - o[0.0]["fee"], days)
    return m.get("daily", np.zeros(len(days))), days


if __name__ == "__main__":
    folder = sys.argv[1]
    for lab, pers in (("検証B", ["B"]), ("検証C", ["C"]), ("開発+B+C(全期間)", ["dev", "B", "C"])):
        print(f"\n### {lab}")
        print(
            "| 仕様 | 日数 | 日平均bp | 日シャープ | HAC t | PSR(0) | DSR(4,870) | p(片側) |\n|---|---|---|---|---|---|---|---|"
        )
        ps = []
        rows = []
        for s in SPECS:
            x = np.concatenate([daily(folder, s, p)[0] for p in pers])
            sd = x.std(ddof=1)
            sr = x.mean() / sd if sd > 0 else 0.0
            z = (x - x.mean()) / sd if sd > 0 else x
            sk, ku = float((z**3).mean()), float((z**4).mean())
            h = hac_tstat(x)
            ps.append(h["p_one_sided"])
            rows.append(
                (
                    s,
                    len(x),
                    x.mean(),
                    sr,
                    h["t"],
                    psr(sr, 0.0, len(x), sk, ku),
                    dsr(sr, NTRIALS, VAR_SR, len(x), sk, ku),
                    h["p_one_sided"],
                )
            )
        bh = benjamini_hochberg(np.array(ps))["adj_p"]
        for r, a in zip(rows, bh, strict=True):
            print(
                f"| {r[0]} | {r[1]} | {r[2]:.1f} | {r[3]:.2f} | {r[4]:.2f} | {r[5]:.2f} | {r[6]:.3f} | {r[7]:.3f}(BH調整 {a:.3f}) |"
            )
