"""配分方式の優劣を、自己相関と多重性に頑健な方法で検定し、元手に対する成績も出す(探索)。

- 入力: integrate系のスクリプトが出す日の損益の表(日x方式、予算1あたりのbp)。基準は列A(等配分)。
- 検定: 基準との日ごとの差について、Newey-WestのHAC検定値、定常ブートストラップの95%区間、
  Romano-Wolfの調整後p値(方式の数を考慮、相関を考慮)、SPA(Hansen)とReality Check(White)のp値。
- 元手に対する成績: 目標の年率変動20%に建玉をそろえた複利の伸び・年率シャープ・最大ドローダウン・カルマー・
  1年での破産確率(元手が半分を割る確率)・元手10万円の最終額。
- 出力: 標準出力と、--out のJSON。設計と結果の記録は docs/verification/ にある。
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from fx_trader.analysis import capital_metrics as cm
from fx_trader.analysis import inference_overfit as io


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--daily", type=Path, required=True, help="日x方式の損益のCSV")
    ap.add_argument("--base", default="A")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument(
        "--block", type=float, default=10.0, help="定常ブートストラップの平均ブロック長(日)"
    )
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    df = pd.read_csv(args.daily, index_col=0).fillna(0.0)
    base = df[args.base].to_numpy()
    cols = [c for c in df.columns if c != args.base]
    d = df[cols].to_numpy() - base[:, None]
    rw = io.romano_wolf(d, mean_block=args.block)
    spa = io.hansen_spa(d, mean_block=args.block)
    rc = io.whites_reality_check(d, mean_block=args.block)
    out = {"日数": len(df), "方式数": len(cols), "SPA": spa, "RealityCheck": rc, "方式": {}}
    print(
        f"日数 {len(df)}、方式 {len(cols)}。SPA p(一致/下限/上限)={spa['p_consistent']:.3f}/{spa['p_lower']:.3f}/{spa['p_upper']:.3f}、RC p={rc['p']:.3f}"
    )
    for j, c in enumerate(cols):
        h = io.hac_tstat(d[:, j])
        ci = io.stationary_bootstrap_ci(d[:, j], mean_block=args.block)
        out["方式"][c] = {
            "基準との日差の平均bp": h["mean"],
            "HACの検定値": h["t"],
            "95%区間": ci["ci"],
            "RW調整後p": float(rw["adj_p"][j]),
        }
        print(
            f"{c}: 基準との日差 平均{h['mean']:+.2f}bp HAC検定値{h['t']:+.2f} 区間[{ci['ci'][0]:+.2f},{ci['ci'][1]:+.2f}] RW調整後p={rw['adj_p'][j]:.3f}"
        )
    sd = io.sharpe_diff_family(df[cols].to_numpy(), base, mean_block=args.block)
    print("-- シャープ差(基準との差、年率換算。組のブートストラップ、調整後は最大統計量) --")
    for j, c in enumerate(cols):
        out["方式"][c]["シャープ差"] = {
            "年率差": float(sd["diff_annual"][j]),
            "区間": [float(sd["ci_lo"][j] * 365**0.5), float(sd["ci_hi"][j] * 365**0.5)],
            "p": float(sd["p_raw"][j]),
            "調整後p": float(sd["p_adj"][j]),
        }
        print(
            f"{c}: シャープ差 {sd['diff_annual'][j]:+.2f} 区間[{sd['ci_lo'][j] * 365**0.5:+.2f},{sd['ci_hi'][j] * 365**0.5:+.2f}] p={sd['p_raw'][j]:.3f} 調整後p={sd['p_adj'][j]:.3f}"
        )
    print("-- 元手に対する成績(目標の年率変動20%、元手10万円、年365日) --")
    for c in [args.base, *cols]:
        m = cm.capital_metrics(df[c].to_numpy())
        out["方式"].setdefault(c, {})["元手"] = m
        print(
            f"{c}: 倍率{m['lev']:.2f} 年率{m['cagr']:+.1%} シャープ{m['sharpe']:+.2f} 最大DD{m['max_dd']:.1%}"
            f" 回復{m['recovery_days']}日 カルマー{m['calmar']:.2f} 破産確率{m['ruin_p']:.1%} 最終{m['final_yen']:,.0f}円"
        )
    args.out.write_text(
        json.dumps(out, ensure_ascii=False, indent=1, default=float), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
