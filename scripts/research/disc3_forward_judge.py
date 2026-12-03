"""3規則の局面別の仮説を、前向きの取引だけで判定する(基準は forward_judge.py に固定)。

入力: results/discovery/disc3_trades.csv(disc3_forward_run.py の出力。期間=前向きだけ使う)。
出力: 標準出力と results/discovery/disc3_forward_judge.json。
"""

import argparse
import json
from pathlib import Path

import pandas as pd

from fx_trader.discovery.forward_judge import HYPOTHESES, judge_rule


# {
#   "責務": {"main": "前向きの取引を読み、規則ごとの局面の仮説の判定を表示して保存する"},
#   "処理": ["前向きかつ遅れ5分だけを抜く", "規則ごとに判定", "JSONへ保存"],
#   "引数": [],
#   "戻り値": []
# }
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trades", type=Path, default=Path("results/discovery/disc3_trades.csv"))
    ap.add_argument("--delay", default="5分")
    ap.add_argument("--out", type=Path, default=Path("results/discovery/disc3_forward_judge.json"))
    args = ap.parse_args()
    t = pd.read_csv(args.trades)
    fwd = t[(t["期間"] == "前向き") & (t["delay"] == args.delay)]
    res = {r: judge_rule(fwd, r) for r in HYPOTHESES}
    for r, v in res.items():
        print(f"{r} [{v['仮説']}] {v['state']} 前向き{v['規則の前向き件数']}件 {v.get('理由', '')}")
        if "内" in v:
            print(f"   内 {v['内']}  外 {v['外']}")
    args.out.write_text(
        json.dumps(res, ensure_ascii=False, indent=1, default=float), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
