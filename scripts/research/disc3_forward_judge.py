"""3規則の局面別の仮説を、前向きの取引だけで判定する。

版1の基準は forward_judge.py に固定。版2は forward_judge_v2.py と config/disc3_judge_v2.toml に固定し、
開始日より後の取引だけを、決めた取引日に1回だけ見ます。

入力: results/discovery/disc3_trades.csv(disc3_forward_run.py の出力。期間=前向きだけ使う)。
出力: 標準出力と results/discovery/disc3_forward_judge.json(版1)、disc3_forward_judge_v2.json(版2)。
"""

import argparse
import json
from pathlib import Path

import pandas as pd

from fx_trader.discovery import forward_judge_v2 as v2
from fx_trader.discovery.forward_judge import HYPOTHESES, judge_rule


# {
#   "責務": {"main": "前向きの取引を読み、規則ごとの局面の仮説の判定を表示して保存する"},
#   "処理": ["前向きかつ遅れ5分だけを抜く", "規則ごとに版1で判定して保存", "版2は正本の費用の後の値で判定し、前に見た結果を保ったまま保存"],
#   "引数": [],
#   "戻り値": []
# }
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trades", type=Path, default=Path("results/discovery/disc3_trades.csv"))
    ap.add_argument("--delay", default="5分")
    ap.add_argument("--out", type=Path, default=Path("results/discovery/disc3_forward_judge.json"))
    ap.add_argument("--config-v2", type=Path, default=Path("config/disc3_judge_v2.toml"))
    ap.add_argument(
        "--out-v2", type=Path, default=Path("results/discovery/disc3_forward_judge_v2.json")
    )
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

    cfg = v2.load_config(args.config_v2)
    old = json.loads(args.out_v2.read_text(encoding="utf-8")) if args.out_v2.exists() else {}
    canon = v2.with_canonical(fwd)
    canon = canon.assign(net=canon["net_canonical"])
    res2 = {r: v2.judge_v2(canon, r, cfg, previous=old.get(r)) for r in HYPOTHESES}
    for r, w in res2.items():
        days, nxt = w["仮説の局面の取引日"], w["次に見る取引日"]
        print(f"版2 {r} {w['state']} 局面の取引日{days} 次に見る{nxt}")
    args.out_v2.write_text(
        json.dumps(res2, ensure_ascii=False, indent=1, default=float), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
