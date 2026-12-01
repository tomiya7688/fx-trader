# {
#   "責務": {"command": "integrateコマンド。流れのCSVを読み、方針で統合して日の勝率などを表示する"},
#   "補足": ["比べる対象は、各流れの単独、等配分(選ばない)、方針による統合の3つです"]
# }
import argparse
import json
from pathlib import Path

import numpy as np

from fx_trader.integration.combiner import Policy, run_combiner
from fx_trader.integration.metrics import (
    block_bootstrap_win,
    daily_metrics,
    format_row,
    recent_windows,
    required_sharpe,
)
from fx_trader.integration.streams import build_book, load_streams, with_vol_regime


# {
#   "責務": {"add_arguments": "integrateの引数を登録する"},
#   "引数": {"parser": "サブコマンドのパーサ"}
# }
def add_arguments(parser: argparse.ArgumentParser) -> None:
    d = Policy()
    parser.add_argument("--streams", required=True, type=Path, help="流れのCSV")
    parser.add_argument("--lookback", type=int, default=d.lookback_days, help="成績を見る日数")
    parser.add_argument("--min-active", type=int, default=d.min_active, help="選ぶ稼働日数")
    parser.add_argument("--min-sharpe", type=float, default=d.min_sharpe, help="選ぶ日のシャープ")
    parser.add_argument("--max-weight", type=float, default=d.max_weight, help="1流れの上限")
    parser.add_argument("--group-cap", type=float, default=d.group_cap, help="仲間の上限")
    parser.add_argument("--vol-target", type=float, default=None, help="合算の日の標準偏差(bp)")
    parser.add_argument("--abstain-lookback", type=int, default=d.abstain_lookback)
    parser.add_argument("--warmup", type=int, default=d.warmup_days)
    parser.add_argument(
        "--method", default=d.method, choices=("select", "ewma", "hedge", "mv", "ctx")
    )
    parser.add_argument("--halflife", type=float, default=d.halflife_days, help="成績の半減期(日)")
    parser.add_argument(
        "--hierarchical", action="store_true", help="商品の種類ごとの予算の割合を自動で決める"
    )
    parser.add_argument("--json", action="store_true", help="JSONで出す")


# {
#   "責務": {"run": "統合を実行して表示する"},
#   "引数": {"args": "解析済みの引数"},
#   "戻り値": {"code": "終了コード"}
# }
def run(args: argparse.Namespace) -> int:
    streams = load_streams(args.streams)
    book = build_book(streams)
    if args.method == "ctx":
        book = with_vol_regime(book)
    policy = Policy(
        lookback_days=args.lookback, min_active=args.min_active, min_sharpe=args.min_sharpe,
        max_weight=args.max_weight, group_cap=args.group_cap, vol_target_bp=args.vol_target,
        abstain_lookback=args.abstain_lookback, warmup_days=args.warmup, method=args.method, hierarchical=args.hierarchical,
        halflife_days=args.halflife,
    )  # fmt: skip
    res = run_combiner(book, policy)
    warm = np.arange(len(book.days)) >= policy.warmup_days
    out = {"policy": policy.key(), "streams": {}}
    for j, name in enumerate(book.names):
        out["streams"][name] = daily_metrics(book.pnl[warm, j], book.active[warm, j])
    n_active = np.maximum(book.active.sum(1), 1)
    eq_active = book.active.any(1) & warm
    out["equal_weight"] = daily_metrics(
        (book.pnl.sum(1) / n_active)[eq_active], eq_active[eq_active]
    )
    out["integrated"] = daily_metrics(res.pnl[res.active], res.active[res.active])
    out["integrated"]["abstain_days"] = int((~res.active & warm).sum())
    x = res.pnl[res.active]
    if len(x) >= 10:
        out["integrated"]["win_bootstrap_90"] = block_bootstrap_win(x)
    out["required_sharpe_80"] = required_sharpe(0.8)
    if args.json:
        print(json.dumps(out, ensure_ascii=False, indent=2))
        return 0
    for name, m in out["streams"].items():
        print(format_row(f"[単独] {name}", m))
    print(format_row("[等配分]", out["equal_weight"]))
    print(format_row("[統合]", out["integrated"]))
    for name, m in recent_windows(res.pnl, res.active).items():
        print(format_row(f"  [統合・{name}]", m))
    if "win_bootstrap_90" in out["integrated"]:
        lo, hi = out["integrated"]["win_bootstrap_90"]
        print(f"統合の日勝率の90%区間(5日ブロック再抽出): {lo * 100:.0f}〜{hi * 100:.0f}%")
    print(f"80%に必要な日シャープ(正規近似): {out['required_sharpe_80']:.2f}  方針: {policy.key()}")
    return 0
