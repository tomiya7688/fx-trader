# {
#   "責務": {"command": "integrateコマンド。流れのCSVを読み、方針で統合して日の勝率などを表示する"},
#   "補足": ["比べる対象は、各流れの単独、等配分(選ばない)、方針による統合の3つです"]
# }
import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from fx_trader.integration.combiner import Policy, run_combiner, run_meta
from fx_trader.integration.expected_profit import CostModel, attach_costs, plan_orders
from fx_trader.integration.expected_profit_eval import DEFAULT_YEN
from fx_trader.integration.metrics import (
    block_bootstrap_win,
    daily_metrics,
    extended_metrics,
    format_row,
    recent_windows,
    required_sharpe,
)
from fx_trader.integration.review import format_review, review_run, save_review
from fx_trader.integration.sizing import daily_yen_summary
from fx_trader.integration.streams import build_book, load_streams, with_vol_regime
from fx_trader.predict.guard import count_family_trials, required_z, win_day_summary
from fx_trader.storage import Store

# 統合の最終選択で、試した数に合算する試行の種類(予測の学習・診断・先行遅行・適応・統合)
FAMILY_KINDS = ("train", "diagnose", "leadlag", "adaptive", "integrate")
# 目標の日の勝率と、試した数の補正の水準
TARGET_WIN = 0.8
ALPHA = 0.05


# {
#   "責務": {"trial_correction": "他の種類の試行と合算した試した数を数え、今回の方針を試行として保存し、補正したzを返す"},
#   "処理": [
#     "台帳(--db)の試行から、種類を問わず合算した鍵の数を数える(今回の方針を含む)",
#     "今回の方針を kind=integrate の試行として保存する(同じ鍵は重複して数えない)",
#     "Bonferroniで補正した片側のzを求める"
#   ],
#   "引数": {"db": "台帳のSQLiteのパス", "policy_key": "Policy.key()", "alpha": "偶然に採用してよい確率"},
#   "戻り値": {"trials": "試した数N(1以上)", "z": "補正したz(Nが増えると大きい)"},
#   "副作用": {"台帳": "未登録の方針の鍵なら試行を1件追加する"}
# }
def trial_correction(db: Path, policy_key: str, alpha: float = ALPHA) -> tuple[int, float]:
    store = Store(db)
    try:
        trials = store.trials()
        count = count_family_trials(trials, kinds=FAMILY_KINDS, extra=[policy_key])
        if not any(policy_key in (t.get("trial_keys") or []) for t in trials):
            store.save_trial({"kind": "integrate", "status": "ok", "trial_keys": [policy_key]})
    finally:
        store.close()
    return count, required_z(count, alpha, "bonferroni")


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
        "--method",
        default=d.method,
        choices=(
            "equal",
            "topk",
            "ebtopk",
            "select",
            "ewma",
            "hedge",
            "mv",
            "ctx",
            "adaptive",
            "multi",
            "hier",
            "pool",
            "ep",
        ),
        help="重みの方式。epは期待損益(費用後・区間・最小注文)の層",
    )
    parser.add_argument(
        "--costs",
        choices=("none", "gmo"),
        default="none",
        help="gmo: 流れの名前の銘柄(BTC/ETH/XRP/SOL/DOGE)に、GMOの実測スプレッド・レバレッジ手数料・滑りの追加費用を引く(損益に費用が入っていない流れ用)",
    )
    parser.add_argument(
        "--meta", action="store_true", help="方式そのものを統合システムが選ぶ(等配分も候補)"
    )
    parser.add_argument("--halflife", type=float, default=d.halflife_days, help="成績の半減期(日)")
    parser.add_argument(
        "--hierarchical", action="store_true", help="商品の種類ごとの予算の割合を自動で決める"
    )
    parser.add_argument(
        "--db",
        type=Path,
        default=None,
        help="台帳。試した数(他の種類と合算)で下限を補正し、方針を試行に保存",
    )
    parser.add_argument(
        "--review-out",
        type=Path,
        default=None,
        help="分析の記録の追記先(JSON行)。省略は保存しない(表示は常にする)",
    )
    parser.add_argument(
        "--gate",
        action="store_true",
        help="各流れに、未来を使わない歩進のゲート(勝てる条件の時だけ建てる)を付けてから統合する",
    )
    parser.add_argument("--json", action="store_true", help="JSONで出す")
    parser.add_argument(
        "--budget", type=float, default=None, help="日の予算(円)。指定すると統合の円の損益も出す"
    )
    parser.add_argument("--frac", type=float, default=0.1, help="--budget時の1回の割合")
    parser.add_argument("--leverage", type=float, default=2.0, help="--budget時の倍率")
    parser.add_argument(
        "--loss-cap", type=float, default=0.05, help="--budget時の日の損失上限(予算に対する割合)"
    )
    parser.add_argument("--kelly", type=float, default=0.25, help="--budget時のケリーの分数")


# {
#   "責務": {"run": "統合を実行して表示する"},
#   "引数": {"args": "解析済みの引数"},
#   "戻り値": {"code": "終了コード"}
# }
def run(args: argparse.Namespace) -> int:
    streams = load_streams(args.streams)
    if args.gate:
        from fx_trader.integration.gate_factory import gate_streams_for_integrate

        streams = gate_streams_for_integrate(streams)
    book = build_book(streams)
    if args.costs == "gmo":
        book = attach_costs(book, CostModel())
    if args.method in ("ctx", "hier"):
        book = with_vol_regime(book)
    policy = Policy(
        lookback_days=args.lookback, min_active=args.min_active, min_sharpe=args.min_sharpe,
        max_weight=args.max_weight, group_cap=args.group_cap, vol_target_bp=args.vol_target,
        abstain_lookback=args.abstain_lookback, warmup_days=args.warmup, method=args.method, hierarchical=args.hierarchical,
        halflife_days=args.halflife,
        # 期待損益の層: 1回の建玉の総額(円)。最小注文に届かない流れを外して配り直す
        ep_notional_jpy=args.frac * args.leverage * (args.budget or DEFAULT_YEN["budget"]),
    )  # fmt: skip
    res = run_meta(book, policy)[0] if args.meta else run_combiner(book, policy)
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
    out["integrated_extended"] = extended_metrics(res.pnl[res.active])
    yen_cfg = {
        "budget": args.budget or DEFAULT_YEN["budget"], "frac": args.frac, "lev": args.leverage, "cap": args.loss_cap,
    }  # fmt: skip
    record = review_run(
        book, res, policy.key(), int(__import__("time").time() * 1000), policy, yen_cfg
    )
    out["review"] = record
    if args.review_out:
        save_review(record, args.review_out)
    out["required_sharpe_80"] = required_sharpe(0.8)
    if args.budget is not None:
        out["yen"] = daily_yen_summary(
            res.pnl,
            res.active & warm,
            args.budget,
            args.frac,
            args.leverage,
            args.loss_cap,
            args.kelly,
        )
    # 判定の正本は guard.win_day_summary(取引のない日も分母に入れる)。試した数で補正したzを使う
    z, trials = 1.645, None
    if args.db is not None:
        trials, z = trial_correction(args.db, policy.key())
        out["trials"] = trials
    out["integrated"]["guard"] = win_day_summary(res.pnl[warm], TARGET_WIN, z)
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
    g = out["integrated"]["guard"]
    lower = "-" if g["wilson_lower"] is None else f"{g['wilson_lower'] * 100:.0f}%"
    note = "" if trials is None else f"、試した数{trials}で補正"
    print(
        f"[判定の正本] 全日の日勝率の下限(Wilson{note}): {lower}  目標{TARGET_WIN:.0%}到達: {g['meets_target']}"
    )
    ex = out["integrated_extended"]
    if ex:
        print(
            "  [統合・追加の指標] "
            + " ".join(
                f"{k}={v:.2f}" if isinstance(v, float) else f"{k}={v}" for k, v in ex.items()
            )
        )
    if "yen" in out:
        y = out["yen"]
        print(
            f"  [円の損益 予算{args.budget:,.0f}円] 合計{y['total']:+,.0f} 日平均{y['mean_day']:+,.0f} "
            f"日勝率{y['win'] * 100:.0f}%(下限{y['win_low'] * 100:.0f}%) シャープ{y['sharpe']:+.2f} "
            f"最悪{y['worst']:+,.0f} DD{y['maxdd']:,.0f} 破産{y['ruin'] * 100:.0f}% "
            f"前半{y['first_half']:+,.0f} 後半{y['second_half']:+,.0f} 直近{y['recent']:+,.0f}"
        )
    for line in format_review(record):
        print(line)
    if args.method == "ep" or args.meta:
        ep_policy = replace(policy, method="ep")
        for o in plan_orders(book, ep_policy, yen_cfg["budget"], args.frac, args.leverage)[:5]:
            print(
                f"[次の日の注文計画] {o['stream']}: {o['action']} 建玉{o['notional_jpy']:,.0f}円 期待{o['expected_bp']:+.1f}bp"
                f"(下限{o['lower_bp']:+.1f}) 期待損益{o['expected_yen']:+,.0f}円 理由:{o['reason']}"
            )
    print(f"80%に必要な日シャープ(正規近似): {out['required_sharpe_80']:.2f}  方針: {policy.key()}")
    return 0
