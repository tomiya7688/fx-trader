# ruff: noqa: E501
# {
#   "責務": {"command": "analyzeコマンド。取引のCSV(--trades)か予測のnpz(--pred)を読み、日本語の文章またはJSONで分析を出す"},
#   "補足": ["取引CSVの列は data.load_trades_csv、npzの列は data.load_pred_npz を参照"]
# }
import argparse
import json
from pathlib import Path

from fx_trader.analysis.data import horizon_from_name, load_events, load_pred_npz, load_trades_csv
from fx_trader.analysis.report import (
    Options,
    analyze_pred,
    analyze_trades,
    format_pred,
    format_trades,
    sanitize,
)


# {
#   "責務": {"add_arguments": "analyzeの引数を登録する"},
#   "引数": {"parser": "サブコマンドのパーサ"}
# }
def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--trades", type=Path, default=None, help="取引のCSV(ts_ms/ts_s, sym, pnl_bp ほか)"
    )
    parser.add_argument(
        "--pred", type=Path, default=None, help="予測のnpz(Y, T, S と logit, gbm など)"
    )
    parser.add_argument("--methods", default=None, help="npzで使う列。カンマ区切り(省略は全部)")
    parser.add_argument(
        "--coverage", type=float, default=0.1, help="予測から取引を作る自信の上位割合"
    )
    parser.add_argument("--cost-bp", type=float, default=2.0, help="予測から作る取引の往復費用bp")
    parser.add_argument(
        "--horizon-min",
        type=float,
        default=None,
        help="先の時間幅(分)。省略はファイル名の末尾の数×5",
    )
    parser.add_argument(
        "--events", type=Path, default=None, help="イベント時刻のファイル(1行1つ、秒かミリ秒)"
    )
    parser.add_argument("--event-window-min", type=float, default=60.0, help="イベント前後の窓(分)")
    parser.add_argument("--lag", type=float, default=None, help="取引CSVのlag列から主分析に使う値")
    parser.add_argument("--min-n", type=int, default=30, help="場面を検定する最小件数")
    parser.add_argument("--tried", type=int, default=1, help="試した数(Bonferroni補正)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--json", action="store_true", help="JSONで標準出力に出す")
    parser.add_argument("--json-out", type=Path, default=None, help="JSONの書き出し先")


# {
#   "責務": {"run": "analyzeを実行して表示する"},
#   "引数": {"args": "解析済みの引数"},
#   "戻り値": {"code": "終了コード。入力が無い・両方ある時は2"}
# }
def run(args: argparse.Namespace) -> int:
    if bool(args.trades) == bool(args.pred):
        print("--trades か --pred のどちらか一方を指定してください")
        return 2
    events = load_events(args.events) if args.events else None
    opt = Options(coverage=args.coverage, cost_bp=args.cost_bp, min_n=args.min_n, tried=args.tried,
                  event_window_min=args.event_window_min, lag=args.lag, seed=args.seed)  # fmt: skip
    lines, result = [], {}
    if args.trades:
        tr = load_trades_csv(args.trades)
        if events is not None and tr.time_resolved:
            from fx_trader.analysis.data import event_offset_min

            tr.extra["event_min"] = event_offset_min(tr.ts_ms, events)
        result = analyze_trades(tr, opt)
        lines = format_trades(result, f"取引の分析: {args.trades.name}")
    else:
        opt.horizon_min = args.horizon_min if args.horizon_min else horizon_from_name(args.pred)
        names = args.methods.split(",") if args.methods else None
        for ps in load_pred_npz(args.pred, names):
            r = analyze_pred(ps, opt, events)
            result[ps.name] = r
            lines += format_pred(
                r["pred"], f"{args.pred.name} / {ps.name} (先{opt.horizon_min:g}分)"
            )
            lines += (
                [""]
                + format_trades(r["trades"], f"{ps.name} 自信上位{opt.coverage * 100:g}%の取引")
                + [""]
            )
    data = sanitize(result)
    if args.json_out:
        args.json_out.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(data, ensure_ascii=False, indent=2) if args.json else "\n".join(lines))
    return 0
