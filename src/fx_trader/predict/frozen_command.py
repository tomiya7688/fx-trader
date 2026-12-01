# {
#   "責務": {"frozen_command": "verify-frozen。固定した版を、決めた日以降の価格で確かめて表示する"},
#   "補足": [
#     "計算は frozen_check にあります。ここは引数と表示だけです",
#     "価格の保存先と模型の保存先は、他のコマンドと同じ場所を読みます。何も書きません",
#     "予測の設定(--predict-config)は、全体の引数を使います。費用は版に保存した値です"
#   ]
# }
import argparse
import json
import sys
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from fx_trader.predict.frozen_check import (
    FROZEN_START_MS,
    FROZEN_VERSION,
    JUDGE_TRADES,
    STATUS_INTERIM,
    FrozenCheckError,
    run_frozen_check,
)
from fx_trader.predict.registry import ModelMismatch

_JST = timezone(timedelta(hours=9))


# {
#   "責務": {"add_parser": "verify-frozen のコマンドと引数を登録する"},
#   "引数": {"subparsers": "argparseのサブコマンドの登録先"},
#   "戻り値": {"parser": "登録したコマンドの引数の定義"},
#   "補足": ["--startは日本時間の日付(YYYY-MM-DD)。既定は固定した2026-12-02"]
# }
def add_parser(subparsers: Any) -> argparse.ArgumentParser:
    parser = subparsers.add_parser(
        "verify-frozen", help="固定した版を、決めた日以降の価格で確かめる(250件で1回判定)"
    )
    parser.add_argument("--version", default=FROZEN_VERSION, help="確かめる版")
    parser.add_argument(
        "--start",
        default=FROZEN_START_MS_TEXT,
        help="確かめに使う価格の開始(日本時間の日付)。固定した開始より前は使えません",
    )
    parser.add_argument("--json", metavar="パス", help="結果を保存するJSONファイル。-は標準出力")
    parser.set_defaults(run=_verify_frozen)
    return parser


# {
#   "責務": {"_start_ms": "日本時間の日付の文字から、その日の0時のUTCエポックミリ秒を返す"},
#   "引数": {"text": "YYYY-MM-DD"},
#   "戻り値": {"start_ms": "ミリ秒"},
#   "エラー": {"ValueError": "日付の形が違う"}
# }
def _start_ms(text: str) -> int:
    day = datetime.strptime(text, "%Y-%m-%d").replace(tzinfo=_JST)
    return int(day.astimezone(UTC).timestamp() * 1000)


# 引数の既定の日付(固定した開始を日本時間で表す)
FROZEN_START_MS_TEXT = (
    datetime.fromtimestamp(FROZEN_START_MS / 1000, tz=UTC).astimezone(_JST).strftime("%Y-%m-%d")
)


# {
#   "責務": {"_fmt": "値を桁区切りで表示し、ない値は「なし」にする"},
#   "引数": {"value": "値かNone", "spec": "書式", "unit": "単位"},
#   "戻り値": {"text": "表示する文字"}
# }
def _fmt(value: float | None, spec: str, unit: str = "") -> str:
    return "なし" if value is None else f"{value:{spec}}{unit}"


# {
#   "責務": {"render_frozen": "確かめの結果を、表示する文にする"},
#   "処理": ["状態、件数、損益、日の成績を並べる。途中の場合は判定に使わないと明記する"],
#   "引数": {"result": "run_frozen_checkの結果"},
#   "戻り値": {"text": "表示する文"}
# }
def render_frozen(result: dict[str, Any]) -> str:
    lines = [
        f"版: {result['version']}",
        f"状態: {result['status']}",
        f"取引: {result['trades']}件(判定は{result['judge_trades']}件で1回。"
        f"今ある終えた取引は{result['all_trades']}件、未決済は{result['open_trades']}件)",
        f"費用後の損益の合計: {_fmt(result['total_bp'], '+,.1f', 'bp')}、"
        f"1取引の平均 {_fmt(result['mean_trade_bp'], '+,.2f', 'bp')}",
        f"日: {result['days']}日、1日の平均 {_fmt(result['daily_mean_bp'], '+,.2f', 'bp')}、"
        f"日のt値 {_fmt(result['daily_t'], '.2f')}(通過は{result['pass_t']:g}以上)",
        f"勝ちの日 {_fmt(result['win_day_ratio'], '.1%')}、"
        f"最大の下落 {_fmt(result['max_drawdown_bp'], ',.1f', 'bp')}、"
        f"最悪の日 {_fmt(result['worst_day_bp'], '+,.1f', 'bp')}",
    ]
    if result["status"] == STATUS_INTERIM:
        lines.append(
            f"注意: 取引が{JUDGE_TRADES}件に届くまでの値は、判定に使いません。"
            "通過しても採用の基準は別に満たす必要があります"
        )
    return "\n".join(lines)


# {
#   "責務": {"_verify_frozen": "固定した版を確かめ、結果を表示する"},
#   "処理": ["引数から開始を決め、確かめを実行して表示し、--jsonがあれば書く"],
#   "引数": {
#     "context": "実行の情報(設定、データのフォルダ、現在時刻)",
#     "args": "version、start、json"
#   },
#   "戻り値": {"code": "成功は0、確かめられなければ1"},
#   "副作用": {"ファイル": "--jsonのファイルを書く"}
# }
def _verify_frozen(context: Any, args: argparse.Namespace) -> int:
    from fx_trader.equities import build_exchanges
    from fx_trader.macro import macro_store
    from fx_trader.storage import Store

    try:
        start_ms = _start_ms(args.start)
    except ValueError:
        print("--start は YYYY-MM-DD の形で指定します", file=sys.stderr)
        return 1
    try:
        with (
            Store(context.config.db_path) as store,
            macro_store(context.config.yahoo_aux_db_path) as macro,
        ):
            result = run_frozen_check(
                store,
                context.data_dir / "models",
                args.version,
                start_ms,
                context.now_ms(),
                exchanges=build_exchanges(context.config),
                macro_store=macro,
            )
    except (FrozenCheckError, ModelMismatch, FileNotFoundError, ValueError) as error:
        print(f"確かめられません: {error}", file=sys.stderr)
        return 1
    print(render_frozen(result))
    if args.json == "-":
        print(json.dumps(result, ensure_ascii=False, indent=2))
    elif args.json:
        Path(args.json).write_text(json.dumps(result, ensure_ascii=False, indent=2), "utf-8")
        print(f"JSON: {args.json}")
    return 0
