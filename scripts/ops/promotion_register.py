"""昇格の登録台帳へ、版・試行・確認期間を登録し、台帳の現在の内容を一覧で出します。

使い方(リポジトリの直下で実行):
  .venv/Scripts/python.exe scripts/ops/promotion_register.py version --symbol USDJPY --content-file design.json
  .venv/Scripts/python.exe scripts/ops/promotion_register.py trial --key USDJPY/H1/ma --version <版ID> --sharpe 0.42
  .venv/Scripts/python.exe scripts/ops/promotion_register.py holdout --symbol USDJPY --version <版ID> --period h1 --first-day 20300 --last-day 20320
  .venv/Scripts/python.exe scripts/ops/promotion_register.py list

台帳の場所は --ledger で指定します。省略時は config/default.toml の db_path の親にある promotion_ledger.jsonl です(runtime/app.py と同じ)。
確認期間の始めの日は、今日の取引日の番号より後でなければ登録できません(結果を見る前に固定するため)。
確認期間の使用(claim)は運用モードの承認の判定が行うため、この道具では行いません。
終了コード: 0 は成功、1 は台帳の拒否(LedgerError)、2 は入力の誤り。価格データは読みません。
設計: docs/features/symbol-promotion.md
"""

import argparse
import json
import sys
import time
import tomllib
from collections.abc import Sequence
from pathlib import Path

from fx_trader.modes.promotion_ledger import (
    KIND_CLAIM,
    KIND_HOLDOUT,
    KIND_TRIAL,
    KIND_VERSION,
    LedgerError,
    PromotionLedger,
)
from fx_trader.modes.rules import day_of

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "config" / "default.toml"
LEDGER_NAME = "promotion_ledger.jsonl"
EXIT_OK = 0
EXIT_REJECTED = 1
EXIT_INPUT = 2


# {
#   "責務": {"default_ledger_path": "既定の台帳の場所を、設定の db_path の親フォルダから作る"},
#   "処理": [
#     "設定ファイルを読み、db_path を取り出す",
#     "相対パスならリポジトリの直下からの場所にする",
#     "その親フォルダの promotion_ledger.jsonl を返す"
#   ],
#   "引数": {"config": "設定ファイルの場所"},
#   "戻り値": {"path": "台帳の場所"},
#   "エラー": {"KeyError": "設定に db_path が無い"}
# }
def default_ledger_path(config: Path) -> Path:
    db = Path(tomllib.loads(config.read_text(encoding="utf-8"))["db_path"])
    if not db.is_absolute():
        db = ROOT / db
    return db.parent / LEDGER_NAME


# {
#   "責務": {"build_parser": "道具のコマンドの引数の型を作る"},
#   "処理": ["version・trial・holdout・list の4つの小命令と、それぞれの引数を登録する"],
#   "戻り値": {"parser": "引数の解析器"}
# }
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="昇格の登録台帳へ登録し、内容を一覧で出します")
    parser.add_argument(
        "--ledger", type=Path, default=None, help="台帳の場所(省略時は設定の db_path の親)"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    version = sub.add_parser("version", help="設計の内容を版として登録し、版IDを出す")
    version.add_argument("--symbol", required=True, help="銘柄")
    version.add_argument(
        "--content-file", type=Path, required=True, help="設計の内容のJSONファイル"
    )

    trial = sub.add_parser("trial", help="試行のシャープを1件登録する")
    trial.add_argument("--key", required=True, help="銘柄・足・予想の型・手法の組み合わせ")
    trial.add_argument("--version", required=True, help="版ID")
    trial.add_argument("--sharpe", required=True, type=float, help="試行のシャープ")

    holdout = sub.add_parser("holdout", help="確認期間を判定の前に登録する")
    holdout.add_argument("--symbol", required=True, help="銘柄")
    holdout.add_argument("--version", required=True, help="版ID")
    holdout.add_argument("--period", required=True, help="確認期間ID")
    holdout.add_argument(
        "--first-day", required=True, type=int, help="始めの取引日の番号(今日より後)"
    )
    holdout.add_argument("--last-day", required=True, type=int, help="終わりの取引日の番号")

    sub.add_parser("list", help="台帳の現在の内容と今日の取引日の番号を出す")
    return parser


# {
#   "責務": {"describe": "台帳の1件を、人が読める1行の文にする"},
#   "引数": {"record": "台帳の記録"},
#   "戻り値": {"line": "1行の文"}
# }
def describe(record: dict) -> str:
    kind = record["kind"]
    if kind == KIND_VERSION:
        return f"版 {record['version']} 銘柄={record['symbol']}"
    if kind == KIND_TRIAL:
        return f"試行 鍵={record['key']} 版={record['version']} シャープ={record['sharpe']}"
    if kind == KIND_HOLDOUT:
        return (
            f"確認期間 {record['symbol']} 版={record['version']} 期間={record['period']} "
            f"取引日 {record['first_day']}〜{record['last_day']}"
        )
    if kind == KIND_CLAIM:
        return f"使用 {record['symbol']} 版={record['version']} 期間={record['period']}"
    return json.dumps(record, ensure_ascii=False, sort_keys=True)


# {
#   "責務": {"run": "コマンドの引数に従って台帳へ登録するか、一覧を出す"},
#   "処理": [
#     "台帳の場所を決める(--ledger が無ければ既定)",
#     "確認期間は、始めの日が今日の取引日の番号より後の時だけ登録へ進める",
#     "登録の結果、または台帳の一覧を標準出力へ出す"
#   ],
#   "引数": {"argv": "コマンドの引数(Noneなら実行時の引数)", "now_ms": "現在時刻のエポックミリ秒(Noneなら今)"},
#   "戻り値": {"code": "終了コード(0成功、1台帳の拒否、2入力の誤り)"},
#   "副作用": {"ファイル": "台帳に登録の記録を1件追記する(list では書かない)"},
#   "エラー": {"LedgerError": "台帳の拒否は表示して終了コード1にする"}
# }
def run(argv: Sequence[str] | None = None, now_ms: int | None = None) -> int:
    args = build_parser().parse_args(argv)
    ledger_path = args.ledger if args.ledger is not None else default_ledger_path(CONFIG)
    ledger = PromotionLedger(ledger_path)
    now = int(time.time() * 1000) if now_ms is None else now_ms
    today = day_of(now)
    try:
        if args.command == "version":
            content = json.loads(args.content_file.read_text(encoding="utf-8"))
            if not isinstance(content, dict):
                print("設計の内容はJSONのオブジェクトにします", file=sys.stderr)
                return EXIT_INPUT
            print(ledger.register_version(args.symbol, content))
        elif args.command == "trial":
            ledger.register_trial(args.key, args.version, args.sharpe)
            print("試行を登録しました")
        elif args.command == "holdout":
            if args.first_day <= today:
                print(
                    f"始めの日{args.first_day}は今日の取引日{today}以前です。確認期間は未来の日から登録します",
                    file=sys.stderr,
                )
                return EXIT_INPUT
            ledger.register_holdout(
                args.symbol, args.version, args.period, args.first_day, args.last_day
            )
            print("確認期間を登録しました")
        else:
            print(f"今日の取引日の番号: {today}")
            for record in ledger.read():
                print(describe(record))
    except LedgerError as error:
        print(f"台帳の拒否: {error}", file=sys.stderr)
        return EXIT_REJECTED
    except (ValueError, OSError, json.JSONDecodeError) as error:
        print(f"入力の誤り: {error}", file=sys.stderr)
        return EXIT_INPUT
    return EXIT_OK


# {
#   "責務": {"main": "コマンドの入口。終了コードを返す"},
#   "引数": {"argv": "コマンドの引数(Noneなら実行時の引数)"},
#   "戻り値": {"code": "終了コード"}
# }
def main(argv: Sequence[str] | None = None) -> int:
    return run(argv)


if __name__ == "__main__":
    sys.exit(main())
