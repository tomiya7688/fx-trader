"""昇格の登録台帳へ、版・試行・確認期間・日次の列を登録し、台帳の現在の内容を一覧で出します。

使い方(リポジトリの直下で実行):
  .venv/Scripts/python.exe scripts/ops/promotion_register.py version --symbol USDJPY --content-file design.json
  .venv/Scripts/python.exe scripts/ops/promotion_register.py version --symbol USDJPY --model <版の名前> --models-root data/models
  .venv/Scripts/python.exe scripts/ops/promotion_register.py model --symbol USDJPY --models-root data/models
  .venv/Scripts/python.exe scripts/ops/promotion_register.py trial --key USDJPY/H1/ma --version <版ID> --sharpe 0.42
  .venv/Scripts/python.exe scripts/ops/promotion_register.py holdout --symbol USDJPY --version <版ID> --period h1 --first-day 20300 --last-day 20320
  .venv/Scripts/python.exe scripts/ops/promotion_register.py series --symbol USDJPY --version <版ID> --file series.csv
  .venv/Scripts/python.exe scripts/ops/promotion_register.py list

台帳の場所は --ledger で指定します。省略時は config/default.toml の db_path の親にある promotion_ledger.jsonl です(runtime/app.py と同じ)。
確認期間の始めの日は、今日の取引日の番号より後でなければ登録できません(結果を見る前に固定するため)。
日次の列は、歩進検証の各日の費用の後の円です。CSVは見出しが date,yen、JSONは {"date": "YYYY-MM-DD", "yen": 数} の配列です。
日付は取引日(日本時間7時区切り)の日付です。今日以降、2026-08-29以降、重複は拒否します。一度だけ書け、上書きできません。
確認期間の使用(claim)は運用モードの承認の判定が行うため、この道具では行いません。
終了コード: 0 は成功、1 は台帳の拒否(LedgerError)、2 は入力の誤り。価格データは読みません。
設計: docs/features/symbol-promotion.md
"""

import argparse
import csv
import io
import json
import sys
import time
import tomllib
from collections.abc import Sequence
from datetime import date
from pathlib import Path

from fx_trader.ledger.journal import load
from fx_trader.ledger.records import ACCOUNT_MAIN, ModeChange
from fx_trader.modes.criteria import date_of_day, day_of_date
from fx_trader.modes.promotion_ledger import (
    KIND_CLAIM,
    KIND_HOLDOUT,
    KIND_SERIES,
    KIND_TRIAL,
    KIND_VERSION,
    LedgerError,
    PromotionLedger,
    design_of,
    ledger_version_of,
)
from fx_trader.modes.rules import day_of
from fx_trader.modes.state import changes_for, restore
from fx_trader.predict.registry import load_meta
from fx_trader.storage import Store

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
    db = default_db_path(config)
    return db.parent / LEDGER_NAME


# {
#   "責務": {"default_db_path": "設定ファイルの記録の保存先を、リポジトリからの絶対パスにする"},
#   "引数": {"config": "設定ファイル"},
#   "戻り値": {"db": "記録の保存先のパス"}
# }
def default_db_path(config: Path) -> Path:
    db = Path(tomllib.loads(config.read_text(encoding="utf-8"))["db_path"])
    if not db.is_absolute():
        db = ROOT / db
    return db


# {
#   "責務": {"load_mode_changes": "記録からモード変更の記録を、追加された順に読む"},
#   "引数": {"db": "記録の保存先"},
#   "戻り値": {"changes": "モード変更の記録の一覧"}
# }
def load_mode_changes(db: Path) -> list[ModeChange]:
    with Store(db) as store:
        return load(store, ModeChange)


# {
#   "責務": {"fixed_model_name": "口座の運用モードが今固定している、模型の版の名前を返す"},
#   "処理": ["記録を口座ごとに絞って状態に当てはめ、銘柄の固定した版を読む(全体の固定と銘柄の固定の新しい方)"],
#   "引数": {"changes": "モード変更の記録", "account": "口座の識別子", "symbol": "銘柄"},
#   "戻り値": {"name": "版の名前。固定していなければNone"}
# }
def fixed_model_name(changes: Sequence[ModeChange], account: str, symbol: str) -> str | None:
    return restore(changes_for(changes, account)).model_of(symbol)[1]


# {
#   "責務": {"read_series": "日次の列のファイル(CSVかJSON)を、(取引日の番号, 円)の一覧にする"},
#   "処理": [
#     "拡張子が.csvなら見出し date,yen の表、.jsonなら date と yen を持つオブジェクトの配列として読む",
#     "日付は YYYY-MM-DD を取引日の番号にする"
#   ],
#   "引数": {"path": "ファイル"},
#   "戻り値": {"rows": "(取引日の番号, 円)の一覧"},
#   "エラー": {"ValueError": "拡張子、見出し、行、日付、円の形が違う", "OSError": "読めない"}
# }
def read_series(path: Path) -> list[tuple[int, float]]:
    text = path.read_text(encoding="utf-8-sig")
    suffix = path.suffix.lower()
    if suffix == ".csv":
        table = list(csv.reader(io.StringIO(text)))
        if not table or table[0] != ["date", "yen"]:
            raise ValueError("CSVの見出しは date,yen にします")
        items = []
        for row in table[1:]:
            if not row:
                continue
            if len(row) != 2:
                raise ValueError(f"CSVの行は date,yen の2列にします: {row}")
            items.append((row[0], float(row[1])))
    elif suffix == ".json":
        data = json.loads(text)
        if not isinstance(data, list) or not all(
            isinstance(item, dict) and set(item) == {"date", "yen"} for item in data
        ):
            raise ValueError('JSONは {"date": ..., "yen": ...} の配列にします')
        items = [(item["date"], item["yen"]) for item in data]
    else:
        raise ValueError("日次の列のファイルは .csv か .json にします")
    rows = []
    for day, yen in items:
        if not isinstance(day, str):
            raise ValueError(f"日付は YYYY-MM-DD の文字にします: {day!r}")
        rows.append((day_of_date(date.fromisoformat(day)), yen))
    return rows


# {
#   "責務": {"build_parser": "道具のコマンドの引数の型を作る"},
#   "処理": ["version・model・trial・holdout・series・list の小命令と、それぞれの引数を登録する"],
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
    source = version.add_mutually_exclusive_group(required=True)
    source.add_argument("--content-file", type=Path, help="設計の内容のJSONファイル")
    source.add_argument("--model", help="模型の版の名前。その模型の情報から設計の内容を作る")
    version.add_argument(
        "--models-root", type=Path, default=None, help="模型の保存先(--model の時に必要)"
    )

    model = sub.add_parser(
        "model", help="運用モードが今固定している版の版IDを出す(登録と判定で同じID)"
    )
    model.add_argument("--symbol", required=True, help="銘柄")
    model.add_argument("--models-root", type=Path, required=True, help="模型の保存先")
    model.add_argument("--db", type=Path, default=None, help="記録の保存先(省略時は db_path)")
    model.add_argument("--account", default=ACCOUNT_MAIN, help="口座の識別子")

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

    series = sub.add_parser("series", help="版の日次の列(歩進検証の円)を一度だけ登録する")
    series.add_argument("--symbol", required=True, help="銘柄")
    series.add_argument("--version", required=True, help="版ID")
    series.add_argument("--file", required=True, type=Path, help="CSVかJSONの日付と円")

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
    if kind == KIND_SERIES:
        days = record["days"]
        first, last = date_of_day(days[0][0]), date_of_day(days[-1][0])
        return (
            f"日次列 {record['symbol']} 版={record['version']} 件数={len(days)} "
            f"日付 {first}〜{last}"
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
            if args.model is not None:
                # 模型の情報から設計の内容を作る。判定が使うのと同じ関数なので版IDが一致する
                if args.models_root is None:
                    print("--model には --models-root が必要です", file=sys.stderr)
                    return EXIT_INPUT
                meta = load_meta(args.models_root, args.model)
                if meta.get("symbol") != args.symbol:
                    print(
                        f"銘柄が模型と違います: 指定={args.symbol} 模型={meta.get('symbol')}",
                        file=sys.stderr,
                    )
                    return EXIT_INPUT
                content = design_of(meta)
            else:
                content = json.loads(args.content_file.read_text(encoding="utf-8"))
                if not isinstance(content, dict):
                    print("設計の内容はJSONのオブジェクトにします", file=sys.stderr)
                    return EXIT_INPUT
            print(ledger.register_version(args.symbol, content))
        elif args.command == "model":
            # 今の運用モードが固定している版を、記録から読んでその版IDを出す(登録はしない)
            db = args.db if args.db is not None else default_db_path(CONFIG)
            name = fixed_model_name(load_mode_changes(db), args.account, args.symbol)
            if name is None:
                print(f"{args.symbol}は、運用モードで版が固定されていません", file=sys.stderr)
                return EXIT_INPUT
            print(ledger_version_of(load_meta(args.models_root, name)))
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
        elif args.command == "series":
            ledger.register_series(args.symbol, args.version, read_series(args.file), today)
            print("日次の列を登録しました")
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
