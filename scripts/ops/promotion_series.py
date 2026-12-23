"""版を固定した歩進検証の日次の列(費用の後の円)を作り、CSVに書きます。

使い方(リポジトリの直下で実行):
  .venv/Scripts/python.exe scripts/ops/promotion_series.py --model <版の名前> --out series.csv

価格の保存先は読み取り専用で開きます。台帳には書きません。登録は promotion_register.py の
version と series で行います。終了コード: 0 は成功、2 は対応していない版か入力の誤り。
設計: docs/features/symbol-promotion.md
"""

import argparse
import sys
import time
from collections.abc import Sequence
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path

from fx_trader.config import load_config
from fx_trader.modes.rules import day_of
from fx_trader.predict.config import load_predict_config
from fx_trader.predict.registry import load_meta
from fx_trader.runtime.accounts import load_accounts_config
from fx_trader.runtime.version_series import build_series, write_csv
from fx_trader.storage import Store
from fx_trader.trading.risk import RiskConfig

ROOT = Path(__file__).resolve().parents[2]
# 元手(要件22)
CAPITAL_YEN = 100_000.0


# {
#   "責務": {"main": "引数の版の日次の列を作り、CSVに書いて、版IDと件数を表示する"},
#   "処理": [
#     "設定、版の情報、口座のリスクの設定を読む。元手は10万円にする",
#     "列を作って書き、版ID、日数、取引数、合計の円、判定の理由の件数を表示する"
#   ],
#   "引数": {"argv": "コマンドの引数。Noneは起動時の引数"},
#   "戻り値": {"code": "終了コード。0は成功、2は対応していない版か入力の誤り"}
# }
def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="版を固定した歩進検証の日次の円の列を作る")
    parser.add_argument("--model", required=True, help="模型の版の名前")
    parser.add_argument("--out", required=True, type=Path, help="書き先のCSV(上書きしない)")
    parser.add_argument("--models-root", type=Path, default=ROOT / "data" / "models")
    parser.add_argument("--config", type=Path, default=ROOT / "config" / "default.toml")
    parser.add_argument("--predict-config", type=Path, default=ROOT / "config" / "predict.toml")
    parser.add_argument("--accounts", type=Path, default=ROOT / "config" / "accounts.toml")
    parser.add_argument("--macro-db", type=Path, help="外部市場の日足の保存先")
    args = parser.parse_args(argv)
    try:
        data_config = load_config(args.config)
        predict_config = load_predict_config(args.predict_config)
        account = load_accounts_config(args.accounts)[0]
        risk = replace(
            account.risk_config(RiskConfig.from_predict(predict_config)), budget_yen=CAPITAL_YEN
        )
        meta = load_meta(args.models_root, args.model)
        db = Path(data_config.db_path)
        if not db.is_absolute():
            db = ROOT / db
        with (
            Store.read_only(db) as store,
            Store.read_only(args.macro_db) if args.macro_db else nullcontext() as macro_store,
        ):
            result = build_series(
                store,
                meta,
                predict_config=predict_config,
                risk=risk,
                fx_holidays=data_config.fx_holidays,
                today=day_of(int(time.time() * 1000)),
                data_config=data_config,
                macro_store=macro_store,
                progress=print,
            )
        write_csv(args.out, result.rows)
    except (OSError, ValueError) as error:
        print(f"列を作れません: {error}", file=sys.stderr)
        return 2
    print(f"版ID: {result.version}")
    print(f"日数: {len(result.rows)}、取引: {len(result.trades)}、区間: {result.folds}")
    print(f"取引先の費用の表がない区間: {result.folds_without_venue_cost}")
    print(f"合計: {sum(yen for _, yen in result.rows):.0f}円")
    print(f"判定の理由: {dict(result.reasons)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
