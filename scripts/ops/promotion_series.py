"""版を固定した歩進検証の日次の列(費用の後の円)を作り、CSVに書きます。

使い方(リポジトリの直下で実行):
  .venv/Scripts/python.exe scripts/ops/promotion_series.py --model <版の名前> --out series.csv

価格の保存先は読み取り専用で開きます。台帳には書きません。登録は promotion_register.py の
version と series で行います。終了コード: 0 は成功、2 は対応していない版か入力の誤り。
設計: docs/features/symbol-promotion.md
"""

import argparse
import json
import sys
import time
import tomllib
from collections.abc import Sequence
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path

import numpy as np

from fx_trader.config import load_config
from fx_trader.modes.criteria import version_id
from fx_trader.modes.rules import day_of
from fx_trader.predict.config import load_predict_config
from fx_trader.predict.equity_symbol_series import (
    CUTOFF_DAY,
    STATUS_OK,
    fx_on_days,
    load_bars,
    load_usdjpy,
    round_trip_cost,
    symbol_series,
    to_day_number,
    write_rows_csv,
)
from fx_trader.predict.equity_units import load_split_events, load_unit_factors
from fx_trader.predict.registry import load_meta
from fx_trader.predict.trend_duration import TrendConfig
from fx_trader.runtime.accounts import load_accounts_config
from fx_trader.runtime.version_series import build_series, write_csv
from fx_trader.storage import Store
from fx_trader.trading.risk import RiskConfig

ROOT = Path(__file__).resolve().parents[2]
# 元手(要件22)
CAPITAL_YEN = 100_000.0
# 株の版(trade_equity_daily)の設定と、市場の設定、分割の表、外部データの既定の場所
EQUITY_CONFIG = ROOT / "config" / "trend_duration.toml"
EQUITY_SCOREBOARD = ROOT / "config" / "scoreboard.toml"
EQUITY_SPLITS = ROOT / "config" / "equity_splits.json"
EQUITY_DATA = Path("F:/fx_trader/data")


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
    parser.add_argument("--model", help="模型の版の名前（為替・暗号資産の版）")
    parser.add_argument(
        "--out", type=Path, help="書き先のCSV(上書きしない)。--equity の時は使わない"
    )
    parser.add_argument("--models-root", type=Path, default=ROOT / "data" / "models")
    parser.add_argument("--config", type=Path, default=ROOT / "config" / "default.toml")
    parser.add_argument("--predict-config", type=Path, default=ROOT / "config" / "predict.toml")
    parser.add_argument("--accounts", type=Path, default=ROOT / "config" / "accounts.toml")
    parser.add_argument("--macro-db", type=Path, help="外部市場の日足の保存先")
    parser.add_argument(
        "--equity", action="store_true", help="株の版(trade_equity_daily)の銘柄ごとの列を作る"
    )
    parser.add_argument(
        "--out-dir", type=Path, help="--equity の書き先フォルダ（新規の列だけ書く）"
    )
    parser.add_argument("--data-dir", type=Path, default=EQUITY_DATA, help="株の日足の保存先")
    args = parser.parse_args(argv)
    if args.equity:
        if args.out_dir is None:
            parser.error("--equity には --out-dir が必要です")
        return run_equity(args)
    if args.model is None or args.out is None:
        parser.error("為替・暗号資産の版には --model と --out が必要です")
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


# {
#   "責務": {"run_equity": "株の版(trade_equity_daily)の銘柄ごとの日次の円の列を作り、CSVと版の内容を書く"},
#   "処理": [
#     "版の設定と市場の設定、分割の表を読む。終わりが保留期間より後なら拒否する",
#     "市場ごとに日足と円/ドルを読み取り専用で読み、銘柄ごとに symbol_series で列を作る",
#     "状態が ok の銘柄は、CSV（date,yen）と版の内容（JSON）を新規に書く。判定できない銘柄は理由だけ表示する",
#     "銘柄ごとの日数・取引数・合計の円・判定の理由を表示する"
#   ],
#   "引数": {"args": "解析済みの引数（--out-dir, --data-dir, --config などを持つ）"},
#   "戻り値": {"code": "終了コード。0は成功、2は入力の誤り"}
# }
def run_equity(args: argparse.Namespace) -> int:
    config = tomllib.loads(EQUITY_CONFIG.read_text(encoding="utf-8"))
    if "trade_equity_daily" not in config:
        print("設定に [trade_equity_daily] がありません", file=sys.stderr)
        return 2
    tv = config["trade_equity_daily"]
    end = tv["end"]
    if end > CUTOFF_DAY:
        print(f"保留期間({CUTOFF_DAY}以降)は読みません: end={end}", file=sys.stderr)
        return 2
    tcfg = TrendConfig(
        lag=tv["lag"],
        scale_window=tv["scale_window"],
        horizon=tv["horizon"],
        rho=tv["rho"],
        band=tv["band"],
        min_ref=tv["min_ref"],
        cap=tv["cap"],
    )
    board = tomllib.loads(EQUITY_SCOREBOARD.read_text(encoding="utf-8"))["equity_daily"]
    yahoo = args.data_dir / "yahoo_aux.sqlite3"
    fx_days, fx_vals = load_usdjpy(args.data_dir / "external.sqlite3", end)
    split_events, unresolved = load_split_events(EQUITY_SPLITS, end, to_day_number)
    unit_factors = load_unit_factors(EQUITY_SPLITS)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    try:
        for name in tv["markets"]:
            market = board["markets"][name]
            bars = {s: load_bars(yahoo, s, market["start"], end) for s in market["symbols"]}
            if market["currency"] == "JPY":

                def fx_by_day(days):
                    return np.ones(len(days))

            else:

                def fx_by_day(days):
                    return fx_on_days(fx_days, fx_vals, days)

            results = symbol_series(
                market,
                bars,
                fx_by_day,
                tcfg,
                tv,
                CAPITAL_YEN,
                split_events,
                unresolved,
                unit_factors,
                market.get("lot_overrides", {}),
            )
            for symbol, item in results.items():
                if item.status != STATUS_OK:
                    print(f"{name} {symbol}: 判定できない（{item.reason}）")
                    continue
                stem = f"{name}_{symbol.replace('/', '_')}"
                write_rows_csv(args.out_dir / f"{stem}.csv", item.days, item.yen)
                design = {
                    "market": name,
                    "market_symbols": list(market["symbols"]),
                    "symbol": symbol,
                    "section": "trade_equity_daily",
                    "version": tv["version"],
                    "timeframe": tv["timeframe"],
                    "currency": market["currency"],
                    "lot": market["lot"],
                    "round_trip_cost": round_trip_cost(market),
                    "params": {
                        k: tv[k]
                        for k in ("lag", "scale_window", "horizon", "rho", "band", "min_ref", "cap")
                    },
                    "end": end,
                }
                (args.out_dir / f"{stem}.version.json").write_text(
                    json.dumps(design, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
                    encoding="utf-8",
                )
                total = float(item.yen.sum())
                print(
                    f"{name} {symbol}: 版ID {version_id(design)}、日数 {len(item.days)}、"
                    f"取引 {item.trades}、合計 {total:.0f}円"
                )
    except (OSError, ValueError, KeyError) as error:
        print(f"列を作れません: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
