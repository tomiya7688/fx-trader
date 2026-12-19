"""段階Aの予想(--pred-dir)を、発見期間だけで方法を選び、確認期間を1回だけ測る実行口。

設計: docs/features/stage-a-trader.md の測定計画。保留(2026-08-29以降)の行は読まず、混じれば止める。
実データの実行は共通キュー経由で行う。
"""
# ruff: noqa: E501

import argparse
import json
from pathlib import Path

from fx_trader.predict import accuracy_stage_a_data as da
from fx_trader.predict.accuracy_stage_a_store import join_compact_with_bars, load_compact
from fx_trader.storage import Store
from fx_trader.trading.stage_a_discovery_trade import MIN_DISCOVERY_TRADES, select_and_confirm
from fx_trader.trading.stage_a_rows import (
    DEFAULT_NOTIONAL_JPY,
    joined_rows_to_discovery,
    make_cost_bp_fn,
)
from fx_trader.trading.stage_a_run import parse_cell_name

DEFAULT_PRED_DIR = "F:/fx_trader/data/stage_a_preds"


# {
#   "責務": {"main": "予想を足と結合して行にし、銘柄ごとに発見で選び確認で測り、JSONを書く"},
#   "処理": ["引数を読む", "組ごとに予想を読み足と結合する(銘柄ごとに1分足を1回だけ読む)", "joined_rows_to_discovery で行にする", "(資産,銘柄)ごとに select_and_confirm(境界をまたぐ行は捨てて件数を記録)", "JSONを書く"],
#   "引数": [],
#   "戻り値": {"code": "終了コード0"},
#   "副作用": {"ファイル": "--out にJSONを書く"}
# }
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pred-dir", default=DEFAULT_PRED_DIR)
    ap.add_argument("--db", default=da.DEFAULT_DB)
    ap.add_argument("--out", default="results/prediction_accuracy/stage_a_discovery_trade.json")
    a = ap.parse_args()
    cost_fn = make_cost_bp_fn(DEFAULT_NOTIONAL_JPY)
    cache: dict = {}
    joined: dict[tuple, list[dict]] = {}
    with Store.read_only(a.db) as store:
        for f in sorted(Path(a.pred_dir).glob("*.npz")):
            key = parse_cell_name(f.stem)
            ck = (key["asset"], key["symbol"])
            if ck not in cache:
                cfg = da.asset_config(key["asset"])
                cache[ck] = da.load_series_for_stage_a(
                    store, cfg["source"], key["symbol"], key["asset"]
                )
            bars = da.frame_bars(cache[ck], key["frame"])
            rows, _ = join_compact_with_bars(load_compact(f), bars, key)
            joined.setdefault(ck, []).extend(rows)
    symbols = []
    for (asset, symbol), rows in sorted(joined.items()):
        drows = joined_rows_to_discovery(rows, cost_fn)
        res = select_and_confirm(asset, drows, drop_straddle=True)
        symbols.append({"asset": asset, "symbol": symbol, **res})
    result = {
        "note": "発見期間だけで方法を選び、確認期間を1回だけ測った円(費用後)。保留は読まない",
        "min_discovery_trades": MIN_DISCOVERY_TRADES,
        "notional_jpy": DEFAULT_NOTIONAL_JPY,
        "symbols": symbols,
        "total": {
            "confirm_trades": sum(s["confirm_trades"] for s in symbols),
            "confirm_yen": sum(s["confirm_yen"] or 0.0 for s in symbols),
            "confirm_gross_yen": sum(s["confirm_gross_yen"] or 0.0 for s in symbols),
            "confirm_cost_yen": sum(s["confirm_cost_yen"] or 0.0 for s in symbols),
            "discovery_yen": sum(s["discovery_yen"] or 0.0 for s in symbols),
        },
    }
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(result["total"]["confirm_yen"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
