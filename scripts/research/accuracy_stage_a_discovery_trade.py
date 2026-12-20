"""段階Aの予想(--pred-dir)を、発見期間だけで方法を選び、確認期間を1回だけ測る実行口。

設計: docs/features/stage-a-trader.md の測定計画。保留(2026-08-29以降)の行は読まず、混じれば止める。
実データの実行は共通キュー経由で行う。
"""
# ruff: noqa: E501

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from fx_trader.predict import accuracy_stage_a_data as da
from fx_trader.predict.accuracy_stage_a import HOLDOUT_MS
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


class InputError(RuntimeError):
    """入力が足りない、または保留の予想が混じっていて測定できない。"""


# {
#   "責務": {"load_times": "予想ファイルの時刻列 t だけを読む(値の配列は読まない)"},
#   "処理": ["npzを開き、キー t だけを読んで返す"],
#   "引数": {"path": "npzのパス"},
#   "戻り値": {"t": "予想時刻(ミリ秒)の配列"}
# }
def load_times(path) -> np.ndarray:
    with np.load(path) as z:
        return z["t"]


# {
#   "責務": {"run_discovery_trade": "予想ファイルを足と結合し、(資産,銘柄,足)ごとに発見で選び確認で測った結果を作る"},
#   "処理": [
#     "予想ファイルが0件なら InputError",
#     "ファイルごとに、時刻列 t だけを読み、予想時刻が保留の始め以降の行を数える(値の配列 p,d,r は読まない)。1件でもあれば結合せず InputError(件数を含む)",
#     "保留のないファイルだけ全配列を読み、結合した行を (資産,銘柄,足) に分け、足ごとに joined_rows_to_discovery と select_and_confirm(最小件数は足ごとに判定)"
#   ],
#   "引数": {"files": "予想ファイルの一覧", "get_bars": "key→frame_barsの結果", "cost_fn": "行→往復費用(bp)"},
#   "戻り値": {"result": "JSONにする辞書(n_holdout_rows は数えた保留行の合計)"},
#   "エラー": {"InputError": "予想ファイルなし、または保留の行の混入"}
# }
def run_discovery_trade(files, get_bars, cost_fn) -> dict:
    files = list(files)
    if not files:
        raise InputError("予想ファイル(*.npz)が見つかりません")
    joined: dict[tuple, list[dict]] = {}
    holdout: dict[str, int] = {}
    n_holdout = 0
    for f in files:
        key = parse_cell_name(Path(f).stem)
        # 保留の行の値は読まない。先に時刻列だけで数える
        n_hold = int((load_times(f) >= HOLDOUT_MS).sum())
        n_holdout += n_hold
        if n_hold:
            holdout[Path(f).stem] = n_hold
            continue
        arrays = load_compact(f)
        rows, _, _ = join_compact_with_bars(arrays, get_bars(key), key)
        joined.setdefault((key["asset"], key["symbol"], key["frame"]), []).extend(rows)
    if holdout:
        raise InputError(
            f"保留期間(2026-08-29以降)の予想が混じっています: 合計{sum(holdout.values())}件 {holdout}"
        )
    symbols = []
    for (asset, symbol, frame), rows in sorted(joined.items()):
        drows = joined_rows_to_discovery(rows, cost_fn)
        res = select_and_confirm(asset, drows, drop_straddle=True)
        symbols.append({"asset": asset, "symbol": symbol, "frame": frame, **res})
    return {
        "note": "発見期間だけで方法を選び、確認期間を1回だけ測った円(費用後)。保留は読まない。最小件数は(資産,銘柄,足)ごとに判定",
        "min_discovery_trades": MIN_DISCOVERY_TRADES,
        "notional_jpy": DEFAULT_NOTIONAL_JPY,
        "n_holdout_rows": n_holdout,
        "symbols": symbols,
        "total": {
            "confirm_trades": sum(s["confirm_trades"] for s in symbols),
            "confirm_yen": sum(s["confirm_yen"] or 0.0 for s in symbols),
            "confirm_gross_yen": sum(s["confirm_gross_yen"] or 0.0 for s in symbols),
            "confirm_cost_yen": sum(s["confirm_cost_yen"] or 0.0 for s in symbols),
            "discovery_yen": sum(s["discovery_yen"] or 0.0 for s in symbols),
        },
    }


# {
#   "責務": {"main": "予想を足と結合して行にし、足ごとに発見で選び確認で測り、JSONを書く"},
#   "処理": ["引数を読む", "run_discovery_trade を呼ぶ(銘柄ごとに1分足を1回だけ読む)", "成功時だけJSONを書く。入力不足・保留混入は終了コード2で、既存の結果を上書きしない"],
#   "引数": [],
#   "戻り値": {"code": "0=成功、2=入力不足または保留の混入"},
#   "副作用": {"ファイル": "成功時だけ --out にJSONを書く"}
# }
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pred-dir", default=DEFAULT_PRED_DIR)
    ap.add_argument("--db", default=da.DEFAULT_DB)
    ap.add_argument("--out", default="results/prediction_accuracy/stage_a_discovery_trade.json")
    a = ap.parse_args()
    files = sorted(Path(a.pred_dir).glob("*.npz")) if Path(a.pred_dir).is_dir() else []
    if not files:
        print(f"エラー: 予想ファイル(*.npz)が見つかりません: {a.pred_dir}", file=sys.stderr)
        return 2
    cache: dict = {}
    with Store.read_only(a.db) as store:

        def get_bars(key: dict) -> dict:
            ck = (key["asset"], key["symbol"])
            if ck not in cache:
                cfg = da.asset_config(key["asset"])
                cache[ck] = da.load_series_for_stage_a(
                    store, cfg["source"], key["symbol"], key["asset"]
                )
            return da.frame_bars(cache[ck], key["frame"])

        try:
            result = run_discovery_trade(files, get_bars, make_cost_bp_fn(DEFAULT_NOTIONAL_JPY))
        except InputError as e:
            print(f"エラー: {e}", file=sys.stderr)
            return 2
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(result["total"]["confirm_yen"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
