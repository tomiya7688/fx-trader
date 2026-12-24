"""段階Aの取引の実行口: 保存した予想(--pred-dir)を足と結合し、固定ルールで円の損益を測る。

設計: docs/features/stage-a-trader.md
保留(2026-08-29以降)の行は取引器が拒否する。実データの実行は共通キュー経由で行う。
"""
# ruff: noqa: E501

import argparse

from fx_trader.predict import accuracy_stage_a_data as da
from fx_trader.storage import Store
from fx_trader.trading.stage_a_run import run_compact_path

DEFAULT_PRED_DIR = "F:/fx_trader/data/stage_a_preds"


# {
#   "責務": {"main": "データベースから足を作って run_compact_path を回し、結果のJSONを書く"},
#   "処理": ["引数を読む", "銘柄ごとに1分足を読んで足にし、キャッシュする", "run_compact_path を呼ぶ"],
#   "引数": [],
#   "戻り値": {"code": "終了コード0"}
# }
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pred-dir", default=DEFAULT_PRED_DIR)
    ap.add_argument("--db", default=da.DEFAULT_DB)
    ap.add_argument("--out", default="results/prediction_accuracy/stage_a_trade.json")
    a = ap.parse_args()
    cache: dict = {}
    with Store.read_only(a.db) as store:
        # {
        #   "責務": {"get_bars": "組の足を返す(銘柄ごとに1分足を1回だけ読む)"},
        #   "処理": ["1分足を読み、足にして覚える"],
        #   "引数": {"key": "asset,symbol,frame,..."},
        #   "戻り値": {"bars": "frame_barsの結果"}
        # }
        def get_bars(key: dict) -> dict:
            k = (key["asset"], key["symbol"])
            if k not in cache:
                cfg = da.asset_config(key["asset"])
                cache[k] = da.load_series_for_stage_a(
                    store, cfg["source"], key["symbol"], key["asset"]
                )
            return da.frame_bars(cache[k], key["frame"])

        # {
        #   "責務": {"get_rate_bars": "非円建ての組の見積通貨の円レート(例 USD_JPY)の足を返す(1分足を1回だけ読む)"},
        #   "処理": ["key の symbol(USD_JPY等)の1分足を読み、key の足で足にして覚える"],
        #   "引数": {"key": "asset,symbol(円レートの銘柄),frame,..."},
        #   "戻り値": {"bars": "frame_barsの結果"}
        # }
        def get_rate_bars(key: dict) -> dict:
            return get_bars(key)

        res = run_compact_path(a.pred_dir, get_bars, out_path=a.out, get_rate_bars=get_rate_bars)
    print(res["yen"]["total"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
