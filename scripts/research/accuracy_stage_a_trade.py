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
#   "責務": {"load_cached_series": "組の1分足を、キャッシュに無ければ読んで返す(同じ組は1回だけ読む)"},
#   "処理": ["(資産,銘柄)がキャッシュに無ければ、設定のsourceで段階Aの系列を読んで覚える", "覚えた値(無いならNone)を返す"],
#   "引数": {"store": "読み取り専用のストア", "cache": "(資産,銘柄)→系列またはNoneのキャッシュ", "key": "asset,symbol,frame,..."},
#   "戻り値": {"series": "1分足の系列、または系列が無い時 None"}
# }
def load_cached_series(store, cache: dict, key: dict):
    k = (key["asset"], key["symbol"])
    if k not in cache:
        cfg = da.asset_config(key["asset"])
        cache[k] = da.load_series_for_stage_a(store, cfg["source"], key["symbol"], key["asset"])
    return cache[k]


# {
#   "責務": {"get_rate_bars_for": "円レート(USD_JPY等)の足を key の足で集約して返す。系列が無ければ None を返し、取引器が no_rate として見送れるようにする"},
#   "処理": ["load_cached_series で系列を得る", "系列が None なら frame_bars を呼ばず None を返す", "あれば key の足で集約する"],
#   "引数": {"store": "読み取り専用のストア", "cache": "系列のキャッシュ", "key": "asset,symbol(円レートの銘柄),frame,..."},
#   "戻り値": {"bars": "frame_barsの結果、または系列が無い時 None"}
# }
def get_rate_bars_for(store, cache: dict, key: dict):
    series = load_cached_series(store, cache, key)
    if series is None:
        return None  # 系列が無い時は frame_bars に渡さない(None の時刻参照で落ちるのを防ぐ)
    return da.frame_bars(series, key["frame"])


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
        #   "処理": ["系列を読んで覚え、足にする"],
        #   "引数": {"key": "asset,symbol,frame,..."},
        #   "戻り値": {"bars": "frame_barsの結果"}
        # }
        def get_bars(key: dict) -> dict:
            return da.frame_bars(load_cached_series(store, cache, key), key["frame"])

        # {
        #   "責務": {"get_rate_bars": "非円建ての組の見積通貨の円レート(例 USD_JPY)の足を返す。系列が無ければ None"},
        #   "処理": ["get_rate_bars_for に委ねる"],
        #   "引数": {"key": "asset,symbol(円レートの銘柄),frame,..."},
        #   "戻り値": {"bars": "frame_barsの結果、または None"}
        # }
        def get_rate_bars(key: dict):
            return get_rate_bars_for(store, cache, key)

        res = run_compact_path(a.pred_dir, get_bars, out_path=a.out, get_rate_bars=get_rate_bars)
    print(res["yen"]["total"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
