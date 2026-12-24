"""段階Aの取引の実行路: 保存したコンパクトな予想を足の価格へ結合し、固定ルールで取引器を回す。

設計: docs/features/stage-a-trader.md
結果のJSONは、予想の精度の表(prediction_accuracy)と、円の表(yen)を別々のキーで持つ。1つの点数にはまとめない。
"""
# ruff: noqa: E501

from __future__ import annotations

import json
import math
from collections.abc import Callable
from pathlib import Path

from fx_trader.predict.accuracy_stage_a import FRAMES, HOLDOUT_MS, REPS, HoldoutError
from fx_trader.predict.accuracy_stage_a_data import CALENDAR_FRAMES, MINUTE_FRAMES, MINUTE_MS
from fx_trader.predict.accuracy_stage_a_store import join_compact_with_bars, load_compact
from fx_trader.trading.stage_a_trader import (
    SKIP_LABELS,
    Limits,
    TradeRule,
    attach_quote_jpy,
    quote_currency,
    rule_for,
    run_trader_range,
)


# {
#   "責務": {"parse_cell_name": "組のファイル名(拡張子なし)を、資産・銘柄・足・持ち方・群に分ける"},
#   "処理": ["_で分け、先頭を資産とする", "足(FRAMES)の直後が持ち方(REPS)の位置を探し、それ以降を群(event_clockのように_を含む)、間を銘柄(USD_JPYのように_を含む)とする", "見つからなければ後ろ3つを足・持ち方・群とする"],
#   "引数": {"stem": "例 fx_USD_JPY_1d_bin2_trend"},
#   "戻り値": {"key": "asset,symbol,frame,rep,group"},
#   "エラー": {"ValueError": "部品が5つ未満"}
# }
def parse_cell_name(stem: str) -> dict:
    parts = stem.split("_")
    if len(parts) < 5:
        raise ValueError(f"組の名前が読めません: {stem}")
    # 群の名前に _ を含む場合(event_clock など)は、足と持ち方の並びを目印に分ける
    for i in range(3, len(parts)):
        if parts[i] in REPS and parts[i - 1] in FRAMES:
            return {
                "asset": parts[0], "symbol": "_".join(parts[1 : i - 1]),
                "frame": parts[i - 1], "rep": parts[i], "group": "_".join(parts[i + 1 :]),
            }  # fmt: skip
    return {
        "asset": parts[0], "symbol": "_".join(parts[1:-3]),
        "frame": parts[-3], "rep": parts[-2], "group": parts[-1],
    }  # fmt: skip


# {
#   "責務": {"_accuracy": "保存した予想の向きと実際の変化から、予想の精度の行を作る(円の項目は持たない)"},
#   "処理": ["向きが0でない行について、向きと変化の符号が合った割合を数える", "確率が有る行の平均確率も出す"],
#   "引数": {"arrays": "load_compactの結果(t,p,d,r)"},
#   "戻り値": {"acc": "n(全行)、n_directional、hit_rate(向きの当たり割合。無ければNone)、mean_p"}
# }
def _accuracy(arrays: dict) -> dict:
    d, r, p = arrays["d"], arrays["r"], arrays["p"]
    n_dir = hit = 0
    for di, ri in zip(d, r, strict=True):
        if di == 0:
            continue
        n_dir += 1
        hit += 1 if float(di) * float(ri) > 0 else 0
    ps = [float(v) for v in p if not math.isnan(float(v))]
    return {
        "n": int(len(d)), "n_directional": n_dir,
        "hit_rate": hit / n_dir if n_dir else None,
        "mean_p": sum(ps) / len(ps) if ps else None,
    }  # fmt: skip


# {
#   "責務": {"run_compact_path": "保存先の全組を、足と結合して取引器で回し、精度の表と円の表を別々に作る"},
#   "処理": [
#     "*.npz を組ごとに読み、組の足(get_bars)と結合する(join_compact_with_bars)",
#     "予想の精度は保存した向きと変化だけで数える",
#     "円は銘柄ごとの最小注文を入れた固定ルール(rule_forまたは渡したrule)で run_trader_range を回し、有利・不利の2つの円を出す",
#     "暦の足のセル(期待の本数が無い)は円の測定を止め、status「未対応(暦の足)」として数える(実行全体は止めない)",
#     "全組の合計は、損益・費用・見送りの件数を足し、最悪の日は日付ごとに全組の損益を足した最小の値(日本時間7時区切り)"
#   ],
#   "引数": {
#     "pred_dir": "コンパクト保存のフォルダ", "get_bars": "key→frame_barsの結果(足)", "limits": "Limits。Noneなら設定",
#     "rule": "TradeRule。Noneなら組ごとに rule_for", "cost_fn": "費用の関数。Noneなら費用の正本", "out_path": "JSONの出力先。Noneなら書かない",
#     "get_rate_bars": "key(symbolを USD_JPY などの円レートに替えたもの)→frame_barsの結果。Noneなら非円建ての組は換算できず建てない(no_rate)"
#   },
#   "戻り値": {"result": "prediction_accuracy{cells,total}、yen{cells,total}(net_pnl_jpy_unfavourable・n_order_unknown・unsupported_cellsを含む)、仮定"},
#   "副作用": {"ファイル": "out_path にJSONを書く"},
#   "エラー": {"HoldoutError": "保留の行が混じった時(取引器が拒否)"}
# }
def run_compact_path(
    pred_dir,
    get_bars: Callable[[dict], dict],
    limits: Limits | None = None,
    rule: TradeRule | None = None,
    cost_fn: Callable | None = None,
    out_path=None,
    get_rate_bars: Callable[[dict], dict] | None = None,
) -> dict:
    acc_cells, yen_cells = [], []
    by_day: dict[str, float] = {}
    tot = {"n_trades": 0, "net_pnl_jpy": 0.0, "cost_jpy": 0.0, "gross_pnl_jpy": 0.0}
    tot_unf = {"net_pnl_jpy": 0.0, "n_order_unknown": 0, "n_partial_bars": 0}
    n_unsupported = 0
    skipped = dict.fromkeys(SKIP_LABELS, 0)
    # 円レートの足は、見積通貨(USD_JPY等)と足ごとに1回だけ読む
    rate_cache: dict[tuple[str, str], dict | None] = {}
    for f in sorted(Path(pred_dir).glob("*.npz")):
        key = parse_cell_name(f.stem)
        arrays = load_compact(f)
        # 結合は保留の行を黙って捨てるので、結合の前に保留の予想の混入を検査する
        n_hold = int((arrays["t"] >= HOLDOUT_MS).sum())
        if n_hold:
            raise HoldoutError(f"保留期間の予想が{n_hold}件混じっています: {f.stem}")
        acc_cells.append({**key, **_accuracy(arrays)})
        if key["frame"] in CALENDAR_FRAMES:  # 暦の足は直後の足の判定ができないため、結合せず止める
            n_unsupported += 1
            yen_cells.append(
                {
                    **key,
                    "n_joined": 0,
                    "n_dropped": 0,
                    "n_gap_skipped": 0,
                    "status": "未対応(暦の足)",
                }
            )
            continue
        rows, dropped, gap_skipped = join_compact_with_bars(arrays, get_bars(key), key)
        quote = quote_currency(key["asset"], key["symbol"])
        if quote != "JPY" and get_rate_bars is not None and rows:
            ck = (quote, key["frame"])  # 円レートの足は見積通貨と足の両方で決まる
            if ck not in rate_cache:
                rate_cache[ck] = get_rate_bars({**key, "symbol": f"{quote}_JPY"})
            rate_bars = rate_cache[ck]
        else:
            rate_bars = (
                None  # 円レートが無ければ attach が None を入れ、取引器が no_rate として建てない
            )
        rows = attach_quote_jpy(rows, rate_bars, MINUTE_FRAMES[key["frame"]][0] * MINUTE_MS)
        cell_rule = rule or rule_for(key["asset"], key["symbol"])
        if not rows:
            yen_cells.append(
                {
                    **key,
                    "n_joined": 0,
                    "n_dropped": dropped,
                    "n_gap_skipped": gap_skipped,
                    "status": "結合できた行なし",
                }
            )
            continue
        if any(
            r["exp1"] <= 0 for r in rows
        ):  # 暦の足は1分の欠けを判定できないため、円の測定は止める
            n_unsupported += 1
            yen_cells.append(
                {
                    **key,
                    "n_joined": len(rows),
                    "n_dropped": dropped,
                    "n_gap_skipped": gap_skipped,
                    "status": "未対応(暦の足)",
                }
            )
            continue
        rng = run_trader_range(rows, cell_rule, key["asset"], limits, cost_fn)
        res, unf = rng["favourable"], rng["unfavourable"]["summary"]
        s = res["summary"]
        tot_unf["net_pnl_jpy"] += unf["net_pnl_jpy"]
        tot_unf["n_order_unknown"] += rng["n_order_unknown"]
        tot_unf["n_partial_bars"] += rng["n_partial_bars"]
        for k in tot:
            tot[k] += s[k]
        for k, v in s["skipped"].items():
            skipped[k] += v
        for d in res["daily"]:
            by_day[d["date"]] = by_day.get(d["date"], 0.0) + d["pnl_jpy"]
        yen_cells.append(
            {
                **key,
                "n_joined": len(rows),
                "n_dropped": dropped,
                "n_gap_skipped": gap_skipped,
                "net_pnl_jpy_unfavourable": unf["net_pnl_jpy"],
                "n_order_unknown": rng["n_order_unknown"],
                "n_partial_bars": rng["n_partial_bars"],
                **{
                    k: s[k]
                    for k in (
                        "n_trades",
                        "n_stops",
                        "skipped",
                        "net_pnl_jpy",
                        "gross_pnl_jpy",
                        "cost_jpy",
                        "cost_breakdown_jpy",
                        "worst_day_jpy",
                        "final_equity_jpy",
                        "ruined",
                    )
                },
            }  # fmt: skip
        )
    result = {
        "prediction_accuracy": {
            "note": "保存した向きと変化だけで数えた精度。円の項目は持たない",
            "cells": acc_cells,
            "total": {"n": sum(c["n"] for c in acc_cells)},
        },
        "yen": {
            "note": "費用を引いた後の円。精度とは別の表で、1つの点数にまとめない",
            "cells": yen_cells,
            "total": {
                **tot, "skipped": skipped, "skipped_labels": SKIP_LABELS,
                "range": {"favourable": "順序不明の足は損切りに届かなかったとみなす(表の値)", "unfavourable": "順序不明の足は損切りに届いたとみなす", **tot_unf},
                "worst_day_jpy": min(by_day.values(), default=0.0), "day_boundary": "JST 07:00",
                "unsupported_cells": n_unsupported,
            },  # fmt: skip
        },
        "assumptions": {"fx_slip_not_measured": True, "delay_bars": 0, "capital_shared_across_cells": False},
    }  # fmt: skip
    if out_path is not None:
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    return result
