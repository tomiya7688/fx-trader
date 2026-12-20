"""結合済みの段階Aの行(join_compact_with_bars の結果)を、発見期間の入力 DiscoveryRow に直す。純関数のみ。"""
# ruff: noqa: E501

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

from fx_trader.trading.stage_a_aggregate import Opinion
from fx_trader.trading.stage_a_discovery import DiscoveryRow
from fx_trader.trading.stage_a_trader import default_cost

# 費用の関門と同じ直前の本数(stage_a_trader.TradeRule.stop_window の既定と同じ)
DEFAULT_STOP_WINDOW = 20
# 1組あたりの建玉(円)。元手10万円 x 倍率1.0(設計: docs/features/stage-a-trader.md 測定計画4)
DEFAULT_NOTIONAL_JPY = 100_000.0


# {
#   "責務": {"make_cost_bp_fn": "取引器と同じ default_cost で、行の往復費用(bp)を返す関数を作る"},
#   "処理": ["行の asset・symbol・t_decide から費用を引く", "保有時間は t_exit - t_decide(ms)", "元本は notional_jpy。費用の数字は持たない"],
#   "引数": {"notional_jpy": "建玉(円)。既定は元手10万円 x 1.0", "cost_fn": "費用の正本。既定は default_cost"},
#   "戻り値": {"fn": "行(dict)→往復費用の合計(bp)"}
# }
def make_cost_bp_fn(
    notional_jpy: float = DEFAULT_NOTIONAL_JPY, cost_fn: Callable = default_cost
) -> Callable[[dict], float]:
    def fn(row: dict) -> float:
        hold_ms = int(row["t_exit"]) - int(row["t_decide"])
        return float(
            cost_fn(
                row["asset"], row["symbol"], int(row["t_decide"]), notional_jpy, hold_ms
            ).total_bp
        )

    return fn


# {
#   "責務": {"_past_sigma_log": "組の行列で、i番目の判断より前に決済済みの直前window本の変化(対数)の標準偏差を返す"},
#   "処理": ["i番目の前のwindow行のretを取る", "どれかの決済がi番目の判断時刻より後、または有限でなければNone", "不偏標準偏差。0または行不足はNone"],
#   "引数": {"cell": "t_decide順の1組の行", "i": "判断する行の番号", "window": "本数"},
#   "戻り値": {"sigma": "正の標準偏差(対数)またはNone"}
# }
def _past_sigma_log(cell: Sequence[dict], i: int, window: int) -> float | None:
    if window < 2 or i < window:
        return None
    past = cell[i - window : i]
    # 未来を使わない: 過去の行の決済が判断時刻以前に終わっていること
    if any(p["t_exit"] > cell[i]["t_decide"] for p in past):
        return None
    vals = [p["ret"] for p in past]
    if any(v is None or not math.isfinite(v) for v in vals):
        return None
    m = sum(vals) / window
    sd = math.sqrt(sum((v - m) ** 2 for v in vals) / (window - 1))
    return sd if sd > 0 else None


# {
#   "責務": {"joined_rows_to_discovery": "結合済みの行を、判断ごとに予想を束ねた DiscoveryRow の列に直す"},
#   "処理": [
#     "組(symbol,frame,rep,group)ごとにt_decide順に並べ、直前window本の決済済みの変化から sigma を出す",
#     "意見の x = 向き × ((2p-1) × sigma × 1e4 - 往復費用bp)。向きなし・確率なし・sigma無し・x<=0 は 0(見送り)",
#     "同じ(asset,symbol,frame,t_decide,t_exit)の組の意見を1つの DiscoveryRow にまとめる。pid は rep/group、t_avail は t_decide",
#     "realized_bp は (exp(ret)-1)×1e4(retは対数変化)、cost_bp は cost_bp_fn の値。同じ判断の組で ret が食い違えば ValueError",
#     "境界の検査はしない(score_methods_on_discovery が DiscoveryBoundaryError で拒否する)"
#   ],
#   "引数": {"rows": "join_compact_with_bars の行(asset,symbol,frame,rep,group,t_decide,t_exit,ret,pred_dir,p_pred を使う)", "cost_bp_fn": "行→往復費用(bp)。呼び出し側が費用の正本から渡す", "stop_window": "sigmaの直前本数"},
#   "戻り値": {"rows": "t_decide順のDiscoveryRowの列"},
#   "エラー": {"ValueError": "同じ判断の組でretが食い違う"}
# }
def joined_rows_to_discovery(
    rows: Sequence[dict],
    cost_bp_fn: Callable[[dict], float],
    stop_window: int = DEFAULT_STOP_WINDOW,
) -> list[DiscoveryRow]:
    cells: dict[tuple, list[dict]] = {}
    for r in rows:
        cells.setdefault((r["asset"], r["symbol"], r["frame"], r["rep"], r["group"]), []).append(r)
    merged: dict[tuple, dict] = {}
    for cell in cells.values():
        cell.sort(key=lambda r: r["t_decide"])
        for i, r in enumerate(cell):
            x = 0.0
            side, p = int(r["pred_dir"]), r["p_pred"]
            sigma = _past_sigma_log(cell, i, stop_window) if side != 0 and p is not None else None
            if sigma is not None:
                edge = (2.0 * p - 1.0) * sigma * 1e4 - float(cost_bp_fn(r))
                x = side * edge if edge > 0 else 0.0
            key = (r["asset"], r["symbol"], r["frame"], r["t_decide"], r["t_exit"])
            slot = merged.setdefault(key, {"row": r, "ops": []})
            if not math.isclose(slot["row"]["ret"], r["ret"], abs_tol=1e-6):
                raise ValueError(f"同じ判断で ret が食い違います: {key}")
            slot["ops"].append(
                Opinion(f"{r['rep']}/{r['group']}", x, p if p is not None else 0.5, r["t_decide"])
            )
    out = []
    for key in sorted(merged, key=lambda k: (k[3], k[1], k[2])):
        r = merged[key]["row"]
        out.append(
            DiscoveryRow(
                t_decide=int(r["t_decide"]),
                t_exit=int(r["t_exit"]),
                opinions=merged[key]["ops"],
                # 保存の ret は対数変化。円損益は価格比 exp(ret)-1 で換算する(取引器の exit_px/c0-1 と同じ)
                realized_bp=math.expm1(float(r["ret"])) * 1e4,
                cost_bp=float(cost_bp_fn(r)),
            )
        )
    return out
