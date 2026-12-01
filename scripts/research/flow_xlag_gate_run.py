# {
#   "責務": {"flow_xlag_gate_run": "偏差の閾値ごとに、1取引の値幅と滑りへの強さを測る"},
#   "補足": ["条件は config/flow_xlag_gate.toml です。選ばずに全部の閾値を出します。発注はしません"]
# }
import argparse
import copy
import datetime as dt
import importlib.util
import json
import sys
import tomllib
from pathlib import Path

import numpy as np

from fx_trader.analysis.inference_overfit import hac_tstat
from fx_trader.flows import capital

_spec = importlib.util.spec_from_file_location(
    "latency", Path(__file__).with_name("flow_xlag_latency_run.py")
)
_latency = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_latency)
_hist = _latency._hist


# {
#   "責務": {"_breakdown": "束の日ごとの値から、偏りの内訳を作る(結果を見た後の分解。合否には使わない)"},
#   "引数": {"merged": "取引", "keys": "束の条件", "days": "日の番号", "cost": "手数料と滑り(bp)"},
#   "戻り値": {"found": "上位の日、月、銘柄の内訳"}
# }
def _breakdown(merged: dict, keys: list, days: np.ndarray, cost: float) -> dict:
    table = np.stack([_hist._daily(merged[k][0], merged[k][1] - cost, days) for k in keys])
    daily = table.mean(axis=0)
    ordered = np.sort(daily)
    month = np.array([(dt.date(1970, 1, 1) + dt.timedelta(days=int(d))).month for d in days])
    names = sorted({k[0] for k in keys})
    return {
        "top10_days_bp": float(ordered[-10:].sum()),
        "without_best10_bp": float(ordered[:-10].sum()),
        "positive_days": int((daily > 0).sum()),
        "negative_days": int((daily < 0).sum()),
        "months": {str(m): float(daily[month == m].sum()) for m in np.unique(month)},
        "symbols": {
            n: float(
                np.mean([r for k, r in zip(keys, table, strict=True) if k[0] == n], axis=0).sum()
            )
            for n in names
        },
    }


# {
#   "責務": {"main": "閾値と遅れと滑りごとに、束の合計、1取引の値幅、口座の円を書く"},
#   "引数": {},
#   "戻り値": [],
#   "副作用": ["結果のファイルを書きます"]
# }
def main() -> None:
    parser = argparse.ArgumentParser(description="偏差で絞る形を測ります")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--db", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("config/flow_xlag_gate.toml"))
    parser.add_argument("--out", type=Path, default=Path("results/flows/xlag_gate.json"))
    parser.add_argument(
        "--daily", type=Path, default=None, help="口座の日ごとの値(bp)を、手元にだけ保存する場所"
    )
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    setup = tomllib.loads(args.config.read_text(encoding="utf-8"))
    base = tomllib.loads(Path(setup["base"]).read_text(encoding="utf-8"))
    grid = setup["grid"]
    base = copy.deepcopy(base)
    base["grid"].update({k: grid[k] for k in ("lookback_s", "threshold_bp", "hold_s")})
    extra = {"latency_ms": grid["latency_ms"], "null": {"shift_days": [], "latency_ms": []}}
    merged = _latency._collect(args.data, args.db, base, extra)
    first, last = (dt.date.fromisoformat(base[k]) for k in ("start", "end"))
    days = np.arange(
        (_hist._epoch(first) + _hist.DAY_SHIFT_S) // _hist.DAY_S,
        (_hist._epoch(last) + _hist.DAY_S) // _hist.DAY_S,
    )
    rule = base["account"]
    multiple = rule["notional_jpy"] / rule["capital_jpy"]
    fee = base["cost"]["fee_bp_round"]
    result: dict = {"registered": setup["registered"], "days": int(days.size), "rows": {}}
    saved: dict = {"days": days}
    for latency in grid["latency_ms"]:
        for threshold in grid["threshold_bp"]:
            keys = [k for k in merged if k[4] == latency and k[2] == threshold]
            for slip in grid["slippage_bp"]:
                table = np.stack(
                    [_hist._daily(merged[k][0], merged[k][1] - fee - slip, days) for k in keys]
                )
                daily = table.mean(axis=0)
                pooled = np.concatenate([merged[k][1] for k in keys]) - fee - slip
                # 元手の口座は、基の口座の基準(3600秒・保有300秒)の閾値違い
                account_rule = dict(base["account"], threshold_bp=threshold)
                held = _latency._account(
                    merged, {**base, "account": account_rule}, latency, slip, days
                )
                yen = capital.yen_summary(days, held[0], rule["capital_jpy"], multiple)
                saved[f"th{threshold:g}_lat{latency}_slip{slip:g}"] = held[0]
                spread = _breakdown(merged, keys, days, fee + slip)
                result["rows"][f"th{threshold:g}_lat{latency}_slip{slip:g}"] = {
                    **spread,
                    "cells": len(keys),
                    "trades": int(pooled.size),
                    "mean_bp_per_trade": float(pooled.mean()),
                    "total_bp": float(daily.sum()),
                    "t_hac": hac_tstat(daily)["t"],
                    "account_yen": float(yen["total_jpy"]),
                    "account_drawdown_yen": float(yen["max_drawdown_jpy"]),
                    "account_trades": held[1],
                }
    if args.daily is not None:
        args.daily.parent.mkdir(parents=True, exist_ok=True)
        np.savez(args.daily, **saved)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    judge = setup["judge"]
    for key, row in result["rows"].items():
        if f"lat{judge['latency_ms']}_" in key:
            print(key, json.dumps(row, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
