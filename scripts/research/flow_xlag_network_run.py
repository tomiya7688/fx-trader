# {
#   "責務": {"flow_xlag_network_run": "先行側の銘柄と追随側の銘柄の全部の組で、動きの差の追随を測る"},
#   "補足": ["条件は config/flow_xlag_network.toml です。選ばずに全部の組を出します。発注はしません"]
# }
import argparse
import datetime as dt
import importlib.util
import json
import sys
import tomllib
from pathlib import Path

import numpy as np

from fx_trader.analysis.inference_overfit import hac_tstat
from fx_trader.flows import xlag

_spec = importlib.util.spec_from_file_location("hist", Path(__file__).with_name("flow_xlag_run.py"))
_hist = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_hist)
DAY_S = _hist.DAY_S


# {
#   "責務": {"main": "全部の組の1取引の値幅と日ごとのt値を書く"},
#   "引数": {},
#   "戻り値": [],
#   "副作用": ["結果のファイルを書きます"]
# }
def main() -> None:
    parser = argparse.ArgumentParser(description="銘柄をまたぐ追随を測ります")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--db", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("config/flow_xlag_network.toml"))
    parser.add_argument("--out", type=Path, default=Path("results/flows/xlag_network.json"))
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    setup = tomllib.loads(args.config.read_text(encoding="utf-8"))
    base = tomllib.loads(Path(setup["base"]).read_text(encoding="utf-8"))
    grid, wait = setup["grid"], base["grid"]["max_wait_s"]
    first, last = (dt.date.fromisoformat(base[k]) for k in ("start", "end"))
    months = _hist._months(first, last)
    usd_t, usd_c = _hist._usdjpy(
        args.db, base["usdjpy_source"], months[0][0], months[-1][1] + _hist.TAIL_S
    )
    symbols = base["symbols"]
    found: dict = {}
    for follow in symbols:
        for low, high in months:
            start = low - _hist.WARM_S
            count = high - low + _hist.WARM_S + _hist.TAIL_S
            trades = _hist._trades(args.data / "gmo" / follow["follow"], start, count)
            if trades is None:
                continue
            book = xlag.book(*trades, start, count)
            sides = xlag.by_side(trades, start, count)
            usd = xlag.usdjpy_by_second(usd_t, usd_c, start, count)
            for lead in symbols:
                grid_lead, read = _hist._lead(args.data / "bn" / lead["lead"], start, count)
                if read == 0:
                    continue
                price = grid_lead * usd
                for look in grid["lookback_s"]:
                    for th in grid["threshold_bp"]:
                        index, way = xlag.relative_signals(price, book.mid, look, th)
                        for hold in grid["hold_s"]:
                            entry, pnl = xlag.fills_ms(
                                index, way, sides, start, count, hold, grid["latency_ms"], wait
                            )
                            when = entry + start
                            keep = (when >= low) & (when < high)
                            key = (lead["name"], follow["name"], look, th, hold)
                            found.setdefault(key, []).append((when[keep], pnl[keep]))
            month = dt.date(1970, 1, 1) + dt.timedelta(days=low // DAY_S)
            print(f"done {follow['name']} {month}", flush=True)
    merged = {
        k: tuple(np.concatenate([p[i] for p in v]) for i in range(2)) for k, v in found.items()
    }
    days = np.arange(
        (_hist._epoch(first) + _hist.DAY_SHIFT_S) // DAY_S, (_hist._epoch(last) + DAY_S) // DAY_S
    )
    result: dict = {
        "registered": setup["registered"],
        "days": int(days.size),
        "cells": {},
        "pairs": {},
    }
    pairs = sorted({k[:2] for k in merged})
    series: dict = {}
    for pair in pairs:
        keys = [k for k in merged if k[:2] == pair]
        for slip in grid["slippage_bp"]:
            daily = np.stack(
                [_hist._daily(merged[k][0], merged[k][1] - slip, days) for k in keys]
            ).mean(axis=0)
            pooled = np.concatenate([merged[k][1] for k in keys]) - slip
            ordered = np.sort(daily)
            result["pairs"][f"{pair[0]}>{pair[1]}_slip{slip:g}"] = {
                "kind": "同じ銘柄" if pair[0] == pair[1] else "銘柄をまたぐ",
                "trades": int(pooled.size),
                "bp_per_trade": float(pooled.mean()) if pooled.size else 0.0,
                "total_bp": float(daily.sum()),
                "t_hac": hac_tstat(daily)["t"],
                "without_best10_bp": float(ordered[:-10].sum()),
            }
            if slip == setup["judge"]["slip_bp"]:
                series[pair] = daily
        for key in keys:
            row = merged[key]
            result["cells"][f"{key[0]}>{key[1]}_L{key[2]}_th{key[3]:g}_h{key[4]}"] = {
                "trades": int(row[1].size),
                "bp_per_trade_slip0": float(row[1].mean()) if row[1].size else 0.0,
            }
    names = list(series)
    table = np.corrcoef(np.stack([series[n] for n in names]))
    result["daily_correlation_slip1"] = {
        f"{a[0]}>{a[1]}": {f"{b[0]}>{b[1]}": float(table[i, j]) for j, b in enumerate(names)}
        for i, a in enumerate(names)
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    for key, row in result["pairs"].items():
        if key.endswith("slip1"):
            print(key, json.dumps(row, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
