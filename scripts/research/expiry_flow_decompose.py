# {
#   "責務": {"expiry_flow_decompose": "R49の不合格の内訳を、費用の前・銘柄・他の曜日との差・遅れ・値動きの大きさに分ける"},
#   "補足": ["結果を見た後の分解で、合否には使いません。候補として扱います"]
# }
import argparse
import datetime as dt
import json
import sys
import tomllib
from pathlib import Path

import expiry_flow_run as run
import numpy as np

from fx_trader.analysis import inference_overfit as io
from fx_trader.flows import expiry


# {
#   "責務": {"summary": "欠けを除いた件数、平均、95%区間(週の塊の引き直し)"},
#   "引数": {"values": "週ごとの値(bp)"},
#   "戻り値": ["件数、平均、区間の対応"]
# }
def summary(values: np.ndarray) -> dict:
    v = values[np.isfinite(values)]
    ci = io.stationary_bootstrap_ci(v, mean_block=4.0, b=4000)["ci"]
    return {"n": int(len(v)), "mean_bp": float(v.mean()), "ci95_bp": [float(c) for c in ci]}


# {
#   "責務": {"main": "分解してJSONへ書く"},
#   "引数": {},
#   "戻り値": [],
#   "副作用": ["結果のJSONを書きます"]
# }
def main() -> None:
    parser = argparse.ArgumentParser(description="R49の不合格の内訳を出します")
    parser.add_argument("--db", type=Path, default=Path("data/fx_trader.sqlite3"))
    parser.add_argument("--config", type=Path, default=Path("config/expiry_flow.toml"))
    parser.add_argument(
        "--out", type=Path, default=Path("results/flows/expiry_flow_decompose.json")
    )
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    rule = tomllib.loads(args.config.read_text(encoding="utf-8"))
    books = [run.load_book(args.db, rule, s) for s in rule["symbols"]]
    wait = rule["max_wait_min"] * expiry.MIN_MS
    first, last = (dt.date.fromisoformat(rule[k]) for k in ("first", "last"))
    years = ((last - first).days + 1) / 365.25
    at = expiry.anchors(first, last, weekday=rule["weekday"], hour=rule["hour_utc"])

    def mean_gross(times, spec, chosen=books):
        zero = [0.0] * len(chosen)
        return expiry.combine([expiry.gross_bp(b, times, spec, wait) for b in chosen], zero)

    found = {"variants": {}}
    for name, spec in rule["variants"].items():
        gross = mean_gross(at, spec)
        found["variants"][name] = {
            "gross": summary(gross),
            "zero_cost_yen_per_year": float(np.nansum(gross) * rule["capital_jpy"] / 1e4 / years),
            "by_symbol": {
                s: summary(mean_gross(at, spec, [b]))
                for s, b in zip(rule["symbols"], books, strict=True)
            },
        }
    base = rule["variants"]["reversal"]
    friday = mean_gross(at, base)
    others = []
    for weekday in range(7):
        if weekday != rule["weekday"]:
            shift = (weekday - rule["weekday"]) * 86_400_000
            others.append(mean_gross(at + shift, base))
    other = np.nanmean(np.stack(others), axis=0)
    found["reversal_minus_other_weekdays"] = summary(friday - other)
    found["reversal_other_weekdays"] = summary(other)
    found["reversal_entry_delay"] = {
        str(m): summary(mean_gross(at, {**base, "entry_min": m, "exit_min": m + 60}))
        for m in (1, 2, 3, 5, 10)
    }
    move = np.abs(
        expiry.combine(
            [
                expiry.gross_bp(b, at, {"side": 1, "entry_min": -30, "exit_min": 0}, wait)
                for b in books
            ],
            [0.0] * len(books),
        )
    )
    edges = np.nanquantile(move, [1 / 3, 2 / 3])
    found["reversal_by_move_size"] = {
        "edges_bp": [float(e) for e in edges],
        "small": summary(friday[move <= edges[0]]),
        "middle": summary(friday[(move > edges[0]) & (move <= edges[1])]),
        "large": summary(friday[move > edges[1]]),
    }
    args.out.write_text(json.dumps(found, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(found, ensure_ascii=False))


if __name__ == "__main__":
    main()
