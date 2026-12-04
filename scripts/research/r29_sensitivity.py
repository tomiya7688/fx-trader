# {
#   "責務": {"r29_sensitivity": "R29の1年の再標本が、ブロックの長さと乱数でどれだけ動くかと、1分足が無い日の数を測る"},
#   "処理": [
#     "R29と同じ日の列・費用・中央の版で、全期間の倍率ごとの元手の倍率を作る",
#     "ブロックの長さと乱数を変えて、R17の1年の分布を出し直す",
#     "測れた期間で、1分足の区間が無い日を数える"
#   ],
#   "引数": {"--data": "データのあるフォルダ", "--out": "結果のJSON"},
#   "補足": ["結果を見た後の診断。固定値と主の値は変えない。注文は送らない"]
# }
import argparse
import datetime as dt
import json
import sys
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd

from fx_trader.costs import load_fx_cost_model
from fx_trader.predict.carry_leverage import day_factors, prior_sigma

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "research"))
import r17_growth_frontier as r17  # noqa: E402
from r29_carry_leverage import DAY_MS, windows  # noqa: E402
from stream_money_table import recover_held  # noqa: E402

LEVERAGES = [2.0, 3.0, 5.0]
BLOCKS = [5.0, 10.0, 20.0, 60.0]
SEEDS = [29, 30, 31]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--out", type=Path, default=ROOT / "results/analysis/r29_sensitivity.json")
    args = parser.parse_args()
    cfg = tomllib.loads((ROOT / "config/r29_carry_leverage.toml").read_text(encoding="utf-8"))
    s, lc, intra = cfg["series"], cfg["loss_cut"], cfg["intraday"]
    d = pd.read_csv(ROOT / "results/fx_em_carry/daily.csv")
    d = d[d["day"] < cfg["periods"]["all"][1]]
    name = s["symbol"].split("_")[0]
    daily, held = recover_held(
        d[f"{name}:always"].to_numpy(),
        d[f"{name}:filtered"].to_numpy(),
        s["old_roundtrip_bp"] / 2 / 1e4,
    )
    days = np.array([dt.date.fromisoformat(x) for x in d["day"]])
    ends = np.array([(x - dt.date(1970, 1, 1)).days for x in days]) * DAY_MS
    ends = ends + s["execution_hour_utc"] * 3_600_000
    model = load_fx_cost_model(slip_roundtrip_bp=s["main_slip_roundtrip_bp"])
    cost = (
        model.table(
            [s["symbol"]] * len(d),
            ends,
            0,
            cfg["capital_jpy"],
            venue="gmo_fx",
            quantile=s["main_quantile"],
        )["total_bp"].to_numpy()
        / 2
        / 1e4
    )
    sigma = prior_sigma(daily, intra["vol_days"])

    a, b = (dt.date.fromisoformat(x) for x in intra["measured"])
    measured = np.nonzero((days >= a) & (days < b))[0]
    span = slice(measured[0] - 1, measured[-1] + 1)
    wins = windows(args.data / "fx_trader.sqlite3", s["symbol"], ends[span])[1:]
    missing = [i for i, w in zip(measured, wins, strict=True) if w is None]
    excess = []
    for t, win in zip(measured, wins, strict=True):
        if win is None or not np.isfinite(sigma[t]):
            continue
        base, _, lows, close = win
        excess.append(-(min(lows.min() / base - 1, 0.0) - min(close / base - 1, 0.0)) / sigma[t])
    mid = np.quantile(excess, intra["quantiles"][0])

    out = {
        "測れた期間の日数": len(measured),
        "1分足の区間が無い日数": len(missing),
        "無い日のうち持っていた日数": int(held[missing].sum()) if missing else 0,
        "無い日": [str(days[i]) for i in missing],
        "再標本": {},
    }
    original = r17.stationary_bootstrap_indices
    low = np.minimum(daily, 0.0) - mid * np.nan_to_num(sigma)
    x, y = (dt.date.fromisoformat(v) for v in cfg["periods"]["all"])
    keep = (days >= x) & (days < y)
    dpy = keep.sum() / ((days[keep][-1] - days[keep][0]).days / 365.25)
    for lev in LEVERAGES:
        factor, _ = day_factors(daily, held, cost, low, lev, lc["margin_rate"], lc["extra_slip"])
        r = (factor[keep] - 1) / lev
        for block in BLOCKS:
            # R17の分布はブロックの長さが固定なので、この診断の間だけ差し替えます
            r17.stationary_bootstrap_indices = lambda n, _, paths, rng, b=block: original(
                n, b, paths, rng
            )
            for seed in SEEDS:
                out["再標本"][f"{lev:g}倍|ブロック{block:g}|乱数{seed}"] = r17.year_distribution(
                    r, None, dpy, lev, n=cfg["bootstrap"]["paths"], seed=seed
                )
    r17.stationary_bootstrap_indices = original
    args.out.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    for key, value in out.items():
        if key != "再標本":
            print(key, value if key != "無い日" else value[:20])
    for key, value in out["再標本"].items():
        print(key, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in value.items()})


if __name__ == "__main__":
    main()
