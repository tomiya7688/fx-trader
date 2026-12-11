"""R58: ペソ円キャリーの建玉を直前の変動の逆数にした版と、平らな1倍の比較(固定は config/carry_volsize.toml)。"""

import argparse
import json
import sys
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "research"))

import r42_carry_regime as r42  # noqa: E402
import stream_money_table as smt  # noqa: E402

from fx_trader.analysis.inference_overfit import stationary_bootstrap_indices  # noqa: E402


# {
#   "責務": {"weights": "日ごとの建玉の倍率を、その日より lag 日前までの揺れから作る"},
#   "処理": ["指数加重の揺れを出す", "それまでの揺れの中央値÷揺れを上限で切る", "lag日ずらし、足りない日は1倍"],
#   "引数": {"daily": "持ち続けた日の割合", "spec": "固定値の size"},
#   "戻り値": {"w": "倍率の配列"}
# }
def weights(daily: np.ndarray, spec: dict) -> np.ndarray:
    sd = pd.Series(daily).ewm(halflife=spec["halflife"], min_periods=spec["min_periods"]).std()
    reference = sd.expanding(min_periods=spec["reference_min"]).median()
    w = (reference / sd).clip(0.0, spec["cap"]).shift(spec["lag"])
    return w.fillna(1.0).to_numpy()


# {
#   "責務": {"same_risk_mean": "平らな版と日の揺れをそろえた時の、日の平均の差を返す"},
#   "引数": {"r": "比べる版の日の割合", "flat": "平らな版の日の割合"},
#   "戻り値": {"diff": "割合"}
# }
def same_risk_mean(r: np.ndarray, flat: np.ndarray) -> float:
    return float(r.mean() * flat.std() / r.std() - flat.mean())


# {
#   "責務": {"year_yen": "日の割合の差を、元手10万円の年の円にする"},
#   "引数": {"daily_mean": "暦日の平均の割合"},
#   "戻り値": {"yen": "円"}
# }
def year_yen(daily_mean: float) -> int:
    return round(daily_mean * 365 * smt.CAPITAL)


# {
#   "責務": {"main": "固定した条件で測り、4つの合否と年の円を保存して表示する"},
#   "引数": [],
#   "戻り値": [],
#   "副作用": {"file": "results/flows/r58_carry_volsize.json を書く"}
# }
def main() -> None:
    ap = argparse.ArgumentParser(description="R58 キャリーの建玉の大きさ")
    ap.add_argument("--carry", type=Path, default=ROOT / "results/fx_em_carry/daily.csv")
    ap.add_argument("--out", type=Path, default=ROOT / "results/flows/r58_carry_volsize.json")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    base = tomllib.loads((ROOT / "config/stream_money_table.toml").read_text(encoding="utf-8"))
    cfg = tomllib.loads((ROOT / "config/carry_volsize.toml").read_text(encoding="utf-8"))
    data, size, rule = cfg["data"], cfg["size"], cfg["verdict"]
    end, split = (r42.day_number(data[k]) for k in ("before", "split"))
    carry = r42.Carry(base, args.carry, end)
    day, first = carry.day, int(carry.day[0])

    def series(halflife: int, cost: float):
        w = weights(carry.daily, size | {"halflife": halflife})
        flat = smt.carry_pnl(carry.daily, carry.held, carry.half * cost)
        sized = smt.carry_pnl(carry.daily, carry.held * w, carry.half * cost)
        cal = [smt.calendar_series(day, x, first, end) for x in (sized, flat)]
        return cal[0], cal[1], w

    sized, flat, w = series(size["halflife"], 1.0)
    cut = split - first
    parts = {"all": slice(None), "discovery": slice(0, cut), "later": slice(cut, None)}
    diff = {k: year_yen(same_risk_mean(sized[s], flat[s])) for k, s in parts.items()}
    rng = np.random.default_rng(rule["seed"])
    index = stationary_bootstrap_indices(len(flat), rule["mean_block"], rule["resamples"], rng)
    boot = [same_risk_mean(sized[i], flat[i]) for i in index]
    interval = [year_yen(float(np.quantile(boot, q))) for q in (0.025, 0.975)]
    s2, f2, _ = series(size["halflife"], rule["cost_stress"])
    stressed = year_yen(same_risk_mean(s2, f2))
    near = {h: year_yen(same_risk_mean(*series(h, 1.0)[:2])) for h in size["neighbors"]}
    scale = flat.std() / sized.std()
    out = {
        "固定値": cfg,
        "揺れをそろえた年の円の差": diff,
        "差の95%区間": interval,
        "費用2倍の差": stressed,
        "近い設定の差": near,
        "平らな1倍": {
            k: r42.money(flat[s], np.arange(first, end)[s], base["distribution"])
            for k, s in parts.items()
        },
        "大きさを変える版(揺れをそろえた後)": {
            k: r42.money(sized[s] * scale, np.arange(first, end)[s], base["distribution"])
            for k, s in parts.items()
        },
        "平均の倍率": float(w[carry.held > 0].mean()),
        "合否": {
            "両期間で正": diff["discovery"] > 0 and diff["later"] > 0,
            "区間の下限が正": interval[0] > 0,
            "費用2倍で正": stressed > 0,
            "近い設定が正": all(v > 0 for v in near.values()),
        },
    }
    out["通過"] = all(out["合否"].values())
    args.out.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    keys = (
        "揺れをそろえた年の円の差",
        "差の95%区間",
        "費用2倍の差",
        "近い設定の差",
        "平均の倍率",
        "合否",
        "通過",
    )
    print(json.dumps({k: out[k] for k in keys}, ensure_ascii=False))
    for name in ("平らな1倍", "大きさを変える版(揺れをそろえた後)"):
        for period, row in out[name].items():
            print(name, period, {k: v for k, v in row.items() if k != "分布"})
            if period == "all":
                print("  分布", row["分布"])


if __name__ == "__main__":
    main()
