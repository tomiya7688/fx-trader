# ruff: noqa: E501, B007
# Hayashi-Yoshida: Binance→GMOの先行の最適な遅れと強さを、銘柄別・時期別に推定し、現在の仕様(窓10秒・保有30秒)を評価する
# 入力: stat_hy_collect.py が data/stat_methods/hy/ に書いた日ごとのnpz、hy_trades.csv
# 使い方: python stat_apply_hy.py 出力JSON
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from fx_trader.analysis.inference_overfit import hac_tstat  # noqa: E402

OUT = Path(sys.argv[1])
HY = ROOT / "data" / "stat_methods" / "hy"


def peak(lags, c):
    i = int(np.argmax(c))
    if 0 < i < len(c) - 1:
        a = np.polyfit(lags[i - 1 : i + 2], c[i - 1 : i + 2], 2)
        if a[0] < 0:
            v = -a[1] / (2 * a[0])
            if lags[i - 1] <= v <= lags[i + 1]:
                return float(v), float(np.polyval(a, v))
    return float(lags[i]), float(c[i])


def pooled_curve(units, w):
    cov = sum(u["cov"] * w[k] for k, u in enumerate(units))  # 単位ごとの重み(再抽出の回数)
    rvx = sum(u["rvx"] * w[k] for k, u in enumerate(units))
    rvy = sum(u["rvy"] * w[k] for k, u in enumerate(units))
    return cov / np.sqrt(rvx * rvy)


def estimate(units, lags, n_boot=300, seed=0):
    """単位=1日。日ごとのブロック和を足し、日の再抽出で遅れと相関の区間を出す"""
    day_units = [
        {"cov": u["cov"].sum(1), "rvx": u["rvx"].sum(), "rvy": u["rvy"].sum()} for u in units
    ]
    base = pooled_curve(day_units, np.ones(len(units)))
    lag, corr = peak(lags, base)
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(n_boot):
        w = np.bincount(rng.integers(0, len(units), len(units)), minlength=len(units)).astype(float)
        bs.append(peak(lags, pooled_curve(day_units, w)))
    bs = np.array(bs)
    i0 = int(np.argmin(np.abs(lags)))
    i60 = len(lags) - 1
    plateau = lags[(base >= corr - 0.01) & (lags >= 0)]  # ピークから0.01以内の遅れの範囲
    decay = np.where((lags > lag) & (base < (corr + base[i60]) / 2))[0]
    return {"best_lag": lag, "lag_ci": [float(np.quantile(bs[:, 0], 0.025)), float(np.quantile(bs[:, 0], 0.975))],
            "best_corr": corr, "corr_ci": [float(np.quantile(bs[:, 1], 0.025)), float(np.quantile(bs[:, 1], 0.975))],
            "corr0": float(base[i0]), "corr_at": {str(x): float(base[int(np.argmin(np.abs(lags - x)))]) for x in (-1, 0.5, 1, 2, 3, 5, 10, 30, 60)},
            "plateau_lo_hi": [float(plateau.min()), float(plateau.max())] if len(plateau) else None,
            "half_decay_lag": float(lags[decay[0]]) if len(decay) else None, "n_days": len(units)}  # fmt: skip


def main():
    files = sorted(HY.glob("*.npz"))
    by = defaultdict(list)
    lags = None
    for f in files:
        sym, day = f.stem.split("_", 1)
        z = np.load(f)
        lags = z["lags"]
        by[sym].append({"day": day, "cov": z["cov"], "rvx": z["rvx"], "rvy": z["rvy"], "epps": z["epps"], "epps_d": z["epps_d"], "hy0": float(z["hy0"]), "nb": int(z["n_binance"]), "ng": int(z["n_gmo"])})  # fmt: skip
    res = {"n_files": len(files), "lags": lags.tolist()}
    for sym, units in by.items():
        units.sort(key=lambda u: u["day"])
        r = {"all": estimate(units, lags)}
        # 各日の最適な遅れの分布
        per_day = []
        for u in units:
            c = u["cov"].sum(1) / np.sqrt(u["rvx"].sum() * u["rvy"].sum())
            per_day.append(peak(lags, c)[0])
        r["per_day_best_lag"] = {"median": float(np.median(per_day)), "q25": float(np.quantile(per_day, 0.25)), "q75": float(np.quantile(per_day, 0.75)), "share_between_0_and_5s": float(np.mean([0 <= x <= 5 for x in per_day]))}  # fmt: skip
        # 時期別(半期)
        per = defaultdict(list)
        for u in units:
            y, m = int(u["day"][:4]), int(u["day"][5:7])
            per[f"{y}H{1 if m <= 6 else 2}"].append(u)
        r["by_period"] = {k: estimate(v, lags, 200) for k, v in sorted(per.items()) if len(v) >= 3}
        # 前半と後半(未来を使わない見方: 前半で決めた遅れが後半でも最適に近いか)
        h = len(units) // 2
        r["first_half"], r["second_half"] = (
            estimate(units[:h], lags, 100),
            estimate(units[h:], lags, 100),
        )
        # Epps効果: 1秒間隔の相関とHY相関
        eps = np.mean([u["epps"] for u in units], 0)
        r["epps"] = {
            "deltas": units[0]["epps_d"].tolist(),
            "corr": eps.tolist(),
            "hy0": float(np.mean([u["hy0"] for u in units])),
        }
        r["ticks_per_day"] = {
            "binance": float(np.mean([u["nb"] for u in units])),
            "gmo": float(np.mean([u["ng"] for u in units])),
        }
        res[sym] = r
    tr = ROOT / "data" / "stat_methods" / "hy_trades.csv"
    if tr.exists():
        df = pd.read_csv(tr)
        g = (
            df.groupby(["sym", "w", "thr", "hold", "lag"])
            .pnl_bp.agg(["count", "mean", "std"])
            .reset_index()
        )
        g["t"] = g["mean"] / (g["std"] / np.sqrt(g["count"]))
        res["trade_grid"] = g.round(3).to_dict("records")
        # 仕様(窓10・3倍・保有30)と、保有・窓を動かした時の1取引の平均(遅れ1秒)
        res["spec_vs_hold"] = {}
        for sym in df.sym.unique():
            q = g[(g.sym == sym) & (g.lag == 1) & (g.thr == 3.0)]
            res["spec_vs_hold"][sym] = {f"w{int(r.w)}_h{int(r.hold)}": [int(r["count"]), round(float(r["mean"]), 2), round(float(r.t), 1)] for _, r in q.iterrows()}  # fmt: skip
        # 時期別の仕様の成績(HACのt)
        sp = df[(df.w == 10) & (df.thr == 3.0) & (df.hold == 30) & (df.lag == 1)].copy()
        sp["half"] = (
            pd.to_datetime(sp.ts_s, unit="s").dt.year.astype(str)
            + "H"
            + np.where(pd.to_datetime(sp.ts_s, unit="s").dt.month <= 6, "1", "2")
        )
        res["spec_by_period"] = {}
        for (sym, per), q in sp.groupby(["sym", "half"]):
            h = hac_tstat(q.pnl_bp.values, 5)
            res["spec_by_period"].setdefault(sym, {})[per] = {"n": int(len(q)), "mean_bp": round(float(q.pnl_bp.mean()), 2), "t": round(h["t"], 1), "hit": round(float((q.pnl_bp > 0).mean()), 3)}  # fmt: skip
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float))
    for sym in ("BTC", "ETH", "SOL"):
        if sym not in res:
            continue
        a = res[sym]["all"]
        print(
            sym,
            "days",
            a["n_days"],
            "best_lag",
            round(a["best_lag"], 2),
            a["lag_ci"],
            "corr",
            round(a["best_corr"], 3),
            a["corr_ci"],
            "corr0",
            round(a["corr0"], 3),
            "plateau",
            a["plateau_lo_hi"],
            "half_decay",
            a["half_decay_lag"],
        )
        print(
            "   per-day",
            res[sym]["per_day_best_lag"],
            "epps1s",
            round(res[sym]["epps"]["corr"][0], 3),
            "hy0",
            round(res[sym]["epps"]["hy0"], 3),
        )
        print(
            "   by period",
            {
                k: (round(v["best_lag"], 2), round(v["best_corr"], 3))
                for k, v in res[sym]["by_period"].items()
            },
        )
    if "spec_vs_hold" in res:
        print(json.dumps(res["spec_vs_hold"], ensure_ascii=False))


main()
