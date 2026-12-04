"""日の損益(倍率1、bp)の系列から、倍率別の月の収益(円)と破産の確率を、ブロックの再標本で出す。

破産は、元手が「破産線」(既定は元手の30%)を割ること。1か月=30日、1年=360日。
月の損益は、月初の元手に対する円。複利は日ごとに倍率をかけて行う(倍率の変更は月初だけ)。
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from fx_trader.analysis import inference_overfit as io


# {
#   "責務": {"simulate": "日の系列を再標本して、倍率ごとの月・年の成績を出す"},
#   "処理": ["定常ブートストラップで日の添字を作る", "倍率ごとに複利の元手を日ごとに進め、破産線を割った経路を数える"],
#   "引数": {"daily_bp": "倍率1の日の損益(bp)", "lev": "倍率", "capital": "元手(円)", "days": "期間の日数", "ruin": "破産線(元手に対する比)", "n": "経路の数", "block": "平均ブロック長(日)"},
#   "戻り値": ["月の損益(円)の分位と、期間内の破産確率の辞書"]
# }
def simulate(
    daily_bp: np.ndarray, lev: float, capital: float, days: int, ruin: float, n: int, block: float
) -> dict:
    rng = np.random.default_rng(0)
    idx = io.stationary_bootstrap_indices(daily_bp.size, block, n, rng)
    # 経路が必要な日数に届くよう、再標本の列を繰り返してつなぐ
    reps = int(np.ceil(days / idx.shape[1]))
    paths = np.concatenate([idx] * reps, axis=1)[:, :days]
    r = np.clip(lev * daily_bp[paths] / 1e4, -0.99, None)
    equity = capital * np.cumprod(1.0 + r, axis=1)
    month = equity[:, min(29, days - 1)] - capital
    ruined = (equity.min(axis=1) <= capital * ruin).mean()
    return {
        "lev": lev,
        "month_p05": float(np.quantile(month, 0.05)),
        "month_median": float(np.median(month)),
        "month_p95": float(np.quantile(month, 0.95)),
        "p_month_ge_100k": float((month >= 100000).mean()),
        "p_month_loss": float((month < 0).mean()),
        "ruin_prob": float(ruined),
        "end_median": float(np.median(equity[:, -1])),
        # 複利の幾何平均の伸び(1日あたり、%)と、倍率1・元手あたりの日の平均損益(円)
        "geo_growth_pct_per_day": float(np.mean(np.log1p(r)) * 100.0),
        "mean_daily_yen": float(capital * lev * daily_bp.mean() / 1e4),
    }


# {
#   "責務": {"main": "指定した版の日の系列で、倍率1〜6の表を出して保存する"},
#   "処理": ["JSONから版の日の損益を読む", "月(30日)と年(360日)で倍率別に再標本する"],
#   "引数": [],
#   "戻り値": [],
#   "副作用": ["結果のJSONを書く"]
# }
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="src", type=Path, required=True)
    ap.add_argument("--version", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--capital", type=float, default=100000.0)
    ap.add_argument("--ruin", type=float, default=0.3)
    ap.add_argument("--n", type=int, default=20000)
    ap.add_argument("--block", type=float, default=10.0)
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    data = json.loads(args.src.read_text(encoding="utf-8"))
    x = np.asarray(data["versions"][args.version]["daily_lev1_bp"], dtype=float)
    out = {
        "version": args.version,
        "days": int(x.size),
        "capital": args.capital,
        "ruin_line": args.ruin,
    }
    for label, d in (("month", 30), ("year", 360)):
        out[label] = [
            simulate(x, lev, args.capital, d, args.ruin, args.n, args.block)
            for lev in (1, 2, 3, 4, 5, 6)
        ]
    args.out.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{args.version} 日数{x.size} 元手{args.capital:.0f}円 破産線{args.ruin:.0%}")
    for label in ("month", "year"):
        print(
            f"[{label}] 倍率 月の下側5% 中央 上側95% 月10万以上 月の損 破産(その期間内) 日の平均円 幾何伸び%/日"
        )
        for r in out[label]:
            print(
                f"  {r['lev']:.0f}  {r['month_p05']:9.0f} {r['month_median']:9.0f} {r['month_p95']:9.0f}"
                f"  {r['p_month_ge_100k']:.2f}  {r['p_month_loss']:.2f}  {r['ruin_prob']:.3f}"
                f"  {r['mean_daily_yen']:7.0f}  {r['geo_growth_pct_per_day']:.3f}"
            )


if __name__ == "__main__":
    main()
