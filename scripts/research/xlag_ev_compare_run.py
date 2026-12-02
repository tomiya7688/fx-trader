"""版の比較を、倍率ではなく日の平均損益(bp)の区間と、基準との差の区間で行う。

倍率2の複利は標本の揺れを増幅し、近い版でも1.1〜28倍に散らばる(docs/reports/r2)。
日の系列(倍率1)に定常ブートストラップを当て、各版の平均と、基準との差の95%区間を出す。
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from fx_trader.analysis import inference_overfit as io


# {
#   "責務": {"main": "版ごとの日の平均損益の区間と、基準との対の差の区間を出して保存する"},
#   "処理": ["日の系列が無い版を除く", "同じブロックの添字で版と基準を再標本し、差の区間を出す", "差の区間の下限が0を超える版だけを「基準より良い」とする"],
#   "引数": [],
#   "戻り値": [],
#   "副作用": ["結果のJSONを書く"]
# }
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="src", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--base", default="基準1:偏差24bp以上の固定の規則")
    ap.add_argument("--block", type=float, default=10.0)
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    data = json.loads(args.src.read_text(encoding="utf-8"))
    series = {
        k: np.asarray(v["daily_lev1_bp"], dtype=float)
        for k, v in data["versions"].items()
        if v.get("daily_lev1_bp")
    }
    base = series[args.base]
    n = base.size
    idx = io.stationary_bootstrap_indices(n, args.block, 4000, np.random.default_rng(0))
    out = {}
    for k, x in series.items():
        if x.size != n:
            continue
        means = x[idx].mean(1)
        diff = (x[idx] - base[idx]).mean(1)
        out[k] = {
            "mean_bp_per_day": float(x.mean()),
            "ci": [float(v) for v in np.quantile(means, [0.025, 0.975])],
            "diff_vs_base": float((x - base).mean()),
            "diff_ci": [float(v) for v in np.quantile(diff, [0.025, 0.975])],
            "better_than_base": bool(np.quantile(diff, 0.025) > 0),
        }
    args.out.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"版{len(out)} 基準={args.base} 日数{n}")
    for k, r in sorted(out.items(), key=lambda kv: -kv[1]["mean_bp_per_day"])[:12]:
        print(
            f"{k[:38]:38s} 平均{r['mean_bp_per_day']:7.1f} 区間[{r['ci'][0]:.1f},{r['ci'][1]:.1f}] "
            f"差{r['diff_vs_base']:+.1f}[{r['diff_ci'][0]:.1f},{r['diff_ci'][1]:.1f}] "
            f"{'良' if r['better_than_base'] else ''}"
        )


if __name__ == "__main__":
    main()
