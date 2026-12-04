"""取引ごとの期待値の版(xlag_ev_run.py の出力)の過学習を検定する。

DSR(試した数で膨らむ最大シャープを基準にしたPSR)、MinTRL(必要な日数)、PBO(CSCV)を、
版ごとの日ごとの収益率(倍率1)から出す。設計: docs/features/integration-redesign.md の§9.3
"""

import argparse
import json
from pathlib import Path

import numpy as np

from fx_trader.analysis import inference_overfit as io


# {
#   "責務": {"main": "版ごとの日の系列から DSR・MinTRL・PBO を計算して、JSONと表で出す"},
#   "処理": ["日の系列が無い版を除く", "試行数は版の数と、前の測定を含む正直な数(--honest-trials)の両方で DSR を出す", "全版の行列でPBOを出す"],
#   "引数": [],
#   "戻り値": []
# }
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="src", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    # 試した数は測定のたびに増えるので、既定値を置かず呼ぶ側が数える
    ap.add_argument("--honest-trials", type=int, required=True, help="前の測定を含めた試した版の数")
    args = ap.parse_args()
    data = json.loads(args.src.read_text(encoding="utf-8"))
    series = {
        k: np.asarray(v["daily_lev1_bp"], dtype=float)
        for k, v in data["versions"].items()
        if v.get("daily_lev1_bp")
    }
    names = list(series)
    m = np.stack([series[k] for k in names], axis=1)
    n_days = m.shape[0]
    sr = np.array(
        [io.sharpe_ratio(m[:, j]) if m[:, j].std() > 0 else 0.0 for j in range(m.shape[1])]
    )
    var_sr = float(np.var(sr, ddof=1))
    rows = {}
    for j, k in enumerate(names):
        x = m[:, j]
        if x.std() == 0:
            continue
        sk, ku = io.moments(x)
        rows[k] = {
            "sharpe_daily": float(sr[j]),
            "psr_vs_zero": io.psr(sr[j], 0.0, n_days, sk, ku),
            "dsr_versions": io.dsr(sr[j], len(names), var_sr, n_days, sk, ku),
            "dsr_honest": io.dsr(sr[j], args.honest_trials, var_sr, n_days, sk, ku),
            "min_track_days": io.min_track_record_length(sr[j], 0.0, sk, ku),
            "breakeven_trials": io.dsr_breakeven_trials(sr[j], var_sr, n_days, sk, ku),
        }
    pbo = io.cscv_pbo(m, n_splits=16, metric="sharpe")
    out = {
        "days": n_days,
        "versions": len(names),
        "honest_trials": args.honest_trials,
        "var_sr": var_sr,
        "pbo": pbo["pbo"],
        "pbo_is_oos_slope": pbo["is_oos_slope"],
        "pbo_prob_loss": pbo["prob_loss"],
        "rows": rows,
    }
    args.out.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(
        f"日数{n_days} 版{len(names)} PBO {pbo['pbo']:.2f} 標本外の損の確率 {pbo['prob_loss']:.2f}"
    )
    for k, r in sorted(rows.items(), key=lambda kv: -kv[1]["sharpe_daily"])[:8]:
        print(
            f"{k[:40]:40s} SR{r['sharpe_daily']:.3f} PSR{r['psr_vs_zero']:.2f} "
            f"DSR({len(names)}){r['dsr_versions']:.2f} DSR({args.honest_trials}){r['dsr_honest']:.2f} "
            f"必要日数{r['min_track_days']:.0f} 基準0.95を保つ試行数{r['breakeven_trials']:.0f}"
        )


if __name__ == "__main__":
    main()
