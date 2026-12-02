"""先行遅行の取引(偏差24bp以上)の費用後の値幅を、指標・会合の発表の前後の窓の中と外で比べる(点検D2)。"""

import argparse
import json
import sys
import tomllib
from pathlib import Path

import numpy as np
from scipy import stats

from fx_trader.flows import event_calendar as ec

SLIP_BP = 1.0


# {
#   "責務": {"main": "窓の内外の1取引の費用後の値幅を、銘柄をまとめて比べ、JSONへ保存する"},
#   "引数": [],
#   "戻り値": [],
#   "副作用": ["結果のJSONを書く"]
# }
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trades", type=Path, required=True)
    ap.add_argument("--db", type=Path, required=True)
    ap.add_argument("--config", type=Path, default=Path("config/xlag_trades.toml"))
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    cfg = tomllib.loads(args.config.read_text(encoding="utf-8"))
    times = ec.load_event_times(args.db)
    res = {}
    for kinds, before, after in [
        (("nfp", "us_cpi", "fomc"), 300, 1800),
        (("nfp", "us_cpi", "fomc"), 600, 3600),
        (("nfp", "us_cpi", "fomc", "boj", "ecb", "boe"), 300, 1800),
    ]:
        tt = ec.load_event_times(args.db, kinds)
        inside, outside = [], []
        for it in cfg["symbols"]:
            f = args.trades / f"{it['name']}.npz"
            if not f.exists():
                continue
            z = np.load(f)
            m = (z["thr"] >= 24.0) & (z["look"] == 3600) & (z["hold"] == 300)
            net = (z["pnl_bp"] - 2.0 * it["fee_bp_side"] - SLIP_BP)[m]
            near = ec.near_event(z["signal_s"][m], tt, before, after)
            inside.append(net[near])
            outside.append(net[~near])
        a, b = np.concatenate(inside), np.concatenate(outside)
        t = stats.ttest_ind(a, b, equal_var=False) if a.size > 5 else None
        res[f"{'+'.join(kinds)}|{before}|{after}"] = {
            "n_inside": int(a.size),
            "mean_inside_bp": float(a.mean()) if a.size else None,
            "n_outside": int(b.size),
            "mean_outside_bp": float(b.mean()),
            "welch_t": float(t.statistic) if t else None,
            "welch_p": float(t.pvalue) if t else None,
        }
    del times
    args.out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    for k, v in res.items():
        print(k, v)


if __name__ == "__main__":
    main()
