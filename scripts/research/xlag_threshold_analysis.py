# {
#   "責務": {"xlag_threshold_analysis": "閾値(偏差の大きさ)ごと・銘柄ごとに、1取引の費用後の値幅を出し、固定の閾値の根拠(費用との釣り合い)を示す"},
#   "補足": ["取引の表(xlag_trades_run.py)を読む。排他なしの全合図なので、口座の取引より件数が多い。結果は集計だけ"]
# }
import argparse
import json
import sys
import tomllib
from pathlib import Path

import numpy as np

SLIP_BP = 1.0


# {
#   "責務": {"main": "閾値×銘柄の1取引の費用後の値幅と、損益分岐の偏差を出す"},
#   "引数": {},
#   "戻り値": [],
#   "副作用": ["集計のJSONを書き、表を標準出力に出す"]
# }
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trades", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("config/xlag_trades.toml"))
    parser.add_argument("--out", type=Path, default=Path("results/flows/xlag_threshold.json"))
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    cfg = tomllib.loads(args.config.read_text(encoding="utf-8"))
    out: dict = {}
    for item in cfg["symbols"]:
        path = args.trades / f"{item['name']}.npz"
        if not path.exists():
            continue
        z = np.load(path)
        net = z["pnl_bp"] - 2.0 * item["fee_bp_side"] - SLIP_BP
        cell = (z["look"] == 3600) & (z["hold"] == 300)
        rows = {}
        for thr in sorted(set(z["thr"].tolist())):
            m = cell & (z["thr"] == thr)
            rows[f"{thr:g}"] = {
                "n": int(m.sum()),
                "mean_net_bp": float(net[m].mean()) if m.any() else None,
                "win": float((net[m] > 0).mean()) if m.any() else None,
            }
        # 偏差を、直近1時間の1秒の変動で割った強さ(z)の帯ごと
        zdev = z["abs_dev"] / np.where(z["vol1h"] > 0, z["vol1h"], np.nan)
        bands = {}
        edges = [0, 2, 4, 6, 8, 12, 1e9]
        for lo, hi in zip(edges[:-1], edges[1:], strict=True):
            m = cell & (zdev >= lo) & (zdev < hi) & np.isfinite(zdev)
            bands[f"{lo:g}-{hi:g}"] = {
                "n": int(m.sum()),
                "mean_net_bp": float(net[m].mean()) if m.any() else None,
            }
        out[item["name"]] = {"fee_side": item["fee_bp_side"], "by_thr": rows, "by_z": bands}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(
        "銘柄 手数料片道 | 閾値ごと(件数:費用後の平均bp) | 強さz(偏差/1時間変動)の帯(件数:平均bp)"
    )
    for name, v in out.items():
        a = " ".join(
            f"{k}:{r['n']}:{r['mean_net_bp']:+.1f}" for k, r in v["by_thr"].items() if r["n"]
        )
        b = " ".join(
            f"{k}:{r['n']}:{r['mean_net_bp']:+.1f}" for k, r in v["by_z"].items() if r["n"]
        )
        print(f"{name} {v['fee_side']} | {a} | {b}")


if __name__ == "__main__":
    main()
