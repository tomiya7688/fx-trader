"""1銘柄の取引表に、基準1(固定の規則)を当てて、費用後の1取引の平均と区間を出す。

銘柄を足す前の確認用。採用基準は事前に固定する(config/xlag_trades_bnb.toml の注記):
  費用後の1取引平均が正、取引200件以上、日ごとの合計のブートストラップ区間の下限が0超。
"""

import argparse
import json
import sys
import tomllib
from pathlib import Path

import numpy as np

from fx_trader.analysis import inference_overfit as io

SLIP_BP = 1.0


# {
#   "責務": {"take_first": "合図を時刻順に見て、前の保有が終わってから最初の合図だけを取る(1ポジションの口座)"},
#   "処理": ["entry_sの昇順に並べる", "前の決済時刻以降の合図だけ採る"],
#   "引数": {"entry": "約定時刻(秒)", "hold": "保有秒"},
#   "戻り値": ["採った行の添字"]
# }
def take_first(entry: np.ndarray, hold: int) -> np.ndarray:
    order = np.argsort(entry, kind="stable")
    keep = []
    free = -1
    for i in order:
        if entry[i] >= free:
            keep.append(i)
            free = entry[i] + hold
    return np.asarray(keep, dtype=int)


# {
#   "責務": {"main": "銘柄の取引表から基準1の成績を出して保存する"},
#   "処理": ["費用後の値幅=pnl-2*手数料-滑り", "採用基準の3条件を判定"],
#   "引数": [],
#   "戻り値": [],
#   "副作用": ["結果のJSONを書く"]
# }
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trades", type=Path, required=True)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--symbol", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--thr", type=float, default=24.0)
    ap.add_argument("--look", type=int, default=3600)
    ap.add_argument("--hold", type=int, default=300)
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    cfg = tomllib.loads(args.config.read_text(encoding="utf-8"))
    fee = next(s["fee_bp_side"] for s in cfg["symbols"] if s["name"] == args.symbol)
    z = np.load(args.trades / f"{args.symbol}.npz")
    m = (z["thr"] == args.thr) & (z["look"] == args.look) & (z["hold"] == args.hold)
    entry = z["entry_s"][m]
    net = z["pnl_bp"][m] - 2.0 * fee - SLIP_BP
    idx = take_first(entry, args.hold)
    entry, net = entry[idx], net[idx]
    day = entry // 86400
    days = np.unique(day)
    daily = np.array([net[day == d].sum() for d in days])
    rng = np.random.default_rng(0)
    bi = io.stationary_bootstrap_indices(daily.size, 5.0, 5000, rng)
    means = daily[bi].sum(axis=1) / max(net.size, 1)
    out = {
        "symbol": args.symbol,
        "rule": {"thr": args.thr, "look": args.look, "hold": args.hold},
        "n_trades": int(net.size),
        "n_days": int(days.size),
        "mean_net_bp": float(net.mean()) if net.size else None,
        "median_net_bp": float(np.median(net)) if net.size else None,
        "ci_low": float(np.quantile(means, 0.025)),
        "ci_high": float(np.quantile(means, 0.975)),
        "pass": bool(net.size >= 200 and net.mean() > 0 and np.quantile(means, 0.025) > 0),
    }
    args.out.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False))


if __name__ == "__main__":
    main()
