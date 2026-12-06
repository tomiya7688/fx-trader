# {
#   "責務": {"r38_xrp_dayshift_null": "R38の合図の時刻を日単位でずらし、同じ向きと同じ時刻での平均を帰無として測る"},
#   "補足": [
#     "入力は r38_xrp_rebound_audit.py が書く合図ごとの表です。学び直しはしません",
#     "向きと時刻(日の中の位置)は元のままで、日だけをずらします。合図の選び方の効きを見ます",
#     "結果を見た後に足した確認です。合否には使いません"
#   ]
# }
import argparse
import importlib.util
import json
import sys
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd

CONFIG = Path("config/r38_xrp_rebound_audit.toml")
DAY_MS = 86_400_000


# {
#   "責務": {"null_means": "日をずらした時の、費用後の平均(bp)を、ずらし幅ごとに返す"},
#   "処理": ["ずらし幅ごとに合図の時刻へ日数を足し、次の始値で入って60分後に出る平均を求める"],
#   "引数": {
#     "audit": "監査の台本のモジュール", "bars": "足", "ts": "合図の時刻(ms)", "side": "向き",
#     "setup": "監査の条件", "shifts": "ずらす日数の列"
#   },
#   "戻り値": ["ずらし幅ごとの平均(bp)。約定が1件もなければnan"]
# }
def null_means(audit, bars, ts, side, setup, shifts):
    found = []
    for shift in shifts:
        gross, ok = audit.next_trade(
            bars, ts + shift * DAY_MS, side, setup["horizon_min"], setup["entry_wait_min"]
        )
        found.append(float(np.mean(gross[ok]) - setup["judge_cost_bp"]) if ok.any() else np.nan)
    return np.array(found)


# {
#   "責務": {"summarize": "実際の平均を、帰無の分布の中に置く"},
#   "引数": {"real": "実際の平均(bp)", "null": "帰無の平均の列"},
#   "戻り値": ["帰無の本数、平均、標準偏差、95%点、実際以上の割合(片側、+1補正)の対応"]
# }
def summarize(real: float, null: np.ndarray) -> dict:
    null = null[np.isfinite(null)]
    return {
        "n_null": int(len(null)),
        "null_mean": float(null.mean()),
        "null_sd": float(null.std(ddof=1)),
        "null_p95": float(np.quantile(null, 0.95)),
        "real": float(real),
        "p_one_sided": float((1 + (null >= real).sum()) / (1 + len(null))),
    }


# {
#   "責務": {"main": "5%と10%の表で、日をずらした帰無を測りJSONへ書く"},
#   "引数": {},
#   "戻り値": [],
#   "副作用": ["results/analysis/r38_dayshift_null.json を書きます"]
# }
def main() -> None:
    parser = argparse.ArgumentParser(description="日をずらす帰無を測ります")
    parser.add_argument("--db", type=Path, default=Path("data/fx_trader.sqlite3"))
    parser.add_argument("--max-shift", type=int, default=120)
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    spec = importlib.util.spec_from_file_location(
        "r38_audit", Path(__file__).with_name("r38_xrp_rebound_audit.py")
    )
    audit = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(audit)
    setup = tomllib.loads(CONFIG.read_text(encoding="utf-8"))
    shifts = [k for k in range(-args.max_shift, args.max_shift + 1) if abs(k) >= 2]
    folder, found = Path("results/analysis"), {}
    for share in (*setup["report_shares"], setup["share"]):
        table = pd.read_csv(folder / f"r38_trades_share{share}.csv")
        ts, side = table.ts_ms.to_numpy(np.int64), table.side.to_numpy(float)
        # 最終確認の期間を読まないよう、足は最後の合図の翌日までに切る(それより後へずらした分は約定なし)
        bars = audit._bars(args.db, setup["source"], setup["symbol"], int(ts.max()) + DAY_MS)
        real_gross, ok = audit.next_trade(
            bars, ts, side, setup["horizon_min"], setup["entry_wait_min"]
        )
        real = float(np.mean(real_gross[ok]) - setup["judge_cost_bp"])
        null = null_means(audit, bars, ts, side, setup, shifts)
        found[str(share)] = summarize(real, null) | {"n_signals": int(len(ts))}
    (folder / "r38_dayshift_null.json").write_text(json.dumps(found, indent=1), encoding="utf-8")
    print(json.dumps(found))


if __name__ == "__main__":
    main()
