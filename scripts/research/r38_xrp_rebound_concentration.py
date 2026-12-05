# {
#   "責務": {"r38_xrp_rebound_concentration": "監査の合図ごとの表から、集中、区間、約定の幅、持ち越しの境目を測る"},
#   "補足": ["入力は r38_xrp_rebound_audit.py が書く表です。学び直しはしません"]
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
HOUR_MS = 3_600_000
DAY_MS = 86_400_000
CARRY_MS = 21 * HOUR_MS  # 日本の6時(持ち越し手数料の境目)


# {
#   "責務": {"measure": "1つの割合の表から、日への集中と1件の平均の区間をまとめる"},
#   "引数": {"path": "合図ごとの表", "cost_bp": "往復の費用(bp)"},
#   "戻り値": ["件数、日の数、上位の日の合計、区間、約定の幅、境目をまたぐ割合の対応"]
# }
def measure(path: Path, cost_bp: float) -> dict:
    table = pd.read_csv(path).dropna(subset=["next_spot"])
    table["net"] = table.next_spot - cost_bp
    stamp = pd.to_datetime(table.ts_ms, unit="ms")
    daily = table.groupby(stamp.dt.date).net.sum()
    ranked = daily.sort_values(ascending=False)
    monthly = table.groupby(stamp.dt.to_period("M")).net.agg(["sum", "count"])
    # 月の塊を引き直して、1件の平均の区間を出します
    drawn = np.random.default_rng(0).integers(0, len(monthly), (5000, len(monthly)))
    means = monthly["sum"].values[drawn].sum(1) / monthly["count"].values[drawn].sum(1)
    gap = table.next_spot - table.adverse_spot
    crosses = (table.ts_ms - CARRY_MS) // DAY_MS != (table.ts_ms + HOUR_MS - CARRY_MS) // DAY_MS
    return {
        "trades": len(table),
        "days": len(daily),
        "total_bp": float(daily.sum()),
        "top10_days_bp": float(ranked.head(10).sum()),
        "mean_bp_95": [float(v) for v in np.quantile(means, [0.025, 0.975])],
        "adverse_gap_median_bp": float(gap.median()),
        "adverse_gap_mean_bp": float(gap.mean()),
        "carry_cross_share": float(crosses.mean()),
    }


# {
#   "責務": {"delayed": "入りと出を分単位で遅らせた時の、費用後の平均と1件あたりの件数を返す"},
#   "処理": ["判断の時刻に遅れを足し、その後の最初の約定の足の始値で入り、60分後に出ます"],
#   "引数": {"path": "合図ごとの表", "db": "足の保存先", "setup": "監査の条件", "delays": "遅れの分の列"},
#   "戻り値": ["銘柄と遅れごとの件数と平均(bp)の対応"],
#   "補足": ["結果を見た後の追加の確認です。合否には使いません"]
# }
def delayed(path: Path, db: Path, setup: dict, delays: tuple) -> dict:
    spec = importlib.util.spec_from_file_location(
        "r38_audit", Path(__file__).with_name("r38_xrp_rebound_audit.py")
    )
    audit = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(audit)
    table = pd.read_csv(path)
    ts, side = table.ts_ms.to_numpy(np.int64), table.side.to_numpy(float)
    end_ms = int(ts.max()) + DAY_MS
    found = {}
    for symbol in (setup["symbol"], setup["shortable_symbol"]):
        bars = audit._bars(db, setup["source"], symbol, end_ms)
        for delay in delays:
            gross, ok = audit.next_trade(
                bars,
                ts + delay * audit.MIN_MS,
                side,
                setup["horizon_min"],
                setup["entry_wait_min"],
            )
            found[f"{symbol}_delay{delay}min"] = {
                "n": int(ok.sum()),
                "net_bp": float(np.mean(gross[ok]) - setup["judge_cost_bp"]),
            }
    return found


# {
#   "責務": {"main": "2つの割合の値をJSONへ書く"},
#   "引数": {},
#   "戻り値": [],
#   "副作用": ["results/analysis へ書きます"]
# }
def main() -> None:
    parser = argparse.ArgumentParser(description="監査の集中と遅れを測ります")
    parser.add_argument("--db", type=Path, default=Path("data/fx_trader.sqlite3"))
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    folder = Path("results/analysis")
    setup = tomllib.loads(CONFIG.read_text(encoding="utf-8"))
    shares = [*setup["report_shares"], setup["share"]]
    found = {
        str(s): measure(folder / f"r38_trades_share{s}.csv", setup["judge_cost_bp"]) for s in shares
    }
    for share in shares:
        path = folder / f"r38_trades_share{share}.csv"
        found[str(share)]["delay"] = delayed(path, args.db, setup, (0, 1, 2, 5))
    (folder / "r38_concentration.json").write_text(json.dumps(found, indent=1), encoding="utf-8")
    print(json.dumps(found))


if __name__ == "__main__":
    main()
