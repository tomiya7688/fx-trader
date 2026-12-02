# {
#   "責務": {"flow_xlag_regime_run": "前日までの建玉・偏り・資金調達率が、翌日の先行遅行の稼ぎや大きく動く日を示すかを測る"},
#   "補足": [
#     "特徴はすべて前日(UTC)までの値で、当日の値は使わない。結果を見る前に特徴と順位の測り方を固定している",
#     "目的の値は、偏差24bp以上の候補の口座の日ごとの値(手元にだけある)。順位相関と、上位10日に入る日の前日の特徴の差を出す"
#   ]
# }
import argparse
import datetime as dt
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

FEATURES = ["oi_change", "taker_ratio", "ls_ratio", "top_ratio", "funding"]


# {
#   "責務": {"daily_features": "銘柄の日ごとの特徴(その日の終わりの値)を作る"},
#   "引数": {"root": "指標の保存先", "symbol": "銘柄"},
#   "戻り値": "日付を添字にした特徴の表"
# }
def daily_features(root: Path, symbol: str) -> pd.DataFrame:
    parts = [pd.read_csv(p) for p in sorted((root / "metrics" / symbol).glob("*.csv"))]
    data = pd.concat(parts, ignore_index=True)
    data["time"] = pd.to_datetime(data["create_time"])
    data["day"] = data["time"].dt.date
    grouped = data.groupby("day")
    out = pd.DataFrame(
        {
            "oi": grouped["sum_open_interest_value"].last(),
            "taker_ratio": grouped["sum_taker_long_short_vol_ratio"].mean(),
            "ls_ratio": grouped["count_long_short_ratio"].mean(),
            "top_ratio": grouped["sum_toptrader_long_short_ratio"].mean(),
        }
    )
    out["oi_change"] = np.log(out["oi"]).diff()
    fund = [pd.read_csv(p) for p in sorted((root / "funding" / symbol).glob("*.csv"))]
    if fund:
        f = pd.concat(fund, ignore_index=True)
        f["day"] = pd.to_datetime(f["calc_time"], unit="ms").dt.date
        out["funding"] = f.groupby("day")["last_funding_rate"].sum()
    else:
        out["funding"] = np.nan
    return out


# {
#   "責務": {"main": "特徴と日ごとの値を合わせ、順位相関と上位日の差を出す"},
#   "引数": {},
#   "戻り値": [],
#   "副作用": ["結果のJSONを書く"]
# }
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--daily", type=Path, required=True)
    parser.add_argument("--metrics", type=Path, required=True)
    parser.add_argument("--key", default="th24_lat500_slip1")
    parser.add_argument("--symbols", nargs="+", default=["BTCUSDT", "ETHUSDT", "XRPUSDT"])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    saved = np.load(args.daily)
    base = dt.date(1970, 1, 1)
    dates = [base + dt.timedelta(days=int(d)) for d in saved["days"]]
    value = pd.Series(saved[args.key], index=dates)
    top = value.rank(ascending=False) <= 10
    result: dict = {"key": args.key, "days": len(value), "symbols": {}}
    for symbol in args.symbols:
        table = daily_features(args.metrics, symbol)
        # 前日の値を、当日の判断に使う
        known = table[FEATURES].shift(1).reindex(value.index)
        rows = {}
        for name in FEATURES:
            x = known[name]
            ok = x.notna()
            if ok.sum() < 60:
                continue
            rho, p = stats.spearmanr(x[ok], value[ok])
            top_mean, rest_mean = x[ok & top].mean(), x[ok & ~top].mean()
            # 上位日の前日の特徴が、残りの日の分布のどこにあるか(百分位)
            pct = float((x[ok & ~top] < top_mean).mean())
            _, p_mw = stats.mannwhitneyu(x[ok & top], x[ok & ~top])
            rows[name] = {
                "days": int(ok.sum()),
                "spearman": float(rho),
                "p": float(p),
                "top_mean": float(top_mean),
                "rest_mean": float(rest_mean),
                "top_percentile": pct,
                "p_top_vs_rest": float(p_mw),
            }
        result["symbols"][symbol] = rows
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    for symbol, rows in result["symbols"].items():
        for name, r in rows.items():
            print(
                f"{symbol} {name} rho={r['spearman']:+.3f} p={r['p']:.3f} "
                f"上位日の前日の百分位={r['top_percentile']:.2f} p_top={r['p_top_vs_rest']:.3f}"
            )


if __name__ == "__main__":
    main()
