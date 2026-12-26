# {
#   "責務": {"fx_factors_run": "固定した通貨の要因の組(FX6)を測り、期間ごとの成績と合否を書く"},
#   "処理": [
#     "config/fx_factors.toml を読み、FREDのCSVから表を作る",
#     "要因ごとと組み合わせの日の損益を作り、期間ごとの成績と相関を出す",
#     "事前の合否を当て、results/fx_factors/summary.json に書く"
#   ],
#   "引数": {"--fred-dir": "FREDのCSV(系列名.csv)のフォルダ", "--lag-months": "公表の遅れ(月)の上書き"},
#   "補足": ["設計: docs/features/fx-factors.md"]
# }
import argparse
import datetime as dt
import json
import tomllib
from pathlib import Path

import numpy as np

from fx_trader.flows.analyze import bonferroni_t
from fx_trader.predict.fx_factors import (
    backtest,
    build_panel,
    publication_lags,
    read_fred_csv,
    stats,
)

ROOT = Path(__file__).resolve().parents[2]


# {
#   "責務": {"main": "測って書く"},
#   "副作用": {"ファイル": "results/fx_factors/summary.json と日の損益のCSV"}
# }
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fred-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "fx_factors")
    # 感度の確認。指定すると設定の代わりに全系列へ同じ遅れ(月)を当てる
    parser.add_argument("--lag-months", type=int, default=None)
    args = parser.parse_args()
    config = tomllib.loads((ROOT / "config" / "fx_factors.toml").read_text(encoding="utf-8"))
    periods = {
        name: (dt.date.fromisoformat(a), dt.date.fromisoformat(b))
        for name, (a, b) in config["periods"].items()
    }
    currencies = config["currencies"]
    fx = {}
    rates = {}
    for name, spec in currencies.items():
        dates, values = read_fred_csv(args.fred_dir / f"{spec['fx']}.csv")
        fx[name] = (dates, values, bool(spec["usd_per_unit"]))
        rates[name] = read_fred_csv(args.fred_dir / f"{spec['rate']}.csv")
    usd = read_fred_csv(args.fred_dir / f"{config['usd']['rate']}.csv")
    # バリューの5.5年前の範囲を含めるため、発見の期間より前から読む
    first = periods["discovery"][0] - dt.timedelta(days=int(6 * 365.25))
    series = {name: spec["rate"] for name, spec in currencies.items()}
    series["USD"] = config["usd"]["rate"]
    lags = publication_lags(ROOT / "config" / "fred_publication_lag.toml", series)
    if args.lag_months is not None:
        lags = dict.fromkeys(series, args.lag_months)
    panel = build_panel(fx, rates, usd, first, periods["recent"][1], lags)
    spec = config["portfolio"]
    cost = np.array([currencies[name]["cost_bp"] for name in panel.names], dtype=np.float64)
    result = backtest(
        panel,
        int(spec["long_short"]),
        int(spec["momentum_days"]),
        tuple(spec["value_years"]),
        cost,
        float(spec["swap_markup"]),
    )
    need_t = bonferroni_t(int(config["trials"]))
    days = np.array([d.toordinal() for d in result.days])
    out: dict = {"need_t": need_t, "fixed_on": config["fixed_on"], "factors": {}}
    for name, pnl in result.pnl.items():
        table = {}
        for period, (a, b) in periods.items():
            keep = (days >= a.toordinal()) & (days < b.toordinal())
            table[period] = stats(pnl[keep], result.cost[name][keep])
        a, b = periods["confirm"][0], periods["recent"][1]
        keep = (days >= a.toordinal()) & (days < b.toordinal())
        table["confirm+recent"] = stats(pnl[keep], result.cost[name][keep])
        confirm, recent = table["confirm"], table["recent"]
        passed = (
            confirm.get("annual_return", -1) > 0
            and recent.get("annual_return", -1) > 0
            and table["confirm+recent"].get("t", 0) >= need_t
        )
        out["factors"][name] = {"periods": table, "passed": bool(passed)}
    # 要因どうしの相関(発見の期間より後、全部の要因が建てている日)
    start = periods["discovery"][0].toordinal()
    keep = (days >= start) & np.all([result.pnl[n] != 0 for n in result.pnl], axis=0)
    names = list(result.pnl)
    matrix = np.corrcoef([result.pnl[n][keep] for n in names])
    out["correlation"] = {
        a: {b: float(matrix[i, j]) for j, b in enumerate(names)} for i, a in enumerate(names)
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "summary.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    lines = ["day," + ",".join(names)]
    for i, day in enumerate(result.days):
        if day >= periods["discovery"][0]:
            lines.append(day.isoformat() + "," + ",".join(f"{result.pnl[n][i]:.8f}" for n in names))
    (args.out / "daily_pnl.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"補正したt値の基準: {need_t:.2f}")
    for name, item in out["factors"].items():
        cells = []
        for period in ("discovery", "confirm", "recent", "confirm+recent"):
            row = item["periods"][period]
            cells.append(
                f"{period} 年{row['annual_return']:+.1%} SR{row['sharpe']:.2f} "
                f"日勝{row['day_win']:.0%} 落{row['max_drawdown']:.1%} t={row['t']:.2f}"
            )
        print(f"{name}: {'合格' if item['passed'] else '不合格'} | " + " | ".join(cells))
    print(
        "相関",
        {a: {b: round(v, 2) for b, v in row.items()} for a, row in out["correlation"].items()},
    )


if __name__ == "__main__":
    main()
