"""複利の模擬の年ごとの負けを、規則・費用・組み合わせに分解する。発注はしない。

1. 年×規則の、費用の前の平均、手数料、価格差の超過、差引(日クラスタのt値)。
2. 組み合わせを変えた複利の模擬(元手10万円)。割合は各案の最初の365日だけで較正する。
   案は結果を見た後に作ったので探索であり、採用には前向きの確認が要る。
3. 年ごとに、単純な合計・上限なしの複利・上限ありの複利を並べ、直前90日の同時数で毎月
   建玉の割合を決め直す版を測る。
出力: 標準出力と results/discovery/disc3_yen_decompose.json。
"""

import argparse
import json
import sys
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd
from disc3_yen_compound import (
    BASE_COST_BP,
    CALIB_DAYS,
    CAPITAL,
    CARRY_RATE,
    HOLD_MS,
    add_costs,
    extra_cost,
    latest_prices,
    metrics,
    yearly_returns,
)

from fx_trader.analysis.inference_overfit import stationary_bootstrap_ci
from fx_trader.discovery.breakdown import cost_breakdown
from fx_trader.discovery.yen_sim import DAY_MS, calibrate_fraction, simulate, trailing_fraction
from fx_trader.predict.adaptive import margin_carry_bp

# 建玉の割合を決め直す版の較正の日数。結果を見る前に固定した
TRAIL_DAYS = 90


# {
#   "責務": {"main": "分解の表と、組み合わせを変えた模擬の年ごとの結果を表示・保存する"},
#   "引数": [],
#   "戻り値": []
# }
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--disc", type=Path, default=Path("results/discovery/disc3_trades_all.csv"))
    ap.add_argument(
        "--oos", type=Path, default=Path("E:/program_files/soft/claude/tmp/disc3_oos_trades.csv")
    )
    ap.add_argument("--db", type=Path, default=Path("data/fx_trader.sqlite3"))
    ap.add_argument("--delay", default="5分")
    ap.add_argument("--before", default="2026-11-01", help="この日(UTC)より前の取引だけ使う")
    ap.add_argument("--lev", type=float, default=2.0)
    ap.add_argument("--out", type=Path, default=Path("results/discovery/disc3_yen_decompose.json"))
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    gmo = tomllib.loads(Path("config/gmo_symbols.toml").read_text(encoding="utf-8"))
    fee = gmo["fee_oneway_bp"]
    cut = pd.Timestamp(args.before, tz="UTC").value // 10**6
    t = pd.concat([pd.read_csv(args.disc), pd.read_csv(args.oos)], ignore_index=True)
    t = t[(t["delay"] == args.delay) & (t["ts"] < cut)].copy()
    t["hold_ms"] = t["rule"].map(HOLD_MS)
    price = latest_prices(args.db, sorted(t["sym"].unique()))
    t["min_jpy"] = t["sym"].map({s: price[s] * gmo["min_units"][s] for s in price})
    t["fee_bp"] = t["sym"].map({s: extra_cost(s, fee, "fee") for s in price})
    t["spread_bp"] = (
        t["sym"].map({s: extra_cost(s, fee, "fee_spread") for s in price}) - t["fee_bp"]
    )
    t["cost_bp"] = add_costs(t, fee, "fee_spread")
    # 持ち越しは独立に計算し、費用の合計と内訳が合うことを確かめる
    t["carry_bp"] = margin_carry_bp(t["ts"], t["ts"] + t["hold_ms"], rate=CARRY_RATE)
    if not np.allclose(t["cost_bp"], t["fee_bp"] + t["spread_bp"] + t["carry_bp"]):
        raise ValueError("費用の合計と内訳が一致しません")
    no_carry_cost = t["cost_bp"] - t["carry_bp"]
    split = (int(t["ts"].min()) // DAY_MS + CALIB_DAYS) * DAY_MS
    test = t[t["ts"] >= split]

    table = cost_breakdown(test, BASE_COST_BP)
    print(table.round(2).to_string(index=False))
    res: dict = {"分解": table.to_dict("records")}

    zero_fee = {s for s in price if fee[s] == 0}
    variants = {
        "全取引": lambda g: g,
        "crowd240を除く": lambda g: g[g["rule"] != "disc_crowd240"],
        "手数料0の銘柄だけ": lambda g: g[g["sym"].isin(zero_fee)],
        "手数料0の銘柄でcrowd240を除く": lambda g: g[
            g["sym"].isin(zero_fee) & (g["rule"] != "disc_crowd240")
        ],
    }
    first, last = split // DAY_MS, int(test["ts"].max()) // DAY_MS + 1
    for name, pick in variants.items():
        calib, g = pick(t[t["ts"] < split]), pick(test)
        f = calibrate_fraction(calib, args.lev)
        r = simulate(g, f, args.lev, CAPITAL)
        m = metrics(r, first, last)
        years = yearly_returns(r, first, last)
        res[name] = {"建玉の割合": f, "対象の件数": len(g), **m, "年ごと": years}
        print(
            f"\n== {name}: 割合{f:.3f} 件数{len(g)} 建てた{m['建てた件数']} 上限見送り{m['上限で見送り']}"
            f"\n   年率{m['年率(複利)']:+.1%} 最大の落ち込み{m['最大の落ち込み率']:.0%}"
            f" 最悪日{m['最悪日の収益率']:.1%} 半分以下{m['1年内に資本半分以下の確率']:.1%}"
            f" 1年後の中央値{m['1年後の資本の中央値円']:,.0f}円 5%点{m['1年後の資本の5%点円']:,.0f}円"
            f"\n   年ごと " + " ".join(f"{y}:{v:+.0%}" for y, v in years.items())
        )
    # 持ち越し費用を入れない版(他の記録との突き合わせ用)
    plain = t.assign(cost_bp=no_carry_cost)
    calib, g = plain[plain["ts"] < split], plain[plain["ts"] >= split]
    r = simulate(g, calibrate_fraction(calib, args.lev), args.lev, CAPITAL)
    res["持ち越しなしの全取引"] = {
        **metrics(r, first, last),
        "年ごと": yearly_returns(r, first, last),
    }
    print(f"持ち越しなしの全取引: 年率{res['持ち越しなしの全取引']['年率(複利)']:+.1%}")
    print(
        f"全期間の1取引の平均: 持ち越しなし{(test['net'] - no_carry_cost[test.index]).mean():+.2f}bp"
        f" 持ち越しあり{(test['net'] - test['cost_bp']).mean():+.2f}bp"
        f" 6時をまたぐ割合{(test['carry_bp'] > 0).mean():.1%}"
    )
    # 年ごとの食い違いの分解: 固定の円(上限なし・複利なし)→上限なしの複利→上限ありの複利
    print("\n== 年ごとの内訳(単純な合計 / 上限なしの複利 / 上限ありの複利 / 直近90日の割合)")
    for name in ("全取引", "crowd240を除く"):
        calib, g = variants[name](t[t["ts"] < split]), variants[name](test)
        f = calibrate_fraction(calib, args.lev)
        year = pd.to_datetime(g["ts"], unit="ms").dt.year
        flat = ((g["net"] - g["cost_bp"]).groupby(year).sum() * f / 1e4).to_dict()
        free = yearly_returns(simulate(g, f, 1e9, CAPITAL), first, last)
        capped = yearly_returns(simulate(g, f, args.lev, CAPITAL), first, last)
        # 直近の割合は、その案の取引だけの同時数で決め直す
        every = variants[name](t)
        every = every.assign(share=trailing_fraction(every, args.lev, TRAIL_DAYS))
        r = simulate(every[every["ts"] >= split], "share", args.lev, CAPITAL)
        m, trail = metrics(r, first, last), yearly_returns(r, first, last)
        res[f"内訳|{name}"] = {
            "単純な合計": {str(k): v for k, v in flat.items()},
            "上限なしの複利": free,
            "上限ありの複利": capped,
            "直近90日の割合": {**m, "年ごと": trail},
        }
        for y, v in capped.items():
            print(
                f"{name} {y}: {flat.get(int(y), 0):+.0%} / {free[y]:+.0%} / {v:+.0%} / {trail[y]:+.0%}"
            )
        print(
            f"{name} 直近90日: 年率{m['年率(複利)']:+.1%} 落ち込み{m['最大の落ち込み率']:.0%}"
            f" 最悪日{m['最悪日の収益率']:.1%} 半分以下{m['1年内に資本半分以下の確率']:.1%}"
            f" 1年後の中央値{m['1年後の資本の中央値円']:,.0f}円 5%点{m['1年後の資本の5%点円']:,.0f}円"
            f" 建てた{m['建てた件数']} 見送り{m['上限で見送り']}"
        )
    # 偶然か: 固定と直前の割合の、日ごとの対数の伸びの差(年あたり)と、較正の日数の周辺
    f = calibrate_fraction(t[t["ts"] < split], args.lev)
    days = np.arange(first, last + 1)

    def log_growth(r):
        pnl = np.array([r["daily"].get(int(d), 0.0) for d in days])
        equity = CAPITAL + np.cumsum(pnl)
        return np.diff(np.log(np.concatenate([[CAPITAL], equity])))

    fixed = log_growth(simulate(test, f, args.lev, CAPITAL))
    print("---- 直前の日数の周辺(全取引)。固定との差=日ごとの対数の伸びの差の年あたり")
    for window in (30, TRAIL_DAYS, 180, 365):
        every = t.assign(share=trailing_fraction(t, args.lev, window))
        r = simulate(every[every["ts"] >= split], "share", args.lev, CAPITAL)
        ci = stationary_bootstrap_ci((log_growth(r) - fixed) * 365)
        m, yr = metrics(r, first, last), yearly_returns(r, first, last)
        res[f"周辺|{window}日"] = {**m, "年ごと": yr, "固定との差": ci}
        print(
            f"{window}日: 年率{m['年率(複利)']:+.1%} 落ち込み{m['最大の落ち込み率']:.0%}"
            f" 2026年{yr['2026']:+.0%} 固定との差{ci['estimate']:+.3f}"
            f" (95%区間 {ci['ci'][0]:+.3f}〜{ci['ci'][1]:+.3f})"
        )
    args.out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
