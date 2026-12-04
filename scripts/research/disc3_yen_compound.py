"""3規則を、元手10万円から資本に応じて建てる(複利)模擬で測る。発注はしない。

較正: 最初の365日の同時数の99%点だけで建玉の割合を決め、残りの期間だけを評価する。
費用: 取引表の往復2bpに加える案を3つ(なし、GMOの手数料、手数料+実測の価格差の超過分)。
手数料を入れる案は、日本時間6時をまたぐ建玉の持ち越し費用(1日0.04%、仮置き)も足す。
最小注文: config/gmo_symbols.toml の数量×直近の価格(--prices、概算)。
注意: 局面で絞る案は、同じ期間で局面を見つけているので楽観的。含み損は資本に入れない。
出力: 標準出力と results/discovery/disc3_yen_compound.json。
"""

import argparse
import json
import sqlite3
import sys
import tomllib
from contextlib import closing
from pathlib import Path

import numpy as np
import pandas as pd
from fx_trader.discovery.yen_sim import DAY_MS, calibrate_fraction, simulate

from fx_trader.integration.expected_profit import SPREAD_BP
from fx_trader.predict.adaptive import margin_carry_bp

HOLD_MS = {"disc_spike60": 3_600_000, "disc_bounce60": 3_600_000, "disc_crowd240": 14_400_000}
CAPITAL = 100_000.0
CALIB_DAYS = 365
BASE_COST_BP = 2.0  # 取引表の損益に既に入っている往復費用
CARRY_RATE = 0.0004  # 証拠金の持ち越し費用(1日)。docs/features/adaptive-weighting.md の仮置き
UNKNOWN_SPREAD_BP = 5.7  # 実測のない銘柄は、実測の中の最大を仮定する


# {
#   "責務": {"latest_prices": "GMOの約定の足の直近の終値を銘柄ごとに読む"},
#   "引数": {"db": "足の保存先", "symbols": "銘柄の一覧"},
#   "戻り値": {"result": "{銘柄: 価格(円)}。ない銘柄は例外"}
# }
def latest_prices(db: Path, symbols) -> dict:
    out = {}
    with closing(sqlite3.connect(f"file:{db.as_posix()}?mode=ro", uri=True)) as c:
        for s in symbols:
            r = c.execute(
                "select cast(close as real) from bars where source='gmo_crypto' and symbol=?"
                " and timeframe='1m' and price_type='trade' order by start_ms desc limit 1",
                (s,),
            ).fetchone()
            if r is None:
                raise ValueError(f"{s} の約定の足がありません")
            out[s] = r[0]
    return out


# {
#   "責務": {"extra_cost": "取引表の往復2bpに加える費用(bp)を、銘柄と案から返す"},
#   "引数": {"sym": "銘柄", "fee": "片道手数料(bp)の表", "case": "none/fee/fee_spread"},
#   "戻り値": {"result": "追加の往復費用(bp)"}
# }
def extra_cost(sym: str, fee: dict, case: str) -> float:
    if case == "none":
        return 0.0
    cost = 2 * fee[sym]
    if case == "fee_spread":
        cost += max(SPREAD_BP.get(sym, UNKNOWN_SPREAD_BP) - BASE_COST_BP, 0.0)
    return cost


# {
#   "責務": {"add_costs": "取引表の往復2bpに加える費用(bp)を、取引ごとに返す。複利の模擬と分解のスクリプトが使う(固定の建玉のdisc3_yen.pyは使わず、持ち越しを含まない)"},
#   "処理": ["銘柄ごとの手数料(と価格差の超過分)を足す", "手数料を入れる案は、日本時間6時をまたぐ建玉の持ち越し費用も足す"],
#   "引数": {"t": "取引表(ts,hold_ms,sym)", "fee": "片道手数料(bp)の表", "case": "none/fee/fee_spread"},
#   "戻り値": {"result": "行ごとの追加の往復費用(bp)"}
# }
def add_costs(t: pd.DataFrame, fee: dict, case: str) -> pd.Series:
    base = t["sym"].map(lambda s: extra_cost(s, fee, case))
    if case == "none":
        return base
    return base + margin_carry_bp(t["ts"], t["ts"] + t["hold_ms"], rate=CARRY_RATE)


# {
#   "責務": {"metrics": "模擬の結果から、年率・最悪日・最大の落ち込み・破産確率を求める"},
#   "処理": ["確定日の損益を全日に0埋めして日次の収益率にする", "定常ブートストラップ(平均ブロック10日)で365日の複利の道を作る"],
#   "引数": {"r": "simulateの結果", "first": "評価の最初の日", "last": "評価の最後の日"},
#   "戻り値": {"result": "指標の辞書"}
# }
def metrics(r: dict, first: int, last: int) -> dict:
    days = np.arange(first, last + 1)
    pnl = np.array([r["daily"].get(int(d), 0.0) for d in days])
    equity = CAPITAL + np.cumsum(pnl)
    prev = np.concatenate([[CAPITAL], equity[:-1]])
    ret = pnl / prev
    peak = np.maximum.accumulate(np.concatenate([[CAPITAL], equity]))[1:]
    years = len(days) / 365
    rng = np.random.default_rng(7)
    n, paths = len(ret), 2000
    idx = np.empty((paths, 365), dtype=int)
    idx[:, 0] = rng.integers(n, size=paths)
    for j in range(1, 365):
        jump = rng.random(paths) < 0.1
        idx[:, j] = np.where(jump, rng.integers(n, size=paths), (idx[:, j - 1] + 1) % n)
    walk = np.cumprod(1 + ret[idx], axis=1)
    return {
        "評価日数": len(days),
        "最後の資本円": float(r["final"]),
        "年率(複利)": float((max(r["final"], 0) / CAPITAL) ** (1 / years) - 1),
        "最悪日の収益率": float(ret.min()),
        "最大の落ち込み率": float(np.max(1 - equity / peak)),
        "1年後の資本の中央値円": float(CAPITAL * np.median(walk[:, -1])),
        "1年後の資本の5%点円": float(CAPITAL * np.percentile(walk[:, -1], 5)),
        "1年内に資本半分以下の確率": float((walk.min(axis=1) <= 0.5).mean()),
        "建てた件数": r["taken"],
        "上限で見送り": r["skipped_cap"],
        "最小注文で見送り": r["skipped_min"],
        "建てた直後の最大の倍率": float(r["max_exposure"]),
        "損の確定後の最大の倍率": float(r["max_exposure_after_loss"]),
    }


# {
#   "責務": {"yearly_returns": "確定日の損益から、暦年ごとの資本の増減率を返す"},
#   "引数": {"r": "simulateの結果", "first": "評価の最初の日", "last": "評価の最後の日"},
#   "戻り値": {"result": "{年: 増減率}"}
# }
def yearly_returns(r: dict, first: int, last: int) -> dict:
    days = np.arange(first, last + 1)
    pnl = pd.Series([r["daily"].get(int(d), 0.0) for d in days])
    equity = CAPITAL + pnl.cumsum()
    year = pd.to_datetime(days * DAY_MS, unit="ms").year
    end = equity.groupby(year).last()
    start = end.shift(1).fillna(CAPITAL)
    return {str(y): float(v) for y, v in (end / start - 1).items()}


# {
#   "責務": {"main": "全取引と局面で絞る案を、3つの費用と割合の感度で模擬して表示・保存する"},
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
    ap.add_argument("--out", type=Path, default=Path("results/discovery/disc3_yen_compound.json"))
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    gmo = tomllib.loads(Path("config/gmo_symbols.toml").read_text(encoding="utf-8"))
    cut = pd.Timestamp(args.before, tz="UTC").value // 10**6
    t = pd.concat([pd.read_csv(args.disc), pd.read_csv(args.oos)], ignore_index=True)
    t = t[(t["delay"] == args.delay) & (t["ts"] < cut)].copy()
    t["hold_ms"] = t["rule"].map(HOLD_MS)
    price = latest_prices(args.db, sorted(t["sym"].unique()))
    t["min_jpy"] = t["sym"].map({s: price[s] * gmo["min_units"][s] for s in price})
    split = (int(t["ts"].min()) // DAY_MS + CALIB_DAYS) * DAY_MS
    calib, test = t[t["ts"] < split], t[t["ts"] >= split]
    gate = (
        ((test["rule"] == "disc_spike60") & (test["荒さ"] == "荒れ"))
        | ((test["rule"] == "disc_crowd240") & (test["JST時間帯"].astype(str) == "12"))
        | (test["rule"] == "disc_bounce60")
    )
    f = calibrate_fraction(calib, args.lev)
    first, last = split // DAY_MS, int(test["ts"].max()) // DAY_MS + 1
    res = {
        "建玉の割合": f,
        "較正の取引": len(calib),
        "最小注文円": {s: round(price[s] * gmo["min_units"][s]) for s in price},
    }
    print(f"建玉の割合 {f:.4f}(較正 {len(calib)}件)、評価 {len(test)}件、上限{args.lev}倍")
    for name, g in (("全取引", test), ("局面で絞る(楽観的)", test[gate])):
        for case in ("none", "fee", "fee_spread"):
            g2 = g.assign(cost_bp=add_costs(g, gmo["fee_oneway_bp"], case))
            m = metrics(simulate(g2, f, args.lev, CAPITAL), first, last)
            res[f"{name}|{case}"] = m
            print(f"\n== {name} 費用={case} 追加平均{g2['cost_bp'].mean():.2f}bp")
            for k, v in m.items():
                print(f"   {k}: {v:,.4g}" if isinstance(v, float) else f"   {k}: {v}")
    # 感度: 建玉の割合は較正で決めた値が本線。ほかの値は選ばず、前提の影響を見るためだけに出す
    print("\n== 感度(全取引・局面で絞る、割合ごと。年率/最大の落ち込み率/半分以下の確率)")
    for name, g in (("全取引", test), ("局面で絞る(楽観的)", test[gate])):
        for case in ("fee", "fee_spread"):
            g2 = g.assign(cost_bp=add_costs(g, gmo["fee_oneway_bp"], case))
            for frac in (0.05, 0.1, 0.2, f):
                r = simulate(g2, frac, args.lev, CAPITAL)
                m = metrics(r, first, last)
                res[f"感度|{name}|{case}|{frac:.3f}"] = m
                print(
                    f"   {name} {case} f={frac:.3f}: {m['年率(複利)']:+.1%} /"
                    f" {m['最大の落ち込み率']:.0%} / {m['1年内に資本半分以下の確率']:.1%}"
                )
            by_year = yearly_returns(simulate(g2, f, args.lev, CAPITAL), first, last)
            res[f"年ごと|{name}|{case}"] = by_year
            print("     年ごと " + " ".join(f"{y}:{v:+.0%}" for y, v in by_year.items()))
    args.out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
