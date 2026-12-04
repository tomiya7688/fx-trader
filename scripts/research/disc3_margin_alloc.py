"""3規則の建玉を「空いている証拠金」で決めると、元手10万円の円がどう変わるかを測る(探索)。

背景: disc3_yen.py は1取引の建玉を、最大の同時数でも上限に収まる固定の円にする。
  同時数の平均は最大よりずっと小さいので、証拠金の大半が使われていない可能性がある。
比べる建て方:
  - 固定(R16の再現): 1取引 = 上限×元手 / 最大同時数。滑りなし、費用は取引表の往復2bp。
  - 空き証拠金: 入りの時点で空いている証拠金の範囲で、1取引 = min(上限×元手/k, 空き)。いつでも上限内。
費用の2通り:
  - 表の仮定: 取引表の費用後(往復2bpを引いた値)のまま。
  - 正本: 往復2bpを足し戻し、GMOの実測スプレッドの中央値と、レバレッジ手数料の往復
    (config/gmo_symbols.toml)を引く。スプレッドが未測定の銘柄は、測った5銘柄の最大(5.7bp)を置く。
滑り: 建玉に応じた往復の滑りを、規則4の容量曲線(docs/features/sizing-and-capacity.md 実測3)から補間する。
  60分・240分の保有に当てた借りもので、限界として扱う。
k の選び方: 前半の日で年の円が最大の k を選び、後半の日の値を主の数字にする(全期間の値は探索)。
出力: 標準出力と results/discovery/disc3_margin_alloc.json。投資の助言ではない。
"""

import argparse
import json
import sys
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from disc3_yen import CAPITAL, HOLD_MIN, stationary_paths  # noqa: E402

# GMOのレバレッジのティッカーのスプレッド中央値(bp)。出典: src/fx_trader/integration/expected_profit.py の注記
SPREAD_BP = {"BTC": 2.7, "ETH": 5.7, "XRP": 4.1, "SOL": 5.1, "DOGE": 2.1}
SPREAD_UNKNOWN_BP = 5.7
TABLE_COST_BP = 2.0
# 容量曲線(建玉の円 → 往復の滑りbp)。未掲載の銘柄はADAの曲線を置く(保守側)
CAP_YEN = [1e4, 3e4, 1e5, 3e5, 1e6]
SLIP_BP = {
    "BTC": [0.0, 0.0, 0.5, 2.3, 5.4],
    "ETH": [0.0, 0.2, 2.2, 4.8, 8.2],
    "XRP": [0.0, 0.3, 2.1, 4.7, 8.0],
    "SOL": [0.3, 1.9, 4.2, 6.8, 10.0],
    "DOGE": [0.0, 1.1, 3.5, 6.5, 10.0],
    "ADA": [1.4, 3.7, 7.2, 10.8, 14.6],
}


# {
#   "責務": {"slip_bp": "建玉の円から往復の滑り(bp)を、容量曲線の対数補間で返す"},
#   "処理": ["銘柄の曲線を選ぶ(未掲載はADA)", "建玉の対数で補間する"],
#   "引数": {"sym": "銘柄", "notional": "建玉(円)"},
#   "戻り値": {"result": "往復の滑り(bp)"}
# }
def slip_bp(sym: str, notional: float) -> float:
    curve = SLIP_BP.get(sym, SLIP_BP["ADA"])
    return float(np.interp(np.log(notional), np.log(CAP_YEN), curve))


# {
#   "責務": {"canonical_net": "取引表の費用後のbpを、正本の費用(実測スプレッド+手数料の往復)に置き換える"},
#   "処理": ["表の往復2bpを足し戻す", "銘柄のスプレッドと手数料の往復を引く"],
#   "引数": {"t": "取引表", "fee_oneway": "銘柄ごとの片道手数料(bp)"},
#   "戻り値": {"result": "正本の費用後のbp(Series)"}
# }
def canonical_net(t: pd.DataFrame, fee_oneway: dict) -> pd.Series:
    # 手数料は正本(config/gmo_symbols.toml)だけを使い、未登録の銘柄は推定で埋めずに止める
    missing = sorted(set(t["sym"]) - set(fee_oneway))
    if missing:
        raise KeyError(f"fee_oneway_bp に無い銘柄: {missing}")
    spread = t["sym"].map(SPREAD_BP).fillna(SPREAD_UNKNOWN_BP)
    fee = t["sym"].map(fee_oneway) * 2
    return t["net"] + TABLE_COST_BP - spread - fee


# {
#   "責務": {"allocate": "取引を時刻順に、空き証拠金の範囲で建て、取引ごとの円の損益を返す"},
#   "エラー": ["k<1(動的)", "固定の建玉が上限を超えた時(前提の誤り)"],
#   "処理": ["決済済みの建玉を外す", "1取引 = min(上限×元手/k, 空き) で建てる", "滑りを引いた円を積む"],
#   "引数": {"t": "時刻順の取引表(net列は使う費用後のbp)", "lev": "レバレッジ上限", "k": "1取引の上限の分母", "fixed": "固定の建玉(円)。指定時はkと空きを使わない", "slip": "滑りを引くか"},
#   "戻り値": {"result": "(取引ごとの円の配列, 建てた印の配列)"}
# }
def allocate(t: pd.DataFrame, lev: float, k: float, fixed: float | None, slip: bool):
    hold = t["rule"].map(HOLD_MIN).to_numpy() * 60_000
    ts = t["ts"].to_numpy()
    net = t["net"].to_numpy()
    sym = t["sym"].to_numpy()
    if fixed is None and k < 1:
        raise ValueError("k は1以上(1取引が上限を超えないため)")
    budget = lev * CAPITAL
    open_end: list[float] = []
    open_n: list[float] = []
    pnl = np.zeros(len(t))
    taken = np.zeros(len(t), dtype=bool)
    for i in range(len(t)):
        # 決済の済んだ建玉を外す(保有は規則ごとに固定)
        keep = [j for j, e in enumerate(open_end) if e > ts[i]]
        open_end = [open_end[j] for j in keep]
        open_n = [open_n[j] for j in keep]
        if fixed is not None:
            n = fixed
            # 固定は最大同時数で割った額なので上限を超えないはず。超えたら前提の誤り
            if sum(open_n) + n > budget * (1 + 1e-9):
                raise AssertionError("固定の建玉が上限を超えた")
        else:
            n = min(budget / k, budget - sum(open_n))
            # 1,000円未満は最小数量に届かない前提で見送る
            if n < 1_000:
                continue
        open_end.append(ts[i] + hold[i])
        open_n.append(n)
        cost = slip_bp(sym[i], n) if slip else 0.0
        pnl[i] = n * (net[i] - cost) / 1e4
        taken[i] = True
    return pnl, taken


# {
#   "責務": {"metrics": "日の円の損益から、年あたりの円・最悪日・最大の落ち込み・破産確率を返す"},
#   "処理": ["日へ集計し全暦日で0埋め", "落ち込みを測る(期間の初めを元手とする日末の基準)", "定常ブートストラップで1年の道を作る"],
#   "補足": "年換算円は全暦日の日平均×365。後半は前半の損益を持ち越さない単独の評価",
#   "引数": {"pnl": "取引ごとの円", "day": "取引の日の番号", "days": "全日の配列"},
#   "戻り値": {"result": "指標の辞書"}
# }
def metrics(pnl: np.ndarray, day: np.ndarray, days: np.ndarray) -> dict:
    if len(pnl) != len(day):
        raise ValueError("pnl と day の長さが違う")
    # 日末の損益の列(暦日、取引の無い日は0)。落ち込みと破産確率は日末の基準
    x = pd.Series(pnl).groupby(day).sum().reindex(days, fill_value=0.0).to_numpy()
    eq = CAPITAL + np.cumsum(x)
    paths = stationary_paths(x, 2000, 10, seed=7)
    path_min = (CAPITAL + paths).min(axis=1)
    return {
        "年換算円": round(float(x.mean() * 365)),
        "最悪日円": round(float(x.min())),
        "最大の落ち込み円": round(float(np.max(np.maximum.accumulate(eq) - eq))),
        "1年の損益5%点円": round(float(np.percentile(paths[:, -1], 5))),
        "元手半分以下の確率": float((path_min <= CAPITAL / 2).mean()),
        "日数": len(days),
    }


# {
#   "責務": {"main": "固定と空き証拠金の建て方を、2通りの費用で比べ、kを前半で選んで後半で確かめる"},
#   "処理": ["disc3_yen.py と同じ取引表と絞り込み", "R16の固定版を再現", "k格子を前半で選ぶ", "後半と全期間の値を出す"],
#   "引数": [],
#   "戻り値": []
# }
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--disc", type=Path, default=Path("results/discovery/disc3_trades_all.csv"))
    ap.add_argument(
        "--oos", type=Path, default=Path("E:/program_files/soft/claude/tmp/disc3_oos_trades.csv")
    )
    ap.add_argument("--delay", default="5分")
    ap.add_argument("--before", default="2026-11-01")
    ap.add_argument("--lev", type=float, default=2.0)
    ap.add_argument("--out", type=Path, default=Path("results/discovery/disc3_margin_alloc.json"))
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    fee = tomllib.loads(Path("config/gmo_symbols.toml").read_text(encoding="utf-8"))[
        "fee_oneway_bp"
    ]
    cut = pd.Timestamp(args.before, tz="UTC").value // 10**6
    t = pd.concat([pd.read_csv(args.disc), pd.read_csv(args.oos)], ignore_index=True)
    t = t[(t["delay"] == args.delay) & (t["ts"] < cut)].sort_values(
        ["ts", "rule", "sym"], kind="stable"
    )
    t = t.reset_index(drop=True)
    # day は (ts+2時間) の暦日の番号(disc3_forward_run.py)。連番なので arange が全暦日になる
    if not (t["day"] == (t["ts"] + 2 * 3600 * 1000) // 86_400_000).all():
        raise ValueError("day が暦日の番号でない")
    days = np.arange(t["day"].min(), t["day"].max() + 1)
    mid = days[len(days) // 2]
    first, second = days[days < mid], days[days >= mid]
    hold = t["rule"].map(HOLD_MIN).to_numpy() * 60_000
    conc_mean = float(hold.sum() / (len(days) * 86_400_000))
    print(f"取引{len(t)}件、{len(days)}日、平均の同時数{conc_mean:.2f}、前半/後半の境 日{mid}")
    to_date = lambda d: str(pd.Timestamp(int(d) * 86_400_000, unit="ms").date())  # noqa: E731
    res: dict = {
        "取引数": len(t),
        "日数": len(days),
        "平均の同時数": conc_mean,
        "前半": f"{to_date(first[0])}〜{to_date(first[-1])}({len(first)}日)",
        "後半": f"{to_date(second[0])}〜{to_date(second[-1])}({len(second)}日)",
        "同じ時刻の取引の順": "ts, rule, sym の順(安定)。先の取引が空き証拠金を先に使う",
    }

    nets = {"表の仮定(往復2bp)": t["net"], "正本(スプレッド+手数料)": canonical_net(t, fee)}
    for cname, net in nets.items():
        tc = t.assign(net=net)
        print(f"\n== 費用: {cname}  1取引の平均 {net.mean():+.2f}bp")
        out: dict = {"1取引の平均bp": float(net.mean())}
        # R16の固定版(最大同時数で上限内、滑りなし)の再現
        from disc3_yen import p99_concurrent

        _, mx = p99_concurrent(tc["ts"].to_numpy(), hold)
        fixed = args.lev * CAPITAL / mx
        p, _ = allocate(tc, args.lev, 1, fixed, slip=False)
        out["固定(R16再現、滑りなし)"] = {"1取引円": round(fixed), **metrics(p, tc["day"], days)}
        print("  固定(R16再現、滑りなし)", out["固定(R16再現、滑りなし)"])
        p, _ = allocate(tc, args.lev, 1, fixed, slip=True)
        out["固定(滑りあり)"] = metrics(p, tc["day"], days)
        print("  固定(滑りあり)", out["固定(滑りあり)"])
        grid = {}
        for k in (1, 2, 4, 8, 16):
            p, taken = allocate(tc, args.lev, k, None, slip=True)
            d = tc["day"].to_numpy()
            grid[k] = {
                "建てた件数": int(taken.sum()),
                "見送った件数(1,000円未満)": int((~taken).sum()),
                "全期間": metrics(p, d, days),
                "前半": metrics(p[d < mid], d[d < mid], first),
                "後半": metrics(p[d >= mid], d[d >= mid], second),
            }
            print(f"  空き証拠金 k={k}", grid[k]["建てた件数"], grid[k]["全期間"])
        k_star = max(grid, key=lambda k: grid[k]["前半"]["年換算円"])
        out["k格子"] = {str(k): v for k, v in grid.items()}
        out["前半で選んだk"] = k_star
        out["後半(主の数字)"] = grid[k_star]["後半"]
        p, _ = allocate(tc, args.lev, 1, fixed, slip=True)
        d = tc["day"].to_numpy()
        out["後半の固定(比べる相手)"] = metrics(p[d >= mid], d[d >= mid], second)
        print(f"  前半で選んだk={k_star} 後半: {grid[k_star]['後半']}")
        print(f"  後半の固定: {out['後半の固定(比べる相手)']}")
        res[cname] = out
    args.out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
