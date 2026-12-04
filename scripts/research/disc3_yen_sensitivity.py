"""往復費用の感度(1〜4bp)と、資本に応じて建玉を変える複利の版を元手10万円の円で測る。

判定の基準は docs/verification/20261204-yen-cost-and-compounding.md に結果を見る前に固定済み。
入力・期間・建玉の決め方は disc3_yen.py と同じ。費用の変更は net + 2 - c(c は往復の費用bp)。
出力: 標準出力と results/discovery/disc3_yen_sensitivity.json。
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import disc3_yen as y  # noqa: E402

BASE_COST = 2.0
COSTS = (1.0, 2.0, 3.0, 4.0)


# {
#   "責務": {"with_cost": "取引表の費用後の値を、往復c bpの費用後の値に付け替える"},
#   "引数": {"t": "取引表(列 net を持つ)", "cost": "往復費用(bp)"},
#   "戻り値": {"result": "net を付け替えた取引表の複製"}
# }
def with_cost(t: pd.DataFrame, cost: float) -> pd.DataFrame:
    out = t.copy()
    out["net"] = t["net"].to_numpy() + BASE_COST - cost
    return out


# {
#   "責務": {"compound": "資本に応じた建玉(割合固定)の日次の資産を、定常ブートストラップの道で1年後まで測る"},
#   "処理": ["全取引の割合を求め、日ごとの割合の和にする", "日次の割合で定常ブートストラップの道を作る", "資産の道の終値・最小値から分布と破産確率を出す"],
#   "引数": {"t": "取引表", "days": "全日の配列", "lev": "レバレッジ上限"},
#   "戻り値": {"result": "1年後の分布と破産確率の辞書"}
# }
def compound(t: pd.DataFrame, days: np.ndarray, lev: float, n_paths: int = 2000) -> dict:
    if t.empty:
        return {"n": 0}
    hold = t["rule"].map(y.HOLD_MIN).to_numpy() * 60_000
    _, mx = y.p99_concurrent(t["ts"].to_numpy(), hold)
    frac = lev / mx  # 資産に対する1取引の割合(最大同時数で上限内)
    r = (
        pd.Series(t["net"].to_numpy() / 1e4 * frac)
        .groupby(t["day"].to_numpy())
        .sum()
        .reindex(days, fill_value=0.0)
        .to_numpy()
    )
    rng = np.random.default_rng(7)
    n = len(r)
    eq_end = np.empty(n_paths)
    eq_min = np.empty(n_paths)
    for i in range(n_paths):
        idx = np.empty(365, dtype=int)
        j, cur = 0, int(rng.integers(n))
        while j < 365:
            idx[j] = cur
            j += 1
            cur = int(rng.integers(n)) if rng.random() < 1 / 10 else (cur + 1) % n
        path = y.CAPITAL * np.cumprod(np.maximum(1.0 + r[idx], 0.0))
        eq_end[i] = path[-1]
        eq_min[i] = path.min()
    return {
        "n": len(t),
        "1取引の割合(資産に対して)": round(frac, 4),
        "1年後の中央値円": float(np.median(eq_end)),
        "1年後の5%点円": float(np.percentile(eq_end, 5)),
        "1年後の95%点円": float(np.percentile(eq_end, 95)),
        "途中で元手半分以下の確率": float((eq_min <= y.CAPITAL / 2).mean()),
        "途中で0以下の確率": float((eq_min <= 0).mean()),
    }


# {
#   "責務": {"main": "費用の感度と複利の版を、判定の基準どおりに表示・保存する"},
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
    ap.add_argument("--out", type=Path, default=Path("results/discovery/disc3_yen_sensitivity.json"))
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    cut = pd.Timestamp(args.before, tz="UTC").value // 10**6
    t = pd.concat([pd.read_csv(args.disc), pd.read_csv(args.oos)], ignore_index=True)
    t = t[(t["delay"] == args.delay) & (t["ts"] < cut)].dropna(subset=["day", "net"]).copy()
    if t.empty:
        sys.exit("取引が0件です。入力と --delay・--before を確認してください。")
    days = np.arange(t["day"].min(), t["day"].max() + 1)
    gate = (
        ((t["rule"] == "disc_spike60") & (t["荒さ"] == "荒れ"))
        | ((t["rule"] == "disc_crowd240") & (t["JST時間帯"].astype(str) == "12"))
        | (t["rule"] == "disc_bounce60")
    )
    cases = {
        "全取引": t,
        "局面で絞る(楽観的)": t[gate],
        "bounce60だけ": t[t["rule"] == "disc_bounce60"],
        "spike60の荒れだけ": t[(t["rule"] == "disc_spike60") & (t["荒さ"] == "荒れ")],
    }
    res: dict = {"sensitivity": {}, "compound": {}}
    print(f"期間 {len(days)}日、元手{y.CAPITAL:,.0f}円、上限{args.lev}倍、遅れ{args.delay}")

    print("\n== 費用の感度(固定の円・最大同時数で上限内)")
    for name, g in cases.items():
        for c in COSTS:
            r = y.evaluate(with_cost(g, c), days, args.lev, strict=True)
            res["sensitivity"][f"{name}|往復{c:g}bp"] = r
            print(
                f"   {name} 往復{c:g}bp: 年あたり{r.get('年換算円(日平均×365)', float('nan')):,.0f}円"
                f" 元手半分以下{r.get('元手半分以下の確率', float('nan')):.2%}"
                f" ゼロ以下{r.get('元手ゼロ以下の確率', float('nan')):.2%}"
            )

    print("\n== 複利の版(資産に対して割合固定、最大同時数で上限内)")
    for name, g in cases.items():
        r = compound(g, days, args.lev)
        res["compound"][f"{name}|往復{BASE_COST:g}bp"] = r
        print(
            f"   {name}: 1年後中央値{r.get('1年後の中央値円', float('nan')):,.0f}円"
            f" 5%点{r.get('1年後の5%点円', float('nan')):,.0f}円"
            f" 95%点{r.get('1年後の95%点円', float('nan')):,.0f}円"
            f" 途中半分以下{r.get('途中で元手半分以下の確率', float('nan')):.2%}"
            f" ゼロ以下{r.get('途中で0以下の確率', float('nan')):.2%}"
        )
    g = cases["全取引"]
    r = compound(with_cost(g, 4.0), days, args.lev)
    res["compound"]["全取引|往復4bp"] = r
    print(
        f"   全取引 往復4bp: 1年後中央値{r.get('1年後の中央値円', float('nan')):,.0f}円"
        f" 途中半分以下{r.get('途中で元手半分以下の確率', float('nan')):.2%}"
        f" ゼロ以下{r.get('途中で0以下の確率', float('nan')):.2%}"
    )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float), encoding="utf-8")


if __name__ == "__main__":
    main()
