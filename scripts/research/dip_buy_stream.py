"""離れた後の戻り(下に離れた後の買い、上に離れた後の順張り)を、円の日次の流れとして測る(探索)。

- 事象: excursion_study.events_for(窓W・閾値z)。入るのは事象の次の分の終値。保有H分。往復費用cost_bp。
- 口座: 同時に持てる数Kを上限にして先着順で採る。1件の大きさは元手の倍率÷K。日ごとに値洗いする。
- 出力: 月ごと・地合い別の1件の平均、日次系列(倍率1のbp)の円・破産確率、先行遅行(条件規則2)との相関と合算。
先行側(Binance現物)の1分値で測る。約定の値ではないので、実際の差(GMOの気配、資金調達・スワップ)は未反映。
"""

import argparse
import datetime as dt
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# {
#   "責務": {"build_events": "全銘柄の事象(入る分・向き・銘柄)を時刻順に集める"},
#   "処理": ["銘柄ごとにevents_forで事象を出す", "向き(下=買い・上=順張りの買い)で抜き出す", "入る分=事象の次の分"],
#   "引数": {"ex": "excursion_studyのモジュール", "prices": "銘柄→対数価格の1分値", "w": "窓(分)", "zk": "閾値", "side": "-1=下に離れた後の買い, +1=上に離れた後の順張り買い", "hold": "保有(分)"},
#   "戻り値": ["(入る分, 銘柄名)の時刻順リスト"]
# }
def build_events(ex, prices: dict, w: int, zk: float, side: int, hold: int) -> list:
    out = []
    for s, p in prices.items():
        e = ex.events_for(p, w, zk)
        for i, d in zip(e["idx"], e["disp"]):
            if np.sign(d) != side:
                continue
            t0 = int(i) + 1
            if t0 + hold < p.size and np.isfinite(p[t0]) and np.isfinite(p[t0 + hold]):
                out.append((t0, s))
    out.sort()
    return out


# {
#   "責務": {"daily_series": "同時Kまでの先着で採り、日ごとの値洗いの損益(倍率1のbp)と1件ごとの費用後値幅を返す"},
#   "処理": ["保有中の数がK以上なら見送る", "保有の期間を日の境目(1440分)で切って、日ごとの値動きを足す", "費用は入った日に引く", "Kで割って口座あたりのbpにする"],
#   "引数": {"prices": "銘柄→対数価格", "events": "build_eventsの結果", "hold": "保有(分)", "cost_bp": "往復費用", "k": "同時に持てる数", "ndays": "日数"},
#   "戻り値": ["(日次bp配列, 採った事象の(入る分, 銘柄, 費用後値幅bp)リスト)"]
# }
def daily_series(prices: dict, events: list, hold: int, cost_bp: float, k: int, ndays: int):
    daily = np.zeros(ndays)
    taken = []
    open_ends: list[int] = []
    for t0, s in events:
        open_ends = [e for e in open_ends if e > t0]
        if len(open_ends) >= k:
            continue
        open_ends.append(t0 + hold)
        p = prices[s]
        t1 = t0 + hold
        taken.append((t0, s, (p[t1] - p[t0]) * 1e4 - cost_bp))
        cur = t0
        while cur < t1:
            day = cur // 1440
            end = min(t1, (day + 1) * 1440)
            a, b = p[cur], p[end] if np.isfinite(p[end]) else p[cur]
            daily[day] += (b - a) * 1e4
            cur = end
        daily[t0 // 1440] -= cost_bp
    return daily / k, taken


# {
#   "責務": {"stats": "日次bp系列の円・伸び・落ち込み・破産確率を出す"},
#   "引数": {"x": "倍率1の日次bp", "lev": "倍率", "ruin_mod": "xlag_ruin_runのモジュール"},
#   "戻り値": ["指標の辞書"]
# }
def stats(x: np.ndarray, lev: float, ruin_mod) -> dict:
    eq = np.cumprod(1.0 + np.clip(lev * x / 1e4, -0.99, None))
    peak = np.maximum.accumulate(np.concatenate([[1.0], eq]))[1:]
    sim = ruin_mod.simulate(x, lev, 100000.0, 30, 0.3, 4000, 10.0)
    return {
        "lev": lev,
        "日の平均円": float(1e5 * lev * x.mean() / 1e4),
        "月の中央円": sim["month_median"],
        "月の下側5%円": sim["month_p05"],
        "月の損の確率": sim["p_month_loss"],
        "最大の落ち込み%": float(-100 * (eq / peak - 1).min()),
        "最悪日%": float(100 * lev * x.min() / 1e4),
        "破産(30日内)": sim["ruin_prob"],
        "幾何伸び%/日": sim["geo_growth_pct_per_day"],
        "日のシャープ": float(x.mean() / x.std()) if x.std() > 0 else 0.0,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--xlag", type=Path, required=True, help="xlag_ev_hold.json")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--first", type=dt.date.fromisoformat, default=dt.date(2026, 1, 1))
    ap.add_argument("--last", type=dt.date.fromisoformat, default=dt.date(2026, 12, 1))
    ap.add_argument("--cost", type=float, default=7.0)
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    here = Path(__file__).parent
    ex = _load("ex", here / "excursion_study.py")
    ruin = _load("ruin", here / "xlag_ruin_run.py")
    syms = sorted(p.name for p in (args.data / "bn").iterdir() if p.is_dir())
    prices = {s: ex.load_minutes(args.data / "bn" / s, args.first, args.last) for s in syms}
    ndays = (args.last - args.first).days + 1
    eval_from = (dt.date(2026, 2, 1) - args.first).days  # xlagの評価開始と合わせる
    xd = json.loads(args.xlag.read_text(encoding="utf-8"))
    xkeys = {
        k: v
        for k, v in xd["versions"].items()
        if k.startswith("条件規則2(保有30秒)") or k.startswith("条件規則2(保有300秒)")
    }
    xl = {k: np.asarray(v["daily_lev1_bp"], dtype=float) for k, v in xkeys.items()}
    # 月ごとのBTCの買い持ち(地合いの目安)
    btc = prices["BTCUSDT"]
    month_idx = [(m, (dt.date(2026, m, 1) - args.first).days) for m in range(1, 13)]
    out: dict = {"cost_bp": args.cost, "設定": []}
    configs = [
        ("下買い W240 z3", 240, 3.0, -1, 1440),
        ("下買い W60 z3", 60, 3.0, -1, 1440),
        ("下買い W240 z3 保有4h", 240, 3.0, -1, 240),
        ("下買い W60 z2 保有4h", 60, 2.0, -1, 240),
        ("順張り(上) W1440 z3", 1440, 3.0, +1, 1440),
        ("順張り(上) W240 z3", 240, 3.0, +1, 1440),
    ]
    for name, w, zk, side, hold in configs:
        events = build_events(ex, prices, w, zk, side, hold)
        events = [e for e in events if e[0] >= eval_from * 1440]
        for k in (3, 6):
            daily, taken = daily_series(prices, events, hold, args.cost, k, ndays)
            x = daily[eval_from:]
            net = np.array([t[2] for t in taken])
            if net.size < 30:
                continue
            row = {
                "名": name,
                "窓": w,
                "z": zk,
                "保有分": hold,
                "K": k,
                "採った件数": int(net.size),
                "1件の平均bp": float(net.mean()),
                "1件の勝ち割合": float((net > 0).mean()),
                "稼働日の割合": float((np.abs(x) > 0).mean()),
            }
            # 月別: 1件の平均とBTCの買い持ち
            mon = {}
            for m, d0 in month_idx[1:]:
                sel = [
                    t[2]
                    for t in taken
                    if d0 * 1440 <= t[0] < (d0 + 31) * 1440 and dt.date(2026, m, 1).month == m
                ]
                lo, hi = d0 * 1440, min((d0 + 28) * 1440, btc.size - 1)
                bh = (
                    (btc[hi] - btc[lo]) * 1e4
                    if np.isfinite(btc[hi]) and np.isfinite(btc[lo])
                    else None
                )
                if len(sel) >= 3:
                    mon[m] = {"n": len(sel), "平均bp": float(np.mean(sel)), "BTC4週bp": bh}
            row["月別"] = mon
            h = x.size // 2
            row["前半日平均bp"] = float(x[:h].mean())
            row["後半日平均bp"] = float(x[h:].mean())
            row["lev1"] = stats(x, 1.0, ruin)
            row["lev2"] = stats(x, 2.0, ruin)
            for xk, xs in xl.items():
                n = min(xs.size, x.size)
                row.setdefault("相関", {})[xk] = float(np.corrcoef(xs[:n], x[:n])[0, 1])
                # 合算: 元手を半分ずつ(各の倍率2)
                comb = 0.5 * xs[:n] + 0.5 * x[:n]
                row.setdefault("合算50:50", {})[xk] = stats(comb, 2.0, ruin)
            out["設定"].append(row)
            r2 = row["lev2"]
            print(
                f"{name:22s} K{k} 件{net.size:4d} 1件{net.mean():6.1f}bp 勝{row['1件の勝ち割合']:.2f} 前半{row['前半日平均bp']:5.1f}/後半{row['後半日平均bp']:5.1f}bp/日 "
                f"| 倍率2: 日{r2['日の平均円']:6.0f}円 月中央{r2['月の中央円']:7.0f} 月損{r2['月の損の確率']:.2f} 落{r2['最大の落ち込み%']:.0f}% 最悪日{r2['最悪日%']:.0f}% 破産{r2['破産(30日内)']:.3f} "
                f"相関{[round(v, 2) for v in row.get('相関', {}).values()]}"
            )
    args.out.write_text(
        json.dumps(out, ensure_ascii=False, indent=1, default=float), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
