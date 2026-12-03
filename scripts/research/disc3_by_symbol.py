"""3規則を銘柄ごとに測る(HAC検定、多重性の補正、銘柄間の不均一性、銘柄間の相関)。

入力: 発見の4銘柄の取引表(results/discovery/disc3_trades_all.csv)と、
  発見に使わなかった銘柄の取引表(E:/program_files/soft/claude/tmp/disc3_oos_trades.csv)。
出力: 標準出力の表と、results/discovery/disc3_by_symbol.json。
統計: 日ごとの平均損益の系列に対するNewey-West(HAC)の検定値、片側確率のHolmとBH補正、
  Cochran Q と I2(銘柄間の不均一性)、DerSimonian-Lairdの変量効果の統合値、
  銘柄間の日の相関から求める実効的な独立銘柄数、日ごとに銘柄をならした系列での統合検定。
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from fx_trader.analysis import inference_overfit as io

DISC = ["BTC", "ETH", "SOL", "XRP"]


# {
#   "責務": {"daily": "取引表から、日ごとの損益の合計と件数を、日の連番(取引のない日は0)で返す"},
#   "処理": ["日で集計する", "最初から最後の日までの全ての日に並べ、空の日を0で埋める"],
#   "引数": {"g": "列 net と day を持つ表", "lo": "最初の日番号", "hi": "最後の日番号"},
#   "戻り値": {"result": "(日ごとの損益の合計, 日ごとの件数)"}
# }
def daily(g: pd.DataFrame, lo: int, hi: int) -> tuple[np.ndarray, np.ndarray]:
    days = np.arange(lo, hi + 1)
    s = g.groupby("day")["net"].sum().reindex(days).fillna(0.0).to_numpy()
    n = g.groupby("day")["net"].size().reindex(days).fillna(0).to_numpy().astype(float)
    return s, n


# {
#   "責務": {"one": "取引1件あたりの平均損益(実際の損益に対応)の、日ごとの相関に頑健な検定値と区間を返す"},
#   "処理": ["平均=合計÷件数(比推定量)", "残差 S-平均×n の日系列にNewey-Westの長期分散を当てて標準誤差を出す", "日の定常ブートストラップで区間を出す"],
#   "引数": {"s": "日ごとの損益の合計", "n": "日ごとの件数"},
#   "戻り値": {"result": "件数・日数・平均・t・片側p・se・ブートストラップ区間"}
# }
def one(s: np.ndarray, n: np.ndarray) -> dict:
    tot = n.sum()
    if tot <= 0:  # 取引が1件もない銘柄は検定できない
        return {"n": 0, "日数": 0, "平均bp": float("nan"), "t": float("nan"), "p": float("nan"),
                "se": float("nan"), "ci": [float("nan"), float("nan")]}  # fmt: skip
    mean = float(s.sum() / tot)
    u = s - mean * n
    se = float(np.sqrt(len(s) * io.newey_west_variance(u)) / tot)
    t = mean / se if se > 0 else 0.0
    idx = io.stationary_bootstrap_indices(len(s), 10.0, 1000, np.random.default_rng(0))
    cnt = n[idx].sum(axis=1)
    ok = cnt > 0  # 取引が1件もない再標本は平均が定義できないので除く
    bm = s[idx].sum(axis=1)[ok] / cnt[ok]
    lo, hi = np.quantile(bm, [0.025, 0.975])
    return {
        "n": int(tot),
        "日数": int((n > 0).sum()),
        "平均bp": mean,
        "t": float(t),
        "p": float(stats.norm.sf(t)),  # 日数が数百以上ある前提の正規近似・片側(平均>0)
        "se": se,
        "ci": [float(lo), float(hi)],
    }


# {
#   "責務": {"random_effects": "DerSimonian-Lairdの変量効果で、銘柄ごとの平均を統合する"},
#   "処理": ["Cochran Qと I2 を出す", "銘柄間の分散tau2を推定し、重みづけ平均と区間を出す"],
#   "引数": {"m": "銘柄ごとの平均", "se": "銘柄ごとの標準誤差"},
#   "戻り値": {"result": "Q、Qの確率、I2、tau、統合値、95%区間"}
# }
def random_effects(m: np.ndarray, se: np.ndarray) -> dict:
    ok = np.isfinite(m) & np.isfinite(se) & (se > 0)  # 標準誤差が正で有限な銘柄だけで統合する
    m, se = m[ok], se[ok]
    if len(m) < 2:
        nan = float("nan")
        return {"Q": nan, "Qのp": nan, "I2": nan, "tau": nan, "統合": nan, "区間": [nan, nan]}
    w = 1 / se**2
    fixed = float((w * m).sum() / w.sum())
    q = float((w * (m - fixed) ** 2).sum())
    k = len(m)
    c = w.sum() - (w**2).sum() / w.sum()
    tau2 = max(0.0, (q - (k - 1)) / c)
    ws = 1 / (se**2 + tau2)
    mu = float((ws * m).sum() / ws.sum())
    s = float(1 / np.sqrt(ws.sum()))
    return {
        "Q": q,
        "Qのp": float(stats.chi2.sf(q, k - 1)),
        "I2": max(0.0, (q - (k - 1)) / q) if q > 0 else 0.0,
        "tau": float(np.sqrt(tau2)),
        "統合": mu,
        "区間": [mu - 1.96 * s, mu + 1.96 * s],
    }


# {
#   "責務": {"main": "銘柄別の表、補正、不均一性、相関、統合検定を計算して表示・保存する"},
#   "処理": ["2つの取引表を結合", "規則×銘柄で検定", "OOS銘柄でHolm・BH", "規則ごとに変量効果・相関・統合検定"],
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
    ap.add_argument("--out", type=Path, default=Path("results/discovery/disc3_by_symbol.json"))
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    t = pd.concat([pd.read_csv(args.disc), pd.read_csv(args.oos)], ignore_index=True)
    t = t[t["delay"] == args.delay]
    res: dict = {}
    for rule, g in t.groupby("rule"):
        print(f"\n== {rule} 遅れ{args.delay}")
        rows = {}
        lo, hi = int(g["day"].min()), int(g["day"].max())
        for s, h in g.groupby("sym"):
            rows[s] = one(*daily(h, lo, hi))
        syms = sorted(rows, key=lambda s: (s not in DISC, s))
        oos = [s for s in syms if s not in DISC]
        p = np.array([rows[s]["p"] for s in oos])
        p = np.where(np.isfinite(p), p, 1.0)  # 検定できない銘柄は補正で棄却されない値にする
        holm = io.holm(p)
        bh = io.benjamini_hochberg(p)
        print("銘柄  区分  件数   平均bp   HAC-t  片側p   95%区間(ブートストラップ)")
        for s in syms:
            r = rows[s]
            tag = "発見" if s in DISC else "確認"
            print(
                f"{s:5s} {tag}  {r['n']:5d} {r['平均bp']:+8.1f} {r['t']:+7.2f} {r['p']:.3f}"
                f"  [{r['ci'][0]:+.1f}, {r['ci'][1]:+.1f}]"
            )
        print(
            f"確認銘柄{len(oos)}本の補正: Holmで棄却 {int(np.sum(holm['reject']))}本、"
            f"BH(q=0.05)で棄却 {int(np.sum(bh['reject']))}本"
        )
        out = {"銘柄別": rows}
        for name, sel in (("確認", oos), ("発見", [s for s in syms if s in DISC])):
            if len(sel) < 2:
                continue
            m = np.array([rows[s]["平均bp"] for s in sel])
            se = np.array([rows[s]["se"] for s in sel])
            re = random_effects(m, se)
            out[f"変量効果_{name}"] = re
            print(
                f"{name}銘柄の変量効果: 統合{re['統合']:+.1f}bp [{re['区間'][0]:+.1f},{re['区間'][1]:+.1f}]"
                f"、Q p={re['Qのp']:.2f}、I2={re['I2']:.2f}、tau={re['tau']:.1f}bp"
            )
        # 銘柄間の相関(日ごとの損益の合計)と、全銘柄を1つの予算で束ねた統合検定(確認銘柄)
        gs = g[g["sym"].isin(oos)]
        wide = pd.DataFrame({s: daily(gs[gs["sym"] == s], lo, hi)[0] for s in oos})
        cor = wide.corr().to_numpy()  # 日ごとの損益の合計の相関(取引のない日は0)
        k = len(oos)
        pair = cor[np.triu_indices(k, 1)] if k >= 2 else np.array([])
        pair = pair[np.isfinite(pair)]  # 定数の系列は相関が定義できないので除く
        rho = float(pair.mean()) if pair.size else float("nan")
        n_eff = k / (1 + (k - 1) * max(rho, 0.0)) if pair.size else float("nan")
        hp = one(*daily(gs, lo, hi))
        out["銘柄間の日の相関"] = rho
        out["実効銘柄数"] = n_eff
        out["統合検定"] = hp
        print(
            f"確認銘柄の日の損益の相関の平均 {rho:+.2f}、実効的な独立銘柄数 {n_eff:.1f}/{k}。"
            f"全銘柄を束ねた1件あたり平均 {hp['平均bp']:+.1f}bp HAC-t={hp['t']:+.2f} p={hp['p']:.3f}"
        )
        res[rule] = out
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(res, ensure_ascii=False, indent=1, default=float), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
