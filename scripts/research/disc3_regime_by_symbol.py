"""3規則の局面別(荒さ・時間帯・曜日)の差を、全銘柄をまとめ日ごとのクラスタに頑健な検定で見る。

入力: disc3_by_symbol.py と同じ2つの取引表。
統計: 局面ごとの平均(局面のダミーだけの回帰)と、日をクラスタにした頑健な共分散。
  「局面の平均が全部等しい」Wald検定(自由度=局面数-1)。局面ごとの平均が前半・後半・銘柄の
  何本で正かも数える(銘柄ごとの一貫性)。
出力: 標準出力と results/discovery/disc3_regime_by_symbol.json。
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

DISC = ["BTC", "ETH", "SOL", "XRP"]
COLS = ("荒さ", "JST時間帯", "曜日")


# {
#   "責務": {"cluster_means": "局面ごとの平均と、日クラスタに頑健な共分散行列を返す"},
#   "処理": ["局面のダミー行列を作る", "平均=ダミー回帰の係数", "日ごとに X*残差 を足してサンドイッチの中身を作る"],
#   "引数": {"y": "損益の配列", "g": "局面の配列", "day": "日の配列(クラスタ)"},
#   "戻り値": {"result": "(局面の名前, 平均, 共分散, 件数)"}
# }
def cluster_means(y: np.ndarray, g: np.ndarray, day: np.ndarray):
    lv, inv = np.unique(g, return_inverse=True)
    x = np.eye(len(lv))[inv]
    n = x.sum(axis=0)
    beta = (x * y[:, None]).sum(axis=0) / n
    e = y - x @ beta
    xe = x * e[:, None]
    _, dinv = np.unique(day, return_inverse=True)
    sc = np.zeros((dinv.max() + 1, len(lv)))
    np.add.at(sc, dinv, xe)
    meat = sc.T @ sc
    bread = np.diag(1 / n)
    cov = bread @ meat @ bread
    return lv, beta, cov, n


# {
#   "責務": {"wald_equal": "局面の平均が全部等しいというWald検定の統計量と確率を返す"},
#   "処理": ["隣どうしの差のベクトルと、その共分散から統計量を作る"],
#   "引数": {"beta": "局面の平均", "cov": "共分散"},
#   "戻り値": {"result": "(統計量, 自由度, 確率)"}
# }
def wald_equal(beta: np.ndarray, cov: np.ndarray) -> tuple[float, int, float]:
    k = len(beta)
    r = np.zeros((k - 1, k))
    for i in range(k - 1):
        r[i, i], r[i, i + 1] = 1.0, -1.0
    d = r @ beta
    v = r @ cov @ r.T
    w = float(d @ np.linalg.pinv(v) @ d)
    df = int(np.linalg.matrix_rank(v))  # 共分散がランク不足なら、実際のランクを自由度にする
    if df == 0:
        return float("nan"), 0, float("nan")
    return w, df, float(stats.chi2.sf(w, df))


# {
#   "責務": {"main": "規則ごと・局面の種類ごとに、局面別の平均・Wald検定・一貫性を表示して保存する"},
#   "処理": ["取引表を結合して遅れを絞る", "局面ごとに平均と検定", "前半後半と銘柄の符号の一貫性を数える"],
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
    ap.add_argument(
        "--out", type=Path, default=Path("results/discovery/disc3_regime_by_symbol.json")
    )
    ap.add_argument(
        "--oos-only",
        action="store_true",
        help="発見に使った4銘柄を除く(発見で見つけた差が再現するか)",
    )
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    t = pd.concat([pd.read_csv(args.disc), pd.read_csv(args.oos)], ignore_index=True)
    t = t[t["delay"] == args.delay].copy()
    if args.oos_only:
        t = t[~t["sym"].isin(DISC)].copy()
    t["半"] = np.where(t["ts"] < t["ts"].median(), "前", "後")
    res: dict = {}
    for rule, g in t.groupby("rule"):
        print(f"\n== {rule} 遅れ{args.delay} 全{g['sym'].nunique()}銘柄 n={len(g)}")
        res[rule] = {}
        for col in COLS:
            g = g[g[col].notna()]  # 局面が欠損の行は除く
            lv, beta, cov, n = cluster_means(
                g["net"].to_numpy(), g[col].astype(str).to_numpy(), g["day"].to_numpy()
            )
            w, df, p = wald_equal(beta, cov)
            se = np.sqrt(np.diag(cov))
            print(
                f"-- {col}: 局面の平均が全部等しい Wald={w:.1f} (自由度{df}) p={p:.3f}"
                f" 日クラスタ数 {g['day'].nunique()}"
            )
            rows = {}
            for i, a in enumerate(lv):
                sub = g[g[col].astype(str) == a]
                sym_pos = int((sub.groupby("sym")["net"].mean() > 0).sum())
                half_pos = int((sub.groupby("半")["net"].mean() > 0).sum())
                rows[a] = {
                    "n": int(n[i]),
                    "平均bp": float(beta[i]),
                    "t": float(beta[i] / se[i]),
                    "正の銘柄数": sym_pos,
                    "正の半期数": half_pos,
                }
                print(
                    f"   {a:>4s} n={int(n[i]):6d} 平均{beta[i]:+7.1f}bp t={beta[i] / se[i]:+5.2f}"
                    f" 正の銘柄 {sym_pos}/{sub['sym'].nunique()} 正の半期 {half_pos}/2"
                )
            res[rule][col] = {"wald": w, "df": df, "p": p, "局面": rows}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(res, ensure_ascii=False, indent=1, default=float), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
