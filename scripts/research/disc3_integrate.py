"""3規則の判断を、信頼の軸から自動調整する統合で束ね、等配分に勝つかを歩進で測る(探索)。

- 入力: results/discovery/disc3_trades_all.csv(遅れ5分)。各行は判断(規則・銘柄・時刻・向き・費用後の損益・荒さ)。
- 歩進: 判断時刻tでは、結果が確定した(判断時刻+保有 <= t)の行だけから、規則×荒さごとの軸を作る。
- 配分: 同じ時刻の判断の集まりに予算1を配る。等配分(A) / 期待値の下限(B) / 下限÷大失敗(C) / さらに劣化で半減(D) / 規則×荒さの軸を使わず規則だけ(E)。
- 指標: 日の損益(予算1あたりのbp)の平均・日勝率・最悪日・日シャープ、建てた時刻の割合。
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from fx_trader.integration import reliability_axes as ra

HOLD_MS = {
    "disc_spike60": 12 * 300_000,
    "disc_bounce60": 12 * 300_000,
    "disc_crowd240": 48 * 300_000,
}
WARM = 150  # 軸を使い始める最小の確定件数
WIN = 600  # 軸を作る直近の確定件数


# {
#   "責務": {"score": "規則×荒さの確定済み判断から、配分の素点を返す(方式ごと)"},
#   "引数": {"net": "確定済みの費用後損益(古い順)", "mode": "B/C/D/E"},
#   "戻り値": ["素点(0以上)"]
# }
def score(net: np.ndarray, mode: str) -> float:
    if len(net) < WARM:
        return 0.0
    net = net[-WIN:]
    n = len(net)
    lcb = float(net.mean() - net.std() / np.sqrt(n))
    if mode in ("F", "G", "H"):  # 閾値で切らず、平均の正の部分に比例(縮めない粗い版)
        mu = float(net.mean())
        if mu <= 0:
            return 0.0
        if mode == "F":
            return mu
        tab = {
            "ts": np.arange(n, dtype=float),
            "dir": np.ones(n),
            "conf": np.full(n, 0.5),
            "net": net,
            "decided": np.arange(n, dtype=float),
        }
        a = ra.axes_at(tab, now=float(n), recent=min(60, n // 3))
        sc = mu / (abs(a["big_fail_mean"]) + 1e-9)
        return sc * (0.5 if mode == "H" and a["drift"] < 0 else 1.0)
    if lcb <= 0:
        return 0.0
    if mode == "B":
        return lcb
    tab = {
        "ts": np.arange(n, dtype=float),
        "dir": np.ones(n),
        "conf": np.full(n, 0.5),
        "net": net,
        "decided": np.arange(n, dtype=float),
    }
    a = ra.axes_at(tab, now=float(n), recent=min(60, n // 3))
    s = lcb / (abs(a["big_fail_mean"]) + 1e-9)
    if mode == "D" and a["drift"] < 0:
        s *= 0.5
    return s


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trades", type=Path, default=Path("results/discovery/disc3_trades_all.csv"))
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    t = pd.read_csv(args.trades)
    t = t[t["delay"] == "5分"].copy()
    t["done"] = t["ts"] + t["rule"].map(HOLD_MS)
    t["cell"] = t["rule"] + "|" + np.where(t["荒さ"] == "荒れ", "荒", "他")
    t = t.sort_values("ts").reset_index(drop=True)
    # 信号の強さの3分位(規則ごとに、直前までの分布。最初の200件は一定)による建玉の倍率
    t["tier"] = 1.0
    for rule, g in t.groupby("rule"):
        s = g["強さ"]
        q1 = s.shift(1).expanding(200).quantile(1 / 3)
        q2 = s.shift(1).expanding(200).quantile(2 / 3)
        t.loc[g.index, "tier"] = np.where(
            q1.isna(), 1.0, np.where(s <= q1, 0.5, np.where(s <= q2, 1.0, 1.5))
        )
    # 自信の順位力(強さと損益の順位相関)が直近の確定行で正の規則にだけ、強さの倍率を掛ける
    t["tier2"] = 1.0
    for rule, g in t.groupby("rule"):
        done_sorted = g.sort_values("done")
        d, st, nt = (
            done_sorted["done"].to_numpy(),
            done_sorted["強さ"].to_numpy(),
            done_sorted["net"].to_numpy(),
        )
        day = (g["ts"] // 86_400_000).to_numpy()
        corr_by_day = {}
        for dd in np.unique(day):
            m = d <= dd * 86_400_000
            idx = np.nonzero(m)[0][-600:]
            corr_by_day[dd] = ra._spearman(st[idx], nt[idx]) if len(idx) >= 200 else 0.0
        use = np.array([corr_by_day[x] > 0.03 for x in day])
        t.loc[g.index, "tier2"] = np.where(use, g["tier"].to_numpy(), 1.0)
    cells = {c: g.sort_values("done") for c, g in t.groupby("cell")}
    cell_done = {c: (g["done"].to_numpy(), g["net"].to_numpy()) for c, g in cells.items()}
    rule_done = {
        r: (g["done"].to_numpy(), g["net"].to_numpy())
        for r, g in t.sort_values("done").groupby("rule")
    }
    modes = ("A", "B", "C", "D", "E", "F", "G", "H", "N", "M", "Q", "P")
    rows = []
    for ts, g in t.groupby("ts"):
        k = len(g)
        for mode in modes:
            if mode == "A":
                w = np.full(k, 1.0 / k)
            elif mode == "Q":  # 等配分×規則ごとに自信が使える時だけの倍率
                w = g["tier2"].to_numpy() / g["tier2"].sum()
            elif mode == "N":  # 等配分×強さの倍率(強さの自信だけ)
                w = g["tier"].to_numpy() / g["tier"].sum()
            else:
                m = {"E": "C", "M": "H", "P": "H"}.get(mode, mode)
                sc = []
                for _, r in g.iterrows():
                    d, x = rule_done[r["rule"]] if mode == "E" else cell_done[r["cell"]]
                    sc.append(score(x[d <= ts], m))
                sc = np.asarray(sc)
                if mode == "M":
                    sc = sc * g["tier"].to_numpy()
                if mode == "P":
                    sc = sc * g["tier2"].to_numpy()
                w = sc / sc.sum() if sc.sum() > 0 else np.zeros(k)
            rows.append((ts, mode, float((w * g["net"].to_numpy()).sum()), float(w.sum())))
    r = pd.DataFrame(rows, columns=["ts", "mode", "pnl", "used"])
    r["day"] = (r["ts"] + 2 * 3600 * 1000) // 86_400_000
    start = t["ts"].min() + 30 * 86_400_000 * 3  # 軸が安定するまでの助走(約3か月)を除く
    r = r[r["ts"] >= start]
    names = {
        "A": "等配分",
        "B": "下限",
        "C": "下限÷大失敗",
        "D": "下限÷大失敗×劣化",
        "E": "規則だけの軸",
        "F": "平均の正の部分",
        "G": "平均÷大失敗",
        "H": "平均÷大失敗×劣化",
        "N": "等配分×強さの倍率",
        "M": "H×強さの倍率",
        "Q": "等配分×使える規則だけの倍率",
        "P": "H×使える規則だけの倍率",
    }
    for mode in modes:
        s = r[r["mode"] == mode].groupby("day")["pnl"].sum()
        used = r[r["mode"] == mode]["used"].mean()
        traded = r[(r["mode"] == mode) & (r["used"] > 0)].groupby("day")["pnl"].sum()
        print(
            f"{mode} {names[mode]:10s} 日平均{s.mean():+7.1f}bp 日勝率(建てた日){(traded > 0).mean():.2f} 最悪日{s.min():+8.0f} 総{s.sum():+9.0f} 日シャープ{s.mean() / s.std():+.2f} 建てた割合{used:.2f} 日数{len(s)}"
        )

    # 等配分との日ごとの差の対応のあるt値(重みで増えた分が偶然かを見る)
    piv = r.groupby(["day", "mode"])["pnl"].sum().unstack("mode").fillna(0.0)
    piv.to_csv("results/discovery/disc3_integration_daily.csv")  # 検定・資本曲線の入力
    for mode in modes[1:]:
        d = piv[mode] - piv["A"]
        print(
            f"{mode} - 等配分 の日差 平均{d.mean():+.1f}bp t={d.mean() / (d.std() / np.sqrt(len(d))):+.2f}"
        )


if __name__ == "__main__":
    main()
