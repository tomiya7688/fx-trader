"""多数の流れ(results/streams)を、軸で自動調整する統合が等配分に勝つかを歩進で測る(探索)。

- 入力: results/streams/*.csv(.gz)の長い形(stream,group,day,pnl_bp,trades)。stream_cluster.load_matrix で日x流れにする(キャッシュあり)。
- 歩進: 第t日の重みは、第t-1日までの直近250稼働日だけから作る(行をずらして未来を使わない)。
- 方式: A等配分 / B下限(平均-標準誤差)が正の流れだけ等配分 / F平均の正の部分 / G平均÷大失敗(下位5%) / H=G×劣化(直近60日が窓の平均より悪ければ半減)。
- 予算: その日に稼働している流れに合計1を配る。見送り(全部0)の日は0。
- 注意: results/streams の流れは、過去に有望として作られた選択の偏りがある。等配分との差を見る比較としてのみ読む。
"""

import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

WIN = 250
MINP = 60


def _load_matrix_mod():
    spec = importlib.util.spec_from_file_location(
        "sc", Path(__file__).with_name("stream_cluster.py")
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", type=Path, default=Path("results/streams"))
    ap.add_argument(
        "--cache", type=Path, default=Path("E:/program_files/soft/claude/tmp/streams_matrix.pkl")
    )
    ap.add_argument("--min-days", type=int, default=200)
    ap.add_argument("--start", type=int, default=19600, help="評価の開始日(日番号)")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    if args.cache.exists():
        m = pd.read_pickle(args.cache)
    else:
        m = _load_matrix_mod().load_matrix(args.folder, args.min_days)
        args.cache.parent.mkdir(parents=True, exist_ok=True)
        m.to_pickle(args.cache)
    m = m.sort_index()
    act = m.notna()
    x = m.fillna(0.0)
    # 稼働日だけの直近窓の統計(その日を含まないよう1日ずらす)
    r = m.rolling(WIN, min_periods=MINP)
    mu = r.mean().shift(1)
    sd = r.std().shift(1)
    n = r.count().shift(1)
    q05 = r.quantile(0.05).shift(1)
    mu60 = m.rolling(60, min_periods=20).mean().shift(1)
    lcb = mu - sd / np.sqrt(n)
    tail = q05.abs() + 1e-9
    score = {
        "B": (lcb > 0).astype(float),
        "F": mu.clip(lower=0).fillna(0.0),
        "G": (mu.clip(lower=0) / tail).fillna(0.0),
        "H": (mu.clip(lower=0) / tail * np.where(mu60 < mu, 0.5, 1.0)).fillna(0.0),
    }
    # 独立性: 20日ごとに直近250日の相関を作り、似た流れの数(正の相関の合計)で割る
    xa = x.to_numpy()
    red = np.zeros(xa.shape)
    for t in range(WIN, len(m), 20):
        c = np.nan_to_num(np.corrcoef(xa[t - WIN : t].T))
        np.fill_diagonal(c, 0.0)
        red[t : t + 20] = np.clip(c, 0, None).sum(axis=1)
    indep = pd.DataFrame(1.0 / (1.0 + red), index=m.index, columns=m.columns)
    score["I"] = score["G"] * indep
    score["J"] = score["H"] * indep
    cut = m.index >= args.start
    res = {}
    k = act.sum(axis=1).replace(0, np.nan)
    res["A"] = (x.where(act, 0.0).sum(axis=1) / k).fillna(0.0)
    for name, sc in score.items():
        w = sc.where(act, 0.0)
        tot = w.sum(axis=1).replace(0, np.nan)
        res[name] = ((w * x).sum(axis=1) / tot).fillna(0.0)
        res[name + "_used"] = (tot.notna()).astype(float)
    df = pd.DataFrame(res)[cut]
    names = {
        "A": "等配分",
        "B": "下限が正だけ等配分",
        "F": "平均の正の部分",
        "G": "平均÷大失敗",
        "H": "平均÷大失敗×劣化",
        "I": "G×独立性",
        "J": "H×独立性",
    }
    print(f"流れ数 {m.shape[1]}、評価日数 {len(df)}、稼働流れの中央 {int(k[cut].median())}")
    for key, label in names.items():
        s = df[key]
        trade = s[df.get(key + "_used", 1.0) > 0] if key != "A" else s
        print(
            f"{key} {label:14s} 日平均{s.mean():+7.2f}bp 日勝率(建てた日){(trade > 0).mean():.2f} 最悪日{s.min():+8.0f}"
            f" 総{s.sum():+9.0f} 日シャープ{s.mean() / s.std():+.3f}"
        )
    for key in ("B", "F", "G", "H", "I", "J"):
        d = df[key] - df["A"]
        print(f"{key}-A 日差 平均{d.mean():+.3f}bp t={d.mean() / (d.std() / np.sqrt(len(d))):+.2f}")


if __name__ == "__main__":
    main()
