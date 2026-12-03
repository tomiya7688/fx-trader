"""他銘柄での3規則の費用後の成績を、期間の前半・後半と年ごとに分けて見る。

入力: disc3_forward_run.py --symbols ... が出す取引表(E:/program_files/soft/claude/tmp/disc3_oos_trades.csv)。
出力: 規則・期間ごとの件数・平均bp・日でまとめた検定値(標準出力)。
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd


# {
#   "責務": {"day_t": "日ごとに損益を合計し、その日の合計の平均の検定値(日の標準誤差)を返す"},
#   "処理": ["日の合計を作る", "平均÷標準誤差を出す"],
#   "引数": {"g": "列 net と day を持つ表"},
#   "戻り値": {"result": "(件数, 件あたりの平均bp, 日の検定値)"}
# }
def day_t(g: pd.DataFrame) -> tuple[int, float, float]:
    d = g.groupby("day")["net"].sum()
    se = d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 2 else np.nan
    tv = (
        float(d.mean() / se) if np.isfinite(se) and se > 0 else float("nan")
    )  # 日数不足・分散0はNaN
    return len(g), float(g["net"].mean()), tv


# {
#   "責務": {"main": "取引表を読み、規則ごとに前半・後半・年別の成績を表示する"},
#   "処理": ["遅れ5分に絞る", "時刻の中央値で前後半に分ける", "年別も出す"],
#   "引数": [],
#   "戻り値": []
# }
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--trades", type=Path, default=Path("E:/program_files/soft/claude/tmp/disc3_oos_trades.csv")
    )
    ap.add_argument("--delay", default="5分")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    t = pd.read_csv(args.trades)
    t = t[t["delay"] == args.delay]
    t = t[np.isfinite(t["ts"])]
    med = t["ts"].median()  # 時刻の中央値で分ける(件数は均等とは限らない)
    t["半"] = np.where(t["ts"] < med, "前半", "後半")
    t["年"] = pd.to_datetime(t["ts"], unit="ms", utc=True).dt.year
    for rule, g in t.groupby("rule"):
        print(f"== {rule} 遅れ{args.delay}")
        for col in ("半", "年"):
            for k, h in g.groupby(col):
                n, m, tv = day_t(h)
                print(f"  {col}={k}: n={n} 平均{m:+.1f}bp 日の検定値{tv:+.2f}")


if __name__ == "__main__":
    main()
