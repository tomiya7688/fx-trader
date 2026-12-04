"""版ごとの日の表を、元手10万円の固定の建玉の円と、日をずらした対照の比べ方にまとめます。

入力は streams_integrate.py の出力です。2026-08-29以降の行は使いません。
対照は streams_integrate.py --fast --shift-null 種 の出力を --nulls のフォルダから読みます。
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from fx_trader.integration.admissibility import POOLS

CUT = 20693  # 2026-08-28(日番号)
Y2024 = 19723  # 2024-01-01(日番号)
YEN_PER_BP = 10  # 元手と同じ10万円の固定の建玉


# {
#   "責務": {"daily_sharpe": "日の損益の列の、年率にしないシャープを返す"},
#   "引数": {"x": "日の損益の列"},
#   "戻り値": {"sharpe": "平均÷標準偏差。標準偏差が0なら非数"}
# }
def daily_sharpe(x: pd.Series) -> float:
    sd = x.std()
    return float(x.mean() / sd) if sd > 0 else float("nan")


# {
#   "責務": {"yen_row": "1つの配分の、固定の建玉の円の成績を返す"},
#   "処理": ["bpを円へ直す", "年ごとの合計、最大の下げ、最悪の日を出す"],
#   "引数": {"bp": "日番号を行名に持つ、予算1あたりの日の損益(bp)"},
#   "戻り値": {"row": "合計、年の平均、2024年以後の年の平均、下げ、最悪の日、年ごと"}
# }
def yen_row(bp: pd.Series) -> dict:
    y = pd.Series(bp.to_numpy() * YEN_PER_BP, index=pd.to_datetime(bp.index, unit="D"))
    cum = np.r_[0.0, y.cumsum()]
    late = y[y.index >= "2024-01-01"]
    return {
        "total": float(y.sum()),
        "per_year": float(y.sum() / (len(y) / 365)),
        "per_year_2024": float(late.sum() / (len(late) / 365)) if len(late) else float("nan"),
        "max_drawdown": float((np.maximum.accumulate(cum) - cum).max()),
        "worst_day": float(y.min()),
        "by_year": {int(a): round(float(v)) for a, v in y.groupby(y.index.year).sum().items()},
    }


# {
#   "責務": {"load_nulls": "対照の表を読み、欠けた種を返す"},
#   "処理": ["種1から順に表を探す", "打ち切りの日より後の行を外す"],
#   "引数": {"folder": "対照の出力のフォルダ", "pool": "版の名前", "seeds": "要求する対照の回数"},
#   "戻り値": {"nulls": "読めた対照の表の一覧", "missing": "表がない種の一覧"}
# }
def load_nulls(folder: Path, pool: str, seeds: int) -> tuple[list, list]:
    nulls, missing = [], []
    for s in range(1, seeds + 1):
        path = folder / f"streams_shift{s}_{pool}.csv"
        if not path.exists():
            missing.append(s)
            continue
        table = pd.read_csv(path, index_col=0)
        nulls.append(table[table.index <= CUT])
    return nulls, missing


# {
#   "責務": {"main": "版ごとの円の表と、対照の回数を表示する"},
#   "引数": [],
#   "戻り値": [],
#   "副作用": ["標準出力へ表を書きます"]
# }
def main() -> None:
    ap = argparse.ArgumentParser(description="版ごとの円と対照の要約")
    ap.add_argument("--folder", type=Path, default=Path("results/streams"))
    ap.add_argument("--nulls", type=Path, default=None, help="対照の出力のフォルダ")
    ap.add_argument("--seeds", type=int, default=11)
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    for pool in POOLS:
        base = args.folder if pool == "all" else args.folder / f"pool_{pool}"
        path = base / "integration_daily.csv"
        if not path.exists():
            continue
        d = pd.read_csv(path, index_col=0)
        d = d[d.index <= CUT]
        print(f"\n## {pool} {len(d)}日")
        for k in d.columns:
            r = yen_row(d[k])
            print(
                f"{k} 合計{r['total']:+.0f}円 年{r['per_year']:+.0f} "
                f"2024以後の年{r['per_year_2024']:+.0f} 下げ{r['max_drawdown']:.0f} "
                f"最悪{r['worst_day']:.0f} {r['by_year']}"
            )
        if args.nulls is None:
            continue
        nulls, missing = load_nulls(args.nulls, pool, args.seeds)
        if missing:
            print(f"対照が不完全です: {len(nulls)}/{args.seeds}回(欠けた種 {missing})")
        if not nulls:
            continue
        for k in (c for c in nulls[0].columns if c != "A"):
            totals = np.array([yen_row(n[k])["total"] for n in nulls])
            real_total = yen_row(d[k])["total"]
            print(
                f"対照の円 {k} 実{real_total:+.0f} 平均{totals.mean():+.0f} "
                f"実以上{int((totals >= real_total).sum())}/{len(totals)}"
            )
        for k in (c for c in nulls[0].columns if c != "A"):
            for label, lo in (("全期間", 0), ("2024以後", Y2024)):
                real = daily_sharpe(d.loc[d.index >= lo, k])
                other = np.array([daily_sharpe(n.loc[n.index >= lo, k]) for n in nulls])
                print(
                    f"対照 {k} {label} 実{real:+.3f} 平均{other.mean():+.3f}"
                    f"({other.min():+.3f}〜{other.max():+.3f}) "
                    f"実以上{int((other >= real).sum())}/{len(other)}"
                )


if __name__ == "__main__":
    main()
