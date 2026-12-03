"""全流れの日損益を1つの表にし、相関で束ねて「実質の独立な数」と代表の流れを出す(探索)。

- 入力: results/streams/*.csv(.gz)の長い形(stream,group,day,pnl_bp,trades)。
- 出力: results/streams/cluster_report.json(束ね方・実質の数・代表)。
- 目的: 同じ出来事に反応する流れを束ね、束の中の流れは捨てず重みをつけて合成する(束の合成の流れ)。
  各流れの判断の力は同じではないので等分にせず、日シャープの正の部分に比例した重みにする(学習は次の段で歩進)。
  束を作るのは数を減らすためではなく、束の中の『否』も情報として使うため。
"""

import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


# {
#   "責務": {"load_matrix": "長い形の流れ表を全部読み、(日 x 流れ)の損益表にする"},
#   "引数": {"folder": "流れの表の置き場", "min_days": "最小の稼働日数"},
#   "戻り値": ["日x流れのDataFrame(取引の無い日はNaN)"]
# }
def load_matrix(folder: Path, min_days: int, value: str = "pnl_bp") -> pd.DataFrame:
    parts = []
    for f in sorted(glob.glob(str(folder / "*.csv*"))):
        try:
            d = pd.read_csv(f, usecols=["stream", "day", value])
        except ValueError, KeyError:
            continue
        d["stream"] = Path(f).name.split(".")[0] + "|" + d["stream"].astype(str)
        parts.append(d.groupby(["stream", "day"], as_index=False)[value].sum())
    t = pd.concat(parts)
    m = t.pivot(index="day", columns="stream", values=value)
    return m.loc[:, m.notna().sum() >= min_days]


# {
#   "責務": {"effective_n": "相関行列の固有値から、実質の独立な数(参加率)を返す"},
#   "引数": {"corr": "相関行列"},
#   "戻り値": ["実質の数(1〜流れ数)"]
# }
def effective_n(corr: np.ndarray) -> float:
    w = np.clip(np.linalg.eigvalsh(corr), 0, None)
    return float(w.sum() ** 2 / (w**2).sum())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", type=Path, default=Path("results/streams"))
    ap.add_argument("--min-days", type=int, default=60)
    ap.add_argument("--cut", type=float, default=0.5, help="束ねる相関の下限")
    ap.add_argument("--out", type=Path, default=Path("results/streams/cluster_report.json"))
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    m = load_matrix(args.folder, args.min_days)
    z = m.fillna(0.0)  # 取引の無い日は損益0
    corr = z.corr(min_periods=30).fillna(0.0).to_numpy()
    np.fill_diagonal(corr, 1.0)
    # 相関が cut 以上の流れを貪欲に束ね、日シャープの高い流れを代表にする
    sr = (z.mean() / z.std().replace(0, np.nan)).fillna(-9).to_numpy()
    order = np.argsort(-sr)
    taken, groups = set(), []
    for i in order:
        if i in taken:
            continue
        mem = [j for j in range(len(sr)) if j not in taken and corr[i, j] >= args.cut]
        taken.update(mem)
        groups.append((i, mem))
    names = list(z.columns)
    comp = []
    for i, mem in groups:
        w = np.clip(sr[mem], 0, None) + 1e-6
        w = w / w.sum()
        series = z.iloc[:, mem].to_numpy() @ w
        comp.append(
            (float(series.mean() / series.std()) if series.std() > 0 else 0.0, float(sr[mem].max()))
        )
    out = {
        "流れ数": len(names),
        "日数": int(z.shape[0]),
        "実質の独立な数": effective_n(corr),
        "束の数": len(groups),
        "束": [
            {
                "代表": names[i],
                "代表の日シャープ": float(sr[i]),
                "件数": len(mem),
                "合成の日シャープ": comp[k][0],
                "最良メンバーの日シャープ": comp[k][1],
                "メンバー": [names[j] for j in mem[:8]],
            }
            for k, (i, mem) in enumerate(groups[:40])
        ],
    }
    args.out.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print({k: v for k, v in out.items() if k != "束"})
    for g in out["束"][:15]:
        print(
            g["代表"],
            g["件数"],
            f"合成{g['合成の日シャープ']:.2f} 最良メンバー{g['最良メンバーの日シャープ']:.2f}",
        )


if __name__ == "__main__":
    main()
