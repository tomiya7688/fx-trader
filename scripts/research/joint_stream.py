"""先行遅行(条件規則2)とMXN円キャリーの日次の流れを重ねて、合算の円・最悪日・破産確率を出す(探索)。

- 先行遅行: results/flows/xlag_ev_hold.json の日次(倍率1のbp、2026-02-01から)。
- キャリー: results/fx_em_carry/daily.csv の MXN:filtered(倍率1の日次リターン。取引日だけ。欠けは0)。
- 重なる期間(2026-02-01〜キャリーの最終日)だけで測る。配分wは、元手のうち先行遅行に回す割合。
"""

import argparse
import csv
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--xlag", type=Path, default=Path("results/flows/xlag_ev_hold.json"))
    ap.add_argument("--carry", type=Path, default=Path("results/fx_em_carry/daily.csv"))
    ap.add_argument("--version", default="条件規則2(保有60秒)")
    ap.add_argument("--out", type=Path, default=Path("results/flows/joint_stream.json"))
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    ruin = _load("ruin", Path(__file__).with_name("xlag_ruin_run.py"))
    dips = _load("dips", Path(__file__).with_name("dip_buy_stream.py"))
    d = json.loads(args.xlag.read_text(encoding="utf-8"))
    key = next(k for k in d["versions"] if k.startswith(args.version))
    x = np.asarray(d["versions"][key]["daily_lev1_bp"], dtype=float)
    carry = {r["day"]: float(r["MXN:filtered"]) * 1e4 for r in csv.DictReader(args.carry.open())}
    first = dt.date(2026, 2, 1)
    last = min(max(carry), (first + dt.timedelta(days=x.size - 1)).isoformat())
    n = (dt.date.fromisoformat(last) - first).days + 1
    x = x[:n]
    c = np.array([carry.get((first + dt.timedelta(i)).isoformat(), 0.0) for i in range(n)])
    out = {
        "期間": [first.isoformat(), last],
        "日数": n,
        "相関": float(np.corrcoef(x, c)[0, 1]),
        "配分": [],
    }
    print(f"{first}〜{last} {n}日 相関{out['相関']:+.2f}")
    for w in (1.0, 0.8, 0.6, 0.5, 0.3, 0.0):
        for lev_x, lev_c in ((2.0, 1.0), (2.0, 2.0)):
            y = w * lev_x * x + (1 - w) * lev_c * c  # 倍率込みの日次bp
            s = dips.stats(y, 1.0, ruin)
            s.update({"先行遅行の割合": w, "先行遅行の倍率": lev_x, "キャリーの倍率": lev_c})
            out["配分"].append(s)
            print(
                f"先行遅行{w:.0%}(x{lev_x:g})+キャリー(x{lev_c:g}): 日{s['日の平均円']:6.0f}円 月中央{s['月の中央円']:7.0f} "
                f"月損{s['月の損の確率']:.2f} 落{s['最大の落ち込み%']:.1f}% 最悪日{s['最悪日%']:.1f}% 破産{s['破産(30日内)']:.3f} シャープ{s['日のシャープ']:.2f}"
            )
    args.out.write_text(
        json.dumps(out, ensure_ascii=False, indent=1, default=float), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
