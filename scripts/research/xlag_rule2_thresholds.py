"""条件規則2の閾値を、検証開始日より前の取引だけから決めてTOML断片で出す(前向きの設定へ固定するため)。

- 規則: 静か(1時間の変動が下位1/3以下) かつ 先行側の直近60秒の動きが合図の向きで上位1/3以上。
- 母集団: 基準24bp・見る長さ3600秒の合図を、保有ごとに銘柄を全部まとめて数える(xlag_ev_run.pyの条件規則2と同じ)。
"""

import argparse
import datetime as dt
import sys
from pathlib import Path

import numpy as np


# {
#   "責務": {"thresholds": "検証前の取引から、保有ごとのvol1h上限とlead_move60下限を出す"},
#   "処理": ["銘柄のnpzを集める", "検証開始より前かつ基準24bp・3600秒の行だけ使う", "vol1hは下1/3、向きつきlead_move60は上1/3の分位"],
#   "引数": {"folder": "取引表のnpzの置き場", "symbols": "銘柄名の一覧", "before_s": "検証開始のUTC秒", "thr": "基準の閾値", "look": "見る長さ"},
#   "戻り値": ["{保有秒: (vol1h上限, lead_move60下限, 件数)}"]
# }
def thresholds(
    folder: Path,
    symbols: list[str],
    before_s: int,
    thr: float = 24.0,
    look: int = 3600,
    qv: float = 1 / 3,
    qm: float = 2 / 3,
) -> dict[int, tuple[float, float, int]]:
    parts = [np.load(folder / f"{s}.npz") for s in symbols]
    cat = {
        k: np.concatenate([p[k] for p in parts])
        for k in ("signal_s", "way", "look", "hold", "thr", "vol1h", "lead_move60")
    }
    out = {}
    for hold in sorted(set(cat["hold"].tolist())):
        m = (
            (cat["look"] == look)
            & (cat["thr"] == thr)
            & (cat["hold"] == hold)
            & (cat["signal_s"] < before_s)
        )
        if m.sum() < 300:
            continue
        vq = float(np.quantile(cat["vol1h"][m], qv)) if qv < 1 else 1e9
        lq = float(np.quantile((cat["lead_move60"] * cat["way"])[m], qm))
        out[int(hold)] = (vq, lq, int(m.sum()))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trades", type=Path, required=True)
    ap.add_argument("--symbols", nargs="+", required=True)
    ap.add_argument("--qv", type=float, default=1 / 3, help="vol1h上限の分位(1で条件なし)")
    ap.add_argument("--qm", type=float, default=2 / 3, help="lead_move60下限の分位")
    ap.add_argument("--holds", type=int, nargs="*", default=None)
    ap.add_argument("--before", type=dt.date.fromisoformat, default=dt.date(2026, 2, 1))
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    before_s = int(dt.datetime.combine(args.before, dt.time(), dt.UTC).timestamp())
    for hold, (vq, lq, n) in thresholds(
        args.trades, args.symbols, before_s, qv=args.qv, qm=args.qm
    ).items():
        if args.holds and hold not in args.holds:
            continue
        print(
            f"[[rule2]]  # 保有{hold}秒 件数{n}\nhold_s = {hold}\nvol1h_max = {vq:.6f}\nlead_move60_min = {lq:.6f}\n"
        )


if __name__ == "__main__":
    main()
