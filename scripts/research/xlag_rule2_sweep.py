"""条件規則2の周辺(閾値・保有・見る長さ・分位)を広げて、円の稼ぎが増える設定があるかを測る(探索)。

- 取引表: 全銘柄・全閾値・全保有の合図(xlag_trades_run.py)。費用後の値幅 net = pnl_bp - 2*手数料 - 1。
- 規則2: vol1h が下位q_v以下、かつ 向きを掛けた lead_move60 が上位q_m以上。分位は検証開始(2026-02-01)より前の同じ設定の取引だけで決める。
- 口座: 全銘柄で同時に1つ(先に決済が終わるまで次を取らない)。倍率2。日次は決済日に計上。
- 選択と確認: 2026-02〜06月(選択)で円の多い設定を選び、2026-07〜11月(確認)で測り直す。確認の期間は選択に使わない。
"""

import argparse
import datetime as dt
import json
import sys
import tomllib
from pathlib import Path

import numpy as np

SLIP_BP = 1.0
# (vol1hの上限の分位, 向きを掛けたlead_move60の下限の分位)。(1,0)は条件なし
QUANTILES = (
    (1 / 3, 2 / 3),
    (1 / 2, 2 / 3),
    (1 / 3, 1 / 2),
    (1 / 2, 1 / 2),
    (2 / 3, 2 / 3),
    (1.0, 0.5),
    (1.0, 0.0),
    (0.5, 0.0),
    (1.0, 2 / 3),
    (2 / 3, 0.5),
    (0.5, 1 / 3),
    (2 / 3, 1 / 3),
)


def _epoch(day: dt.date) -> int:
    return int(dt.datetime.combine(day, dt.time(), dt.UTC).timestamp())


# {
#   "責務": {"take_first": "合図の秒の順に、前の取引の決済が終わってからの最初の取引だけを取る"},
#   "引数": {"signal": "合図の秒", "close": "決済の秒"},
#   "戻り値": ["採った行の添字(入力の並びでの位置)"]
# }
def take_first(signal: np.ndarray, close: np.ndarray) -> np.ndarray:
    order = np.argsort(signal, kind="stable")
    free, keep = -1, []
    for i in order:
        if signal[i] >= free:
            keep.append(i)
            free = close[i]
    return np.asarray(keep, dtype=int)


# {
#   "責務": {"evaluate": "取った取引から、期間内の日次(倍率1のbp)と1件・件数を出す"},
#   "引数": {"net": "費用後の値幅", "close": "決済の秒", "d0": "期間の最初の日番号", "n": "日数"},
#   "戻り値": ["日次bp", "1件の平均bp"]
# }
def evaluate(net: np.ndarray, close: np.ndarray, d0: int, n: int):
    daily = np.zeros(n)
    if net.size:
        day = (close // 86400).astype(int) - d0
        ok = (day >= 0) & (day < n)
        np.add.at(daily, day[ok], net[ok])
    return daily, float(net.mean()) if net.size else 0.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trades", type=Path, required=True)
    ap.add_argument("--config", type=Path, default=Path("config/xlag_trades.toml"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--lev", type=float, default=2.0)
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    cfg = tomllib.loads(args.config.read_text(encoding="utf-8"))
    fees = {s["name"]: s["fee_bp_side"] for s in cfg["symbols"]}
    cols = ("signal_s", "entry_s", "way", "look", "hold", "thr", "pnl_bp", "vol1h", "lead_move60")
    parts = []
    for f in sorted(args.trades.glob("*.npz")):
        if f.stem not in fees:
            continue
        z = np.load(f)
        d = {k: z[k] for k in cols}
        d["net"] = z["pnl_bp"] - 2.0 * fees[f.stem] - SLIP_BP
        parts.append(d)
    t = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    t["move"] = t["lead_move60"] * t["way"]
    t["close"] = t["entry_s"] + t["hold"]
    start, mid, end = (
        _epoch(dt.date(2026, 2, 1)),
        _epoch(dt.date(2026, 7, 1)),
        _epoch(dt.date(2026, 12, 1)),
    )
    d0, n_all = start // 86400, (end - start) // 86400
    rows = []
    for look in (600, 3600):
        for thr in (8.0, 12.0, 16.0, 24.0, 32.0):
            for hold in (30, 60, 120, 180, 300):
                cell = (t["look"] == look) & (t["thr"] == thr) & (t["hold"] == hold)
                pre = cell & (t["signal_s"] < start)
                if pre.sum() < 300:
                    continue
                for qv, qm in QUANTILES:
                    vmax = np.quantile(t["vol1h"][pre], qv)
                    mmin = np.quantile(t["move"][pre], qm)
                    for part, lo, hi in (("選択", start, mid), ("確認", mid, end)):
                        m = cell & (t["signal_s"] >= lo) & (t["signal_s"] < hi)
                        m &= (t["vol1h"] <= vmax) & (t["move"] >= mmin)
                        idx = np.nonzero(m)[0]
                        keep = idx[take_first(t["signal_s"][idx], t["close"][idx])]
                        daily, mean = evaluate(t["net"][keep], t["close"][keep], d0, n_all)
                        days = (hi - lo) // 86400
                        seg = daily[(lo - start) // 86400 : (hi - start) // 86400]
                        rows.append(
                            {
                                "look": look,
                                "thr": thr,
                                "hold": hold,
                                "分位": [round(qv, 2), round(qm, 2)],
                                "期間": part,
                                "件数": int(keep.size),
                                "1件bp": mean,
                                "日平均円": float(1e5 * args.lev * seg.mean() / 1e4),
                                "日の損の割合": float((seg < 0).mean()),
                                "日数": int(days),
                            }
                        )
    args.out.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    by = {}
    for r in rows:
        by.setdefault((r["look"], r["thr"], r["hold"], tuple(r["分位"])), {})[r["期間"]] = r
    pairs = [(k, v["選択"], v["確認"]) for k, v in by.items() if "選択" in v and "確認" in v]
    pairs.sort(key=lambda p: -p[1]["日平均円"])
    print(f"設定数 {len(pairs)}。選択期間の円が多い順の上位(確認期間で測り直し):")
    for k, a, b in pairs[:12]:
        print(
            f"look{k[0]} thr{k[1]:g} hold{k[2]} 分位{k[3]}: 選択 日{a['日平均円']:5.0f}円 件{a['件数']} 1件{a['1件bp']:.1f}bp"
            f" | 確認 日{b['日平均円']:5.0f}円 件{b['件数']} 1件{b['1件bp']:.1f}bp"
        )
    chosen = [p for p in pairs if p[1]["日平均円"] > 0]
    pos = sum(p[2]["日平均円"] > 0 for p in chosen)
    print(f"選択で正 {len(chosen)}設定のうち、確認でも正 {pos}")
    top = pairs[: max(1, len(pairs) // 10)]
    print(
        f"選択の上位1割({len(top)}設定)の確認の日平均円の中央 {np.median([p[2]['日平均円'] for p in top]):.0f}"
    )
    base = by[(3600, 24.0, 60, (0.33, 0.67))]
    print(
        f"基準(3600/24bp/60秒/1/3×上1/3): 選択 {base['選択']['日平均円']:.0f}円 確認 {base['確認']['日平均円']:.0f}円"
    )


if __name__ == "__main__":
    main()
