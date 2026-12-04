"""一定の値から上下に離れた時、戻るまでの時間と値動きを、パターン別に測る(探索。取引ではなく分析)。

- 基準の値: 過去W分の平均(対数価格)。離れ=現在との差(bp)を、過去7日のW分変化の標準偏差(σ)で割ったz。
- 事象: |z|が閾値を初めて超えた分。W分の間は同じ銘柄で次の事象を数えない。
- 結果: 戻り(基準へ向かう向きの値動き、bp)を15分・1時間・4時間・24時間後で。半分戻るまでの時間。さらに離れる幅(最大)。
- パターン: 離れの向き(上/下)、直近7日の流れ(上昇・横ばい・下落)と離れの向きの一致、窓W、閾値z。
先行側(Binance現物)の1分値で測る。発注可能な値ではないので、取引の成績ではなく、形の確認。
"""

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np

HORIZONS = [15, 60, 240, 1440]


# {
#   "責務": {"load_minutes": "銘柄の1分値(終値)を、日付の欠けを空(nan)で埋めて連結する"},
#   "引数": {"folder": "銘柄の保存先", "first": "最初の日", "last": "最後の日"},
#   "戻り値": ["対数価格の1分値(欠けはnan)"]
# }
def load_minutes(folder: Path, first: dt.date, last: dt.date) -> np.ndarray:
    days = (last - first).days + 1
    out = np.full(days * 1440, np.nan)
    for k in range(days):
        f = folder / f"{first + dt.timedelta(days=k)}.npz"
        if not f.exists():
            continue
        close = np.load(f)["close"].astype(float)
        if close.size < 86400:
            continue
        out[k * 1440 : (k + 1) * 1440] = np.log(close[59:86400:60])
    return out


# {
#   "責務": {"events_for": "1銘柄で、離れのzが閾値を初めて超えた分と、その時の指標を返す"},
#   "処理": ["過去W分の平均を基準にした離れ(bp)", "過去7日のW分変化の標準偏差でz", "窓Wの間は次を数えない"],
#   "引数": {"p": "対数価格の1分値", "w": "窓(分)", "zk": "閾値"},
#   "戻り値": ["事象の辞書(添字・離れ・z・直近7日の流れbp)"]
# }
def events_for(p: np.ndarray, w: int, zk: float) -> dict:
    n = p.size
    good = np.isfinite(p)
    pf = np.where(good, p, 0.0)
    c = np.cumsum(pf)
    cnt = np.cumsum(good.astype(float))
    ref = np.full(n, np.nan)
    ok = np.arange(n) >= w
    s = c[w:] - c[:-w]
    k = cnt[w:] - cnt[:-w]
    ref[w:] = np.where(k > w * 0.9, s / np.maximum(k, 1), np.nan)
    disp = (p - ref) * 1e4
    diff = np.full(n, np.nan)
    diff[w:] = (p[w:] - p[:-w]) * 1e4
    wk = 7 * 1440
    d2 = np.where(np.isfinite(diff), diff, 0.0)
    g = np.isfinite(diff).astype(float)
    cs, cq, cg = np.cumsum(d2), np.cumsum(d2 * d2), np.cumsum(g)
    sig = np.full(n, np.nan)
    lo = np.arange(n) - wk
    m = lo > 0
    gi = cg[m] - cg[lo[m]]
    mean = (cs[m] - cs[lo[m]]) / np.maximum(gi, 1)
    var = (cq[m] - cq[lo[m]]) / np.maximum(gi, 1) - mean**2
    sig[m] = np.where(gi > wk * 0.5, np.sqrt(np.maximum(var, 1e-12)), np.nan)
    z = disp / sig
    trend = np.full(n, np.nan)
    trend[wk:] = (p[wk:] - p[:-wk]) * 1e4
    hit = np.isfinite(z) & (np.abs(z) >= zk)
    first = np.nonzero(hit & ~np.roll(hit, 1))[0]
    idx, last = [], -(10**9)
    for i in first:
        if i - last >= w and i + max(HORIZONS) < n:
            idx.append(i)
            last = i
    idx = np.asarray(idx, dtype=int)
    return {"idx": idx, "disp": disp[idx], "z": z[idx], "trend": trend[idx], "sig": sig[idx]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--first", type=dt.date.fromisoformat, default=dt.date(2026, 1, 1))
    ap.add_argument("--last", type=dt.date.fromisoformat, default=dt.date(2026, 12, 1))
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    syms = sorted(p.name for p in (args.data / "bn").iterdir() if p.is_dir())
    prices = {s: load_minutes(args.data / "bn" / s, args.first, args.last) for s in syms}
    rows = []
    for w in (60, 240, 1440):
        for zk in (2.0, 3.0):
            pool = {h: [] for h in HORIZONS}
            meta = {"dir": [], "align": [], "trend_z": [], "half": [], "ext": [], "disp": []}
            for s, p in prices.items():
                ev = events_for(p, w, zk)
                for j, i in enumerate(ev["idx"]):
                    d = ev["disp"][j]
                    side = np.sign(d)
                    for h in HORIZONS:
                        pool[h].append(-side * (p[i + h] - p[i]) * 1e4)
                    path = -side * (p[i + 1 : i + 1 + max(HORIZONS)] - p[i]) * 1e4
                    hitm = np.nonzero(path >= 0.5 * abs(d))[0]
                    meta["half"].append(hitm[0] + 1 if hitm.size else np.nan)
                    meta["ext"].append(float(max(0.0, -np.nanmin(path[:240]))))
                    meta["dir"].append(side)
                    tr = ev["trend"][j]
                    meta["trend_z"].append(tr / (ev["sig"][j] * np.sqrt(7 * 1440 / w)))
                    meta["align"].append(np.sign(tr) == side if np.isfinite(tr) else np.nan)
                    meta["disp"].append(abs(d))
            if not meta["dir"]:
                continue
            rets = {h: np.asarray(v) for h, v in pool.items()}
            dire = np.asarray(meta["dir"])
            tz = np.asarray(meta["trend_z"])
            q = np.nanquantile(tz, [1 / 3, 2 / 3])
            half = np.asarray(meta["half"])
            ext = np.asarray(meta["ext"])
            groups = {
                "全部": np.ones(dire.size, bool),
                "上に離れた": dire > 0,
                "下に離れた": dire < 0,
                "流れ上昇": tz >= q[1],
                "流れ横ばい": (tz > q[0]) & (tz < q[1]),
                "流れ下落": tz <= q[0],
                "流れと同じ向きに離れた": np.asarray(meta["align"], dtype=float) == 1,
                "流れと逆に離れた": np.asarray(meta["align"], dtype=float) == 0,
            }
            for name, m in groups.items():
                if m.sum() < 30:
                    continue
                rows.append(
                    {
                        "窓分": w,
                        "z": zk,
                        "群": name,
                        "n": int(m.sum()),
                        "離れ中央bp": float(np.median(np.asarray(meta["disp"])[m])),
                        **{f"戻り{h}分_平均bp": float(rets[h][m].mean()) for h in HORIZONS},
                        **{f"戻り{h}分_戻る割合": float((rets[h][m] > 0).mean()) for h in HORIZONS},
                        "半分戻る割合_24h内": float(np.isfinite(half[m]).mean()),
                        "半分戻るまで中央分": float(np.nanmedian(half[m]))
                        if np.isfinite(half[m]).any()
                        else None,
                        "さらに離れる最大中央bp_4h": float(np.median(ext[m])),
                    }
                )
    args.out.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    for r in rows:
        print(
            f"W{r['窓分']:5d} z{r['z']:.0f} {r['群']:12s} n={r['n']:5d} 離れ{r['離れ中央bp']:5.0f}bp "
            f"戻り15分{r['戻り15分_平均bp']:6.1f} 1h{r['戻り60分_平均bp']:6.1f} 4h{r['戻り240分_平均bp']:6.1f} 24h{r['戻り1440分_平均bp']:6.1f} "
            f"半分戻る{r['半分戻る割合_24h内']:.2f} 中央{r['半分戻るまで中央分']}分"
        )


if __name__ == "__main__":
    main()
