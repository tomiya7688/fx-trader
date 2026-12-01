# ruff: noqa: E501
# 遅れの応答を、グループ別・時間帯別・荒さ別・前後半別に集計する(slow_report_xcorr.pyの続き)
# 使い方: python slow_report_groups.py xcorr.pickle 先行元(mkt など) [開始日 終了日]
import pickle  # 自分で書いた出力だけを読む(外部のpickleは読まない)
import sys
import tomllib
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import slow_lib as sl  # noqa: E402
from slow_report_xcorr import collect, lag_beta, reach_time  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]


# {
#   "責務": {"load_groups": "config/groups/crypto.toml の資産ごとの群(時価総額帯・エコシステム・用途・ミームの系統)を読む"},
#   "戻り値": "{銘柄: {軸: 値}}"
# }
def load_groups():
    t = tomllib.load(open(ROOT / "config/groups/crypto.toml", "rb"))
    out = {}
    for sym, a in t.get("assets", {}).items():
        g = a.get("g", {})
        out[sym] = {k: (v if isinstance(v, list) else [v]) for k, v in g.items()}
    return out


# {
#   "責務": {"beta300": "遅れの応答の和から、h秒(既定300秒)の純粋な応答を返す"},
#   "戻り値": "(beta, t50, t90)"
# }
def summarize(reg4):
    b, _ = lag_beta(reg4)
    return b, reach_time(b, 0.5), reach_time(b, 0.9)


if __name__ == "__main__":
    cache = pickle.load(open(sys.argv[1], "rb"))
    ld = sys.argv[2]
    days = sorted(cache)
    if len(sys.argv) > 4:
        days = [d for d in days if sys.argv[3] <= d <= sys.argv[4]]
    agg = collect(cache, days)
    grp = load_groups()
    pairs = {
        (sym, kind): a
        for (l, sym, kind), a in agg.items()
        if l == ld or (ld == "own" and l == f"bs_{sym}")
    }
    print(f"先行元 {ld}、日数 {len(days)}")
    # 銘柄ごとの流動性(約定/日)と遅れの関係
    xs, ys = [], []
    print(
        "\n### 流動性と遅れ(レバレッジ)\n| 銘柄 | 約定/日 | β60 | β300 | 5割秒 | 9割秒 |\n|---|---|---|---|---|---|"
    )
    for (sym, kind), a in sorted(pairs.items(), key=lambda x: -x[1]["n"]):
        if kind != "JPY":
            continue
        b, t50, t90 = summarize(a["reg"].sum(1))
        print(
            f"| {sym} | {a['n'] / len(a['byday']):.0f} | {b[7]:.2f} | {b[-1]:.2f} | {t50:.0f} | {t90:.0f} |"
        )
        if np.isfinite(t50):
            xs.append(np.log(a["n"] / len(a["byday"])))
            ys.append(t50)
    if len(xs) > 3:
        print(f"\n約定数(対数)と5割秒の相関: {np.corrcoef(xs, ys)[0, 1]:.2f}(銘柄{len(xs)})")
    # グループ別: 群ごとに、含まれる銘柄の応答の平均
    for axis in ("mcap_band", "ecosystem", "meme_theme", "purpose"):
        buckets = {}
        for (sym, kind), a in pairs.items():
            if kind != "JPY" or sym in ("BTC", "ETH"):
                continue
            for v in grp.get(sym, {}).get(axis, []):
                b, t50, t90 = summarize(a["reg"].sum(1))
                buckets.setdefault(v, []).append((sym, b[-1], b[7], t50, t90))
        if buckets:
            print(
                f"\n### 群の軸: {axis}(レバレッジ、BTC・ETH以外)\n| 群 | 銘柄 | β60の平均 | β300の平均 | 5割秒の平均 | 9割秒の平均 |\n|---|---|---|---|---|---|"
            )
            for v, r in sorted(buckets.items()):
                print(
                    f"| {v} | {','.join(x[0] for x in r)} | {np.nanmean([x[2] for x in r]):.2f} | {np.nanmean([x[1] for x in r]):.2f} | {np.nanmean([x[3] for x in r]):.0f} | {np.nanmean([x[4] for x in r]):.0f} |"
                )
    # 時間帯別・荒さ別・前後半別(銘柄をまとめた応答。DOGE・XRP・ADA・SOLのレバレッジの平均)
    pick = [
        k for k in pairs if k[1] == "JPY" and k[0] in ("DOGE", "XRP", "ADA", "SOL", "LINK", "DOT")
    ]
    if pick:
        print("\n### 時間帯・荒さ・前後半(レバレッジのDOGE,XRP,ADA,SOL,LINK,DOTの平均のβ60/β300)")
        for g, lab in enumerate(["0-6時", "6-12時", "12-18時", "18-24時"]):
            bs = [lag_beta(pairs[k]["reg"][:, g, :])[0] for k in pick]
            m = np.nanmean(bs, axis=0)
            print(f"| 時間帯 {lab} | β60 {m[7]:.2f} | β300 {m[-1]:.2f} |")
        # 荒さ: 日ごとの先行元の標準偏差で3分位
        k0 = pick[0]
        sds = {d: pairs[k0]["byday"][d][1] for d in pairs[k0]["byday"]}
        ds = sorted(sds, key=sds.get)
        thirds = [ds[: len(ds) // 3], ds[len(ds) // 3 : 2 * len(ds) // 3], ds[2 * len(ds) // 3 :]]
        for lab, dd in zip(["静かな日", "中", "荒い日"], thirds):
            bs = []
            for k in pick:
                reg = sum(pairs[k]["byday"][d][0] for d in dd if d in pairs[k]["byday"]).sum(1)
                bs.append(lag_beta(reg)[0])
            m = np.nanmean(bs, axis=0)
            print(f"| 荒さ {lab}({len(dd)}日) | β60 {m[7]:.2f} | β300 {m[-1]:.2f} |")
        dl = sorted(pairs[k0]["byday"])
        for lab, dd in (("前半", dl[: len(dl) // 2]), ("後半", dl[len(dl) // 2 :])):
            bs = []
            for k in pick:
                reg = sum(pairs[k]["byday"][d][0] for d in dd if d in pairs[k]["byday"]).sum(1)
                bs.append(lag_beta(reg)[0])
            m = np.nanmean(bs, axis=0)
            print(f"| 期間 {lab}({len(dd)}日) | β60 {m[7]:.2f} | β300 {m[-1]:.2f} |")
