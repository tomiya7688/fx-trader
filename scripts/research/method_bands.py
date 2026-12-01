# 自信帯の分析と選別: 自信の帯ごとの正解率・費用後、最上位の帯を除く効果、高ボラだけ建てる選別、較正の傾き
# 使い方: MR_OUT=研究フォルダ/ python method_bands.py cr 12 手法,手法 [特徴の組]
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import method_review as M  # noqa: E402

from fx_trader.predict.selection import trailing_share_mask  # noqa: E402


# {
#   "責務": {"band_table": "自信の分位の帯ごとに、正解率と費用後の平均を表にする"},
#   "引数": {"conf": "自信", "g": "向きを揃えた損益(bp、費用前)", "cost": "費用", "edges": "分位の境目"},
#   "戻り値": {"rows": "(帯の名前, 件数, 正解率, 費用後)"}
# }
def band_table(conf, g, cost, edges=(0.0, 0.5, 0.8, 0.9, 0.95, 0.98, 1.0)):
    q = np.quantile(conf, edges)
    rows = []
    for k in range(len(edges) - 1):
        m = (conf >= q[k]) & (conf <= q[k + 1] if k == len(edges) - 2 else conf < q[k + 1])
        rows.append(
            (
                f"{int(edges[k] * 100)}-{int(edges[k + 1] * 100)}%",
                int(m.sum()),
                float((g[m] > 0).mean()),
                float(g[m].mean() - cost),
            )
        )
    return rows


# {
#   "責務": {"select": "帯の除外と高ボラ選別の組み合わせで、取引の損益と日の勝率を測る"},
#   "引数": {"s": "スコア", "Y": "先のリターン", "T": "時刻", "sg": "1本の変動", "cost": "費用", "top": "建てる上位の割合", "cap": "除く最上位の割合(0なら除かない)", "vol_q": "高ボラの下限の分位(0なら使わない)"},
#   "戻り値": {"line": "表示"}
# }
def select(s, Y, T, sg, cost, top, cap, vol_q):
    ok = np.isfinite(s)
    p, y, t, v = s[ok], Y[ok], T[ok], sg[ok]
    conf = np.abs(p)
    g = np.sign(p) * y * 1e4
    # 閾値は、直前30日の分布だけから決める(未来を使わない)。最上位の帯は、直前の分布の上位capの外側だけ残す
    m = trailing_share_mask(conf, t, top)
    if cap > 0:
        m &= ~trailing_share_mask(conf, t, cap)
    if vol_q > 0:
        m &= trailing_share_mask(v, t, 1 - vol_q)
    if m.sum() < 50:
        return "件数不足"
    net = g[m] - cost
    mean, se, _, _ = M.B.day_boot(net, t[m], nb=300)
    nd, wr, sh, worst, _ = M.daily_stats(net, t[m])
    return f"件数{int(m.sum())} 正解{(g[m] > 0).mean():.3f} 費用後{mean:+.2f}bp(t{mean / se:+.1f}) 日{nd}日 勝{wr * 100:.0f}% Sh{sh:+.2f}"


def main():
    kind, h = sys.argv[1], int(sys.argv[2])
    methods = sys.argv[3].split(",")
    tag = sys.argv[4] if len(sys.argv) > 4 else "base"
    cost = M.COST[kind]
    M.prepare(kind, h, "base")
    sg = M.LAST_SG[0]
    z = np.load(f"{M.OUT}mr_{kind}_{h}_{tag}.npz")
    for m in methods:
        s = z[f"s_{m}"]
        ok = np.isfinite(s)
        conf = np.abs(s[ok])
        g = np.sign(s[ok]) * z["Y"][ok] * 1e4
        print(f"== {kind}{h * 5}m {m} 自信帯(費用{cost}bp)")
        for name, n, acc, net in band_table(conf, g, cost):
            print(f"   帯{name:8s} 件数{n:6d} 正解{acc:.3f} 費用後{net:+6.2f}bp")
        for top, cap, vq in (
            (0.1, 0, 0),
            (0.1, 0.02, 0),
            (0.1, 0.05, 0),
            (0.2, 0.05, 0),
            (0.1, 0, 0.5),
            (0.1, 0, 0.75),
            (0.2, 0.02, 0.5),
            (0.2, 0.02, 0.75),
            (0.5, 0.02, 0.75),
        ):
            print(
                f"   上位{top:.0%} 最上位{cap:.0%}除外 高ボラ下限{vq:.0%}: {select(s, z['Y'], z['T'], sg, cost, top, cap, vq)}"
            )


if __name__ == "__main__":
    main()
