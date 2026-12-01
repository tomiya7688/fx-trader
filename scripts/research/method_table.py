# 保存した予測(mr_*.npz)から、手法ごとの指標をMarkdownの表にする(設計書に貼る用)
# 使い方: MR_OUT=研究フォルダ/ python method_table.py cr 12 特徴の組 [手法,手法...]
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import method_review as M  # noqa: E402


# {
#   "責務": {"main": "指定の手法の指標をMarkdownの表で出す"},
#   "引数": {},
#   "戻り値": {"value": "なし"}
# }
def main():
    kind, h, tag = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    only = sys.argv[4].split(",") if len(sys.argv) > 4 else None
    z = np.load(f"{M.OUT}mr_{kind}_{h}_{tag}.npz")
    cost = M.COST[kind]
    print(
        f"| 手法 | AUC | 正解率 | 上位10%の正解率 | 上位10%の費用後bp | 上位5%の正解率 | 上位5%の費用後bp | 較正の傾き | ECE | 日勝率(上位10%) | 日シャープ |"
    )
    print("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for k in z.files:
        if not k.startswith("s_") or (only and k[2:] not in only):
            continue
        m = k[2:]
        prob = M.METHODS[m][1] if m in M.METHODS else False
        r = M.evaluate(z[k], z["Y"], z["T"], cost, prob, z["Y0"])
        d = r["d0.1"]
        cal = f"{r['slope']:.2f} | {r['ece']:.4f}" if prob else "- | -"
        print(
            f"| {m} | {r['auc']:.4f} | {r['acc']:.4f} | {r[0.1]['acc']:.3f} | {r[0.1]['net']:+.1f} | {r[0.05]['acc']:.3f} | {r[0.05]['net']:+.1f} | {cal} | {d['win'] * 100:.0f}% | {d['sharpe']:+.2f} |"
        )


if __name__ == "__main__":
    main()
