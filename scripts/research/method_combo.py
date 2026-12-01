# 複数時間幅の合意: 短い先(h12=60分)と長い先(h48=240分)のスコアの向きが一致する時だけ、小さい方の自信で建てる
# 使い方: MR_OUT=研究フォルダ/ python method_combo.py cr 手法 [特徴の組]
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import method_review as M  # noqa: E402


# {
#   "責務": {"merge": "2つの先の幅のスコアを(銘柄,時刻)で突き合わせ、合意のスコアを作る"},
#   "引数": {"kind": "cr/fx", "method": "手法名", "tag": "特徴の組", "short": "短い先の幅", "long": "長い先の幅"},
#   "戻り値": {"out": "Y,T,S,Y0と、短い・長い・合意のスコア"}
# }
def merge(kind, method, tag, short=12, long=48):
    a = np.load(f"{M.OUT}mr_{kind}_{short}_{tag}.npz")
    b = np.load(f"{M.OUT}mr_{kind}_{long}_{tag}.npz")
    key_a = a["S"].astype(str) + "|" + a["T"].astype(str)
    key_b = b["S"].astype(str) + "|" + b["T"].astype(str)
    pos = {k: i for i, k in enumerate(key_b)}
    idx = np.array([pos.get(k, -1) for k in key_a])
    ok = idx >= 0
    sa = a[f"s_{method}"][ok]
    sb = b[f"s_{method}"][idx[ok]]
    za = sa / (np.nanstd(sa) + 1e-12)
    zb = sb / (np.nanstd(sb) + 1e-12)
    agree = np.sign(za) == np.sign(zb)
    both = np.where(agree, np.sign(za) * np.minimum(np.abs(za), np.abs(zb)), 0.0)
    both[~(np.isfinite(za) & np.isfinite(zb))] = np.nan
    return {
        "Y": a["Y"][ok],
        "T": a["T"][ok],
        "S": a["S"][ok],
        "Y0": a["Y0"][ok],
        "short": sa,
        "long": sb,
        "agree": both,
    }


# {
#   "責務": {"main": "短い・長い・合意の評価を並べて表示する"},
#   "引数": {},
#   "戻り値": {"value": "なし"}
# }
def main():
    kind, method = sys.argv[1], sys.argv[2]
    tag = sys.argv[3] if len(sys.argv) > 3 else "base"
    d = merge(kind, method, tag)
    cost = M.COST[kind]
    for name in ("short", "long", "agree"):
        print(
            M.fmt(
                f"{method}:{name}", M.evaluate(d[name], d["Y"], d["T"], cost, False, d["Y0"]), False
            )
        )


if __name__ == "__main__":
    main()
