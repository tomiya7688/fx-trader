# ruff: noqa: E501
# 遅れの幅と優位の寿命の表を作る: slow_xcorr.pyのpickleから、先行元×追随側の組ごとに、純粋な遅れの応答(先行元自身のその後の動きを調整)・半減/9割到達の秒・Hayashi-Yoshidaの遅れ・時間帯別・荒さ別・前後半を出す
# 使い方: python slow_report_xcorr.py xcorr.pickle [開始日 終了日]  (標準出力にMarkdownの表)
import pickle  # 自分で書いた出力だけを読む(外部のpickleは読まない)
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import slow_lib as sl  # noqa: E402

H = sl.CUM_H


# {
#   "責務": {"lag_beta": "遅れの応答の和reg[h,6]から、遅れhごとの純粋な応答(先行元の直近10秒の動き1bpあたりの、追随側のその後h秒の動き)を返す"},
#   "引数": {"reg": "形(h,6)の和: LL, L*Lf, Lf*Lf, L*F, Lf*F, n"},
#   "戻り値": "(beta[h], t値の概算[h])"
# }
def lag_beta(reg):
    b, t = [], []
    for j in range(len(H)):
        LL, LLf, LfLf, LF, LfF, n = reg[j]
        A = np.array([[LL, LLf], [LLf, LfLf]])
        if n < 50 or abs(np.linalg.det(A)) < 1e-9:
            b.append(np.nan)
            t.append(np.nan)
            continue
        bb = np.linalg.solve(A, [LF, LfF])
        b.append(bb[0])
        t.append(np.nan)
    return np.array(b), np.array(t)


# {
#   "責務": {"reach_time": "遅れの応答の曲線から、最終(300秒)の応答のfracに達する秒を線形補間で返す。最終が正でなければnan"},
#   "戻り値": "秒"
# }
def reach_time(beta, frac):
    if not np.isfinite(beta[-1]) or beta[-1] <= 0.01:
        return np.nan
    tgt = frac * beta[-1]
    hs = np.array(H, float)
    for i in range(len(H)):
        if beta[i] >= tgt:
            if i == 0:
                return hs[0] * tgt / max(beta[0], 1e-9)
            return hs[i - 1] + (hs[i] - hs[i - 1]) * (tgt - beta[i - 1]) / max(
                beta[i] - beta[i - 1], 1e-9
            )
    return float(hs[-1])


# {
#   "責務": {"collect": "日ごとのpickleを、期間で絞って組ごとに足す"},
#   "引数": {"cache": "pickleの中身", "days": "使う日付の一覧"},
#   "戻り値": "{組: {reg, stat, cond, hy, n, regday}}。regdayは日ごとのreg(荒さ別・前後半用)"
# }
def collect(cache, days):
    agg = {}
    for d in days:
        for k, v in cache.get(d, {}).items():
            a = agg.setdefault(k, dict(reg=0, stat=0, cond=0, pre=0, hy=None, n=0, byday={}))
            a["reg"] = a["reg"] + v["reg"]
            a["stat"] = a["stat"] + v["stat"]
            a["cond"] = a["cond"] + v["cond"]
            a["pre"] = a["pre"] + v["pre"]
            a["n"] += v["n"]
            a["byday"][d] = (v["reg"], v["sd"])
            if v["hy"] is not None:
                h = np.array(v["hy"][0]) / np.sqrt(v["hy"][1] * v["hy"][2])
                a["hy"] = h if a["hy"] is None else a["hy"] + h
    return agg


if __name__ == "__main__":
    cache = pickle.load(open(sys.argv[1], "rb"))
    days = sorted(cache)
    if len(sys.argv) > 3:
        days = [d for d in days if sys.argv[2] <= d <= sys.argv[3]]
    agg = collect(cache, days)
    print(f"日数 {len(days)} ({days[0]}〜{days[-1]})")
    for ld in ("bs_BTC", "bs_ETH", "mkt", "own", "bp_BTC", "by_BTC", "comp_BTC", "gm_BTC"):
        rows = []
        for (l, sym, kind), a in sorted(agg.items()):
            if (l == ld) or (ld == "own" and l == f"bs_{sym}"):
                b, _ = lag_beta(a["reg"].sum(1))
                # 同時の応答(直近10秒に追随側が既に動いた割合)
                s = a["stat"].sum(1)
                b0 = s[0, 0] / s[0, 1]
                cond = a["cond"].sum(1)
                cum = cond[:, 0] / np.maximum(cond[:, 1], 1)
                nb = int(cond[0, 1])
                hy = a["hy"] / len(a["byday"]) if a["hy"] is not None else None
                hypk = None
                if hy is not None:  # HYの相関が、同時(遅れ0)の半分を下回る最初の遅れ(秒)
                    below = [lg for lg, v in zip(sl.HY_LAGS, hy) if v < 0.5 * hy[0]]
                    hypk = below[0] if below else ">300"
                rows.append(
                    (
                        sym,
                        kind,
                        a["n"] / len(a["byday"]),
                        b0,
                        b,
                        reach_time(b, 0.5),
                        reach_time(b, 0.9),
                        nb,
                        cum,
                        hypk,
                    )
                )
        if not rows:
            continue
        print(f"\n### 先行元 {ld}\n")
        print(
            "| 追随 | 種別 | 約定/日 | 同時β | "
            + " | ".join(f"β{h}" for h in H)
            + " | 5割秒 | 9割秒 | 大きな動き数 | 条件付き300秒(bp) | HY半減(秒) |"
        )
        print("|" + "---|" * (9 + len(H)))
        for r in rows:
            print(
                f"| {r[0]} | {r[1]} | {r[2]:.0f} | {r[3]:.2f} | "
                + " | ".join(f"{x:.2f}" for x in r[4])
                + f" | {r[5]:.0f} | {r[6]:.0f} | {r[7]} | {r[8][-1]:.1f} | {r[9]} |"
            )
