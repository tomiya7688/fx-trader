# ruff: noqa: E501
# 先行遅行の「遅れの幅」と「優位の寿命」の測定: 日ごとに、先行元×追随側の全組で、遅れ別の応答・Hayashi-Yoshida・大きな動きの後の条件付き応答を計算し、日ごとのpickleに保存する
# 使い方: nice -n 10 python slow_xcorr.py npzフォルダ 出力pickle
import os
import pickle  # 自分で書いた出力だけを読む(外部のpickleは読まない)
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import slow_lib as sl  # noqa: E402

LEADERS = ["bs_BTC", "bs_ETH", "mkt", "bp_BTC", "by_BTC", "comp_BTC", "gm_BTC", "gm_ETH"]


# {
#   "責務": {"one_day": "1日分の全組の統計を作る"},
#   "引数": {"path": "日のnpz"},
#   "戻り値": "{(先行元, 銘柄, 種別): {stat, cond, pre, sd, hy}}"
# }
def one_day(path):
    day = sl.Day(path)
    res = {}
    for (sym, kind), (ft, fp, _, _) in day.gmo.items():
        leads = [k for k in LEADERS if k in day.lead] + (
            [f"bs_{sym}"] if f"bs_{sym}" in day.lead else []
        )
        for ld in leads:
            if ld.endswith(f"_{sym}") and ld[:3] == "gm_":
                continue  # 自分自身は除く
            r = sl.response_stats(day.lead[ld], ft, fp, day.t0)
            if r is None:
                continue
            hy = (
                sl.hy_corr(day.lead[ld], ft, fp, day.t0)
                if (ld in ("bs_BTC", "bs_ETH", "mkt") or ld == f"bs_{sym}")
                else None
            )
            res[(ld, sym, kind)] = dict(
                stat=r[0], cond=r[1], pre=r[2], sd=r[3], reg=r[4], hy=hy, n=len(ft)
            )
    return res


if __name__ == "__main__":
    folder, out = sys.argv[1], sys.argv[2]
    cache = pickle.load(open(out, "rb")) if os.path.exists(out) else {}
    for d in sl.list_days(folder):
        if d in cache:
            continue
        cache[d] = one_day(f"{folder}/{d}.npz")
        pickle.dump(cache, open(out + ".tmp", "wb"))
        os.replace(out + ".tmp", out)
        print("ok", d, flush=True)
