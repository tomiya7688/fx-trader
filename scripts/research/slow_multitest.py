# ruff: noqa: E501
# 多重検定: 走査した全構成(構成×追随側の集合)の日損益に、DSR・HACのt・BH/BYのFDRを当てる。開発期間で選んだ構成が、別の期間でも残るかも数える
# 使い方: python slow_multitest.py scan.pickle 開発の開始 開発の終了 検証の開始 検証の終了 [検証2の開始 検証2の終了]
import pickle  # 自分で書いた出力だけを読む(外部のpickleは読まない)
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "src"))
import slow_eval as ev  # noqa: E402
from fx_trader.analysis.inference_overfit import (
    benjamini_hochberg,
    benjamini_yekutieli,
    dsr,
    hac_tstat,
)  # noqa: E402


# {
#   "責務": {"all_daily": "全構成×追随側の集合の、期間の日損益(取引の無い日は0)を作る"},
#   "戻り値": "(キーの一覧, 日損益の行列[構成,日], 日数)"
# }
def all_daily(cache, d0, d1, slip=0.0):
    dates = [d for d in sorted(cache) if d0 <= d <= d1]
    days = ev.trading_days(cache, dates)
    cfgs = sorted({k[:5] for d in dates for k in cache[d]})
    keys, rows = [], []
    for cfg in cfgs:
        for sn, fs in ev.SETS.items():
            m = ev.metrics(ev.stream(cache, dates, cfg, fs, slip=slip), days)
            keys.append((cfg, sn))
            rows.append(m.get("daily", np.zeros(len(days))))
    return keys, np.array(rows), len(days)


if __name__ == "__main__":
    cache = pickle.load(open(sys.argv[1], "rb"))
    kd, Xd, nd = all_daily(cache, sys.argv[2], sys.argv[3])
    sr = np.array([x.mean() / x.std(ddof=1) if x.std() > 0 else 0.0 for x in Xd])
    ntr = len(sr)
    var_sr = float(np.var(sr))
    best = int(np.argmax(sr))
    x = Xd[best]
    z = (x - x.mean()) / x.std()
    sk, ku = float((z**3).mean()), float((z**4).mean())
    print(
        f"開発 {nd}日 試行{ntr}構成: 最良 {kd[best]} 日SR {sr[best]:.2f} (試行間の分散 {var_sr:.3f})"
    )
    print(f"  DSR(試行{ntr}) = {dsr(sr[best], ntr, var_sr, nd, sk, ku):.3f}")
    pvals = np.array([hac_tstat(r)["p_one_sided"] if r.std() > 0 else 1.0 for r in Xd])
    print(
        f"  開発のHAC片側p<0.05: {(pvals < 0.05).sum()}件、BH棄却 {int(benjamini_hochberg(pvals)['reject'].sum())}件、BY棄却 {int(benjamini_yekutieli(pvals)['reject'].sum())}件"
    )
    periods = [("検証", (sys.argv[4], sys.argv[5]))]
    if len(sys.argv) > 7:
        periods.append(("検証2", (sys.argv[6], sys.argv[7])))
    for lab, (a, b) in periods:
        kv, Xv, nv = all_daily(cache, a, b)
        assert kv == kd
        srv = np.array([x.mean() / x.std(ddof=1) if x.std() > 0 else 0.0 for x in Xv])
        pv = np.array([hac_tstat(r)["p_one_sided"] if r.std() > 0 else 1.0 for r in Xv])
        print(
            f"{lab} {a}〜{b} {nv}日: 開発の最良の日SR {srv[best]:.2f} (日勝率 {(Xv[best] > 0).mean() * 100:.0f}%)、全{ntr}構成の日SR>0は{(srv > 0).sum()}件、HAC片側p<0.05は{(pv < 0.05).sum()}件、BH棄却{int(benjamini_hochberg(pv)['reject'].sum())}件、BY棄却{int(benjamini_yekutieli(pv)['reject'].sum())}件"
        )
        top = np.argsort(-sr)[:20]
        print(
            f"  開発の上位20構成の{lab}での日SRの平均 {srv[top].mean():.2f}、正の数 {(srv[top] > 0).sum()}/20、開発の日SRとの順位相関 {np.corrcoef(np.argsort(np.argsort(sr)), np.argsort(np.argsort(srv)))[0, 1]:.2f}"
        )
