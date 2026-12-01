# ruff: noqa: E501
# {
#   "責務": {"commodity_extra": "新しい改善案P80〜P83の測定: (P80)収れんを金の取引時間帯別に、(P81)金を使わないPAXG-XAUTの割安割高の収れん(週末も可)、(P82)金の1分収益率とトークンの差で次の1分を当てる、(P83)週末の前半のトークンの動きが後半に続くか"},
#   "補足": ["費用は往復bp(6と12)、入りは合図の1分後", "使い方: python3 -I commodity_extra.py 出力JSON"]
# }
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import commodity_leadlag as LL  # noqa: E402
import commodity_lib as L  # noqa: E402

from fx_trader.analysis import token_basis as tb  # noqa: E402

if __name__ == "__main__":
    out = {}
    gold = L.gold_spot_1m()
    px = L.binance_1m("spot", "PAXGUSDT")
    xt = L.binance_1m("spot", "XAUTUSDT")
    dv, m, dd, gg, tt = LL.deviation(gold[0], gold[1], *px)
    # P80: 時間帯別(UTC)の収れん(閾値12bp・保有15分・費用6と12・遅れ1)
    for cost in (6.0, 12.0):
        a = LL.revert_trades(m, dd, gg, tt, 12, 15, cost, 1)
        hr = (a[:, 0].astype(np.int64) // 60) % 24
        for name, lo, hi in (
            ("asia_0-7", 0, 7),
            ("europe_7-13", 7, 13),
            ("us_13-21", 13, 21),
            ("late_21-24", 21, 24),
        ):
            s = (hr >= lo) & (hr < hi)
            out[f"P80_{name}_c{int(cost)}"] = (
                LL.summarize(a[s, 0], a[s, 1], a[s, 2], a[s, 3], 8)
                if s.sum() >= 5
                else {"n": int(s.sum())}
            )
    # P81: PAXG/XAUT-1(金を使わない。24時間365日)
    mm, (p, x) = L.align(px, xt)
    dev = (p / x - 1) * 1e4
    rel = np.full(len(dev), np.nan)
    for i in range(0, len(dev), 5):
        j = np.searchsorted(mm, mm[i] - 1440)
        if i - j >= 60:
            rel[i : i + 5] = dev[i : i + 5] - np.median(dev[j:i])
    ok = np.isfinite(rel)
    out["P81_dev_pax_xaut"] = {
        "n": int(len(mm)),
        "q": [round(float(v), 2) for v in np.percentile(rel[ok], [1, 5, 25, 50, 75, 95, 99])],
        "half_life_5m_min": float(
            tb.half_life(tb.dense(mm, rel, int(mm[0]), int(mm[-1]))[::5])[1] * 5
        ),
    }
    wk = (mm // 1440 + 3) % 7 >= 5  # 土日(UTC)
    for cost in (6.0, 12.0):
        for thr in (3, 5, 8):
            a = LL.revert_trades(mm, rel, p, x, thr, 15, cost, 1)
            if len(a) >= 5:
                out[f"P81_thr{thr}_c{int(cost)}"] = LL.summarize(
                    a[:, 0], a[:, 1], a[:, 2], a[:, 3], 6
                )
                w = (a[:, 0].astype(np.int64) // 1440 + 3) % 7 >= 5
                out[f"P81_thr{thr}_c{int(cost)}"]["weekend_share"] = float(w.mean())
                out[f"P81_thr{thr}_c{int(cost)}"]["weekend_mean_bp"] = (
                    float(a[w, 1].mean()) if w.any() else None
                )
                out[f"P81_thr{thr}_c{int(cost)}"]["weekday_mean_bp"] = (
                    float(a[~w, 1].mean()) if (~w).any() else None
                )
    # P82: 金の直近1分収益率とトークンの差 -> トークンの次の1分
    lo, hi = int(gold[0][0]), int(gold[0][-1])
    G = tb.dense(gold[0], np.log(gold[1]), lo, hi)
    T = tb.dense(px[0], np.log(px[1]), lo, hi)
    rg = np.diff(G)
    rt = np.diff(T)
    sig = (rg - rt)[:-1] * 1e4  # 時刻tまでの、金の動きのうちトークンが未追随の量(bp)
    nxt = rt[1:] * 1e4
    okm = np.isfinite(sig) & np.isfinite(nxt)
    minute = np.arange(lo + 2, hi + 1)[: len(sig)]
    for thr in (1, 2, 4, 8):
        s = okm & (np.abs(sig) >= thr)
        pnl = np.sign(sig[s]) * nxt[s]
        mins = minute[s]
        n = len(pnl)
        out[f"P82_thr{thr}"] = {
            "n": int(n),
            "gross_mean_bp": float(pnl.mean()),
            "acc": float((pnl > 0).mean()),
            "last365_gross_bp": float(pnl[mins > mins[-1] - 365 * 1440].mean()),
            "net_c6_mean": float(pnl.mean() - 6),
        }
    # P83: 週末の前半(金曜の金の閉じ→土曜12時UTC)のトークンの動きが、後半(土曜12時→再開)に続くか
    ev = tb.gap_events(gold[0], 2400)
    xs, ys = [], []
    for c, o, _ in ev:
        mid = c + (o - c) // 2
        a = tb.last_at(px[0], px[1], [c, mid, o - 1], 120)
        if np.all(np.isfinite(a)):
            xs.append(np.log(a[1] / a[0]) * 1e4)
            ys.append(np.log(a[2] / a[1]) * 1e4)
    xs, ys = np.array(xs), np.array(ys)
    out["P83_weekend_momentum_PAXG"] = {
        "n": int(len(xs)),
        "corr": float(np.corrcoef(xs, ys)[0, 1]),
        "sign_agree": float(np.mean(np.sign(xs) == np.sign(ys))),
        "gross_mean_bp": float(np.mean(np.sign(xs) * ys)),
    }
    Path(sys.argv[1]).write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float))
