# ruff: noqa: E501
# {
#   "責務": {"errors": "誤りの分析。自信が高いのに外れた取引(確信ミス)の特徴、連敗の長さの分布、損失が集中する日と時間"},
#   "補足": ["自信の列が無い時は、費用後の損失が最も大きい5%を確信ミスの代わりにします"]
# }
from collections import Counter

import numpy as np

from fx_trader.analysis.core import day_index, group_sum, jst_parts
from fx_trader.analysis.scenes import scene_keys


# {
#   "責務": {"confident_misses": "自信が上位(top_frac)で外れた取引を取り出し、場面ごとに全体の取引の構成比との差(lift)を返す"},
#   "処理": ["外れ=費用前損益<0(無ければ費用後<0)", "自信の上位 top_frac の中の外れを集める", "各場面ラベルの、確信ミスの中の割合÷全体の割合をliftとする"],
#   "引数": {"tr": "Trades", "top_frac": "自信の上位割合", "min_count": "liftを出す最小件数"},
#   "戻り値": {"result": "n_trades, n_confident, n_misses, miss_rate, base_miss_rate, mode(conf/loss)、lifts(上位の場面の配列)"}
# }
def confident_misses(tr, top_frac: float = 0.1, min_count: int = 5) -> dict:
    n = len(tr)
    wrong = (tr.gross < 0) if np.isfinite(tr.gross).any() else (tr.net < 0)
    if np.isfinite(tr.conf).any():
        thr = np.nanquantile(tr.conf, 1 - top_frac)
        sel = np.isfinite(tr.conf) & (tr.conf >= thr)
        mode = "conf"
    else:
        thr = np.quantile(tr.net, top_frac / 2)  # 自信が無い時は大損で代用
        sel = tr.net <= thr
        wrong = sel
        mode = "loss"
    miss = sel & wrong
    out = {"mode": mode, "n_trades": n, "n_selected": int(sel.sum()), "n_misses": int(miss.sum()),
           "miss_rate": float(miss.sum() / max(sel.sum(), 1)), "base_miss_rate": float(wrong.mean()), "lifts": []}  # fmt: skip
    if miss.sum() < min_count:
        return out
    for fam, keys in scene_keys(tr).items():
        for lab in sorted({k for k in keys if k != ""}):
            m = keys == lab
            c = int((miss & m).sum())
            if c < min_count:
                continue
            share_miss = c / miss.sum()
            share_all = m.sum() / n
            out["lifts"].append({"family": fam, "label": lab, "count": c, "share_in_misses": float(share_miss),
                                 "share_in_all": float(share_all), "lift": float(share_miss / share_all)})  # fmt: skip
    out["lifts"].sort(key=lambda r: -r["lift"])
    out["lifts"] = out["lifts"][:8]
    return out


# {
#   "責務": {"loss_streaks": "時刻順に並べた取引の連敗(費用後<0)の長さの分布と、独立を仮定した場合の最大の目安を返す"},
#   "引数": {"ts_ms": "時刻", "net": "費用後損益"},
#   "戻り値": {"result": "loss_rate、streak_count(長さ→回数)、max_streak、mean_streak、expected_max_iid"}
# }
def loss_streaks(ts_ms, net) -> dict:
    order = np.argsort(np.asarray(ts_ms), kind="stable")
    lose = (np.asarray(net, dtype=float)[order] < 0).astype(int)
    n = len(lose)
    runs, cur = [], 0
    for v in lose:
        if v:
            cur += 1
        elif cur:
            runs.append(cur)
            cur = 0
    if cur:
        runs.append(cur)
    q = float(lose.mean()) if n else float("nan")
    exp_max = float(np.log(max(n * (1 - q), 1)) / np.log(1 / q)) if 0 < q < 1 else float("nan")
    return {"loss_rate": q, "streak_count": {int(k): int(v) for k, v in sorted(Counter(runs).items())},
            "max_streak": int(max(runs)) if runs else 0, "mean_streak": float(np.mean(runs)) if runs else 0.0,
            "expected_max_iid": exp_max}  # fmt: skip


# {
#   "責務": {"loss_concentration": "損失が集中する日と時間帯を返す。全損失のうち、最悪の5%の日・最悪の10日が占める割合と、日本時間の時間帯別の損失の割合"},
#   "引数": {"tr": "Trades"},
#   "戻り値": {"result": "total_loss、top5pct_days_share、worst10_days_share、worst_days(日番号と損益)、hours(時間→損失割合と取引割合)"}
# }
def loss_concentration(tr) -> dict:
    days = day_index(tr.ts_ms)
    keys, sums, _ = group_sum(tr.net, days)
    neg = np.sort(sums[sums < 0])
    total = float(neg.sum())
    out = {"total_loss": total, "loss_days": int(len(neg)), "days": int(len(keys))}
    if len(neg) == 0:
        out.update(
            top5pct_days_share=float("nan"),
            worst10_days_share=float("nan"),
            worst_days=[],
            hours=[],
        )
        return out
    k5 = max(1, int(np.ceil(0.05 * len(keys))))
    out["top5pct_days_share"] = float(neg[:k5].sum() / total)
    out["worst10_days_share"] = float(neg[:10].sum() / total)
    order = np.argsort(sums)[:5]
    out["worst_days"] = [{"day": int(keys[i]), "pnl": float(sums[i])} for i in order]
    hours = []
    if tr.time_resolved:
        h = jst_parts(tr.ts_ms)["hour"]
        loss_by_h = np.array([tr.net[(h == k) & (tr.net < 0)].sum() for k in range(24)])
        cnt = np.array([(h == k).sum() for k in range(24)])
        tl = loss_by_h.sum()
        for k in range(24):
            if cnt[k]:
                hours.append(
                    {
                        "hour": k,
                        "loss_share": float(loss_by_h[k] / tl) if tl else float("nan"),
                        "trade_share": float(cnt[k] / len(h)),
                    }
                )
    out["hours"] = hours
    return out
