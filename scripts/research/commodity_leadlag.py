# ruff: noqa: E501
# {
#   "責務": {"commodity_leadlag": "連動トークン(PAXG等)と金の現物の、分足の遅れ別相互相関(時間帯別・期間別)と、乖離の分布・半減期・費用後の収れん取引を測り、JSONで出す"},
#   "補足": ["使い方: python3 -I commodity_leadlag.py 出力JSON", "金は HistData XAUUSD(取引時間中のみ)。トークンは24時間365日。取引時間外の先行遅行は、金が無いので『再開時のギャップ』(commodity_gap.py)で測る", "収れん取引は、乖離=トークン/金-1 から過去24時間の中央値を引いた値(未来を使わない)が閾値を超えたら、トークンを金へ寄る向きに建て(金は反対売買で中立化)、h分後に手仕舞い。費用は片道のトークン手数料+金のスプレッド"]
# }
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import commodity_lib as L  # noqa: E402

from fx_trader.analysis import token_basis as tb  # noqa: E402


# {
#   "責務": {"summarize": "取引ごとの費用後bp(時刻つき)を、日(日本時間7時境)の損益に直して主な指標を並べる"},
#   "引数": {"tmin": "取引のUTC分", "net": "費用後bp", "correct": "方向の正解(0/1)", "conf": "自信(大きいほど強い)", "n_trials": "試した数(Bonferroni用)"},
#   "戻り値": {"d": "n、1回の平均・正解率、日勝率と下限、日シャープ、最悪の日、前半・後半・直近の窓、補正後のp"}
# }
def summarize(tmin, net, correct, conf, n_trials=1):
    tmin, net = np.asarray(tmin, np.int64), np.asarray(net, float)
    if len(net) < 5:
        return {"n": int(len(net))}
    day = (tmin + 120) // 1440  # 日本時間7:00境(UTC 22:00が境)
    ud, inv = np.unique(day, return_inverse=True)
    dp = np.bincount(inv, net)
    nd = len(ud)
    win = int((dp > 0).sum())
    sd = dp.std(ddof=1) if nd > 2 else np.nan
    t = dp.mean() / (sd / np.sqrt(nd)) if sd and sd > 0 else 0.0
    from math import erf, sqrt

    p = 1 - erf(abs(t) / sqrt(2))
    half = nd // 2
    last = ud[-1]

    def win_stats(sel):
        x = dp[sel]
        return {
            "days": int(len(x)),
            "mean_bp_day": float(x.mean()) if len(x) else None,
            "winrate": float((x > 0).mean()) if len(x) else None,
        }

    out = {
        "n": int(len(net)),
        "mean_bp": float(net.mean()),
        "acc": float(np.mean(correct)) if correct is not None else None,
        "days": nd,
        "winrate": win / nd,
        "win_low": float(tb.wilson_low(win, nd)),
        "sharpe_day": float(dp.mean() / sd) if sd and sd > 0 else None,
        "worst_day": float(dp.min()),
        "mean_bp_day": float(dp.mean()),
        "p_adj": float(min(1.0, p * n_trials)),
        "first": win_stats(np.arange(nd) < half),
        "second": win_stats(np.arange(nd) >= half),
        "last365": win_stats(ud > last - 365),
        "last180": win_stats(ud > last - 180),
        "last90": win_stats(ud > last - 90),
    }
    if conf is not None and correct is not None:
        o = np.argsort(-np.asarray(conf, float))
        c = np.asarray(correct, float)[o]
        out["acc_by_cov"] = {
            str(cv): float(c[: max(1, int(len(c) * cv))].mean()) for cv in (0.5, 0.2, 0.1, 0.05)
        }
    return out


# {
#   "責務": {"leadlag": "トークンと金の分足収益率の、遅れ別相関を、時間帯・期間別に出す"},
#   "引数": {"mg": "金の分", "g": "金の価格", "mt": "トークンの分", "t": "トークンの価格", "step": "収益率の幅(分)"},
#   "戻り値": {"res": "窓ごとの {遅れ:相関} と 先行の指標 lead=Σ(金→トークン) − Σ(トークン→金)"}
# }
def leadlag(mg, g, mt, t, step=1):
    lo, hi = int(max(mg[0], mt[0])), int(min(mg[-1], mt[-1]))
    G = tb.dense(mg, np.log(g), lo, hi)
    T = tb.dense(mt, np.log(t), lo, hi)
    rg = G[step:] - G[:-step]
    rt = T[step:] - T[:-step]
    # 取引時間中のみ(金がある分)。金の収益率が有限な所を使う
    minute = np.arange(lo + step, hi + 1)
    hour = (minute // 60) % 24
    ok = np.isfinite(rg) & np.isfinite(rt)
    rg2 = np.where(ok, rg, np.nan)
    rt2 = np.where(ok, rt, np.nan)
    # 先行遅行は『金の動いた分』だけでなく、遅れた分も要るので、重ならない格子に間引く
    lags = [-3, -2, -1, 0, 1, 2, 3]
    wins = {"all": np.ones(len(minute), bool)}
    for name, lo_h, hi_h in (
        ("asia_0-7UTC", 0, 7),
        ("europe_7-13UTC", 7, 13),
        ("us_13-21UTC", 13, 21),
        ("late_21-24UTC", 21, 24),
    ):
        wins[name] = (hour >= lo_h) & (hour < hi_h)
    n = len(minute)
    wins["first_half"] = np.arange(n) < n // 2
    wins["second_half"] = np.arange(n) >= n // 2
    wins["last365d"] = minute > minute[-1] - 365 * 1440
    wins["last90d"] = minute > minute[-1] - 90 * 1440
    res = {}
    for name, sel in wins.items():
        a = np.where(sel, rg2, np.nan)
        b = np.where(sel, rt2, np.nan)
        c, nn = tb.lagged_corr(a, b, lags)
        # k>0: 金が先(金の時刻tとトークンのt+k)。k<0: トークンが先
        d = {str(k): (None if np.isnan(v) else round(float(v), 4)) for k, v in zip(lags, c)}
        pos = np.nansum([c[lags.index(k)] for k in (1, 2, 3)])
        neg = np.nansum([c[lags.index(k)] for k in (-1, -2, -3)])
        d["gold_leads_minus_token_leads"] = round(float(pos - neg), 4)
        d["n0"] = int(nn[lags.index(0)])
        res[name] = d
    return res


# {
#   "責務": {"deviation": "乖離(トークン/金-1)の分布と、過去24時間の中央値を引いた後の半減期"},
#   "引数": {"mg": "金の分", "g": "金", "mt": "トークンの分", "t": "トークン"},
#   "戻り値": {"res": "分布の分位(bp)、中央値の推移、半減期(分)"}
# }
def deviation(mg, g, mt, t):
    m, (gg, tt) = L.align((mg, g), (mt, t))
    dev = (tt / gg - 1) * 1e4
    # 過去24時間の中央値(未来を使わない)を、5分おきに更新して引く
    dd = np.full(len(dev), np.nan)
    for i in range(0, len(dev), 5):
        j = np.searchsorted(m, m[i] - 1440)
        if i - j >= 60:
            dd[i : i + 5] = dev[i : i + 5] - np.median(dev[j:i])
    full = tb.dense(m, dd, int(m[0]), int(m[-1]))
    ok = np.isfinite(dd)
    q = np.percentile(dd[ok], [1, 5, 25, 50, 75, 95, 99])
    phi1, hl1 = tb.half_life(full)
    sub5 = full[::5]
    phi5, hl5 = tb.half_life(sub5)
    return (
        {
            "n": int(len(m)),
            "raw_median_bp": float(np.median(dev)),
            "dev_q_bp": [round(float(x), 2) for x in q],
            "dev_std_bp": float(dd[ok].std()),
            "phi_1m": phi1,
            "half_life_min_1m": hl1,
            "phi_5m": phi5,
            "half_life_min_5m": hl5 * 5,
        },
        m,
        dd,
        gg,
        tt,
    )


# {
#   "責務": {"revert_trades": "乖離が閾値を超えたら寄る向きに建てる収れん取引(重ならない)の、費用後bpと方向の正解を出す"},
#   "引数": {"m": "分", "dd": "乖離(中央値引き後、bp)", "gg": "金", "tt": "トークン", "thr": "閾値(bp)", "hold": "保有(分)", "cost": "往復の費用(bp)", "delay": "合図から入りまでの遅れ(分)"},
#   "戻り値": {"trades": "(入りの分, 費用後bp, 正解, |乖離|)の配列"}
# }
def revert_trades(m, dd, gg, tt, thr, hold, cost, delay=0):
    idx = np.where(np.abs(np.nan_to_num(dd)) >= thr)[0]
    out, nxt = [], -1
    for i in idx:
        if i < nxt:
            continue
        e = i + delay
        # 入り・出ともに、連続した分の足があること(欠けは捨てる)
        j = np.searchsorted(m, m[e] + hold) if e < len(m) else len(m)
        if e >= len(m) or j >= len(m) or m[j] != m[e] + hold or m[e] - m[i] != delay:
            continue
        dev_in = (tt[e] / gg[e] - 1) * 1e4
        dev_out = (tt[j] / gg[j] - 1) * 1e4
        gross = -np.sign(dd[i]) * (dev_out - dev_in)  # 乖離が縮めば+
        out.append((m[e], gross - cost, float(gross > 0), abs(dd[i])))
        nxt = j + 1
    return np.array(out) if out else np.zeros((0, 4))


# {
#   "責務": {"walk_forward": "四半期ごとに、直前180日の費用後損益が最大の(閾値,保有)を選び直して次の四半期を測る(未来を使わない)"},
#   "引数": {"tr": "候補名→取引配列の辞書", "mmin": "全体の最小の分", "mmax": "最大の分"},
#   "戻り値": {"rows": "選ばれた取引(入りの分, 損益, 正解, 自信)"}
# }
def walk_forward(tr, mmin, mmax):
    q = 91 * 1440
    rows = []
    start = mmin + 180 * 1440
    while start < mmax:
        best, bs = None, -1e18
        for k, a in tr.items():
            if len(a) == 0:
                continue
            s = a[(a[:, 0] >= start - 180 * 1440) & (a[:, 0] < start)]
            sc = s[:, 1].sum() if len(s) >= 20 else -1e17
            if sc > bs:
                best, bs = k, sc
        if best is not None and bs > -1e17:
            a = tr[best]
            rows.append(a[(a[:, 0] >= start) & (a[:, 0] < start + q)])
        start += q
    return np.vstack(rows) if rows else np.zeros((0, 4))


if __name__ == "__main__":
    out = {}
    gold = L.gold_spot_1m()
    pairs = {
        "PAXGUSDT": L.binance_1m("spot", "PAXGUSDT"),
        "XAUTUSDT": L.binance_1m("spot", "XAUTUSDT"),
        "XAUUSDT_perp": L.binance_1m("futures_um", "XAUUSDT"),
    }
    for name, (mt, t) in pairs.items():
        r = {}
        for step in (1, 5):
            r[f"leadlag_{step}m"] = leadlag(gold[0], gold[1], mt, t, step)
        dv, m, dd, gg, tt = deviation(gold[0], gold[1], mt, t)
        r["deviation"] = dv
        trials = 0
        cand = {}
        for thr in (3, 5, 8, 12, 20):
            for hold in (5, 15, 60):
                for cost_name, cost in (("cost2", 2.0), ("cost12", 12.0), ("cost22", 22.0)):
                    trials += 1
        res = {}
        for delay in (0, 1):
            for cost_name, cost in (("cost2", 2.0), ("cost12", 12.0), ("cost22", 22.0)):
                cand = {}
                for thr in (3, 5, 8, 12, 20):
                    for hold in (5, 15, 60):
                        a = revert_trades(m, dd, gg, tt, thr, hold, cost, delay)
                        cand[(thr, hold)] = a
                        if (thr, hold) in ((5, 15), (12, 15)):
                            res[f"d{delay}_{cost_name}_thr{thr}_h{hold}"] = (
                                summarize(a[:, 0], a[:, 1], a[:, 2], a[:, 3], trials)
                                if len(a)
                                else {"n": 0}
                            )
                wf = walk_forward(cand, int(m[0]), int(m[-1]))
                res[f"d{delay}_{cost_name}_walkforward"] = (
                    summarize(wf[:, 0], wf[:, 1], wf[:, 2], wf[:, 3], trials)
                    if len(wf)
                    else {"n": 0}
                )
                # 手数料0・スプレッドのみ(cost2)で全体が良い構成を、全期間当てはめの参考として
        r["revert"] = res
        out[name] = r
        print("done", name, flush=True)
    Path(sys.argv[1]).write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float))
