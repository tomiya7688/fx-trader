# ruff: noqa: E501
# {
#   "責務": {"commodity_dai": "GMOのDAI(円建て)をドル円の24時間の気配とみなし、ドル円(FXCM)との先行遅行(5分足の遅れ別相関とHayashi-Yoshida)、乖離(DAI円/ドル円-1)の分布・半減期・スプレッド・費用後の収れん取引を測り、JSONで出す"},
#   "補足": ["先行遅行は、FXの取引時間中のみ(休場をまたぐ増分は捨てる)", "スプレッドは、同じ分の中の買い約定の平均価格と売り約定の平均価格の差で見積もる(板が無いので近似)", "使い方: python3 -I commodity_dai.py 出力JSON"]
# }
import glob
import gzip
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import commodity_lib as L  # noqa: E402
from commodity_leadlag import summarize  # noqa: E402

from fx_trader.analysis import leadlag_estimators as hy  # noqa: E402
from fx_trader.analysis import token_basis as tb  # noqa: E402


# {
#   "責務": {"load_ticks": "DAIの約定を、UTC秒・価格・向き(+1買い/-1売り)・数量で返す"},
#   "戻り値": {"arrs": "(秒, 価格, 向き, 数量)"}
# }
def load_ticks():
    ts, ps, ss, zs = [], [], [], []
    for f in sorted(glob.glob(str(L.DATA / "gmo" / "DAI" / "*.csv.gz"))):
        for ln in gzip.open(f, "rt").read().splitlines()[1:]:
            p = ln.split(",")
            ts.append(np.datetime64(p[4].replace(" ", "T"), "ms").astype("int64") / 1000.0)
            ps.append(float(p[3]))
            ss.append(1 if p[1] == "BUY" else -1)
            zs.append(float(p[2]))
    o = np.argsort(ts, kind="stable")
    return np.array(ts)[o], np.array(ps)[o], np.array(ss)[o], np.array(zs)[o]


# {
#   "責務": {"spread_est": "同じ分に買いと売りの約定がある分で、買いの平均価格-売りの平均価格を、中値に対するbpで集める(板が無い代わりの見積り)"},
#   "引数": {"t": "秒", "p": "価格", "s": "向き"},
#   "戻り値": {"q": "全体・直近365日の中央値と分位(往復のスプレッドの目安、bp)"}
# }
def spread_est(t, p, s):
    m = (t // 60).astype(np.int64)
    um, inv = np.unique(m, return_inverse=True)
    b = np.bincount(inv, p * (s > 0))
    nb = np.bincount(inv, (s > 0).astype(float))
    a = np.bincount(inv, p * (s < 0))
    na = np.bincount(inv, (s < 0).astype(float))
    ok = (nb > 0) & (na > 0)
    sp = (b[ok] / nb[ok] - a[ok] / na[ok]) / (0.5 * (b[ok] / nb[ok] + a[ok] / na[ok])) * 1e4
    recent = um[ok] > um[-1] - 365 * 1440
    f = lambda x: {
        "n": int(len(x)),
        "median": float(np.median(x)),
        "q25": float(np.percentile(x, 25)),
        "q75": float(np.percentile(x, 75)),
        "positive_share": float((x > 0).mean()),
    }  # noqa: E731
    return {"all": f(sp), "last365": f(sp[recent]) if recent.any() else None}


if __name__ == "__main__":
    out = {}
    t, p, s, z = load_ticks()
    out["ticks"] = {
        "n": int(len(t)),
        "first": str(np.datetime64(int(t[0]), "s")),
        "last": str(np.datetime64(int(t[-1]), "s")),
        "median_size_dai": float(np.median(z)),
        "trades_per_day_median": float(
            np.median(
                np.bincount((t // 86400).astype(int) - int(t[0] // 86400))[
                    np.bincount((t // 86400).astype(int) - int(t[0] // 86400)) > 0
                ]
            )
        ),
    }
    out["spread_bp"] = spread_est(t, p, s)
    fm, fv = L.db_1m("fxcm", "USD_JPY")
    # FXの休場(30分以上の隙間)を示す閉場フラグ(分)。休場をまたぐ増分を捨てるのに使う
    lo, hi = int(fm[0]), int(fm[-1])
    closed = np.ones(hi - lo + 1, bool)
    closed[fm - lo] = False
    ev = tb.gap_events(fm, 30)
    gapflag = np.zeros(hi - lo + 2, int)
    for c0, o0, _ in ev:
        gapflag[c0 - lo + 1 : o0 - lo + 1] = 1
    cum = np.cumsum(gapflag)
    # 1) 5分格子の相互相関(FXの取引時間中のみ)
    dm, dp = L.last_per_minute(t, p)
    step = 5
    m0 = max(lo, int(dm[0]))
    grid = np.arange(m0 - m0 % step, hi, step)
    fx = tb.dense(fm, np.log(fv), grid[0], grid[-1])[grid - grid[0]]
    da = tb.last_at(dm, np.log(dp), grid, max_stale=15)
    ok_fx = ~closed[np.clip(grid - lo, 0, len(closed) - 1)]
    fxr = np.diff(np.where(ok_fx, fx, np.nan))
    dar = np.diff(np.where(ok_fx, da, np.nan))
    # 休場をまたぐ区間は、FXが欠けるので自動でnan。5分幅の相関
    lags = [-3, -2, -1, 0, 1, 2, 3]
    for name, sel in (
        ("all", np.ones(len(fxr), bool)),
        ("first_half", np.arange(len(fxr)) < len(fxr) // 2),
        ("second_half", np.arange(len(fxr)) >= len(fxr) // 2),
        ("last365d", grid[1:] > grid[-1] - 365 * 1440),
    ):
        c, nn = tb.lagged_corr(np.where(sel, fxr, np.nan), np.where(sel, dar, np.nan), lags)
        out[f"xcorr_5m_{name}"] = {
            "corr": {str(k): None if np.isnan(v) else round(float(v), 4) for k, v in zip(lags, c)},
            "n0": int(nn[3]),
        }
    # 週末・休場中は、FXが無いのでDAIだけ。DAIの分散(bp/5分)を、FX営業中と比べる(24時間の気配としての動き)
    wk = ~ok_fx[1:]
    out["dai_5m_ret_std_bp"] = {
        "fx_open": float(np.nanstd(dar[~wk]) * 1e4),
        "fx_closed": float(np.nanstd(dar[wk]) * 1e4),
    }
    # 2) Hayashi-Yoshida(DAIの約定時刻とドル円の分足の終値時刻)。直近120日。休場をまたぐ増分は捨てる
    cut = t[-1] - 120 * 86400
    k = t >= cut
    tt, lp = t[k], np.log(p[k])
    mm = (tt // 60).astype(np.int64)
    cc = cum[np.clip(mm - lo, 0, len(cum) - 1)]
    jump = np.r_[False, (np.diff(cc) > 0)]
    lp2 = lp - np.cumsum(np.where(jump, np.r_[0, np.diff(lp)], 0.0))
    keep = (
        ~np.isin(
            mm,
            np.arange(lo, hi + 1)[closed[np.clip(np.arange(lo, hi + 1) - lo, 0, len(closed) - 1)]],
        )
        if False
        else np.ones(len(tt), bool)
    )
    fk = fm * 60.0 + 60.0  # 分足の終値の時刻(分の終わり)
    sel = fk >= cut
    ft, fl = fk[sel], np.log(fv[sel])
    fcc = cum[np.clip(fm[sel] - lo, 0, len(cum) - 1)]
    fj = np.r_[False, (np.diff(fcc) > 0)]
    fl2 = fl - np.cumsum(np.where(fj, np.r_[0, np.diff(fl)], 0.0))
    lg = np.array([-600, -300, -120, -60, -30, 0, 30, 60, 120, 300, 600], float)
    est = hy.estimate_lead_lag(ft, fl2, tt[keep], lp2[keep], lags=lg, n_blocks=8, n_boot=100)
    out["hy_usdjpy_leads_dai_120d"] = {
        "lags_s": lg.tolist(),
        "corr": [round(float(c), 4) for c in est["corr"]],
        "best_lag_s": float(est["best_lag"]),
        "lag_ci": [float(x) for x in est["lag_ci"]],
        "note": "lag>0は第1引数(ドル円)が先行",
    }
    # 3) 乖離
    fxm, fxv = fm, fv
    mm2, (dd, ff) = L.align((dm, dp), (fxm, fxv))
    dev = (dd / ff - 1) * 1e4
    dev_clean = dev.copy()
    # 過去24時間の中央値を引く(未来を使わない)
    rel = np.full(len(dev), np.nan)
    for i in range(0, len(dev), 3):
        j = np.searchsorted(mm2, mm2[i] - 1440)
        if i - j >= 30:
            rel[i : i + 3] = dev[i : i + 3] - np.median(dev[j:i])
    ok = np.isfinite(rel)
    out["deviation"] = {
        "n_minutes": int(len(mm2)),
        "raw_median_bp": float(np.median(dev)),
        "raw_q": [round(float(x), 2) for x in np.percentile(dev, [1, 5, 25, 50, 75, 95, 99])],
        "rel_q": [round(float(x), 2) for x in np.percentile(rel[ok], [1, 5, 25, 50, 75, 95, 99])],
        "rel_std": float(rel[ok].std()),
    }
    dense_rel = tb.dense(mm2, np.nan_to_num(rel, nan=np.nan), int(mm2[0]), int(mm2[-1]))
    out["deviation"]["half_life_5m_grid_min"] = float(tb.half_life(dense_rel[::5])[1] * 5)
    out["deviation"]["phi_5m"] = float(tb.half_life(dense_rel[::5])[0])
    # 4) 収れん取引: 乖離が閾値を超えたらDAIを寄る向きに建て、ドル円で中立化。出口は holdの時点のDAIの最後の価格(5分以内)
    res = {}
    for thr in (10, 20, 40):
        for hold in (15, 60, 240):
            for cost in (5.0, 20.0, 60.0):
                idx = np.where(np.abs(np.nan_to_num(rel)) >= thr)[0]
                rows, nxt = [], -1
                for i in idx:
                    if i < nxt:
                        continue
                    tgt = mm2[i] + hold
                    j = np.searchsorted(mm2, tgt)
                    if j >= len(mm2) or mm2[j] - tgt > 5:
                        continue
                    gross = -np.sign(rel[i]) * (dev[j] - dev[i])
                    rows.append((mm2[i], gross - cost, float(gross > 0), abs(rel[i])))
                    nxt = j + 1
                a = np.array(rows) if rows else np.zeros((0, 4))
                if len(a) >= 5:
                    res[f"thr{thr}_h{hold}_cost{int(cost)}"] = summarize(
                        a[:, 0], a[:, 1], a[:, 2], a[:, 3], 27
                    )
                else:
                    res[f"thr{thr}_h{hold}_cost{int(cost)}"] = {"n": int(len(a))}
    out["revert"] = res
    Path(sys.argv[1]).write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float))
    print("ALL", flush=True)
