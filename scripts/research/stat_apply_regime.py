# ruff: noqa: E501, B007
# (3)レジーム(HMM)・変化点で『日勝率が崩れる局面』を特定し、(4)通貨の強弱の主成分・共和分のペアを探索する
# 入力: data/fx_trader.sqlite3 の日足(取引日の境UTC22:00の1分足の終値)、流れのCSV(為替・暗号資産20本)
# 使い方: python stat_apply_regime.py 出力JSON 流れCSV
import json
import sqlite3
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from fx_trader.analysis import inference_overfit as io  # noqa: E402
from fx_trader.analysis import portfolio_stats as ps  # noqa: E402
from fx_trader.analysis import timeseries as ts  # noqa: E402
from fx_trader.integration.combiner import Policy, run_combiner  # noqa: E402
from fx_trader.integration.metrics import daily_metrics, wilson  # noqa: E402
from fx_trader.integration.streams import build_book, load_streams  # noqa: E402

OUT, STREAMS = Path(sys.argv[1]), sys.argv[2]
CACHE = ROOT / "data" / "stat_methods" / "daily_closes.npz"
DAY_MS = 86_400_000
FX = ["USD_JPY", "EUR_JPY", "GBP_JPY", "AUD_JPY", "CAD_JPY", "NZD_JPY"]
CR = ["BTC", "ETH", "XRP", "SOL"]


def daily_closes():
    """取引日の終わり(UTC22:00)の1分足の終値を、銘柄ごとに日番号で返す"""
    if CACHE.exists():
        z = np.load(CACHE)
        return {k: (z[k + "_d"], z[k + "_c"]) for k in z["keys"]}
    con = sqlite3.connect(
        f"file:{ROOT / 'data' / 'fx_trader.sqlite3'}?mode=ro", uri=True, timeout=120
    )
    out = {}
    for sym in FX + CR:
        src, pt = ("fxcm", "bid") if sym in FX else ("gmo_crypto", "trade")
        lo, hi = con.execute(
            "select min(start_ms), max(start_ms) from bars where source=? and symbol=? and timeframe='1m' and price_type=?",
            (src, sym, pt),
        ).fetchone()
        days = np.arange(lo // DAY_MS, hi // DAY_MS + 1)
        stamps = days * DAY_MS + 22 * 3_600_000 - 60_000  # 22:00の直前の1分足(終値が22:00の価格)
        got = {}
        for i in range(0, len(stamps), 900):
            ch = [int(x) for x in stamps[i : i + 900]]
            q = f"select start_ms, close from bars where source=? and symbol=? and timeframe='1m' and price_type=? and start_ms in ({','.join('?' * len(ch))})"
            for s, c in con.execute(q, (src, sym, pt, *ch)):
                got[int(s)] = float(c)
        ks = sorted(got)
        out[sym] = (
            np.array([(k + 60_000) // DAY_MS for k in ks]) + 0,
            np.array([got[k] for k in ks]),
        )
        print("closes", sym, len(ks), flush=True)
    np.savez_compressed(
        CACHE,
        keys=np.array(list(out)),
        **{f"{k}_d": v[0] for k, v in out.items()},
        **{f"{k}_c": v[1] for k, v in out.items()},
    )
    return out


def align(closes, syms):
    """共通の日だけに揃えた対数価格の行列(日×銘柄)と日番号"""
    common = None
    for s in syms:
        common = (
            set(closes[s][0].tolist()) if common is None else common & set(closes[s][0].tolist())
        )
    days = np.array(sorted(common))
    cols = [np.log(closes[s][1][np.searchsorted(closes[s][0], days)]) for s in syms]
    return days, np.column_stack(cols)


def segments(cps, n):
    b = [0, *cps, n]
    return list(zip(b[:-1], b[1:], strict=True))


def win_report(win, days, label, hmm_k=2):
    """日の勝敗(0/1)と損益の系列に、HMM・変化点を当てて、勝率の崩れる局面を並べる"""
    n = len(win)
    out = {"label": label, "n": n, "win": float(win.mean())}
    sig2 = float(win.mean() * (1 - win.mean()))
    pen = 2.0 * sig2 * np.log(n) * 1.5
    cp = ts.pelt(win.astype(float), penalty=pen, min_size=20)
    bp = ts.bai_perron_mean(win.astype(float), 6, 40)
    out["pelt_segments"] = [
        {"from": int(days[a]), "to": int(days[b - 1]), "n": b - a, "win": float(win[a:b].mean())}
        for a, b in segments(cp, n)
    ]
    out["bai_perron"] = {
        "n_breaks": bp["n_breaks"],
        "segments": [
            {
                "from": int(days[a]),
                "to": int(days[b - 1]),
                "n": b - a,
                "win": float(win[a:b].mean()),
            }
            for a, b in segments(bp["breaks"], n)
        ],
    }
    out["ols_cusum_p"] = ts.ols_cusum(win.astype(float))["p"]
    return out


def main():
    res = {}
    ss = load_streams(STREAMS)
    book = build_book(ss)
    pol = Policy()
    r = run_combiner(book, pol)
    warm = np.arange(len(book.days)) >= pol.warmup_days
    act = r.active & warm
    days = book.days[act]
    pnl = r.pnl[act]
    res["integration"] = {"policy": pol.key(), **daily_metrics(pnl, np.ones(len(pnl), bool))}
    crm = np.array(["cr" in n for n in book.names])
    fxm = np.array(["fx" in n for n in book.names])
    series = {"integration": (days, pnl)}
    for lab, m in (("crypto_equal", crm), ("fx_equal", fxm)):
        a = book.active[:, m].any(1) & warm
        series[lab] = (
            book.days[a],
            (book.pnl[:, m].sum(1) / np.maximum(book.active[:, m].sum(1), 1))[a],
        )
    res["regimes"] = {}
    for lab, (d, x) in series.items():
        win = (x > 0).astype(float)
        rep = win_report(win, d, lab)
        # HMM: 損益(bp)を標準化して2状態。状態ごとの勝率と、各年の悪い状態の日の割合
        z = (x - x.mean()) / x.std()
        h = ts.gaussian_hmm(z, 2, n_init=4)
        state = h["viterbi"]
        rep["hmm"] = {"vars": h["vars"].tolist(), "means": h["means"].tolist(), "trans": h["trans"].tolist(),
                      "expected_duration": [float(1 / (1 - h["trans"][i, i])) for i in range(2)],
                      "win_by_state": [float(win[state == i].mean()) if (state == i).any() else None for i in range(2)],
                      "share_by_state": [float((state == i).mean()) for i in range(2)], "bic1": ts.gaussian_hmm(z, 1, n_init=1)["bic"], "bic2": h["bic"]}  # fmt: skip
        # 逐次(未来を使わない)の判定: 直前60日の勝率が閾値を下回った翌日以降の勝率(崩れの検知の遅れを測る)
        roll = np.array(
            [win[max(0, i - 60) : i].mean() if i >= 30 else np.nan for i in range(len(win))]
        )
        for thr in (0.5, 0.55, 0.6):
            m = roll < thr
            rep[f"after_roll60_below_{thr}"] = {
                "days": int(m.sum()),
                "next_day_win": float(win[m].mean()) if m.any() else None,
            }
        # 勝率の悪い年
        yrs = {}
        for yy in range(2013, 2027):
            lo, hi = (yy - 1970) * 365.25, (yy + 1 - 1970) * 365.25
            mm = (d >= lo) & (d < hi)
            if mm.sum() >= 20:
                yrs[yy] = {
                    "n": int(mm.sum()),
                    "win": float(win[mm].mean()),
                    "state1_share": float((state[mm] == 1).mean()),
                }
        rep["by_year"] = yrs
        pnl_stats = ps.daily_win_rate_theory(x)
        rep["theory"] = {
            k: pnl_stats[k]
            for k in ("empirical", "normal", "student_t", "t_df", "mixture", "kurtosis")
        }
        res["regimes"][lab] = rep
    # 市場のレジーム: BTCとUSD/JPYの日次収益率の変動の状態と、統合の勝率
    closes = daily_closes()
    for sym in ("BTC", "USD_JPY"):
        d, c = closes[sym]
        ret = np.diff(np.log(c)) * 1e4
        dd = d[1:]
        z = (ret - ret.mean()) / ret.std()
        h = ts.gaussian_hmm(z, 2, n_init=4)
        g = ts.garch_fit(ret / 10.0, "GJR", "t")
        har = ts.har_rv(np.abs(ret))
        win_i = {int(a): float(b > 0) for a, b in zip(days, pnl, strict=True)}
        # 統合の損益日(日番号)に、その日の市場の状態(確率)を対応づける
        prob_hi = dict(zip(dd.tolist(), h["smoothed"][:, 1].tolist(), strict=True))
        hv = [(win_i[k], prob_hi[k]) for k in win_i if k in prob_hi]
        arr = np.array(hv)
        hi_m = arr[:, 1] > 0.5
        res.setdefault("market_regime", {})[sym] = {
            "hmm_vars": h["vars"].tolist(), "trans": h["trans"].tolist(),
            "expected_duration": [float(1 / (1 - h["trans"][i, i])) for i in range(2)],
            "integration_win_in_calm": float(arr[~hi_m, 0].mean()) if (~hi_m).any() else None,
            "integration_win_in_turbulent": float(arr[hi_m, 0].mean()) if hi_m.any() else None,
            "days_calm": int((~hi_m).sum()), "days_turbulent": int(hi_m.sum()),
            "garch_gjr_persistence": g["persistence"], "har_coef": har["coef"].tolist(), "har_r2": har["r2"]}  # fmt: skip
    # (4) 通貨の強弱の主成分
    d6, lp6 = align(closes, FX)
    r6 = np.diff(lp6, axis=0)
    pc = ts.pca_analysis(r6)
    res["fx_pca"] = {"pairs": FX, "explained": pc["explained"].tolist(), "loadings_pc1": pc["loadings"][:, 0].tolist(), "loadings_pc2": pc["loadings"][:, 1].tolist(), "n_eff": ps.effective_n_corr(np.corrcoef(r6, rowvar=False))}  # fmt: skip
    ic = ts.ica_components(r6, 3)
    res["fx_ica_kurtosis"] = ic["kurtosis"].tolist()
    cur = ["USD", "EUR", "GBP", "AUD", "CAD", "NZD", "JPY"]
    st = ts.currency_strength(r6, [(s.split("_")[0], "JPY") for s in FX], cur)
    res["fx_currency_strength_fit_r2"] = st["fit_r2"]
    dc, lpc = align(closes, CR)
    rc = np.diff(lpc, axis=0)
    pcc = ts.pca_analysis(rc)
    res["crypto_pca"] = {"pairs": CR, "explained": pcc["explained"].tolist(), "loadings_pc1": pcc["loadings"][:, 0].tolist(), "n_eff": ps.effective_n_corr(np.corrcoef(rc, rowvar=False))}  # fmt: skip
    # 共和分: 全ペアのEngle-Granger(全期間)、FDR、さらに前半で推定した関係が後半でも定常かの逐次確認
    pairs = []
    for syms, lp in ((FX, lp6), (CR, lpc)):
        for i, j in combinations(range(len(syms)), 2):
            y, x = lp[:, i], lp[:, j]
            eg = ts.engle_granger(y, x)
            half = len(y) // 2
            a = np.column_stack([np.ones(half), x[:half]])
            coef = np.linalg.lstsq(a, y[:half], rcond=None)[0]
            spread2 = (
                y[half:] - coef[0] - coef[1] * x[half:]
            )  # 前半のヘッジ比を、後半へ固定して適用
            adf2 = ts.adf_test(spread2)
            pairs.append({"pair": f"{syms[i]}/{syms[j]}", "n": len(y), "eg_p": eg["p"], "beta": eg["beta"], "half_life_days": eg["half_life"], "oos_adf_p": adf2["p"], "oos_spread_sd_bp": float(spread2.std() * 1e4)})  # fmt: skip
    p = np.array([q["eg_p"] for q in pairs])
    bh = io.benjamini_hochberg(p)
    for q, rj in zip(pairs, bh["reject"], strict=True):
        q["bh_reject"] = bool(rj)
    pairs.sort(key=lambda q: q["eg_p"])
    res["cointegration"] = {
        "n_pairs": len(pairs),
        "n_bh": int(bh["reject"].sum()),
        "pairs": pairs[:12],
    }
    res["johansen_fx6"] = {"rank": ts.johansen_trace(lp6)["rank"]}
    res["johansen_crypto4"] = {"rank": ts.johansen_trace(lpc)["rank"]}
    # 長期記憶と分散比(日足の収益率): ランダムウォークか
    mem = {}
    for sym in FX + CR:
        d, c = closes[sym]
        rr = np.diff(np.log(c))
        v = ts.variance_ratio(rr, 5)
        mem[sym] = {
            "hurst_dfa": ts.hurst_dfa(rr),
            "hurst_rs": ts.hurst_rs(rr),
            "vr5": v["vr"],
            "vr5_p": v["p"],
            "ljung_p": ts.ljung_box(rr, 10)["p"],
            "abs_ljung_p": ts.ljung_box(np.abs(rr), 10)["p"],
        }
    res["memory"] = mem
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float))
    wl = wilson
    print("integration", {k: res["integration"][k] for k in ("days", "win_rate", "sharpe")})
    for lab, rep in res["regimes"].items():
        print(
            lab,
            "win",
            round(rep["win"], 3),
            "hmm win by state",
            rep["hmm"]["win_by_state"],
            "share",
            rep["hmm"]["share_by_state"],
        )
        print("  pelt", [(s["from"], s["to"], round(s["win"], 2)) for s in rep["pelt_segments"]])
    print("market_regime", json.dumps(res["market_regime"], ensure_ascii=False)[:800])
    print(
        "fx_pca", res["fx_pca"]["explained"][:3], "crypto_pca", res["crypto_pca"]["explained"][:3]
    )
    print(
        "coint",
        res["cointegration"]["n_pairs"],
        res["cointegration"]["n_bh"],
        [
            (q["pair"], round(q["eg_p"], 3), round(q["oos_adf_p"], 3))
            for q in res["cointegration"]["pairs"][:5]
        ],
    )
    del wl


main()
