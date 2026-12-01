# ruff: noqa: E501
# {
#   "責務": {"groups_season_test": "季節・気候・祝日の特徴が、収益と荒さ(|収益|)を予測するかを、年を単位にした検定(補正後の有意性・前半後半・直近)で測る"},
#   "補足": [
#     "季節の窓の中と外の差は、年ごとの平均の差を作り、年を標本にした対応のあるt検定で測る(日をまたぐ相関を、年の単位に畳み込む)",
#     "検定の数でBenjamini-Hochberg補正(収益の族と荒さの族を別々に)。前半・後半の年の符号の一致と、直近5年の効果も並べる",
#     "過去の同じ週の平均(seasonal_baseline)が次の日の荒さを、直近20日の荒さを入れても追加で説明するかは、年でまとめた標準誤差の回帰で測る"
#   ]
# }
# 使い方: PYTHONPATH=src nice -n 10 python scripts/research/groups_season_test.py 出力json
import json
import sys

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, __file__.rsplit("/", 1)[0])
import groups_data as G  # noqa: E402

from fx_trader.groups import seasonality as SE  # noqa: E402
from fx_trader.groups.taxonomy import load_default  # noqa: E402

TAX = load_default()


# {
#   "責務": {"series": "検定に使う日次の対数収益(通貨・商品・指数・暗号資産)を読む"}
# }
def series():
    out = {}
    ccy = G.ecb_currency_returns()
    for c in ccy.columns:
        out[c] = ccy[c].dropna()
    for s in ("CL=F", "GC=F", "^N225", "^GSPC", "1321.T"):
        out[s] = np.log(G.yahoo_daily(s)).diff().dropna()
    for s in ("BTC", "ETH"):
        out[s] = np.log(G.coinbase_daily(s)).diff().dropna()
    out = {k: v[v.index >= "2006-01-01"] for k, v in out.items()}
    return out


# {
#   "責務": {"day_numbers": "日付のindexを、1970-01-01からの日数にする"}
# }
def day_numbers(idx):
    return (idx.values.astype("datetime64[D]").astype(np.int64)).astype(np.int64)


# {
#   "責務": {"paired_year_test": "年ごとの(窓の中−外)の平均を作り、年を標本にした対応のあるt検定をする"}
# }
def paired_year_test(y, flag, years):
    """年ごとの(窓の中の平均 − 窓の外の平均)を作り、年を標本にした対応のあるt検定"""
    rows = []
    for yr in np.unique(years):
        m = years == yr
        a, b = y[m & flag], y[m & ~flag]
        if len(a) >= 3 and len(b) >= 10:
            rows.append((yr, a.mean() - b.mean()))
    if len(rows) < 5:
        return None
    d = np.array([r[1] for r in rows])
    yrs = np.array([r[0] for r in rows])
    t, p = stats.ttest_1samp(d, 0.0)
    h = len(d) // 2
    return {
        "effect": float(d.mean()),
        "t": float(t),
        "p": float(p),
        "years": len(d),
        "h1": float(d[:h].mean()),
        "h2": float(d[h:].mean()),
        "r5": float(d[yrs >= yrs.max() - 4].mean()),
    }


# {
#   "責務": {"bh": "Benjamini-Hochberg補正のq値を返す"}
# }
def bh(ps):
    ps = np.array(ps)
    o = np.argsort(ps)
    q = np.empty(len(ps))
    prev = 1.0
    n = len(ps)
    for rank, i in zip(range(n, 0, -1), o[::-1], strict=True):
        prev = min(prev, ps[i] * n / rank)
        q[i] = prev
    return q


# {
#   "責務": {"main": "季節・祝日の検定、過去の同じ週の荒さの回帰、ICを行い、jsonへ保存する"}
# }
def main(outp):
    S = series()
    rows = []
    # A. 季節の要因
    for sym, s in S.items():
        key = TAX.normalize(sym)
        drivers = [d for d in TAX.groups_of(key, "season_driver")] if key else []
        if not drivers:
            continue
        days = day_numbers(s.index)
        yrs = s.index.year.values
        r = s.values
        a = np.abs(r)
        for d in drivers:
            f = SE.season_flag(days, d) > 0
            for fam, y in (("ret", r * 1e4), ("abs", a * 1e4)):
                res = paired_year_test(y, f, yrs)
                if res:
                    rows.append(
                        {"kind": "season", "asset": sym, "feature": d, "family": fam, **res}
                    )
    # B. 祝日の窓(名前ごと)
    for sym, s in S.items():
        key = TAX.normalize(sym)
        cals = set()
        if key:
            c = TAX.primary(key, "holiday_calendar")
            if c:
                cals.add(c)
        if sym in ("BTC", "ETH"):
            cals = {"us"}
        if sym in ("^N225", "1321.T"):
            cals = {"jp"}
        if sym in ("CL=F", "GC=F", "^GSPC"):
            cals = {"us"}
        days = day_numbers(s.index)
        yrs = s.index.year.values
        a = np.abs(s.values) * 1e4
        for cal in cals:
            names = sorted({n for y in range(2006, 2027) for n, _, _ in SE.holiday_windows(cal, y)})
            for nm in names:
                f = np.zeros(len(days), bool)
                for y in range(2005, 2028):
                    for n2, a0, b0 in SE.holiday_windows(cal, y):
                        if n2 == nm:
                            f |= (days >= SE._ord(a0)) & (days <= SE._ord(b0))
                res = paired_year_test(a, f, yrs)
                if res:
                    rows.append(
                        {
                            "kind": "holiday",
                            "asset": sym,
                            "feature": f"{cal}:{nm}",
                            "family": "abs",
                            **res,
                        }
                    )
    # 補正(族ごと)
    df = pd.DataFrame(rows)
    df["q"] = np.nan
    for fam in df.family.unique():
        m = df.family == fam
        df.loc[m, "q"] = bh(df.loc[m, "p"].values)
    # C. 過去の同じ週の荒さの平均が、直近の荒さを入れても次の日の荒さを説明するか
    rr = []
    for sym, s in S.items():
        a = np.abs(s.values)
        days = day_numbers(s.index)
        _, _, _, week = SE.annual_phase(days)
        base, _, n = SE.seasonal_baseline(a, week, lag=1, min_n=5)
        tr = pd.Series(a).rolling(20).mean().shift(1).values
        ok = np.isfinite(base) & np.isfinite(tr) & (n >= 20)
        y = np.log(a[ok] + 1e-6)
        x1 = np.log(tr[ok] + 1e-6)
        x2 = np.log(base[ok] + 1e-6)
        X = np.column_stack([np.ones(ok.sum()), x1, x2])
        beta, *_ = np.linalg.lstsq(X, y, rcond=None)
        resid = y - X @ beta
        yrs = s.index.year.values[ok]
        # 年でまとめた標準誤差
        xtx = np.linalg.inv(X.T @ X)
        meat = sum(
            np.outer(X[yrs == g].T @ resid[yrs == g], X[yrs == g].T @ resid[yrs == g])
            for g in np.unique(yrs)
        )
        cov = xtx @ meat @ xtx
        t = beta[2] / np.sqrt(cov[2, 2])
        half = len(y) // 2
        b1 = np.linalg.lstsq(X[:half], y[:half], rcond=None)[0][2]
        b2 = np.linalg.lstsq(X[half:], y[half:], rcond=None)[0][2]
        rec = ok.sum() - 1250
        b3 = np.linalg.lstsq(X[rec:], y[rec:], rcond=None)[0][2] if rec > 200 else None
        rr.append(
            {
                "asset": sym,
                "n": int(ok.sum()),
                "coef_seasonal": float(beta[2]),
                "coef_trailing": float(beta[1]),
                "t_cluster_year": float(t),
                "coef_h1": float(b1),
                "coef_h2": float(b2),
                "coef_r5y": None if b3 is None else float(b3),
            }
        )
    # 収益の方向を過去の同じ週の平均で: スピアマン
    ic = []
    for sym, s in S.items():
        r = s.values
        days = day_numbers(s.index)
        _, _, _, week = SE.annual_phase(days)
        base, _, n = SE.seasonal_baseline(r, week, lag=1, min_n=5)
        ok = np.isfinite(base) & (n >= 20)
        yrs = s.index.year.values[ok]
        rho = stats.spearmanr(base[ok], r[ok])[0]
        by = [
            stats.spearmanr(base[ok][yrs == g], r[ok][yrs == g])[0]
            for g in np.unique(yrs)
            if (yrs == g).sum() > 100
        ]
        t, p = stats.ttest_1samp(by, 0.0)
        ic.append(
            {
                "asset": sym,
                "n": int(ok.sum()),
                "ic": float(rho),
                "ic_year_mean": float(np.mean(by)),
                "t_years": float(t),
                "p": float(p),
                "h1": float(np.mean(by[: len(by) // 2])),
                "h2": float(np.mean(by[len(by) // 2 :])),
                "r5": float(np.mean(by[-5:])),
            }
        )
    icdf = pd.DataFrame(ic)
    icdf["q"] = bh(icdf.p.values)
    json.dump(
        {
            "effects": df.to_dict("records"),
            "rough_reg": rr,
            "ic": icdf.to_dict("records"),
            "n_tests": len(df),
        },
        open(outp, "w"),
        ensure_ascii=False,
        indent=1,
    )
    print(
        "tests",
        len(df),
        "sig(q<0.1):",
        int((df.q < 0.1).sum()),
        "of which consistent h1/h2:",
        int(((df.q < 0.1) & (np.sign(df.h1) == np.sign(df.h2))).sum()),
    )


if __name__ == "__main__":
    main(sys.argv[1])
