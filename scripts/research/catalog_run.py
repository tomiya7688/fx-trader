# {
#   "責務": {"catalog_run": "手法目録のうち価格だけで作れる日足の手法(約150通りの設定)を、同じ土台で測る。4層の指標を、発見・確認・直近の3期間で出し、試した数を数えて補正する"},
#   "補足": [
#     "設計: docs/features/catalog-harness.md。判断は日(UTC)の終値まで、建てるのは翌日の最初の足の始値、決済は翌日の最後の足の終値(保有1日)。未来を使わない",
#     "費用: FXは実測のスプレッド(往復=買値と売値の差の平均)、暗号資産は往復4bpの仮定",
#     "期間: FXは発見〜2018・確認2019〜2022・直近2023〜、暗号資産は発見〜2023-06・確認2023-07〜2024・直近2025〜。2026-08-29以降は使わない",
#     "使い方: python scripts/research/catalog_run.py --group fx|crypto"
#   ]
# }
import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from fx_trader.analysis.inference_overfit import benjamini_hochberg, hac_tstat

CACHE = Path("E:/program_files/soft/claude/tmp/fx_cache")
OUT = Path(__file__).resolve().parents[2] / "results" / "catalog"
HOLDOUT = pd.Timestamp("2026-08-29")
FX = ("USD_JPY", "EUR_JPY", "GBP_JPY", "AUD_JPY", "EUR_USD")
CRYPTO = (
    "BTC_JPY",
    "ETH_JPY",
    "XRP_JPY",
    "SOL_JPY",
    "DOGE_JPY",
    "LTC_JPY",
    "BCH_JPY",
    "ADA_JPY",
    "DOT_JPY",
    "LINK_JPY",
    "ATOM_JPY",
)
PERIODS = {
    "fx": {
        "disc": ("2012-01-01", "2019-01-01"),
        "conf": ("2019-01-01", "2023-01-01"),
        "recent": ("2023-01-01", "2026-08-29"),
    },
    "crypto": {
        "disc": ("2021-04-01", "2023-07-01"),
        "conf": ("2023-07-01", "2025-01-01"),
        "recent": ("2025-01-01", "2026-08-29"),
    },
}


# {
#   "責務": {"load_daily": "時間足のキャッシュから、日(UTC)の始値・高値・安値・終値の表(日×銘柄)と、往復費用(bp)を作る"},
#   "引数": {"group": "fx または crypto"},
#   "戻り値": {"o,h,l,c": "日×銘柄の表", "cost": "銘柄ごとの往復費用bp"}
# }
def load_daily(group: str, max_hour: int | None = None):
    syms = FX if group == "fx" else CRYPTO
    o, h, lo, c, cost = {}, {}, {}, {}, {}
    for s in syms:
        if group == "fx":
            b, a = np.load(CACHE / f"fxcm_{s}_bid_1h.npz"), np.load(CACHE / f"fxcm_{s}_ask_1h.npz")
            idx = pd.to_datetime(b["t"], unit="ms")
            db, da = (
                pd.DataFrame({k: b[k] for k in "ohlc"}, index=idx),
                pd.DataFrame({k: a[k] for k in "ohlc"}, index=pd.to_datetime(a["t"], unit="ms")),
            )
            both = db.index.intersection(da.index)
            d = (db.loc[both] + da.loc[both]) / 2
            cost[s] = float(((da.loc[both, "c"] - db.loc[both, "c"]) / d["c"]).median() * 1e4)
        else:
            z = np.load(CACHE / f"gmo_crypto_{s}_trade_1h.npz")
            d = pd.DataFrame({k: z[k] for k in "ohlc"}, index=pd.to_datetime(z["t"], unit="ms"))
            cost[s] = 4.0
        d = d[d.index < HOLDOUT]
        if max_hour is not None:
            # ロールオーバー(UTC21〜23時)でスプレッドが広がる時間を避け、その手前までの足で日足を作る
            d = d[d.index.hour <= max_hour]
        g = d.groupby(d.index.floor("D"))
        o[s], h[s], lo[s], c[s] = g["o"].first(), g["h"].max(), g["l"].min(), g["c"].last()
    f = lambda x: pd.DataFrame(x).sort_index()  # noqa: E731
    return f(o), f(h), f(lo), f(c), cost


# {
#   "責務": {"signals": "価格だけの手法の設定を、名前→(日×銘柄の建て方の表 -1/0/+1)の辞書で返す。判断は各日の終値まで"},
#   "引数": {"o,h,l,c": "日×銘柄の表"},
#   "戻り値": {"sig": "名前→位置の表(その日の終値で決め、翌日に建てる)"}
# }
def signals(o, h, lo, c) -> dict[str, pd.DataFrame]:
    lc = np.log(c)
    r = lc.diff()
    out: dict[str, pd.DataFrame] = {}
    sgn = np.sign
    # 移動平均のクロスと乖離
    for f, s in ((5, 20), (10, 50), (20, 100), (50, 200)):
        out[f"T_smacross_{f}_{s}"] = sgn(c.rolling(f).mean() - c.rolling(s).mean())
        out[f"T_emacross_{f}_{s}"] = sgn(c.ewm(span=f).mean() - c.ewm(span=s).mean())
    # 時系列モメンタムと逆張り
    for n in (1, 3, 5, 10, 20, 60, 120, 250):
        out[f"M_mom_{n}"] = sgn(lc - lc.shift(n))
        out[f"M_rev_{n}"] = -sgn(lc - lc.shift(n))
    # ボラで割ったモメンタム(符号は同じなので、強さでしきい値)
    sd = r.rolling(60).std()
    for n in (5, 20, 60):
        z = (lc - lc.shift(n)) / (sd * math.sqrt(n))
        for k in (0.5, 1.0):
            out[f"M_zmom_{n}_{k}"] = sgn(z).where(z.abs() > k, 0.0)
            out[f"M_zrev_{n}_{k}"] = -sgn(z).where(z.abs() > k, 0.0)
    # ブレイクアウトとチャネル
    for n in (10, 20, 55, 100):
        hi, lw = h.rolling(n).max().shift(1), lo.rolling(n).min().shift(1)
        up, dn = (c > hi), (c < lw)
        out[f"B_donchian_{n}"] = up.astype(float) - dn.astype(float)
        out[f"B_donchian_fade_{n}"] = -(up.astype(float) - dn.astype(float))
    # ボリンジャー(平均回帰とブレイク)
    for n in (20, 50):
        ma, s = c.rolling(n).mean(), c.rolling(n).std()
        zb = (c - ma) / s
        for k in (1.0, 2.0):
            out[f"R_bb_mr_{n}_{k}"] = -sgn(zb).where(zb.abs() > k, 0.0)
            out[f"B_bb_bo_{n}_{k}"] = sgn(zb).where(zb.abs() > k, 0.0)
    # RSI
    for n in (2, 5, 14):
        up, dn = r.clip(lower=0).rolling(n).mean(), (-r.clip(upper=0)).rolling(n).mean()
        rsi = 100 - 100 / (1 + up / dn.replace(0, np.nan))
        for lo_t, hi_t in ((10, 90), (20, 80), (30, 70)):
            out[f"R_rsi_{n}_{lo_t}"] = (rsi < lo_t).astype(float) - (rsi > hi_t).astype(float)
    # ATRブレイク(前日の終値からの動きがATRの何倍か)
    tr = (
        pd.concat(
            [(h - lo).stack(), (h - c.shift()).abs().stack(), (lo - c.shift()).abs().stack()],
            axis=1,
        )
        .max(axis=1)
        .unstack()
    )
    atr = tr.rolling(14).mean()
    mv = (c - c.shift()) / atr
    for k in (1.0, 1.5, 2.0):
        out[f"V_atr_follow_{k}"] = sgn(mv).where(mv.abs() > k, 0.0)
        out[f"V_atr_fade_{k}"] = -sgn(mv).where(mv.abs() > k, 0.0)
    # 実現ボラの水準の変化(ボラ縮小後のブレイク方向=前日の方向)
    vr = r.rolling(5).std() / r.rolling(60).std()
    for k in (0.7, 1.5):
        out[f"V_volratio_lo_follow_{k}"] = sgn(r).where(vr < k if k < 1 else vr > 99, 0.0)
        out[f"V_volratio_hi_fade_{k}"] = -sgn(r).where(vr > k if k > 1 else vr < -99, 0.0)
    # 曜日・月末(季節)
    dow = pd.Series(c.index.dayofweek, index=c.index)
    for d in range(7):
        m = (dow.shift(-1) == d).astype(float)  # 翌日が曜日dの日に建てる
        out[f"S_dow_long_{d}"] = pd.DataFrame(
            np.repeat(m.to_numpy()[:, None], c.shape[1], axis=1), index=c.index, columns=c.columns
        )
        out[f"S_dow_short_{d}"] = -out[f"S_dow_long_{d}"]
    # 歪度・ローソク足の形
    for n in (20, 60):
        sk = r.rolling(n).skew()
        out[f"F_skew_{n}_fade"] = -sgn(sk)
        out[f"F_skew_{n}_follow"] = sgn(sk)
    body = (c - o) / (h - lo).replace(0, np.nan)
    out["P_bigbody_follow"] = sgn(c - o).where(body.abs() > 0.8, 0.0)
    out["P_bigbody_fade"] = -sgn(c - o).where(body.abs() > 0.8, 0.0)
    out["P_insidebar_follow"] = sgn(c - o).where((h < h.shift()) & (lo > lo.shift()), 0.0)
    # クロスセクション(銘柄間の順位): 上位を買い下位を売る
    for n in (5, 20, 60):
        rk = (lc - lc.shift(n)).rank(axis=1, pct=True)
        out[f"X_csmom_{n}"] = (rk > 0.7).astype(float) - (rk < 0.3).astype(float)
        out[f"X_csrev_{n}"] = -out[f"X_csmom_{n}"]
    return {k: v.reindex(c.index) for k, v in out.items()}


# {
#   "責務": {"stats4": "日ごとの、銘柄平均の損益(費用後)から、4層の指標を出す"},
#   "引数": {"gross": "日×銘柄の費用前bp(建てない日はNaN)", "net": "日×銘柄の費用後bp"},
#   "戻り値": {"s": "層ごとの指標。取引が少なければNone"}
# }
def stats4(gross: pd.DataFrame, net: pd.DataFrame, hold: int = 1) -> dict | None:
    g, x = gross.to_numpy().ravel(), net.to_numpy().ravel()
    g, x = g[~np.isnan(g)], x[~np.isnan(x)]
    if len(x) < 100:
        return None
    # 保有がholdの日なら、毎日の新規を1/holdの大きさで重ねる
    day = net.mean(axis=1, skipna=True) / hold
    active = day.dropna()
    ht = hac_tstat(active.to_numpy(), lags=max(5, hold))
    w, lsum = x[x > 0], x[x < 0]
    cum = active.cumsum()
    return {
        "n": int(len(x)),
        "days": int(len(active)),
        "L1_hit": round(float((g > 0).mean()), 4),
        "L1_gross_bp": round(float(g.mean()), 3),
        "L2_win": round(float((x > 0).mean()), 4),
        "L2_net_bp": round(float(x.mean()), 3),
        "L2_payoff": round(float(w.mean() / -lsum.mean()), 3) if len(w) and len(lsum) else None,
        "L2_pf": round(float(w.sum() / -lsum.sum()), 3) if len(lsum) else None,
        "t": round(ht["t"], 2),
        "p": ht["p"],
        "L3_day_win": round(float((active > 0).mean()), 4),
        "L4_total_bp": round(float(active.sum()), 1),
        "L4_maxdd_bp": round(float((cum.cummax() - cum).max()), 1),
        "L4_sharpe": round(float(active.mean() / active.std() * math.sqrt(365)), 2)
        if active.std() > 0
        else None,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", choices=("fx", "crypto"), required=True)
    args = ap.parse_args()
    o, h, lo, c, cost = load_daily(args.group)
    sig = signals(o, h, lo, c)
    # 翌日の最初の始値で建て、その日の終値で決済(保有1日)
    costs = pd.Series(cost)[c.columns]
    cells = []
    for hold, name, pos in ((hd, nm, ps) for hd in (1, 5, 20) for nm, ps in sig.items()):
        # 翌日の始値で建て、hold日目の終値で決済
        ret = np.log(c.shift(-(hold - 1)) / o) * 1e4
        pos = pos.shift(1)  # 前日の終値までで決めた位置を、当日に建てる
        pos = pos.where(pos != 0)
        gross = pos * ret
        net = gross - costs.to_numpy()[None, :]
        row = {"method": name, "hold": hold}
        for per, (a, b) in PERIODS[args.group].items():
            sl = slice(a, b)
            row[per] = stats4(gross.loc[sl].dropna(how="all"), net.loc[sl].dropna(how="all"), hold)
        cells.append(row)
    pv = np.array([cl["disc"]["p"] if cl["disc"] else 1.0 for cl in cells])
    bh = benjamini_hochberg(pv, 0.05)
    for cl, rej in zip(cells, bh["reject"], strict=True):
        cl["disc_bh_reject"] = bool(rej)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"catalog_run_{args.group}_h.json").write_text(
        json.dumps(
            {"group": args.group, "n_trials": len(cells), "cost_bp": cost, "cells": cells},
            ensure_ascii=False,
            indent=1,
            default=float,
        ),
        encoding="utf-8",
    )
    pos_disc = [
        cl for cl in cells if cl["disc"] and cl["disc"]["L2_net_bp"] > 0 and cl["disc"]["t"] >= 2
    ]
    both = [
        cl
        for cl in pos_disc
        if cl["conf"]
        and cl["conf"]["L2_net_bp"] > 0
        and cl["recent"]
        and cl["recent"]["L2_net_bp"] > 0
    ]
    print(
        f"{args.group}: 試した設定 {len(cells)}、発見で費用後正かつt>=2 {len(pos_disc)}、確認・直近でも正 {len(both)}、BH通過 {sum(cl['disc_bh_reject'] for cl in cells)}"
    )
    for cl in both:
        print(
            " ",
            cl["method"],
            cl["disc"]["L2_net_bp"],
            cl["conf"]["L2_net_bp"],
            cl["recent"]["L2_net_bp"],
            cl["disc_bh_reject"],
        )


if __name__ == "__main__":
    main()
