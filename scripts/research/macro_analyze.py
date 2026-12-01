# 指数・変動・金利・商品・暗号株の前日の引けで、当日の荒さ(A)と流れの成績(B)を、歩進(四半期再学習・時間減衰)で予測して測る
# 使い方: PYTHONPATH=src nice -n 10 python macro_analyze.py 作業DB 出力JSON
import json
import sys
import warnings

warnings.filterwarnings("ignore")
from pathlib import Path

import numpy as np
import pandas as pd

from fx_trader.integration.streams import load_streams, streams_from_trades
from fx_trader.macro_context.features import build_features
from fx_trader.macro_context.panel import load_panel
from fx_trader.macro_context.universe import COUNTRY
from fx_trader.macro_context.targets import daily_sum, own_history, rough_target, weekday_dummies
from fx_trader.macro_context.walkforward import auc, evaluate_binary, walk_forward_logit

SC = "/tmp/claude-0/-home-user/542180d4-9a8c-552a-9dd0-a147fbbb56de/scratchpad"
DB, OUT = Path(sys.argv[1]), sys.argv[2]
HALF = (180, 0)
GROUPS = {
    "米株の収益": (
        "us_spx_r",
        "us_ndx_r",
        "us_dji_r",
        "us_rut_r",
        "us_rut_minus_spx",
        "us_es_r",
        "us_nq_r",
    ),
    "変動(VIX類)": (
        "us_vix_lvl",
        "us_vix_dlog",
        "us_vix9d_lvl",
        "us_vix9d_dlog",
        "us_vix_term",
        "us_vvix_lvl",
        "us_vvix_dlog",
        "us_vxn_lvl",
        "us_vxn_dlog",
        "us_move_lvl",
        "us_move_dlog",
        "us_skew_lvl",
        "us_skew_dlog",
    ),
    "金利": ("us_tnx_d", "us_fvx_d", "us_irx_d", "us_tyx_d", "us_curve_d"),
    "ドル・商品": ("us_dxy_r", "us_gold_r", "us_silver_r", "us_oil_r", "us_copper_r"),
    "半導体・大型テック": (
        "us_smh_r",
        "us_soxx_r",
        "us_arkk_r",
        "us_xlk_r",
        "us_xlf_r",
        "us_xle_r",
    ),
    "暗号資産関連株": ("us_crypto_eq_r", "us_ibit_r", "us_coin_r", "us_mstr_r"),
    "構成銘柄の広がり": ("us_top_disp", "us_top_up", "us_mega_minus_rest"),
    "国別の大型株(トヨタ・ASML・サムスン等)": tuple(
        f"cs_{c}_mean_r"
        for c in ("JPY", "DKK", "CHF", "EUR", "KRW", "TWD", "AUD", "CAD", "NOK", "GBP", "SAR")
    )
    + tuple(f"cs_{s}_r" for c in COUNTRY.values() for s in c["stocks"]),
    "動きの大きさ(絶対値)": (
        "abs_us_spx_r",
        "abs_us_ndx_r",
        "abs_us_crypto_eq_r",
        "abs_us_smh_r",
        "abs_us_dxy_r",
        "abs_us_oil_r",
        "abs_us_gold_r",
        "abs_us_tnx_d",
        "abs_us_mega_minus_rest",
    ),
    "日本・アジア・欧州": tuple(
        f"{p}{n}_r"
        for p, ns in (
            ("as_", ("n225", "topix", "hsi", "sse", "kospi")),
            ("eu_", ("stoxx", "ftse", "dax")),
        )
        for n in ns
    ),
}
COMPACT = (
    "us_vix_lvl",
    "us_vix_dlog",
    "us_vix_term",
    "us_vvix_lvl",
    "us_move_lvl",
    "abs_us_spx_r",
    "abs_us_ndx_r",
    "abs_us_crypto_eq_r",
    "abs_us_dxy_r",
    "abs_us_tnx_d",
)
panel = load_panel(DB)
print("取れた記号:", len(panel), flush=True)


# {
#   "責務": {"mats": "特徴の辞書から、指定した名前の列を並べた行列と名前を返す(無い名前は飛ばす)"},
#   "引数": {"feat": "特徴辞書", "names": "名前の並び"}, "戻り値": {"X": "日×特徴", "used": "使えた名前"}
# }
def mats(feat, names):
    used = [n for n in names if n in feat]
    return (
        np.column_stack([feat[n] for n in used])
        if used
        else np.zeros((len(next(iter(feat.values()))), 0))
    ), used


# {
#   "責務": {"auc_diff_p": "AUC(full)-AUC(base) が0以下という帰無仮説の、20日ブロックのブートストラップp値"},
#   "引数": {"y": "0/1", "pf": "full予測", "pb": "base予測"}, "戻り値": {"d": "差", "p": "p値"}
# }
def auc_diff_p(y, pf, pb, block=20, runs=200, seed=1):
    y, pf, pb = map(np.asarray, (y, pf, pb))
    d0 = auc(y, pf) - auc(y, pb)
    rng = np.random.default_rng(seed)
    nb = len(y) // block
    ds = []
    for _ in range(runs):
        idx = np.concatenate(
            [np.arange(b * block, (b + 1) * block) for b in rng.integers(0, nb, nb)]
        )
        if y[idx].min() == y[idx].max():
            continue
        ds.append(auc(y[idx], pf[idx]) - auc(y[idx], pb[idx]))
    return float(d0), float(np.mean(np.array(ds) <= 0)) if ds else float("nan")


res: dict = {
    "A": {},
    "B": {},
    "coverage": {s: [int(len(d)), int(d[0]), int(d[-1])] for s, (d, _) in panel.items()},
}
# ---------- A: 暗号資産・為替の荒さ(上位3分の1の日)の予測 ----------
for name in ("BTC", "ETH", "USD_JPY", "EUR_JPY"):
    z = np.load(f"{SC}/scan/{name}.npz")
    days, lrv, level = rough_target(int(z["t0"]), 300_000, z["close"])
    feat, _ = build_features(panel, days)
    base = {**own_history(lrv), **weekday_dummies(days)}
    y = np.where(level > 0, (level == 3).astype(float), np.nan)
    Xb, nb_ = mats(base, list(base))
    Xi, ni = mats(feat, [n for g in GROUPS.values() for n in g])
    Xf = np.column_stack([Xb, Xi])
    R = {"n_days": int(np.isfinite(y).sum()), "features": ni}
    for hl in HALF:
        preds = {
            "基準(自分の過去+曜日)": walk_forward_logit(Xb, y, days, half_life=hl),
            "指数の特徴だけ": walk_forward_logit(
                np.column_stack([Xi, weekday_dummies(days)["wd_sat"]]), y, days, half_life=hl
            ),
            "基準+指数": walk_forward_logit(Xf, y, days, half_life=hl),
            "基準+小集合(VIX・絶対値)": walk_forward_logit(
                np.column_stack([Xb, mats(feat, COMPACT)[0]]), y, days, half_life=hl, C=0.1
            ),
        }
        ok = (
            np.isfinite(preds["基準(自分の過去+曜日)"])
            & np.isfinite(preds["基準+指数"])
            & np.isfinite(y)
        )
        ev = {k: evaluate_binary(y, p, days) for k, p in preds.items()}
        d, pd_ = auc_diff_p(y[ok], preds["基準+指数"][ok], preds["基準(自分の過去+曜日)"][ok])
        dc, pc = auc_diff_p(
            y[ok], preds["基準+小集合(VIX・絶対値)"][ok], preds["基準(自分の過去+曜日)"][ok]
        )
        R.setdefault("compact", {})[f"hl{hl}"] = {"auc_gain": dc, "p": pc}
        print(f"   小集合 hl{hl}: AUC差{dc:+.4f} p={pc:.3f}", flush=True)
        R[f"hl{hl}"] = {"eval": ev, "auc_gain": d, "p_gain": pd_}
        if hl == 180:
            R["p_full_180"] = {
                "days": days.tolist(),
                "p": [None if not np.isfinite(v) else float(v) for v in preds["基準+指数"]],
                "level": level.tolist(),
            }
        a = ev["基準+指数"]["rows"].get("all", {})
        b = ev["基準(自分の過去+曜日)"]["rows"].get("all", {})
        print(
            f"A {name} hl{hl}: n={a.get('n')} AUC 基準{b.get('auc', float('nan')):.3f} 指数のみ{ev['指数の特徴だけ']['rows'].get('all', {}).get('auc', float('nan')):.3f} 基準+指数{a.get('auc', float('nan')):.3f} 差{d:+.3f} p={pd_:.3f}",
            flush=True,
        )
    # 特徴群ごとの追加(半減期180)
    abl = {}
    pb = walk_forward_logit(Xb, y, days, half_life=180)
    for g, names in (GROUPS.items() if name in ("BTC", "USD_JPY") else ()):
        Xg, ug = mats(feat, names)
        if not ug:
            continue
        pg = walk_forward_logit(np.column_stack([Xb, Xg]), y, days, half_life=180)
        ok = np.isfinite(pb) & np.isfinite(pg) & np.isfinite(y)
        d, pv = auc_diff_p(y[ok], pg[ok], pb[ok])
        abl[g] = {"auc_gain": d, "p": pv, "n_feat": len(ug)}
        print(f"  A {name} +{g}: AUC差{d:+.4f} p={pv:.3f}", flush=True)
    R["groups"] = abl
    res["A"][name] = R
    json.dump(res, open(OUT, "w"), ensure_ascii=False, default=float)

# ---------- B: 流れの日損益の符号(取引のあった日) ----------
cr = load_streams(f"{SC}/streams_cr_fx.csv")
tgt = {}
for grp in ("cr", "fx"):
    ss = [s for s in cr if s.group == grp]
    ds = np.unique(np.concatenate([s.days for s in ss]))
    pnl = np.zeros(len(ds))
    nt = np.zeros(len(ds))
    for s in ss:
        i = np.searchsorted(ds, s.days)
        pnl[i] += s.pnl_bp
        nt[i] += s.trades
    tgt[f"暗号・為替20本:{grp}(合算)"] = (ds, pnl, nt)
for path, lab, fee in (
    (f"{SC}/tick/ll8_trades.csv", "先行遅行レバ(手数料2bp)", 2.0),
    (f"{SC}/tick/ll6_trades.csv", "先行遅行現物(手数料4bp)", 4.0),
):
    df = pd.read_csv(path)
    df = df[df.lag == 1]
    st = streams_from_trades("x", "x", (df.ts_s * 1000).astype(np.int64), df.pnl_bp - fee)
    tgt[lab] = (st.days, st.pnl_bp, st.trades.astype(float))
for lab, (ds, pnl, nt) in tgt.items():
    act = nt > 0
    ds, pnl = ds[act], pnl[act]
    feat, _ = build_features(panel, ds)
    prev = np.r_[np.nan, (pnl[:-1] > 0).astype(float)]
    m5 = np.array(
        [np.nanmean(pnl[max(0, i - 5) : i]) if i > 0 else np.nan for i in range(len(pnl))]
    )
    base = {"prev_win": prev, "m5": m5, **weekday_dummies(ds)}
    Xb, _ = mats(base, list(base))
    Xi, ni = mats(feat, [n for g in GROUPS.values() for n in g])
    y = (pnl > 0).astype(float)
    R = {"n_days": int(len(y)), "base_win": float(y.mean())}
    for hl in (180, 0):
        mt = 100
        pb = walk_forward_logit(Xb, y, ds, half_life=hl, min_train=mt)
        pf = walk_forward_logit(
            np.column_stack([Xb, Xi]), y, ds, half_life=hl, min_train=mt, C=0.05
        )
        ok = np.isfinite(pb) & np.isfinite(pf)
        ev = {"基準": evaluate_binary(y, pb, ds), "基準+指数": evaluate_binary(y, pf, ds)}
        d, pv = (
            auc_diff_p(y[ok], pf[ok], pb[ok]) if ok.sum() > 100 else (float("nan"), float("nan"))
        )
        # 費用後の効果: 予測の勝ち確率が下位30%の日を見送った時の平均損益・日勝率の変化
        eff = {}
        if ok.sum() > 100:
            thr = np.nanquantile(pf[ok], 0.3)
            keep = ok & (pf > thr)
            eff = {
                "mean_all": float(pnl[ok].mean()),
                "mean_keep": float(pnl[keep].mean()),
                "win_all": float(y[ok].mean()),
                "win_keep": float(y[keep].mean()),
                "n_keep": int(keep.sum()),
                "n_all": int(ok.sum()),
                "rank_corr": float(pd.Series(pf[ok]).corr(pd.Series(pnl[ok]), method="spearman")),
            }
        R[f"hl{hl}"] = {"eval": ev, "auc_gain": d, "p_gain": pv, "skip30": eff}
        a = ev["基準+指数"]["rows"].get("all", {})
        print(
            f"B {lab} hl{hl}: n={a.get('n')} 基準率{y.mean():.2f} AUC基準{ev['基準']['rows'].get('all', {}).get('auc', float('nan')):.3f} 基準+指数{a.get('auc', float('nan')):.3f} 差{d:+.3f} p={pv:.3f} 見送り後 {eff.get('win_all', float('nan')):.3f}->{eff.get('win_keep', float('nan')):.3f} 平均{eff.get('mean_all', float('nan')):+.2f}->{eff.get('mean_keep', float('nan')):+.2f}",
            flush=True,
        )
    res["B"][lab] = R
json.dump(res, open(OUT, "w"), ensure_ascii=False, default=float)
print("done")
