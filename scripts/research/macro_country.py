import warnings

warnings.filterwarnings("ignore")
# 国・通貨ごとの大型株が、通貨・暗号資産の収益を先行/説明するかの全件走査、集中度、イベント、翌日の向きの歩進予測
# 使い方: PYTHONPATH=src nice -n 10 python macro_country.py 作業DB 出力JSON
import json
import sqlite3
import sys
from pathlib import Path

import numpy as np

from fx_trader.macro_context.breadth import MEGA, return_matrix
from fx_trader.macro_context.country import bh, event_effect, lag_table, pair_arrays, ret_by_date
from fx_trader.macro_context.panel import load_panel
from fx_trader.macro_context.timing import asof_value, date_to_day
from fx_trader.macro_context.universe import COUNTRY, JP_TOP, US_TOP
from fx_trader.macro_context.walkforward import auc, evaluate_binary, walk_forward_logit

DB, OUT = Path(sys.argv[1]), sys.argv[2]
LAG = (
    int(sys.argv[3]) if len(sys.argv) > 3 else 1
)  # 向きの予測に使う株の遅れ(日)。2は、日付のずれの対照
panel = load_panel(DB)
con = sqlite3.connect("/home/user/fx-trader/data/external.sqlite3")
for nm, sid in (("BTC", "BTC-USD_close"), ("ETH", "ETH-USD_close")):
    rows = con.execute(
        "select date, value from series where source='coinbase' and series_id=? order by date",
        (sid,),
    ).fetchall()
    panel[f"{nm}-USD"] = (
        date_to_day([r[0] for r in rows]),
        np.array([r[1] for r in rows], dtype=float),
    )
FX = sorted({c["fx"] for c in COUNTRY.values() if c["fx"] in panel} | {"BTC-USD", "ETH-USD"})
SRC = sorted(
    s
    for s in panel
    if not s.endswith("=X")
    and s not in ("BTC-USD", "ETH-USD")
    and not s.startswith("^V")
    and s not in ("^MOVE", "^SKEW")
)
print("通貨・暗号", FX, "株・指数", len(SRC), flush=True)
ret = {s: ret_by_date(*panel[s]) for s in panel}
res: dict = {"fx": FX, "n_src": len(SRC)}

# (1) 全件走査
rows = []
for f in FX:
    for s in SRC:
        t = lag_table(ret[s], ret[f])
        if t:
            rows.append({"src": s, "tgt": f, **t})
q1 = bh([r["p1"] for r in rows])
qg = bh([r["granger_p"] for r in rows])
qr = bh([r["prev"] for r in rows])
for r, a, b, c in zip(rows, q1, qg, qr, strict=True):
    r["q1"], r["qg"], r["qrev"] = float(a), float(b), float(c)
# 前半・後半・直近365日でも符号が同じで、補正後に有意なものだけを『残った関係』とする
for r in rows:
    r["stable"] = bool(
        r["q1"] < 0.05
        and np.sign(r["c1_h1"]) == np.sign(r["c1_h2"]) == np.sign(r["c1_r365"]) == np.sign(r["c1"])
    )
res["scan"] = rows
print(
    "走査",
    len(rows),
    "組。BH補正後p<0.05(遅れ1):",
    sum(r["q1"] < 0.05 for r in rows),
    " Granger:",
    sum(r["qg"] < 0.05 for r in rows),
    " 前半後半直近も同符号:",
    sum(r["stable"] for r in rows),
    flush=True,
)
for r in sorted(rows, key=lambda r: r["p1"])[:15]:
    print(
        f"  {r['src']}→{r['tgt']}: 遅れ1相関{r['c1']:+.3f}(q={r['q1']:.3f}) 同日{r['c0']:+.3f} Granger q={r['qg']:.3f} 前半{r['c1_h1']:+.3f} 後半{r['c1_h2']:+.3f} 直近{r['c1_r365']:+.3f} 逆向き{r['crev']:+.3f}",
        flush=True,
    )
print("  国ごとの自国の株:", flush=True)
own = []
for ccy, sp in COUNTRY.items():
    for s in sp["stocks"] + [sp["index"]]:
        for r in rows:
            if r["src"] == s and r["tgt"] == sp["fx"]:
                own.append(r)
                print(
                    f"   {ccy} {s}→{sp['fx']}: 同日{r['c0']:+.3f} 遅れ1{r['c1']:+.3f}(q={r['q1']:.2f}) 逆{r['crev']:+.3f} 前半{r['c1_h1']:+.3f} 後半{r['c1_h2']:+.3f}",
                    flush=True,
                )
res["own"] = own

# (2) 集中度: 上位3銘柄が指数の動きをどれだけ説明するか(直前60観測の相関)と、関係の強さ
conc = {}
for tag, names, mega, idx, fxs in (
    ("US", US_TOP, MEGA, "^IXIC", ["BTC-USD", "ETH-USD", "USDJPY=X"]),
    ("JP", JP_TOP, ("6758.T", "7203.T", "9984.T"), "^N225", ["USDJPY=X"]),
):
    d, m, nm = return_matrix(panel, names)
    if not len(d):
        continue
    mi = [nm.index(x) for x in mega if x in nm]
    eq = np.nanmean(m, axis=1)
    mg = np.nanmean(m[:, mi], axis=1)
    C = np.full(len(d), np.nan)
    for i in range(60, len(d)):
        a, b = eq[i - 60 : i], mg[i - 60 : i]
        k = np.isfinite(a) & np.isfinite(b)
        if k.sum() > 40:
            C[i] = np.corrcoef(a[k], b[k])[0, 1]
    q = np.full(len(d), 0)
    for i in range(250, len(d)):
        h = C[i - 250 : i]
        h = h[np.isfinite(h)]
        if len(h) > 100 and np.isfinite(C[i]):
            a1, a2 = np.quantile(h, [1 / 3, 2 / 3])
            q[i] = 1 if C[i] <= a1 else 2 if C[i] <= a2 else 3
    for f in fxs:
        if f not in ret:
            continue
        out = {}
        for k, nmq in ((1, "集中度低"), (3, "集中度高")):
            sel = q == k
            for lag in (0, 1):
                x, y, dd = pair_arrays(
                    (d, np.where(np.isin(np.arange(len(d)), np.where(sel)[0]), eq, np.nan)),
                    ret[f],
                    lag,
                )
                out[f"{nmq}/遅れ{lag}/等重み指数"] = [
                    int(len(x)),
                    float(np.corrcoef(x, y)[0, 1]) if len(x) > 50 else None,
                ]
                x, y, dd = pair_arrays((d, np.where(sel, mg, np.nan)), ret[f], lag)
                out[f"{nmq}/遅れ{lag}/上位3"] = [
                    int(len(x)),
                    float(np.corrcoef(x, y)[0, 1]) if len(x) > 50 else None,
                ]
        conc[f"{tag}→{f}"] = out
        print("集中度", tag, f, json.dumps(out, ensure_ascii=False), flush=True)
res["concentration"] = conc

# (3) 大きな動きの日の翌観測
ev = []
cands = (
    [(s, c["fx"]) for c in COUNTRY.values() for s in c["stocks"]]
    + [(s, "BTC-USD") for s in ("COIN", "MSTR", "MARA", "RIOT", "NVDA", "IBIT")]
    + [(s, "ETH-USD") for s in ("COIN", "NVDA")]
    + [(s, "USDJPY=X") for s in ("NVDA", "AAPL", "MSFT")]
)
for s, f in cands:
    if s in ret and f in ret:
        e = event_effect(ret[s], ret[f])
        if e:
            ev.append({"src": s, "tgt": f, **e})
for a, b in zip(ev, bh([e["p_abs"] for e in ev]), strict=True):
    a["q_abs"] = float(b)
for a, b in zip(ev, bh([e["p_signed"] for e in ev]), strict=True):
    a["q_signed"] = float(b)
res["events"] = ev
for e in sorted(ev, key=lambda e: e["p_abs"])[:12]:
    print(
        f"  事象 {e['src']}→{e['tgt']}: {e['events']}件 翌観測の|収益|が通常の{e['abs_ratio']:.2f}倍(p={e['p_abs']:.3f},q={e['q_abs']:.2f}) 向きに沿った平均{e['signed_mean'] * 1e4:+.1f}bp(p={e['p_signed']:.3f})",
        flush=True,
    )

# (4) 翌日の向き(通貨・暗号の収益の符号)の歩進予測: 基準(前日の自分の収益・曜日) 対 +自国の株+米国の主要特徴
dirres = {}
for ccy, sp in COUNTRY.items():
    f = sp["fx"]
    if f not in ret:
        continue
    d, r = ret[f]
    k = np.isfinite(r)
    d, r = d[k], r[k]
    prev = np.r_[np.nan, r[:-1]]
    wd = (d + 3) % 7
    Xb = np.column_stack([prev, (wd == 0).astype(float)])
    cols = []
    for s in sp["stocks"] + [sp["index"]] + ["^GSPC", "^IXIC", "NVDA"]:
        if s in panel:
            v, _ = asof_value(ret[s][0], ret[s][1], d, lag=LAG)
            cols.append(v)
    if not cols:
        continue
    X = np.column_stack([Xb, *cols])
    y = (r > 0).astype(float)
    pb = walk_forward_logit(Xb, y, d, half_life=180, min_train=500)
    pf = walk_forward_logit(X, y, d, half_life=180, min_train=500, C=0.05)
    ok = np.isfinite(pb) & np.isfinite(pf)
    if ok.sum() < 300:
        continue
    eb, ef = evaluate_binary(y, pb, d), evaluate_binary(y, pf, d)
    dirres[ccy] = {
        "base": eb,
        "full": ef,
        "auc_base": auc(y[ok], pb[ok]),
        "auc_full": auc(y[ok], pf[ok]),
    }
    print(
        f"向き {ccy}({f}) n={ok.sum()} AUC 基準{dirres[ccy]['auc_base']:.3f} +株{dirres[ccy]['auc_full']:.3f} 前半{ef['rows']['h1']['auc']:.3f} 後半{ef['rows']['h2']['auc']:.3f} 直近365 {ef['rows'].get('r365', {}).get('auc', float('nan')):.3f} p(shift)={ef['p_shift']:.3f}",
        flush=True,
    )
res["direction"] = dirres
json.dump(res, open(OUT, "w"), ensure_ascii=False, default=float)
print("done")
