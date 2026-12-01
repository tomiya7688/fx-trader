# ruff: noqa: E501, B007
# 試行・流れの家族に、過学習と多重検定の手法(DSR/PSR/MinTRL/PBO/Reality Check/SPA/Romano-Wolf/FDR/HLZ)を当てる
# 家族: (A) trialsの学習96件の日損益、(B) 先行遅行の仕様の格子(自前の採取日)、(C) 為替・暗号資産の流れ20本、(D) 端の流れ(edge)
# 全期間の判定と、未来を使わない逐次(四半期ごとに直近の成績で選ぶ・年末までのデータだけで検定)を並べる
# 使い方: python stat_apply_trials.py 出力JSON [edge流れCSV] [cr_fx流れCSV]
import json
import sqlite3
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from fx_trader.analysis import inference_overfit as io  # noqa: E402
from fx_trader.integration.metrics import wilson  # noqa: E402
from fx_trader.integration.streams import load_streams, trading_day  # noqa: E402

OUT = Path(sys.argv[1])
EDGE = sys.argv[2] if len(sys.argv) > 2 else None
CRFX = sys.argv[3] if len(sys.argv) > 3 else None
B = 1000


def series_stats(x):
    """稼働日(損益が0でない日)だけの、シャープ・歪度・尖度・PSR・HAC検定"""
    a = x[x != 0]
    if len(a) < 10 or a.std() == 0:
        return None
    sk, ku = io.moments(a)
    sr = io.sharpe_ratio(a)
    h = io.hac_tstat(a)
    lo, hi = wilson(int((a > 0).sum()), len(a))
    return {"n": int(len(a)), "sr": sr, "skew": sk, "kurt": ku, "psr0": io.psr(sr, 0.0, len(a), sk, ku),
            "mintrl": io.min_track_record_length(sr, 0.0, sk, ku), "t_hac": h["t"],
            "p_one": h["p_one_sided"], "win": float((a > 0).mean()), "win_lo": lo}  # fmt: skip


def family(m, names, label, trial_counts, cscv_s=16, b=B):
    """行列m(日×流れ)の、全期間での多重検定の一式"""
    k = m.shape[1]
    st = [series_stats(m[:, j]) for j in range(k)]
    ok = [j for j in range(k) if st[j]]
    srs = np.array([st[j]["sr"] for j in ok])
    var_sr = float(np.var(srs, ddof=1)) if len(srs) > 1 else 0.0
    p = np.array([st[j]["p_one"] for j in ok])
    bh, by, ho, bo = (
        io.benjamini_hochberg(p),
        io.benjamini_yekutieli(p),
        io.holm(p),
        io.bonferroni(p),
    )
    mm = m[:, ok]
    rc = io.whites_reality_check(mm, b)
    spa = io.hansen_spa(mm, b)
    rw = io.romano_wolf(mm, b)
    pbo = io.cscv_pbo(mm, cscv_s) if mm.shape[0] >= cscv_s * 2 and mm.shape[1] >= 2 else None
    rows = []
    for i, j in enumerate(ok):
        s = st[j]
        r = {
            "name": names[j],
            **{kk: s[kk] for kk in ("n", "sr", "win", "win_lo", "psr0", "mintrl", "t_hac")},
        }
        r["p_one"] = float(p[i])
        r["bh"], r["by"], r["holm"] = (
            bool(bh["reject"][i]),
            bool(by["reject"][i]),
            bool(ho["reject"][i]),
        )
        r["rw_p"] = float(rw["adj_p"][i])
        for nt in trial_counts:
            r[f"dsr_N{nt}"] = io.dsr(s["sr"], nt, var_sr, s["n"], s["skew"], s["kurt"])
        r["hlz_bhy_haircut"] = io.hlz_haircut(p, i, s["sr"], "bhy")["haircut"]
        rows.append(r)
    rows.sort(key=lambda r: -r["sr"])
    res = {"label": label, "k": k, "k_valid": len(ok), "days": int(m.shape[0]), "var_sr": var_sr,
           "emax_sr": {str(nt): io.expected_max_sharpe(nt, var_sr) for nt in trial_counts},
           "reality_check_p": rc["p"], "spa_p": {kk: spa[kk] for kk in ("p_lower", "p_consistent", "p_upper")},
           "n_reject": {"bh": int(bh["reject"].sum()), "by": int(by["reject"].sum()), "holm": int(ho["reject"].sum()),
                        "bonferroni": int(bo["reject"].sum()), "rw_5pct": int((rw["adj_p"] < 0.05).sum())},
           "pbo": None if pbo is None else {kk: pbo[kk] for kk in ("pbo", "is_oos_slope", "prob_loss", "median_oos_of_best")},
           "rows": rows}  # fmt: skip
    return res


def walk_forward(m, names, step=91, look=365, min_active=40):
    """未来を使わない逐次: step日ごとに、直前look日のシャープ最大の流れを選び、次のstep日を使う"""
    t, k = m.shape
    oos, picks = [], []
    for s in range(look, t - step + 1, step):
        past = m[s - look : s]
        best, bs = None, -9
        for j in range(k):
            a = past[:, j][past[:, j] != 0]
            if len(a) >= min_active and a.std() > 0:
                sr = a.mean() / a.std(ddof=1)
                if sr > bs:
                    best, bs = j, sr
        if best is None:
            continue
        oos.append(m[s : s + step, best])
        picks.append(names[best])
    if not oos:
        return None
    x = np.concatenate(oos)
    st = series_stats(x)
    a = x[x != 0]
    return {"picks": len(picks), "distinct": len(set(picks)), "stat": st,
            "mean": float(a.mean()) if len(a) else 0.0, "total": float(x.sum())}  # fmt: skip


def expanding_tests(m, ends, b=300):
    """年末までのデータだけで、Reality Check/SPA/Romano-Wolfを繰り返す(逐次の判定の推移)"""
    out = []
    for e in ends:
        mm = m[:e]
        keep = [j for j in range(mm.shape[1]) if (mm[:, j] != 0).sum() >= 30 and mm[:, j].std() > 0]
        if len(keep) < 3 or e < 200:
            continue
        x = mm[:, keep]
        out.append({"end_index": int(e), "k": len(keep), "rc_p": io.whites_reality_check(x, b)["p"],
                    "spa_p": io.hansen_spa(x, b)["p_consistent"], "rw_min_adj_p": float(io.romano_wolf(x, b)["adj_p"].min())})  # fmt: skip
    return out


def matrix_from_streams(streams, day_min=None):
    first = min(int(s.days[0]) for s in streams) if day_min is None else day_min
    last = max(int(s.days[-1]) for s in streams)
    m = np.zeros((last - first + 1, len(streams)))
    for j, s in enumerate(streams):
        keep = s.days >= first
        m[s.days[keep] - first, j] = s.pnl_bp[keep]
    return m, first


results = {}

# (A) trialsの学習96件
con = sqlite3.connect(f"file:{ROOT / 'data' / 'fx_trader.sqlite3'}?mode=ro", uri=True, timeout=60)
rows = [(r[0], json.loads(r[1])) for r in con.execute("select id, record from trials")]
kinds = {}
for _, r in rows:
    kinds[f"{r['kind']}:{r['status']}"] = kinds.get(f"{r['kind']}:{r['status']}", 0) + 1
results["trial_kinds"] = kinds
series, names, meta = [], [], []
for tid, r in rows:
    if r["kind"] != "train" or r["status"] != "ok":
        continue
    d = r["results"]["daily"]["daily"]
    a = np.array(d, dtype=float)
    series.append((a[:, 0].astype(int), a[:, 1] * 1e4))  # 収益率をbpに直す
    names.append(f"{r['symbol']}_{r['horizon_min']}_{r['method']}_#{tid}")
    meta.append({"id": tid, "symbol": r["symbol"], "h": r["horizon_min"], "method": r["method"],
                 "adopted": bool(r["adopted"]), "guard_trials": r["results"].get("guard", {}).get("trial_count")})  # fmt: skip
first = min(s[0][0] for s in series)
last = max(s[0][-1] for s in series)
ma = np.zeros((last - first + 1, len(series)))
for j, (dd, pp) in enumerate(series):
    ma[dd - first, j] = pp
ca = family(ma, names, "A: trials 学習96件(日損益、bp)", [96, 121, 252, 500])
ca["adopted_by_guard"] = int(sum(m["adopted"] for m in meta))
ca["by_symbol_mean_sr"] = {}
for sym in sorted({m["symbol"] for m in meta}):
    idx = [j for j, m in enumerate(meta) if m["symbol"] == sym]
    v = [series_stats(ma[:, j]) for j in idx]
    v = [x["sr"] for x in v if x]
    ca["by_symbol_mean_sr"][sym] = {
        "n": len(idx),
        "mean_sr": float(np.mean(v)),
        "max_sr": float(np.max(v)),
    }
ca["walk_forward"] = walk_forward(ma, names)
ends = [
    int(np.searchsorted(np.arange(first, last + 1), x)) for x in range(first + 365, last, 365)
] + [len(ma)]
ca["expanding"] = expanding_tests(ma, ends)
results["A_trials"] = ca

# (B) 先行遅行の仕様の格子(自前の採取日)
tr = ROOT / "data" / "stat_methods" / "hy_trades.csv"
if tr.exists() and len(list((ROOT / "data" / "stat_methods" / "hy").glob("*.npz"))) >= 45:
    import pandas as pd

    df = pd.read_csv(tr)
    df["day"] = trading_day((df.ts_s * 1000).astype("int64").values)
    days = np.sort(df.day.unique())
    keys, cols = [], []
    for (sym, w, thr, hold, lag), g in df.groupby(["sym", "w", "thr", "hold", "lag"]):
        keys.append(f"{sym}_w{w}_k{thr:g}_h{hold}_d{lag}")
        v = np.zeros(len(days))
        s = g.groupby("day").pnl_bp.sum()
        v[np.searchsorted(days, s.index.values)] = s.values
        cols.append(v)
    mb = np.column_stack(cols)
    cnt = df.groupby(["sym", "w", "thr", "hold", "lag"]).size()
    cb = family(
        mb, keys, "B: 先行遅行の仕様の格子(採取日のみ、手数料0)", [len(keys), 121, 500], cscv_s=8
    )
    # 手数料往復2bpを引いた版(取引数で差し引く)
    mb2 = []
    for (sym, w, thr, hold, lag), g in df.groupby(["sym", "w", "thr", "hold", "lag"]):
        v = np.zeros(len(days))
        s = (g.pnl_bp - 2.0).groupby(g.day).sum()
        v[np.searchsorted(days, s.index.values)] = s.values
        mb2.append(v)
    cb2 = family(
        np.column_stack(mb2), keys, "B2: 同、手数料往復2bpを引く", [len(keys), 121, 500], cscv_s=8
    )
    cb["sampled_days"] = int(len(days))
    cb["fee2"] = {k: cb2[k] for k in ("reality_check_p", "spa_p", "n_reject", "pbo")}
    cb["fee2"]["top"] = cb2["rows"][:5]
    cb["trades_total"] = int(len(df))
    cb["spec_row"] = [
        r
        for r in cb["rows"]
        if r["name"].endswith("w10_k3_h30_d1") or r["name"].endswith("w10_k3_h30_d3")
    ]
    results["B_leadlag_grid"] = cb
    np.savez_compressed(
        ROOT / "data" / "stat_methods" / "leadlag_grid_matrix.npz",
        m=mb,
        days=days,
        keys=np.array(keys),
    )
    cnts = {
        k: int(v)
        for k, v in zip(
            [f"{a}_w{b}_k{c:g}_h{d}_d{e}" for a, b, c, d, e in cnt.index], cnt.values, strict=True
        )
    }
    results["B_trade_counts_spec"] = {k: v for k, v in cnts.items() if "_w10_k3_h30_" in k}

# (C) 為替・暗号資産の流れ20本、(D) 端の流れ
if CRFX:
    ss = load_streams(CRFX)
    mc, f0 = matrix_from_streams(ss, 19200)
    cc = family(mc, [s.name for s in ss], "C: 為替・暗号資産20本(2022-07以降、bp)", [20, 121, 500])
    cc["walk_forward"] = walk_forward(mc, [s.name for s in ss], 91, 365, 20)
    results["C_cr_fx"] = cc
if EDGE:
    ss = [s for s in load_streams(EDGE)]
    md, f1 = matrix_from_streams(ss, 17000)
    results["D_edge"] = family(
        md, [s.name for s in ss], "D: edge流れ(dev/full/wf、2016以降)", [len(ss), 121, 500]
    )

OUT.write_text(json.dumps(results, ensure_ascii=False, indent=1, default=float))
for key, v in results.items():
    if isinstance(v, dict) and "rows" in v:
        print(
            key,
            v["label"],
            "k=",
            v["k_valid"],
            "days=",
            v["days"],
            "var_sr=",
            round(v["var_sr"], 5),
        )
        print(
            "  RC p=",
            round(v["reality_check_p"], 3),
            "SPA",
            {a: round(b, 3) for a, b in v["spa_p"].items()},
            "PBO",
            v["pbo"],
        )
        print("  reject", v["n_reject"], "emax", {a: round(b, 3) for a, b in v["emax_sr"].items()})
        for r in v["rows"][:6]:
            dk = [k for k in r if k.startswith("dsr_N")]
            print(
                "   ",
                r["name"],
                f"SR={r['sr']:.3f} n={r['n']} win={r['win']:.2f} psr={r['psr0']:.3f}",
                " ".join(f"{k}={r[k]:.3f}" for k in dk),
                f"rw={r['rw_p']:.3f} bh={r['bh']} by={r['by']}",
            )
        if v.get("walk_forward"):
            print(
                "  WF",
                {a: v["walk_forward"][a] for a in ("picks", "distinct", "mean")},
                "psr0",
                v["walk_forward"]["stat"] and round(v["walk_forward"]["stat"]["psr0"], 3),
                "win",
                v["walk_forward"]["stat"] and round(v["walk_forward"]["stat"]["win"], 3),
            )
        if v.get("expanding"):
            print(
                "  expanding",
                [
                    (e["k"], round(e["rc_p"], 2), round(e["spa_p"], 2), round(e["rw_min_adj_p"], 2))
                    for e in v["expanding"]
                ],
            )
