# ruff: noqa: E501
# {
#   "責務": {"groups_similarity": "分類の軸ごとに、『似た値動き』をどれだけ説明するかを実データで測る(群内相関・群間相関・比・差・シルエット・並べ替え検定・前半後半・直近・先行遅行・成績の似方)。動的な群は、過去の窓で決めた群を次の窓で評価する"}
# }
# 使い方: PYTHONPATH=src nice -n 10 python scripts/research/groups_similarity.py [出力のjson]
import json
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, __file__.rsplit("/", 1)[0])
import groups_data as G  # noqa: E402

from fx_trader.groups import dynamic as D  # noqa: E402
from fx_trader.groups.taxonomy import load_default  # noqa: E402

TAX = load_default()
RNG = np.random.default_rng(0)


# {
#   "責務": {"same_matrix": "資産の組が『同じ群』かの行列を返す。単一所属は主な群が同じ、複数所属は1つでも共通ならTrue"},
#   "引数": {"syms": "銘柄の並び", "axis": "軸"}, "戻り値": {"S": "(N,N)の真偽", "lab": "主な群の整数(0=未分類)", "ok": "分類済みの資産の真偽"}
# }
def same_matrix(syms, axis):
    m, names = TAX.membership(syms, axis)
    ok = m.sum(1) > 0
    s = (m @ m.T) > 0
    lab, _ = TAX.labels(syms, axis)
    return s, lab, ok


# {
#   "責務": {"within_between": "相関行列から、群内の平均相関・群間の平均相関・差・比・シルエットを返す"},
#   "引数": {"c": "相関行列", "s": "同じ群の真偽行列", "ok": "対象の資産", "lab": "主な群の整数"},
#   "戻り値": {"stats": "dict(w, b, diff, ratio, sil, n_pairs_w)"}
# }
def within_between(c, s, ok, lab):
    n = len(c)
    off = ~np.eye(n, dtype=bool) & ok[:, None] & ok[None, :] & np.isfinite(c)
    w = c[off & s]
    b = c[off & ~s]
    if len(w) < 1 or len(b) < 1:
        return None
    d = np.sqrt(np.clip((1 - np.nan_to_num(c)) / 2, 0, None))
    sil = []
    for i in np.nonzero(ok & (lab > 0))[0]:
        same = (lab == lab[i]) & ok
        same[i] = False
        if not same.any():
            sil.append(0.0)
            continue
        a = d[i, same].mean()
        bs = [d[i, (lab == g) & ok].mean() for g in np.unique(lab[ok & (lab > 0)]) if g != lab[i]]
        if not bs:
            continue
        bb = min(bs)
        sil.append((bb - a) / max(a, bb, 1e-12))
    return {"w": float(w.mean()), "b": float(b.mean()), "diff": float(w.mean() - b.mean()),
            "ratio": float(w.mean() / b.mean()) if b.mean() > 0.05 else None,
            "sil": float(np.mean(sil)) if sil else None, "n_w": int(len(w) // 2)}  # fmt: skip


# {
#   "責務": {"_corr": "収益の表から相関行列を返す(欠けは対ごとに除く)"}
# }
def _corr(R):
    return (
        np.corrcoef(np.nan_to_num(R - np.nanmean(R, 0)).T)
        if not np.isnan(R).any()
        else pd.DataFrame(R).corr(min_periods=30).values
    )


# {
#   "責務": {"perm_z": "群の名前を並べ替えた時の差の分布と比べ、実際の差のz値と片側のp値を返す"},
#   "引数": {"c": "相関行列", "s": "同じ群の行列", "ok": "対象", "n_perm": "並べ替えの回数"}, "戻り値": {"z": "z値", "p": "p値"}
# }
def perm_z(c, s, ok, n_perm=500):
    idx = np.nonzero(ok)[0]
    cc = c[np.ix_(idx, idx)]
    ss = s[np.ix_(idx, idx)]
    n = len(idx)
    off = ~np.eye(n, dtype=bool) & np.isfinite(cc)

    # {
    #   "責務": {"dif": "同じ群の行列から、群内−群間の平均相関の差を返す"}
    # }
    def dif(sm):
        a, b = cc[off & sm], cc[off & ~sm]
        return a.mean() - b.mean() if len(a) and len(b) else np.nan

    real = dif(ss)
    ds = []
    for _ in range(n_perm):
        p = RNG.permutation(n)
        ds.append(dif(ss[np.ix_(p, p)]))
    ds = np.array(ds)
    ds = ds[np.isfinite(ds)]
    return float((real - ds.mean()) / (ds.std() + 1e-12)), float(
        (1 + (ds >= real).sum()) / (1 + len(ds))
    )


# {
#   "責務": {"leadlag_stats": "群内の先行遅行の非対称(1行遅れ相関の|c1[i,j]-c1[j,i]|の平均)を、群内と群間で比べる。ついでに、群の平均(自分を除く)の1行前→自分の収益の相関を返す"},
#   "引数": {"R": "(行, 資産)", "s": "同じ群の行列", "ok": "対象"}, "戻り値": {"asym_w": "群内", "asym_b": "群間", "grp_lag_corr": "群の1行前の動き→自分の相関"}
# }
def leadlag_stats(R, s, ok):
    X = np.nan_to_num(R)
    a, b = X[:-1], X[1:]
    a = (a - a.mean(0)) / (a.std(0) + 1e-12)
    b = (b - b.mean(0)) / (b.std(0) + 1e-12)
    c1 = a.T @ b / len(a)
    asym = np.abs(c1 - c1.T)
    n = len(s)
    off = ~np.eye(n, dtype=bool) & ok[:, None] & ok[None, :]
    aw, ab = asym[off & s], asym[off & ~s]
    xs, ys = [], []
    for i in np.nonzero(ok)[0]:
        mates = s[i] & ok
        mates[i] = False
        if mates.sum() == 0:
            continue
        g = X[:, mates].mean(1)
        xs.append(g[:-1])
        ys.append(X[1:, i])
    gl = float(np.corrcoef(np.concatenate(xs), np.concatenate(ys))[0, 1]) if xs else None
    return (float(aw.mean()) if len(aw) else None, float(ab.mean()) if len(ab) else None, gl)


# {
#   "責務": {"static_axis_table": "パネルの全軸について、静的な分類の説明力を表にする(全期間・前半・後半・直近)"},
#   "引数": {"name": "パネルの名前", "R": "(行, 資産)の収益", "syms": "銘柄", "recent": "直近の行数"}, "戻り値": {"rows": "軸ごとのdictの一覧"}
# }
def static_axis_table(name, R, syms, recent):
    rows = []
    half = len(R) // 2
    parts = {"all": R, "h1": R[:half], "h2": R[half:], "recent": R[-recent:]}
    cs = {k: _corr(v) for k, v in parts.items()}
    for axis in TAX.axes:
        s, lab, ok = same_matrix(syms, axis)
        if ok.sum() < 3:
            continue
        # 2人以上の群が2つ以上、または群間の組があること
        sizes = np.bincount(lab[ok & (lab > 0)])
        if (sizes >= 2).sum() < 1 or len(set(lab[ok])) < 2:
            continue
        wb = within_between(cs["all"], s, ok, lab)
        if wb is None:
            continue
        z, p = perm_z(cs["all"], s, ok)
        row = {
            "panel": name,
            "axis": axis,
            "n": int(ok.sum()),
            "groups": int((sizes >= 1).sum()),
            **wb,
            "z": z,
            "p": p,
        }
        for k in ("h1", "h2", "recent"):
            w2 = within_between(cs[k], s, ok, lab)
            row[f"diff_{k}"] = None if w2 is None else w2["diff"]
        aw, ab, gl = leadlag_stats(R, s, ok)
        row.update(asym_w=aw, asym_b=ab, grp_lag_corr=gl)
        rows.append(row)
    return rows


# {
#   "責務": {"dynamic_forward_table": "動的な群(過去の窓で決める)と、静的な群を、同じ『次の窓』で評価する。再計算日ごとに、群内−群間の平均相関を測り、平均する"},
#   "引数": {"name": "パネル", "R": "収益", "syms": "銘柄", "window": "過去の窓", "fwd": "評価する次の窓", "every": "再計算の間隔", "side": "kindごとの補助"},
#   "戻り値": {"rows": "kindごとのdict"}
# }
def dynamic_forward_table(
    name, R, syms, window, fwd, every, kinds=("cluster", "beta", "vol", "lead", "trend"), side=None
):
    rows = []
    T = len(R)
    mk = np.nanmean(R, axis=1)
    cfg = {
        "cluster": dict(n_bands=3),
        "beta": dict(n_bands=3, side=mk),
        "vol": dict(n_bands=3),
        "lead": dict(n_bands=3),
        "trend": dict(n_bands=3, q=5),
    }
    for kind in kinds:
        lab = D.dynamic_labels(kind, R, window=window, every=every, **cfg[kind])
        diffs, sils = [], []
        for t in range(window, T - fwd, every):
            l = lab[t].astype(int)
            ok = l > 0
            if ok.sum() < 3 or len(set(l[ok])) < 2:
                continue
            c = _corr(R[t : t + fwd])
            s = (l[:, None] == l[None, :]) & ok[:, None] & ok[None, :]
            wb = within_between(c, s, ok, l)
            if wb:
                diffs.append(wb["diff"])
                if wb["sil"] is not None:
                    sils.append(wb["sil"])
        if diffs:
            dd = np.array(diffs)
            rows.append({"panel": name, "axis": f"dyn_{kind}", "n_dates": len(dd), "diff": float(dd.mean()), "se": float(dd.std() / np.sqrt(len(dd))), "sil": float(np.mean(sils)) if sils else None,
                         "diff_h1": float(dd[: len(dd) // 2].mean()), "diff_h2": float(dd[len(dd) // 2 :].mean()), "diff_recent": float(dd[-max(len(dd) // 4, 1) :].mean())})  # fmt: skip
    # 静的な群を、同じ評価(次の窓)で
    for axis in TAX.axes:
        s, lab, ok = same_matrix(syms, axis)
        sizes = np.bincount(lab[ok & (lab > 0)]) if ok.any() else np.array([0])
        if ok.sum() < 3 or (sizes >= 2).sum() < 1 or len(set(lab[ok])) < 2:
            continue
        diffs = []
        for t in range(window, T - fwd, every):
            wb = within_between(_corr(R[t : t + fwd]), s, ok, lab)
            if wb:
                diffs.append(wb["diff"])
        if diffs:
            dd = np.array(diffs)
            rows.append({"panel": name, "axis": axis, "n_dates": len(dd), "diff": float(dd.mean()), "se": float(dd.std() / np.sqrt(len(dd))), "sil": None,
                         "diff_h1": float(dd[: len(dd) // 2].mean()), "diff_h2": float(dd[len(dd) // 2 :].mean()), "diff_recent": float(dd[-max(len(dd) // 4, 1) :].mean())})  # fmt: skip
    return rows


# パネルを作る
# {
#   "責務": {"panels": "通貨・暗号資産・円クロス・資産をまたぐ日次と週次のパネルを作る"}
# }
def panels():
    out = {}
    ccy = G.ecb_currency_returns()
    ccy = ccy[ccy.index >= "2012-01-01"].dropna()
    out["ccy_daily_ecb"] = (
        ccy.values,
        list(ccy.columns),
        dict(recent=500, window=250, fwd=120, every=20),
    )
    ts, lp = G.hourly_prices(["BTC", "ETH", "SOL", "XRP", "DOGE", "LTC"])
    ok = np.isfinite(lp).all(1)
    r = np.diff(lp[ok], axis=0)
    t_ok = ts[ok][1:]
    keep = np.diff(ts[ok]) == 3_600_000
    r = r[keep]
    out["crypto_hourly"] = (
        r,
        ["BTC", "ETH", "SOL", "XRP", "DOGE", "LTC"],
        dict(recent=24 * 365, window=24 * 60, fwd=24 * 30, every=24 * 7),
    )
    # 5分足から、円クロスの時間足
    ts2, lp2 = G.hourly_prices(["USD_JPY", "EUR_JPY", "GBP_JPY", "AUD_JPY", "CAD_JPY", "NZD_JPY"])
    ok2 = np.isfinite(lp2).all(1)
    keep2 = np.diff(ts2[ok2]) == 3_600_000
    r2 = np.diff(lp2[ok2], axis=0)[keep2]
    out["fxjpy_hourly"] = (
        r2,
        ["USD_JPY", "EUR_JPY", "GBP_JPY", "AUD_JPY", "CAD_JPY", "NZD_JPY"],
        dict(recent=24 * 365, window=24 * 60, fwd=24 * 30, every=24 * 7),
    )
    # 資産をまたぐ日足・週足(2023-09以降の共通期間)
    cols = {}
    for c in ccy.columns:
        cols[c] = ccy[c].cumsum()
    for sym in [
        "1321.T",
        "1306.T",
        "7203.T",
        "6758.T",
        "9984.T",
        "8306.T",
        "SPY",
        "QQQ",
        "IWM",
        "AAPL",
        "MSFT",
        "NVDA",
        "^GSPC",
        "^IXIC",
        "^N225",
        "^VIX",
        "^TNX",
        "DX-Y.NYB",
        "GC=F",
        "CL=F",
    ]:
        cols[sym] = np.log(G.yahoo_daily(sym))
    cr = pd.DataFrame(
        lp[ok][:, :],
        index=pd.to_datetime(ts[ok], unit="ms"),
        columns=["BTC", "ETH", "SOL", "XRP", "DOGE", "LTC"],
    )
    crd = cr.resample("1D").last()
    for c in crd.columns:
        cols[c] = crd[c]
    df = pd.DataFrame(cols)
    df = df[df.index >= "2023-09-01"]
    df = df[df.index.dayofweek < 5]
    dret = df.diff().iloc[1:]
    dret = dret.loc[:, dret.notna().mean() > 0.8]
    dret = dret.fillna(0.0)
    out["cross_daily"] = (
        dret.values,
        list(dret.columns),
        dict(recent=250, window=250, fwd=120, every=20),
    )
    w = df.resample("W-FRI").last().ffill().diff().iloc[1:]
    w = w.loc[:, w.notna().mean() > 0.8].fillna(0.0)
    out["cross_weekly"] = (w.values, list(w.columns), dict(recent=52, window=52, fwd=26, every=4))
    return out


# {
#   "責務": {"stream_similarity": "流れ(予測の日損益)の成績の似方を、軸ごとに測る。同じ手法・時間幅の別銘柄の流れの日損益の相関を、同じ群と違う群で比べる"},
#   "引数": {"path": "流れのCSV"}, "戻り値": {"rows": "軸ごとのdict"}
# }
def stream_similarity(path, label):
    df = pd.read_csv(path)
    wide = df.pivot_table(index="day", columns="stream", values="pnl_bp", aggfunc="sum")
    names = list(wide.columns)
    from fx_trader.groups.pooling import symbol_of_stream

    sym = {n: symbol_of_stream(n, TAX) for n in names}
    pre = {n: n.rsplit(":", 1)[0] for n in names}
    rows = []
    for axis in TAX.axes:
        w, b = [], []
        for i, a in enumerate(names):
            for c in names[i + 1 :]:
                if pre[a] != pre[c] or sym[a] is None or sym[c] is None or sym[a] == sym[c]:
                    continue
                if TAX.normalize(sym[a]) == TAX.normalize(sym[c]):
                    continue
                ga, gc = set(TAX.groups_of(sym[a], axis)), set(TAX.groups_of(sym[c], axis))
                if not ga or not gc:
                    continue
                x = wide[[a, c]].dropna()
                if len(x) < 100:
                    continue
                cc = float(np.corrcoef(x.iloc[:, 0], x.iloc[:, 1])[0, 1])
                (w if ga & gc else b).append(cc)
        if w and b:
            rows.append(
                {
                    "set": label,
                    "axis": axis,
                    "pairs_w": len(w),
                    "pairs_b": len(b),
                    "corr_w": float(np.mean(w)),
                    "corr_b": float(np.mean(b)),
                    "diff": float(np.mean(w) - np.mean(b)),
                }
            )
    return rows


if __name__ == "__main__":
    out = {"static": [], "dynamic": [], "streams": []}
    for name, (R, syms, cfg) in panels().items():
        print(name, R.shape, flush=True)
        out["static"] += static_axis_table(name, R, syms, cfg["recent"])
        out["dynamic"] += dynamic_forward_table(
            name, R, syms, cfg["window"], cfg["fwd"], cfg["every"]
        )
    out["streams"] += stream_similarity(
        G.ROOT + "/data/streams_method_improved_2026-12.csv", "improved48"
    )
    json.dump(
        out,
        open(sys.argv[1] if len(sys.argv) > 1 else G.CACHE + "similarity.json", "w"),
        ensure_ascii=False,
        indent=1,
    )
    print("done")
