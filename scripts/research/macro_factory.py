# {
#   "責務": {"macro_factory": "外部要因と価格の状態から、水準・速さ・加速・荒れ方・直近高安からの距離・傾き・外れ値の回数など約10種類の指標を大量に作り、8つの軸(向き・荒さ・値幅・上振れ・下振れ・窓開け・荒さの変化)への効きを測る。偶然の水準は、目的変数を循環でずらした帰無で測る"},
#   "補足": [
#     "疑う点: (1)ピアソン相関は厚い裾に弱い→順位で測る (2)BHは相関する指標に甘い→帰無の循環ずらしで偶然の通過数を実測する (3)VIXなどは自分の荒さの代理→荒さの履歴を除いた残差でも測る(--resid) (4)似た指標の重複→系列×変換の種類を数える",
#     "特徴は1日遅らせ済み(load_external)。価格の状態はその日の終値までで作る。目的変数は翌日以降。2026-08-29以降は使わない",
#     "合格(strict): 発見でBH通過、確認で同じ向きかつ|t|>=2、直近で同じ向き。帰無は目的変数を300日以上ずらして同じ処理を3回",
#     "使い方: .venv/Scripts/python.exe scripts/research/macro_factory.py --group fx|crypto [--resid]。結果 results/layers/macro_factory_{group}.json"
#   ]
# }
import argparse
import json
from math import erfc, sqrt
from pathlib import Path

import numpy as np
import pandas as pd

from catalog_run import load_daily
from fx_trader.analysis.inference_overfit import benjamini_hochberg
from macro_map import SPLIT, load_external

OUT = Path(__file__).resolve().parents[2] / "results" / "layers"
AXES = ("dir1", "dir5", "abs1", "range1", "up1", "dn1", "gap1", "dvol5")
LAG = {"dir5": 10, "dvol5": 10}


# {
#   "責務": {"transforms": "1本の系列から10種類の指標を作る"},
#   "引数": {"x": "日次の系列(すでに1日遅らせ済み)", "name": "系列名"},
#   "戻り値": {"cols": "指標名→系列の辞書"}
# }
def transforms(x: pd.Series, name: str) -> dict:
    d1 = x.diff()
    sd = d1.rolling(252, min_periods=120).std()
    sd = sd.where(sd > 0)
    z = lambda k: x.diff(k) / (sd * np.sqrt(k))  # noqa: E731
    d5z = z(5)
    s20 = d1.rolling(20).std()
    s120 = d1.rolling(120, min_periods=60).std()
    lvl_sd = x.rolling(60, min_periods=30).std().where(lambda s: s > 0)
    return {
        f"{name}|pr": x.rolling(504, min_periods=200).rank(pct=True),
        f"{name}|d1": z(1),
        f"{name}|d5": d5z,
        f"{name}|d20": z(20),
        f"{name}|acc": d5z - d5z.shift(5),
        f"{name}|fvol": np.log((s20 + 1e-12) / (s120 + 1e-12)),
        f"{name}|dd": (x - x.rolling(60, min_periods=30).max()) / lvl_sd,
        f"{name}|ru": (x - x.rolling(60, min_periods=30).min()) / lvl_sd,
        f"{name}|trend": (x.rolling(10).mean() - x.rolling(40).mean()) / lvl_sd,
        f"{name}|jumps": (z(1).abs() > 2).astype(float).rolling(20).sum(),
    }


# {
#   "責務": {"price_state": "価格だけから作る市場の状態(通貨の連動・分散・円の強さ・荒さの期間構造・上下の非対称・動きの効率・直近の大きな動きからの日数・値幅の拡大)"},
#   "引数": {"c": "終値", "h": "高値", "lo": "安値", "jpy": "円クロスの列名"},
#   "戻り値": {"cols": "指標名→系列の辞書(全銘柄に共通)"}
# }
def price_state(c, h, lo, jpy) -> dict:
    r = np.log(c / c.shift(1))
    bk = r[jpy].mean(axis=1)
    rv = lambda s, n: np.sqrt(s.pow(2).rolling(n).mean())  # noqa: E731
    out = {}
    cm = r.rolling(20).corr(bk)
    out["mkt|avgcorr20"] = cm.mean(axis=1)
    out["mkt|corr_chg"] = cm.mean(axis=1) - r.rolling(60).corr(bk).mean(axis=1)
    out["mkt|disp5"] = np.log(c / c.shift(5)).std(axis=1)
    out["mkt|jpy_m5"] = bk.rolling(5).sum() / (bk.rolling(60).std() * np.sqrt(5))
    out["mkt|jpy_m20"] = bk.rolling(20).sum() / (bk.rolling(60).std() * np.sqrt(20))
    out["mkt|vterm"] = np.log(rv(r, 5).mean(axis=1) / rv(r, 60).mean(axis=1))
    dn = bk.clip(upper=0).pow(2).rolling(20).sum()
    up = bk.clip(lower=0).pow(2).rolling(20).sum()
    out["mkt|semi"] = np.log((dn + 1e-12) / (up + 1e-12))
    net = bk.rolling(20).sum().abs()
    out["mkt|er20"] = net / bk.abs().rolling(20).sum()
    big = (bk.abs() > 2 * bk.rolling(60).std().shift(1)).astype(float)
    last = big.where(big > 0).index.to_series().where(big > 0).ffill()
    out["mkt|since_big"] = ((bk.index.to_series() - last).dt.days).clip(upper=60)
    rng = np.log(h / lo)
    out["mkt|rngexp"] = np.log(rng.mean(axis=1) / rng.rolling(20).mean().mean(axis=1))
    cum = bk.cumsum()
    out["mkt|jpy_dd"] = (cum - cum.rolling(60).max()) / bk.rolling(60).std()
    return out


# {
#   "責務": {"own_state": "銘柄自身の状態(勢い・荒さの期間構造・動きの効率・直近高安からの距離・上下の非対称・値幅の拡大)"},
#   "引数": {"c": "終値", "h": "高値", "lo": "安値"},
#   "戻り値": {"cols": "指標名→系列(その銘柄の目的変数にだけ使う)"}
# }
def own_state(c: pd.Series, h: pd.Series, lo: pd.Series) -> dict:
    r = np.log(c / c.shift(1))
    s60 = r.rolling(60).std()
    out = {
        "own|m5": r.rolling(5).sum() / (s60 * np.sqrt(5)),
        "own|m20": r.rolling(20).sum() / (s60 * np.sqrt(20)),
        "own|m60": r.rolling(60).sum() / (s60 * np.sqrt(60)),
        "own|vterm": np.log(r.rolling(5).std() / s60),
        "own|er20": r.rolling(20).sum().abs() / r.abs().rolling(20).sum(),
        "own|dist_hi": np.log(c / h.rolling(60).max()) / s60,
        "own|dist_lo": np.log(c / lo.rolling(60).min()) / s60,
        "own|semi": np.log(
            (r.clip(upper=0).pow(2).rolling(20).sum() + 1e-12)
            / (r.clip(lower=0).pow(2).rolling(20).sum() + 1e-12)
        ),
        "own|rngexp": np.log(np.log(h / lo) / np.log(h / lo).rolling(20).mean()),
        "own|lastret": r / s60,
    }
    return out


# {
#   "責務": {"make_targets": "銘柄1本の8軸の目的変数を作る(日dの終値で判断→翌日以降)"},
#   "引数": {"o": "始値", "h": "高値", "lo": "安値", "c": "終値"},
#   "戻り値": {"Y": "日×軸の表"}
# }
def make_targets(o, h, lo, c) -> pd.DataFrame:
    r = np.log(c / c.shift(1))
    sd = r.rolling(60, min_periods=30).std().shift(1).shift(-1)  # d+1の判断時点で既知の荒さ(dまで)
    rng = np.log(h / lo)
    rv5 = r.pow(2).rolling(5).sum().shift(-5)
    rv20 = r.pow(2).rolling(20).sum()
    return pd.DataFrame(
        {
            "dir1": np.log(c.shift(-1) / c) / sd,
            "dir5": np.log(c.shift(-5) / c) / (sd * np.sqrt(5)),
            "abs1": np.log((r.shift(-1).abs() + 1e-9) / sd),
            "range1": np.log(rng.shift(-1) / rng.rolling(60, min_periods=30).mean()),
            "up1": np.log(h.shift(-1) / o.shift(-1)) / sd,
            "dn1": np.log(o.shift(-1) / lo.shift(-1)) / sd,
            "gap1": np.log(o.shift(-1) / c) / sd,
            "dvol5": np.log((rv5 / 5 + 1e-12) / (rv20 / 20 + 1e-12)),
        }
    )


# {
#   "責務": {"nw_t": "列ごとの積の平均のNewey-West t(行列で一括)"},
#   "引数": {"U": "積の行列(時間×列)", "L": "ラグ"},
#   "戻り値": {"t": "各列のt"}
# }
def nw_t(U: np.ndarray, L: int) -> np.ndarray:
    T = U.shape[0]
    m = U.mean(axis=0)
    e = U - m
    v = (e * e).mean(axis=0)
    for k in range(1, L + 1):
        v = v + 2 * (1 - k / (L + 1)) * (e[k:] * e[:-k]).mean(axis=0)
    return m / np.sqrt(np.maximum(v, 1e-18) / T)


# {
#   "責務": {"rank_std": "期間内で順位に直して標準化し、欠損は0(中立)にする"},
#   "引数": {"D": "時間×列の表"},
#   "戻り値": {"Z": "標準化した配列"}
# }
def rank_std(D: pd.DataFrame) -> np.ndarray:
    R = D.rank(pct=True)
    Z = (R - R.mean()) / R.std()
    return Z.fillna(0.0).to_numpy()


# {
#   "責務": {"scan": "1銘柄×1軸で、全特徴の期間別tを求める"},
#   "引数": {"F": "特徴の表", "y": "目的変数", "split": "期間", "L": "ラグ"},
#   "戻り値": {"T": "期間名→列ごとのt(被覆が足りない列はNaN)"}
# }
def scan(F: pd.DataFrame, y: pd.Series, split: dict, L: int) -> dict:
    out = {}
    for name, (a, b) in split.items():
        m = (F.index >= a) & (F.index < b) & y.notna().to_numpy()
        Fs, ys = F[m], y[m]
        cov = Fs.notna().mean().to_numpy()
        if len(Fs) < 250:
            out[name] = np.full(F.shape[1], np.nan)
            continue
        Zx = rank_std(Fs)
        zy = rank_std(ys.to_frame())[:, 0]
        t = nw_t(Zx * zy[:, None], L)
        t[cov < 0.7] = np.nan
        t[(Fs.nunique() < 5).to_numpy()] = np.nan
        out[name] = t
    return out


# {
#   "責務": {"judge": "発見でBH通過、確認で同じ向きかつ|t|>=2、直近で同じ向き、を数える"},
#   "引数": {"T": "期間別のt", "q": "BHの水準"},
#   "戻り値": {"n_pass": "BH通過数", "strict": "合格した列の添字"}
# }
def judge(T: dict, q: float = 0.05):
    d = T["disc"]
    ok = np.isfinite(d)
    p = np.array([erfc(abs(t) / sqrt(2)) if np.isfinite(t) else 1.0 for t in d])
    rej = benjamini_hochberg(p[ok], q=q)["reject"]
    passed = np.zeros(len(d), bool)
    passed[np.where(ok)[0][rej]] = True
    cf, rc = T["conf"], T["recent"]
    strict = passed & (np.sign(cf) == np.sign(d)) & (np.abs(cf) >= 2) & (np.sign(rc) == np.sign(d))
    return int(passed.sum()), np.where(strict)[0]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", default="fx")
    ap.add_argument("--resid", action="store_true", help="目的変数から自分の荒さの履歴を除く")
    ap.add_argument("--nulls", type=int, default=3)
    args = ap.parse_args()
    g = args.group
    split = {k: (pd.Timestamp(a), pd.Timestamp(b)) for k, (a, b) in SPLIT[g].items()}
    o, h, lo, c, _ = load_daily(g)
    wide, cot = load_external(c.index)
    jpy = [s for s in c.columns if s.endswith("_JPY")]
    fam = {}
    for sid in wide.columns:
        if wide[sid].notna().sum() >= 700:
            fam.update(transforms(wide[sid], sid))
    for col in cot.columns:
        if cot[col].notna().sum() >= 700:
            fam.update(transforms(cot[col], col))
    # 派生の差: 実質金利・短期金利差・信用と株の乖離
    if {"DGS10", "T10YIE"} <= set(wide.columns):
        fam.update(transforms(wide["DGS10"] - wide["T10YIE"], "real10"))
    if {"DGS2", "DFF"} <= set(wide.columns):
        fam.update(transforms(wide["DGS2"] - wide["DFF"], "exp_path"))
    if {"DGS10", "IRLTLT01JPM156N"} <= set(wide.columns):
        fam.update(transforms(wide["DGS10"] - wide["IRLTLT01JPM156N"], "us_jp10"))
    if {"DGS10", "IRLTLT01DEM156N"} <= set(wide.columns):
        fam.update(transforms(wide["DGS10"] - wide["IRLTLT01DEM156N"], "us_de10"))
    fam.update({k: v.shift(0) for k, v in price_state(c, h, lo, jpy).items()})
    FM = pd.DataFrame(fam).replace([np.inf, -np.inf], np.nan)
    FM = FM[FM.index < pd.Timestamp("2026-08-29")]
    print("特徴数(共通)", FM.shape[1], "日数", len(FM))
    summary, strict_cells = {}, []
    rng_state = np.random.default_rng(7)
    for ax in AXES:
        n_cells = n_pass = n_strict = 0
        null_strict = [0] * args.nulls
        null_pass = [0] * args.nulls
        axis_rows = []
        for s in c.columns:
            F = pd.concat(
                [FM, pd.DataFrame(own_state(c[s], h[s], lo[s])).replace([np.inf, -np.inf], np.nan)],
                axis=1,
            )
            F = F[F.index < pd.Timestamp("2026-08-29")]
            y = make_targets(o[s], h[s], lo[s], c[s])[ax]
            if args.resid and ax not in ("dir1", "dir5", "gap1"):
                rg = np.log(h[s] / lo[s])
                B = pd.concat(
                    [np.log(rg), np.log(rg.rolling(5).mean()), np.log(rg.rolling(20).mean())],
                    axis=1,
                ).reindex(y.index)
                ok = y.notna() & B.notna().all(axis=1)
                X = np.c_[np.ones(ok.sum()), B[ok].to_numpy()]
                beta = np.linalg.lstsq(X, y[ok].to_numpy(), rcond=None)[0]
                y = y.copy()
                y[ok] = y[ok].to_numpy() - X @ beta
            y = y.reindex(F.index)
            L = LAG.get(ax, 5)
            T = scan(F, y, split, L)
            npass, st = judge(T)
            n_cells += int(np.isfinite(T["disc"]).sum())
            n_pass += npass
            n_strict += len(st)
            for i in st:
                axis_rows.append(
                    (
                        s,
                        F.columns[i],
                        float(T["disc"][i]),
                        float(T["conf"][i]),
                        float(T["recent"][i]),
                    )
                )
            for k in range(args.nulls):
                sh = int(rng_state.integers(300, len(y) - 300))
                yn = pd.Series(np.roll(y.to_numpy(), sh), index=y.index)
                Tn = scan(F, yn, split, L)
                pn, sn = judge(Tn)
                null_pass[k] += pn
                null_strict[k] += len(sn)
        axis_rows.sort(key=lambda r: -min(abs(r[2]), abs(r[3]), abs(r[4])))
        fams = sorted({r[1].split("|")[0] for r in axis_rows})
        trs = sorted({r[1].split("|")[1] for r in axis_rows})
        summary[ax] = {
            "cells": n_cells,
            "bh_pass": n_pass,
            "strict": n_strict,
            "null_bh_pass": null_pass,
            "null_strict": null_strict,
            "families": len(fams),
            "transforms": trs,
            "top": axis_rows[:12],
        }
        print(
            f"{ax}: セル{n_cells} BH通過{n_pass} 合格{n_strict} / 帰無 BH{null_pass} 合格{null_strict} / 系列{len(fams)} 変換{trs}"
        )
        for r in axis_rows[:5]:
            print("    ", r[0], r[1], [round(v, 1) for v in r[2:]])
        strict_cells += [(ax, *r) for r in axis_rows]
    OUT.mkdir(parents=True, exist_ok=True)
    tag = "_resid" if args.resid else ""
    (OUT / f"macro_factory_{g}{tag}.json").write_text(
        json.dumps({"summary": summary, "strict": strict_cells}, ensure_ascii=False),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
