"""先行遅行の取引について、特徴どうしの関係を調べる(探索)。

- 単独の効き: 特徴の十分位ごとの1取引の平均と、順位相関。
- 場合によって効く: 変動(静か/中/荒れ)の場面ごとに、特徴の効きの向き・大きさが変わるか。
- 組み合わせの効き: 足し算だけのモデル(深さ1)と、相互作用を許すモデル(深さ3)の後半(未使用)の差。2特徴の組ごとの上乗せ。
- 共有する特徴: 銘柄ごとの特徴の効きの相関(同じ特徴が銘柄をまたいで効くか)。
時刻の前半で学び、後半で確かめる。
"""

import argparse
import importlib.util
import itertools
import json
import sys
import tomllib
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor

SLIP_BP = 1.0
FEAT = [
    "vol10m",
    "vol1h",
    "spread60",
    "intensity60",
    "lead_move60",
    "follow_move60",
    "usd_move1h",
    "abs_dev",
    "hour_jst",
    "weekday",
]


def _load(path: Path):
    spec = importlib.util.spec_from_file_location("m", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# {
#   "責務": {"take_first": "銘柄ごとに、前の保有が終わってから最初の合図だけを取る"},
#   "引数": {"entry": "約定秒", "hold": "保有秒"},
#   "戻り値": ["採った行の添字"]
# }
def take_first(entry: np.ndarray, hold: int) -> np.ndarray:
    order = np.argsort(entry, kind="stable")
    keep, free = [], -1
    for i in order:
        if entry[i] >= free:
            keep.append(i)
            free = entry[i] + hold
    return np.asarray(keep, dtype=int)


# {
#   "責務": {"fit_eval": "指定の特徴だけでGBDT(中央値の目的)を前半で学び、後半の予測の質を返す"},
#   "引数": {"x": "特徴行列", "y": "費用後の値幅", "train": "前半の真偽", "depth": "木の深さ", "cols": "使う列"},
#   "戻り値": ["(後半の予測と実現の順位相関, 予測の上位1/5の後半の平均bp)"]
# }
def fit_eval(x, y, train, depth, cols):
    m = HistGradientBoostingRegressor(
        loss="absolute_error",
        max_depth=depth,
        max_iter=120,
        learning_rate=0.05,
        min_samples_leaf=100,
        l2_regularization=10.0,
        random_state=0,
    )
    m.fit(x[train][:, cols], y[train])
    p = m.predict(x[~train][:, cols])
    rho = spearmanr(p, y[~train]).correlation
    top = p >= np.quantile(p, 0.8)
    return float(rho), float(y[~train][top].mean()), p


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trades", type=Path, required=True)
    ap.add_argument("--config", type=Path, default=Path("config/xlag_trades.toml"))
    ap.add_argument("--metrics", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--thr", type=float, default=16.0)
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    ev = _load(Path(__file__).with_name("xlag_ev_run.py"))
    cfg = tomllib.loads(args.config.read_text(encoding="utf-8"))
    rows, names = [], FEAT + ["ext_" + n for n in ev.EXTERNAL] + ["sym_fee"]
    for k, item in enumerate(
        s for s in cfg["symbols"] if (args.trades / f"{s['name']}.npz").exists()
    ):
        z = np.load(args.trades / f"{item['name']}.npz")
        way = z["way"]
        ext = ev.external_matrix(args.metrics, item["lead"], z["signal_s"], way, 0)
        m = (z["look"] == 3600) & (z["hold"] == 300) & (z["thr"] == args.thr)
        idx = np.nonzero(m)[0]
        keep = idx[take_first(z["entry_s"][idx], 300)]
        cols = []
        for f in FEAT:
            v = z[f][keep].astype(float)
            if f in ("lead_move60", "follow_move60", "usd_move1h"):
                v = v * way[keep]
            cols.append(v)
        for j in range(len(ev.EXTERNAL)):
            cols.append(ext[keep, 2 * j])
        cols.append(np.full(keep.size, item["fee_bp_side"]))
        net = z["pnl_bp"][keep] - 2.0 * item["fee_bp_side"] - SLIP_BP
        rows.append((np.stack(cols, 1), net, z["entry_s"][keep], np.full(keep.size, k)))
    x = np.concatenate([r[0] for r in rows])
    y = np.concatenate([r[1] for r in rows])
    t = np.concatenate([r[2] for r in rows])
    sym = np.concatenate([r[3] for r in rows])
    train = t <= np.quantile(t, 0.5)
    x = np.where(np.isfinite(x), x, np.nan)
    y_clip = np.clip(y, -60, 60)
    out = {"n": int(y.size), "train": int(train.sum()), "特徴": names}
    # 1. 単独の効き(前半の順位相関と、後半の順位相関)
    single = {}
    for j, n in enumerate(names):
        a = x[:, j]
        ok_tr = train & np.isfinite(a)
        ok_te = ~train & np.isfinite(a)
        single[n] = {
            "前半rho": float(spearmanr(a[ok_tr], y_clip[ok_tr]).correlation),
            "後半rho": float(spearmanr(a[ok_te], y_clip[ok_te]).correlation),
        }
    out["単独"] = single
    # 2. 場面で効きが変わるか(変動の三分位ごと)
    vq = np.nanquantile(x[train, names.index("vol1h")], [1 / 3, 2 / 3])
    v = x[:, names.index("vol1h")]
    scenes = {"静か": v <= vq[0], "中": (v > vq[0]) & (v <= vq[1]), "荒れ": v > vq[1]}
    cond = {}
    for n in names:
        j = names.index(n)
        cond[n] = {}
        for sname, sm in scenes.items():
            ok = train & sm & np.isfinite(x[:, j])
            ok2 = ~train & sm & np.isfinite(x[:, j])
            cond[n][sname] = {
                "前半rho": float(spearmanr(x[ok, j], y_clip[ok]).correlation)
                if ok.sum() > 60
                else None,
                "後半rho": float(spearmanr(x[ok2, j], y_clip[ok2]).correlation)
                if ok2.sum() > 60
                else None,
            }
    out["場面別"] = cond
    # 3. 足し算(深さ1)と相互作用(深さ3)
    allc = list(range(len(names)))
    add = fit_eval(x, y_clip, train, 1, allc)[:2]
    inter = fit_eval(x, y_clip, train, 3, allc)[:2]
    out["全特徴"] = {
        "深さ1(足し算)": {"rho": add[0], "上位1/5の平均": add[1]},
        "深さ3(相互作用)": {"rho": inter[0], "上位1/5の平均": inter[1]},
    }
    # 4. 2特徴の組の上乗せ(単独2つの足し算に対する、組のモデルの上乗せ)
    top = sorted(single, key=lambda n: -abs(single[n]["前半rho"]))[:8]
    pair = []
    base = {n: fit_eval(x, y_clip, train, 1, [names.index(n)])[0] for n in top}
    for a, b in itertools.combinations(top, 2):
        both1 = fit_eval(x, y_clip, train, 1, [names.index(a), names.index(b)])[0]
        both3 = fit_eval(x, y_clip, train, 3, [names.index(a), names.index(b)])[0]
        pair.append(
            {
                "組": f"{a}×{b}",
                "単独a": base[a],
                "単独b": base[b],
                "足し算": both1,
                "組(深さ3)": both3,
                "上乗せ": both3 - both1,
            }
        )
    pair.sort(key=lambda r: -r["上乗せ"])
    out["組の上乗せ"] = pair
    # 5. 銘柄ごとの効きの共有(特徴ごとの銘柄別rhoと、銘柄間の相関)
    prof = {}
    for k in np.unique(sym):
        r = []
        for n in names[:-1]:
            j = names.index(n)
            ok = train & (sym == k) & np.isfinite(x[:, j])
            r.append(spearmanr(x[ok, j], y_clip[ok]).correlation if ok.sum() > 60 else np.nan)
        prof[int(k)] = np.asarray(r)
    mat = np.array([prof[k] for k in sorted(prof)])
    sign_agree = {
        names[j]: float(np.nanmean(np.sign(mat[:, j]) == np.sign(np.nanmedian(mat[:, j]))))
        for j in range(mat.shape[1])
    }
    out["銘柄をまたいで同じ向き"] = sign_agree
    args.out.write_text(
        json.dumps(out, ensure_ascii=False, indent=1, default=float), encoding="utf-8"
    )
    print("n", out["n"], "前半", out["train"])
    print("単独(前半rho→後半rho):")
    for n in sorted(single, key=lambda n: -abs(single[n]["前半rho"])):
        print(
            f"  {n:22s} {single[n]['前半rho']:+.3f} → {single[n]['後半rho']:+.3f}  同じ向きの銘柄の割合 {sign_agree.get(n, float('nan')):.2f}"
        )
    print(
        "全特徴: 足し算 rho %.3f 上位1/5 %.1fbp / 相互作用 rho %.3f 上位1/5 %.1fbp"
        % (add[0], add[1], inter[0], inter[1])
    )
    print("場面で効きが変わる特徴(前半の静か/荒れでrhoの符号が逆):")
    for n in names:
        s = cond[n]
        if (
            s["静か"]["前半rho"] is not None
            and s["荒れ"]["前半rho"] is not None
            and s["静か"]["前半rho"] * s["荒れ"]["前半rho"] < 0
        ):
            print(
                f"  {n}: 静か {s['静か']['前半rho']:+.3f}/{s['静か']['後半rho']} 荒れ {s['荒れ']['前半rho']:+.3f}/{s['荒れ']['後半rho']}"
            )
    print("2特徴の組の上乗せ(上位6):")
    for r in pair[:6]:
        print(
            f"  {r['組']:42s} 足し算{r['足し算']:+.3f} 組{r['組(深さ3)']:+.3f} 上乗せ{r['上乗せ']:+.3f}"
        )


if __name__ == "__main__":
    main()
