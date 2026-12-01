# 時間減衰の標本重み(半減期)の効果を、歩進(四半期ごとの再学習)で測る
# 例: PYTHONPATH=src OMP_NUM_THREADS=2 python scripts/research/timeweight_wf.py run cr --h 12 --methods logit_qt,ev,ridge_sign
#     PYTHONPATH=src python scripts/research/timeweight_wf.py report cr --h 12
# 各四半期の学習で、半減期 90/180/365/730日/なし を固定した版と、内側の歩進(学習内の最後3四半期)で選んだ版(auto)を作る
# 選択は学習の最後の時刻より前だけを使う(predict/timeweight.py の select_halflife)
# 重い学習は同時に1件だけ動かすこと(CLAUDE.md)
import argparse
import json
import os
import sys
import time

import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import QuantileTransformer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import baseline as B  # noqa: E402
import method_review as MR  # noqa: E402

from fx_trader.predict import timeweight as TW  # noqa: E402

OUT = os.environ.get("TW_OUT", B.GRID_DIR)
BAR = B.BAR_MS
LABELS = [("hl%d" % c if c else "none") for c in TW.HALFLIFE_CANDIDATES]
CANDS = dict(zip(LABELS, TW.HALFLIFE_CANDIDATES, strict=True))
METHODS_ALL = ("logit_qt", "ev", "ridge_sign")


# {
#   "責務": {"fit_all": "重みつきで学習し、検証の行のスコアを手法ごとに返す(logit_qtとevは同じ向きの模型を共有する)"},
#   "引数": {"Xtr": "学習の特徴", "Ytr": "1本遅れの先のリターン", "Xte": "検証の特徴", "w": "標本重み(平均1)", "which": "作る手法の名前"},
#   "戻り値": {"scores": "手法名→符号が向き、大きさが強さのスコア"}
# }
def fit_all(Xtr, Ytr, Xte, w, which=METHODS_ALL):
    out = {}
    if "logit_qt" in which or "ev" in which:
        qt = QuantileTransformer(
            n_quantiles=200, output_distribution="normal", subsample=60000, random_state=0
        ).fit(Xtr)
        a, b = np.clip(qt.transform(Xtr), -4, 4), np.clip(qt.transform(Xte), -4, 4)
        p = (
            LogisticRegression(C=0.05, max_iter=300)
            .fit(a, (Ytr > 0).astype(int), sample_weight=w)
            .predict_proba(b)[:, 1]
        )
        out["logit_qt"] = p - 0.5
    if "ridge_sign" in which or "ev" in which:
        mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9
        xs, xt = np.clip((Xtr - mu) / sd, -6, 6), np.clip((Xte - mu) / sd, -6, 6)
        if "ridge_sign" in which:
            out["ridge_sign"] = (
                Ridge(alpha=1000.0)
                .fit(xs, np.where(Ytr > 0, 1.0, -1.0), sample_weight=w)
                .predict(xt)
            )
        if "ev" in which:
            mag = (
                Ridge(alpha=0.03 * len(Ytr))
                .fit(xs, np.log(np.abs(Ytr) * 1e4 + 1.0), sample_weight=w)
                .predict(xt)
            )
            out["ev"] = (2 * p - 1) * np.exp(mag)
    return out


# {
#   "責務": {"walk": "四半期ごとの歩進で、手法×半減期のスコアと、自動選択(auto)のスコアを作る"},
#   "処理": ["半減期の選択は2群で行う: logit(logit_qtとevが共有)と ridge_sign。選択の指標は内側の歩進のAUC"],
#   "引数": {"X,Y,T": "行", "h": "先の幅", "methods": "手法名", "cap": "学習の最大行数", "q_skip": "学習だけの四半期数", "qstep": "1回の検証の四半期数"},
#   "戻り値": {"P": "キー(手法_ラベル)→スコア", "chosen": "群→(検証開始, 選んだ半減期)の配列"}
# }
def walk(X, Y, T, h, methods, cap=30000, q_skip=6, qstep=1):
    q = T // (86400000 * 91 * qstep)
    P = {f"{m}_{lab}": np.full(len(Y), np.nan) for m in methods for lab in LABELS + ["auto"]}
    group_of = {m: ("ridge_sign" if m == "ridge_sign" else "logit") for m in methods}
    probe = {"logit": "logit_qt", "ridge_sign": "ridge_sign"}
    chosen = {g: [] for g in set(group_of.values())}
    gap_ms = 2 * h * BAR
    for fq in np.unique(q):
        if fq < q.min() + q_skip // qstep:
            continue
        te = q == fq
        t0 = T[te].min()
        tr = T < t0 - gap_ms
        if tr.sum() < 5000 or te.sum() < 200:
            continue
        itr = np.where(tr)[0]
        if len(itr) > cap:
            itr = itr[np.linspace(0, len(itr) - 1, cap).astype(int)]
        ref = float(t0 - gap_ms)
        Xtr, Ytr, Ttr = X[itr], Y[itr], T[itr]
        scores = {}
        for lab, hl in CANDS.items():
            w = TW.decay_weights(Ttr, ref, hl)
            for m, v in fit_all(Xtr, Ytr, X[te], w, tuple(methods)).items():
                scores[(m, lab)] = v
                P[f"{m}_{lab}"][te] = v
        for g in chosen:

            def fit_score(train, w, val, g=g):
                return fit_all(Xtr[train], Ytr[train], Xtr[val], w, (probe[g],))[probe[g]]

            best, _ = TW.select_halflife(Ttr, (Ytr > 0).astype(int), fit_score, ref, gap_ms=gap_ms)
            lab = "none" if best is None else "hl%d" % best
            chosen[g].append((int(t0), -1 if best is None else int(best)))
            for m in methods:
                if group_of[m] == g:
                    P[f"{m}_auto"][te] = scores[(m, lab)]
        print(
            f"  q={fq} train={len(itr)} test={te.sum()} chosen="
            + ",".join(f"{g}:{chosen[g][-1][1]}" for g in chosen),
            flush=True,
        )
    return P, chosen


# {
#   "責務": {"metrics": "スコアから、AUC・上位10%の費用後・日勝率・日シャープを出す(行の部分集合 sel 内で)"},
#   "引数": {"s": "スコア", "Y": "リターン", "T": "時刻", "cost": "費用bp", "sel": "対象の行(真偽)"},
#   "戻り値": {"r": "辞書。取引の損益と時刻(recency用)も返す"}
# }
def metrics(s, Y, T, cost, sel):
    ok = sel & np.isfinite(s)
    p, y, t = s[ok], Y[ok], T[ok]
    if ok.sum() < 300 or len(set((y > 0).tolist())) < 2:
        return None
    conf = np.abs(p)
    net_all = np.sign(p) * y * 1e4 - cost
    top = conf >= np.quantile(conf, 0.9)
    tm = MR.trailing_trades(conf, t, 0.1)
    out = {
        "n": int(ok.sum()),
        "auc": float(roc_auc_score(y > 0, p)),
        "net10": float(net_all[top].mean()),
        "trades": int(tm.sum()),
    }
    if tm.sum():
        nd, wr, sh, worst, _ = MR.daily_stats(net_all[tm], t[tm])
        out.update(days=int(nd), win=float(wr), sharpe=float(sh))
    else:
        out.update(days=0, win=float("nan"), sharpe=float("nan"))
    return out, (t[tm], net_all[tm])


# {
#   "責務": {"summarize": "手法×ラベルについて、全期間・直近365日・減衰つき(半減期180日)の指標と、全期間との差を出す"},
#   "引数": {"z": "保存したnpz", "cost": "費用bp"},
#   "戻り値": {"table": "キー→指標の辞書"}
# }
def summarize(z, cost):
    Y, T = z["Y"], z["T"]
    allrows = np.ones(len(Y), dtype=bool)
    out = {}
    for k in z.files:
        if not k.startswith("s_"):
            continue
        s = z[k]
        fin = np.isfinite(s)
        if not fin.any():
            continue
        last = T[fin].max()
        r_all = metrics(s, Y, T, cost, allrows)
        r_rec = metrics(s, Y, T, cost, T > last - 365 * 86400000)
        if r_all is None:
            continue
        rep = TW.recency_report(*r_all[1], halflife_days=180.0)
        out[k[2:]] = {"all": r_all[0], "recent365": r_rec[0] if r_rec else None, "recency": rep}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["run", "report"])
    ap.add_argument("kind", choices=["cr", "fx"])
    ap.add_argument("--h", type=int, default=12)
    ap.add_argument("--fs", default="vol")
    ap.add_argument("--methods", default="logit_qt,ev,ridge_sign")
    ap.add_argument("--cap", type=int, default=30000)
    ap.add_argument("--qstep", type=int, default=1)
    a = ap.parse_args()
    path = f"{OUT}tw_{a.kind}_{a.h}.npz"
    cost = B.COST_BP[a.kind]
    methods = a.methods.split(",")
    if a.mode == "run":
        t0 = time.time()
        X, Y, T, S, Z, names, Y0 = MR.prepare(a.kind, a.h, a.fs)
        print(f"{a.kind} h={a.h} 行{len(Y)} 特徴{len(names)} ({time.time() - t0:.0f}s)", flush=True)
        P, chosen = walk(X, Y, T, a.h, methods, cap=a.cap, qstep=a.qstep)
        old = dict(np.load(path)) if os.path.exists(path) else {}
        old.update({"Y": Y, "T": T, "S": S})
        old.update({f"s_{k}": v for k, v in P.items()})
        old.update({f"chosen_{m}": np.array(v) for m, v in chosen.items()})
        np.savez(path, **old)
        print(f"保存 {path} ({time.time() - t0:.0f}s)")
    z = np.load(path)
    tab = summarize(z, cost)
    with open(path.replace(".npz", ".json"), "w") as f:
        json.dump(
            tab, f, ensure_ascii=False, indent=1, default=lambda o: None if o is None else float(o)
        )
    for k, v in tab.items():
        al, rc, rp = v["all"], v["recent365"], v["recency"]
        print(
            f"{k:18s} AUC{al['auc']:.4f} 上10%費用後{al['net10']:+5.1f}bp 日勝率{al['win'] * 100:4.1f}% Sh{al['sharpe']:+.3f}"
            + (
                f" | 直近365 AUC{rc['auc']:.4f} {rc['net10']:+5.1f}bp 日勝{rc['win'] * 100:4.1f}%"
                if rc
                else ""
            )
            + f" | 減衰日勝率{rp['decayed']['win_rate'] * 100:4.1f}%"
        )
    for m in ("logit", "ridge_sign"):
        if f"chosen_{m}" in z.files:
            print(m, "選んだ半減期(-1=なし):", [int(c) for c in z[f"chosen_{m}"][:, 1]])


if __name__ == "__main__":
    main()
