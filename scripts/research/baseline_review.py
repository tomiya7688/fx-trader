# 基準の見直し: 手法の比較・特徴の追加・Binance特徴・ラベルずらしの対照を、歩進で実行する
# 例: OMP_NUM_THREADS=4 python scripts/research/baseline_review.py cr compare --h 12
#     python scripts/research/baseline_review.py fx compare --h 12 --cap 80000 --fold-q 2
#     python scripts/research/baseline_review.py cr groups --h 12
#     python scripts/research/baseline_review.py cr binance
# 重い学習は同時に1件だけ動かすこと(CLAUDE.md)
import argparse, os, re, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import baseline as B

ALL = [
    "logit",
    "gbm0",
    "gbm_d3",
    "gbm_d5",
    "gbm_d8",
    "gbm_l100",
    "gbm_l800",
    "gbm_lr03",
    "gbm_lr10",
    "gbm_tuned",
    "gbm_avg5",
    "reg_sq",
    "reg_abs",
    "clf_w",
    "tri",
    "ridge",
    "rf",
    "et",
]
PROB = {
    "logit",
    "gbm0",
    "gbm_d3",
    "gbm_d5",
    "gbm_d8",
    "gbm_l100",
    "gbm_l800",
    "gbm_lr03",
    "gbm_lr10",
    "gbm_tuned",
    "gbm_avg5",
}


# {
#   "責務": {"prepare": "特徴を作り、指定した先の幅の行列を返す"},
#   "引数": {"kind": "cr/fx", "h": "先の幅", "groups": "追加の群"},
#   "戻り値": ["X,Y,T,S,Z,names"]
# }
def prepare(kind, h, groups=()):
    data = B.build(kind, hs=(h,), groups=groups)
    rows = [r for r in data if r[1] == h]
    # 行の条件に使うのは基本特徴だけ(追加特徴の欠けで行が減らないようにする)
    base_cols = [c for c in rows[0][2].columns if not re.match(B.EXT_RE, c)]
    return B.stack(rows, h, base_cols)


# {
#   "責務": {"report": "手法ごとの評価の表(AUC、上位5%/10%の正解率と費用後、区間の下限、補正した下限)を出力する"},
#   "引数": {"P": "手法名→スコア", "Y,T": "目標と時刻", "cost": "費用bp", "n_tried": "試した数", "kind": "cr/fx"},
#   "戻り値": {"R": "手法名→評価の辞書"},
#   "副作用": {"標準出力": "表を出力"}
# }
def report(P, Y, T, cost, n_tried):
    R = {}
    print(
        f"{'手法':10s} {'AUC':>6s} {'全体':>6s} | 上5%: {'正解':>5s} {'費用後':>6s} {'下限':>6s} {'補正下限':>7s} | 上10%: {'正解':>5s} {'費用後':>6s} {'下限':>6s} {'補正下限':>7s} | 較正傾き"
    )
    for nm, s in P.items():
        r = B.evaluate_scores(s, Y, T, cost, n_tried, prob=nm in PROB)
        R[nm] = r
        a, b = r[0.05], r[0.1]
        print(
            f"{nm:10s} {r['auc']:.4f} {r['acc_all']:.4f} | {a['acc']:.3f} {a['net']:+6.2f} {a['lo']:+6.2f} {a['lo_corr']:+7.2f} | {b['acc']:.3f} {b['net']:+6.2f} {b['lo']:+6.2f} {b['lo_corr']:+7.2f} | {r.get('cal_slope', float('nan')):.2f}"
        )
    return R


# {
#   "責務": {"main": "サブコマンド(compare/groups/binance/shuffle)を実行する"},
#   "引数": {"argv": "コマンド行"},
#   "戻り値": [],
#   "副作用": {"ファイル": "予測を OUT_DIR(既定は格子と同じ場所)に npz で保存"}
# }
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["cr", "fx"])
    ap.add_argument("cmd", choices=["compare", "groups", "binance", "adopted"])
    ap.add_argument("--h", type=int, default=12)
    ap.add_argument("--cap", type=int, default=0)
    ap.add_argument("--fold-q", type=int, default=1)
    ap.add_argument("--methods", default="")
    ap.add_argument("--shuffle", action="store_true")
    ap.add_argument("--tag", default="")
    ap.add_argument("--groups", default="")
    ap.add_argument("--retune", type=int, default=4)
    a = ap.parse_args()
    cost = B.COST_BP[a.kind]
    methods = (
        a.methods.split(",") if a.methods else (ALL if a.cmd == "compare" else ["logit", "gbm_d5"])
    )
    log = lambda s: print(s, flush=True)
    t0 = time.time()
    if a.cmd == "compare":
        grp = tuple(g for g in a.groups.split(",") if g)
        X, Y, T, S, Z, names = prepare(a.kind, a.h, grp)
        log(f"行数 {len(Y)} 特徴 {len(names)} 銘柄 {sorted(set(S))}")
        P, Yu, stats = B.walk_forward(
            X,
            Y,
            T,
            S,
            Z,
            a.h,
            cost,
            methods,
            cap=a.cap,
            fold_q=a.fold_q,
            retune_every=a.retune,
            shuffle=a.shuffle,
            log=log,
        )
        # 平均(アンサンブル): 線形・調整済みGBM・回帰・ridge・ETの標準化スコアの平均と、全体の平均
        for nm, mem in (
            ("ens_core", ["logit", "gbm_tuned", "reg_sq", "ridge", "et"]),
            (
                "ens_all",
                [
                    m
                    for m in methods
                    if m
                    not in (
                        "gbm_d3",
                        "gbm_d5",
                        "gbm_d8",
                        "gbm_l100",
                        "gbm_l800",
                        "gbm_lr03",
                        "gbm_lr10",
                    )
                ],
            ),
        ):
            mem = [m for m in mem if m in P]
            if len(mem) >= 2:
                P[nm] = B.ensemble_scores(P, mem)
        n_tried = len(P) * 2 * 2  # 手法の数×先の幅2×上位割合2
        log(
            f"##### {a.kind} h={a.h} shuffle={a.shuffle} 手法数{len(P)} 試した数(補正用){n_tried} 内側の試行 {stats} 時間{time.time() - t0:.0f}s"
        )
        R = report(P, Yu, T, cost, n_tried)
        for nm in ("logit", "gbm0", "gbm_tuned", "ens_core"):
            if nm in R and "years" in R[nm]:
                log(
                    f"  年別(上位10%の費用後,n) {nm}: "
                    + " ".join(f"{k}:{v[0]:+.1f}({v[1]})" for k, v in R[nm]["years"].items())
                )
        np.savez(
            B.GRID_DIR + f"base_{a.kind}{a.tag}{'_shuf' if a.shuffle else ''}_{a.h}.npz",
            Y=Yu,
            T=T,
            S=S,
            **{k: v for k, v in P.items()},
        )
    elif a.cmd == "groups":
        # 追加特徴の群を1つずつ足した効果(調整済みGBMとロジスティックで測る)。群を足すのも試した数に数える
        gl = [g for g in B.EXT_GROUPS if not (g == "sgnvol" and a.kind == "fx")]
        out = {}
        for g in [()] + [(g,) for g in gl] + [tuple(gl)]:
            X, Y, T, S, Z, names = prepare(a.kind, a.h, g)
            P, Yu, stats = B.walk_forward(
                X,
                Y,
                T,
                S,
                Z,
                a.h,
                cost,
                methods,
                cap=a.cap,
                fold_q=a.fold_q,
                retune_every=a.retune,
                log=lambda s: None,
            )
            out["+".join(g) or "base"] = (P, Yu, T, len(names))
            log(f"done {g} {time.time() - t0:.0f}s")
        n_tried = len(out) * 2 * 2 * 2
        log(f"##### 特徴の群 {a.kind} h={a.h} 試した数 {n_tried}")
        for k, (P, Yu, T, nf) in out.items():
            log(f"[{k}] 特徴{nf}")
            report({f"{m}": P[m] for m in P}, Yu, T, cost, n_tried)
    elif a.cmd == "adopted":
        # 採用した基準(logit + gbm0 + 平均)の歩進の評価。新しい案の対照として使う
        out = B.adopted_baseline(
            a.kind, a.h, cap=a.cap, fold_q=a.fold_q, n_tried=3 * 2 * 2, shuffle=a.shuffle, log=log
        )
        report(out["P"], out["Y"], out["T"], cost, 3 * 2 * 2)
    elif a.cmd == "binance":
        import binance_exp

        binance_exp.run(a, B, prepare, report)


if __name__ == "__main__":
    main()
