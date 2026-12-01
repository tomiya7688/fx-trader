# 60分予測の改善案を、四半期ごとの歩進で測り、前後を同じ日で比べる(多重検定の補正つき)
# 使い方: python scripts/research/impA_improve.py run cr|fx --folder 保存先   (歩進を作って imp_{kind}_12.npz に保存)
#         python scripts/research/impA_improve.py report cr|fx --folder 保存先
# 重い学習は同時に1件だけ動かす(nice -n 10)
import argparse
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import norm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fx_trader.predict import error_decomp as ED  # noqa: E402
from fx_trader.predict.improved_walk import Variant, walk_variants  # noqa: E402

COST = {"cr": 2.0, "fx": 1.0}
H = 12
VARIANTS = [
    Variant("base"),
    Variant("hl90", half_life_days=90),
    Variant("hl180", half_life_days=180),
    Variant("hl365", half_life_days=365),
    Variant("pay", payoff_weight=True),
    Variant("clean", min_abs_z=0.5),
    Variant("pay_hl180", half_life_days=180, payoff_weight=True),
    Variant("pay_clean_hl180", half_life_days=180, payoff_weight=True, min_abs_z=0.5),
]
# 取引の選別(自信の定義)。dir=向きは常に上がる確率の符号
SELECTORS = ["p", "ev", "ev_vol"]


# {
#   "責務": {"conf_for": "選別の種類ごとの自信を作る"},
#   "引数": {"sel": "p(確率の絶対値)/ev(期待値bpの絶対値)/ev_vol(期待値を、直前の変動で割って費用との比にしたもの)", "p": "上がる確率-0.5", "ev": "期待値bp", "sg": "1本の変動"},
#   "戻り値": {"conf": "自信"}
# }
def conf_for(sel, p, ev, sg):
    if sel == "p":
        return np.abs(p)
    if sel == "ev":
        return np.abs(ev)
    return np.abs(p) * sg * np.sqrt(H) * 1e4


# {
#   "責務": {"summarize": "取引の表から、日の損益と窓別の指標を出す"},
#   "引数": {"df": "trade_frameの出力"},
#   "戻り値": {"daily": "日の損益", "ws": "window_statsの結果"}
# }
def summarize(df):
    daily = df.groupby("day")["net"].sum()
    return daily, ED.window_stats(daily)


# {
#   "責務": {"paired_test": "新旧の日の損益を同じ日で比べ、差の平均・t値・Bonferroni補正後のp値を出す"},
#   "引数": {"new": "新の日の損益", "old": "旧の日の損益", "n_trials": "試した数"},
#   "戻り値": {"diff": "平均の差", "t": "t値", "p_adj": "補正後の片側p値(1を超えない)"},
#   "補足": ["取引の無い日は0として揃える(取引を減らして損を避ける効果も公平に入る)"]
# }
def paired_test(new, old, n_trials):
    days = new.index.union(old.index)
    d = new.reindex(days, fill_value=0.0) - old.reindex(days, fill_value=0.0)
    se = d.std(ddof=1) / np.sqrt(len(d))
    t = d.mean() / se if se > 0 else np.nan
    p = 1 - norm.cdf(t)
    return float(d.mean()), float(t), float(min(1.0, p * n_trials))


# {
#   "責務": {"main": "run/reportを実行する"},
#   "引数": {},
#   "戻り値": []
# }
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["run", "report", "streams"])
    ap.add_argument("kind", choices=["cr", "fx"])
    ap.add_argument("--folder", required=True)
    ap.add_argument("--share", type=float, default=0.1)
    ap.add_argument("--combos", default="base:ev_vol", help="streams用: 版:選別 をカンマ区切り")
    ap.add_argument("--out", default="", help="streams用の出力CSV")
    ap.add_argument("--variants", default="", help="走らせる版の名前(カンマ区切り)。空なら全部")
    a = ap.parse_args()
    f = np.load(f"{a.folder}impA/feat_{a.kind}_{H}.npz")
    X, Y, T, S, Z, SG = f["X"], f["Y"], f["T"], f["S"], f["Z"], f["SG"]
    path = f"{a.folder}impA/imp_{a.kind}_{H}.npz"
    cost = COST[a.kind]
    if a.mode == "run":
        import time

        t0 = time.time()
        use = [v for v in VARIANTS if not a.variants or v.name in a.variants.split(",")]
        res = walk_variants(X, Y, Z, T, H, use)
        res_full = walk_variants(X, Y, Z, T, H, [Variant("full")], full=True)
        res.update(res_full)
        np.savez(
            path,
            **{f"{k}_p": v[0] for k, v in res.items()},
            **{f"{k}_ev": v[1] for k, v in res.items()},
        )
        print(f"保存 {path} ({time.time() - t0:.0f}s)")
        return
    z = np.load(path)
    if a.mode == "streams":
        from fx_trader.integration.streams import save_streams, streams_from_trades

        out = []
        for combo in a.combos.split(","):
            nm, sel = combo.split(":")
            p, ev = z[nm + "_p"], z[nm + "_ev"]
            df = ED.trade_frame(p, Y, T, S, a.share, cost, H, conf=conf_for(sel, p, ev, SG))
            for sym in sorted(df.sym.unique()):
                g = df[df.sym == sym]
                # 日は決済の時刻で決める(trade_frameのdayと同じ規約)
                out.append(
                    streams_from_trades(
                        f"{a.kind}60m_imp:{nm}:{sel}:{sym}",
                        f"{a.kind}_imp_{nm}_{sel}",
                        g.t.values + (H + 1) * 300_000,
                        g.net.values,
                    )
                )
        save_streams(out, a.out)
        print(f"{len(out)}本を {a.out} に保存")
        return
    old = np.load(f"{a.folder}mr/mr_{a.kind}_{H}_base.npz")
    names = [v for v in [x.name for x in VARIANTS] + ["full"] if f"{v}_p" in z.files]
    n_trials = len(names) * len(SELECTORS)
    print(f"## {a.kind} 先60分 費用{cost}bp 上位{a.share:.0%}を取引。試した数={n_trials}")
    base_df = ED.trade_frame(old["s_logit_qt"], Y, T, S, a.share, cost, H)
    base_daily, bws = summarize(base_df)
    rows = []
    daily_of = {}
    for nm in names:
        p, ev = z[nm + "_p"], z[nm + "_ev"]
        for sel in SELECTORS:
            # 比較を公平にするため、歩進で作った行(両方が有限)の上だけで選ぶ
            conf = conf_for(sel, p, ev, SG)
            df = ED.trade_frame(p, Y, T, S, a.share, cost, H, conf=conf)
            daily, ws = summarize(df)
            cal, slope, ece = ED.calibration_deciles(p, Y)
            conf_t, rho = ED.confidence_decile_table(conf * np.sign(p), Y, cost)
            diff, t, padj = paired_test(daily, base_daily, n_trials)
            daily_of[(nm, sel)] = daily
            r = dict(
                版=nm,
                選別=sel,
                取引=len(df),
                正解=df.win.mean(),
                総bp=df.gross.mean(),
                費用後bp=df.net.mean(),
            )
            for w in ("全期間", "365", "180", "90"):
                r[f"勝{w}"] = ws[w]["win"]
                r[f"下限{w}"] = ws[w]["wilson"]
                r[f"Sh{w}"] = ws[w]["sharpe"]
            r.update(傾き=slope, ECE=ece, 自信rho=rho, 差=diff, t=t, 補正p=padj)
            rows.append(r)
    out = pd.DataFrame(rows)
    pd.set_option("display.width", 300)
    pd.set_option("display.max_columns", 40)
    print(
        "旧(logit_qt, 選別=p):",
        {k: {kk: round(vv, 3) for kk, vv in v.items()} for k, v in bws.items()},
    )
    print(out.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    out.to_csv(f"{a.folder}impA/improve_{a.kind}.csv", index=False)
    # 選別だけの効果: 同じ版で、確率の絶対値(p)から、確率×変動(ev_vol)に替えた差(試した数=版の数)
    print("\n## 選別の効果(同じ版のp→ev_vol。同じ日で比べる。前半・後半の差も出す)")
    for nm in names:
        old_d, new_d = daily_of[(nm, "p")], daily_of[(nm, "ev_vol")]
        diff, t, padj = paired_test(new_d, old_d, len(names))
        days = new_d.index.union(old_d.index)
        dd = (
            new_d.reindex(days, fill_value=0.0) - old_d.reindex(days, fill_value=0.0)
        ).sort_index()
        h1, h2 = dd.iloc[: len(dd) // 2], dd.iloc[len(dd) // 2 :]
        print(
            f"  {nm:16s} 差{diff:+.2f}bp/日 t{t:+.2f} 補正p{padj:.3f} 前半{h1.mean():+.2f} 後半{h2.mean():+.2f}"
        )


if __name__ == "__main__":
    main()
