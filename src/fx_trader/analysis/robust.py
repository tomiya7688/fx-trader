# ruff: noqa: E501
# {
#   "責務": {"robust": "頑健性の分析。前半と後半、年別、四半期別、ラベルずらしの対照、符号反転の検定、試した数の補正(Bonferroni)"},
#   "補足": ["四半期ごとの再学習の成績との差は、予測が歩進で作られていれば、四半期ごとの成績のばらつきとして現れます"]
# }
import numpy as np

from fx_trader.analysis.core import (
    bonferroni_z,
    cluster_t,
    day_index,
    group_sum,
    jst_parts,
    spearman,
    top_mask,
    two_sided_p,
)
from fx_trader.predict.timeweight import RECENT_WINDOWS, decay_weights, recency_report, recent_mask


# {
#   "責務": {"_period_row": "ある期間の取引から、件数・平均・日勝率・t値の1行を作る"},
#   "引数": {"label": "期間名", "net": "費用後損益", "days": "取引日"},
#   "戻り値": {"row": "辞書"}
# }
def _period_row(label, net, days) -> dict:
    ct = cluster_t(net, days)
    _, s, _ = group_sum(net, days)
    return {"label": label, "n": int(len(net)), "mean": float(np.mean(net)) if len(net) else float("nan"),
            "daily_win_rate": float((s > 0).mean()) if len(s) else float("nan"), "n_days": int(len(s)), "t": ct["t"]}  # fmt: skip


# {
#   "責務": {"split_halves": "取引日の中央で前半と後半に分け、各々の成績と、符号が一致するかを返す"},
#   "引数": {"tr": "Trades"},
#   "戻り値": {"result": "first, second(行), same_sign(平均の符号が同じか)"}
# }
def split_halves(tr) -> dict:
    d = day_index(tr.ts_ms)
    cut = np.median(np.unique(d))
    a, b = d <= cut, d > cut
    r1, r2 = _period_row("前半", tr.net[a], d[a]), _period_row("後半", tr.net[b], d[b])
    return {
        "first": r1,
        "second": r2,
        "same_sign": bool(
            np.sign(r1["mean"]) == np.sign(r2["mean"]) and r1["n"] > 0 and r2["n"] > 0
        ),
    }


# {
#   "責務": {"by_period": "年別と四半期別の成績を返す。プラスの期間の割合と、四半期ごとの平均の平均と全体の平均の差も返す"},
#   "引数": {"tr": "Trades", "min_n": "表に載せる最小件数"},
#   "戻り値": {"result": "years、quarters(行の配列)、quarter_positive_share、quarter_mean_of_means、pooled_mean"}
# }
def by_period(tr, min_n: int = 10) -> dict:
    parts = jst_parts(tr.ts_ms)
    d = day_index(tr.ts_ms)
    years = [
        _period_row(str(y), tr.net[parts["year"] == y], d[parts["year"] == y])
        for y in sorted(set(parts["year"]))
    ]
    q = parts["year"] * 10 + (parts["month"] - 1) // 3 + 1
    quarters = []
    for k in sorted(set(q)):
        m = q == k
        if m.sum() >= min_n:
            quarters.append(_period_row(f"{k // 10}Q{k % 10}", tr.net[m], d[m]))
    qm = np.array([r["mean"] for r in quarters])
    return {
        "years": [r for r in years if r["n"] >= min_n], "quarters": quarters,
        "quarter_positive_share": float((qm > 0).mean()) if len(qm) else float("nan"),
        "quarter_mean_of_means": float(qm.mean()) if len(qm) else float("nan"), "pooled_mean": float(tr.net.mean()),
    }  # fmt: skip


# {
#   "責務": {"sign_flip_test": "日ごとの損益の符号をランダムに反転して平均を作り、実際の平均がそれを超える確率(片側)を返す。偶然の対照"},
#   "引数": {"days": "取引日", "net": "損益", "runs": "回数", "seed": "乱数の種"},
#   "戻り値": {"result": "observed_mean、p_value、null_std"}
# }
def sign_flip_test(days, net, runs: int = 2000, seed: int = 0) -> dict:
    _, s, c = group_sum(net, days)
    n = c.sum()
    if len(s) < 5:
        return {"observed_mean": float("nan"), "p_value": float("nan"), "null_std": float("nan")}
    rng = np.random.default_rng(seed)
    obs = s.sum() / n
    signs = rng.choice([-1.0, 1.0], size=(runs, len(s)))
    null = (signs * s).sum(1) / n
    return {
        "observed_mean": float(obs),
        "p_value": float(((null >= obs).sum() + 1) / (runs + 1)),
        "null_std": float(null.std()),
    }


# {
#   "責務": {"label_shift": "予測と結果を行ずらしで対応づけ直した対照を返す。本物の成績が、ずらした成績より明確に良いかを見る"},
#   "処理": ["銘柄ごとに、結果を m 行ずらして予測と組む", "各 m について、上位 coverage の正解率・平均損益(費用後)・順位ICを出す"],
#   "引数": {"ps": "PredSet", "coverage": "割合", "cost_bp": "費用bp", "shifts": "ずらす行数の並び(0が本物)"},
#   "戻り値": {"rows": "shift, accuracy, mean_net_bp, rank_ic の辞書の配列"}
# }
def label_shift(ps, coverage: float, cost_bp: float, shifts=(0, 50, 100, 200, 400)) -> list[dict]:
    rows = []
    for m in shifts:
        pp, yy = [], []
        for s in np.unique(ps.s):
            idx = np.nonzero(ps.s == s)[0]
            if len(idx) <= m + 10:
                continue
            pp.append(ps.p[idx][: len(idx) - m])
            yy.append(ps.y[idx][m:])
        if not pp:
            continue
        p, y = np.concatenate(pp), np.concatenate(yy)
        conf = np.abs(p - 0.5)
        sel = top_mask(conf, coverage)
        side = np.where(p > 0.5, 1.0, -1.0)
        net = side * y * 1e4 - cost_bp
        rows.append({"shift": int(m), "accuracy": float(((side > 0) == (y > 0))[sel].mean()), "mean_net_bp": float(net[sel].mean()),
                     "rank_ic": spearman(p, y)})  # fmt: skip
    return rows


# {
#   "責務": {"bonferroni_check": "試した数 tried で補正した必要なzと、観測したt値がそれを超えるかを返す"},
#   "引数": {"t": "観測したt値", "tried": "試した数", "alpha": "水準(片側)"},
#   "戻り値": {"result": "tried, required_z, t, passes, p_corrected(両側p×試した数)"}
# }
def bonferroni_check(t: float, tried: int, alpha: float = 0.05) -> dict:
    z = bonferroni_z(alpha, tried)
    return {
        "tried": int(tried),
        "required_z": float(z),
        "t": t,
        "passes": bool(np.isfinite(t) and t > z),
        "p_corrected": float(min(1.0, two_sided_p(t) * tried)) if np.isfinite(t) else float("nan"),
    }


# {
#   "責務": {"recency": "取引を、全期間・直近(90/180/365日)・減衰つき(半減期180日)で並べ、古い成績が今も続くかを判定する(日勝率にも変化点を付ける)"},
#   "引数": {"tr": "Trades", "halflife_days": "減衰つきの半減期(日)"},
#   "戻り値": {"result": "timeweight.recency_report の辞書(full、windows、decayed、win_gap、win_change、pnl_change、still_holds)"}
# }
def recency(tr, halflife_days: float = 180.0) -> dict:
    return recency_report(tr.ts_ms, tr.net, halflife_days=halflife_days)


# {
#   "責務": {"pred_windows": "予測の正解率とAUCを、全期間・直近の窓・減衰つきで並べる(古い期間の成績が今も続くか)"},
#   "処理": ["確率が0.5と等しい行は除く", "窓は最後の時刻から遡る日数", "減衰つきは 0.5**(経過日数/半減期) の重みで、正解率とAUCを出す"],
#   "引数": {"ps": "PredSet", "windows": "窓の日数の並び", "halflife_days": "半減期(日)"},
#   "戻り値": {"result": "full、windows(窓→行)、decayed、accuracy_gap(窓→窓-全期間の正解率)"}
# }
def pred_windows(ps, windows=RECENT_WINDOWS, halflife_days: float = 180.0) -> dict:
    from sklearn.metrics import roc_auc_score

    ok = np.isfinite(ps.p) & np.isfinite(ps.y) & (ps.p != 0.5)
    p, y, t = ps.p[ok], ps.y[ok], ps.t[ok]

    # {
    #   "責務": {"row": "重みつきの正解率とAUCの行を作る"},
    #   "引数": {"m": "対象の行(真偽)", "w": "重みかNone"},
    #   "戻り値": {"row": "辞書(n, accuracy, auc)"}
    # }
    def row(m, w=None):
        n = int(m.sum())
        if n < 30 or len(set((y[m] > 0).tolist())) < 2:
            return {"n": n, "accuracy": float("nan"), "auc": float("nan")}
        ww = None if w is None else w[m]
        hit = ((p[m] > 0.5) == (y[m] > 0)).astype(float)
        return {"n": n, "accuracy": float(np.average(hit, weights=ww)),
                "auc": float(roc_auc_score(y[m] > 0, p[m], sample_weight=ww))}  # fmt: skip

    if not len(t):
        return {
            "full": row(np.zeros(0, bool)),
            "windows": {},
            "decayed": row(np.zeros(0, bool)),
            "accuracy_gap": {},
        }
    all_rows = np.ones(len(t), dtype=bool)
    full = row(all_rows)
    wins = {int(w): row(recent_mask(t, float(t.max()), w)) for w in windows}
    decayed = row(all_rows, decay_weights(t, float(t.max()), halflife_days))
    gap = {w: r["accuracy"] - full["accuracy"] for w, r in wins.items()}
    return {
        "full": full,
        "windows": wins,
        "decayed": decayed,
        "halflife_days": halflife_days,
        "accuracy_gap": gap,
    }
