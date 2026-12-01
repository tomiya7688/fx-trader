# {
#   "責務": {
#     "expected_profit_eval": "期待損益の層そのものを、予想の当たり外れとは別に評価する。(a)期待損益と実現損益の突き合わせ (b)決定(見送り・金額)の良し悪し (c)円での最終損益 (d)直近窓の併記 (e)層あり/なし・等配分・単体上位との同じ日での比較 (f)四半期ごとの再学習(前向き)"
#   },
#   "補足": [
#     "予測は第t日より前の履歴だけで出す(未来を使わない)。実現は同じ日の費用後の損益",
#     "日の勝率は、取引のない日(見送り)も分母に入れた値(win_all、正本)と、稼働日だけの値(win_active)を並べる",
#     "円の損益は expected_profit.yen_days(最小注文・日の損失上限つき)。指標は sizing.summarize_days と metrics.extended_metrics を再利用する",
#     "設計は docs/features/expected-profit.md"
#   ]
# }
from dataclasses import replace

import numpy as np
from scipy.stats import spearmanr

from fx_trader.integration.combiner import (
    CombinerResult,
    Policy,
    run_combiner,
    run_meta,
)
from fx_trader.integration.expected_profit import (
    EP_Z,
    MIN_ORDER_JPY,
    CostModel,
    realloc_min_order,
    size_fraction,
    yen_days,
)
from fx_trader.integration.metrics import extended_metrics, wilson
from fx_trader.integration.sizing import pareto_optimum, summarize_days
from fx_trader.integration.streams import StreamBook

# 円の評価の既定(CLIの既定と同じ。予算100万円、1回10%、2倍、日の損失上限5%)
DEFAULT_YEN = {"budget": 1_000_000.0, "frac": 0.1, "lev": 2.0, "cap": 0.05}
# 直近の窓(日)。全期間と併記する
WINDOWS = (90, 180, 365)


# {
#   "責務": {"forecast_all": "全期間の日ごとに、翌日の期待損益・区間の下限・標準偏差・期待費用・金額の割合を、その日より前の履歴だけから返す(減衰つきの逐次計算)"},
#   "処理": [
#     "日ごとに、減衰した 重み和・重み二乗和・損益和・損益二乗和・取引数和 を持ち、その日の分を更新する前に予測を読む",
#     "平均 = 損益和/重み和、有効日数 = 重み和²/重み二乗和。平均を有効日数/(有効日数+shrink_k)で0へ縮め、区間の下限を出す",
#     "size_fractionで金額の割合を出す"
#   ],
#   "引数": {"book": "費用後のStreamBook", "halflife": "半減期(日)", "shrink_k": "縮めの有効日数", "min_active": "予想に必要な稼働日数"},
#   "戻り値": {"f": "mu・lower・sd・ne・exp_cost・frac・ok の日×流れの配列の辞書"}
# }
def forecast_all(
    book: StreamBook, halflife: float = 45.0, shrink_k: float = 20.0, min_active: int = 20
):
    t_n, n = book.pnl.shape
    lam = 0.5 ** (1.0 / halflife)
    sw, sw2, sx, sxx, st, cnt = (np.zeros(n) for _ in range(6))
    keys = ("mu", "lower", "sd", "ne", "exp_cost", "frac")
    out = {k: np.zeros((t_n, n)) for k in keys}
    ok = np.zeros((t_n, n), dtype=bool)
    tr = book.trades
    cb = np.zeros(n) if book.cost_bp is None else book.cost_bp
    for t in range(t_n):
        good = (cnt >= max(min_active, 2)) & (sw > 0)
        m = np.where(good, sx / np.where(sw > 0, sw, 1.0), 0.0)
        var = np.where(good, np.maximum(sxx / np.where(sw > 0, sw, 1.0) - m * m, 0.0), 0.0)
        sd = np.sqrt(var)
        ne = np.where(good, sw**2 / np.where(sw2 > 0, sw2, 1.0), 0.0)
        good &= sd > 1e-9
        mu = np.where(good, m * ne / (ne + shrink_k), 0.0)
        out["mu"][t], out["sd"][t], out["ne"][t] = (
            mu,
            np.where(good, sd, 0.0),
            np.where(good, ne, 0.0),
        )
        out["lower"][t] = np.where(good, mu - EP_Z * sd / np.sqrt(ne + shrink_k), 0.0)
        out["exp_cost"][t] = np.where(good, st / np.where(sw > 0, sw, 1.0) * cb, 0.0)
        ok[t] = good
        a = book.active[t].astype(float)
        v = book.pnl[t] * a
        sw, sw2 = lam * sw + a, lam * lam * sw2 + a
        sx, sxx = lam * sx + v, lam * sxx + v * v
        st = lam * st + (0.0 if tr is None else tr[t] * a)
        cnt = cnt + a
    out["frac"] = np.where(ok, size_fraction(out["mu"], out["lower"], out["exp_cost"]), 0.0)
    out["ok"] = ok
    return out


# {
#   "責務": {"calibration_summary": "予測と実現の突き合わせ。較正の傾き・切片・順位相関・偏り・十分位表・符号の的中を返す"},
#   "処理": [
#     "実現を予測で回帰した傾き(1が較正済み、1未満は過大な期待)と切片",
#     "予測の十分位ごとの、予測の平均・実現の平均・件数",
#     "予測が正の時に実現も正だった割合(符号の的中)と、予測が正の時の実現の平均"
#   ],
#   "引数": {"pred": "予測(配列)", "real": "実現(配列)", "bins": "区画数"},
#   "戻り値": {"summary": "n, slope, intercept, spearman, bias, sign_hit, mean_real_when_pos, deciles。件数が足りなければ空"}
# }
def calibration_summary(pred, real, bins: int = 10) -> dict:
    p, r = np.asarray(pred, dtype=float), np.asarray(real, dtype=float)
    m = np.isfinite(p) & np.isfinite(r)
    p, r = p[m], r[m]
    n = len(p)
    if n < 20 or p.std() < 1e-12:
        return {"n": n}
    slope, intercept = np.polyfit(p, r, 1)
    rho = float(spearmanr(p, r).statistic)
    edges = np.unique(np.quantile(p, np.linspace(0, 1, bins + 1)))
    idx = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, len(edges) - 2)
    rows = []
    for k in range(len(edges) - 1):
        s = idx == k
        if s.any():
            rows.append(
                {
                    "pred_mean": float(p[s].mean()),
                    "real_mean": float(r[s].mean()),
                    "n": int(s.sum()),
                }
            )
    pos = p > 0
    return {
        "n": n, "slope": float(slope), "intercept": float(intercept), "spearman": rho,
        "bias": float((r - p).mean()),
        "sign_hit": float((r[pos] > 0).mean()) if pos.any() else None,
        "mean_real_when_pos": float(r[pos].mean()) if pos.any() else None,
        "deciles": rows,
    }  # fmt: skip


# {
#   "責務": {"portfolio_forecast": "統合の日ごとに、重みを掛けた期待損益(bp)・区間の下限・予測の標準偏差を返す"},
#   "処理": [
#     "期待損益 = Σ 重み × 流れの期待損益(縮め後、期待がある流れだけ)",
#     "標準偏差 = 今日の重みを過去に当てはめた合算の日損益の、減衰つき標準偏差(相関を含む)。標準誤差 = 標準偏差/√(有効日数+shrink_k)",
#     "下限 = 期待損益 - EP_Z×標準誤差"
#   ],
#   "引数": {"book": "StreamBook", "res": "CombinerResult", "f": "forecast_allの結果", "halflife": "半減期", "shrink_k": "縮め", "lookback": "窓の日数"},
#   "戻り値": {"mu": "日の配列", "lower": "日の配列", "sd": "日の配列(稼働日以外は0)"}
# }
def portfolio_forecast(book, res: CombinerResult, f, halflife=45.0, shrink_k=20.0, lookback=250):
    t_n = len(book.days)
    mu, lower, sd = np.zeros(t_n), np.zeros(t_n), np.zeros(t_n)
    for t in np.where(res.active)[0]:
        w = res.weights[t] * f["ok"][t]
        mu[t] = float((w * f["mu"][t]).sum())
        lo = max(0, t - lookback)
        h = book.pnl[lo:t] @ w
        a = book.active[lo:t].any(1)
        if a.sum() < 5:
            continue
        dw = 0.5 ** ((len(h) - 1 - np.arange(len(h))) / halflife)[a]
        v = h[a]
        m = (dw * v).sum() / dw.sum()
        s = float(np.sqrt((dw * (v - m) ** 2).sum() / dw.sum()))
        ne = float(dw.sum() ** 2 / (dw**2).sum())
        sd[t] = s
        lower[t] = mu[t] - EP_Z * s / np.sqrt(ne + shrink_k)
    return {"mu": mu, "lower": lower, "sd": sd}


# {
#   "責務": {"decision_quality": "決定の良し悪しを返す。見送りの正しさ・日ごとの見送りの正しさ・金額配分の最適比からの距離・後悔"},
#   "処理": [
#     "流れ×日: 層が見送った(金額0)行の実現の平均・負だった割合・合計と、建てた行の実現の平均を比べる",
#     "日: 評価モードで見送った日の『建てていたら』の損益の合計・負だった割合",
#     "四半期ごと: 実際の平均の重みと、事後の最適比(平均正の流れを 平均/分散 で配分)の全変動距離、損益のシャープの効率(実際÷最適比)、四半期で事後に最良だった単体との差(後悔、bp合計)"
#   ],
#   "引数": {"book": "費用後のStreamBook", "res": "CombinerResult", "f": "forecast_allの結果", "quarter_days": "四半期の日数"},
#   "戻り値": {"quality": "skip(流れ×日)、abstain(日)、allocation(四半期)の辞書"}
# }
def decision_quality(book, res: CombinerResult, f, quarter_days: int = 91) -> dict:
    act = book.active & f["ok"]
    skip = act & (f["frac"] == 0)
    take = act & (f["frac"] > 0)
    x = book.pnl

    def stats(m):
        v = x[m]
        if len(v) == 0:
            return {"n": 0}
        return {
            "n": int(len(v)), "mean_bp": float(v.mean()), "sum_bp": float(v.sum()),
            "share_negative": float((v <= 0).mean()),
        }  # fmt: skip

    selected = res.weights.sum(1) > 0
    abst_days = ~res.active & (res.selected > 0) & ~selected
    # 建てていたら損益が動いた日だけを数える(どの流れも取引が無い日は除く)
    abst_days &= res.virtual != 0
    vv = res.virtual[abst_days]
    abstain = {"n": int(abst_days.sum())}
    if abst_days.any():
        abstain.update(
            sum_bp=float(vv.sum()), mean_bp=float(vv.mean()), share_negative=float((vv <= 0).mean())
        )
    rows = []
    act_days = np.where(res.active)[0]
    if len(act_days):
        q0 = book.days[act_days[0]]
        qid = (book.days[act_days] - q0) // quarter_days
        for q in np.unique(qid):
            ts = act_days[qid == q]
            if len(ts) < 10:
                continue
            xs, a = x[ts], book.active[ts]
            wa = res.weights[ts]
            avg = wa.mean(0)
            avg = avg / avg.sum() if avg.sum() > 0 else avg
            mj = np.array(
                [xs[a[:, j], j].mean() if a[:, j].sum() >= 3 else 0.0 for j in range(xs.shape[1])]
            )
            vj = np.array(
                [xs[a[:, j], j].var() if a[:, j].sum() >= 3 else 0.0 for j in range(xs.shape[1])]
            )
            raw = np.where((mj > 0) & (vj > 1e-9), mj / np.where(vj > 1e-9, vj, 1.0), 0.0)
            if raw.sum() <= 0:
                continue
            opt = raw / raw.sum()
            tv = 0.5 * float(np.abs(avg - opt).sum())
            scale = wa.sum(1, keepdims=True)
            real_act = (wa * xs).sum(1)
            real_opt = (opt[None, :] * scale * xs).sum(1)

            def sh(v):
                return float(v.mean() / v.std()) if v.std() > 1e-12 else 0.0

            best_single = float((xs * a).sum(0).max() * float(scale.mean()))
            rows.append(
                {
                    "quarter": int(q), "days": int(len(ts)), "tv_distance": tv,
                    "sharpe_actual": sh(real_act), "sharpe_optimal": sh(real_opt),
                    "regret_vs_best_single_bp": best_single - float(real_act.sum()),
                }
            )  # fmt: skip
    alloc = {"quarters": rows}
    if rows:
        alloc["mean_tv"] = float(np.mean([r["tv_distance"] for r in rows]))
        eff = [r["sharpe_actual"] / r["sharpe_optimal"] for r in rows if r["sharpe_optimal"] > 1e-9]
        alloc["mean_efficiency"] = float(np.mean(eff)) if eff else None
        alloc["total_regret_vs_best_single_bp"] = float(
            sum(r["regret_vs_best_single_bp"] for r in rows)
        )
    return {"skip": stats(skip), "taken": stats(take), "abstain_days": abstain, "allocation": alloc}


# {
#   "責務": {"yen_metrics": "日ごとの円の損益から、複数の指標を、全期間と直近90/180/365日で返す"},
#   "処理": [
#     "評価する日(daymask)だけを数える。取引のない日は0円で、勝ちに数えない(win_all、正本)。稼働日だけの勝率(win_active)も並べる",
#     "合計・日平均・Wilson下限・日シャープ・最悪の日・最大ドローダウン・破産確率・ソルティノ・CVaR5%を出す"
#   ],
#   "引数": {"yen": "日の円の損益(全日)", "days": "日の番号", "daymask": "評価する日", "active": "取引した日", "budget": "予算(円)"},
#   "戻り値": {"windows": "{全期間, 直近90日, 直近180日, 直近365日: 指標の辞書}"}
# }
def yen_metrics(yen, days, daymask, active, budget: float) -> dict:
    out = {}
    last = int(days[daymask][-1]) if daymask.any() else 0
    for name, w in (("全期間", None), *[(f"直近{w}日", w) for w in WINDOWS]):
        m = daymask if w is None else daymask & (days > last - w)
        d = yen[m]
        if len(d) < 2:
            continue
        s = summarize_days(d[:, None], np.array([budget]))
        act = active[m]
        wins_active = int((d[act] > 0).sum())
        lo_a, _ = wilson(wins_active, int(act.sum()))
        ex = extended_metrics(d)
        out[name] = {
            "days": int(len(d)), "active_days": int(act.sum()), "total_yen": float(s["total"][0]),
            "mean_day_yen": float(s["mean_day"][0]), "win_all": float(s["win"][0]),
            "win_all_wilson_low": float(s["win_low"][0]),
            "win_active": wins_active / max(int(act.sum()), 1), "win_active_wilson_low": lo_a,
            "sharpe": float(s["sharpe"][0]), "worst_yen": float(s["worst"][0]),
            "maxdd_yen": float(s["maxdd"][0]), "ruin": float(s["ruin"][0]),
            "sortino": ex.get("sortino"), "cvar5_yen": ex.get("cvar5_bp"),
        }  # fmt: skip
    return out


# {
#   "責務": {"evaluate_result": "統合の結果(重み)を、円の損益と指標にする"},
#   "引数": {"book": "費用後のStreamBook", "weights": "日×流れの重み", "daymask": "評価する日", "yen_cfg": "budget/frac/lev/cap"},
#   "戻り値": {"yen": "日の円の損益", "skipped": "最小注文で見送った件数", "metrics": "yen_metricsの結果"}
# }
def evaluate_weights(book, weights, daymask, yen_cfg=None) -> dict:
    cfg = {**DEFAULT_YEN, **(yen_cfg or {})}
    yen, skipped = yen_days(
        book.pnl, weights, book.symbols, cfg["budget"], cfg["frac"], cfg["lev"], cfg["cap"]
    )
    traded = (book.active & (weights > 0)).any(1) & daymask
    yen = np.where(traded, yen, 0.0)
    return {
        "yen": yen, "skipped": skipped,
        "metrics": yen_metrics(yen, book.days, daymask, traded, cfg["budget"]),
    }  # fmt: skip


# {
#   "責務": {"walk_forward_top_single": "各日、その日より前の期待損益(縮め後)÷標準偏差が最大の流れ1本だけを持つ重み(歩進の単体上位)"},
#   "引数": {"f": "forecast_allの結果", "warmup": "最初に見送る日数"},
#   "戻り値": {"W": "日×流れの重み(1か0)"}
# }
def walk_forward_top_single(f, warmup: int) -> np.ndarray:
    score = np.where(
        f["ok"] & (f["mu"] > 0), f["mu"] / np.where(f["sd"] > 0, f["sd"], 1.0), -np.inf
    )
    w = np.zeros_like(score)
    for t in range(warmup, len(score)):
        j = int(np.argmax(score[t]))
        if np.isfinite(score[t, j]):
            w[t, j] = 1.0
    return w


# {
#   "責務": {"realloc_matrix": "重みの行列(日×流れ)に、日ごとに最小注文の配り直しをかける(層を持たない方式にも同じ金額の決め方を当てる比較用)"},
#   "引数": {"W": "日×流れの重み", "book": "StreamBook", "policy": "Policy(上限の設定)", "n_total": "1回の建玉の総額(円)"},
#   "戻り値": {"W": "配り直した重み"}
# }
def realloc_matrix(W, book, policy: Policy, n_total: float) -> np.ndarray:
    from fx_trader.integration.combiner import _cap_weights

    out = np.array(W, dtype=float)
    for t in range(len(out)):
        if out[t].sum() > 0:
            s0 = out[t].sum()
            out[t] = realloc_min_order(
                out[t] / s0, book.symbols, n_total,
                lambda v: _cap_weights(v / v.sum(), book.groups, policy),
            )  # fmt: skip
    return out


# {
#   "責務": {"compare_arms": "同じ日・同じ実現(費用後)で、層あり/なし・等配分・単体上位を比べる(統合は単体と等配分に負けない)"},
#   "処理": [
#     "層あり: 費用後の表に方式ep(最小注文の配り直しあり/なし)、メタ(epを腕に含む。配り直し)",
#     "層なし(費用を見ない): 粗利の表で既存の方式(adaptive/select/ewma/multi/メタ)が重みを決め、実現は費用後・最小注文で測る。配り直しだけを足した版も並べる",
#     "層なし(費用後の履歴): 費用後の表に既存の方式。方式の差だけを見る(配り直しの有無も)",
#     "等配分(配り直しの有無)、歩進の単体上位、事後の最良の単体(後知恵の参考)"
#   ],
#   "引数": {"gross": "粗利のStreamBook(費用を引く前)", "net": "費用後のStreamBook", "policy": "基準のPolicy", "yen_cfg": "円の設定", "meta": "メタの腕も走らせるか"},
#   "戻り値": {"arms": "{名前: {kind, skipped_min_order, metrics}}", "yen": "{名前: 日の円の損益}", "daymask": "評価した日", "n_total": "1回の建玉の総額"}
# }
def compare_arms(gross, net, policy: Policy, yen_cfg=None, meta: bool = True) -> dict:
    cfg = {**DEFAULT_YEN, **(yen_cfg or {})}
    n_total = cfg["frac"] * cfg["lev"] * cfg["budget"]
    warm = np.arange(len(net.days)) >= policy.warmup_days
    daymask = net.active.any(1) & warm
    arms, series = {}, {}

    def add(name, kind, weights):
        r = evaluate_weights(net, weights, daymask, cfg)
        arms[name] = {"kind": kind, "skipped_min_order": r["skipped"], "metrics": r["metrics"]}
        series[name] = r["yen"]

    def meth(book, m, pol=policy):
        return run_combiner(book, replace(pol, method=m)).weights

    ep_pol = replace(policy, method="ep", ep_notional_jpy=n_total)
    add("層あり:ep(最小注文の配り直しあり)", "layer", run_combiner(net, ep_pol).weights)
    add("層あり:ep(配り直しなし)", "layer", meth(net, "ep", replace(policy, ep_notional_jpy=None)))
    if meta:
        mw = run_meta(net, replace(policy, ep_notional_jpy=n_total))[0].weights
        add(
            "層あり:メタ(epを腕に含む、配り直しあり)",
            "layer",
            realloc_matrix(mw, net, policy, n_total),
        )
    for m in ("adaptive", "select", "ewma", "multi"):
        add(f"層なし・費用を見ない:{m}", "no_layer", meth(gross, m))
    for m in ("adaptive", "ewma"):
        add(
            f"層なし・費用を見ない+配り直し:{m}",
            "no_layer",
            realloc_matrix(meth(gross, m), net, policy, n_total),
        )
    if meta:
        add(
            "層なし・費用を見ない:メタ",
            "no_layer",
            run_meta(gross, replace(policy, ep_notional_jpy=None))[0].weights,
        )
    for m in ("adaptive", "select", "ewma", "multi"):
        add(f"費用後の履歴・既存方式:{m}", "net_baseline", meth(net, m))
    for m in ("adaptive", "ewma"):
        add(
            f"費用後の履歴+配り直し:{m}",
            "net_baseline",
            realloc_matrix(meth(net, m), net, policy, n_total),
        )
    eq = meth(net, "equal")
    add("等配分(費用後)", "reference", eq)
    add("等配分(費用後)+配り直し", "reference", realloc_matrix(eq, net, policy, n_total))
    f = forecast_all(net, policy.halflife_days, policy.shrink_k, policy.min_active)
    add("単体上位(歩進)", "reference", walk_forward_top_single(f, policy.warmup_days))
    tot = (net.pnl * net.active)[daymask].sum(0)
    sd = np.where(net.pnl[daymask].std(0) > 0, net.pnl[daymask].std(0), 1.0)
    j = int(np.argmax(tot / sd))
    wbest = np.zeros_like(net.pnl)
    wbest[:, j] = 1.0
    wbest[~warm] = 0.0
    add(f"単体上位(事後の後知恵:{net.names[j]})", "hindsight", wbest)
    return {"arms": arms, "yen": series, "daymask": daymask, "n_total": n_total}


# {
#   "責務": {"default_grid": "四半期ごとの選び直しの候補(半減期3×縮め3×期待損益への偏り3×集中3=81通り)を返す。先頭が基準"},
#   "戻り値": {"grid": "Policyの上書き(辞書)の一覧"},
#   "補足": ["集中(ep_power)を4まで入れると、歩進の単体上位に近い配分も候補に入る(A: 54通り+31.3万円 → 81通り+34.9万円)"]
# }
def default_grid() -> list[dict]:
    base = (45.0, 20.0, 0.5, 1.0)
    allc = [
        (h, k, r, p)
        for h in (20.0, 45.0, 90.0)
        for k in (10.0, 20.0, 40.0)
        for r in (0.0, 0.5, 1.0)
        for p in (1.0, 2.0, 4.0)
    ]
    allc.remove(base)
    return [
        {"halflife_days": h, "shrink_k": k, "ep_risk": r, "ep_power": p}
        for h, k, r, p in [base, *allc]
    ]


# {
#   "責務": {"quarterly_refit": "層の設定(半減期・縮め・期待損益への偏り)を、四半期ごとに、その四半期より前の成績だけで選び直した前向きの系列を返す"},
#   "処理": [
#     "設定の全組み合わせで、方式epの統合を全期間走らせる(各日の重みは履歴だけなので、設定ごとの系列は前向き)",
#     "四半期の開始日より前の日の円の損益から、複数の指標(日平均・Wilson下限・シャープ・最悪・DD・破産)の順位平均が最小の設定を選ぶ",
#     "その四半期の日を、選んだ設定の系列でつなぐ。履歴が足りない四半期は基準の設定"
#   ],
#   "引数": {"net": "費用後のStreamBook", "policy": "基準のPolicy", "grid": "Policyの上書き(辞書)の一覧。先頭が基準", "yen_cfg": "円の設定", "quarter_days": "四半期の日数", "min_hist": "選ぶのに必要な過去の日数"},
#   "戻り値": {"yen": "つないだ日の円の損益", "chosen": "四半期ごとの選んだ設定", "per_config": "設定ごとの全期間の指標", "weights": "つないだ重み", "daymask": "評価した日", "metrics": "つないだ系列の指標"}
# }
def quarterly_refit(
    net, policy: Policy, grid, yen_cfg=None, quarter_days: int = 91, min_hist: int = 40
):
    cfg = {**DEFAULT_YEN, **(yen_cfg or {})}
    n_total = cfg["frac"] * cfg["lev"] * cfg["budget"]
    warm = np.arange(len(net.days)) >= policy.warmup_days
    daymask = net.active.any(1) & warm
    ys, ws = [], []
    for over in grid:
        res = run_combiner(net, replace(policy, method="ep", ep_notional_jpy=n_total, **over))
        ev = evaluate_weights(net, res.weights, daymask, cfg)
        ys.append(ev["yen"])
        ws.append(res.weights)
    ys = np.stack(ys, 1)
    first = int(net.days[daymask][0])
    qid = (net.days - first) // quarter_days
    out_y = np.zeros(len(net.days))
    out_w = np.zeros_like(ws[0])
    chosen = []
    for q in np.unique(qid[daymask]):
        cur = (qid == q) & daymask
        start = int(net.days[cur][0])
        past = daymask & (net.days < start)
        pick = 0
        if past.sum() >= min_hist:
            m = summarize_days(ys[past], np.full(len(grid), cfg["budget"]))
            rank, _ = pareto_optimum(m)
            pick = int(np.argmin(rank))
        out_y[cur] = ys[cur, pick]
        out_w[cur] = ws[pick][cur]
        chosen.append({"quarter": int(q), "start_day": start, "config": grid[pick]})
    per = {}
    for i, g in enumerate(grid):
        key = ",".join(f"{k}={v}" for k, v in g.items())
        per[key] = yen_metrics(
            ys[:, i], net.days, daymask, (net.active & (ws[i] > 0)).any(1) & daymask, cfg["budget"]
        )
    traded = (net.active & (out_w > 0)).any(1) & daymask
    return {
        "yen": out_y, "chosen": chosen, "per_config": per, "weights": out_w, "daymask": daymask,
        "metrics": yen_metrics(out_y, net.days, daymask, traded, cfg["budget"]),
    }  # fmt: skip


# {
#   "責務": {"expected_profit_review": "統合の結果を、期待損益の層の角度から毎回評価する(較正・決定の良し悪し・円の損益と窓)。reviewとintegrateの出力に使う"},
#   "処理": [
#     "forecast_allで全期間の期待損益を出し、統合の稼働日の合算の期待損益と実現を突き合わせる(日)",
#     "流れ×日でも、期待損益と実現を突き合わせ、予測の区間(±1.645×標準偏差)に実現が入った割合も出す",
#     "決定の良し悪しと、円での損益(窓つき)を付ける"
#   ],
#   "引数": {"book": "統合に渡したStreamBook(pnlは費用後)", "res": "CombinerResult", "policy": "Policy(半減期・縮め)", "yen_cfg": "円の設定"},
#   "戻り値": {"record": "JSONにできる辞書。稼働日が少なければ最小限"}
# }
def expected_profit_review(book, res: CombinerResult, policy: Policy, yen_cfg=None) -> dict:
    f = forecast_all(book, policy.halflife_days, policy.shrink_k, policy.min_active)
    cfg = {**DEFAULT_YEN, **(yen_cfg or {})}
    pf = portfolio_forecast(
        book, res, f, policy.halflife_days, policy.shrink_k, policy.lookback_days
    )
    act = res.active
    rec: dict = {"yen_cfg": cfg, "n_active_days": int(act.sum())}
    if act.sum() < 20:
        return rec
    real = res.virtual
    port = calibration_summary(pf["mu"][act], real[act])
    sd = pf["sd"][act]
    inside = np.abs(real[act] - pf["mu"][act]) <= 1.645 * np.where(sd > 0, sd, np.inf)
    port["interval90_coverage"] = float(inside.mean())
    port["lower_negative_days"] = int((pf["lower"][act] < 0).sum())
    port["real_mean_when_lower_negative"] = (
        float(real[act][pf["lower"][act] < 0].mean()) if (pf["lower"][act] < 0).any() else None
    )
    m = book.active & f["ok"]
    stream = calibration_summary(f["mu"][m], book.pnl[m])
    sdm = f["sd"][m]
    stream["interval90_coverage"] = float(
        (np.abs(book.pnl[m] - f["mu"][m]) <= 1.645 * np.where(sdm > 0, sdm, np.inf)).mean()
    )
    warm = np.arange(len(book.days)) >= policy.warmup_days
    daymask = book.active.any(1) & warm
    ev = evaluate_weights(book, res.weights, daymask, cfg)
    rec.update(
        portfolio_calibration=port, stream_calibration=stream,
        decision_quality=decision_quality(book, res, f),
        yen=ev["metrics"], min_order_skipped=ev["skipped"],
    )  # fmt: skip
    return rec


# {
#   "責務": {"trade_level_study": "取引1件ごとの層の測定。合図の強さ(z)から歩進で期待損益を出し、実測の滑り(金額別)を引いて、建てる/見送る/縮めるを決め、実現と突き合わせる"},
#   "処理": [
#     "銘柄×遅れごとに、時刻順に、過去の取引だけで 損益bp = a + b×z を最小二乗で当てはめる(refit_s秒ごとに更新)。平均の標準誤差も出す",
#     "往復の費用の予測 = 往復の手数料 + 過去の取引の金額別の滑り(実測)の中央値。実現の費用は、その取引の実測の滑り + 手数料",
#     "期待損益(純) = 予測の粗利 - 費用の予測。size_fractionで 見送り・縮め・満額 を決め、建玉 = 基準の建玉 × 割合(最小注文に届かなければ見送り)",
#     "層なし = 全取引を基準の建玉で建てる。円の損益 = 建玉 × 実現の純bp × 1e-4。日(日本時間7:00境)の合計から日勝率とWilson下限"
#   ],
#   "引数": {
#     "trades": "列 sym,lag,ts_s,pnl_bp,z の表(pandas)", "slips": "取引ごとの実測の滑り(bp、往復)。tradesと同じ並び", "notional_jpy": "基準の建玉(円)",
#     "model": "CostModel(手数料)", "refit_s": "更新の間隔(秒)", "min_n": "当てはめに必要な過去の取引数"
#   },
#   "戻り値": {"study": "行数・較正・見送りの正しさ・層あり/なしの円の損益と日勝率の辞書"},
#   "補足": ["損益は約定価格どうし(スプレッドを含む)・手数料前。予想の層(確率・値幅)ではなく合図の強さからの予想で、予想→期待損益→決定→実現の一連を取引単位で測る"]
# }
def trade_level_study(
    trades, slips, notional_jpy: float = 100_000.0, model: CostModel | None = None,
    refit_s: float = 14 * 86400.0, min_n: int = 200,
) -> dict:  # fmt: skip
    from fx_trader.integration.streams import trading_day

    model = model or CostModel()
    n = len(trades)
    mu_net = np.full(n, np.nan)
    low_net = np.full(n, np.nan)
    cost_pred = np.zeros(n)
    sym = trades["sym"].to_numpy()
    lag = trades["lag"].to_numpy()
    ts = trades["ts_s"].to_numpy(dtype=float)
    y = trades["pnl_bp"].to_numpy(dtype=float)
    x = trades["z"].to_numpy(dtype=float)
    sl = np.asarray(slips, dtype=float)
    fee = np.array([2.0 * model.fee_bp.get(s, 0.0) for s in sym])
    for key in set(zip(sym, lag, strict=True)):
        idx = np.where((sym == key[0]) & (lag == key[1]))[0]
        idx = idx[np.argsort(ts[idx])]
        t0 = ts[idx[0]]
        blk = np.floor((ts[idx] - t0) / refit_s).astype(int)
        for b in np.unique(blk):
            cur = idx[blk == b]
            past = idx[blk < b]
            if len(past) < min_n:
                continue
            xp, yp = x[past], y[past]
            xm = xp.mean()
            sxx = ((xp - xm) ** 2).sum()
            beta = ((xp - xm) * (yp - yp.mean())).sum() / sxx if sxx > 0 else 0.0
            a = yp.mean() - beta * xm
            s = float(np.sqrt(((yp - a - beta * xp) ** 2).sum() / max(len(past) - 2, 1)))
            cp = float(np.median(sl[past])) + fee[cur[0]]
            se = s * np.sqrt(1.0 / len(past) + (x[cur] - xm) ** 2 / max(sxx, 1e-12))
            mu = a + beta * x[cur] - cp
            mu_net[cur] = mu
            low_net[cur] = mu - EP_Z * se
            cost_pred[cur] = cp
    ok = np.isfinite(mu_net)
    real = y - sl - fee
    frac = np.where(
        ok, size_fraction(np.nan_to_num(mu_net), np.nan_to_num(low_net), cost_pred), 0.0
    )
    floor = np.array([MIN_ORDER_JPY.get(s, 0.0) for s in sym])
    notional = np.where(frac * notional_jpy >= floor, frac * notional_jpy, 0.0)
    day = trading_day((ts * 1000).astype(np.int64))

    def daily(per_trade_yen, mask):
        ud, inv = np.unique(day[mask], return_inverse=True)
        d = np.bincount(inv, per_trade_yen[mask])
        return d

    yen_layer = notional * real * 1e-4
    yen_base = np.where(ok, notional_jpy * real * 1e-4, 0.0)
    dl, db = daily(yen_layer, ok), daily(yen_base, ok)

    def summ(d):
        return {
            "total_yen": float(d.sum()), "days": int(len(d)),
            "win_days": float((d > 0).mean()) if len(d) else None,
            "win_low": wilson(int((d > 0).sum()), len(d))[0] if len(d) else None,
        }  # fmt: skip

    skip = ok & (notional == 0)
    take = ok & (notional > 0)
    return {
        "n_trades": int(n), "n_forecast": int(ok.sum()),
        "calibration": calibration_summary(mu_net[ok], real[ok]),
        "skip": {
            "n": int(skip.sum()), "mean_real_bp": float(real[skip].mean()) if skip.any() else None,
            "share_negative": float((real[skip] <= 0).mean()) if skip.any() else None,
            "sum_real_bp": float(real[skip].sum()) if skip.any() else None,
        },
        "taken": {
            "n": int(take.sum()), "mean_real_bp": float(real[take].mean()) if take.any() else None,
            "share_negative": float((real[take] <= 0).mean()) if take.any() else None,
        },
        "layer": summ(dl), "always_trade": summ(db), "notional_jpy": notional_jpy,
        "mean_net_all_bp": float(real[ok].mean()) if ok.any() else None,
    }  # fmt: skip


# {
#   "責務": {"build_events": "複数手法(遅れ・窓・先行側の違う設定)の取引の表を、同じ銘柄・同じ時刻(許容秒)の『出来事』に束ね、手法ごとの評価(合図の強さz・向き)と、実際に建てた1件の損益・滑りを持たせる"},
#   "処理": ["手法(method列)ごとの取引を、銘柄×時刻で束ねる(tol秒以内は同じ出来事)", "実現は、手法の優先順(methodsの先頭から)で最初に取引のある手法の損益・滑りを使う"],
#   "引数": {"trades": "列 sym,method,ts_s,pnl_bp,z,side,slip の表(pandas)", "methods": "手法名の順(実現に使う優先順)", "tol": "同じ出来事とみなす秒"},
#   "戻り値": {"ev": "辞書。sym,ts_s,Z(出来事×手法、無ければnan),S(向き、無ければ0),pnl,slip,exec_method"}
# }
def build_events(trades, methods, tol: float = 1.0) -> dict:
    rows = []
    for sym, g in trades.groupby("sym"):
        g = g.sort_values("ts_s")
        t = g["ts_s"].to_numpy(float)
        cluster = np.concatenate([[0], np.cumsum(np.diff(t) > tol)])
        for c in np.unique(cluster):
            r = g.iloc[np.where(cluster == c)[0]]
            z = np.full(len(methods), np.nan)
            sd = np.zeros(len(methods))
            ex = None
            for k, m in enumerate(methods):
                h = r[r["method"] == m]
                if len(h):
                    z[k], sd[k] = float(h["z"].iloc[0]), float(h["side"].iloc[0])
                    if ex is None:
                        ex = h.iloc[0]
            rows.append((sym, float(r["ts_s"].iloc[0]), z, sd, ex))
    rows.sort(key=lambda x: x[1])
    return {
        "sym": np.array([r[0] for r in rows]), "ts_s": np.array([r[1] for r in rows]),
        "Z": np.array([r[2] for r in rows]), "S": np.array([r[3] for r in rows]),
        "pnl": np.array([float(r[4]["pnl_bp"]) for r in rows]),
        "slip": np.array([float(r[4]["slip"]) for r in rows]),
        "exec_method": np.array([r[4]["method"] for r in rows]),
    }  # fmt: skip


# {
#   "責務": {"stack_features": "出来事ごとの、複数手法の評価を合成した特徴(一致度・割れ・強さ)を返す"},
#   "処理": ["向き = 強さで重み付けた向きの符号", "一致数 = 同じ向きの手法の数、割れ = 逆向きの手法の数", "特徴 = 一致数・割れ・強さの平均と最大・手法ごとのz(無ければ0)・銘柄のダミー"],
#   "引数": {"ev": "build_eventsの結果"},
#   "戻り値": {"X": "特徴行列", "side": "出来事の向き", "agree": "一致数", "against": "割れ(逆向きの数)"}
# }
def stack_features(ev: dict):
    Z, S = ev["Z"], ev["S"]
    zz = np.nan_to_num(Z)
    side = np.sign((S * zz).sum(1))
    side = np.where(side == 0, 1.0, side)
    same = (S == side[:, None]) & (S != 0)
    opp = (S == -side[:, None]) & (S != 0)
    agree, against = same.sum(1), opp.sum(1)
    n_same = np.maximum(agree, 1)
    zmean = (zz * same).sum(1) / n_same
    zmax = (zz * same).max(1)
    syms = sorted(set(ev["sym"]))
    dummies = np.stack([(ev["sym"] == s).astype(float) for s in syms], 1)
    # 直近の成績: 同じ銘柄の、1時間以上前に終わった直近100出来事の粗利の平均(未来を使わない)
    recent = np.zeros(len(side))
    ts = ev["ts_s"]
    for sname in syms:
        idx = np.where(ev["sym"] == sname)[0]
        tt, pp = ts[idx], ev["pnl"][idx]
        cs = np.concatenate([[0.0], np.cumsum(pp)])
        hi = np.searchsorted(tt, tt - 3600.0, side="right")
        lo = np.maximum(hi - 100, 0)
        cnt = hi - lo
        recent[idx] = np.where(cnt > 0, (cs[hi] - cs[lo]) / np.maximum(cnt, 1), 0.0)
    extra = ev.get("extra")
    cols = [agree, against, zmean, zmax, zz, dummies, recent]
    if extra is not None:
        cols.append(extra)
    X = np.column_stack(cols)
    return X, side, agree, against


# {
#   "責務": {"stack_forecast": "複数手法の評価を特徴にして、取引の粗利(bp)を前向き・時間減衰で学習し、出来事ごとの期待損益と下限を返す(スタッキング)"},
#   "処理": [
#     "refit_sごとに、それより前の出来事だけで、減衰の重み(半減期halflife_s)つきのリッジ回帰(標準化した特徴)を学習する",
#     "期待損益(純) = 予測の粗利 - 費用の予測(往復の手数料 + 過去の滑りの中央値)",
#     "標準誤差 = 残差の標準偏差 × √(x'(X'WX+λI)^-1 x)。下限 = 期待損益 - z×標準誤差"
#   ],
#   "引数": {"ev": "出来事", "X": "特徴", "fee_rt": "出来事ごとの往復手数料(bp)", "refit_s": "更新の間隔(秒)", "halflife_s": "減衰の半減期(秒)", "min_n": "学習に必要な過去の出来事数", "lam": "リッジの強さ"},
#   "戻り値": {"mu": "期待損益(純、nanは予測なし)", "lower": "下限", "cost": "費用の予測"}
# }
def stack_forecast(
    ev, X, fee_rt, refit_s=14 * 86400.0, halflife_s=45 * 86400.0, min_n=200, lam=5.0
):
    n = len(X)
    ts = ev["ts_s"]
    mu, low, cost = (np.full(n, np.nan) for _ in range(3))
    t0 = ts[0]
    blk = np.floor((ts - t0) / refit_s).astype(int)
    for b in np.unique(blk):
        cur = np.where(blk == b)[0]
        past = np.where(blk < b)[0]
        if len(past) < min_n:
            continue
        m, s = X[past].mean(0), X[past].std(0) + 1e-9
        A = np.column_stack([np.ones(len(past)), (X[past] - m) / s])
        w = 0.5 ** ((ts[cur[0]] - ts[past]) / halflife_s)
        reg = lam * np.eye(A.shape[1])
        reg[0, 0] = 1e-6
        M = A.T @ (A * w[:, None]) + reg
        beta = np.linalg.solve(M, A.T @ (w * ev["pnl"][past]))
        resid = ev["pnl"][past] - A @ beta
        sd = float(np.sqrt((w * resid**2).sum() / w.sum()))
        Ac = np.column_stack([np.ones(len(cur)), (X[cur] - m) / s])
        lev = np.einsum("ij,jk,ik->i", Ac, np.linalg.inv(M), Ac)
        se = sd * np.sqrt(lev)
        cp = float(np.median(ev["slip"][past])) + fee_rt[cur]
        mu[cur] = Ac @ beta - cp
        low[cur] = mu[cur] - EP_Z * se
        cost[cur] = cp
    return mu, low, cost


# {
#   "責務": {"_flow_weights": "手法×銘柄の日の流れの表と、未来を使わない重み(adaptive・ep)を作り、出来事ごとに『その日のその流れの重み』を特徴として返す(流れの統合の評価も合成の入力にする)"},
#   "引数": {"trades": "取引の表(net列を作る)", "ev": "build_eventsの結果", "model": "CostModel"},
#   "戻り値": {"out": "book・W(方式→日×流れ)・didx(日→行)・extra(出来事×1: 実際に建てた流れの重み×流れ数)"}
# }
def _flow_weights(trades, ev, model) -> dict:
    from fx_trader.integration.streams import Stream, build_book, trading_day

    t2 = trades.copy()
    t2["net"] = t2["pnl_bp"] - t2["slip"] - 2.0 * t2["sym"].map(model.fee_bp).fillna(0.0)
    t2["day"] = trading_day((t2["ts_s"].to_numpy() * 1000).astype(np.int64))
    st = []
    for (s_, m), g in t2.groupby(["sym", "method"]):
        gd = g.groupby("day").agg(p=("net", "sum"), n=("net", "size"))
        st.append(
            Stream(f"{s_}_{m}", s_, gd.index.to_numpy(), gd["p"].to_numpy(), gd["n"].to_numpy())
        )
    book = build_book(st)
    pol = Policy(warmup_days=10, min_active=10, max_weight=1.0, group_cap=1.0)
    W = {m: run_combiner(book, replace(pol, method=m)).weights for m in ("adaptive", "ep")}
    didx = {d: i for i, d in enumerate(book.days)}
    day = trading_day((ev["ts_s"] * 1000).astype(np.int64))
    col = {n: j for j, n in enumerate(book.names)}
    extra = np.zeros((len(day), 1))
    for i in range(len(day)):
        j = col.get(f"{ev['sym'][i]}_{ev['exec_method'][i]}")
        if j is not None and day[i] in didx:
            extra[i, 0] = min(W["adaptive"][didx[day[i]], j] * len(col), 1.0)
    return {"book": book, "W": W, "didx": didx, "extra": extra}


# {
#   "責務": {"stack_study": "取引ごとに複数手法の評価を合成した1つの期待損益で建てる/見送る/金額を決める層(スタッキング)を、単体・日損益の流れの重みづけ統合と同じ日・同じ前向きで比べる"},
#   "処理": [
#     "stack_featuresとstack_forecastで、出来事ごとの期待損益(純)と下限を出す。割れ(逆向きの手法がある)・一致数が割れ以下の出来事は見送り",
#     "size_fractionで金額の割合を決め、建玉 = 基準の建玉 × 割合(最小注文に届かなければ見送り)。実現 = 実際に建てた手法の損益 - 実測の滑り - 手数料",
#     "比べる腕: 合成(層あり)、各手法の単体(全部建てる)、日損益の流れの重みづけ統合(手法×銘柄の日の流れを adaptive / ep で重み付け。各流れの重みは等配分で基準の建玉になるよう流れ数倍、1流れは基準の建玉が上限)",
#     "全部、予想のある出来事の日(合成が判断できる日)だけで、取引のない日も分母に入れた日勝率・Wilson下限・円の損益・最悪日"
#   ],
#   "引数": {"trades": "build_eventsの入力表", "methods": "手法名", "notional_jpy": "基準の建玉", "model": "CostModel", "tol": "同じ出来事の秒"},
#   "戻り値": {"study": "arms(名前→円・日勝率・下限・日数・最悪日)、stack(見送りの内訳・較正)"},
#   "補足": ["流れの重みづけ統合の各流れの損益は、同じ滑り・手数料を引いた日の合計。重みの方式は未来を使わない(combinerの履歴のみ)"]
# }
def stack_study(trades, methods, notional_jpy=100_000.0, model=None, tol=1.0) -> dict:
    from fx_trader.integration.streams import trading_day

    model = model or CostModel()
    ev = build_events(trades, methods, tol)
    n = len(ev["ts_s"])
    flow = _flow_weights(trades, ev, model)
    # 流れの重みを特徴に足すと悪化した(30万円で+12,257→+10,162円、日勝率61.5→57.7%)ので、特徴には入れない
    fee_rt = np.array([2.0 * model.fee_bp.get(s, 0.0) for s in ev["sym"]])
    X, side, agree, against = stack_features(ev)
    mu_raw, low_raw, cost = stack_forecast(ev, X, fee_rt)
    real = ev["pnl"] - ev["slip"] - fee_rt
    ok = np.isfinite(mu_raw)
    # 自信と結果を合わせる: 予測を、過去の実現だけで前向きに較正してから決める
    mu, low, fitted = walkforward_recalibrate(mu_raw, low_raw, real, ev["ts_s"])
    ok &= fitted
    frac = np.where(ok, size_fraction(np.nan_to_num(mu), np.nan_to_num(low), cost), 0.0)
    split = against >= agree
    frac = np.where(split, 0.0, frac)
    floor = np.array([MIN_ORDER_JPY.get(s, 0.0) for s in ev["sym"]])
    notional = np.where(frac * notional_jpy >= floor, frac * notional_jpy, 0.0)
    day = trading_day((ev["ts_s"] * 1000).astype(np.int64))
    days_ok = np.unique(day[ok])
    didx = {d: i for i, d in enumerate(days_ok)}

    def daily(per_event, mask):
        d = np.zeros(len(days_ok))
        for i in np.where(mask)[0]:
            d[didx[day[i]]] += per_event[i]
        return d

    def summ(d):
        w = int((d > 0).sum())
        return {
            "total_yen": float(d.sum()), "days": int(len(d)), "win_all": w / max(len(d), 1),
            "win_low": wilson(w, len(d))[0], "worst_yen": float(d.min()) if len(d) else 0.0,
            "sharpe": float(d.mean() / d.std()) if len(d) > 1 and d.std() > 0 else 0.0,
        }  # fmt: skip

    arms = {"合成(層あり)": summ(daily(notional * real * 1e-4, ok))}
    ex = ev["exec_method"]
    for m in methods:
        mask = ok & (ex == m)
        arms[f"単体:{m}(全部建てる)"] = summ(daily(notional_jpy * real * 1e-4, mask))
    arms["全出来事を全部建てる"] = summ(daily(notional_jpy * real * 1e-4, ok))
    # 日損益の流れの重みづけ統合(同じ滑り・手数料を引いた手法×銘柄の日の流れ)
    book, k = flow["book"], len(flow["book"].names)
    for meth in ("adaptive", "ep"):
        W = flow["W"][meth]
        # 流れ数倍して等配分で各流れが基準の建玉になるようにそろえ、1流れは基準の建玉を超えない(合成の割合の上限と同じ)
        yen = (np.minimum(W * k, 1.0) * book.pnl * notional_jpy * 1e-4).sum(1)
        d = np.array([yen[flow["didx"][x]] if x in flow["didx"] else 0.0 for x in days_ok])
        arms[f"流れの重みづけ統合:{meth}"] = summ(d)
    skip = ok & (notional == 0)
    take = ok & (notional > 0)
    return {
        "n_events": int(n), "n_forecast": int(ok.sum()), "arms": arms,
        "stack": {
            "calibration": calibration_summary(mu[ok], real[ok]),
            "calibration_before": calibration_summary(mu_raw[ok], real[ok]),
            "win_prob": win_probability_report(mu[ok], real[ok], ev["ts_s"][ok]),
            "win_prob_uncalibrated_input": win_probability_report(mu_raw[ok], real[ok], ev["ts_s"][ok]),
            "split_events": int((split & ok).sum()),
            "skip_n": int(skip.sum()),
            "skip_mean_real_bp": float(real[skip].mean()) if skip.any() else None,
            "skip_share_negative": float((real[skip] <= 0).mean()) if skip.any() else None,
            "taken_n": int(take.sum()),
            "taken_mean_real_bp": float(real[take].mean()) if take.any() else None,
        },
    }  # fmt: skip


# {
#   "責務": {"walkforward_recalibrate": "期待損益の予測を、過去の実現だけで前向きに較正する(線形の傾き・切片を時間減衰で学習)。自信のある予測が結果と合うようにする"},
#   "処理": [
#     "refit_sごとに、それより前の(予測, 実現)で、実現 = a + b×予測 を減衰つき最小二乗で当てはめる(bは0以上に切る)",
#     "較正後 = a + b×予測。区間の下限は、予測との幅(予測-下限)にbを掛けて縮める/広げる",
#     "過去の件数が足りない間は、予測をそのまま返す(較正済みの印 fitted=False)"
#   ],
#   "引数": {"pred": "期待損益(純)", "lower": "下限", "real": "実現(純)", "ts": "時刻(秒、昇順)", "refit_s": "更新の間隔", "halflife_s": "半減期", "min_n": "必要な過去の件数"},
#   "戻り値": {"mu": "較正後の期待損益", "lower": "較正後の下限", "fitted": "較正を当てはめた行(bool)"},
#   "補足": ["ゲート工場など他の層が出した較正済みの予測(mu・lower・費用)は、size_fraction / decide_from_forecast にそのまま渡せる(この関数は通さない)"]
# }
def walkforward_recalibrate(
    pred, lower, real, ts, refit_s=14 * 86400.0, halflife_s=45 * 86400.0, min_n=300
):
    pred, lower, real, ts = (np.asarray(v, dtype=float) for v in (pred, lower, real, ts))
    mu, lo = pred.copy(), lower.copy()
    fitted = np.zeros(len(pred), bool)
    blk = np.floor((ts - ts[0]) / refit_s).astype(int)
    for b in np.unique(blk):
        cur = np.where(blk == b)[0]
        past = np.where((blk < b) & np.isfinite(pred) & np.isfinite(real))[0]
        if len(past) < min_n:
            continue
        w = 0.5 ** ((ts[cur[0]] - ts[past]) / halflife_s)
        xm = (w * pred[past]).sum() / w.sum()
        ym = (w * real[past]).sum() / w.sum()
        sxx = (w * (pred[past] - xm) ** 2).sum()
        bb = max((w * (pred[past] - xm) * (real[past] - ym)).sum() / sxx, 0.0) if sxx > 0 else 0.0
        a = ym - bb * xm
        mu[cur] = a + bb * pred[cur]
        lo[cur] = mu[cur] - bb * (pred[cur] - lower[cur])
        fitted[cur] = True
    return mu, lo, fitted


# {
#   "責務": {"win_probability_report": "『実現が正になる確率』の予測の、較正前後のBrier・ECE・十分位表を返す(自信と結果が合うことの合格判定用)"},
#   "処理": [
#     "較正前の確率 = 正規近似 Φ(期待損益÷過去の残差の標準偏差)。較正後 = 過去だけで学習したPlatt(ロジット回帰)で前向きに補正",
#     "Brier・ECE(predict.calibration.ece)・信頼度の十分位ごとの(予測の確率, 実現の勝ち率, 件数)を出す",
#     "合格 = 較正後の十分位表の最大の乖離が許容(0.1)以内、かつECEが較正前以下か0.02以下"
#   ],
#   "引数": {"mu": "期待損益(純)", "real": "実現(純)", "ts": "時刻(秒)", "refit_s": "更新の間隔", "min_n": "必要な過去の件数"},
#   "戻り値": {"report": "before/after それぞれ brier・ece・deciles・max_gap、passed"}
# }
def win_probability_report(mu, real, ts, refit_s=14 * 86400.0, min_n=300) -> dict:
    from statistics import NormalDist

    from sklearn.linear_model import LogisticRegression

    from fx_trader.predict.calibration import ece

    mu, real, ts = (np.asarray(v, dtype=float) for v in (mu, real, ts))
    win = (real > 0).astype(float)
    cdf = np.vectorize(NormalDist().cdf)
    blk = np.floor((ts - ts[0]) / refit_s).astype(int)
    p0, p1 = np.full(len(mu), np.nan), np.full(len(mu), np.nan)
    for b in np.unique(blk):
        cur = np.where(blk == b)[0]
        past = np.where((blk < b) & np.isfinite(mu))[0]
        if len(past) < min_n or len(set(win[past])) < 2:
            continue
        sd = float(np.std(real[past] - mu[past])) + 1e-9
        p0[cur] = cdf(mu[cur] / sd)
        lr = LogisticRegression(C=1e3, max_iter=300).fit(mu[past, None] / sd, win[past])
        p1[cur] = lr.predict_proba(mu[cur, None] / sd)[:, 1]
    ok = np.isfinite(p0) & np.isfinite(p1)

    def rep(p):
        q, y = p[ok], win[ok]
        edges = np.unique(np.quantile(q, np.linspace(0, 1, 11)))
        idx = np.clip(np.searchsorted(edges, q, side="right") - 1, 0, max(len(edges) - 2, 0))
        rows = [
            {
                "pred": float(q[idx == k].mean()),
                "real": float(y[idx == k].mean()),
                "n": int((idx == k).sum()),
            }
            for k in range(len(edges) - 1)
            if (idx == k).any()
        ]
        return {
            "brier": float(((q - y) ** 2).mean()), "ece": ece(q, y),
            "deciles": rows, "max_gap": float(max(abs(r["pred"] - r["real"]) for r in rows)),
        }  # fmt: skip

    if ok.sum() < 50:
        return {"n": int(ok.sum())}
    b, a = rep(p0), rep(p1)
    return {
        "n": int(ok.sum()),
        "before": b,
        "after": a,
        "passed": bool(a["max_gap"] <= 0.1 and a["ece"] <= max(b["ece"], 0.02)),
    }
