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
    weight_matrix,
)
from fx_trader.integration.expected_profit import (
    EP_Z,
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
def forecast_all(book: StreamBook, halflife: float = 45.0, shrink_k: float = 20.0, min_active: int = 20):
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
        out["mu"][t], out["sd"][t], out["ne"][t] = mu, np.where(good, sd, 0.0), np.where(good, ne, 0.0)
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
                {"pred_mean": float(p[s].mean()), "real_mean": float(r[s].mean()), "n": int(s.sum())}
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
#     "四半期ごと: 実際の平均の重みと、事後の最適(平均正の流れを 平均/分散 で配分)の、全変動距離と、損益のシャープの効率、事後最適との差(後悔、bp)、期間中の最良の単体との差"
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
            mj = np.array([xs[a[:, j], j].mean() if a[:, j].sum() >= 3 else 0.0 for j in range(xs.shape[1])])
            vj = np.array([xs[a[:, j], j].var() if a[:, j].sum() >= 3 else 0.0 for j in range(xs.shape[1])])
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
                    "regret_vs_optimal_bp": float(real_opt.sum() - real_act.sum()),
                    "regret_vs_best_single_bp": best_single - float(real_act.sum()),
                }
            )  # fmt: skip
    alloc = {"quarters": rows}
    if rows:
        alloc["mean_tv"] = float(np.mean([r["tv_distance"] for r in rows]))
        eff = [r["sharpe_actual"] / r["sharpe_optimal"] for r in rows if r["sharpe_optimal"] > 1e-9]
        alloc["mean_efficiency"] = float(np.mean(eff)) if eff else None
        alloc["total_regret_vs_optimal_bp"] = float(sum(r["regret_vs_optimal_bp"] for r in rows))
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
    yen, skipped = yen_days(book.pnl, weights, book.symbols, cfg["budget"], cfg["frac"], cfg["lev"], cfg["cap"])
    traded = (weights > 0).any(1) & daymask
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
    score = np.where(f["ok"] & (f["mu"] > 0), f["mu"] / np.where(f["sd"] > 0, f["sd"], 1.0), -np.inf)
    w = np.zeros_like(score)
    for t in range(warmup, len(score)):
        j = int(np.argmax(score[t]))
        if np.isfinite(score[t, j]):
            w[t, j] = 1.0
    return w


# {
#   "責務": {"compare_arms": "同じ日・同じ実現(費用後)で、層あり/なし・等配分・単体上位を比べる(統合は単体と等配分に負けない)"},
#   "処理": [
#     "層あり: 費用後の表に方式ep、メタ(epを腕に含む)",
#     "層なし(費用を見ない): 粗利の表で既存の方式(select/ewma/adaptive/multi/メタ)が重みを決め、実現は費用後で測る",
#     "層なし(費用後の履歴): 費用後の表に既存の方式。方式の差だけを見る",
#     "等配分(費用後)、歩進の単体上位、事後の最良の単体(後知恵の参考)"
#   ],
#   "引数": {"gross": "粗利のStreamBook(費用を引く前)", "net": "費用後のStreamBook", "policy": "基準のPolicy", "yen_cfg": "円の設定", "meta": "メタの腕も走らせるか"},
#   "戻り値": {"arms": "{名前: {kind, skipped, metrics}}", "yen": "{名前: 日の円の損益}", "daymask": "評価した日"}
# }
def compare_arms(gross, net, policy: Policy, yen_cfg=None, meta: bool = True) -> dict:
    warm = np.arange(len(net.days)) >= policy.warmup_days
    daymask = net.active.any(1) & warm
    arms, series = {}, {}

    def add(name, kind, weights_book, weights):
        r = evaluate_weights(net, weights, daymask, yen_cfg)
        arms[name] = {"kind": kind, "skipped_min_order": r["skipped"], "metrics": r["metrics"]}
        series[name] = r["yen"]

    for m in ("ep", "adaptive", "select", "ewma", "multi"):
        add(f"層あり:{m}(費用後の表)" if m == "ep" else f"層なし・費用後の履歴:{m}", "net", net, run_combiner(net, replace(policy, method=m)).weights)
    for m in ("adaptive", "select", "ewma", "multi"):
        add(f"層なし・費用を見ない:{m}", "gross", gross, run_combiner(gross, replace(policy, method=m)).weights)
    if meta:
        add("層あり:メタ(epを腕に含む)", "net", net, run_meta(net, policy)[0].weights)
        add("層なし・費用を見ない:メタ", "gross", gross, run_meta(gross, policy)[0].weights)
    add("等配分(費用後)", "reference", net, weight_matrix(net, replace(policy, method="equal")))
    f = forecast_all(net, policy.halflife_days, policy.shrink_k, policy.min_active)
    add("単体上位(歩進)", "reference", net, walk_forward_top_single(f, policy.warmup_days))
    tot = (net.pnl * net.active)[daymask].sum(0)
    sd = np.where(net.pnl[daymask].std(0) > 0, net.pnl[daymask].std(0), 1.0)
    j = int(np.argmax(tot / sd))
    wbest = np.zeros_like(net.pnl)
    wbest[:, j] = 1.0
    wbest[~warm] = 0.0
    add(f"単体上位(事後の後知恵:{net.names[j]})", "hindsight", net, wbest)
    return {"arms": arms, "yen": series, "daymask": daymask}


# {
#   "責務": {"quarterly_refit": "層の設定(半減期×縮め)を、四半期ごとに、その四半期より前の成績だけで選び直した前向きの系列を返す"},
#   "処理": [
#     "設定の全組み合わせで、方式epの統合を全期間走らせる(各日の重みは履歴だけなので、設定ごとの系列は前向き)",
#     "四半期の開始日より前の日の円の損益から、複数の指標(日平均・Wilson下限・シャープ・最悪・DD・破産)の順位平均が最小の設定を選ぶ",
#     "その四半期の日を、選んだ設定の系列でつなぐ。履歴が足りない四半期は基準の設定"
#   ],
#   "引数": {"net": "費用後のStreamBook", "policy": "基準のPolicy", "grid": "[(半減期, 縮め)の一覧]", "yen_cfg": "円の設定", "quarter_days": "四半期の日数", "min_hist": "選ぶのに必要な過去の日数"},
#   "戻り値": {"yen": "つないだ日の円の損益", "chosen": "四半期ごとの選んだ設定", "per_config": "設定ごとの全期間の指標", "weights": "つないだ重み", "daymask": "評価した日"}
# }
def quarterly_refit(net, policy: Policy, grid, yen_cfg=None, quarter_days: int = 91, min_hist: int = 40):
    cfg = {**DEFAULT_YEN, **(yen_cfg or {})}
    warm = np.arange(len(net.days)) >= policy.warmup_days
    daymask = net.active.any(1) & warm
    ys, ws = [], []
    for hl, k in grid:
        res = run_combiner(net, replace(policy, method="ep", halflife_days=hl, shrink_k=k))
        y = evaluate_weights(net, res.weights, daymask, cfg)["yen"]
        ys.append(y)
        ws.append(res.weights)
    ys = np.stack(ys, 1)
    base = grid.index((policy.halflife_days, policy.shrink_k)) if (policy.halflife_days, policy.shrink_k) in grid else 0
    first = int(net.days[daymask][0])
    qid = (net.days - first) // quarter_days
    out_y = np.zeros(len(net.days))
    out_w = np.zeros_like(ws[0])
    chosen = []
    for q in np.unique(qid[daymask]):
        cur = (qid == q) & daymask
        start = int(net.days[cur][0])
        past = daymask & (net.days < start)
        pick = base
        if past.sum() >= min_hist:
            m = summarize_days(ys[past], np.full(len(grid), cfg["budget"]))
            rank, _ = pareto_optimum(m)
            pick = int(np.argmin(rank))
        out_y[cur] = ys[cur, pick]
        out_w[cur] = ws[pick][cur]
        chosen.append({"quarter": int(q), "start_day": start, "config": list(grid[pick])})
    per = {}
    for i, g in enumerate(grid):
        per[f"hl{g[0]}_k{g[1]}"] = yen_metrics(ys[:, i], net.days, daymask, (ws[i] > 0).any(1) & daymask, cfg["budget"]).get("全期間")
    return {"yen": out_y, "chosen": chosen, "per_config": per, "weights": out_w, "daymask": daymask}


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
    pf = portfolio_forecast(book, res, f, policy.halflife_days, policy.shrink_k, policy.lookback_days)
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
