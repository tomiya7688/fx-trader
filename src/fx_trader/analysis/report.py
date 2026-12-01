# ruff: noqa: E501
# {
#   "責務": {"report": "分析の入口。取引の一覧または予測から全分析を実行し、辞書(JSON化できる)と日本語の文章にする"},
#   "補足": ["純粋関数です。ファイル入出力は data.py と command.py にあります"]
# }
from dataclasses import dataclass

import numpy as np

from fx_trader.analysis import daily, errors, measures, methods, pnl, robust, scenes
from fx_trader.analysis.core import day_index
from fx_trader.analysis.data import PredSet, Trades, preds_to_trades


# {
#   "責務": {"Options": "分析の設定"},
#   "フィールド": {
#     "coverage": "予測から取引を作る時の自信の上位割合", "cost_bp": "予測から作る取引の往復費用bp", "horizon_min": "先の時間幅(分)",
#     "min_n": "場面で検定する最小件数", "tried": "試した数(Bonferroni)", "event_window_min": "イベントの窓(分)",
#     "lag": "取引CSVのlag列から使う値(Noneは最小)", "seed": "乱数の種", "runs": "再抽出の回数", "max_k": "貪欲探索の最大本数"
#   }
# }
@dataclass
class Options:
    coverage: float = 0.1
    cost_bp: float = 2.0
    horizon_min: float = 60.0
    min_n: int = 30
    tried: int = 1
    event_window_min: float = 60.0
    lag: float | None = None
    seed: int = 0
    runs: int = 1000
    max_k: int = 10


# {
#   "責務": {"analyze_trades": "取引の一覧に、損益・場面・誤り・日単位・手法間・頑健性の全分析をかける"},
#   "処理": ["lag列があれば遅れごとの感度を出し、主な分析は指定(または最小)の遅れの取引で行う", "各分析を順に実行して辞書にまとめる"],
#   "引数": {"tr": "Trades", "opt": "Options"},
#   "戻り値": {"result": "分析結果の辞書"}
# }
def analyze_trades(tr: Trades, opt: Options) -> dict:
    out: dict = {"n_input": len(tr)}
    days_all = day_index(tr.ts_ms)
    out["lag_sensitivity"] = pnl.lag_sensitivity(tr.lag, tr.net, days_all)
    if np.isfinite(tr.lag).any():
        use = opt.lag if opt.lag is not None else float(np.nanmin(tr.lag))
        tr = tr.select(tr.lag == use)
        out["lag_used"] = use
    days = day_index(tr.ts_ms)
    out["n"] = len(tr)
    out["day_range"] = [int(days.min()), int(days.max())] if len(tr) else None
    if len(tr) == 0:
        return out
    out["pnl"] = pnl.pnl_summary(tr.net, days)
    out["cost_sensitivity"] = pnl.cost_sensitivity(tr.gross, tr.cost)
    out["mae_mfe"] = pnl.mae_mfe(tr.mae, tr.mfe, tr.net)
    out["hold"] = pnl.hold_summary(tr.hold_s, tr.net)
    if np.isfinite(tr.conf).any():
        correct = (tr.gross > 0) if np.isfinite(tr.gross).any() else (tr.net > 0)
        out["accuracy"] = measures.accuracy_by_coverage(tr.conf, correct.astype(float), tr.net)
        out["calibration"] = measures.calibration(tr.conf, correct.astype(float))
    out["scenes"] = scenes.scene_report(tr, opt.min_n, event_window_min=opt.event_window_min)
    out["errors"] = {"confident_misses": errors.confident_misses(tr), "loss_streaks": errors.loss_streaks(tr.ts_ms, tr.net),
                     "loss_concentration": errors.loss_concentration(tr)}  # fmt: skip
    dd, dp, _ = daily.daily_series(tr.ts_ms, tr.net)
    out["daily"] = daily.daily_report(dd, dp, runs=opt.runs, seed=opt.seed)
    out["methods"] = methods.methods_report(tr, max_k=opt.max_k)
    t = out["pnl"]["t"]
    out["robust"] = {
        "halves": robust.split_halves(tr), "periods": robust.by_period(tr),
        "sign_flip": robust.sign_flip_test(days, tr.net, seed=opt.seed),
        "bonferroni": robust.bonferroni_check(t, opt.tried),
        # 全期間だけでなく、直近(90/180/365日)の窓と減衰つきの指標、古い成績が今も続くかの判定
        "recency": robust.recency(tr),
    }  # fmt: skip
    return out


# {
#   "責務": {"analyze_pred": "予測1手法分を分析する。正解率(自信別)・較正・IC・ICの減衰・ラベルずらし、さらに自信上位の取引としての全分析"},
#   "引数": {"ps": "PredSet", "opt": "Options", "events": "イベント時刻の配列かNone"},
#   "戻り値": {"result": "pred(予測の指標)とtrades(取引としての分析)の辞書"}
# }
def analyze_pred(ps: PredSet, opt: Options, events=None) -> dict:
    p, y = ps.p, ps.y
    up = (y > 0).astype(float)
    side = np.where(p > 0.5, 1.0, -1.0)
    correct = ((side > 0) == (y > 0)).astype(float)
    net = side * y * 1e4 - opt.cost_bp
    pred = {
        "n": int(len(p)), "symbols": sorted(set(ps.s)), "step_min": ps.step_ms / 60_000,
        "base_up_rate": float(up.mean()) if len(up) else float("nan"),
        "accuracy": measures.accuracy_by_coverage(np.abs(p - 0.5), correct, net),
        "calibration": measures.calibration(p, up),
        "ic": measures.information_coefficient(p, y),
        "ic_by_symbol": {s: measures.information_coefficient(p[ps.s == s], y[ps.s == s]) for s in sorted(set(ps.s))},
        "ic_decay": measures.ic_decay(p, y, ps.s, ps.step_ms),
        "label_shift": robust.label_shift(ps, opt.coverage, opt.cost_bp),
        "cost_bp": opt.cost_bp, "coverage": opt.coverage,
        "recent": robust.pred_windows(ps),
    }  # fmt: skip
    tr = preds_to_trades(ps, opt.coverage, opt.cost_bp, opt.horizon_min, events)
    return {"pred": pred, "trades": analyze_trades(tr, opt)}


# {
#   "責務": {"_f": "数を桁数つきの文字列にする。nan/Noneは『-』"},
#   "引数": {"x": "数", "d": "小数の桁", "pct": "割合を%で出すか"},
#   "戻り値": {"s": "文字列"}
# }
def _f(x, d: int = 2, pct: bool = False) -> str:
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "-"
    return f"{x * 100:.{max(d - 1, 0)}f}%" if pct else f"{x:.{d}f}"


# {
#   "責務": {"format_trades": "取引の分析結果を日本語の文章の行にする"},
#   "引数": {"r": "analyze_trades の結果", "title": "見出し"},
#   "戻り値": {"lines": "文字列の配列"}
# }
def format_trades(r: dict, title: str = "取引の分析") -> list[str]:
    L = [
        f"== {title} (取引{r['n']}件"
        + (f"、入力{r['n_input']}件" if r["n"] != r["n_input"] else "")
        + ") =="
    ]
    if r["n"] == 0:
        return L + ["取引がありません"]
    p = r["pnl"]
    L += ["", "[損益] 単位bp(費用後)",
          f"  平均 {_f(p['mean'])} / 中央値 {_f(p['median'])} / 標準偏差 {_f(p['std'])} / 勝率 {_f(p['win_rate'], 1, True)}",
          f"  歪度 {_f(p['skew'])} / 超過尖度 {_f(p['excess_kurtosis'])} / 分位 " + " ".join(f"{k}={_f(v, 1)}" for k, v in p["quantiles"].items()),
          f"  勝ち平均 {_f(p['avg_win'])} 負け平均 {_f(p['avg_loss'])} 比 {_f(p['win_loss_ratio'])} / PF {_f(p['profit_factor'])} / 損益分岐の正解率 {_f(p['breakeven_win_rate'], 1, True)}",
          f"  t値(日クラスタ) {_f(p['t'])} p={_f(p['p'], 4)} (日数{p['clusters']})"]  # fmt: skip
    if r.get("cost_sensitivity"):
        cs = r["cost_sensitivity"]
        L.append(
            "  費用感度: "
            + " ".join(
                f"x{x['mult']:g}→平均{_f(x['mean'])}(PF{_f(x['profit_factor'])})"
                for x in cs["rows"]
            )
            + f" / 平均が0になる費用倍率 {_f(cs['breakeven_mult'])}"
        )
    if r.get("lag_sensitivity"):
        L.append(
            "  約定遅れ感度: "
            + " ".join(
                f"遅れ{x['lag']:g}→平均{_f(x['mean'])}(勝率{_f(x['win_rate'], 1, True)},n={x['n']})"
                for x in r["lag_sensitivity"]
            )
            + (f" ※主分析は遅れ{r['lag_used']:g}" if "lag_used" in r else "")
        )
    if r.get("mae_mfe"):
        m = r["mae_mfe"]
        L.append(
            f"  MAE 平均{_f(m['mae_mean'])}/最大{_f(m['mae_max'])}  MFE 平均{_f(m['mfe_mean'])}/最大{_f(m['mfe_max'])}  取りこぼし(MFE-損益)平均 {_f(m['giveback_mean'])}"
        )
    else:
        L.append("  MAE/MFE: 列なし(入力にmae_bp, mfe_bpがあれば出す)")
    if r.get("hold"):
        h = r["hold"]
        L.append(
            f"  保有 平均{_f(h['mean_s'], 0)}秒 中央値{_f(h['median_s'], 0)}秒 損益との相関 {_f(h['corr_with_net'])}"
        )
    if r.get("accuracy"):
        L += ["", "[正解率(取引の自信別)] カバレッジ:件数/正解率/平均損益bp"]
        L.append(
            "  "
            + " | ".join(
                f"{x['coverage'] * 100:g}%:{x['n']}/{_f(x['accuracy'], 1, True)}/{_f(x['net_mean_bp'])}"
                for x in r["accuracy"]
            )
        )
        c = r["calibration"]
        L.append(
            f"  較正(取引の自信): Brier {_f(c['brier'], 4)} ECE {_f(c['ece'], 4)} 傾き {_f(c['slope'])}"
        )
    s = r["scenes"]
    L += [
        "",
        f"[場面別] 検定した場面{s['tested']}個。補正p(全体)<{s['alpha']}は{s['significant_count']}個",
    ]
    for lab, items in (("強い", s["strongest"]), ("弱い", s["weakest"])):
        for x in items[:3]:
            L.append(
                f"  {lab}: {x['family']} {x['label']} n={x['n']} 平均{_f(x['mean'])} t={_f(x['t'])} 補正p={_f(x['p_all'], 3)}"
            )
    for fam, rows in s["families"].items():
        if fam in (
            "時間帯(日本時間)",
            "曜日",
            "年",
            "値動きの水準",
            "トレンド/レンジ",
            "イベント前後",
            "銘柄",
            "月",
        ):
            L.append(
                f"  {fam}: "
                + " ".join(
                    f"{x['label']}({x['n']}){_f(x['mean'], 1)}[減衰{_f(x['mean_decayed'], 1)}]"
                    for x in rows
                )
            )
    e = r["errors"]
    cm, ls, lc = e["confident_misses"], e["loss_streaks"], e["loss_concentration"]
    if cm["mode"] == "conf":
        L += [
            "",
            f"[誤り] 確信ミス(自信上位10%): 選んだ{cm['n_selected']}件中の外れ{cm['n_misses']}件 外れ率{_f(cm['miss_rate'], 1, True)}(全体{_f(cm['base_miss_rate'], 1, True)})",
        ]
    else:
        L += [
            "",
            f"[誤り] 自信の列が無いので、費用後の大損(下位5%)の{cm['n_misses']}件を確信ミスの代わりに見る",
        ]
    for x in cm["lifts"][:4]:
        L.append(
            f"  特徴: {x['family']} {x['label']} 確信ミス中{_f(x['share_in_misses'], 1, True)} 全体{_f(x['share_in_all'], 1, True)} lift={_f(x['lift'])}"
        )
    L.append(
        f"  連敗: 負け率{_f(ls['loss_rate'], 1, True)} 最大{ls['max_streak']}連敗(独立なら約{_f(ls['expected_max_iid'], 1)}) 平均{_f(ls['mean_streak'])} 分布 "
        + " ".join(f"{k}連:{v}" for k, v in list(ls["streak_count"].items())[:10])
    )
    L.append(
        f"  損失の集中: 最悪5%の日が全損失の{_f(lc['top5pct_days_share'], 1, True)}、最悪10日が{_f(lc['worst10_days_share'], 1, True)}"
    )
    hs = sorted(lc["hours"], key=lambda x: -x["loss_share"])[:3]
    if hs:
        L.append(
            "  損失が多い時間(日本時間): "
            + " ".join(
                f"{x['hour']:02d}時(損失{_f(x['loss_share'], 1, True)}/取引{_f(x['trade_share'], 1, True)})"
                for x in hs
            )
        )
    d = r["daily"]
    dd = d["drawdown"]
    L += ["", f"[日単位] {d['n_days']}日 日勝率 {_f(d['win_rate'], 1, True)} Wilson {_f(d['win_wilson'][0], 1, True)}〜{_f(d['win_wilson'][1], 1, True)} / 5日ブロック再抽出 {_f(d['win_block_ci'][0], 1, True)}〜{_f(d['win_block_ci'][1], 1, True)}",
          f"  日損益 平均{_f(d['mean'])}bp 標準偏差{_f(d['std'])} 日シャープ{_f(d['sharpe'])} 自己相関 " + " ".join(f"ラグ{k}={_f(v)}" for k, v in d["autocorr"].items()),
          "  最悪の日: " + " ".join(f"{x['pnl']:.1f}bp(日{x['day']})" for x in d["worst_days"][:3]) + f" / 最良 {_f(d['best_day'], 1)}bp",
          f"  ドローダウン 深さ{_f(dd['depth'], 1)}bp 期間{dd['duration_days']}日 谷から回復まで {dd['recovery_days'] if dd['recovery_days'] is not None else '未回復'}日"]  # fmt: skip
    m = r.get("methods")
    if m:
        L += ["", f"[手法間] 手法{len(m['names'])}本"]
        L.append(
            f"  日損益の平均相関 {_f(m['eff_pnl']['mean_corr'])} → 有効な独立本数 {_f(m['eff_pnl']['effective_n'], 1)}(上限1/ρ={_f(m['eff_pnl']['limit_inf'], 1)}) / 誤りの平均相関 {_f(m['eff_error']['mean_corr'])} → {_f(m['eff_error']['effective_n'], 1)}"
        )
        mg = m["marginal"]
        L.append(
            f"  全手法合算(リスク等分): 日勝率 {_f(mg['all']['win_rate'], 1, True)} Wilson下限 {_f(mg['all']['wilson_lo'], 1, True)} 日シャープ {_f(mg['all']['sharpe'])}"
        )
        L.append(
            "  限界貢献(足すと良い順、Wilson下限の差): "
            + " ".join(f"{x['method']}:{_f(x['d_wilson_lo'] * 100, 1)}pt" for x in mg["rows"][:4])
            + " … 悪い側 "
            + " ".join(f"{x['method']}:{_f(x['d_wilson_lo'] * 100, 1)}pt" for x in mg["rows"][-2:])
        )
        if m["greedy"]:
            L.append(
                "  貪欲(日勝率の下限が目的、同じデータで選ぶので過大): "
                + " → ".join(
                    f"+{x['added']}[{_f(x['win_rate'], 1, True)}/下限{_f(x['wilson_lo'], 1, True)}]"
                    for x in m["greedy"]
                )
            )
            g = m["greedy_oos"]
            L.append(
                f"  前半で選び後半で測る: 選択{len(g['selected_first_half'])}本 前半の日勝率 {_f(g['first_half']['win_rate'] if g['first_half'] else None, 1, True)} → 後半 {_f(g['second_half']['win_rate'], 1, True)}(下限{_f(g['second_half']['wilson_lo'], 1, True)}, {g['second_half']['n_days']}日)"
            )
    b = r["robust"]
    h1, h2 = b["halves"]["first"], b["halves"]["second"]
    L += [
        "",
        f"[頑健性] 前半 平均{_f(h1['mean'])}(日勝率{_f(h1['daily_win_rate'], 1, True)},t={_f(h1['t'])}) 後半 平均{_f(h2['mean'])}(日勝率{_f(h2['daily_win_rate'], 1, True)},t={_f(h2['t'])}) 符号一致={'はい' if b['halves']['same_sign'] else 'いいえ'}",
    ]
    L.append(
        "  年別: "
        + " ".join(f"{x['label']}:{_f(x['mean'], 1)}(n={x['n']})" for x in b["periods"]["years"])
    )
    pq = b["periods"]
    L.append(
        f"  四半期: {len(pq['quarters'])}期 プラスの割合 {_f(pq['quarter_positive_share'], 1, True)} 四半期平均の平均 {_f(pq['quarter_mean_of_means'])} 全体平均 {_f(pq['pooled_mean'])}"
    )
    L.append(
        f"  符号反転の対照: 観測平均 {_f(b['sign_flip']['observed_mean'])} p={_f(b['sign_flip']['p_value'], 4)}"
    )
    bf = b["bonferroni"]
    L.append(
        f"  Bonferroni(試した数{bf['tried']}): 必要z={_f(bf['required_z'])} t={_f(bf['t'])} → {'通過' if bf['passes'] else '不通過'} 補正p={_f(bf['p_corrected'], 4)}"
    )
    return L + format_recency(b["recency"])


# {
#   "責務": {"format_recency": "全期間・直近の窓・減衰つきの日勝率・日平均・日シャープと、日勝率の変化点・継続の判定を日本語の行にする"},
#   "引数": {"r": "robust.recency の結果"},
#   "戻り値": {"lines": "文字列の配列"}
# }
def format_recency(r: dict) -> list[str]:
    def one(label, x):
        return f"{label}: {x['days']}日 日勝率{_f(x['win_rate'], 1, True)} 日平均{_f(x['mean'])} 日シャープ{_f(x['sharpe'])}"

    L = ["", "[最近と全期間] " + one("全期間", r["full"])]
    for w, x in r["windows"].items():
        L.append("  " + one(f"直近{w}日", x) + f"(日勝率の差 {_f(r['win_gap'][w] * 100, 1)}pt)")
    L.append("  " + one(f"減衰つき(半減期{r['halflife_days']:g}日)", r["decayed"]))
    cp = r["win_change"]
    if cp["index"] is not None:
        L.append(
            f"  日勝率の変化点: {cp['index']}日目 {_f(cp['before'], 1, True)}→{_f(cp['after'], 1, True)} t={_f(cp['t'])} {'変化あり' if cp['changed'] else '変化なし'}"
        )
    L.append(
        f"  古い成績は今も続いているか: {'続いている' if r['still_holds'] else '続いていない(直近365日の日平均が負か、日勝率が5pt超下がった)'}"
    )
    return L


# {
#   "責務": {"format_pred": "予測の指標(正解率・較正・IC・減衰・ラベルずらし)を日本語の文章の行にする"},
#   "引数": {"r": "analyze_pred の pred 部分", "title": "見出し"},
#   "戻り値": {"lines": "文字列の配列"}
# }
def format_pred(r: dict, title: str) -> list[str]:
    c = r["calibration"]
    L = [
        f"##### {title} #####",
        f"[予測] {r['n']}行 銘柄{len(r['symbols'])} 間隔{r['step_min']:g}分 上がった率{_f(r['base_up_rate'], 1, True)} 費用{r['cost_bp']:g}bp(取引化は上位{r['coverage'] * 100:g}%)",
    ]
    L.append(
        "  正解率(自信別) カバレッジ:件数/正解率/費用後平均bp: "
        + " | ".join(
            f"{x['coverage'] * 100:g}%:{x['n']}/{_f(x['accuracy'], 2, True)}/{_f(x['net_mean_bp'])}"
            for x in r["accuracy"]
        )
    )
    L.append(
        f"  較正 Brier {_f(c['brier'], 5)} ECE {_f(c['ece'], 5)} 傾き {_f(c['slope'])}(1が理想) 切片 {_f(c['intercept'], 3)}"
    )
    L.append(
        "  十分位(予測→実際): "
        + " ".join(f"{x['p_mean']:.3f}→{x['rate']:.3f}" for x in c["deciles"])
    )
    L.append(
        f"  IC {_f(r['ic']['ic'], 4)} 順位IC {_f(r['ic']['rank_ic'], 4)} / 銘柄別順位IC "
        + " ".join(f"{s}:{_f(v['rank_ic'], 3)}" for s, v in r["ic_by_symbol"].items())
    )
    L.append(
        "  順位ICの減衰(予測から遅れて始まる先のリターン): "
        + " ".join(f"{x['lag_min']:g}分:{_f(x['rank_ic'], 4)}" for x in r["ic_decay"])
    )
    L.append(
        "  ラベルずらしの対照(0が本物): "
        + " | ".join(
            f"{x['shift']}行:正解率{_f(x['accuracy'], 2, True)}/平均{_f(x['mean_net_bp'])}bp/IC{_f(x['rank_ic'], 4)}"
            for x in r["label_shift"]
        )
    )
    rc = r["recent"]
    L.append(
        "  最近の窓(正解率/AUC): 全期間 "
        + f"{_f(rc['full']['accuracy'], 2, True)}/{_f(rc['full']['auc'], 4)}"
        + "".join(
            f" | 直近{w}日 {_f(x['accuracy'], 2, True)}/{_f(x['auc'], 4)}"
            for w, x in rc["windows"].items()
        )
        + f" | 減衰つき(半減期{rc.get('halflife_days', 180):g}日) {_f(rc['decayed']['accuracy'], 2, True)}/{_f(rc['decayed']['auc'], 4)}"
    )
    return L


# {
#   "責務": {"sanitize": "JSON化のため、numpyの値をPythonの値にし、nan/infをNoneにする"},
#   "引数": {"x": "任意の入れ子の値"},
#   "戻り値": {"y": "JSON化できる値"}
# }
def sanitize(x):
    if isinstance(x, dict):
        return {str(k): sanitize(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [sanitize(v) for v in x]
    if isinstance(x, np.ndarray):
        return sanitize(x.tolist())
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        return float(x) if np.isfinite(x) else None
    if isinstance(x, (np.bool_,)):
        return bool(x)
    return x
