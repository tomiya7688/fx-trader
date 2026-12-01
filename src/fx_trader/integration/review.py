# {
#   "責務": {
#     "review": "統合の結果を、毎回(常に)分析して保存する。どの手法の評価が勝ち・負けにつながったかの寄与・反実仮想・選択の腕・信頼度の較正・負けの日の解剖・追加の指標・直近の窓を、1つの記録にまとめる"
#   },
#   "補足": [
#     "integrateコマンドは、結果の表示のたびにこの分析を走らせ、記録を追記します(--review-out)",
#     "日の締め(日本時間7:00)の後の運用でも、同じ関数を呼びます。記録は、状態の画面と次の改善の入力になります",
#     "記録は1行1件のJSON(追記)。最新の行が現在の状態です"
#   ]
# }
import json
from pathlib import Path
from typing import Any

import numpy as np

from fx_trader.integration.attribution import (
    leave_one_out,
    loss_day_autopsy,
    reliability_calibration,
    selection_skill,
    stream_attribution,
)
from fx_trader.integration.combiner import CombinerResult, Policy
from fx_trader.integration.expected_profit_eval import expected_profit_review
from fx_trader.integration.metrics import daily_metrics, extended_metrics, recent_windows
from fx_trader.integration.streams import StreamBook


# {
#   "責務": {"review_run": "統合の結果を、全部の角度で分析した記録にする(期待損益の較正・決定の良し悪し・円の損益も毎回出す)"},
#   "引数": {
#     "book": "表(pnlは、費用が入っていれば費用後)", "res": "CombinerResult", "policy_key": "方針の鍵", "now_ms": "記録の時刻(UTCミリ秒)",
#     "policy": "期待損益の予測に使うPolicy(半減期・縮め)。省略は既定", "yen_cfg": "円の評価の設定(budget/frac/lev/cap)。省略は既定"
#   },
#   "戻り値": {"record": "JSONにできる辞書。expected_profit に期待損益の較正を入れる"}
# }
def review_run(
    book: StreamBook,
    res: CombinerResult,
    policy_key: str,
    now_ms: int,
    policy: Policy | None = None,
    yen_cfg: dict | None = None,
) -> dict[str, Any]:
    act = res.active
    attr = stream_attribution(book, res)
    return {
        "now_ms": int(now_ms),
        "policy": policy_key,
        "last_day": int(book.days[-1]),
        "overall": daily_metrics(res.pnl[act], act[act]),
        "extended": extended_metrics(res.pnl[act]),
        "recent": {k: v for k, v in recent_windows(res.pnl, res.active).items()},
        "top_contributors": attr[:10],
        "worst_contributors": attr[-10:][::-1],
        "leave_one_out": leave_one_out(book, res, top=15)[:10],
        "selection_skill": selection_skill(book, res),
        "reliability_calibration": reliability_calibration(book),
        "loss_day_autopsy": loss_day_autopsy(book, res, top=10),
        "expected_profit": expected_profit_review(book, res, policy or Policy(), yen_cfg),
        "n_streams": int(len(book.names)),
        "n_active_days": int(act.sum()),
    }


# {
#   "責務": {"save_review": "分析の記録を、JSON行として追記する"},
#   "引数": {"record": "review_runの結果", "path": "追記先"},
#   "副作用": {"ファイル": "1行を追記する"}
# }
def save_review(record: dict[str, Any], path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    def conv(o):
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
        raise TypeError(type(o))

    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False, default=conv) + "\n")


# {
#   "責務": {"format_review": "分析の記録を、短い日本語の文にする(画面・ログ用)"},
#   "引数": {"record": "review_runの結果"},
#   "戻り値": {"lines": "行の一覧"}
# }
def format_review(record: dict[str, Any]) -> list[str]:
    out = []
    sk = record.get("selection_skill") or {}
    if sk:
        out.append(
            f"[選択の腕] 重みと実現の順位相関{sk.get('mean_rank_corr', 0):+.2f} 重み付き的中{sk['weighted_hit'] * 100:.0f}% "
            f"等配分との差{sk['vs_equal_weight_bp']:+.1f}bp/日 日勝率 統合{sk['win_rate_weighted'] * 100:.0f}% / 等配分{sk['win_rate_equal'] * 100:.0f}%"
        )
    for r in record.get("top_contributors", [])[:3]:
        out.append(
            f"[寄与の上位] {r['stream']}: 合計{r['total_bp']:+.0f}bp 勝ちの日{r['on_win_days_bp']:+.0f} 負けの日{r['on_loss_days_bp']:+.0f}"
        )
    for r in record.get("worst_contributors", [])[:3]:
        out.append(
            f"[寄与の下位] {r['stream']}: 合計{r['total_bp']:+.0f}bp 負けの日の主因{r['worst_contributor_on_loss_days']}回"
        )
    for r in record.get("leave_one_out", [])[:3]:
        out.append(
            f"[外すと] {r['stream']}: 日勝率{r['win_rate_change'] * 100:+.1f}pt 日平均{r['mean_change_bp']:+.1f}bp"
        )
    cal = record.get("reliability_calibration") or []
    if cal:
        out.append(
            "[信頼度の較正] 推定→実現(十分位): "
            + " ".join(f"{c['est_mean']:+.2f}→{c['realized_mean']:+.2f}" for c in cal[::3])
        )
    out.extend(format_expected_profit(record.get("expected_profit") or {}))
    for r in record.get("loss_day_autopsy", [])[:3]:
        out.append(
            f"[負けの日] 日{r['day']} {r['total_bp']:+.0f}bp 主因{r['worst_stream']}({r['its_bp']:+.0f}bp 重み{r['its_weight']:.2f}) 場面{r['context']}"
        )
    return out


# {
#   "責務": {"format_expected_profit": "期待損益の較正・決定の良し悪し・円の損益を、短い日本語の行にする"},
#   "引数": {"ep": "record['expected_profit']"},
#   "戻り値": {"lines": "行の一覧。稼働日が足りなければ空"}
# }
def format_expected_profit(ep: dict[str, Any]) -> list[str]:
    out = []
    pc, sc = ep.get("portfolio_calibration") or {}, ep.get("stream_calibration") or {}
    if pc.get("slope") is not None:
        out.append(
            f"[期待損益の較正・統合(日)] 傾き{pc['slope']:.2f}(1が較正済み) 順位相関{pc['spearman']:+.2f} "
            f"偏り(実現-予測){pc['bias']:+.1f}bp 90%区間の被覆{pc['interval90_coverage'] * 100:.0f}% 下限が負の日{pc['lower_negative_days']}"
        )
        out.append(
            "  十分位(予測→実現bp): "
            + " ".join(
                f"{d['pred_mean']:+.0f}→{d['real_mean']:+.0f}"
                for d in pc["deciles"][:: max(1, len(pc["deciles"]) // 5)]
            )
        )
    if sc.get("slope") is not None:
        out.append(
            f"[期待損益の較正・流れ×日] 傾き{sc['slope']:.2f} 順位相関{sc['spearman']:+.2f} 偏り{sc['bias']:+.1f}bp 符号の的中{(sc['sign_hit'] or 0) * 100:.0f}% 被覆{sc['interval90_coverage'] * 100:.0f}%"
        )
    dq = ep.get("decision_quality") or {}
    if dq:
        sk, tk, ab, al = dq["skip"], dq["taken"], dq["abstain_days"], dq["allocation"]
        if sk.get("n"):
            out.append(
                f"[決定の良し悪し] 見送り{sk['n']}件 実現平均{sk['mean_bp']:+.1f}bp 負だった割合{sk['share_negative'] * 100:.0f}%"
                f"(建てた分の平均{tk.get('mean_bp', 0):+.1f}bp) 評価モードの見送り{ab['n']}日"
            )
        if al.get("mean_tv") is not None:
            eff = al.get("mean_efficiency")
            out.append(
                f"[配分] 事後の最適比との距離{al['mean_tv']:.2f} シャープ効率{'-' if eff is None else f'{eff:.2f}'} 後悔(事後の最良の単体との差){al['total_regret_vs_best_single_bp']:+.0f}bp"
            )
    y = (ep.get("yen") or {}).get("全期間")
    if y:
        out.append(
            f"[層の円の損益 予算{ep['yen_cfg']['budget']:,.0f}円] 合計{y['total_yen']:+,.0f} 日勝率{y['win_all'] * 100:.1f}%(下限{y['win_all_wilson_low'] * 100:.0f}%、稼働日だけ{y['win_active'] * 100:.0f}%) "
            f"最悪{y['worst_yen']:+,.0f} DD{y['maxdd_yen']:,.0f} 最小注文で見送り{ep.get('min_order_skipped', 0)}件"
        )
        for k in ("直近365日", "直近180日", "直近90日"):
            w = ep["yen"].get(k)
            if w:
                out.append(
                    f"  {k}: 合計{w['total_yen']:+,.0f}円 日勝率{w['win_all'] * 100:.1f}%(下限{w['win_all_wilson_low'] * 100:.0f}%)"
                )
    return out
