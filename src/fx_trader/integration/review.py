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
from fx_trader.integration.combiner import CombinerResult
from fx_trader.integration.metrics import daily_metrics, extended_metrics, recent_windows
from fx_trader.integration.streams import StreamBook


# {
#   "責務": {"review_run": "統合の結果を、全部の角度で分析した記録にする"},
#   "引数": {"book": "表", "res": "CombinerResult", "policy_key": "方針の鍵", "now_ms": "記録の時刻(UTCミリ秒)"},
#   "戻り値": {"record": "JSONにできる辞書"}
# }
def review_run(
    book: StreamBook, res: CombinerResult, policy_key: str, now_ms: int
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
    for r in record.get("loss_day_autopsy", [])[:3]:
        out.append(
            f"[負けの日] 日{r['day']} {r['total_bp']:+.0f}bp 主因{r['worst_stream']}({r['its_bp']:+.0f}bp 重み{r['its_weight']:.2f}) 場面{r['context']}"
        )
    return out
