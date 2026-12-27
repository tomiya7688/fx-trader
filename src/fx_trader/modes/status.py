# {
#   "責務": {"modes.status": "モードの状態を、利用者が読める文の一覧にする"},
#   "補足": ["状態の画面と modes コマンドが使います。保存した記録は変えません"]
# }
from collections.abc import Sequence

from fx_trader.ledger.records import SCOPE_ALL
from fx_trader.modes.state import ModeState

_NAMES = {"evaluation": "評価", "practice": "実践", "emergency": "緊急停止"}
_BLOCKS = {"emergency": "緊急停止の後", "review": "見直しが必要", "model": "手法を変えたモデル"}
# 承認の取り消しの段階の表示。画面と共通で使う
REVOKE_TEXT = {
    "requested": "承認の取消中",
    "retry": "承認の取消中(再試行)",
    "failed": "取消失敗(利用者の確認待ち)",
    "done": "取消済み",
}

# 判定の名前ごとの、満たしていない時の短い日本語。画面と記録で共通に使う
# {
#   "責務": {"CHECK_TEXT": "昇格の判定の名前から、満たしていない時の短い日本語を引く"},
#   "補足": ["キーはCHECKSとSTRICT_CHECKSの全部。C1〜C10は設計書の基準の番号に合わせる"]
# }
CHECK_TEXT = {
    "model_fixed": "手法の版を固定していません",
    "days": "取引日の数が足りません",
    "trades": "取引の件数が足りません",
    "day_win": "日の勝率が基準に届いていません",
    "positive_total": "損益の合計が正ではありません",
    "profit_factor": "利益合計÷損失合計が基準に届いていません",
    "drawdown": "最大の下落が基準を超えています",
    "no_global_hit": "全体の停止ルールに当たっています",
    "no_symbol_hit": "銘柄の停止ルールに当たっています",
    "order_confirmed": "注文の確認が済んでいません",
    "c1_hac": "C1 費用の後の利益が正と言えません",
    "c2_span": "C2 件数か評価期間が足りません",
    "c3_stable": "C3 年ごとの安定が基準を満たしていません",
    "c4_drawdown": "C4 最大の下落が基準を超えています",
    "c5_ruin": "C5 破産の確率が基準を超えています",
    "c6_multiple": "C6 多重検定の基準を満たしていません",
    "c7_both_accounts": "C7 2つの口座が揃って勝っていません",
    "c8_cost": "C8 費用の割合が基準を超えています",
    "c9_holdout": "C9 確認期間の結果が基準を満たしていません",
    "c10_portfolio": "C10 全体の成績を下げています",
}
# 取引の対象でも注文が出ないことを必ず示す文。設定が無効の時も、接続が無い時も出ない
ORDER_NOTE = "注文は出ません: 設定で無効、または実際の注文は業者へ未接続のため"
# 画面に並べる未達の基準の最大の件数。残りは件数だけで示す
_SHOWN_REASONS = 3


# {
#   "責務": {"describe": "全体と、記録のある銘柄のモードを、1行ずつの文にする"},
#   "処理": [
#     "全体を先頭にし、銘柄は名前の順に並べる",
#     "モード、承認の有無、評価に入った理由、自動で戻さない理由を書く",
#     "状態を捨てたことがあれば、最後に知らせる"
#   ],
#   "引数": {"state": "モードの状態"},
#   "戻り値": {"lines": "文の一覧"}
# }
def describe(state: ModeState) -> list[str]:
    names = [SCOPE_ALL, *sorted(name for name in state.scopes if name != SCOPE_ALL)]
    lines = []
    for name in names:
        item = state.scope(name)
        parts = [f"{'全体' if name == SCOPE_ALL else name}: {_NAMES[item.mode]}"]
        trading = item.mode == "practice" and state.can_trade_real(name)
        parts.append(standing_text(item.approved, trading))
        if item.revoke is not None:
            parts.append(REVOKE_TEXT[item.revoke])
        if item.reasons:
            parts.append("理由 " + ",".join(item.reasons))
        # 実践中の銘柄は「自動で戻さない」の対象外。全体から継承した理由は表示しない
        blocked = [
            _BLOCKS[k]
            for k in state.blocked(name, inherited=item.mode != "practice")
            if k in _BLOCKS and item.approved
        ]
        if blocked:
            parts.append("自動で戻さない: " + "、".join(blocked))
        lines.append(" / ".join(parts))
    if state.resets:
        lines.append("保存した状態を読めないため、評価モードで起動しました")
    return lines


# {
#   "責務": {"standing_text": "承認と取引の対象の段階を、利用者の短い文にする"},
#   "処理": [
#     "承認していなければ未承認にする",
#     "取引の対象なら、承認済み・取引の対象と注文が出ない理由を付ける",
#     "それ以外は承認済み・基準待ち(取引しない)と、満たしていない基準を付ける"
#   ],
#   "引数": {
#     "approved": "利用者が承認したか",
#     "trading": "実践で、実際のお金の取引の対象か",
#     "reasons": "満たしていない基準や待ちの理由の文の一覧"
#   },
#   "戻り値": {"text": "画面に出す文"}
# }
def standing_text(approved: bool, trading: bool, reasons: Sequence[str] = ()) -> str:
    if not approved:
        return "未承認"
    if trading:
        return f"承認済み・取引の対象({ORDER_NOTE})"
    text = "承認済み・基準待ち(取引しない)"
    if reasons:
        shown = "、".join(list(reasons)[:_SHOWN_REASONS])
        rest = len(reasons) - _SHOWN_REASONS
        text += f": {shown}" + (f" ほか{rest}件" if rest > 0 else "")
    return text


# {
#   "責務": {"row_approval_text": "銘柄や全体の行の承認欄の文を、取り消しの段階を含めて作る"},
#   "処理": [
#     "承認の状態が無ければ未承認にする",
#     "取り消しの段階があれば、その文を使う",
#     "承認済みなら、standing_textで段階の文にする"
#   ],
#   "引数": {
#     "approval": "承認の状態(valid、requested、retry、failed、done、またはNone)",
#     "trading": "実際のお金の取引の対象か", "reasons": "満たしていない基準や待ちの理由"
#   },
#   "戻り値": {"text": "承認欄の文"}
# }
def row_approval_text(approval: str | None, trading: bool, reasons: Sequence[str] = ()) -> str:
    if approval is None:
        return "未承認"
    if approval != "valid":
        return REVOKE_TEXT.get(approval, "未承認")
    return standing_text(True, trading, reasons)


# {
#   "責務": {"waiting_reasons": "銘柄の行で、取引しない理由を日本語の文の一覧にする"},
#   "処理": ["緊急停止なら、その理由だけを返す", "それ以外は満たしていない基準の文を返す"],
#   "引数": {"mode": "銘柄のモード", "unmet": "満たしていない基準の名前"},
#   "戻り値": {"reasons": "理由の文の一覧"}
# }
def waiting_reasons(mode: str, unmet: Sequence[str]) -> list[str]:
    if mode == "emergency":
        return ["緊急停止中です"]
    return [CHECK_TEXT.get(name, name) for name in unmet]


# {
#   "責務": {"overall_reasons": "全体の行で、取引しない理由を日本語の文の一覧にする"},
#   "処理": ["全体のモードに応じて、評価中か緊急停止中の文を返す。実践なら空"],
#   "引数": {"mode": "全体のモード"},
#   "戻り値": {"reasons": "理由の文の一覧"}
# }
def overall_reasons(mode: str) -> list[str]:
    return {"evaluation": ["全体が評価中です"], "emergency": ["全体が緊急停止中です"]}.get(mode, [])
