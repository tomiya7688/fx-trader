# {
#   "責務": {"modes.status": "モードの状態を、利用者が読める文の一覧にする"},
#   "補足": ["状態の画面と modes コマンドが使います。保存した記録は変えません"]
# }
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

# 承認の状態の表示。取り消しの段階に、承認済みを足したもの
APPROVAL_TEXT = {"valid": "承認済み", **REVOKE_TEXT}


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
        parts.append("承認済み" if item.approved else "未承認")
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
