# {
#   "責務": {"modes.gate": "運用モードの状態を、trader の注文と決済に結び付ける"},
#   "補足": [
#     "guarded_submit: 建ての注文を出す前に、モードが許すかを確かめる。許さなければ業者を呼ばない",
#     "close_real: 停止ルールで評価になった対象の、実の建玉を決済の手順で閉じる",
#     "実際の業者への接続は、GuardedBrokerで包み、ModeManager.live_gate の門を渡します",
#     "仮想口座の trader は、緊急停止でも建ててよいので guarded_submit の口座をvirtualにします",
#     "識別子がmain以外の口座は、実口座の注文に決して流れません。guarded_submit が拒否します"
#   ]
# }
from collections.abc import Sequence

from fx_trader.ledger.records import ACCOUNT_MAIN, SCOPE_ALL, ModeChange
from fx_trader.modes.manager import ModeManager, closes_real
from fx_trader.trading.records import OrderRequest
from fx_trader.trading.trader import SubmitResult, Trader

# 停止ルールによる決済の理由。緊急停止中は trader が行わない(設計書の優先順位)
STOP_RULE = "stop_rule"


# {
#   "責務": {"guarded_submit": "モードが許す時だけ、建ての注文を trader に渡す"},
#   "処理": [
#     "実口座の注文で、口座の識別子がmain以外なら、業者を呼ばずにaccountの理由で拒否する",
#     "仮想口座は常に許す(評価は止めない)",
#     "実口座は、全体と銘柄が実践の時だけ許す。許さなければ業者を呼ばずにmodeの理由を返す"
#   ],
#   "引数": {
#     "manager": "モードの管理", "trader": "口座の trader", "request": "注文の依頼",
#     "stop_price": "逆指値の価格", "account": "virtualかreal",
#     "account_id": "口座の識別子。Noneはモードの管理の識別子"
#   },
#   "戻り値": {
#     "result": "結果。識別子が不正なら order がNone、reason が account。",
#     "result(続き)": "モードが許さなければ order がNone、reason が mode"
#   }
# }
def guarded_submit(
    manager: ModeManager,
    trader: Trader,
    request: OrderRequest,
    stop_price: float,
    account: str,
    account_id: str | None = None,
) -> SubmitResult:
    owner = manager.account_id if account_id is None else account_id
    if account == "real" and (owner != ACCOUNT_MAIN or manager.account_id != ACCOUNT_MAIN):
        return SubmitResult(None, "account")
    if not manager.may_enter(account, request.symbol):
        return SubmitResult(None, "mode")
    return trader.submit_entry(request, stop_price)


# {
#   "責務": {"close_real": "停止ルールで評価になった対象の、実の建玉の決済を始める"},
#   "処理": [
#     "停止の変更の対象を集める。全体なら全建玉、銘柄ならその銘柄の建玉",
#     "trader の決済の手順(逆指値の取消、決済、確認)を始める。理由はstop_rule"
#   ],
#   "引数": {"trader": "実口座の trader", "changes": "ModeManager が保存した変更", "ts_ms": "時刻"},
#   "戻り値": {"ids": "決済の手順を始めた建玉の番号"},
#   "補足": ["緊急停止の変更では何もしません。建玉は自動で決済しません"]
# }
def close_real(trader: Trader, changes: Sequence[ModeChange], ts_ms: int) -> list[str]:
    scopes = closes_real(changes)
    if SCOPE_ALL in scopes:
        return trader.close_all(STOP_RULE, ts_ms)
    started: list[str] = []
    if not scopes:
        return started
    for position in trader.broker.list_positions():
        if position.symbol in scopes and trader.request_close(
            position.position_id, STOP_RULE, ts_ms
        ):
            started.append(position.position_id)
    return started
