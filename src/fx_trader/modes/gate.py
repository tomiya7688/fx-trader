# {
#   "責務": {"modes.gate": "運用モードの状態を、trader の注文と決済に結び付ける"},
#   "補足": [
#     "guarded_submit: 建ての注文を出す前に、モードが許すかを確かめる。許さなければ業者を呼ばない",
#     "close_real: 停止ルールで評価になった対象の、実の建玉を決済の手順で閉じる",
#     "実際の業者への接続は、GuardedBrokerで包み、ModeManager.live_gate の門を渡します",
#     "仮想口座の trader は、緊急停止でも建ててよいので guarded_submit の口座をvirtualにします",
#     "識別子がmain以外の口座は、実口座の注文に決して流れません。guarded_submit が拒否します",
#     "advance_revocations: 承認の取り消し中の対象の、新規建ての未約定注文を取り消して段階を進める",
#     "即時決済は建玉ごとに1回だけ始めます。失敗しても、利用者が取り消しを依頼し直すまで送りません"
#   ]
# }
from collections.abc import Sequence

from fx_trader.brokers.errors import SpecUnconfirmed
from fx_trader.ledger.records import ACCOUNT_MAIN, SCOPE_ALL, ModeChange
from fx_trader.ledger.records import Order as LedgerOrder
from fx_trader.modes.manager import ModeError, ModeManager, closes_real
from fx_trader.trading.broker import BrokerError, OrderNotFound
from fx_trader.trading.records import UNSETTLED_STATES, OrderRequest, OrderState
from fx_trader.trading.trader import SubmitResult, Trader

# 停止ルールによる決済の理由。緊急停止中は trader が行わない(設計書の優先順位)
STOP_RULE = "stop_rule"
# 利用者が選んだ即時決済の理由。利用者の操作として扱う
REVOKE_CLOSE = "user"
# 記録の注文の、決着していない状態
_OPEN_LEDGER_STATES = frozenset(state.value for state in UNSETTLED_STATES)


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


# {
#   "責務": {"advance_revocations": "承認の取り消し中の対象を、1段階ずつ進める"},
#   "処理": [
#     "取消失敗の対象は、利用者の操作を待つので何もしない(即時決済の指定だけは進める)",
#     "業者の一覧を取れない間は、記録せずに取消要求のままにする",
#     "本番の口座で即時決済を選び、業者がない(trader が None)間は、決済を始められないので進めない",
#     "受付済みの新規建ての注文だけを取り消す。逆指値と決済の注文は触らない",
#     "取消が失敗か応答なしなら再試行を記録し、上限の回数で取消失敗にする",
#     "送信中と不明の注文(手元と記録)が残る間は、取消済みにしない",
#     "即時決済は注文の取消の後に始め、建玉を取り直して0件を確かめるまで取消済みにしない",
#     "取り消した後に一覧を取り直し、未約定が0件なら取消済みにする",
#     "一覧を取れるのに、取消要求か最後の決済の開始から期限を超えても終わらなければ取消失敗にする"
#   ],
#   "引数": {
#     "manager": "モードの管理", "now_ms": "時刻",
#     "trader": "実口座の trader。実の接続がなければNone",
#     "recorded": "記録の注文。古い順"
#   },
#   "戻り値": {"changes": "保存した変更"},
#   "エラー": {"LedgerWriteError": "保存できない"}
# }
def advance_revocations(
    manager: ModeManager,
    now_ms: int,
    trader: Trader | None,
    recorded: Sequence[LedgerOrder] = (),
) -> list[ModeChange]:
    out: list[ModeChange] = []
    for scope in manager.pending_revocations():
        item = manager.state.scope(scope)
        # 即時決済を選んだ本番の取消は、業者に接続できない間は決済を始められないので進めない
        if item.revoke_close_now and trader is None and manager.account_id == ACCOUNT_MAIN:
            continue
        close_now = trader is not None and item.revoke_close_now
        waited = now_ms - (item.revoke_ms or 0)
        early = item.revoke == "retry" and waited < manager.config.revoke_retry_s * 1000
        if item.revoke == "failed" or early:
            if close_now:
                out += _close_positions(manager, trader, scope, now_ms)[0]
            continue
        failed: list[str] = []
        listed: dict[str, OrderState] = {}
        if trader is not None:
            try:
                for order in _entries(trader.broker.list_orders(), scope):
                    if order.state is OrderState.ACCEPTED and not _cancel(
                        trader, order.client_id, now_ms
                    ):
                        failed.append(order.client_id)
                listed = {
                    order.client_id: order.state
                    for order in _entries(trader.broker.list_orders(), scope)
                }
            except BrokerError:
                if not failed:
                    if close_now:
                        out += _close_positions(manager, trader, scope, now_ms)[0]
                    continue
        remaining: list[str] | None = []
        if close_now:
            changes, remaining = _close_positions(manager, trader, scope, now_ms)
            out += changes
        item = manager.state.scope(scope)
        if failed:
            last = item.revoke_tries + 1 >= manager.config.revoke_max_tries
            step = "failed" if last else "retry"
            out += manager.record_revoke(scope, step, now_ms, "注文: " + ",".join(failed))
            continue
        # 建玉の一覧を取れない間は、取消済みにも取消失敗にもしない
        if remaining is None:
            continue
        unsettled = _unconfirmed(manager, scope, trader, listed, recorded)
        if not unsettled and not remaining:
            out += manager.record_revoke(scope, "done", now_ms)
            continue
        since = max([item.revoke_request_ms, *item.revoke_closed.values()])
        if now_ms - since >= manager.config.revoke_confirm_s * 1000:
            parts = [("注文", unsettled), ("建玉", remaining)]
            note = " ".join(f"{name}: {','.join(ids)}" for name, ids in parts if ids)
            out += manager.record_revoke(scope, "failed", now_ms, note)
    return out


# {
#   "責務": {"confirm_revoked": "取消失敗の利用者の確認を、即時決済を失わない形で受け付ける"},
#   "処理": [
#     "本番の口座で即時決済を選んだ取消失敗は、業者がなければ確認を断る(建玉を確かめられない)",
#     "取消失敗で即時決済を選んでいれば、まだ始めていない決済を先に始める",
#     "建玉の一覧を取れなければ、確認を断って取消失敗のままにする",
#     "それ以外は運用モードの確認に渡す"
#   ],
#   "引数": {
#     "manager": "モードの管理", "scope": "allか銘柄", "now_ms": "時刻",
#     "trader": "実口座の trader。実の接続がなければNone"
#   },
#   "戻り値": {"changes": "保存した変更"},
#   "エラー": {
#     "ModeError": "取消失敗でない、建玉の一覧を取れない",
#     "LedgerWriteError": "保存できない"
#   }
# }
def confirm_revoked(
    manager: ModeManager, scope: str, now_ms: int, trader: Trader | None
) -> list[ModeChange]:
    item = manager.state.scope(scope)
    out: list[ModeChange] = []
    # 本番の即時決済は、業者に接続できないと建玉を確かめられないので、確認を断って取消失敗のままにする
    if (
        trader is None
        and item.revoke == "failed"
        and item.revoke_close_now
        and manager.account_id == ACCOUNT_MAIN
    ):
        raise ModeError(f"{scope}は業者に接続できず、建玉を確かめられないため取消済みにできません")
    if trader is not None and item.revoke == "failed" and item.revoke_close_now:
        out, remaining = _close_positions(manager, trader, scope, now_ms)
        if remaining is None:
            raise ModeError(
                f"{scope}は建玉の一覧を取れず、即時決済を始められないため、取消済みにできません"
            )
    return out + manager.confirm_revoked(scope, now_ms)


# {
#   "責務": {"_entries": "対象の銘柄の、新規建ての注文だけを取り出す"},
#   "処理": ["目的がentryで、対象がallか同じ銘柄の注文を残す"],
#   "引数": {"orders": "口座の注文", "scope": "allか銘柄"},
#   "戻り値": {"orders": "新規建ての注文"}
# }
def _entries(orders, scope: str) -> list:
    return [o for o in orders if o.purpose == "entry" and scope in (SCOPE_ALL, o.symbol)]


# {
#   "責務": {"_cancel": "注文1件の取消を依頼し、決着したかを返す"},
#   "処理": [
#     "業者が注文を知らないと答えたら決着とする",
#     "失敗と応答なし、仕様が未確認で送っていない場合は決着していない"
#   ],
#   "引数": {"trader": "実口座の trader", "client_id": "注文の番号", "now_ms": "時刻"},
#   "戻り値": {"ok": "決着したらTrue"}
# }
def _cancel(trader: Trader, client_id: str, now_ms: int) -> bool:
    try:
        result = trader.broker.cancel_order(client_id, now_ms)
    except OrderNotFound:
        return True
    except SpecUnconfirmed:
        # 業者へ送っていないので、決着していない
        return False
    except BrokerError:
        return False
    return result.state not in UNSETTLED_STATES


# {
#   "責務": {"_unconfirmed": "決着を確かめられない新規建ての注文の番号を返す"},
#   "処理": [
#     "業者の一覧の決着していない注文を集める",
#     "手元と記録の決着していない注文は、業者の一覧で決着を確かめられなければ集める"
#   ],
#   "引数": {
#     "manager": "モードの管理", "scope": "allか銘柄", "trader": "実口座の trader かNone",
#     "listed": "業者の一覧の注文番号と状態", "recorded": "記録の注文。古い順"
#   },
#   "戻り値": {"ids": "注文の番号。番号順"}
# }
def _unconfirmed(
    manager: ModeManager,
    scope: str,
    trader: Trader | None,
    listed: dict[str, OrderState],
    recorded: Sequence[LedgerOrder],
) -> list[str]:
    pending = {cid for cid, state in listed.items() if state in UNSETTLED_STATES}
    latest = {
        order.order_id: order
        for order in recorded
        if order.account == "real" and order.account_id == manager.account_id
    }
    local = {
        order.order_id
        for order in latest.values()
        if order.kind == "entry"
        and scope in (SCOPE_ALL, order.symbol)
        and order.state in _OPEN_LEDGER_STATES
    }
    if trader is not None:
        local |= {
            order.client_id
            for order in _entries(trader.orders, scope)
            if order.state in UNSETTLED_STATES
        }
    return sorted(pending | (local - set(listed)))


# {
#   "責務": {"_close_positions": "即時決済を選んだ対象の建玉の、決済の手順を始めて進める"},
#   "処理": [
#     "この取消要求の後に、どの対象からも決済を始めていない建玉は、記録してから1回だけ始める",
#     "手順の途中の建玉は、新しい手順を作らずに進める",
#     "打ち切られた手順(拒否、約定の未確認)は、送り直さない",
#     "建玉を取り直して、残っている建玉を返す。取れない時はNoneにして、次の回にもう一度試す"
#   ],
#   "引数": {
#     "manager": "モードの管理", "trader": "実口座の trader", "scope": "allか銘柄",
#     "now_ms": "時刻"
#   },
#   "戻り値": {"result": "(保存した変更, 残る建玉の番号かNone)"},
#   "エラー": {"LedgerWriteError": "保存できない(決済は始めない)"}
# }
def _close_positions(
    manager: ModeManager, trader: Trader, scope: str, now_ms: int
) -> tuple[list[ModeChange], list[str] | None]:
    out: list[ModeChange] = []
    try:
        for position in trader.broker.list_positions():
            if scope not in (SCOPE_ALL, position.symbol):
                continue
            pid = position.position_id
            item = manager.state.scope(scope)
            # 全体と銘柄の両方が取り消し中でも、決済は1回にする
            started = any(
                other.revoke_closed.get(pid, -1) >= item.revoke_request_ms
                for other in manager.state.scopes.values()
            )
            running = pid in trader.closing
            if pid not in item.revoke_closed and (running or not started):
                out += manager.record_revoke(scope, "close", now_ms, pid)
            if running or not started:
                trader.request_close(pid, REVOKE_CLOSE, now_ms)
        remaining = [
            p.position_id for p in trader.broker.list_positions() if scope in (SCOPE_ALL, p.symbol)
        ]
    except BrokerError:
        return out, None
    return out, remaining
