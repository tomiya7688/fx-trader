# {
#   "責務": {"status.operations": "画面とコマンドの操作を、依頼の保存とモード変更の追記にする"},
#   "補足": [
#     "操作を実行するのは取引の処理です。ここは依頼を作るだけです",
#     "ここが記録に追記するのは、緊急停止と、その解除のモード変更、実口座の停止の解除だけです",
#     "取引の処理が止まっている場合は、依頼を作りません。緊急停止だけは、記録に追記します",
#     "緊急停止は確認の画面を出さず、すぐに受け付けます。解除の判断は利用者だけが行います",
#     "口座の識別子(account_id)を指定すると、その口座だけが対象です。指定しなければ全口座です",
#     "全口座の緊急停止は、記録に現れる口座(main、スナップショットと記録の口座)ごとに追記します"
#   ]
# }
from dataclasses import dataclass

from fx_trader.ledger.journal import LedgerWriteError, latest_live_stop, load, save
from fx_trader.ledger.records import (
    ACCOUNT_MAIN,
    SCOPE_ALL,
    LiveStop,
    ModeChange,
    valid_account_id,
)
from fx_trader.modes.state import make_reason
from fx_trader.status.fmt import number as format_number
from fx_trader.status.snapshot import StatusDataError
from fx_trader.status.store import StatusStore
from fx_trader.status.view import is_stale, latest_modes
from fx_trader.storage import Store

# 結果の名前と、利用者に見せる文
NOTICES = {
    "accepted": "依頼を受け付けました。結果は「依頼の結果」に表示します。",
    "accepted_not_recorded": "依頼を受け付けましたが、緊急停止を記録に書けませんでした。"
    "停止は取引の処理が実行します。",
    "recorded_only": "取引の処理が停止中のため、依頼は作りませんでした。緊急停止は記録しました。"
    "業者の画面で建玉を確認してください。",
    "trader_down": "取引の処理が停止中のため、依頼を作りませんでした。"
    "業者の画面で建玉を確認してください。",
    "not_emergency": "緊急停止中ではないため、解除の依頼を作りませんでした。",
    "real_released": "実口座の停止を解除しました。次の起動で照合し直します。",
    "invalid_scope": "対象が正しくないため、依頼を作りませんでした。",
    "invalid_account": "口座の識別子が正しくないため、依頼を作りませんでした。",
    "ledger_failed": "記録に書けなかったため、依頼を作りませんでした。",
    "close_all_empty": "建玉は0件のため、全建玉の決済の依頼は作りませんでした。",
    "unreadable": "データベースを読めないため、依頼を作りませんでした。"
    "業者の画面で建玉を確認してください。",
}


# {
#   "責務": {"Operation": "画面の操作1つの定義を保持する"},
#   "フィールド": {
#     "kind": "操作の名前", "label": "画面に出す名前", "confirm": "確認の画面を出すか",
#     "description": "確認の画面に出す、実行すると起きること"
#   }
# }
@dataclass(frozen=True)
class Operation:
    kind: str
    label: str
    confirm: bool
    description: str


# 設計書の「操作」の表。確認の画面の有無もここで決める
OPERATIONS: dict[str, Operation] = {
    op.kind: op
    for op in (
        Operation("emergency_stop", "緊急停止", False, "新規の注文を止めます。"),
        Operation("close_all", "全建玉の決済", True, "全部の建玉を、決済の手順に従って閉じます。"),
        Operation(
            "release_emergency",
            "緊急停止の解除",
            True,
            "緊急停止を解除して評価モードに戻します。実践には戻りません。"
            "実口座の停止も解除し、次の起動で照合し直します。",
        ),
        Operation(
            "approve",
            "銘柄と全体の承認",
            True,
            "承認は許可の記録です。承認だけでは取引しません。仮想口座の成績が基準を満たすと、自動で実践になります。",
        ),
        Operation(
            "revoke_approval",
            "承認の取り消し",
            True,
            "実の新規注文をすぐに止めて、承認を取り消します。予想と仮想口座の判断は続きます。",
        ),
        Operation(
            "confirm_revoked",
            "取消失敗を取消済みにする",
            True,
            "業者の画面で注文を確認した後に、取消失敗の対象を取消済みにします。",
        ),
        Operation("export_review", "調査用の資料の出力", False, "調査用の資料を出力します。"),
        Operation(
            "evaluation_stop",
            "仮想口座の評価を止める",
            True,
            "仮想口座の評価を止めます。昇格と再開の判定も止まります。",
        ),
        Operation(
            "evaluation_start", "仮想口座の評価を再開する", False, "仮想口座の評価を再開します。"
        ),
    )
}


# {
#   "責務": {"OperationResult": "操作の結果を保持する"},
#   "フィールド": {
#     "accepted": "依頼を作ったか、緊急停止を記録したか", "code": "NOTICESの名前",
#     "request_id": "作った依頼の番号。作らなければNone"
#   }
# }
@dataclass(frozen=True)
class OperationResult:
    accepted: bool
    code: str
    request_id: int | None = None

    # {
    #   "責務": {"message": "利用者に見せる文を返す"},
    #   "処理": ["結果の名前から文を引く"],
    #   "引数": {},
    #   "戻り値": {"text": "文"}
    # }
    @property
    def message(self) -> str:
        return NOTICES[self.code]


# {
#   "責務": {"operation": "操作の名前から定義を返す"},
#   "処理": ["表から探す"],
#   "引数": {"kind": "操作の名前"},
#   "戻り値": {"operation": "定義"},
#   "エラー": {"ValueError": "知らない操作"}
# }
def operation(kind: str) -> Operation:
    if kind not in OPERATIONS:
        raise ValueError(f"知らない操作です: {kind}")
    return OPERATIONS[kind]


# {
#   "責務": {"trader_alive": "取引の処理が動いているかを返す"},
#   "処理": ["スナップショットの公開が10秒以内かを調べる。読めない場合は停止中とする"],
#   "引数": {"status": "状態の保存先", "now_ms": "現在の時刻"},
#   "戻り値": {"alive": "動いていればTrue"}
# }
def trader_alive(status: StatusStore, now_ms: int) -> bool:
    try:
        found = status.snapshot()
    except StatusDataError:
        return False
    return found is not None and not is_stale(found[0], now_ms)


# 全建玉の決済の確認に出す建玉の一覧で、先頭から何件まで名前を出すか
CLOSE_SHOWN = 5


# {
#   "責務": {"ClosePreview": "全建玉の決済の確認に出す、対象の建玉の状態と文を保持する"},
#   "フィールド": {
#     "state": "empty(0件)、known(件数が分かる)、unknown(読めない、または古い)",
#     "lines": "確認の画面に出す(項目, 値)の一覧"
#   }
# }
@dataclass(frozen=True)
class ClosePreview:
    state: str
    lines: tuple[tuple[str, str], ...]


# {
#   "責務": {"close_all_preview": "全建玉の決済の対象になる、仮想口座の建玉を確認の文にする"},
#   "処理": [
#     "状態を読めない、古い、対象の口座の情報が無い時は、件数を『分かりません』とし、0件と扱わない",
#     "対象の口座の建玉が0件なら、state を empty にする",
#     "建玉があれば、対象の口座の名前、口座ごとの件数、",
#     "先頭から CLOSE_SHOWN 件の口座と銘柄と向きと数量、残りの件数を出す"
#   ],
#   "引数": {
#     "status": "状態の保存先", "now_ms": "現在の時刻",
#     "account_id": "対象の口座の識別子。Noneは全口座"
#   },
#   "戻り値": {"preview": "確認に出す状態と文"},
#   "副作用": [],
#   "エラー": {"StatusDataError": "読めない場合は例外にせず unknown として返す"},
#   "補足": ["実の業者への接続は未実装のため、この対象は仮想口座の建玉だけ"]
# }
def close_all_preview(
    status: StatusStore, now_ms: int, account_id: str | None = None
) -> ClosePreview:
    unknown_count = ("建玉の件数", "分かりません")
    try:
        found = status.snapshot()
    except StatusDataError:
        found = None
    if found is None or is_stale(found[0], now_ms):
        reason = ("理由", "取引の処理の状態が読めないか、古いため")
        return ClosePreview("unknown", (unknown_count, reason))
    accounts = [
        detail
        for detail in found[1].accounts
        if account_id is None or detail.account_id == account_id
    ]
    if not accounts:
        reason = ("理由", "仮想口座の建玉の情報がないため")
        return ClosePreview("unknown", (unknown_count, reason))
    total = sum(len(detail.positions) for detail in accounts)
    if total == 0:
        return ClosePreview("empty", (("建玉の件数", "0件"),))
    names = "、".join(detail.account_id for detail in accounts)
    lines = [("対象", f"仮想口座: {names}"), ("建玉の件数", f"{total}件")]
    lines += [(f"口座 {d.account_id}", f"{len(d.positions)}件") for d in accounts]
    pairs = [(detail.account_id, p) for detail in accounts for p in detail.positions]
    for number, (name, position) in enumerate(pairs[:CLOSE_SHOWN], start=1):
        side = {1: "買い", -1: "売り"}.get(position.side, "向きは不明")
        lines.append(
            (f"建玉{number}", f"{name} {position.symbol} {side} {format_number(position.units)}")
        )
    rest = len(pairs) - CLOSE_SHOWN
    if rest > 0:
        lines.append(("残り", f"{rest}件"))
    return ClosePreview("known", tuple(lines))


# {
#   "責務": {"known_accounts": "記録とスナップショットに現れる口座の識別子を返す"},
#   "処理": ["mainと、モード変更に現れる識別子と、公開した口座の識別子を集め、mainを先頭に並べる"],
#   "引数": {"ledger": "記録の保存先", "status": "状態の保存先"},
#   "戻り値": {"ids": "識別子の一覧"}
# }
def known_accounts(ledger: Store, status: StatusStore) -> list[str]:
    found = {ACCOUNT_MAIN} | {change.account_id for change in load(ledger, ModeChange)}
    try:
        published = status.snapshot()
    except StatusDataError:
        published = None
    if published is not None:
        found |= {detail.account_id for detail in published[1].accounts}
    return sorted(found, key=lambda name: (name != ACCOUNT_MAIN, name))


# {
#   "責務": {"_record_mode": "モード変更を、口座ごとに記録に追記する"},
#   "処理": ["指定した口座の識別子ごとに1件を、1回の保存で追記する。失敗したらFalseを返す"],
#   "引数": {
#     "ledger": "記録の保存先", "now_ms": "時刻", "mode": "変更後のモード", "reason": "理由",
#     "account_ids": "口座の識別子の一覧"
#   },
#   "戻り値": {"ok": "書けたか"}
# }
def _record_mode(
    ledger: Store, now_ms: int, mode: str, reason: str, account_ids: list[str]
) -> bool:
    try:
        save(ledger, [ModeChange(now_ms, SCOPE_ALL, mode, reason, name) for name in account_ids])
    except LedgerWriteError:
        return False
    return True


# {
#   "責務": {"_live_stopped": "実口座の停止が有効かを返す"},
#   "処理": ["最後の記録を読む。壊れていれば有効として扱う(解除の追記で直る)"],
#   "引数": {"ledger": "記録の保存先"},
#   "戻り値": {"active": "停止が有効ならTrue"}
# }
def _live_stopped(ledger: Store) -> bool:
    try:
        found = latest_live_stop(ledger)
    except KeyError, TypeError, ValueError:
        return True
    return found is not None and found.active


# {
#   "責務": {"submit_operation": "操作を、依頼とモード変更の追記にする"},
#   "処理": [
#     "緊急停止は、動いていれば依頼を作り、いつでも対象の口座のモード変更を追記する",
#     "他は取引の処理が止まっていれば何も作らない",
#     "解除は緊急停止中の口座だけが対象で、その口座の評価へのモード変更を追記してから依頼を作る",
#     "対象にmainを含み、実口座の停止が有効なら、解除を追記する",
#     "実口座の停止だけなら、モードの変更も依頼も作らない",
#     "全建玉の決済は、対象の建玉が0件なら依頼を作らず close_all_empty を返す",
#     "件数が分からない時は、取引の処理が動いていれば依頼を作る",
#     "承認、承認の取り消し、取消失敗の確認は、対象を検査して依頼を作る。モードは変えない",
#     "口座の識別子を指定した時は、依頼の引数に入れる。指定しなければ全口座が対象"
#   ],
#   "引数": {
#     "ledger": "記録の保存先", "status": "状態の保存先", "kind": "操作の名前",
#     "now_ms": "現在の時刻", "scope": "承認と取り消しの対象。allか銘柄",
#     "close_now": "取り消しで建玉を即時に決済するか",
#     "account_id": "口座の識別子。Noneは全口座"
#   },
#   "戻り値": {"result": "操作の結果"},
#   "エラー": {"ValueError": "知らない操作"}
# }
def submit_operation(
    ledger: Store,
    status: StatusStore,
    kind: str,
    now_ms: int,
    *,
    scope: str | None = None,
    account_id: str | None = None,
    close_now: bool = False,
) -> OperationResult:
    operation(kind)
    if account_id is not None and not valid_account_id(account_id):
        return OperationResult(False, "invalid_account")
    targets = [account_id] if account_id is not None else known_accounts(ledger, status)
    alive = trader_alive(status, now_ms)
    params: dict[str, str] = {} if account_id is None else {"account_id": account_id}
    if kind == "emergency_stop":
        request_id = status.add_request(kind, params, now_ms) if alive else None
        recorded = _record_mode(
            ledger,
            now_ms,
            "emergency",
            make_reason("emergency", ["user_stop"]),
            targets,
        )
        if alive:
            return OperationResult(
                True, "accepted" if recorded else "accepted_not_recorded", request_id
            )
        return OperationResult(recorded, "recorded_only" if recorded else "trader_down")
    if not alive:
        return OperationResult(False, "trader_down")
    if kind == "close_all" and close_all_preview(status, now_ms, account_id).state == "empty":
        return OperationResult(False, "close_all_empty")
    if kind == "release_emergency":
        stopped = [
            name
            for name in targets
            if (current := latest_modes(ledger, name).get(SCOPE_ALL)) is not None
            and current.mode == "emergency"
        ]
        live = ACCOUNT_MAIN in targets and _live_stopped(ledger)
        if not stopped and not live:
            return OperationResult(False, "not_emergency")
        if stopped and not _record_mode(
            ledger,
            now_ms,
            "evaluation",
            make_reason("release", [], "利用者が緊急停止を解除した"),
            stopped,
        ):
            return OperationResult(False, "ledger_failed")
        if live:
            try:
                save(ledger, [LiveStop(now_ms, False, "released", "利用者が解除しました")])
            except LedgerWriteError:
                return OperationResult(False, "ledger_failed")
            if not stopped:
                return OperationResult(True, "real_released")
    if kind in ("approve", "revoke_approval", "confirm_revoked"):
        if not scope or not scope.strip():
            return OperationResult(False, "invalid_scope")
        params = {"scope": scope, **params}
        if kind == "revoke_approval" and close_now:
            params["close_now"] = "1"
    return OperationResult(True, "accepted", status.add_request(kind, params, now_ms))


# {
#   "責務": {"emergency_stop_from_command": "画面が使えない時のために、コマンドから緊急停止する"},
#   "処理": ["画面の緊急停止と同じ仕組みで、依頼とモード変更を作る"],
#   "引数": {"ledger": "記録の保存先", "status": "状態の保存先", "now_ms": "現在の時刻"},
#   "戻り値": {"result": "操作の結果"}
# }
def emergency_stop_from_command(ledger: Store, status: StatusStore, now_ms: int) -> OperationResult:
    return submit_operation(ledger, status, "emergency_stop", now_ms)
