# {
#   "責務": {
#     "modes.state": "モード変更の記録(ModeChange)の並びから、全体と銘柄のモードの状態を復元する"
#   },
#   "補足": [
#     "状態は記録の並びだけで決まります。再起動すると、保存した記録を順に当てはめて復元します",
#     "ModeChangeのreasonは「種類:番号 メモ」の形にします。種類は次の通りです",
#     "stop: 停止ルールで評価にした。approve: 利用者の承認で実践にした。resume: 自動で実践に戻した",
#     "emergency: 緊急停止にした。release: 利用者が緊急停止を解除した",
#     "hit: 停止ルールに当てはまったが、評価のため記録だけ。model: モデルの版を固定した",
#     "review: 見直しが必要な状態にした",
#     "revoke: 承認の取り消し。番号はrequest(取消要求)、retry(取消再試行)、failed(取消失敗)、done(取消済み)、",
#     "close(建玉の即時決済を始めた。メモは建玉の番号)",
#     "revokeの記録のモードは確かめず、今のモードに当てはめます(画面の緊急停止の追記と行き違うため)",
#     "緊急停止から実践へは直接移れません。そのような記録は不正として、状態を捨てます",
#     "緊急停止は、記録の行き違いや読めない記録があっても消しません。解除の記録だけで外れます",
#     "緊急停止の後に届いた全体のhit、model、review、stopは、モードを変えずに当てはめます",
#     "読めない記録と不正な並びがあれば、緊急停止を除く状態を捨てて、評価モードに戻します"
#   ]
# }
from collections.abc import Iterable
from dataclasses import dataclass, field

from fx_trader.ledger.records import SCOPE_ALL, ModeChange

# 番号を「+」でつなぐ種類。他の種類は、番号の部分を1つの値として扱う
_MULTI = ("stop", "hit")
EVENTS = (
    "stop",
    "approve",
    "permit",
    "resume",
    "emergency",
    "release",
    "hit",
    "model",
    "review",
    "revoke",
)
# 取り消しが済んでいない状態。この間は実の新規注文を出さない
REVOKE_PENDING = ("requested", "retry", "failed")
# 原因がデータの異常で、その間の仮想の成績を昇格と再開の判定に使わない緊急停止の理由
DATA_EMERGENCY_CODES = ("price_gap",)
_NEVER = -1


# {
#   "責務": {"ModeStateError": "モードの記録が読めない、または状態として不正なことを表す"}
# }
class ModeStateError(ValueError):
    pass


# {
#   "責務": {"make_reason": "ModeChangeに書く理由の文を作る"},
#   "処理": ["種類と番号をつなぎ、メモがあれば空白の後に足す"],
#   "引数": {"event": "種類", "codes": "番号の一覧", "note": "メモ"},
#   "戻り値": {"reason": "理由の文"},
#   "エラー": {"ModeStateError": "知らない種類"}
# }
def make_reason(event: str, codes: list[str] | tuple[str, ...] = (), note: str = "") -> str:
    if event not in EVENTS:
        raise ModeStateError(f"知らない種類です: {event}")
    joined = "+".join(codes) if event in _MULTI else "".join(codes)
    return f"{event}:{joined}" + (f" {note}" if note else "")


# {
#   "責務": {"parse_reason": "理由の文を、種類、番号、メモに分ける"},
#   "引数": {"reason": "理由の文"},
#   "戻り値": {"parsed": "(種類, 番号の一覧, メモ)"},
#   "エラー": {"ModeStateError": "形が違う、知らない種類"}
# }
def parse_reason(reason: str) -> tuple[str, list[str], str]:
    head, _, note = reason.partition(" ")
    event, colon, detail = head.partition(":")
    if not colon or event not in EVENTS:
        raise ModeStateError(f"理由を読めません: {reason!r}")
    if event in _MULTI:
        codes = [code for code in detail.split("+") if code]
    else:
        codes = [detail] if detail else []
    return event, codes, note


# {
#   "責務": {"ScopeState": "全体か1つの銘柄の状態を保持する"},
#   "フィールド": {
#     "mode": "評価か実践(全体は緊急停止もある)", "approved": "一度でも利用者が承認したか",
#     "since_ms": "実践でなくなった時刻。実践の間はNone",
#     "approve_ms": "最後に実践にした時刻(承認か自動の再開)", "reasons": "評価に入った理由の番号",
#     "stops_ms": "停止ルールで評価にした時刻の一覧", "blocks": "自動で戻さない理由と、その時刻",
#     "model_ms": "モデルの版を固定した時刻", "model_version": "固定した版",
#     "revoke": "承認の取り消しの状態。requested、retry、failed、done。なければNone",
#     "revoke_ms": "取り消しの最後の記録の時刻", "revoke_tries": "注文の取消に失敗した回数",
#     "revoke_close_now": "利用者が建玉の即時決済を選んだか",
#     "revoke_request_ms": "取消要求の時刻", "revoke_closed": "決済を始めた建玉の番号と時刻",
#     "permitted": "承認の記録があり、基準を満たせば自動で実践にする状態か",
#     "permit_ms": "承認の記録の時刻(permitted の時だけ意味がある)"
#   }
# }
@dataclass
class ScopeState:
    mode: str = "evaluation"
    approved: bool = False
    since_ms: int | None = None
    approve_ms: int | None = None
    reasons: tuple[str, ...] = ()
    stops_ms: tuple[int, ...] = ()
    blocks: dict[str, int] = field(default_factory=dict)
    model_ms: int | None = None
    model_version: str | None = None
    revoke: str | None = None
    revoke_ms: int | None = None
    revoke_tries: int = 0
    revoke_close_now: bool = False
    revoke_request_ms: int = 0
    revoke_closed: dict[str, int] = field(default_factory=dict)
    permitted: bool = False
    permit_ms: int | None = None


# {
#   "責務": {"Emergency": "緊急停止の1回の期間を表す"},
#   "フィールド": {
#     "start_ms": "始まった時刻", "end_ms": "解除した時刻。続いていればNone",
#     "codes": "理由の一覧", "data_cause": "原因がデータの異常か"
#   }
# }
@dataclass
class Emergency:
    start_ms: int
    end_ms: int | None
    codes: tuple[str, ...]
    data_cause: bool


# {
#   "責務": {"ModeState": "全体と銘柄ごとのモードの状態。記録を当てはめて変える"},
#   "フィールド": {
#     "scopes": "対象ごとの状態。記録のない対象は評価",
#     "hits": "対象ごとの、停止ルールの該当(時刻, 番号)",
#     "emergencies": "緊急停止の期間の一覧", "resets": "読めない記録で状態を捨てた回数"
#   }
# }
class ModeState:
    # {
    #   "責務": {"__init__": "すべて評価の状態を作る"},
    #   "引数": {},
    #   "戻り値": []
    # }
    def __init__(self) -> None:
        self.scopes: dict[str, ScopeState] = {}
        self.hits: dict[str, list[tuple[int, str]]] = {}
        self.emergencies: list[Emergency] = []
        self.resets = 0

    # {
    #   "責務": {"global_hits": "全体の停止ルールの該当を返す"},
    #   "戻り値": {"hits": "(時刻, 番号)の一覧。追記の順"}
    # }
    @property
    def global_hits(self) -> list[tuple[int, str]]:
        return self.hits.get(SCOPE_ALL, [])

    # {
    #   "責務": {"scope": "対象の状態を返す。なければ評価の状態を作る"},
    #   "引数": {"name": "allか銘柄"},
    #   "戻り値": {"state": "対象の状態"}
    # }
    def scope(self, name: str) -> ScopeState:
        return self.scopes.setdefault(name, ScopeState())

    # {
    #   "責務": {"mode": "対象のモードを返す"},
    #   "引数": {"name": "allか銘柄"},
    #   "戻り値": {"mode": "evaluation、practice、emergency"}
    # }
    def mode(self, name: str) -> str:
        return self.scope(name).mode

    # {
    #   "責務": {"can_trade_real": "実際のお金で取引できるかを返す"},
    #   "処理": ["全体と銘柄の両方が実践で、どちらも承認の取り消し中でない時だけ真にする"],
    #   "引数": {"symbol": "銘柄"},
    #   "戻り値": {"ok": "実際の新規注文を出してよいならTrue"}
    # }
    def can_trade_real(self, symbol: str) -> bool:
        return all(
            self.mode(name) == "practice" and not self.revoking(name)
            for name in (SCOPE_ALL, symbol)
        )

    # {
    #   "責務": {"revoking": "対象が承認の取り消し中かを返す"},
    #   "処理": ["取消要求、取消再試行、取消失敗のどれかなら真にする"],
    #   "引数": {"name": "allか銘柄"},
    #   "戻り値": {"revoking": "取り消し中ならTrue"}
    # }
    def revoking(self, name: str) -> bool:
        return self.scope(name).revoke in REVOKE_PENDING

    # {
    #   "責務": {"model_of": "対象の、固定したモデルの版を返す"},
    #   "処理": ["全体の固定と銘柄の固定のうち、新しいほうにする"],
    #   "引数": {"name": "allか銘柄"},
    #   "戻り値": {"model": "(固定した時刻, 版)。固定していなければ(None, None)"}
    # }
    def model_of(self, name: str) -> tuple[int | None, str | None]:
        found = [self.scope(SCOPE_ALL)] + ([self.scope(name)] if name != SCOPE_ALL else [])
        fixed = [s for s in found if s.model_ms is not None]
        if not fixed:
            return None, None
        newest = max(fixed, key=lambda s: s.model_ms)  # type: ignore[arg-type,return-value]
        return newest.model_ms, newest.model_version

    # {
    #   "責務": {"blocked": "自動で実践に戻さない理由を返す"},
    #   "処理": [
    #     "最後に実践にした時刻より後の、緊急停止、見直し、手法を変えたモデルの固定を集める",
    #     "銘柄は、全体の手法を変えたモデルの固定も数える",
    #     "銘柄は、全体の緊急停止も数える。緊急停止の後は、銘柄も自動で実践に戻さない",
    #     "承認の取り消し中はrevokeを足す",
    #     "inheritedが偽なら、全体から継承する緊急停止とモデルの固定を数えない(実践中の銘柄の再開判定に使う)"
    #   ],
    #   "引数": {
    #     "name": "allか銘柄",
    #     "inherited": "全体から継承した理由を数えるか。既定は真"
    #   },
    #   "戻り値": {"names": "理由の名前。emergency、review、model、revokeの順"}
    # }
    def blocked(self, name: str, *, inherited: bool = True) -> list[str]:
        scope = self.scope(name)
        since = scope.approve_ms if scope.approve_ms is not None else _NEVER
        # 承認の記録の状態では、承認の記録の後の停止だけを数える(評価のまま待つ間の見直しを残さない)
        if scope.permitted and scope.permit_ms is not None:
            since = scope.permit_ms
        found = dict(scope.blocks)
        if name != SCOPE_ALL and inherited:
            # 全体の緊急停止と手法を変えたモデルは、銘柄の自動の再開も止める
            whole = self.scope(SCOPE_ALL).blocks
            for key in ("emergency", "model"):
                if key in whole:
                    found[key] = max(found.get(key, _NEVER), whole[key])
        names = [key for key in ("emergency", "review", "model") if found.get(key, _NEVER) > since]
        return names + (["revoke"] if self.revoking(name) else [])

    # {
    #   "責務": {"in_review": "見直しが必要な状態かを返す"},
    #   "引数": {"name": "allか銘柄"},
    #   "戻り値": {"review": "見直しが必要ならTrue"}
    # }
    def in_review(self, name: str) -> bool:
        return "review" in self.blocked(name)

    # {
    #   "責務": {"excluded": "データの異常による緊急停止の間の時刻かを返す"},
    #   "引数": {"ts_ms": "時刻"},
    #   "戻り値": {"excluded": "昇格と再開の判定に使わない時刻ならTrue"}
    # }
    def excluded(self, ts_ms: int) -> bool:
        return any(
            e.data_cause and e.start_ms <= ts_ms and (e.end_ms is None or ts_ms < e.end_ms)
            for e in self.emergencies
        )

    # {
    #   "責務": {"apply": "記録を1件当てはめて、状態を変える"},
    #   "処理": [
    #     "理由を読み、種類ごとに、移れるモードか確かめて、状態を変える",
    #     "緊急停止中の全体に届いた停止は、理由と時刻だけを足してモードは変えない"
    #   ],
    #   "引数": {"item": "モード変更の記録"},
    #   "戻り値": [],
    #   "エラー": {"ModeStateError": "読めない、または今の状態から移れない。状態は変えない"}
    # }
    def apply(self, item: ModeChange) -> None:
        event, codes, _ = parse_reason(item.reason)
        scope = self.scope(item.scope)
        ts = item.ts_ms
        before = scope.mode
        # 画面の緊急停止の追記と行き違った、古い状態を見た記録。緊急停止のまま当てはめる
        overtaken = item.scope == SCOPE_ALL and before == "emergency"
        if event == "stop" and overtaken:
            self._need(bool(codes), "停止の理由の番号がありません")
            scope.reasons = tuple(codes)
            scope.stops_ms = (*scope.stops_ms, ts)
        elif event == "emergency":
            self._need(
                item.scope == SCOPE_ALL and item.mode == "emergency", "緊急停止は全体だけです"
            )
            self._emergency(scope, ts, codes)
        elif event == "release":
            self._need(
                item.scope == SCOPE_ALL and before == "emergency" and item.mode == "evaluation",
                "緊急停止の解除は、緊急停止から評価へだけです",
            )
            self.emergencies[-1].end_ms = ts
            scope.mode = "evaluation"
        elif event == "stop":
            self._need(before == "practice" and item.mode == "evaluation", "実践からだけ停止します")
            self._need(bool(codes), "停止の理由の番号がありません")
            scope.mode = "evaluation"
            scope.since_ms = ts
            scope.reasons = tuple(codes)
            scope.stops_ms = (*scope.stops_ms, ts)
        elif event == "permit":
            # 承認の記録。モードは変えない。基準を満たすまで実践にしない(自動の昇格が行う)
            self._need(
                before == "evaluation" and item.mode == "evaluation",
                "評価の対象だけ承認を記録します",
            )
            self._need(scope.revoke not in REVOKE_PENDING, "承認の取り消し中は承認を記録しません")
            scope.approved = True
            scope.permitted = True
            scope.permit_ms = ts
        elif event in ("approve", "resume"):
            self._need(
                before == "evaluation" and item.mode == "practice", "評価からだけ実践にします"
            )
            self._need(event == "approve" or scope.approved, "承認していない対象は戻せません")
            self._need(scope.revoke not in REVOKE_PENDING, "承認の取り消し中は実践にしません")
            scope.revoke = None
            scope.revoke_close_now = False
            scope.mode = "practice"
            scope.approved = True
            scope.permitted = False
            scope.approve_ms = ts
            scope.since_ms = None
            scope.reasons = ()
        elif event == "revoke":
            self._revoke(codes, item, scope)
        else:
            self._note(event, codes, item, scope)

    # {
    #   "責務": {"_revoke": "承認の取り消しの記録を当てはめる"},
    #   "処理": [
    #     "request: 承認済みで、取消中でない対象(取消失敗は出し直せる)。モードは変えない",
    #     "retryとfailed: 取消要求か再試行の対象だけ。失敗の回数を足し、モードは変えない",
    #     "close: 取り消し中の対象だけ。決済を始めた建玉を覚える。他の値は変えない",
    #     "done: 取り消し中の対象だけ。承認を外し、実践なら評価にする(緊急停止はそのまま)",
    #     "記録のモードは確かめず、今のモードに当てはめる"
    #   ],
    #   "引数": {"codes": "取り消しの段階", "item": "記録", "scope": "対象の状態"},
    #   "戻り値": [],
    #   "エラー": {"ModeStateError": "段階が不正、今の状態から移れない。状態は変えない"}
    # }
    def _revoke(self, codes: list[str], item: ModeChange, scope: ScopeState) -> None:
        step = codes[0] if codes else ""
        note = parse_reason(item.reason)[2]
        if step == "request":
            busy = scope.revoke in ("requested", "retry")
            self._need(scope.approved and not busy, "承認がありません")
            scope.revoke = "requested"
            scope.revoke_request_ms = item.ts_ms
            scope.revoke_closed = {}
            scope.revoke_tries = 0
            scope.revoke_close_now = note == "close_now"
        elif step in ("retry", "failed"):
            self._need(scope.revoke in ("requested", "retry"), "取消要求がありません")
            scope.revoke = step
            scope.revoke_tries += 1
        elif step == "close":
            self._need(scope.revoke in REVOKE_PENDING and bool(note), "取消要求がありません")
            scope.revoke_closed[note] = item.ts_ms
            return
        elif step == "done":
            self._need(scope.revoke in REVOKE_PENDING, "取消要求がありません")
            if scope.mode == "practice":
                scope.mode = "evaluation"
            scope.approved = False
            scope.permitted = False
            scope.reasons = ()
            scope.revoke = "done"
        else:
            raise ModeStateError(f"取り消しの段階が不正です: {step!r}")
        scope.revoke_ms = item.ts_ms

    # {
    #   "責務": {"_need": "条件を満たさない時にエラーにする"},
    #   "引数": {"ok": "条件", "message": "エラーの文"},
    #   "戻り値": [],
    #   "エラー": {"ModeStateError": "条件を満たさない"}
    # }
    def _need(self, ok: bool, message: str) -> None:
        if not ok:
            raise ModeStateError(message)

    # {
    #   "責務": {"_emergency": "緊急停止にする。続いている緊急停止には理由を足す"},
    #   "引数": {"scope": "全体の状態", "ts": "時刻", "codes": "理由"},
    #   "戻り値": []
    # }
    def _emergency(self, scope: ScopeState, ts: int, codes: list[str]) -> None:
        data = any(code in DATA_EMERGENCY_CODES for code in codes)
        if scope.mode == "emergency":
            last = self.emergencies[-1]
            last.codes = (*last.codes, *codes)
            last.data_cause = last.data_cause or data
        else:
            self.emergencies.append(Emergency(ts, None, tuple(codes), data))
            scope.since_ms = ts if scope.mode == "practice" else scope.since_ms or ts
            scope.mode = "emergency"
        scope.blocks["emergency"] = ts

    # {
    #   "責務": {"_note": "モードを変えない記録(hit、model、review)を当てはめる"},
    #   "処理": [
    #     "記録のモードが今のモードと同じことを確かめて、値を足す",
    #     "緊急停止中の全体は、行き違いの記録として、モードを確かめずに当てはめる"
    #   ],
    #   "引数": {"event": "種類", "codes": "番号", "item": "記録", "scope": "対象の状態"},
    #   "戻り値": [],
    #   "エラー": {"ModeStateError": "記録のモードが今のモードと違う、値が不正"}
    # }
    def _note(self, event: str, codes: list[str], item: ModeChange, scope: ScopeState) -> None:
        overtaken = item.scope == SCOPE_ALL and scope.mode == "emergency"
        self._need(overtaken or item.mode == scope.mode, "記録のモードが今のモードと違います")
        if event == "hit":
            self._need(bool(codes), "該当の番号がありません")
            if scope.mode != "practice":
                scope.reasons = tuple(dict.fromkeys((*scope.reasons, *codes)))
            self.hits.setdefault(item.scope, []).extend((item.ts_ms, code) for code in codes)
        elif event == "model":
            self._need(len(codes) == 1 and codes[0].count("|") == 1, "モードの版の記録が不正です")
            version, kind = codes[0].split("|")
            self._need(bool(version) and kind in ("same", "changed"), "モデルの版の記録が不正です")
            scope.model_ms = item.ts_ms
            scope.model_version = version
            if kind == "changed":
                scope.blocks["model"] = item.ts_ms
        else:
            self._need(overtaken or scope.mode == "evaluation", "見直しは評価の間だけです")
            scope.blocks["review"] = item.ts_ms


# {
#   "責務": {"changes_for": "口座の識別子のモード変更だけを、記録の順に取り出す"},
#   "引数": {"changes": "モード変更の一覧", "account_id": "口座の識別子"},
#   "戻り値": {"changes": "その口座の変更"}
# }
def changes_for(changes: Iterable[ModeChange], account_id: str) -> list[ModeChange]:
    return [item for item in changes if item.account_id == account_id]


# {
#   "責務": {"_reset": "緊急停止だけを引き継いだ、評価の状態を作る"},
#   "処理": [
#     "緊急停止の期間の一覧は、解除の済んだ分も引き継ぐ",
#     "全体が緊急停止なら、モード、始まった時刻、自動で戻さない理由を引き継ぐ"
#   ],
#   "引数": {"old": "捨てる状態"},
#   "戻り値": {"state": "新しい状態"}
# }
def _reset(old: ModeState) -> ModeState:
    state = ModeState()
    state.emergencies = old.emergencies
    before = old.scope(SCOPE_ALL)
    if before.mode == "emergency":
        kept = state.scope(SCOPE_ALL)
        kept.mode = "emergency"
        kept.since_ms = before.since_ms
        kept.blocks["emergency"] = before.blocks["emergency"]
    return state


# {
#   "責務": {"restore": "保存した記録の並びから、状態を復元する"},
#   "処理": [
#     "記録を順に当てはめる",
#     "読めない記録や、移れない記録があれば、それまでの状態を捨てて評価に戻し、続きを当てはめる",
#     "状態を捨てる時も、緊急停止の期間と、続いている緊急停止は引き継ぐ"
#   ],
#   "引数": {"changes": "追記した順のモード変更の記録"},
#   "戻り値": {"state": "状態。捨てた回数はresets"}
# }
def restore(changes: list[ModeChange]) -> ModeState:
    state = ModeState()
    resets = 0
    for item in changes:
        try:
            state.apply(item)
        except ModeStateError:
            resets += 1
            state = _reset(state)
    state.resets = resets
    return state
