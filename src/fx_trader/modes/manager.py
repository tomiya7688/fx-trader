# {
#   "責務": {
#     "modes.manager": "モードの変更を決めて保存し、停止ルールの判定、昇格の承認、自動の再開を行う"
#   },
#   "補足": [
#     "状態はModeChangeの記録だけで決まります。変更は、先に保存し、保存できたら状態に反映します",
#     "保存に失敗したら LedgerWriteError を上げ、状態は変えません。呼ぶ側は新規注文を止めます",
#     "価格が更新されるたびに on_tick(G1、G2、G7、G8)を呼びます",
#     "結果が出るたびに on_result(S1、S2)を呼びます",
#     "取引日の区切り(日本時間7時)に on_day_end を呼びます",
#     "G3からG6、S3、見直し、自動の再開を判定します",
#     "利用者の操作は permit_symbol、permit_global(承認の記録。実践にしない)、user_stop、release_emergency、",
#     "request_revoke、confirm_revoked です。注文の取消の進行は modes.gate が行います",
#     "実際の注文を出してよいかは may_enter と can_trade_real が返します",
#     "この部品は注文を送りません",
#     "実の建玉を決済する銘柄は closes_real が返します",
#     "決済の手順は modes.gate が trader に渡します",
#     "口座の識別子ごとに管理を作ります。状態の復元と保存は、その口座のモード変更だけです",
#     "実際のお金で取引してよいのは、識別子がmainの口座だけです"
#   ]
# }
import copy
import sqlite3
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace

from fx_trader.ledger.journal import LedgerWriteError, load, save
from fx_trader.ledger.records import ACCOUNT_MAIN, SCOPE_ALL, ModeChange, Order
from fx_trader.modes import criteria
from fx_trader.modes.config import ModesConfig, resume_requirement
from fx_trader.modes.emergency import order_failures_exceeded, price_gap
from fx_trader.modes.promotion import Candidate, ModeData, evaluate_candidate
from fx_trader.modes.rules import (
    daily_pnl,
    day_of,
    global_accuracy_day_end,
    global_live,
    global_pnl_day_end,
    symbol_day_end,
    symbol_live,
)
from fx_trader.modes.state import (
    ModeState,
    ModeStateError,
    changes_for,
    make_reason,
    parse_reason,
    restore,
)
from fx_trader.storage import Store
from fx_trader.trading.broker import LiveGate

_HOUR_MS = 3_600_000
_DAY_MS = 24 * _HOUR_MS
# 取引日の番号から、その日の始め(日本時間7時)への差
_DAY_SHIFT_MS = 2 * _HOUR_MS


# 止める側の記録の種類。緊急停止、停止ルールによる停止、承認の取り消しが該当する。実践への承認は含まない
_STOP_EVENTS = frozenset({"emergency", "stop", "revoke"})


# {
#   "責務": {"_all_stop_side": "変更の全てが止める側の記録かを返す"},
#   "処理": ["各記録の理由の種類が止める側(緊急停止、停止、取り消し)のどれかを確かめる"],
#   "引数": {"changes": "変更の一覧"},
#   "戻り値": {"ok": "全てが止める側ならTrue。空の一覧はFalse"}
# }
def _all_stop_side(changes: Sequence[ModeChange]) -> bool:
    return bool(changes) and all(parse_reason(item.reason)[0] in _STOP_EVENTS for item in changes)


# {
#   "責務": {"ModeError": "今の状態でできない操作を表す"}
# }
class ModeError(Exception):
    pass


# {
#   "責務": {"NotEligible": "昇格の条件を満たさないことを表す"},
#   "フィールド": {"candidate": "判定の結果"}
# }
class NotEligible(ModeError):
    # {
    #   "責務": {"__init__": "判定の結果を持つ"},
    #   "引数": {"candidate": "判定の結果"},
    #   "戻り値": []
    # }
    def __init__(self, candidate: Candidate) -> None:
        failed = [name for name, ok in candidate.checks.items() if not ok]
        super().__init__(f"{candidate.symbol}は昇格の条件を満たしません: {failed}")
        self.candidate = candidate


# {
#   "責務": {"closes_real": "停止ルールで評価にした対象の、実の建玉を決済する範囲を返す"},
#   "処理": ["種類がstopの変更の対象を、順に重複なく集める"],
#   "引数": {"changes": "保存した変更"},
#   "戻り値": {"scopes": "allか銘柄の一覧。緊急停止は決済しないので含まない"}
# }
def closes_real(changes: Sequence[ModeChange]) -> list[str]:
    found = [item.scope for item in changes if parse_reason(item.reason)[0] == "stop"]
    return list(dict.fromkeys(found))


# {
#   "責務": {"ModeManager": "運用モードの状態を持ち、変更を判定して保存する"},
#   "フィールド": {
#     "state": "今の状態", "symbols": "扱う銘柄", "config": "今の設定", "account_id": "口座の識別子",
#     "readable": "記録を読めているか。読めない間は実の新規注文を出さない",
#     "_unrecorded_revokes": "取消要求を記録できなかった対象。読み直しで戻らないメモリ上の遮断"
#   }
# }
class ModeManager:
    # {
    #   "責務": {"__init__": "保存先と状態を持つ。復元は open で行う"},
    #   "引数": {
    #     "store": "保存先", "config": "設定", "symbols": "扱う銘柄", "state": "復元した状態",
    #     "account_id": "口座の識別子"
    #   },
    #   "戻り値": []
    # }
    def __init__(
        self,
        store: Store,
        config: ModesConfig,
        symbols: Sequence[str],
        state: ModeState,
        account_id: str = ACCOUNT_MAIN,
    ) -> None:
        self.account_id = account_id
        self._store = store
        self.config = config
        self._pending: tuple[int, ModesConfig] | None = None
        self.symbols = tuple(symbols)
        self.state = state
        # 記録を読み直せない間はFalseにする。承認を確かめられないので、実の新規注文を出さない
        self.readable = True
        # 状態(state)は記録から作り直されるので、記録できなかった取り消しはここに持つ
        self._unrecorded_revokes: set[str] = set()

    # {
    #   "責務": {"open": "保存したモード変更から状態を復元して、管理を作る"},
    #   "処理": [
    #     "保存した記録を読み、状態を復元する",
    #     "読めない場合は、状態を捨てて評価モードで起動する(resetsが1)"
    #   ],
    #   "引数": {
    #     "store": "保存先", "config": "設定", "symbols": "扱う銘柄",
    #     "account_id": "口座の識別子。その口座のモード変更だけで復元する"
    #   },
    #   "戻り値": {"manager": "管理"}
    # }
    @classmethod
    def open(
        cls,
        store: Store,
        config: ModesConfig,
        symbols: Sequence[str],
        account_id: str = ACCOUNT_MAIN,
    ) -> ModeManager:
        try:
            state = restore(changes_for(load(store, ModeChange), account_id))
        except sqlite3.Error, KeyError, TypeError, ValueError:
            state = ModeState()
            state.resets = 1
        return cls(store, config, symbols, state, account_id)

    # {
    #   "責務": {"mode": "対象のモードを返す"},
    #   "引数": {"scope": "allか銘柄"},
    #   "戻り値": {"mode": "evaluation、practice、emergency"}
    # }
    def mode(self, scope: str = SCOPE_ALL) -> str:
        return self.state.mode(scope)

    # {
    #   "責務": {"can_trade_real": "実際のお金で、この銘柄を取引してよいかを返す"},
    #   "引数": {"symbol": "銘柄"},
    #   "戻り値": {
    #     "ok": "全体と銘柄の両方が実践ならTrue。一度も承認していない銘柄と、main以外の口座はFalse",
    #     "ok(続き)": "取消要求を記録できなかった対象(全体なら全銘柄)もFalse"
    #   }
    # }
    def can_trade_real(self, symbol: str) -> bool:
        return (
            self.readable
            and self.account_id == ACCOUNT_MAIN
            and not self._unrecorded_revokes & {SCOPE_ALL, symbol}
            and self.state.can_trade_real(symbol)
        )

    # {
    #   "責務": {"may_enter": "新規の注文を建ててよいかを返す"},
    #   "処理": [
    #     "仮想口座は、緊急停止でも評価を続けるので常に真",
    #     "実口座は、実際のお金で取引できる時だけ真。main以外の口座は偽"
    #   ],
    #   "引数": {"account": "virtualかreal", "symbol": "銘柄"},
    #   "戻り値": {"ok": "建ててよいならTrue"}
    # }
    def may_enter(self, account: str, symbol: str) -> bool:
        return account == "virtual" or self.can_trade_real(symbol)

    # {
    #   "責務": {
    #     "live_gate": "実際の注文の門に、今実際のお金で取引してよい銘柄だけを承認として渡す"
    #   },
    #   "処理": ["門の承認した銘柄を、can_trade_realが真の銘柄に置き換える。有効の設定は変えない"],
    #   "引数": {"gate": "今の門"},
    #   "戻り値": {"gate": "承認した銘柄を置き換えた門"},
    #   "補足": ["緊急停止や評価の間は空になり、GuardedBrokerが建ての注文を送りません"]
    # }
    def live_gate(self, gate: LiveGate) -> LiveGate:
        return gate.with_approved(s for s in self.symbols if self.can_trade_real(s))

    # {
    #   "責務": {"schedule_config": "設定を変える。実践の間は、翌取引日から有効にする"},
    #   "引数": {"config": "新しい設定", "now_ms": "今の時刻"},
    #   "戻り値": []
    # }
    def schedule_config(self, config: ModesConfig, now_ms: int) -> None:
        practicing = any(self.mode(scope) == "practice" for scope in (SCOPE_ALL, *self.symbols))
        if practicing:
            self._pending = ((day_of(now_ms) + 1) * _DAY_MS - _DAY_SHIFT_MS, config)
        else:
            self.config, self._pending = config, None

    # {
    #   "責務": {"_active": "時刻に有効な設定を返す。翌取引日になった変更を反映する"},
    #   "引数": {"now_ms": "今の時刻"},
    #   "戻り値": {"config": "設定"}
    # }
    def _active(self, now_ms: int) -> ModesConfig:
        if self._pending is not None and now_ms >= self._pending[0]:
            self.config, self._pending = self._pending[1], None
        return self.config

    # {
    #   "責務": {"_commit": "変更を保存してから、状態に反映する"},
    #   "処理": [
    #     "保存された記録を読み直して、今の状態を作る。画面など別の書き手の緊急停止を取り込むため",
    #     "読み直せない時は、変更が全て止める側の場合だけ、メモリの状態の写しを使う。承認などは拒否する",
    #     "読み直した状態に変更を当てはめて、移れるか確かめる。古い状態では確かめない",
    #     "保存する。失敗したら状態は変えない",
    #     "状態を、当てはめた写しに替える"
    #   ],
    #   "引数": {"changes": "変更の一覧"},
    #   "戻り値": {"changes": "保存した変更"},
    #   "エラー": {"ModeError": "移れない変更", "LedgerWriteError": "保存できない"}
    # }
    def _commit(self, changes: list[ModeChange]) -> list[ModeChange]:
        if not changes:
            return []
        changes = [replace(item, account_id=self.account_id) for item in changes]
        # 古い状態で確かめると、別の書き手が追記した緊急停止の後に承認が並び、復元で承認が捨てられる
        try:
            trial = restore(changes_for(load(self._store, ModeChange), self.account_id))
        except (sqlite3.Error, KeyError, TypeError, ValueError) as error:
            # 止める側の記録は、壊れた記録があっても保存する。写しで確かめ、承認などは従来どおり拒否する
            if not _all_stop_side(changes):
                raise LedgerWriteError(f"記録を読み直せません: {error}") from error
            trial = copy.deepcopy(self.state)
        try:
            for item in changes:
                trial.apply(item)
        except ModeStateError as error:
            raise ModeError(str(error)) from error
        save(self._store, changes)
        self.state = trial
        return list(changes)

    # {
    #   "責務": {"_note": "モードを変えない記録(該当、モデルの固定、見直し)を作る"},
    #   "引数": {
    #     "ts_ms": "時刻", "scope": "対象", "event": "種類", "codes": "番号", "note": "メモ"
    #   },
    #   "戻り値": {"change": "対象の今のモードの記録"}
    # }
    def _note(
        self, ts_ms: int, scope: str, event: str, codes: Sequence[str], note: str = ""
    ) -> ModeChange:
        return ModeChange(
            ts_ms, scope, self.mode(scope), make_reason(event, tuple(codes), note), self.account_id
        )

    # {
    #   "責務": {"_hit": "停止ルールの該当を、評価のため記録だけする。同じ日の同じ番号は1回"},
    #   "引数": {"ts_ms": "時刻", "scope": "対象", "codes": "番号", "note": "メモ"},
    #   "戻り値": {"changes": "保存した変更"}
    # }
    def _hit(self, ts_ms: int, scope: str, codes: Sequence[str], note: str) -> list[ModeChange]:
        seen = {code for ts, code in self.state.hits.get(scope, []) if day_of(ts) == day_of(ts_ms)}
        fresh = [code for code in codes if code not in seen]
        return self._commit([self._note(ts_ms, scope, "hit", fresh, note)] if fresh else [])

    # {
    #   "責務": {"_stop": "実践の対象を、停止ルールで評価にする"},
    #   "引数": {"ts_ms": "時刻", "scope": "対象", "codes": "番号", "note": "メモ"},
    #   "戻り値": {"changes": "保存した変更"}
    # }
    def _stop(self, ts_ms: int, scope: str, codes: Sequence[str], note: str) -> list[ModeChange]:
        reason = make_reason("stop", tuple(codes), note)
        return self._commit([ModeChange(ts_ms, scope, "evaluation", reason)])

    # {
    #   "責務": {"_react": "停止ルールの該当に応じて、実践なら停止、そうでなければ記録だけにする"},
    #   "引数": {"ts_ms": "時刻", "scope": "対象", "codes": "番号", "note": "メモ"},
    #   "戻り値": {"changes": "保存した変更"}
    # }
    def _react(self, ts_ms: int, scope: str, codes: Sequence[str], note: str) -> list[ModeChange]:
        if not codes:
            return []
        if self.mode(scope) == "practice":
            return self._stop(ts_ms, scope, codes, note)
        return self._hit(ts_ms, scope, codes, note)

    # {
    #   "責務": {"on_tick"},
    #   "処理": [
    #     "実口座と仮想口座の、その取引日の損益(確定と含みの合計)でG1、G2、G7、G8を判定する",
    #     "実口座の該当は、全体が実践なら評価にする",
    #     "仮想口座の該当は、記録だけをする(昇格の判定に使う)"
    #   ],
    #   "引数": {
    #     "now_ms": "今の時刻", "data": "取引と予測の結果",
    #     "unrealized": "口座ごとの含み損益(円)。キーはrealとvirtual"
    #   },
    #   "戻り値": {"changes": "保存した変更"}
    # }
    def on_tick(
        self, now_ms: int, data: ModeData, unrealized: Mapping[str, float] | None = None
    ) -> list[ModeChange]:
        config = self._active(now_ms)
        out: list[ModeChange] = []
        day = day_of(now_ms)
        for account in ("real", "virtual"):
            pnl = daily_pnl(data.trades, account).get(day, 0.0)
            pnl += (unrealized or {}).get(account, 0.0)
            codes = global_live(config, pnl)
            note = f"{account}の日の損益 {pnl:.0f}円"
            if account == "real":
                if self.mode(SCOPE_ALL) == "practice" and codes:
                    out += self._stop(now_ms, SCOPE_ALL, codes, note)
            elif codes:
                out += self._hit(now_ms, SCOPE_ALL, codes, note)
        return out

    # {
    #   "責務": {"on_result"},
    #   "処理": ["銘柄ごとにS1とS2を判定する", "実践の銘柄は評価にし、評価の銘柄は記録だけをする"],
    #   "引数": {"now_ms": "今の時刻", "data": "取引と予測の結果"},
    #   "戻り値": {"changes": "保存した変更"}
    # }
    def on_result(self, now_ms: int, data: ModeData) -> list[ModeChange]:
        config = self._active(now_ms)
        out: list[ModeChange] = []
        for symbol in self.symbols:
            codes = symbol_live(config, symbol, data.trades, data.pairs)
            out += self._react(now_ms, symbol, codes, f"{symbol}の直近の成績")
        return out

    # {
    #   "責務": {"on_day_end"},
    #   "処理": [
    #     "終わった取引日で、G3からG6とS3を判定する",
    #     "見直しが必要な状態を判定する",
    #     "承認済みで、自動で戻してよく、条件を満たした銘柄、次に全体を実践に戻す"
    #   ],
    #   "引数": {"now_ms": "取引日の区切り(日本時間7時)の時刻", "data": "取引と予測の結果"},
    #   "戻り値": {"changes": "保存した変更"},
    #   "補足": [
    #     "一度も承認していない銘柄は、ここでは実践にしない。candidatesで表示し、利用者が承認する"
    #   ]
    # }
    def on_day_end(
        self,
        now_ms: int,
        data: ModeData,
        promotion: ModeData | None = None,
        claim: Callable[[str, str, str, int], bool] | None = None,
    ) -> list[ModeChange]:
        config = self._active(now_ms)
        ended = day_of(now_ms) - 1
        out: list[ModeChange] = []
        real = global_pnl_day_end(config, daily_pnl(data.trades, "real"), ended)
        virtual = global_pnl_day_end(config, daily_pnl(data.trades, "virtual"), ended)
        accuracy = global_accuracy_day_end(config, data.pairs, ended)
        if self.mode(SCOPE_ALL) == "practice":
            out += self._react(now_ms, SCOPE_ALL, [*real, *accuracy], f"{ended}日の終わり")
        else:
            out += self._react(now_ms, SCOPE_ALL, accuracy, f"{ended}日の終わり")
        if virtual:
            out += self._hit(now_ms, SCOPE_ALL, virtual, f"仮想口座の{ended}日の終わり")
        for symbol in self.symbols:
            codes = symbol_day_end(config, symbol, data.pairs, ended)
            out += self._react(now_ms, symbol, codes, f"{symbol}の{ended}日の終わり")
        out += self._review(now_ms, data, ended, config)
        for symbol in self.symbols:
            out += self._resume(now_ms, symbol, data, config, promotion, claim)
        out += self._resume(now_ms, SCOPE_ALL, data, config, promotion, claim)
        return out

    # {
    #   "責務": {"_requirement"},
    #   "処理": ["承認したことがなければ昇格の条件、あれば評価に入った理由で決めた条件にする"],
    #   "引数": {"scope": "allか銘柄", "config": "設定"},
    #   "戻り値": {"requirement": "(取引日数, 件数)"}
    # }
    def _requirement(self, scope: str, config: ModesConfig) -> tuple[int, int]:
        item = self.state.scope(scope)
        # 承認の記録の後は、初めての実践と同じ昇格の基準で判定する(再開の基準で緩めない)
        if not item.approved or item.permitted:
            return config.promote_days, config.promote_trades
        return resume_requirement(config, item.reasons)

    # {
    #   "責務": {"_open_days": "対象の、市場が開いた取引日を返す"},
    #   "処理": ["全体は、扱う銘柄のどれかが開いた日にする"],
    #   "引数": {
    #     "scope": "allか銘柄", "first": "始めの日", "last": "終わりの日", "data": "成績の元"
    #   },
    #   "戻り値": {"days": "取引日の一覧"}
    # }
    def _open_days(self, scope: str, first: int, last: int, data: ModeData) -> list[int]:
        if first > last:
            return []
        if scope != SCOPE_ALL:
            return sorted(set(data.open_days(scope, first, last)))
        found: set[int] = set()
        for symbol in self.symbols:
            found.update(data.open_days(symbol, first, last))
        return sorted(found)

    # {
    #   "責務": {"_resumable": "評価の対象が、自動の再開の条件を満たすかを判定する"},
    #   "処理": [
    #     "銘柄は、自分の成績を、評価に入った理由の期間と件数で判定する",
    #     "全体は、承認済みで止まっていない銘柄が1つでも、全体の理由の期間と件数を満たせば真にする",
    #     "全体の判定では、実践中の銘柄は全体から継承した緊急停止とモデルの固定で除かない(自分の理由では除く)"
    #   ],
    #   "引数": {"scope": "allか銘柄", "now_ms": "時刻", "data": "成績の元", "config": "設定"},
    #   "戻り値": {"ok": "条件を満たすならTrue"}
    # }
    def _resumable(self, scope: str, now_ms: int, data: ModeData, config: ModesConfig) -> bool:
        item = self.state.scope(scope)
        need = resume_requirement(config, item.reasons)
        if scope != SCOPE_ALL:
            return evaluate_candidate(
                config, self.state, scope, now_ms, data, need, item.since_ms
            ).eligible
        for symbol in self.symbols:
            own = self.state.scope(symbol)
            # 実践中の銘柄は、全体の停止を理由に全体の再開を妨げない。評価中の銘柄は今までどおり除く
            inherited = own.mode != "practice"
            if not own.approved or own.permitted or self.state.blocked(symbol, inherited=inherited):
                continue
            since = [
                t for t in (item.since_ms, own.since_ms if own.mode != "practice" else None) if t
            ]
            floor = max(since) if since else None
            if evaluate_candidate(config, self.state, symbol, now_ms, data, need, floor).eligible:
                return True
        return False

    # {
    #   "責務": {
    #     "_resume": "承認済みで、止められていない評価の対象を、条件を満たせば自動で実践にする"
    #   },
    #   "処理": [
    #     "承認の記録がある対象は、_promote_permitted で昇格の基準を判定する",
    #     "それ以外は、従来の自動の再開の基準で判定する"
    #   ],
    #   "引数": {
    #     "now_ms": "時刻", "scope": "allか銘柄", "data": "成績の元", "config": "設定",
    #     "promotion": "昇格の判定に使う成績の元(Noneなら昇格しない)",
    #     "claim": "確認期間を使用済みにする関数(銘柄、版ID、期間名、今日)。Trueで使えた"
    #   },
    #   "戻り値": {"changes": "保存した変更"}
    # }
    def _resume(
        self,
        now_ms: int,
        scope: str,
        data: ModeData,
        config: ModesConfig,
        promotion: ModeData | None = None,
        claim: Callable[[str, str, str, int], bool] | None = None,
    ) -> list[ModeChange]:
        item = self.state.scope(scope)
        if item.mode != "evaluation" or not item.approved:
            return []
        if item.permitted:
            return self._promote_permitted(now_ms, scope, config, promotion, claim)
        if self.state.blocked(scope):
            return []
        if not self._resumable(scope, now_ms, data, config):
            return []
        return self._commit(
            [ModeChange(now_ms, scope, "practice", make_reason("resume", ["auto"]))]
        )

    # {
    #   "責務": {"_promote_permitted": "承認の記録がある対象を、基準を満たした時だけ自動で実践にする"},
    #   "処理": [
    #     "全体は、止められていなくて実践の銘柄が1つ以上あれば実践にする(基準は全体の既存の条件どおり)",
    #     "銘柄は、止められておらず、全体の緊急停止が解除済みで、strictの昇格の条件を判定する",
    #     "確認期間の判定が確定し、他の条件がすべて揃った時だけ、確認期間を使用済みにする",
    #     "使用済みにできなければ、昇格しない。使用済みにしたら、全部の条件を満たした時だけ実践にする",
    #     "確認期間が無い、または判定が未確定の間は、何もしない(確認期間を使わない)"
    #   ],
    #   "引数": {
    #     "now_ms": "時刻", "scope": "allか銘柄", "config": "設定",
    #     "promotion": "昇格の判定に使う成績の元(Noneなら銘柄は昇格しない)",
    #     "claim": "確認期間を使用済みにする関数。Trueで使えた"
    #   },
    #   "戻り値": {"changes": "保存した変更"},
    #   "補足": ["承認だけでは実践にならない。取引の可否は can_trade_real が決める"]
    # }
    def _promote_permitted(
        self,
        now_ms: int,
        scope: str,
        config: ModesConfig,
        promotion: ModeData | None,
        claim: Callable[[str, str, str, int], bool] | None,
    ) -> list[ModeChange]:
        # 緊急停止の間は昇格しない。解除の後は、承認の記録が残っていれば基準の判定に戻る
        if self.state.mode(SCOPE_ALL) == "emergency":
            return []
        if [name for name in self.state.blocked(scope) if name != "emergency"]:
            return []
        if scope == SCOPE_ALL:
            if not any(
                self.mode(symbol) == "practice" and not self.state.revoking(symbol)
                for symbol in self.symbols
            ):
                return []
            return self._commit(
                [ModeChange(now_ms, scope, "practice", make_reason("resume", ["auto"]))]
            )
        if promotion is None:
            return []
        practice = tuple(symbol for symbol in self.symbols if self.mode(symbol) == "practice")
        found = evaluate_candidate(
            config,
            self.state,
            scope,
            now_ms,
            promotion,
            self._requirement(scope, config),
            self.state.scope(scope).since_ms,
            strict=True,
            practice=practice,
        )
        holdout = promotion.holdouts.get(scope)
        # 確認期間が無い、または判定が確定していない間は、使わずに待つ
        if holdout is None or found.criteria.get("c9_holdout") in (None, criteria.MISSING):
            return []
        # 確認期間以外の条件が全部揃った時だけ、確認期間を使う
        if not all(ok for name, ok in found.checks.items() if name != "c9_holdout"):
            return []
        if claim is None or not claim(scope, holdout.ledger_id, holdout.period, day_of(now_ms)):
            return []
        if not found.eligible:
            return []
        return self._commit(
            [ModeChange(now_ms, scope, "practice", make_reason("resume", ["auto"]))]
        )

    # {
    #   "責務": {"_review"},
    #   "処理": [
    #     "停止ルールで評価になったことのある対象で、見直しが必要か判定する",
    #     "短い期間(設定の取引日数)に停止を繰り返した、または評価のまま設定の取引日数がたった"
    #   ],
    #   "引数": {"now_ms": "時刻", "data": "成績の元", "ended": "終わった取引日", "config": "設定"},
    #   "戻り値": {"changes": "保存した変更"}
    # }
    def _review(
        self, now_ms: int, data: ModeData, ended: int, config: ModesConfig
    ) -> list[ModeChange]:
        out: list[ModeChange] = []
        for scope in (SCOPE_ALL, *self.symbols):
            item = self.state.scope(scope)
            # 承認の記録の後、基準を待つ間は見直しの対象にしない(待つのが正常な状態)
            if item.mode != "evaluation" or not item.approved or item.permitted:
                continue
            if self.state.in_review(scope):
                continue
            why = ""
            if len(item.stops_ms) >= config.review_stops and item.stops_ms[-1] == item.since_ms:
                first = day_of(item.stops_ms[-config.review_stops])
                last = day_of(item.stops_ms[-1])
                if len(self._open_days(scope, first + 1, last, data)) <= config.review_window_days:
                    why = "repeat_stop"
            if not why and item.since_ms is not None and not self.state.blocked(scope):
                waited = self._open_days(scope, day_of(item.since_ms) + 1, ended, data)
                if len(waited) >= config.review_stuck_days:
                    if not self._resumable(scope, now_ms, data, config):
                        why = "no_recovery"
            if why:
                out += self._commit([self._note(now_ms, scope, "review", [why])])
        return out

    # {
    #   "責務": {"candidates": "評価の銘柄の、昇格の候補の判定を返す"},
    #   "処理": [
    #     "評価の銘柄ごとに、昇格の条件(C1〜C10を含む)を判定する。承認はしない",
    #     "実践中の銘柄を、C10の比べる相手として渡す"
    #   ],
    #   "引数": {"now_ms": "今の時刻", "data": "成績の元"},
    #   "戻り値": {"found": "銘柄ごとの判定。画面と通知に表示する"}
    # }
    def candidates(self, now_ms: int, data: ModeData) -> dict[str, Candidate]:
        config = self._active(now_ms)
        # C10の比べる相手は、判定の時点で実践中の銘柄(候補自身を除く)
        practice = tuple(symbol for symbol in self.symbols if self.mode(symbol) == "practice")
        return {
            symbol: evaluate_candidate(
                config,
                self.state,
                symbol,
                now_ms,
                data,
                self._requirement(symbol, config),
                self.state.scope(symbol).since_ms,
                strict=True,
                practice=practice,
            )
            for symbol in self.symbols
            if self.mode(symbol) == "evaluation"
        }

    # {
    #   "責務": {"permit_symbol": "利用者の承認を記録する。実践にはしない(取引は基準を満たした自動の昇格だけ)"},
    #   "処理": [
    #     "知らない銘柄、評価でない、取り消し中は拒否する",
    #     "承認の記録だけを保存する。基準は見ない。モードは評価のまま",
    #     "取引してよいかは can_trade_real が返す。承認だけでは真にならない"
    #   ],
    #   "引数": {"symbol": "銘柄", "now_ms": "時刻"},
    #   "戻り値": {"changes": "保存した変更"},
    #   "エラー": {"ModeError": "知らない銘柄、評価でない、取り消し中"}
    # }
    def permit_symbol(self, symbol: str, now_ms: int) -> list[ModeChange]:
        if symbol not in self.symbols:
            raise ModeError(f"扱わない銘柄です: {symbol}")
        if self.mode(symbol) != "evaluation":
            raise ModeError(f"{symbol}は評価ではありません")
        if self.state.revoking(symbol):
            raise ModeError(f"{symbol}は承認の取り消し中です")
        return self._commit([ModeChange(now_ms, symbol, "evaluation", make_reason("permit"))])

    # {
    #   "責務": {"start_practice": "仮想の運用(paper)の開始で、承認を省いて全体と全銘柄を実践にする"},
    #   "処理": ["評価の対象だけを実践にする。実践、緊急停止、承認の取り消し中の対象は変えない"],
    #   "引数": {"now_ms": "時刻"},
    #   "戻り値": {"changes": "保存した変更"},
    #   "補足": [
    #     "実際のお金の取引には使いません(承認の関門を通らないため)。仮想の運用に停止ルールの効果を入れる用です",
    #     "一度も承認していない銘柄でも実践になるため、can_trade_realを実の注文の判定に使う側は、仮想の口座の識別子で分けます"
    #   ]
    # }
    def start_practice(self, now_ms: int) -> list[ModeChange]:
        changes = [
            ModeChange(now_ms, scope, "practice", make_reason("approve", ["paper"]))
            for scope in (SCOPE_ALL, *self.symbols)
            if self.mode(scope) == "evaluation" and not self.state.revoking(scope)
        ]
        return self._commit(changes)

    # {
    #   "責務": {"permit_global": "利用者の承認を全体に記録する。実践にはしない(自動の昇格が行う)"},
    #   "処理": ["全体が評価で、取り消し中でない時だけ承認の記録を保存する。モードは変えない"],
    #   "引数": {"now_ms": "時刻"},
    #   "戻り値": {"changes": "保存した変更"},
    #   "エラー": {"ModeError": "全体が評価でない(緊急停止は先に解除する)、取り消し中"}
    # }
    def permit_global(self, now_ms: int) -> list[ModeChange]:
        if self.mode(SCOPE_ALL) != "evaluation":
            raise ModeError("全体が評価の時だけ承認を記録できます。緊急停止は先に解除します")
        if self.state.revoking(SCOPE_ALL):
            raise ModeError("全体は承認の取り消し中です")
        return self._commit([ModeChange(now_ms, SCOPE_ALL, "evaluation", make_reason("permit"))])

    # {
    #   "責務": {"request_revoke": "利用者の操作で、承認の取り消しを始める"},
    #   "処理": [
    #     "承認済みで取り消し中でない対象を、取消要求にする。この時点で実の新規注文は止まる",
    #     "モードは変えない。評価に戻すのは取消済みになってから",
    #     "取消失敗の対象は、もう一度依頼できる(決済を送り直せるようになる)",
    #     "記録できない時は、対象の実の注文をこの処理が動く間だけ止め、例外を上げ直す"
    #   ],
    #   "引数": {"scope": "allか銘柄", "now_ms": "時刻", "close_now": "建玉を即時に決済するか"},
    #   "戻り値": {"changes": "保存した変更"},
    #   "エラー": {
    #     "ModeError": "知らない対象、承認がない、取り消し中",
    #     "LedgerWriteError": "保存できない"
    #   }
    # }
    def request_revoke(
        self, scope: str, now_ms: int, *, close_now: bool = False
    ) -> list[ModeChange]:
        if scope != SCOPE_ALL and scope not in self.symbols:
            raise ModeError(f"扱わない銘柄です: {scope}")
        if self.state.scope(scope).revoke in ("requested", "retry"):
            raise ModeError(f"{scope}はすでに取り消し中です")
        if not self.state.scope(scope).approved:
            raise ModeError(f"{scope}は承認していません")
        note = "close_now" if close_now else ""
        try:
            changes = self.record_revoke(scope, "request", now_ms, note)
        except LedgerWriteError:
            # 記録できなくても、利用者が止めた対象の実の注文は出さない(読み直しでも戻さない)
            self._unrecorded_revokes.add(scope)
            raise
        self._unrecorded_revokes.discard(scope)
        return changes

    # {
    #   "責務": {"confirm_revoked": "取消失敗の対象を、利用者の確認で取消済みにする"},
    #   "処理": ["取消失敗の状態を確かめて、取消済みを記録する"],
    #   "引数": {"scope": "allか銘柄", "now_ms": "時刻"},
    #   "戻り値": {"changes": "保存した変更"},
    #   "エラー": {"ModeError": "取消失敗の状態でない"}
    # }
    def confirm_revoked(self, scope: str, now_ms: int) -> list[ModeChange]:
        if self.state.scope(scope).revoke != "failed":
            raise ModeError(f"{scope}は取消失敗の状態ではありません")
        return self.record_revoke(scope, "done", now_ms)

    # {
    #   "責務": {"record_revoke": "承認の取り消しの段階を記録する"},
    #   "処理": ["取消済みは実践を評価にし、他の段階はモードを変えずに記録する"],
    #   "引数": {
    #     "scope": "allか銘柄", "step": "request、retry、failed、close、done", "now_ms": "時刻",
    #     "note": "メモ"
    #   },
    #   "戻り値": {"changes": "保存した変更"},
    #   "エラー": {"ModeError": "移れない段階", "LedgerWriteError": "保存できない"}
    # }
    def record_revoke(self, scope: str, step: str, now_ms: int, note: str = "") -> list[ModeChange]:
        mode = self.mode(scope)
        if step == "done" and mode == "practice":
            mode = "evaluation"
        reason = make_reason("revoke", [step], note)
        return self._commit([ModeChange(now_ms, scope, mode, reason)])

    # {
    #   "責務": {"pending_revocations": "承認の取り消し中の対象を返す"},
    #   "処理": ["全体と扱う銘柄のうち、取り消し中のものを集める"],
    #   "引数": {},
    #   "戻り値": {"scopes": "全体を先頭にした、allか銘柄の一覧"}
    # }
    def pending_revocations(self) -> list[str]:
        return [name for name in (SCOPE_ALL, *self.symbols) if self.state.revoking(name)]

    # {
    #   "責務": {"emergency": "緊急停止にする。続いている緊急停止と同じ理由なら何もしない"},
    #   "引数": {"code": "理由の名前", "message": "利用者に見せる文", "now_ms": "時刻"},
    #   "戻り値": {"changes": "保存した変更"}
    # }
    def emergency(self, code: str, message: str, now_ms: int) -> list[ModeChange]:
        current = self.state.emergencies[-1] if self.state.emergencies else None
        if self.mode(SCOPE_ALL) == "emergency" and current is not None and code in current.codes:
            return []
        reason = make_reason("emergency", [code], message.replace("\n", " "))
        return self._commit([ModeChange(now_ms, SCOPE_ALL, "emergency", reason)])

    # {
    #   "責務": {"user_stop": "利用者の停止操作。緊急停止にする"},
    #   "引数": {"now_ms": "時刻"},
    #   "戻り値": {"changes": "保存した変更"}
    # }
    def user_stop(self, now_ms: int) -> list[ModeChange]:
        return self.emergency("user_stop", "利用者の停止操作", now_ms)

    # {
    #   "責務": {"release_emergency": "利用者が緊急停止を解除する。評価になる"},
    #   "引数": {"now_ms": "時刻"},
    #   "戻り値": {"changes": "保存した変更"},
    #   "エラー": {"ModeError": "緊急停止でない"}
    # }
    def release_emergency(self, now_ms: int) -> list[ModeChange]:
        if self.mode(SCOPE_ALL) != "emergency":
            raise ModeError("緊急停止ではありません")
        return self._commit([ModeChange(now_ms, SCOPE_ALL, "evaluation", make_reason("release"))])

    # {
    #   "責務": {"sync_emergency": "trader が検知した緊急停止の理由を取り込む"},
    #   "引数": {"trader": "emergenciesを持つTrader", "now_ms": "時刻"},
    #   "戻り値": {"changes": "保存した変更。新しい理由だけ"}
    # }
    def sync_emergency(self, trader: object, now_ms: int) -> list[ModeChange]:
        out: list[ModeChange] = []
        for alert in getattr(trader, "emergencies", []):
            out += self.emergency(alert.code, alert.message, now_ms)
        return out

    # {
    #   "責務": {"check_price_gap": "価格が届かない異常を判定し、緊急停止にする"},
    #   "引数": {
    #     "symbol": "銘柄", "venue": "取引先", "last_quote_ms": "最後に価格が届いた時刻",
    #     "now_ms": "今の時刻", "open_at": "時刻に市場が開いているかを返す関数"
    #   },
    #   "戻り値": {"changes": "保存した変更"}
    # }
    def check_price_gap(
        self,
        symbol: str,
        venue: str,
        last_quote_ms: int,
        now_ms: int,
        open_at: Callable[[int], bool],
    ) -> list[ModeChange]:
        config = self._active(now_ms)
        if not price_gap(config, venue, last_quote_ms, now_ms, open_at):
            return []
        return self.emergency(
            "price_gap", f"{symbol}の価格が{config.price_gap_s}秒以上届きません", now_ms
        )

    # {
    #   "責務": {"check_orders": "実口座の注文の失敗が連続したら、緊急停止にする"},
    #   "引数": {"orders": "注文の状態の履歴", "now_ms": "今の時刻"},
    #   "戻り値": {"changes": "保存した変更"}
    # }
    def check_orders(self, orders: Sequence[Order], now_ms: int) -> list[ModeChange]:
        if not order_failures_exceeded(self._active(now_ms), orders):
            return []
        return self.emergency("order_failures", "注文の失敗が続いています", now_ms)

    # {
    #   "責務": {
    #     "fix_model": "評価の間に、モデルの版を固定する。判定の期間はこの日の翌取引日から数える"
    #   },
    #   "処理": [
    #     "実際のお金で取引している銘柄があれば、版を変えない",
    #     "版を記録する。手法や指標の組み合わせを変えた版は、利用者の承認まで自動で戻さない"
    #   ],
    #   "引数": {
    #     "version": "版", "now_ms": "時刻", "symbol": "銘柄。省略は全体",
    #     "method_changed": "手法や指標の組み合わせを変えたか"
    #   },
    #   "戻り値": {"changes": "保存した変更"},
    #   "エラー": {"ModeError": "実践中、または版の名前が不正"}
    # }
    def fix_model(
        self, version: str, now_ms: int, *, symbol: str | None = None, method_changed: bool = False
    ) -> list[ModeChange]:
        if not version or "|" in version or " " in version:
            raise ModeError(f"版の名前が不正です: {version!r}")
        targets = (symbol,) if symbol else self.symbols
        if any(self.can_trade_real(target) for target in targets):
            raise ModeError("実践中は版を変えません")
        kind = "changed" if method_changed else "same"
        return self._commit(
            [self._note(now_ms, symbol or SCOPE_ALL, "model", [f"{version}|{kind}"])]
        )

    # {
    #   "責務": {"needs_retrain": "評価に入った直後の、再学習がまだ済んでいないかを返す"},
    #   "処理": ["停止ルールで評価になり、その後に版を固定していなければ真にする"],
    #   "引数": {"scope": "allか銘柄"},
    #   "戻り値": {"due": "再学習が必要ならTrue"}
    # }
    def needs_retrain(self, scope: str) -> bool:
        item = self.state.scope(scope)
        if item.mode != "evaluation" or item.since_ms is None or not item.reasons:
            return False
        fixed, _ = self.state.model_of(scope)
        return fixed is None or fixed < item.since_ms
