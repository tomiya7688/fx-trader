# {
#   "責務": {"trader": "注文の記録、重複の防止、逆指値と決済の手順、照合、緊急停止の窓口(Trader)"},
#   "補足": [
#     "Brokerの上に載ります。仮想口座でも実際の業者の接続でも、同じ手順で動きます",
#     "注文は送る前に記録します(未送信、送信中)。記録できない時は、新規注文を止めます",
#     "応答がない注文は不明にします。不明の間は、同じ目的の注文を送り直しません",
#     "1つの銘柄の建玉は1つまでです。建玉と、結果が確定していない建ての注文の両方を調べます",
#     "逆指値は、約定を確認したら設定し、受付を確認します。確認できなければ決済します",
#     "決済は、逆指値の取消を確認してから、建玉を指定した決済注文を送ります",
#     "緊急停止は、記録と通知だけを行います。利用者が解除するまで、新規注文を送りません",
#     "緊急停止中も、逆指値の設定と、逆指値のない建玉の決済、利用者の決済は行います",
#     "時間は呼び出し側が渡します。step を一定の間隔(数秒)で呼びます",
#     "建ての注文が約定したら、Orderにposition_idが入る必要があります(逆指値と対応づけるため)"
#   ]
# }
import math
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Protocol

from fx_trader.brokers.errors import SpecUnconfirmed
from fx_trader.trading.broker import Broker, BrokerError, GuardedBroker, OrderNotFound
from fx_trader.trading.records import (
    UNSETTLED_STATES,
    Alert,
    CloseRequest,
    Order,
    OrderRequest,
    OrderState,
    Position,
    StopRequest,
)

# 緊急停止中は行わない、ソフトの判断による自動の決済の理由
AUTO_REASONS = ("stop_rule", "horizon", "close_all")
# 通知を受け取る関数。利用者に見せる通知(画面、メール)は後続の機能が実装する
Notifier = Callable[[Alert], None]
# 建玉の数量の照合の、相対誤差の許し
_UNITS_TOLERANCE = 1e-9
_UNSENT_OR_UNKNOWN = (OrderState.UNSENT, OrderState.SENDING, OrderState.UNKNOWN)


# {
#   "責務": {"JournalError": "注文の記録に失敗したことを表す"}
# }
class JournalError(Exception):
    pass


# {
#   "責務": {"OrderJournal": "注文の状態の変化を、追記で記録する呼び出し口"},
#   "補足": [
#     "状態が変わるたびに、その時の注文を1件追記します。書き換えません",
#     "実装はsqliteなどに保存します。保存できない時はJournalErrorを起こします"
#   ]
# }
class OrderJournal(Protocol):
    # {
    #   "責務": {"record": "注文の今の状態を1件追記する"},
    #   "引数": {"order": "注文"},
    #   "戻り値": [],
    #   "エラー": {"JournalError": "記録できない"}
    # }
    def record(self, order: Order) -> None: ...


# {
#   "責務": {"MemoryJournal": "メモリにだけ記録する記録先。テストと、保存先が決まる前の確認に使う"},
#   "フィールド": {"records": "記録した注文の一覧(追記の順)"}
# }
class MemoryJournal:
    # {
    #   "責務": {"__init__": "空の記録を作る"},
    #   "引数": {},
    #   "戻り値": []
    # }
    def __init__(self) -> None:
        self.records: list[Order] = []

    # {
    #   "責務": {"record": "注文を追記する"},
    #   "引数": {"order": "注文"},
    #   "戻り値": []
    # }
    def record(self, order: Order) -> None:
        self.records.append(order)


# {
#   "責務": {"TraderConfig": "確認の待ち時間を保持する(ミリ秒)"},
#   "フィールド": {
#     "stop_confirm_ms": "約定から、逆指値の受付を確認するまで待つ時間(初期値10秒、提案)",
#     "unknown_timeout_ms": "不明の注文を一覧で確定できない時に、緊急停止にする時間(60秒)",
#     "close_confirm_ms": "決済の約定か逆指値の取消を確認できない時に、緊急停止にする時間(60秒)"
#   },
#   "エラー": {"ValueError": "0以下"}
# }
@dataclass(frozen=True)
class TraderConfig:
    stop_confirm_ms: int = 10_000
    unknown_timeout_ms: int = 60_000
    close_confirm_ms: int = 60_000

    # {
    #   "責務": {"__post_init__": "待ち時間が正か確かめる"},
    #   "引数": {},
    #   "戻り値": [],
    #   "エラー": {"ValueError": "0以下"}
    # }
    def __post_init__(self) -> None:
        for name in ("stop_confirm_ms", "unknown_timeout_ms", "close_confirm_ms"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} は1以上にします")


# {
#   "責務": {"SubmitResult": "建ての注文の依頼の結果を保持する"},
#   "フィールド": {
#     "order": "送った注文、または同じ番号の既存の注文。送らなかった場合はNone",
#     "reason": "ok(送った)、または送らなかった理由",
#     "理由の一覧": "duplicate_id、emergency、no_stop、journal、cannot_confirm、",
#     "理由の一覧(続き)": "duplicate_order、duplicate_position"
#   }
# }
@dataclass(frozen=True)
class SubmitResult:
    order: Order | None
    reason: str


# {
#   "責務": {"_Close": "決済の手順1件の進み具合を持つ"},
#   "フィールド": {
#     "position_id": "建玉", "reason": "決済の理由", "number": "この建玉の何回目の手順か",
#     "started_ms": "始めた時刻",
#     "phase": "cancel(逆指値の取消)、closing(決済を送る)、confirm(約定の確認)",
#     "cancel_sent": "取消を送った逆指値の番号(送り直さない)", "close_id": "決済注文の番号",
#     "sent_ms": "決済を送った時刻", "warned": "取消の未確認を通知したか"
#   }
# }
@dataclass
class _Close:
    position_id: str
    reason: str
    number: int
    started_ms: int
    phase: str = "cancel"
    cancel_sent: set[str] = field(default_factory=set)
    close_id: str = ""
    sent_ms: int = 0
    warned: bool = False


# {
#   "責務": {"Trader": "Brokerの上で、注文の安全な送信、逆指値の管理、決済の手順、照合を行う"},
#   "フィールド": {
#     "broker": "業者の接続(仮想口座か、GuardedBrokerで包んだ実際の接続)",
#     "journal": "注文の記録先", "alerts": "通知した一覧(追記の順)",
#     "emergencies": "解除されていない緊急停止の理由(Alert)の一覧"
#   },
#   "補足": [
#     "公開する操作は、submit_entry(建て)、step(定期の処理)、request_close と close_all(決済)、",
#     "startup と reconcile_positions(起動時と照合)、emergency_stop と release_emergency(緊急停止)",
#     "状態の画面と運用モードは、orders、alerts、emergency、closing、is_protectedを読みます"
#   ]
# }
class Trader:
    # {
    #   "責務": {"__init__": "業者と記録先を持ち、状態を空にする"},
    #   "引数": {
    #     "broker": "業者の接続", "journal": "注文の記録先", "config": "待ち時間。省略は初期値",
    #     "notify": "通知を受け取る関数。省略はalertsに足すだけ"
    #   },
    #   "戻り値": [],
    #   "エラー": {"ValueError": "仮想でない業者がGuardedBrokerで包まれていない"}
    # }
    def __init__(
        self,
        broker: Broker,
        journal: OrderJournal,
        config: TraderConfig | None = None,
        notify: Notifier | None = None,
    ) -> None:
        # 実際の業者は、建てを止める門を必ず通す
        if not getattr(broker, "virtual", False) and not isinstance(broker, GuardedBroker):
            raise ValueError("実際の業者は GuardedBroker で包んで渡します")
        self.broker = broker
        self.journal = journal
        self.config = config if config is not None else TraderConfig()
        self.alerts: list[Alert] = []
        self.emergencies: list[Alert] = []
        self._notify = notify
        self._orders: dict[str, Order] = {}
        # 建ての注文の番号 -> 計画の逆指値の価格
        self._planned: dict[str, float] = {}
        # 建玉の番号 -> 逆指値の価格
        self._stop_price: dict[str, float] = {}
        # 建玉の番号 -> 逆指値の受付を確認できなくなった時刻
        self._pending: dict[str, int] = {}
        self._stop_seq: Counter = Counter()
        self._close_seq: Counter = Counter()
        self._closes: dict[str, _Close] = {}
        # 決済に失敗した建玉。自動の決済を繰り返さない
        self._close_failed: set[str] = set()
        # 逆指値の再設定を最後に試した時刻(決済に失敗した建玉の間引き)
        self._last_try: dict[str, int] = {}
        self._seen: set[str] = set()
        self._timed_out: set[str] = set()
        self._virtual = bool(getattr(broker, "virtual", False))

    # {
    #   "責務": {"emergency": "緊急停止中かを返す"},
    #   "戻り値": {"active": "解除されていない理由があればTrue"}
    # }
    @property
    def emergency(self) -> bool:
        return bool(self.emergencies)

    # {
    #   "責務": {"orders": "把握している注文の一覧を返す"},
    #   "戻り値": {"orders": "作った順の一覧(終わった注文を含む)"}
    # }
    @property
    def orders(self) -> tuple[Order, ...]:
        return tuple(self._orders.values())

    # {
    #   "責務": {"closing": "決済の手順の途中の建玉の番号を返す"},
    #   "戻り値": {"ids": "建玉の番号の集合"}
    # }
    @property
    def closing(self) -> frozenset[str]:
        return frozenset(self._closes)

    # {
    #   "責務": {"is_protected": "建玉に、受付済みの逆指値があるかを返す"},
    #   "引数": {"position_id": "建玉の番号"},
    #   "戻り値": {"protected": "受付済みの逆指値があればTrue"}
    # }
    def is_protected(self, position_id: str) -> bool:
        return any(
            o.kind == "stop" and o.position_id == position_id and o.state == OrderState.ACCEPTED
            for o in self._orders.values()
        )

    # {
    #   "責務": {"emergency_stop": "緊急停止にして、利用者に通知する"},
    #   "処理": ["同じ理由(同じ建玉)がすでにあれば何もしない", "なければ重大の通知を作って足す"],
    #   "引数": {
    #     "code": "理由の名前", "message": "利用者に見せる文", "ts_ms": "時刻",
    #     "symbol": "銘柄", "position_id": "建玉"
    #   },
    #   "戻り値": [],
    #   "補足": ["新規注文を止めるだけです。建玉は自動で決済しません"]
    # }
    def emergency_stop(
        self,
        code: str,
        message: str,
        ts_ms: int,
        symbol: str | None = None,
        position_id: str | None = None,
    ) -> None:
        if any(e.code == code and e.position_id == position_id for e in self.emergencies):
            return
        self.emergencies.append(self._alert(ts_ms, "critical", code, message, symbol, position_id))

    # {
    #   "責務": {"release_emergency": "緊急停止を解除する。利用者の操作だけで呼ぶ"},
    #   "処理": ["理由を空にし、解除を通知する"],
    #   "引数": {"ts_ms": "時刻"},
    #   "戻り値": []
    # }
    def release_emergency(self, ts_ms: int) -> None:
        if self.emergencies:
            self.emergencies = []
            self._alert(ts_ms, "warning", "emergency_released", "緊急停止を解除しました")

    # {
    #   "責務": {"submit_entry": "建ての成行の注文を、安全を確かめて送る"},
    #   "処理": [
    #     "同じ番号の注文があれば、送らずにその注文を返す",
    #     "緊急停止中、逆指値の価格がない、同じ銘柄の未確定の注文か建玉がある、",
    #     "建玉を確認できない時は、送らない",
    #     "送る前に、未送信と送信中を記録する。どちらかを記録できなければ送らず、新規注文を止める",
    #     "業者へ送る。応答がなければ不明にする"
    #   ],
    #   "引数": {"request": "注文の依頼", "stop_price": "約定した後に置く逆指値の価格"},
    #   "戻り値": {"result": "結果。送ったならreasonはok"},
    #   "補足": [
    #     "約定は step で確認し、逆指値を置きます",
    #     "実際の業者の接続は、GuardedBrokerで包んでください。無効の間は拒否の注文になります"
    #   ]
    # }
    def submit_entry(self, request: OrderRequest, stop_price: float) -> SubmitResult:
        ts_ms = request.ts_ms
        known = self._orders.get(request.client_id)
        if known is not None:
            return SubmitResult(known, "duplicate_id")
        if self.emergency:
            return SubmitResult(None, "emergency")
        if not (math.isfinite(stop_price) and stop_price > 0):
            return SubmitResult(None, "no_stop")
        for order in self._orders.values():
            if order.purpose == "entry" and order.symbol == request.symbol:
                recent = ts_ms - order.updated_ms < self.config.unknown_timeout_ms
                filled = order.state == OrderState.FILLED and order.position_id not in self._seen
                if order.state in UNSETTLED_STATES or (filled and recent):
                    return SubmitResult(None, "duplicate_order")
        try:
            positions = self.broker.list_positions()
        except BrokerError:
            return SubmitResult(None, "cannot_confirm")
        if any(position.symbol == request.symbol for position in positions):
            return SubmitResult(None, "duplicate_position")
        order = Order(
            request.client_id,
            request.symbol,
            request.side,
            request.units,
            "entry",
            "market",
            OrderState.UNSENT,
            ts_ms,
            ts_ms,
            leverage=request.leverage,
            virtual=self._virtual,
        )
        if not self._store(order, ts_ms):
            del self._orders[order.client_id]
            return SubmitResult(None, "journal")
        self._planned[request.client_id] = float(stop_price)
        sent = self._transmit(order, lambda: self.broker.place_order(request), ts_ms, strict=True)
        if sent is None:
            # 送信中を記録できず、業者へは送っていない
            del self._orders[order.client_id]
            return SubmitResult(None, "journal")
        return SubmitResult(sent, "ok")

    # {
    #   "責務": {"step": "定期の処理。注文の状態の確定、逆指値の設定と確認、決済の手順の進行"},
    #   "処理": [
    #     "業者の注文と建玉の一覧を取る。取れなければ通知して終わる",
    #     "結果が確定していない注文を、一覧の状態で確定する。60秒を超えたら緊急停止にする",
    #     "逆指値のない建玉に逆指値を設定する。確認できなければ決済の手順にする",
    #     "決済の手順を進める"
    #   ],
    #   "引数": {"ts_ms": "今の時刻"},
    #   "戻り値": [],
    #   "補足": [
    #     "緊急停止中も行います",
    #     "一覧に注文がないことだけでは、未送信とは判断しません"
    #   ]
    # }
    def step(self, ts_ms: int) -> None:
        listing = self._fetch(ts_ms)
        if listing is not None:
            self._sync(listing[0])
        self._check_unknown(ts_ms)
        if listing is None:
            return
        positions = {position.position_id: position for position in listing[1]}
        self._seen.update(positions)
        self._protect(positions, ts_ms)
        self._advance_closes(positions, ts_ms)

    # {
    #   "責務": {"request_close": "建玉の決済の手順を始める"},
    #   "処理": [
    #     "緊急停止中の自動の決済(stop_rule、horizon、close_all)は始めない",
    #     "すでに手順の途中なら、何もしない",
    #     "手順を登録して、step で進める"
    #   ],
    #   "引数": {
    #     "position_id": "建玉の番号",
    #     "reason": "決済の理由。stop_rule、horizon、close_all、user、unprotectedなど",
    #     "ts_ms": "今の時刻"
    #   },
    #   "戻り値": {"started": "手順が進んでいる(始めた、または途中)ならTrue"},
    #   "補足": ["利用者の操作(user)は、緊急停止中でも行います"]
    # }
    def request_close(self, position_id: str, reason: str, ts_ms: int) -> bool:
        started = self._register_close(position_id, reason, ts_ms)
        if started:
            self.step(ts_ms)
        return started

    # {
    #   "責務": {"close_all": "業者の全建玉の決済の手順を始める"},
    #   "処理": ["緊急停止中の自動の理由なら何もしない", "建玉の一覧を取り、全部を登録して進める"],
    #   "引数": {"reason": "決済の理由", "ts_ms": "今の時刻"},
    #   "戻り値": {"ids": "手順を始めた建玉の番号。建玉を取得できなければ空"}
    # }
    def close_all(self, reason: str, ts_ms: int) -> list[str]:
        if self.emergency and reason in AUTO_REASONS:
            return []
        try:
            positions = self.broker.list_positions()
        except BrokerError as error:
            self._alert(ts_ms, "critical", "list_failed", f"建玉を取得できません: {error}")
            return []
        ids = [
            p.position_id for p in positions if self._register_close(p.position_id, reason, ts_ms)
        ]
        self.step(ts_ms)
        return ids

    # {
    #   "責務": {"startup": "起動時に、業者の建玉と記録を照合し、逆指値のない建玉を扱う"},
    #   "処理": [
    #     "記録した逆指値の価格を引き継ぐ",
    #     "建玉を照合する。一致しなければ緊急停止にする",
    #     "step で、逆指値のない建玉を同じ手順で扱う"
    #   ],
    #   "引数": {
    #     "recorded": "記録している建玉", "stop_prices": "建玉の番号ごとの、記録した逆指値の価格",
    #     "ts_ms": "今の時刻"
    #   },
    #   "戻り値": {"problems": "不一致の内容。一致していれば空"}
    # }
    def startup(
        self, recorded: Sequence[Position], stop_prices: Mapping[str, float], ts_ms: int
    ) -> list[str]:
        self._stop_price.update({pid: float(price) for pid, price in stop_prices.items()})
        problems = self.reconcile_positions(recorded, ts_ms)
        self.step(ts_ms)
        return problems

    # {
    #   "責務": {"reconcile_positions": "業者の建玉と、記録した建玉を照合する"},
    #   "処理": [
    #     "業者の建玉の一覧を取る。取れなければ緊急停止にする(SpecUnconfirmedも取得失敗)",
    #     "番号、銘柄、向き、数量が一致しない建玉を数える",
    #     "不一致があれば、緊急停止にして通知する"
    #   ],
    #   "引数": {"recorded": "記録している建玉", "ts_ms": "今の時刻"},
    #   "戻り値": {"problems": "不一致の内容(文)。一致していれば空。取得失敗は [\"list_failed\"]"},
    #   "エラー": {"なし": "業者の例外は緊急停止の理由に変えて返す。呼び出し側へは投げない"}
    # }
    def reconcile_positions(self, recorded: Sequence[Position], ts_ms: int) -> list[str]:
        try:
            listed = self.broker.list_positions()
        except (BrokerError, SpecUnconfirmed) as error:
            message = f"建玉を取得できず、照合できません: {error}"
            self.emergency_stop("reconcile_failed", message, ts_ms)
            return ["list_failed"]
        theirs = {p.position_id: p for p in listed}
        mine = {p.position_id: p for p in recorded}
        problems = []
        for pid in sorted(mine.keys() - theirs.keys()):
            problems.append(f"業者にない建玉: {pid}")
        for pid in sorted(theirs.keys() - mine.keys()):
            problems.append(f"記録にない建玉: {pid}")
        for pid in sorted(mine.keys() & theirs.keys()):
            a, b = mine[pid], theirs[pid]
            same = a.symbol == b.symbol and a.side == b.side
            if not (same and math.isclose(a.units, b.units, rel_tol=_UNITS_TOLERANCE)):
                problems.append(f"建玉の内容が違います: {pid}")
        if problems:
            self.emergency_stop("position_mismatch", "; ".join(problems), ts_ms)
        return problems

    # {
    #   "責務": {"_alert": "通知を作り、一覧に足して、通知先へ渡す"},
    #   "引数": {
    #     "ts_ms": "時刻", "level": "warningかcritical", "code": "原因の名前", "message": "文",
    #     "symbol": "銘柄", "position_id": "建玉"
    #   },
    #   "戻り値": {"alert": "作った通知"}
    # }
    def _alert(
        self,
        ts_ms: int,
        level: str,
        code: str,
        message: str,
        symbol: str | None = None,
        position_id: str | None = None,
    ) -> Alert:
        alert = Alert(ts_ms, level, code, message, symbol, position_id)
        self.alerts.append(alert)
        if self._notify is not None:
            self._notify(alert)
        return alert

    # {
    #   "責務": {"_store": "注文を保存して、記録先へ追記する"},
    #   "処理": ["注文の一覧に置く", "記録できなければ、新規注文を止めて、Falseを返す"],
    #   "引数": {"order": "注文", "ts_ms": "時刻"},
    #   "戻り値": {"recorded": "記録できたらTrue"}
    # }
    def _store(self, order: Order, ts_ms: int) -> bool:
        self._orders[order.client_id] = order
        try:
            self.journal.record(order)
        except JournalError as error:
            self.emergency_stop("journal_failed", f"注文を記録できません: {error}", ts_ms)
            return False
        return True

    # {
    #   "責務": {"_transmit": "送信中を記録して業者へ送り、応答を保存する"},
    #   "処理": [
    #     "送信中にして記録する。記録に失敗し、strictがTrueなら、業者へ送らない",
    #     "業者へ送らないときは、一覧を送る前の状態に戻す",
    #     "strictがFalse(逆指値と決済)は、記録に失敗しても送る。建玉を守る操作を止めないため",
    #     "応答があれば、その状態を保存する",
    #     "仕様が未確認で送らずに止めたら(SpecUnconfirmed)、拒否にして記録し、通知する",
    #     "応答がなければ不明にして記録し、通知する。送り直さない"
    #   ],
    #   "引数": {
    #     "order": "未送信の注文(記録済み)", "call": "業者へ送る関数", "ts_ms": "時刻",
    #     "strict": "送信中の記録に失敗したら送らないならTrue(建ての注文)"
    #   },
    #   "戻り値": {"order": "保存した注文。strictで送らなかった場合はNone"}
    # }
    def _transmit(
        self, order: Order, call: Callable[[], Order], ts_ms: int, strict: bool = False
    ) -> Order | None:
        sending = replace(order, state=OrderState.SENDING, updated_ms=ts_ms)
        if not self._store(sending, ts_ms) and strict:
            # 送信中の記録がなければ、業者は注文を知らないままにする
            self._orders[order.client_id] = order
            return None
        try:
            result = call()
        except SpecUnconfirmed as error:
            # 仕様が未確認の操作は業者へ何も送られていないので、結果不明ではなく拒否にする
            rejected = replace(sending, state=OrderState.REJECTED, reason="unconfirmed")
            self._store(rejected, ts_ms)
            message = f"仕様が未確認のため業者へ送っていません: {order.client_id}: {error}"
            self._alert(
                ts_ms, "warning", "spec_unconfirmed", message, order.symbol, order.position_id
            )
            return rejected
        except BrokerError as error:
            unknown = replace(sending, state=OrderState.UNKNOWN, reason="no_response")
            self._store(unknown, ts_ms)
            message = f"注文の結果が分かりません: {order.client_id}: {error}"
            self._alert(ts_ms, "warning", "order_unknown", message, order.symbol, order.position_id)
            return unknown
        self._store(result, ts_ms)
        return result

    # {
    #   "責務": {"_fetch": "業者の注文と建玉の一覧を取る"},
    #   "処理": ["取れなければ通知する"],
    #   "引数": {"ts_ms": "時刻"},
    #   "戻り値": {"listing": "(注文の一覧, 建玉の一覧)。取れなければNone"}
    # }
    def _fetch(self, ts_ms: int) -> tuple[tuple[Order, ...], tuple[Position, ...]] | None:
        try:
            return self.broker.list_orders(), self.broker.list_positions()
        except BrokerError as error:
            self._alert(ts_ms, "warning", "list_failed", f"一覧を取得できません: {error}")
            return None

    # {
    #   "責務": {"_sync": "業者の注文の一覧で、結果が確定していない注文の状態を確定する"},
    #   "処理": [
    #     "知らない注文は、建て以外か結果が確定していないものを取り込む",
    #     "確定していない注文は、一覧の状態にする。確定した状態は戻さない"
    #   ],
    #   "引数": {"listed": "業者の注文の一覧"},
    #   "戻り値": []
    # }
    def _sync(self, listed: Sequence[Order]) -> None:
        for order in listed:
            mine = self._orders.get(order.client_id)
            if mine is None:
                if order.purpose != "entry" or order.state in UNSETTLED_STATES:
                    self._orders[order.client_id] = order
                continue
            open_now = mine.state in UNSETTLED_STATES
            if open_now and (mine.state != order.state or mine.position_id != order.position_id):
                self._store(order, order.updated_ms)

    # {
    #   "責務": {"_check_unknown": "確定できない注文が長く残れば緊急停止にする"},
    #   "処理": ["送信中か不明の注文が、60秒を超えたら、一度だけ通知して緊急停止にする"],
    #   "引数": {"ts_ms": "時刻"},
    #   "戻り値": []
    # }
    def _check_unknown(self, ts_ms: int) -> None:
        for order in list(self._orders.values()):
            old = ts_ms - order.updated_ms >= self.config.unknown_timeout_ms
            if order.state in (OrderState.SENDING, OrderState.UNKNOWN) and old:
                if order.client_id not in self._timed_out:
                    self._timed_out.add(order.client_id)
                    message = (
                        f"注文を確定できません。業者の画面で確認してください: {order.client_id}"
                    )
                    self.emergency_stop("unknown_order", message, ts_ms, order.symbol)

    # {
    #   "責務": {"_protect": "逆指値のない建玉に逆指値を設定し、確認できなければ決済の手順にする"},
    #   "処理": [
    #     "決済の手順の途中の建玉は飛ばす",
    #     "受付済みの逆指値があれば、確認できている",
    #     "結果が確定していない逆指値があれば、送り直さずに待つ",
    #     "なければ、価格を使って逆指値を設定する。価格がなければ決済する",
    #     "拒否されたら決済する。確認できないまま待ち時間を超えたら決済する"
    #   ],
    #   "引数": {"positions": "業者の建玉(番号から引く)", "ts_ms": "時刻"},
    #   "戻り値": []
    # }
    def _protect(self, positions: Mapping[str, Position], ts_ms: int) -> None:
        for pid, position in positions.items():
            if pid in self._closes:
                continue
            mine = [o for o in self._orders.values() if o.kind == "stop" and o.position_id == pid]
            if any(o.state == OrderState.ACCEPTED for o in mine):
                self._pending.pop(pid, None)
                continue
            first = self._pending.setdefault(pid, ts_ms)
            if not any(o.state in _UNSENT_OR_UNKNOWN for o in mine):
                price = self._stop_for(pid)
                if price is None:
                    self._unprotected(position, ts_ms, "逆指値の価格が分かりません")
                    continue
                if pid in self._close_failed and ts_ms - self._last_try.get(pid, -1) < (
                    self.config.stop_confirm_ms
                ):
                    continue
                self._last_try[pid] = ts_ms
                order = self._place_stop(position, price, ts_ms)
                if order.state == OrderState.ACCEPTED:
                    self._pending.pop(pid, None)
                    continue
                if order.state == OrderState.REJECTED:
                    self._unprotected(position, ts_ms, f"逆指値が拒否されました: {order.reason}")
                    continue
            if ts_ms - first >= self.config.stop_confirm_ms:
                self._unprotected(position, ts_ms, "逆指値の受付を確認できません")

    # {
    #   "責務": {"_unprotected": "逆指値を確認できない建玉を、決済の手順にして通知する"},
    #   "処理": ["重大の通知を出す", "決済に失敗したことのある建玉は、繰り返さずに通知だけにする"],
    #   "引数": {"position": "建玉", "ts_ms": "時刻", "why": "理由の文"},
    #   "戻り値": []
    # }
    def _unprotected(self, position: Position, ts_ms: int, why: str) -> None:
        pid = position.position_id
        message = f"建玉を守れません。決済します: {pid}: {why}"
        self._alert(ts_ms, "critical", "stop_failed", message, position.symbol, pid)
        if pid not in self._close_failed:
            self._register_close(pid, "unprotected", ts_ms)

    # {
    #   "責務": {"_stop_for": "建玉の逆指値の価格を返す"},
    #   "処理": ["引き継いだ価格があれば使う", "なければ、建ての注文の計画の価格を使う"],
    #   "引数": {"position_id": "建玉の番号"},
    #   "戻り値": {"price": "価格。分からなければNone"}
    # }
    def _stop_for(self, position_id: str) -> float | None:
        price = self._stop_price.get(position_id)
        if price is not None:
            return price
        for order in self._orders.values():
            if order.purpose == "entry" and order.position_id == position_id:
                price = self._planned.get(order.client_id)
                if price is not None:
                    self._stop_price[position_id] = price
                    return price
        return None

    # {
    #   "責務": {"_place_stop": "建玉に逆指値の注文を1回送る"},
    #   "処理": ["時刻と連番を含む新しい番号で、未送信を記録して送る。再起動の後も重ならない"],
    #   "引数": {"position": "建玉", "price": "逆指値の価格", "ts_ms": "時刻"},
    #   "戻り値": {"order": "保存した注文"}
    # }
    def _place_stop(self, position: Position, price: float, ts_ms: int) -> Order:
        pid = position.position_id
        self._stop_seq[pid] += 1
        cid = f"stop-{pid}-{ts_ms}-{self._stop_seq[pid]}"
        order = Order(
            cid,
            position.symbol,
            -position.side,
            position.units,
            "stop",
            "stop",
            OrderState.UNSENT,
            ts_ms,
            ts_ms,
            stop_price=price,
            position_id=pid,
            virtual=self._virtual,
        )
        self._store(order, ts_ms)
        request = StopRequest(cid, pid, price, ts_ms)
        return self._transmit(order, lambda: self.broker.place_stop(request), ts_ms)

    # {
    #   "責務": {"_register_close": "決済の手順を登録する"},
    #   "処理": [
    #     "緊急停止中の自動の理由なら登録しない",
    #     "すでに途中なら、そのまま(Trueを返す)",
    #     "利用者の操作なら、決済の失敗の記録を消す"
    #   ],
    #   "引数": {"position_id": "建玉", "reason": "理由", "ts_ms": "時刻"},
    #   "戻り値": {"started": "手順が途中か、登録したらTrue"}
    # }
    def _register_close(self, position_id: str, reason: str, ts_ms: int) -> bool:
        if self.emergency and reason in AUTO_REASONS:
            return False
        if position_id in self._closes:
            return True
        self._close_seq[position_id] += 1
        number = self._close_seq[position_id]
        self._closes[position_id] = _Close(position_id, reason, number, ts_ms)
        if reason == "user":
            self._close_failed.discard(position_id)
        return True

    # {
    #   "責務": {"_advance_closes": "決済の手順を1段階ずつ進める"},
    #   "処理": [
    #     "建玉がなければ手順を終える",
    #     "逆指値の取消、決済の送信、約定の確認の順に進める"
    #   ],
    #   "引数": {"positions": "業者の建玉", "ts_ms": "時刻"},
    #   "戻り値": []
    # }
    def _advance_closes(self, positions: Mapping[str, Position], ts_ms: int) -> None:
        for pid, job in list(self._closes.items()):
            position = positions.get(pid)
            if position is None:
                del self._closes[pid]
                self._pending.pop(pid, None)
                continue
            if job.phase == "cancel":
                self._cancel_stops(job, position, ts_ms)
            if job.phase == "closing" and pid in self._closes:
                self._send_close(job, position, ts_ms)
            if job.phase == "confirm" and pid in self._closes:
                self._confirm_close(job, position, ts_ms)

    # {
    #   "責務": {"_cancel_stops": "決済の前に、建玉の逆指値を取り消して確認する"},
    #   "処理": [
    #     "有効か不明の逆指値に、取消を1回だけ送る(送り直さない)",
    #     "業者が注文を知らないと答えたら、取消済みにする",
    #     "仕様が未確認で取消を送らなければ、逆指値は残すとして緊急停止にし、決済を送らない",
    #     "取消の結果が分からなければ、通知して緊急停止にし、決済を送らず一覧で確認する",
    #     "逆指値が約定していれば、手順を終える",
    #     "有効な逆指値がなくなったら、決済の送信に進む"
    #   ],
    #   "引数": {"job": "手順", "position": "建玉", "ts_ms": "時刻"},
    #   "戻り値": []
    # }
    def _cancel_stops(self, job: _Close, position: Position, ts_ms: int) -> None:
        pid = position.position_id
        for order in self._live_stops(pid):
            if order.client_id in job.cancel_sent:
                continue
            job.cancel_sent.add(order.client_id)
            try:
                result = self.broker.cancel_order(order.client_id, ts_ms)
            except OrderNotFound:
                result = replace(order, state=OrderState.CANCELED, updated_ms=ts_ms)
            except SpecUnconfirmed:
                # 取消は業者へ送られていないので、逆指値は残ったままになる。送り直さず止める
                message = (
                    f"仕様が未確認のため逆指値の取消を送っていません。逆指値は残っています: {pid}"
                )
                self.emergency_stop("cancel_unsent", message, ts_ms, position.symbol, pid)
                continue
            except BrokerError as error:
                message = (
                    f"逆指値の取消の結果が分かりません。建玉が守られていないおそれ: {pid}: {error}"
                )
                self.emergency_stop("cancel_unknown", message, ts_ms, position.symbol, pid)
                continue
            self._store(result, ts_ms)
        if any(
            o.kind == "stop" and o.position_id == pid and o.state == OrderState.FILLED
            for o in self._orders.values()
        ):
            del self._closes[pid]
            return
        if self._live_stops(pid):
            if ts_ms - job.started_ms >= self.config.close_confirm_ms and not job.warned:
                job.warned = True
                message = f"逆指値の取消を確認できません。業者の画面で確認してください: {pid}"
                self.emergency_stop("cancel_unconfirmed", message, ts_ms, position.symbol, pid)
            return
        job.phase = "closing"

    # {
    #   "責務": {"_live_stops": "建玉の、有効か結果が確定していない逆指値を返す"},
    #   "引数": {"position_id": "建玉の番号"},
    #   "戻り値": {"orders": "受付済み、未送信、送信中、不明の逆指値"}
    # }
    def _live_stops(self, position_id: str) -> list[Order]:
        return [
            o
            for o in self._orders.values()
            if o.kind == "stop" and o.position_id == position_id and o.state in UNSETTLED_STATES
        ]

    # {
    #   "責務": {"_send_close": "建玉を指定した決済注文を1回だけ送る"},
    #   "処理": ["未送信を記録して送る。拒否なら失敗にする。他は約定の確認に進む"],
    #   "引数": {"job": "手順", "position": "建玉", "ts_ms": "時刻"},
    #   "戻り値": []
    # }
    def _send_close(self, job: _Close, position: Position, ts_ms: int) -> None:
        pid = position.position_id
        job.close_id = f"close-{pid}-{job.started_ms}-{job.number}"
        order = Order(
            job.close_id,
            position.symbol,
            -position.side,
            position.units,
            "close",
            "market",
            OrderState.UNSENT,
            ts_ms,
            ts_ms,
            position_id=pid,
            reason=job.reason,
            virtual=self._virtual,
        )
        self._store(order, ts_ms)
        request = CloseRequest(job.close_id, pid, None, ts_ms, job.reason)
        sent = self._transmit(order, lambda: self.broker.close_position(request), ts_ms)
        job.sent_ms = ts_ms
        if sent.state == OrderState.REJECTED:
            self._close_failed_for(job, position, ts_ms, f"拒否: {sent.reason}")
            return
        job.phase = "confirm"

    # {
    #   "責務": {"_confirm_close": "決済の約定を確認する"},
    #   "処理": [
    #     "決済注文が拒否か取消なら、失敗にする",
    #     "建玉が残ったまま、待ち時間を超えたら、失敗にする"
    #   ],
    #   "引数": {"job": "手順", "position": "建玉", "ts_ms": "時刻"},
    #   "戻り値": []
    # }
    def _confirm_close(self, job: _Close, position: Position, ts_ms: int) -> None:
        order = self._orders.get(job.close_id)
        if order is not None and order.state in (OrderState.REJECTED, OrderState.CANCELED):
            self._close_failed_for(job, position, ts_ms, f"{order.state}: {order.reason}")
        elif ts_ms - job.sent_ms >= self.config.close_confirm_ms:
            self._close_failed_for(job, position, ts_ms, "約定を確認できません")

    # {
    #   "責務": {"_close_failed_for": "建玉が残る決済の失敗を扱う"},
    #   "処理": [
    #     "手順を終え、この建玉の自動の決済を止める",
    #     "利用者に通知し、緊急停止にする",
    #     "逆指値を設定し直す"
    #   ],
    #   "引数": {"job": "手順", "position": "建玉", "ts_ms": "時刻", "why": "理由の文"},
    #   "戻り値": []
    # }
    def _close_failed_for(self, job: _Close, position: Position, ts_ms: int, why: str) -> None:
        pid = position.position_id
        del self._closes[pid]
        self._close_failed.add(pid)
        message = (
            f"決済できませんでした。建玉が残っています。業者の画面で確認してください: {pid}: {why}"
        )
        self.emergency_stop("close_failed", message, ts_ms, position.symbol, pid)
        self._pending[pid] = ts_ms
        self._protect({pid: position}, ts_ms)
