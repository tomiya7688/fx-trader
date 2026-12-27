# {
#   "責務": {"runtime.live": "実際の業者の接続を、必ずGuardedBrokerで包んでTraderへ渡す"},
#   "補足": [
#     "建ての直前に、設定の有効化、利用者の承認、仮想口座の成績の基準を毎回確かめます",
#     "読めないもの、確かめられないものは、建てない側にします。決済と逆指値は止めません",
#     "建ては modes.gate.guarded_submit(account=\"real\") から送ります",
#     "運転(runtime.runtime)の start から runtime/live_wire.py で組み立てを呼びます",
#     "tick の建てには使いません",
#     "組み立ての結果が Trader でも、建ては門と guarded_submit の経路だけです。初期状態は無効です"
#   ]
# }
import logging
import tomllib
from collections.abc import Callable
from pathlib import Path

from fx_trader.brokers.errors import SpecUnconfirmed
from fx_trader.ledger.journal import load
from fx_trader.ledger.records import ACCOUNT_MAIN, SCOPE_ALL, ModeChange
from fx_trader.modes.manager import ModeManager
from fx_trader.modes.promotion import ModeData, evaluate_candidate
from fx_trader.modes.state import changes_for, parse_reason
from fx_trader.storage import Store
from fx_trader.trading.broker import Broker, BrokerError, GuardedBroker
from fx_trader.trading.records import Order, OrderRequest, OrderState
from fx_trader.trading.trader import Notifier, OrderJournal, Trader, TraderConfig

_LOG = logging.getLogger(__name__)


# {
#   "責務": {"LiveUnavailable": "実口座の取引の窓口を作らない理由を表す"},
#   "フィールド": {"reason": "virtual、account、not_configured、unconfirmed"}
# }
class LiveUnavailable(Exception):
    # {
    #   "責務": {"__init__": "理由を持つ"},
    #   "処理": ["理由を例外の文にもする"],
    #   "引数": {"reason": "理由の名前"},
    #   "戻り値": []
    # }
    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


# {
#   "責務": {"load_live_enabled": "設定ファイルで実際の注文が有効かを返す"},
#   "処理": ["[live] enabled が真偽値のtrueの時だけ有効にする", "読めない時は無効にする"],
#   "引数": {"path": "config/live.toml の場所"},
#   "戻り値": {"enabled": "有効ならTrue"}
# }
def load_live_enabled(path: Path) -> bool:
    try:
        with path.open("rb") as file:
            return tomllib.load(file)["live"]["enabled"] is True
    # 深い入れ子は tomllib の再帰で RecursionError になるため、読めない扱いに含める
    except (OSError, ValueError, KeyError, TypeError, RecursionError):
        return False


# {
#   "責務": {"_user_approved": "全体と銘柄の直近の承認が、利用者の承認かを返す"},
#   "処理": [
#     "口座mainの承認の記録(permitと、旧いapprove)を読み、対象ごとに最後の承認を残す",
#     "承認の記録だけでは取引しない。取引の可否は can_trade_real と設定が決める",
#     "仮想運用の開始の承認(approve:paper)は、利用者の承認にしない"
#   ],
#   "引数": {"store": "モードの記録", "symbol": "銘柄。Noneはどれかの対象に利用者の承認があるか"},
#   "戻り値": {"ok": "利用者の承認ならTrue"}
# }
def _user_approved(store: Store, symbol: str | None) -> bool:
    latest: dict[str, bool] = {}
    for item in changes_for(load(store, ModeChange), ACCOUNT_MAIN):
        event, codes, _ = parse_reason(item.reason)
        # 承認の記録(permit)は利用者の承認。自動の昇格(resume)は承認を変えないため数えない
        if event == "permit":
            latest[item.scope] = True
        elif event == "approve":
            latest[item.scope] = "paper" not in codes
    if symbol is None:
        return any(latest.values())
    return latest.get(SCOPE_ALL, False) and latest.get(symbol, False)


# {
#   "責務": {"_LiveEntryGate": "建ての直前に、実際の注文を許す条件を全部確かめる門"},
#   "フィールド": {
#     "manager": "モードの管理", "store": "モードの記録", "enabled": "設定の有効化を返す関数",
#     "data": "仮想の成績の元を返す関数", "clock": "今の時刻(ミリ秒)を返す関数"
#   }
# }
class _LiveEntryGate:
    # {
    #   "責務": {"__init__": "判定に使う元を持つ"},
    #   "処理": ["引数を保持する"],
    #   "引数": {
    #     "manager": "モードの管理", "store": "モードの記録", "enabled": "有効化の関数",
    #     "data": "成績の元の関数", "clock": "時刻の関数"
    #   },
    #   "戻り値": []
    # }
    def __init__(
        self,
        manager: ModeManager,
        store: Store,
        enabled: Callable[[], bool],
        data: Callable[[], ModeData],
        clock: Callable[[], int],
    ) -> None:
        self.manager = manager
        self.store = store
        self.enabled = enabled
        self.data = data
        self.clock = clock

    # {
    #   "責務": {"reason": "建ての注文を止める理由を返す"},
    #   "処理": [
    #     "有効化、記録の読み取り、実践、利用者の承認、仮想の成績の順に確かめる",
    #     "判定の途中の例外は、状態が読めないとして止める"
    #   ],
    #   "引数": {"symbol": "銘柄"},
    #   "戻り値": {"reason": "止める理由。送ってよければNone"}
    # }
    def reason(self, symbol: str) -> str | None:
        try:
            if self.enabled() is not True:
                return "live_disabled"
            if not self.manager.readable:
                return "state_unreadable"
            if not self.manager.can_trade_real(symbol):
                return "not_approved"
            if not _user_approved(self.store, symbol):
                return "not_approved"
            return None if self._meets_criteria(symbol) else "criteria"
        except Exception:
            # どの失敗でも建てない側にする
            _LOG.exception("実際の注文の条件を確かめられません: %s", symbol)
            return "state_unreadable"

    # {
    #   "責務": {"_meets_criteria": "直近の停止の後の仮想の成績が、基準を満たすかを返す"},
    #   "処理": [
    #     "全体と銘柄の直近の停止の時刻の遅い方から数える",
    #     "期間と件数は承認と再開で確かめ済みなので、取引1件以上で成績の条件を判定する"
    #   ],
    #   "引数": {"symbol": "銘柄"},
    #   "戻り値": {"ok": "満たすならTrue"}
    # }
    def _meets_criteria(self, symbol: str) -> bool:
        state = self.manager.state
        stops = [
            state.scope(scope).stops_ms[-1]
            for scope in (SCOPE_ALL, symbol)
            if state.scope(scope).stops_ms
        ]
        return evaluate_candidate(
            self.manager.config,
            state,
            symbol,
            self.clock(),
            self.data(),
            (0, 1),
            max(stops, default=None),
        ).eligible


# {
#   "責務": {"_LiveBroker": "仕様が未確認の建てを、送っていない拒否にするGuardedBroker"}
# }
class _LiveBroker(GuardedBroker):
    # {
    #   "責務": {"place_order": "門を通して建てを送る"},
    #   "処理": ["接続が仕様の未確認で止めた場合は、送っていないので拒否の注文にする"],
    #   "引数": {"request": "注文の依頼"},
    #   "戻り値": {"order": "業者の応答か、拒否のOrder"},
    #   "エラー": {"BrokerError": "業者の通信の失敗"}
    # }
    def place_order(self, request: OrderRequest) -> Order:
        try:
            return super().place_order(request)
        except SpecUnconfirmed:
            return Order(
                request.client_id,
                request.symbol,
                request.side,
                request.units,
                "entry",
                "market",
                OrderState.REJECTED,
                request.ts_ms,
                request.ts_ms,
                leverage=request.leverage,
                reason="unconfirmed",
                virtual=self.virtual,
            )


# {
#   "責務": {"build_live_trader": "実際の業者の接続をGuardedBrokerで包んだTraderを作る"},
#   "処理": [
#     "仮想口座の接続と、main以外の口座は作らない",
#     "設定が無効で利用者の承認の記録がなければ、業者を呼ばずに作らない",
#     "一覧と残高の取得が仕様の未確認なら作らない。通信の失敗は Trader が扱うので作る"
#   ],
#   "引数": {
#     "inner": "業者の接続", "journal": "注文の記録先", "manager": "mainの口座のモードの管理",
#     "store": "モードの記録", "enabled": "設定の有効化を返す関数",
#     "data": "仮想の成績の元を返す関数", "clock": "今の時刻を返す関数",
#     "config": "待ち時間", "notify": "通知先"
#   },
#   "戻り値": {"trader": "実口座の Trader"},
#   "エラー": {"LiveUnavailable": "作らない理由"}
# }
def build_live_trader(
    inner: Broker,
    journal: OrderJournal,
    manager: ModeManager,
    store: Store,
    *,
    enabled: Callable[[], bool],
    data: Callable[[], ModeData],
    clock: Callable[[], int],
    config: TraderConfig | None = None,
    notify: Notifier | None = None,
) -> Trader:
    if inner.virtual:
        raise LiveUnavailable("virtual")
    if manager.account_id != ACCOUNT_MAIN:
        raise LiveUnavailable("account")
    try:
        never_used = enabled() is not True and not _user_approved(store, None)
    except Exception:
        # 読めない時は、建玉の決済ができるように作る。建ては門が止める
        _LOG.exception("実際の注文の設定と承認を読めません")
        never_used = False
    if never_used:
        raise LiveUnavailable("not_configured")
    for read in (inner.list_orders, inner.list_positions, inner.get_balance):
        try:
            read()
        except SpecUnconfirmed:
            raise LiveUnavailable("unconfirmed") from None
        except BrokerError:
            _LOG.warning("業者の確認の取得に失敗しました")
    gate = _LiveEntryGate(manager, store, enabled, data, clock)
    return Trader(_LiveBroker(inner, gate), journal, config, notify)
