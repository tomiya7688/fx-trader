# {
#   "責務": {"runtime.live_wire": "運転から実口座の組み立てを呼び、理由つきで結果を返す"},
#   "補足": [
#     "設定が無効なら、鍵も業者の接続も作らず、何も外へ送りません",
#     "鍵が無い、読めない、照会が失敗した時は Trader を返さず、理由だけを返します",
#     "返した Trader は運転の建てには使いません。建ては門と guarded_submit の経路だけです",
#     "業者の接続の本体(GmoFxBroker)は仕様が未確認のため、照会も建ても送らず止まります"
#   ]
# }
import logging
import sqlite3
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from fx_trader.brokers.errors import SpecUnconfirmed
from fx_trader.brokers.gmo_fx import GmoFxBroker, Transport, load_client
from fx_trader.ledger.journal import LedgerWriteError, latest_live_stop, save
from fx_trader.ledger.records import LiveStop
from fx_trader.modes.manager import ModeManager
from fx_trader.modes.promotion import ModeData
from fx_trader.runtime.live import LiveUnavailable, build_live_trader, load_live_enabled
from fx_trader.status.credentials import CredentialReader
from fx_trader.storage import Store
from fx_trader.trading.broker import Broker, BrokerError
from fx_trader.trading.records import Balance, Order, Position
from fx_trader.trading.trader import OrderJournal, Trader

_LOG = logging.getLogger(__name__)


# {
#   "責務": {"LiveSettings": "実口座の組み立てに要る設定と部品をまとめる"},
#   "フィールド": {
#     "path": "config/live.toml の場所",
#     "inner": "鍵から業者の接続を作る関数。鍵が無ければNoneを返す",
#     "clock": "今の時刻(ミリ秒)を返す関数"
#   }
# }
@dataclass(frozen=True)
class LiveSettings:
    path: Path
    inner: Callable[[], Broker | None]
    clock: Callable[[], int]


# {
#   "責務": {"LiveWiring": "組み立ての結果。成功ならTrader、失敗なら理由を持つ"},
#   "フィールド": {
#     "trader": "実口座の Trader。作れなければNone。停止中は緊急停止にした Trader",
#     "reason": "建てられない理由。建てられるならNone"
#   }
# }
@dataclass(frozen=True)
class LiveWiring:
    trader: Trader | None
    reason: str | None


# {
#   "責務": {"_ReadProbe": "照会の失敗を記録してから、業者の例外をそのまま返す包み"},
#   "処理": ["照会の3操作だけ失敗を記録する。それ以外は業者へそのまま渡す"],
#   "フィールド": {"_inner": "包んだ業者", "failed": "失敗した照会の名前。無ければNone"}
# }
class _ReadProbe:
    # {
    #   "責務": {"__init__": "包む業者を持つ"},
    #   "処理": ["業者と、失敗の記録の初期値を保持する"],
    #   "引数": {"inner": "包む業者"},
    #   "戻り値": []
    # }
    def __init__(self, inner: Broker) -> None:
        self._inner = inner
        self.failed: str | None = None
        self.name = inner.name
        self.virtual = inner.virtual

    # {
    #   "責務": {"__getattr__": "照会以外の操作を業者へそのまま渡す"},
    #   "引数": {"name": "操作の名前"},
    #   "戻り値": {"attribute": "業者の属性"}
    # }
    def __getattr__(self, name: str):
        return getattr(self._inner, name)

    # {
    #   "責務": {"_read": "照会を1回行い、業者の通信の失敗だけ記録して起こし直す"},
    #   "処理": ["SpecUnconfirmedは記録せずそのまま起こす", "BrokerErrorは名前を記録して起こす"],
    #   "引数": {"name": "照会の操作名"},
    #   "戻り値": {"result": "業者の応答"},
    #   "エラー": {"BrokerError": "業者の通信の失敗", "SpecUnconfirmed": "仕様が未確認"}
    # }
    def _read(self, name: str):
        try:
            return getattr(self._inner, name)()
        except SpecUnconfirmed:
            raise
        except BrokerError:
            self.failed = name
            raise

    # {
    #   "責務": {"list_orders": "注文の照会を行い、失敗を記録する"},
    #   "戻り値": {"orders": "注文の一覧"}
    # }
    def list_orders(self) -> tuple[Order, ...]:
        return self._read("list_orders")

    # {
    #   "責務": {"list_positions": "建玉の照会を行い、失敗を記録する"},
    #   "戻り値": {"positions": "建玉の一覧"}
    # }
    def list_positions(self) -> tuple[Position, ...]:
        return self._read("list_positions")

    # {
    #   "責務": {"get_balance": "残高の照会を行い、失敗を記録する"},
    #   "戻り値": {"balance": "残高"}
    # }
    def get_balance(self) -> Balance:
        return self._read("get_balance")


# {
#   "責務": {"wire_live": "設定と鍵から実口座の Trader を作り、作れなければ理由を返す"},
#   "処理": [
#     "設定が無効なら、鍵を読まずに live_disabled を返す",
#     "業者の接続を作る。例外は credentials_unreadable、無ければ no_credentials",
#     "build_live_trader で組み立てる。LiveUnavailable の理由をそのまま返す",
#     "照会が1つでも通信で失敗していたら、Trader を捨てて query_failed を返す",
#     "照会が通れば、起動時の照合を1回行う(_reconcile)。不一致と取得失敗は Trader を捨てる",
#     "不一致と取得失敗は、実口座だけの停止として保存する(_keep_stop)",
#     "照合が通っても、保存した停止が残っていれば、緊急停止にして real_stopped を返す"
#   ],
#   "引数": {
#     "settings": "設定と部品", "manager": "mainの口座のモードの管理", "journal": "注文の記録先",
#     "store": "モードの記録", "data": "仮想の成績の元を返す関数"
#   },
#   "戻り値": {"wiring": "作れた Trader と、作れなかった理由"}
# }
def wire_live(
    settings: LiveSettings,
    *,
    manager: ModeManager,
    journal: OrderJournal,
    store: Store,
    data: Callable[[], ModeData],
) -> LiveWiring:
    if not load_live_enabled(settings.path):
        return LiveWiring(None, "live_disabled")
    try:
        inner = settings.inner()
    except Exception:
        _LOG.exception("実口座の鍵を読めません")
        return LiveWiring(None, "credentials_unreadable")
    if inner is None:
        return LiveWiring(None, "no_credentials")
    probe = _ReadProbe(inner)
    try:
        trader = build_live_trader(
            probe,
            journal,
            manager,
            store,
            enabled=lambda: load_live_enabled(settings.path),
            data=data,
            clock=settings.clock,
        )
    except LiveUnavailable as error:
        return LiveWiring(None, error.reason)
    except Exception:
        _LOG.exception("実口座の組み立てに失敗しました")
        return LiveWiring(None, "wiring_failed")
    if probe.failed is not None:
        return LiveWiring(None, "query_failed")
    now_ms = settings.clock()
    wiring = _reconcile(trader, now_ms)
    if wiring.trader is None:
        _keep_stop(store, trader, wiring.reason, now_ms)
        return wiring
    if _stopped(store):
        # 照合が一致しても自動では解除しない。緊急停止は建てだけを止め、利用者の決済は通す
        trader.emergency_stop("real_stopped", "実口座の停止が記録に残っています", now_ms)
        return LiveWiring(trader, "real_stopped")
    return wiring


# {
#   "責務": {"_stopped": "保存した実口座の停止が有効かを返す"},
#   "処理": ["最後の記録を読む。読めなければ、安全側で有効として扱う"],
#   "引数": {"store": "記録の保存先"},
#   "戻り値": {"active": "停止が有効ならTrue"}
# }
def _stopped(store: Store) -> bool:
    try:
        found = latest_live_stop(store)
    except sqlite3.Error, KeyError, TypeError, ValueError:
        _LOG.exception("実口座の停止の記録を読めません")
        return True
    return found is not None and found.active


# {
#   "責務": {"_keep_stop": "照合の不一致・取得失敗を、実口座だけの停止として保存する"},
#   "処理": [
#     "同じ理由の停止が有効なら、何も足さない",
#     "停止を追記する。書けなければログに残す(この起動では Trader を捨てたまま)"
#   ],
#   "引数": {
#     "store": "記録の保存先", "trader": "照合した Trader(詳しい文を持つ)",
#     "reason": "停止の理由の名前", "now_ms": "時刻"
#   },
#   "戻り値": [],
#   "副作用": ["記録に LiveStop を追記する"]
# }
def _keep_stop(store: Store, trader: Trader, reason: str, now_ms: int) -> None:
    try:
        found = latest_live_stop(store)
        if found is not None and found.active and found.code == reason:
            return
    except sqlite3.Error, KeyError, TypeError, ValueError:
        _LOG.exception("実口座の停止の記録を読めません")
    message = trader.emergencies[-1].message if trader.emergencies else "照合で異常が起きました"
    try:
        save(store, [LiveStop(now_ms, True, reason, message)])
    except LedgerWriteError:
        _LOG.exception("実口座の停止を保存できません")


# {
#   "責務": {"_reconcile": "起動時に業者の建玉を1回照合し、不一致か取得失敗なら Trader を捨てる"},
#   "処理": [
#     "Trader.reconcile_positions を1回呼び、業者の建玉を記録(実口座の記録は空)と比べる",
#     "想定外の例外は取得失敗として扱う",
#     "一致なら Trader と理由なしを返す",
#     "取得失敗は reconcile_failed、不一致は reconcile_mismatch を理由にし、Trader は返さない"
#   ],
#   "引数": {"trader": "組み立てた実口座の Trader", "now_ms": "今の時刻(ミリ秒)"},
#   "戻り値": {"wiring": "一致なら Trader。不一致・取得失敗なら Trader なしと理由"},
#   "補足": [
#     "記録の建玉は空。実口座の建玉は記録しておらず、仮想口座の建玉を実口座の照合に入れない",
#     "Trader を返さないので、この口座の注文は送られない。仮想の運転は止めない",
#     "ModeManager には書かない。仮想の同じ口座の止めに波及するため。保存は呼び出し元が行う"
#   ]
# }
def _reconcile(trader: Trader, now_ms: int) -> LiveWiring:
    try:
        problems = trader.reconcile_positions([], now_ms)
    except Exception:
        _LOG.exception("実口座の起動時の照合で想定外の例外が出ました")
        return LiveWiring(None, "reconcile_failed")
    if not problems:
        return LiveWiring(trader, None)
    if "list_failed" in problems:
        return LiveWiring(None, "reconcile_failed")
    return LiveWiring(None, "reconcile_mismatch")


# {
#   "責務": {"gmo_fx_inner": "保存した鍵からGMOコインFXの接続を作る関数を返す"},
#   "処理": [
#     "鍵が揃えば GmoFxBroker を作り、揃わなければNoneを返す",
#     "保存先は呼ばれるまで読まない"
#   ],
#   "引数": {"reader": "資格情報の保存先", "transport": "通信の関数"},
#   "戻り値": {"factory": "接続を作る関数"}
# }
def gmo_fx_inner(reader: CredentialReader, transport: Transport) -> Callable[[], Broker | None]:
    def make() -> Broker | None:
        client = load_client(reader, transport)
        return None if client is None else GmoFxBroker(client)

    return make
