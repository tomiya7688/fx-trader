# {
#   "責務": {"broker": "業者接続の呼び出し口(Broker)と、実注文を無効にする門(GuardedBroker)"},
#   "補足": [
#     "仮想口座(virtual)とGMOコインFX、bitFlyerの接続は、同じ呼び出し口を実装します",
#     "応答がない場合と通信の失敗は、BrokerErrorを起こします。注文の結果は不明として扱われます",
#     "業者が注文を拒否した場合は、例外にせず、状態が拒否のOrderを返します",
#     "実際の業者の接続は、この段階では作りません。実際の注文は初期状態で無効です"
#   ]
# }
from collections.abc import Collection
from dataclasses import dataclass, replace
from typing import Protocol

from fx_trader.trading.records import (
    Balance,
    CloseRequest,
    Fill,
    Order,
    OrderRequest,
    OrderState,
    Position,
    StopRequest,
)


# {
#   "責務": {"BrokerError": "業者へ送った結果が分からない失敗を表す"},
#   "補足": ["送った注文が業者に届いたかは分かりません。呼び出し側は注文を不明にして、照合します"]
# }
class BrokerError(Exception):
    pass


# {
#   "責務": {"OrderNotFound": "業者が、その番号の注文を持っていないと答えたことを表す"},
#   "補足": ["応答があるため、注文が存在しないと確定できます。取消では、取消済みと同じ扱いです"]
# }
class OrderNotFound(BrokerError):
    pass


# {
#   "責務": {"BrokerTimeout": "業者の応答がないことを表す"}
# }
class BrokerTimeout(BrokerError):
    pass


# {
#   "責務": {"Broker": "仮想口座と実際の業者の接続が共通に持つ呼び出し口"},
#   "フィールド": {
#     "name": "業者の名前(gmo_fx、gmo_crypto、bitflyer、仮想口座は設定の名前)",
#     "virtual": "仮想口座ならTrue。実際のお金を使う接続はFalse"
#   },
#   "補足": [
#     "送信は、place_order(建て)、place_stop(逆指値)、close_position(決済)、cancel_order(取消)です",
#     "同じclient_idで送り直しても、二重に注文しません(番号を受け付けない業者は接続で補います)",
#     "建ての注文が約定したら、応答のOrderのposition_idに建玉の番号を入れます",
#     "list_ordersは終わった注文も含みます。list_fillsは約定の履歴、list_positionsは今の建玉です",
#     "一覧は、送った直後は反映が遅れる場合があります。一覧にないことだけで、未送信とは判断しません"
#   ]
# }
class Broker(Protocol):
    name: str
    virtual: bool

    # {
    #   "責務": {"place_order": "建ての成行の注文を送る"},
    #   "引数": {"request": "注文の依頼"},
    #   "戻り値": {"order": "受付済みか拒否の状態の注文"},
    #   "エラー": {"BrokerError": "応答がないか、通信に失敗した。注文の結果は不明"}
    # }
    def place_order(self, request: OrderRequest) -> Order: ...

    # {
    #   "責務": {"place_stop": "建玉を守る逆指値の注文を送る"},
    #   "引数": {"request": "逆指値の依頼"},
    #   "戻り値": {"order": "受付済みか拒否の状態の注文"},
    #   "エラー": {"BrokerError": "応答がないか、通信に失敗した"}
    # }
    def place_stop(self, request: StopRequest) -> Order: ...

    # {
    #   "責務": {"close_position": "建玉を指定した成行の決済の注文を送る"},
    #   "引数": {"request": "決済の依頼"},
    #   "戻り値": {"order": "受付済みか拒否の状態の注文"},
    #   "エラー": {"BrokerError": "応答がないか、通信に失敗した"}
    # }
    def close_position(self, request: CloseRequest) -> Order: ...

    # {
    #   "責務": {"cancel_order": "注文を取り消す"},
    #   "引数": {"client_id": "注文の番号", "ts_ms": "依頼の時刻"},
    #   "戻り値": {"order": "取り消した後の注文。取り消せなかった場合は今の状態(約定など)"},
    #   "エラー": {"BrokerError": "応答がないか、通信に失敗したか、注文を知らない"}
    # }
    def cancel_order(self, client_id: str, ts_ms: int) -> Order: ...

    # {
    #   "責務": {"list_orders": "注文の一覧を返す"},
    #   "戻り値": {"orders": "終わった注文を含む一覧"},
    #   "エラー": {"BrokerError": "取得に失敗した"}
    # }
    def list_orders(self) -> tuple[Order, ...]: ...

    # {
    #   "責務": {"list_fills": "約定の一覧を返す"},
    #   "戻り値": {"fills": "約定の履歴"},
    #   "エラー": {"BrokerError": "取得に失敗した"}
    # }
    def list_fills(self) -> tuple[Fill, ...]: ...

    # {
    #   "責務": {"list_positions": "建玉の一覧を返す"},
    #   "戻り値": {"positions": "今の建玉"},
    #   "エラー": {"BrokerError": "取得に失敗した"}
    # }
    def list_positions(self) -> tuple[Position, ...]: ...

    # {
    #   "責務": {"get_balance": "残高を返す"},
    #   "戻り値": {"balance": "残高(円)"},
    #   "エラー": {"BrokerError": "取得に失敗した。呼び出し側は新規注文を出さない"}
    # }
    def get_balance(self) -> Balance: ...


# {
#   "責務": {"LiveGate": "実際の注文を許す条件を保持する。初期状態はすべて無効"},
#   "フィールド": {
#     "enabled": "設定で実際の注文を有効にしたか。初期値はFalse",
#     "approved_symbols": "利用者が承認した銘柄。初期値は空"
#   },
#   "補足": ["両方の条件が必要です。運用モードの昇格の承認は、この集合を更新して反映します"]
# }
@dataclass(frozen=True)
class LiveGate:
    enabled: bool = False
    approved_symbols: frozenset[str] = frozenset()

    # {
    #   "責務": {"reason": "建ての注文を止める理由を返す"},
    #   "処理": ["無効なら設定の無効、銘柄が承認されていなければ未承認を返す"],
    #   "引数": {"symbol": "銘柄"},
    #   "戻り値": {"reason": "止める理由。送ってよければNone"}
    # }
    def reason(self, symbol: str) -> str | None:
        if not self.enabled:
            return "live_disabled"
        if symbol not in self.approved_symbols:
            return "not_approved"
        return None

    # {
    #   "責務": {"with_approved": "承認した銘柄を置き換えた門を返す"},
    #   "引数": {"symbols": "承認した銘柄"},
    #   "戻り値": {"gate": "新しい門"}
    # }
    def with_approved(self, symbols: Collection[str]) -> LiveGate:
        return replace(self, approved_symbols=frozenset(symbols))


# {
#   "責務": {"Gate": "建ての注文を止める理由を返す門の呼び出し口"}
# }
class Gate(Protocol):
    # {
    #   "責務": {"reason": "建ての注文を止める理由を返す"},
    #   "引数": {"symbol": "銘柄"},
    #   "戻り値": {"reason": "止める理由。送ってよければNone"}
    # }
    def reason(self, symbol: str) -> str | None: ...


# {
#   "責務": {"GuardedBroker": "実際の業者の接続を包み、無効な間は建ての注文を送らない"},
#   "処理": [
#     "建ての注文は、門が許す銘柄だけ業者へ送る。許さない場合は、業者を呼ばずに拒否のOrderを返す",
#     "逆指値、決済、取消、一覧、残高は、いつでも業者へ渡す。建玉を守る操作を止めないため"
#   ],
#   "フィールド": {"inner": "包む業者の接続", "gate": "実際の注文を許す条件(差し替え可)"},
#   "補足": ["仮想口座には使いません。実際の業者の接続は、必ずこれで包んで使います"]
# }
class GuardedBroker:
    # {
    #   "責務": {"__init__": "業者の接続と門を持つ"},
    #   "処理": ["接続と門を残す。門の指定がなければ、すべて無効の門にする"],
    #   "引数": {"inner": "業者の接続", "gate": "門"},
    #   "戻り値": []
    # }
    def __init__(self, inner: Broker, gate: Gate | None = None) -> None:
        self.inner = inner
        self.gate = gate if gate is not None else LiveGate()
        self.name = inner.name
        self.virtual = inner.virtual

    # {
    #   "責務": {"place_order": "門が許す銘柄だけ、建ての注文を業者へ送る"},
    #   "処理": ["門の理由があれば、業者を呼ばずに拒否のOrderを返す", "なければ業者へ送る"],
    #   "引数": {"request": "注文の依頼"},
    #   "戻り値": {"order": "業者の応答か、拒否のOrder"},
    #   "エラー": {"BrokerError": "業者の通信の失敗"}
    # }
    def place_order(self, request: OrderRequest) -> Order:
        reason = self.gate.reason(request.symbol)
        if reason is not None:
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
                reason=reason,
                virtual=self.virtual,
            )
        return self.inner.place_order(request)

    # {
    #   "責務": {"place_stop": "逆指値を業者へ渡す"},
    #   "引数": {"request": "逆指値の依頼"},
    #   "戻り値": {"order": "業者の応答"}
    # }
    def place_stop(self, request: StopRequest) -> Order:
        return self.inner.place_stop(request)

    # {
    #   "責務": {"close_position": "決済を業者へ渡す"},
    #   "引数": {"request": "決済の依頼"},
    #   "戻り値": {"order": "業者の応答"}
    # }
    def close_position(self, request: CloseRequest) -> Order:
        return self.inner.close_position(request)

    # {
    #   "責務": {"cancel_order": "取消を業者へ渡す"},
    #   "引数": {"client_id": "注文の番号", "ts_ms": "依頼の時刻"},
    #   "戻り値": {"order": "業者の応答"}
    # }
    def cancel_order(self, client_id: str, ts_ms: int) -> Order:
        return self.inner.cancel_order(client_id, ts_ms)

    # {
    #   "責務": {"list_orders": "注文の一覧を業者から受け取る"},
    #   "戻り値": {"orders": "注文の一覧"}
    # }
    def list_orders(self) -> tuple[Order, ...]:
        return self.inner.list_orders()

    # {
    #   "責務": {"list_fills": "約定の一覧を業者から受け取る"},
    #   "戻り値": {"fills": "約定の一覧"}
    # }
    def list_fills(self) -> tuple[Fill, ...]:
        return self.inner.list_fills()

    # {
    #   "責務": {"list_positions": "建玉の一覧を業者から受け取る"},
    #   "戻り値": {"positions": "建玉の一覧"}
    # }
    def list_positions(self) -> tuple[Position, ...]:
        return self.inner.list_positions()

    # {
    #   "責務": {"get_balance": "残高を業者から受け取る"},
    #   "戻り値": {"balance": "残高"}
    # }
    def get_balance(self) -> Balance:
        return self.inner.get_balance()
