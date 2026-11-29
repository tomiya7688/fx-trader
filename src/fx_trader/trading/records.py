# {
#   "責務": {"records": "注文、約定、建玉、残高、通知の共通の型を定義する"},
#   "補足": [
#     "業者接続(broker)、仮想口座(virtual)、取引の窓口(trader)が同じ型を使います",
#     "運用モード、記録と分析、状態の画面は、この型だけで口座の状態を読み書きします",
#     "方向は買いが1、売りが-1です。金額は円、価格は銘柄の通貨、数量は銘柄の単位です",
#     "時刻はUTCのエポックミリ秒です"
#   ]
# }
from dataclasses import dataclass
from enum import StrEnum


# {
#   "責務": {"OrderState": "注文の状態を表す"},
#   "フィールド": {
#     "UNSENT": "未送信。送る前に記録した状態", "SENDING": "送信中",
#     "ACCEPTED": "受付済み。業者が受け付けて、まだ約定も取消もしていない",
#     "FILLED": "約定", "REJECTED": "拒否", "CANCELED": "取消済み",
#     "UNKNOWN": "不明。応答がなく、業者の一覧で確定できていない"
#   }
# }
class OrderState(StrEnum):
    UNSENT = "unsent"
    SENDING = "sending"
    ACCEPTED = "accepted"
    FILLED = "filled"
    REJECTED = "rejected"
    CANCELED = "canceled"
    UNKNOWN = "unknown"


# 結果が確定していない状態。同じ目的の注文を送り直さない間、この状態として数える
UNSETTLED_STATES = (
    OrderState.UNSENT,
    OrderState.SENDING,
    OrderState.ACCEPTED,
    OrderState.UNKNOWN,
)
# 注文の目的。entryは建て、stopは逆指値、closeは決済
PURPOSES = ("entry", "stop", "close")
# 注文の種類。marketは成行、stopは逆指値
KINDS = ("market", "stop")


# {
#   "責務": {"OrderRequest": "建ての成行の注文の依頼を保持する"},
#   "フィールド": {
#     "client_id": "ソフト側の注文の番号。同じ番号の依頼は二重に注文しない",
#     "symbol": "銘柄", "side": "買いが1、売りが-1", "units": "数量(正)",
#     "leverage": "レバレッジ(正)。取引額÷証拠金",
#     "ts_ms": "判断の時刻。仮想口座は、これより後に届いた価格で約定する"
#   }
# }
@dataclass(frozen=True)
class OrderRequest:
    client_id: str
    symbol: str
    side: int
    units: float
    leverage: float
    ts_ms: int


# {
#   "責務": {"StopRequest": "建玉に対する逆指値の依頼を保持する"},
#   "フィールド": {
#     "client_id": "ソフト側の注文の番号", "position_id": "守る建玉の番号",
#     "stop_price": "逆指値の価格(銘柄の通貨)", "ts_ms": "依頼の時刻"
#   }
# }
@dataclass(frozen=True)
class StopRequest:
    client_id: str
    position_id: str
    stop_price: float
    ts_ms: int


# {
#   "責務": {"CloseRequest": "建玉を指定した成行の決済の依頼を保持する"},
#   "フィールド": {
#     "client_id": "ソフト側の注文の番号", "position_id": "決済する建玉の番号",
#     "units": "決済する数量。Noneは建玉の全部", "ts_ms": "依頼の時刻",
#     "reason": "決済の理由。stop_rule、horizon、close_all、user、unprotectedなど"
#   }
# }
@dataclass(frozen=True)
class CloseRequest:
    client_id: str
    position_id: str
    units: float | None
    ts_ms: int
    reason: str


# {
#   "責務": {"Order": "注文1件の状態を保持する"},
#   "フィールド": {
#     "client_id": "ソフト側の注文の番号", "symbol": "銘柄", "side": "注文の向き。買いが1",
#     "units": "数量", "purpose": "PURPOSESのどれか", "kind": "KINDSのどれか",
#     "state": "注文の状態", "created_ms": "作った時刻", "updated_ms": "状態を変えた時刻",
#     "leverage": "建ての注文のレバレッジ。他は1",
#     "stop_price": "逆指値の価格。成行はNone",
#     "position_id": "逆指値と決済の対象の建玉。建ては、約定した後の建玉",
#     "broker_order_id": "業者の注文の番号。分からなければNone",
#     "filled_units": "約定した数量", "fill_price": "約定の価格。約定前はNone",
#     "reason": "拒否や取消や決済の理由", "virtual": "仮想口座の注文ならTrue"
#   }
# }
@dataclass(frozen=True)
class Order:
    client_id: str
    symbol: str
    side: int
    units: float
    purpose: str
    kind: str
    state: OrderState
    created_ms: int
    updated_ms: int
    leverage: float = 1.0
    stop_price: float | None = None
    position_id: str | None = None
    broker_order_id: str | None = None
    filled_units: float = 0.0
    fill_price: float | None = None
    reason: str = ""
    virtual: bool = False


# {
#   "責務": {"Fill": "約定1件を保持する"},
#   "フィールド": {
#     "fill_id": "約定の番号", "client_id": "注文の番号", "symbol": "銘柄",
#     "side": "約定の向き。決済は建玉と反対", "units": "数量", "price": "費用を含む約定の価格",
#     "fee": "手数料(円)", "ts_ms": "約定の時刻", "position_id": "建玉の番号",
#     "purpose": "entry、stop、close", "reason": "決済の理由。建ては空",
#     "pnl": "決済で確定した損益(円、手数料を引く前)。建てはNone",
#     "virtual": "仮想口座の約定ならTrue"
#   }
# }
@dataclass(frozen=True)
class Fill:
    fill_id: str
    client_id: str
    symbol: str
    side: int
    units: float
    price: float
    fee: float
    ts_ms: int
    position_id: str
    purpose: str
    reason: str = ""
    pnl: float | None = None
    virtual: bool = False


# {
#   "責務": {"Position": "建玉1件を保持する"},
#   "フィールド": {
#     "position_id": "建玉の番号", "symbol": "銘柄", "side": "買いが1、売りが-1",
#     "units": "残りの数量", "entry_price": "費用を含む建値", "entry_ms": "建てた時刻",
#     "leverage": "レバレッジ", "margin": "使っている証拠金(円)",
#     "virtual": "仮想口座の建玉ならTrue"
#   }
# }
@dataclass(frozen=True)
class Position:
    position_id: str
    symbol: str
    side: int
    units: float
    entry_price: float
    entry_ms: int
    leverage: float
    margin: float
    virtual: bool = False


# {
#   "責務": {"Balance": "口座の残高を保持する(円)"},
#   "フィールド": {
#     "cash": "確定した残高。手数料を引いた後", "equity": "確定した残高に含み損益を足した額",
#     "margin_used": "建玉に使っている証拠金", "available": "新しく使える額(equity−margin_used)",
#     "ts_ms": "計算した時刻"
#   }
# }
@dataclass(frozen=True)
class Balance:
    cash: float
    equity: float
    margin_used: float
    available: float
    ts_ms: int


# {
#   "責務": {"ClosedTrade": "建ててから決済までを終えた取引1件を、記録の形で保持する"},
#   "フィールド": {
#     "position_id": "建玉の番号", "symbol": "銘柄", "side": "買いが1、売りが-1",
#     "units": "決済した数量", "leverage": "レバレッジ", "entry_ms": "建てた時刻",
#     "exit_ms": "決済した時刻", "entry_price": "費用を含む建値",
#     "exit_price": "費用を含む決済の価格",
#     "fees": "両方の約定の手数料(円)", "pnl": "手数料を引いた損益(円)",
#     "reason": "決済の理由。stop、horizon、close_all、stop_rule、userなど",
#     "virtual": "仮想口座の取引ならTrue"
#   }
# }
@dataclass(frozen=True)
class ClosedTrade:
    position_id: str
    symbol: str
    side: int
    units: float
    leverage: float
    entry_ms: int
    exit_ms: int
    entry_price: float
    exit_price: float
    fees: float
    pnl: float
    reason: str
    virtual: bool = False


# {
#   "責務": {"Alert": "利用者への通知1件を保持する"},
#   "フィールド": {
#     "ts_ms": "時刻", "level": "warningかcritical", "code": "原因の名前",
#     "message": "利用者に見せる文", "symbol": "銘柄。なければNone",
#     "position_id": "建玉の番号。なければNone"
#   }
# }
@dataclass(frozen=True)
class Alert:
    ts_ms: int
    level: str
    code: str
    message: str
    symbol: str | None = None
    position_id: str | None = None
