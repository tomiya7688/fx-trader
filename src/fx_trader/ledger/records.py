# {
#   "責務": {
#     "ledger.records": "予測、判定、結果、注文、約定、取引、モードの記録の型と、保存の鍵を定義する"
#   },
#   "補足": [
#     "口座の部品は、この型を作って ledger.journal.save で保存します",
#     "型は作る時に値を検査し、不正な値は保存しません",
#     "記録は変更できません。訂正は、同じ鍵の記録を作って追記します",
#     "金額は円、時刻はUTCのエポックミリ秒、価格と値幅は銘柄の価格の単位です"
#   ]
# }
import math
import re
from dataclasses import MISSING, asdict, dataclass, fields
from typing import Any

# 口座の種類。仮想と実際は、必ず区別する
ACCOUNTS = ("virtual", "real")
# 口座の識別子の既定。実口座へ注文してよいのは、この識別子の口座だけ
ACCOUNT_MAIN = "main"
# 口座の識別子の形。小文字の英数字で始まり、英数字、ハイフン、下線の32文字まで
_ACCOUNT_ID = re.compile(r"[a-z0-9][a-z0-9_-]{0,31}")
# 税の区分が異なる、銘柄の種類
ASSETS = ("fx", "crypto")
SIDES = ("buy", "sell")
# 注文の状態。順に、未送信、送信中、受付済み、約定、拒否、取消済み、不明
ORDER_STATES = ("unsent", "sending", "accepted", "filled", "rejected", "cancelled", "unknown")
# 注文の目的。建てる、逆指値、決済
ORDER_KINDS = ("entry", "stop", "exit")
# モード。評価、実践、緊急停止
MODES = ("evaluation", "practice", "emergency")
# モードを変える対象。全体か、銘柄の名前
SCOPE_ALL = "all"


# {
#   "責務": {"_check": "条件を満たさない時にエラーにする"},
#   "処理": ["条件が偽なら、メッセージ付きでValueErrorにする"],
#   "引数": {"ok": "条件", "message": "エラーの文"},
#   "戻り値": [],
#   "エラー": {"ValueError": "条件を満たさない"}
# }
def _check(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


# {
#   "責務": {"valid_account_id": "口座の識別子の形を満たすかを返す"},
#   "処理": ["小文字の英数字で始まり、英数字、ハイフン、下線だけの32文字までかを調べる"],
#   "引数": {"value": "識別子"},
#   "戻り値": {"ok": "満たせばTrue"}
# }
def valid_account_id(value: object) -> bool:
    return isinstance(value, str) and _ACCOUNT_ID.fullmatch(value) is not None


# {
#   "責務": {"_check_account_id": "口座の識別子の形を検査する"},
#   "引数": {"value": "識別子"},
#   "戻り値": [],
#   "エラー": {"ValueError": "形が不正"}
# }
def _check_account_id(value: object) -> None:
    _check(valid_account_id(value), f"口座の識別子が不正です: {value!r}")


# {
#   "責務": {"_finite": "有限の数かを返す"},
#   "処理": ["数で、nanと無限大でないかを調べる"],
#   "引数": {"value": "調べる値"},
#   "戻り値": {"ok": "有限の数ならTrue"}
# }
def _finite(value: Any) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value)


# {
#   "責務": {"prediction_key": "予測を表す鍵を作る"},
#   "処理": [
#     "時刻、銘柄、時間幅、モデルの版をつなげる",
#     "main以外の口座は、識別子を後ろに付ける(口座ごとの予測が別の鍵になる)"
#   ],
#   "引数": {
#     "ts_ms": "予測の時刻", "symbol": "銘柄", "horizon_min": "時間幅(分)", "version": "版",
#     "account_id": "口座の識別子"
#   },
#   "戻り値": {"key": "鍵"}
# }
def prediction_key(
    ts_ms: int, symbol: str, horizon_min: int, version: str, account_id: str = ACCOUNT_MAIN
) -> str:
    base = f"{ts_ms}|{symbol}|{horizon_min}|{version}"
    return base if account_id == ACCOUNT_MAIN else f"{base}|{account_id}"


# {
#   "責務": {"Prediction": "予測を1件表す。取引したかに関係なく記録する"},
#   "フィールド": {
#     "ts_ms": "予測の時刻", "symbol": "銘柄", "horizon_min": "時間幅(分)", "version": "モデルの版",
#     "direction": "方向。1は上がる、-1は下がる、0はどちらとも言えない",
#     "prob_up": "上がる見込み(0から1)。方向の自信は、これと1から引いた値の大きいほう",
#     "expected_change": "予想値幅(中央値、符号付き)",
#     "range_low": "値幅の範囲の下側", "range_high": "値幅の範囲の上側",
#     "size_confidence": "値幅の自信。なければNone",
#     "mid": "予測の時点の中値", "spread": "予測の時点のスプレッド",
#     "account_id": "予測を記録した口座の識別子。既定はmain"
#   }
# }
@dataclass(frozen=True)
class Prediction:
    ts_ms: int
    symbol: str
    horizon_min: int
    version: str
    direction: int
    prob_up: float
    expected_change: float
    range_low: float
    range_high: float
    size_confidence: float | None
    mid: float
    spread: float
    account_id: str = ACCOUNT_MAIN

    # {
    #   "責務": {"__post_init__": "予測の値を検査する"},
    #   "処理": ["銘柄と版、方向、確率、範囲、価格、口座の識別子を調べる"],
    #   "引数": {},
    #   "戻り値": [],
    #   "エラー": {"ValueError": "値が不正"}
    # }
    def __post_init__(self) -> None:
        _check(bool(self.symbol) and bool(self.version), "銘柄と版が必要です")
        _check(self.horizon_min > 0, "時間幅は正の値です")
        _check(self.direction in (1, -1, 0), "方向は1、-1、0です")
        _check(_finite(self.prob_up) and 0 <= self.prob_up <= 1, "上がる見込みは0から1です")
        _check(_finite(self.expected_change), "予想値幅が不正です")
        _check(
            _finite(self.range_low)
            and _finite(self.range_high)
            and self.range_low <= self.range_high,
            "値幅の範囲が不正です",
        )
        _check(
            self.size_confidence is None
            or (_finite(self.size_confidence) and 0 <= self.size_confidence <= 1),
            "値幅の自信は0から1です",
        )
        _check(_finite(self.mid) and self.mid > 0, "中値は正の値です")
        _check(_finite(self.spread) and self.spread >= 0, "スプレッドは0以上です")
        _check_account_id(self.account_id)

    # {
    #   "責務": {"key": "予測を表す鍵を返す"},
    #   "処理": ["時刻、銘柄、時間幅、版、口座の識別子から鍵を作る"],
    #   "引数": {},
    #   "戻り値": {"key": "鍵"}
    # }
    @property
    def key(self) -> str:
        return prediction_key(
            self.ts_ms, self.symbol, self.horizon_min, self.version, self.account_id
        )


# {
#   "責務": {"Decision": "予測に対する、取引するかの判定を表す"},
#   "フィールド": {
#     "prediction_key": "予測の鍵", "account": "判定した口座", "ts_ms": "判定の時刻",
#     "entered": "取引を建てたか", "reason": "理由",
#     "account_id": "判定した口座の識別子。既定はmain"
#   }
# }
@dataclass(frozen=True)
class Decision:
    prediction_key: str
    account: str
    ts_ms: int
    entered: bool
    reason: str
    account_id: str = ACCOUNT_MAIN

    # {
    #   "責務": {"__post_init__": "判定の値を検査する"},
    #   "処理": ["鍵、口座、理由を調べる"],
    #   "引数": {},
    #   "戻り値": [],
    #   "エラー": {"ValueError": "値が不正"}
    # }
    def __post_init__(self) -> None:
        _check(bool(self.prediction_key) and bool(self.reason), "予測の鍵と理由が必要です")
        _check(self.account in ACCOUNTS, "口座は仮想か実際です")
        _check_account_id(self.account_id)


# {
#   "責務": {"Outcome": "予測の結果を表す"},
#   "フィールド": {
#     "prediction_key": "予測の鍵", "resolved_ms": "結果が分かった時刻",
#     "mid_end": "時間幅が経過した時点の中値", "change": "実際の変化(終わりの中値-予測の中値)",
#     "direction": "実際の向き。大きさがスプレッド以下なら0(変化なし)"
#   }
# }
@dataclass(frozen=True)
class Outcome:
    prediction_key: str
    resolved_ms: int
    mid_end: float
    change: float
    direction: int

    # {
    #   "責務": {"__post_init__": "結果の値を検査する"},
    #   "処理": ["鍵、向き、価格を調べる"],
    #   "引数": {},
    #   "戻り値": [],
    #   "エラー": {"ValueError": "値が不正"}
    # }
    def __post_init__(self) -> None:
        _check(bool(self.prediction_key), "予測の鍵が必要です")
        _check(self.direction in (1, -1, 0), "向きは1、-1、0です")
        _check(_finite(self.mid_end) and _finite(self.change), "価格が不正です")


# {
#   "責務": {"judge_outcome": "予測の時点と時間幅が経過した時点の中値から、結果を作る"},
#   "処理": ["変化を求める", "大きさがスプレッド以下なら変化なし、他は符号を向きにする"],
#   "引数": {"made": "予測", "mid_end": "経過した時点の中値", "resolved_ms": "その時刻"},
#   "戻り値": {"outcome": "結果"}
# }
def judge_outcome(made: Prediction, mid_end: float, resolved_ms: int) -> Outcome:
    change = mid_end - made.mid
    if abs(change) <= made.spread:
        direction = 0
    else:
        direction = 1 if change > 0 else -1
    return Outcome(made.key, resolved_ms, mid_end, change, direction)


# {
#   "責務": {"Order": "注文の状態を1つ表す。状態が変わるたびに追記する"},
#   "フィールド": {
#     "order_id": "ソフト側の注文番号", "account": "口座", "symbol": "銘柄", "asset": "銘柄の種類",
#     "side": "売買", "qty": "数量", "leverage": "レバレッジ", "kind": "目的", "state": "状態",
#     "ts_ms": "状態になった時刻", "price": "指定した価格。成行ならNone",
#     "prediction_key": "元の予測の鍵。なければNone",
#     "account_id": "口座の識別子。既定はmain"
#   }
# }
@dataclass(frozen=True)
class Order:
    order_id: str
    account: str
    symbol: str
    asset: str
    side: str
    qty: float
    leverage: float
    kind: str
    state: str
    ts_ms: int
    price: float | None
    prediction_key: str | None
    account_id: str = ACCOUNT_MAIN

    # {
    #   "責務": {"__post_init__": "注文の値を検査する"},
    #   "処理": ["番号、口座、種類、売買、数量、状態を調べる"],
    #   "引数": {},
    #   "戻り値": [],
    #   "エラー": {"ValueError": "値が不正"}
    # }
    def __post_init__(self) -> None:
        _check(bool(self.order_id) and bool(self.symbol), "注文番号と銘柄が必要です")
        _check(self.account in ACCOUNTS, "口座は仮想か実際です")
        _check(self.asset in ASSETS, "銘柄の種類はfxかcryptoです")
        _check(self.side in SIDES, "売買はbuyかsellです")
        _check(_finite(self.qty) and self.qty > 0, "数量は正の値です")
        _check(_finite(self.leverage) and self.leverage > 0, "レバレッジは正の値です")
        _check(self.kind in ORDER_KINDS, "注文の目的が不正です")
        _check(self.state in ORDER_STATES, "注文の状態が不正です")
        _check(self.price is None or (_finite(self.price) and self.price > 0), "価格が不正です")
        _check_account_id(self.account_id)


# {
#   "責務": {"Fill": "約定を1件表す"},
#   "フィールド": {
#     "fill_id": "ソフト側の約定番号", "order_id": "注文番号", "account": "口座", "symbol": "銘柄",
#     "side": "売買", "qty": "約定した数量", "price": "約定価格", "fee": "手数料(円)",
#     "ts_ms": "約定の時刻", "broker_fill_id": "業者の約定番号。仮想口座はNone",
#     "account_id": "口座の識別子。既定はmain"
#   }
# }
@dataclass(frozen=True)
class Fill:
    fill_id: str
    order_id: str
    account: str
    symbol: str
    side: str
    qty: float
    price: float
    fee: float
    ts_ms: int
    broker_fill_id: str | None
    account_id: str = ACCOUNT_MAIN

    # {
    #   "責務": {"__post_init__": "約定の値を検査する"},
    #   "処理": ["番号、口座、売買、数量、価格、手数料を調べる"],
    #   "引数": {},
    #   "戻り値": [],
    #   "エラー": {"ValueError": "値が不正"}
    # }
    def __post_init__(self) -> None:
        _check(
            bool(self.fill_id) and bool(self.order_id) and bool(self.symbol), "番号と銘柄が必要です"
        )
        _check(self.account in ACCOUNTS, "口座は仮想か実際です")
        _check(self.side in SIDES, "売買はbuyかsellです")
        _check(_finite(self.qty) and self.qty > 0, "数量は正の値です")
        _check(_finite(self.price) and self.price > 0, "価格は正の値です")
        _check(_finite(self.fee), "手数料が不正です")
        _check_account_id(self.account_id)


# {
#   "責務": {"Trade": "建てて決済した取引を1件表す。損益の分析の元になる"},
#   "フィールド": {
#     "trade_id": "取引の番号", "account": "口座", "asset": "銘柄の種類", "symbol": "銘柄",
#     "side": "売買", "qty": "数量", "leverage": "レバレッジ", "entry_ms": "建てた時刻",
#     "exit_ms": "決済した時刻", "entry_price": "建値", "exit_price": "決済の価格",
#     "cost": "費用の合計(円。手数料とスプレッドとすべり)",
#     "pnl": "費用を引いた後の損益(円)", "exit_reason": "決済の理由",
#     "prediction_key": "元の予測の鍵。なければNone",
#     "expected_pnl": "建てた時に予想した利益(円)。なければNone",
#     "account_id": "口座の識別子。既定はmain"
#   }
# }
@dataclass(frozen=True)
class Trade:
    trade_id: str
    account: str
    asset: str
    symbol: str
    side: str
    qty: float
    leverage: float
    entry_ms: int
    exit_ms: int
    entry_price: float
    exit_price: float
    cost: float
    pnl: float
    exit_reason: str
    prediction_key: str | None
    expected_pnl: float | None
    account_id: str = ACCOUNT_MAIN

    # {
    #   "責務": {"__post_init__": "取引の値を検査する"},
    #   "処理": ["番号、口座、種類、売買、数量、時刻、価格、損益を調べる"],
    #   "引数": {},
    #   "戻り値": [],
    #   "エラー": {"ValueError": "値が不正"}
    # }
    def __post_init__(self) -> None:
        _check(bool(self.trade_id) and bool(self.symbol), "取引の番号と銘柄が必要です")
        _check(self.account in ACCOUNTS, "口座は仮想か実際です")
        _check(self.asset in ASSETS, "銘柄の種類はfxかcryptoです")
        _check(self.side in SIDES, "売買はbuyかsellです")
        _check(_finite(self.qty) and self.qty > 0, "数量は正の値です")
        _check(_finite(self.leverage) and self.leverage > 0, "レバレッジは正の値です")
        _check(self.exit_ms >= self.entry_ms, "決済は建てた後です")
        _check(
            _finite(self.entry_price) and _finite(self.exit_price) and self.entry_price > 0,
            "価格が不正です",
        )
        _check(_finite(self.cost) and _finite(self.pnl), "費用と損益が不正です")
        _check(bool(self.exit_reason), "決済の理由が必要です")
        _check(self.expected_pnl is None or _finite(self.expected_pnl), "予想の利益が不正です")
        _check_account_id(self.account_id)


# {
#   "責務": {"ModeChange": "モードの変更を1件表す"},
#   "フィールド": {
#     "ts_ms": "変更の時刻", "scope": "対象。allは全体、他は銘柄", "mode": "変更後のモード",
#     "reason": "理由", "account_id": "モードを持つ口座の識別子。既定はmain"
#   }
# }
@dataclass(frozen=True)
class ModeChange:
    ts_ms: int
    scope: str
    mode: str
    reason: str
    account_id: str = ACCOUNT_MAIN

    # {
    #   "責務": {"__post_init__": "モード変更の値を検査する"},
    #   "処理": ["対象、モード、理由を調べる"],
    #   "引数": {},
    #   "戻り値": [],
    #   "エラー": {"ValueError": "値が不正"}
    # }
    def __post_init__(self) -> None:
        _check(bool(self.scope), "対象が必要です")
        _check(self.mode in MODES, "モードが不正です")
        _check(bool(self.reason), "理由が必要です")
        _check_account_id(self.account_id)


# {
#   "責務": {"LiveStop": "実口座だけの停止と、その解除を1件表す"},
#   "フィールド": {
#     "ts_ms": "時刻", "active": "停止ならTrue、解除ならFalse",
#     "code": "理由の名前", "message": "利用者に見せる文"
#   },
#   "補足": ["仮想口座のモード(ModeChange)とは別の記録です。仮想の運転には影響しません"]
# }
@dataclass(frozen=True)
class LiveStop:
    ts_ms: int
    active: bool
    code: str
    message: str

    # {
    #   "責務": {"__post_init__": "停止の記録の値を検査する"},
    #   "処理": ["停止の区別と理由を調べる"],
    #   "引数": {},
    #   "戻り値": [],
    #   "エラー": {"ValueError": "値が不正"}
    # }
    def __post_init__(self) -> None:
        _check(isinstance(self.active, bool), "停止の区別が不正です")
        _check(bool(self.code), "理由が必要です")


# 記録の種類の名前と型
KINDS: dict[str, type] = {
    "prediction": Prediction,
    "decision": Decision,
    "outcome": Outcome,
    "order": Order,
    "fill": Fill,
    "trade": Trade,
    "mode": ModeChange,
    "live_stop": LiveStop,
}


# {
#   "責務": {"kind_of": "記録の種類の名前を返す"},
#   "処理": ["型から種類を探す"],
#   "引数": {"record": "記録"},
#   "戻り値": {"kind": "種類の名前"},
#   "エラー": {"TypeError": "記録の型でない"}
# }
def kind_of(record: object) -> str:
    for kind, cls in KINDS.items():
        if type(record) is cls:
            return kind
    raise TypeError(f"記録の型ではありません: {type(record).__name__}")


# {
#   "責務": {"_scoped": "main以外の口座の番号に、識別子を前に付ける"},
#   "引数": {"account_id": "口座の識別子", "ident": "番号"},
#   "戻り値": {"key": "鍵。mainは番号のまま"}
# }
def _scoped(account_id: str, ident: str) -> str:
    return ident if account_id == ACCOUNT_MAIN else f"{account_id}:{ident}"


# {
#   "責務": {"key_of": "同じ記録を表す鍵を返す。同じ鍵の記録は、後の行が前の行を訂正する"},
#   "処理": [
#     "予測と判定、結果、約定、取引は、中身から鍵を作る",
#     "約定と取引は、main以外の口座なら識別子を前に付ける(口座ごとの連番が重ならないように)",
#     "注文の状態の履歴とモードの変更は、訂正を持たない。注文は番号、モードは空の鍵にする",
#     "実口座の停止は空の鍵にする。最後の行が今の状態になる"
#   ],
#   "引数": {"record": "記録"},
#   "戻り値": {"key": "鍵"}
# }
def key_of(record: object) -> str:
    match record:
        case Prediction():
            return record.key
        case Decision():
            return f"{record.prediction_key}|{record.account}"
        case Outcome():
            return record.prediction_key
        case Order():
            return record.order_id
        case Fill():
            return _scoped(record.account_id, record.fill_id)
        case Trade():
            return _scoped(record.account_id, record.trade_id)
        case ModeChange() | LiveStop():
            return ""
    raise TypeError(f"記録の型ではありません: {type(record).__name__}")


# {
#   "責務": {"to_dict": "記録をJSONにできる辞書にする"},
#   "処理": ["項目を辞書にする"],
#   "引数": {"record": "記録"},
#   "戻り値": {"body": "辞書"}
# }
def to_dict(record: object) -> dict[str, Any]:
    return asdict(record)  # type: ignore[call-overload]


# {
#   "責務": {"from_dict": "辞書から記録を作る"},
#   "処理": [
#     "型の項目だけを取り出して作る",
#     "既定値のある項目(口座の識別子)が辞書になければ、既定値にする。識別子のない古い行はmainになる"
#   ],
#   "引数": {"cls": "記録の型", "body": "辞書"},
#   "戻り値": {"record": "記録"},
#   "エラー": {"ValueError": "値が不正", "KeyError": "既定値のない項目がない"}
# }
def from_dict[T](cls: type[T], body: dict[str, Any]) -> T:
    values = {
        field.name: body[field.name]
        if field.default is MISSING
        else body.get(field.name, field.default)
        for field in fields(cls)  # type: ignore[arg-type]
    }
    return cls(**values)
