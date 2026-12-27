# {
#   "責務": {"status.snapshot": "取引の処理が公開する状態の型と、辞書との変換を定義する"},
#   "補足": [
#     "取引の処理が一定の間隔で作り、StatusStore.publish で保存します。画面は読むだけです",
#     "画面が読む項目は、ここに定義した項目だけです。他の項目は、保存されていても読み捨てます",
#     "APIキーと口座の番号を入れる項目はありません",
#     "方向は買いが1、売りが-1です。金額は円、時刻はUTCのエポックミリ秒です"
#   ]
# }
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any

from fx_trader.trading.records import Balance, Position


# {
#   "責務": {"StatusDataError": "画面が読む保存内容を読めないことを表す。画面は読めないと表示する"}
# }
class StatusDataError(Exception):
    pass


# {
#   "責務": {"PositionView": "画面に表示する建玉1件を保持する"},
#   "フィールド": {
#     "position_id": "建玉の番号", "symbol": "銘柄", "side": "買いが1、売りが-1",
#     "units": "数量", "unrealized_pnl": "含み損益(円)",
#     "stop_price": "損切りの価格。逆指値がなければNone",
#     "planned_exit_ms": "決済の予定の時刻。なければNone",
#     "loss_at_stop": "損切りになった時の損失の見込み(円、0以上)。逆指値がなければNone"
#   }
# }
@dataclass(frozen=True)
class PositionView:
    position_id: str
    symbol: str
    side: int
    units: float
    unrealized_pnl: float
    stop_price: float | None
    planned_exit_ms: int | None
    loss_at_stop: float | None


# {
#   "責務": {"BalanceView": "画面に表示する口座の残高を保持する(円)"},
#   "フィールド": {
#     "cash": "確定した残高", "equity": "含み損益を足した額", "margin_used": "使っている証拠金",
#     "available": "使える証拠金"
#   }
# }
@dataclass(frozen=True)
class BalanceView:
    cash: float
    equity: float
    margin_used: float
    available: float


# {
#   "責務": {"AccountSnapshot": "口座1つの残高と建玉を保持する"},
#   "フィールド": {"balance": "残高。取得できなければNone", "positions": "建玉の一覧"}
# }
@dataclass(frozen=True)
class AccountSnapshot:
    balance: BalanceView | None
    positions: tuple[PositionView, ...] = ()


# {
#   "責務": {"AccountDetail": "仮想口座1つの、識別子、方針、モード、残高、建玉を保持する"},
#   "フィールド": {
#     "account_id": "口座の識別子", "policy": "売買の方針(modelかexternal)",
#     "mode": "口座の全体のモード", "balance": "残高。取得できなければNone",
#     "positions": "建玉の一覧", "evaluation_running": "この口座の評価を動かしているか",
#     "needs_review": "この口座に見直しが必要か"
#   }
# }
@dataclass(frozen=True)
class AccountDetail:
    account_id: str
    policy: str
    mode: str
    balance: BalanceView | None
    positions: tuple[PositionView, ...] = ()
    evaluation_running: bool = True
    needs_review: bool = False


# {
#   "責務": {"ResumeProgress": "再開の基準の達成状況を保持する"},
#   "フィールド": {
#     "days_done": "満たした取引日の数", "days_needed": "必要な取引日の数",
#     "trades_done": "仮想口座の取引の件数", "trades_needed": "必要な件数"
#   }
# }
@dataclass(frozen=True)
class ResumeProgress:
    days_done: int
    days_needed: int
    trades_done: int
    trades_needed: int
    # 満たしていない基準の名前(昇格の判定の名前)。画面で日本語の文にする。古い保存内容では空
    unmet: tuple[str, ...] = ()


# {
#   "責務": {"SymbolSnapshot": "銘柄1つの現在の価格と、再開の基準の達成状況を保持する"},
#   "フィールド": {
#     "symbol": "銘柄", "price": "現在の価格(中値)。まだ受け取っていなければNone",
#     "price_ms": "価格を受け取った時刻", "resume": "再開の基準の達成状況。対象でなければNone"
#   }
# }
@dataclass(frozen=True)
class SymbolSnapshot:
    symbol: str
    price: float | None
    price_ms: int | None
    resume: ResumeProgress | None = None


# {
#   "責務": {"AlertView": "画面に表示する異常1件を保持する"},
#   "フィールド": {
#     "ts_ms": "時刻", "level": "warningかcritical", "code": "原因の名前",
#     "message": "利用者に見せる文", "symbol": "銘柄。なければNone"
#   }
# }
@dataclass(frozen=True)
class AlertView:
    ts_ms: int
    level: str
    code: str
    message: str
    symbol: str | None = None


# {
#   "責務": {"Snapshot": "取引の処理が公開する、画面に表示する状態の全体を保持する"},
#   "フィールド": {
#     "virtual": "仮想口座", "real": "実口座。使っていなければNone",
#     "symbols": "銘柄の一覧", "alerts": "異常の一覧",
#     "last_quote_ms": "価格を受け取った最後の時刻。まだなければNone",
#     "needs_review": "見直しが必要な状態か",
#     "evaluation_running": "仮想口座の評価を動かしているか",
#     "accounts": "仮想口座の一覧(識別子ごと)。古い保存内容は空。virtualは最初の口座(main)と同じ値"
#   }
# }
@dataclass(frozen=True)
class Snapshot:
    virtual: AccountSnapshot
    real: AccountSnapshot | None = None
    symbols: tuple[SymbolSnapshot, ...] = ()
    alerts: tuple[AlertView, ...] = ()
    last_quote_ms: int | None = None
    needs_review: bool = False
    evaluation_running: bool = True
    accounts: tuple[AccountDetail, ...] = ()


# {
#   "責務": {"snapshot_to_dict": "スナップショットをJSONにできる辞書にする"},
#   "処理": ["項目を辞書にする"],
#   "引数": {"snapshot": "スナップショット"},
#   "戻り値": {"body": "辞書"}
# }
def snapshot_to_dict(snapshot: Snapshot) -> dict[str, Any]:
    return asdict(snapshot)


# {
#   "責務": {"snapshot_from_dict": "辞書からスナップショットを作る"},
#   "処理": ["決まった項目だけを取り出し、型を作る。他の項目は読み捨てる"],
#   "引数": {"body": "辞書"},
#   "戻り値": {"snapshot": "スナップショット"},
#   "エラー": {"StatusDataError": "項目が足りない、または型が違う"}
# }
def snapshot_from_dict(body: object) -> Snapshot:
    try:
        if not isinstance(body, Mapping):
            raise TypeError("辞書ではありません")
        real = body.get("real")
        return Snapshot(
            virtual=_account(body["virtual"]),
            real=None if real is None else _account(real),
            symbols=tuple(_symbol(item) for item in body.get("symbols", ())),
            alerts=tuple(_alert(item) for item in body.get("alerts", ())),
            last_quote_ms=_opt(body.get("last_quote_ms"), int),
            needs_review=bool(body.get("needs_review", False)),
            evaluation_running=bool(body.get("evaluation_running", True)),
            accounts=tuple(_detail(item) for item in body.get("accounts", ())),
        )
    except (KeyError, TypeError, ValueError, AttributeError) as error:
        raise StatusDataError("状態の記録を読めません(記録の形式が正しくありません)") from error


# {
#   "責務": {"account_from_trading": "取引の処理の残高と建玉から、口座の表示用の値を作る"},
#   "処理": [
#     "建玉ごとに、現在の価格との差から含み損益を求める",
#     "逆指値の価格との差から、損切りになった時の損失の見込みを求める"
#   ],
#   "引数": {
#     "balance": "残高。なければNone", "positions": "建玉の一覧", "marks": "銘柄ごとの現在の価格",
#     "stops": "建玉の番号ごとの損切りの価格", "exits": "建玉の番号ごとの決済の予定の時刻"
#   },
#   "戻り値": {"account": "口座の表示用の値"},
#   "補足": ["価格の通貨が円の銘柄を前提にします。円以外の銘柄は、呼ぶ側が円にそろえた価格を渡す"]
# }
def account_from_trading(
    balance: Balance | None,
    positions: Sequence[Position],
    marks: Mapping[str, float],
    stops: Mapping[str, float],
    exits: Mapping[str, int],
) -> AccountSnapshot:
    views = []
    for position in positions:
        mark = marks.get(position.symbol)
        unrealized = 0.0 if mark is None else position.side * (mark - position.entry_price)
        stop = stops.get(position.position_id)
        loss = None
        if stop is not None:
            loss = max(0.0, -position.side * (stop - position.entry_price) * position.units)
        views.append(
            PositionView(
                position_id=position.position_id,
                symbol=position.symbol,
                side=position.side,
                units=position.units,
                unrealized_pnl=unrealized * position.units,
                stop_price=stop,
                planned_exit_ms=exits.get(position.position_id),
                loss_at_stop=loss,
            )
        )
    shown = (
        None
        if balance is None
        else BalanceView(balance.cash, balance.equity, balance.margin_used, balance.available)
    )
    return AccountSnapshot(shown, tuple(views))


# {
#   "責務": {"_opt": "値がNoneならNone、他は型を検査して返す"},
#   "処理": ["Noneはそのまま返し、他は _exact で検査する"],
#   "引数": {"value": "値", "kind": "型"},
#   "戻り値": {"value": "検査した値"},
#   "エラー": {"TypeError": "型が違う"}
# }
def _opt(value: Any, kind: type) -> Any:
    return None if value is None else _exact(value, kind)


# {
#   "責務": {"_exact": "値が指定の型かを検査して返す。小数の指定には整数も受け付ける"},
#   "処理": ["小数の指定なら整数も小数にする", "型が違えばエラーにする"],
#   "引数": {"value": "値", "kind": "型"},
#   "戻り値": {"value": "検査した値"},
#   "エラー": {"TypeError": "型が違う"}
# }
def _exact(value: Any, kind: type) -> Any:
    if kind is float and type(value) in (int, float):
        return float(value)
    if type(value) is not kind:
        raise TypeError(f"{kind.__name__}ではありません: {value!r}")
    return value


# 残高の項目の名前
_BALANCE_FIELDS = ("cash", "equity", "margin_used", "available")


# {
#   "責務": {"_account": "辞書から口座の値を作る"},
#   "処理": ["残高と建玉を検査して作る"],
#   "引数": {"body": "辞書"},
#   "戻り値": {"account": "口座の値"}
# }
def _account(body: Mapping[str, Any]) -> AccountSnapshot:
    balance = body.get("balance")
    return AccountSnapshot(
        balance=None
        if balance is None
        else BalanceView(*(_exact(balance[name], float) for name in _BALANCE_FIELDS)),
        positions=tuple(_position(item) for item in body.get("positions", ())),
    )


# {
#   "責務": {"_detail": "辞書から仮想口座1つの値を作る"},
#   "処理": ["識別子、方針、モード、残高と建玉を検査して作る"],
#   "引数": {"body": "辞書"},
#   "戻り値": {"detail": "口座の値"}
# }
def _detail(body: Mapping[str, Any]) -> AccountDetail:
    shown = _account(body)
    return AccountDetail(
        account_id=_exact(body["account_id"], str),
        policy=_exact(body["policy"], str),
        mode=_exact(body["mode"], str),
        balance=shown.balance,
        positions=shown.positions,
        evaluation_running=bool(body.get("evaluation_running", True)),
        needs_review=bool(body.get("needs_review", False)),
    )


# {
#   "責務": {"_position": "辞書から建玉の値を作る"},
#   "処理": ["各項目を検査して作る"],
#   "引数": {"body": "辞書"},
#   "戻り値": {"position": "建玉の値"}
# }
def _position(body: Mapping[str, Any]) -> PositionView:
    return PositionView(
        position_id=_exact(body["position_id"], str),
        symbol=_exact(body["symbol"], str),
        side=_exact(body["side"], int),
        units=_exact(body["units"], float),
        unrealized_pnl=_exact(body["unrealized_pnl"], float),
        stop_price=_opt(body.get("stop_price"), float),
        planned_exit_ms=_opt(body.get("planned_exit_ms"), int),
        loss_at_stop=_opt(body.get("loss_at_stop"), float),
    )


# {
#   "責務": {"_symbol": "辞書から銘柄の値を作る"},
#   "処理": ["各項目を検査して作る"],
#   "引数": {"body": "辞書"},
#   "戻り値": {"symbol": "銘柄の値"}
# }
def _symbol(body: Mapping[str, Any]) -> SymbolSnapshot:
    resume = body.get("resume")
    return SymbolSnapshot(
        symbol=_exact(body["symbol"], str),
        price=_opt(body.get("price"), float),
        price_ms=_opt(body.get("price_ms"), int),
        resume=None
        if resume is None
        else ResumeProgress(
            *(
                _exact(resume[name], int)
                for name in ("days_done", "days_needed", "trades_done", "trades_needed")
            ),
            unmet=tuple(_exact(name, str) for name in resume.get("unmet", ())),
        ),
    )


# {
#   "責務": {"_alert": "辞書から異常の値を作る"},
#   "処理": ["各項目を検査して作る"],
#   "引数": {"body": "辞書"},
#   "戻り値": {"alert": "異常の値"}
# }
def _alert(body: Mapping[str, Any]) -> AlertView:
    return AlertView(
        ts_ms=_exact(body["ts_ms"], int),
        level=_exact(body["level"], str),
        code=_exact(body["code"], str),
        message=_exact(body["message"], str),
        symbol=_opt(body.get("symbol"), str),
    )
