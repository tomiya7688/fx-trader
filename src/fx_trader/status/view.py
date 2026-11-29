# {
#   "責務": {"status.view": "記録とスナップショットから、画面に表示する値を作る"},
#   "補足": [
#     "読み取り専用です。記録を書き換えません",
#     "モードは記録のModeChangeの最新の行から読みます。記録がなければ評価として扱います",
#     "取引の処理の応答が10秒以上ない場合は、停止中として扱います",
#     "仮想口座と実口座は別々に集計し、合算しません"
#   ]
# }
import sqlite3
from dataclasses import dataclass, replace
from pathlib import Path

from fx_trader.ledger.analytics import confidence_of, trade_metrics, trading_date
from fx_trader.ledger.journal import load
from fx_trader.ledger.records import SCOPE_ALL, ModeChange, Prediction, Trade
from fx_trader.status.fmt import percent, signed_yen
from fx_trader.status.snapshot import (
    AccountSnapshot,
    AlertView,
    PositionView,
    ResumeProgress,
    Snapshot,
    StatusDataError,
)
from fx_trader.status.store import PENDING, REQUEST_TTL_MS, STALE_MS, Request, StatusStore
from fx_trader.storage import Store

# 画面に出す、直近の依頼の件数
_RECENT_REQUESTS = 5
# 画面に出す、新しい異常の件数
_RECENT_ALERTS = 10
_DEFAULT_MODE = "evaluation"


# {
#   "責務": {"AccountStatus": "口座1つのお金と建玉の表示を保持する"},
#   "フィールド": {
#     "account": "virtualかreal", "used": "取引の処理が口座の状態を公開しているか",
#     "realized": "当日の確定損益(円)", "unrealized": "含み損益(円)",
#     "day_pnl": "当日の損益(確定と含みの合計)", "available": "使える証拠金。不明ならNone",
#     "loss_at_stop": "建玉の損失の見込みの合計(円)。逆指値のない建玉は含まない",
#     "loss_unknown": "損失の見込みが不明な建玉があるか", "positions": "建玉",
#     "trade_count": "当日に決済した取引の件数"
#   }
# }
@dataclass(frozen=True)
class AccountStatus:
    account: str
    used: bool
    realized: float
    unrealized: float
    day_pnl: float
    available: float | None
    loss_at_stop: float
    loss_unknown: bool
    positions: tuple[PositionView, ...]
    trade_count: int


# {
#   "責務": {"PredictionView": "銘柄の直近の予測の表示を保持する"},
#   "フィールド": {
#     "ts_ms": "予測の時刻", "horizon_min": "時間幅(分)",
#     "direction": "1は上がる、-1は下がる、0はどちらとも言えない", "confidence": "方向の自信"
#   }
# }
@dataclass(frozen=True)
class PredictionView:
    ts_ms: int
    horizon_min: int
    direction: int
    confidence: float


# {
#   "責務": {"SymbolStatus": "銘柄1つの表示を保持する"},
#   "フィールド": {
#     "symbol": "銘柄", "mode": "モード", "price": "現在の価格。なければNone",
#     "price_ms": "価格を受け取った時刻", "price_stale": "価格が10秒以上古いか",
#     "prediction": "直近の予測。なければNone", "resume": "再開の基準の達成状況。なければNone"
#   }
# }
@dataclass(frozen=True)
class SymbolStatus:
    symbol: str
    mode: str
    price: float | None
    price_ms: int | None
    price_stale: bool
    prediction: PredictionView | None
    resume: ResumeProgress | None


# {
#   "責務": {"StatusView": "画面の全体の表示を保持する"},
#   "フィールド": {
#     "now_ms": "表示の時刻", "overall_mode": "全体のモード", "overall_reason": "停止の理由",
#     "overall_since_ms": "全体のモードが変わった時刻。記録がなければNone",
#     "needs_review": "見直しが必要か", "trader_alive": "取引の処理が動いているか",
#     "heartbeat_ms": "取引の処理の最後の応答の時刻。なければNone",
#     "quote_ms": "価格を受け取った最後の時刻。なければNone", "quote_stale": "それが10秒以上古いか",
#     "evaluation_running": "評価を動かしているか。不明ならNone",
#     "accounts": "仮想と実", "symbols": "銘柄", "alerts": "異常", "requests": "直近の依頼"
#   }
# }
@dataclass(frozen=True)
class StatusView:
    now_ms: int
    overall_mode: str
    overall_reason: str
    overall_since_ms: int | None
    needs_review: bool
    trader_alive: bool
    heartbeat_ms: int | None
    quote_ms: int | None
    quote_stale: bool
    evaluation_running: bool | None
    accounts: tuple[AccountStatus, ...]
    symbols: tuple[SymbolStatus, ...]
    alerts: tuple[AlertView, ...]
    requests: tuple[Request, ...]


# {
#   "責務": {"latest_modes": "対象ごとの、最新のモード変更を返す"},
#   "処理": ["モード変更を追記の順に読み、同じ対象は後の行を使う"],
#   "引数": {"ledger": "記録の保存先"},
#   "戻り値": {"modes": "対象(allか銘柄)から最新のモード変更への辞書"}
# }
def latest_modes(ledger: Store) -> dict[str, ModeChange]:
    return {change.scope: change for change in load(ledger, ModeChange)}


# {
#   "責務": {"is_stale": "経過した時間が、停止中や古いとする長さに達したかを返す"},
#   "処理": ["現在との差が10秒以上かを調べる"],
#   "引数": {"ts_ms": "時刻", "now_ms": "現在の時刻"},
#   "戻り値": {"stale": "10秒以上ならTrue"}
# }
def is_stale(ts_ms: int, now_ms: int) -> bool:
    return now_ms - ts_ms >= STALE_MS


# {
#   "責務": {"effective_request": "待機中のまま60秒を過ぎた依頼を、期限切れとして返す"},
#   "処理": ["待機中で、依頼の時刻が60秒より前なら、期限切れの表示にする"],
#   "引数": {"request": "依頼", "now_ms": "現在の時刻"},
#   "戻り値": {"request": "表示する依頼"}
# }
def effective_request(request: Request, now_ms: int) -> Request:
    if request.status == PENDING and now_ms - request.created_ms > REQUEST_TTL_MS:
        return replace(request, status="expired", result="期限切れのため実行しません")
    return request


# {
#   "責務": {"build_view": "記録とスナップショットから、画面の表示を作る"},
#   "処理": [
#     "モードと停止の理由を、モード変更の最新の行から読む",
#     "当日の確定損益と、スナップショットの含み損益から、口座ごとのお金を求める",
#     "銘柄ごとに、モード、価格、直近の予測、再開の基準を集める",
#     "取引の処理の応答と価格の受信が10秒以上ないかを調べる"
#   ],
#   "引数": {"ledger": "記録の保存先", "status": "状態の保存先", "now_ms": "現在の時刻"},
#   "戻り値": {"view": "画面の表示"},
#   "エラー": {"StatusDataError": "スナップショットを読めない"}
# }
def build_view(ledger: Store, status: StatusStore, now_ms: int) -> StatusView:
    modes = latest_modes(ledger)
    overall = modes.get(SCOPE_ALL)
    found = status.snapshot()
    heartbeat, snapshot = (None, None) if found is None else found
    trades = load(ledger, Trade)
    today = trading_date(now_ms)
    accounts = tuple(
        _account(
            name,
            None
            if snapshot is None
            else (snapshot.virtual if name == "virtual" else snapshot.real),
            [t for t in trades if t.account == name and trading_date(t.exit_ms) == today],
        )
        for name in ("virtual", "real")
    )
    return StatusView(
        now_ms=now_ms,
        overall_mode=_DEFAULT_MODE if overall is None else overall.mode,
        overall_reason="-" if overall is None else overall.reason,
        overall_since_ms=None if overall is None else overall.ts_ms,
        needs_review=bool(snapshot and snapshot.needs_review),
        trader_alive=heartbeat is not None and not is_stale(heartbeat, now_ms),
        heartbeat_ms=heartbeat,
        quote_ms=None if snapshot is None else snapshot.last_quote_ms,
        quote_stale=bool(
            snapshot
            and snapshot.last_quote_ms is not None
            and is_stale(snapshot.last_quote_ms, now_ms)
        ),
        evaluation_running=None if snapshot is None else snapshot.evaluation_running,
        accounts=accounts,
        symbols=_symbols(ledger, snapshot, modes, now_ms),
        alerts=()
        if snapshot is None
        else tuple(sorted(snapshot.alerts, key=lambda a: -a.ts_ms)[:_RECENT_ALERTS]),
        requests=tuple(
            effective_request(request, now_ms)
            for request in reversed(status.requests()[-_RECENT_REQUESTS:])
        ),
    )


# {
#   "責務": {"_account": "口座1つの表示を作る"},
#   "処理": ["当日の確定損益と含み損益を足す", "逆指値のある建玉の損失の見込みを足す"],
#   "引数": {
#     "name": "virtualかreal", "snapshot": "口座のスナップショット。なければNone",
#     "today": "当日に決済した取引"
#   },
#   "戻り値": {"account": "口座の表示"}
# }
def _account(name: str, snapshot: AccountSnapshot | None, today: list[Trade]) -> AccountStatus:
    positions = () if snapshot is None else snapshot.positions
    realized = sum(trade.pnl for trade in today)
    unrealized = sum(position.unrealized_pnl for position in positions)
    balance = None if snapshot is None else snapshot.balance
    return AccountStatus(
        account=name,
        used=snapshot is not None,
        realized=realized,
        unrealized=unrealized,
        day_pnl=realized + unrealized,
        available=None if balance is None else balance.available,
        loss_at_stop=sum(p.loss_at_stop for p in positions if p.loss_at_stop is not None),
        loss_unknown=any(p.loss_at_stop is None for p in positions),
        positions=positions,
        trade_count=len(today),
    )


# {
#   "責務": {"_symbols": "銘柄ごとの表示を作る"},
#   "処理": [
#     "スナップショット、予測、モード変更に現れる銘柄を集める",
#     "モードは銘柄の最新の変更、なければ評価にする",
#     "直近の予測は、時刻が最新の予測にする"
#   ],
#   "引数": {
#     "ledger": "記録", "snapshot": "スナップショット。なければNone", "modes": "最新のモード",
#     "now_ms": "現在の時刻"
#   },
#   "戻り値": {"symbols": "銘柄の表示。銘柄の名前順"}
# }
def _symbols(
    ledger: Store, snapshot: Snapshot | None, modes: dict[str, ModeChange], now_ms: int
) -> tuple[SymbolStatus, ...]:
    known = {} if snapshot is None else {item.symbol: item for item in snapshot.symbols}
    latest: dict[str, Prediction] = {}
    for made in load(ledger, Prediction):
        if made.symbol not in latest or made.ts_ms >= latest[made.symbol].ts_ms:
            latest[made.symbol] = made
    names = set(known) | set(latest) | (set(modes) - {SCOPE_ALL})
    rows = []
    for name in sorted(names):
        item = known.get(name)
        made = latest.get(name)
        price_ms = None if item is None else item.price_ms
        rows.append(
            SymbolStatus(
                symbol=name,
                mode=modes[name].mode if name in modes else _DEFAULT_MODE,
                price=None if item is None else item.price,
                price_ms=price_ms,
                price_stale=price_ms is not None and is_stale(price_ms, now_ms),
                prediction=None
                if made is None
                else PredictionView(
                    made.ts_ms, made.horizon_min, made.direction, confidence_of(made)
                ),
                resume=None if item is None else item.resume,
            )
        )
    return tuple(rows)


# {
#   "責務": {"judgement_lines": "承認の確認の画面に出す、判定の内容を作る"},
#   "処理": ["対象の仮想口座の取引から、件数、勝率、損益の指標を求める"],
#   "引数": {"ledger": "記録の保存先", "scope": "allか銘柄"},
#   "戻り値": {"lines": "(項目, 値)の一覧。件数が0なら件数だけ"}
# }
def judgement_lines(ledger: Store, scope: str) -> list[tuple[str, str]]:
    trades = [
        trade
        for trade in load(ledger, Trade)
        if trade.account == "virtual" and (scope == SCOPE_ALL or trade.symbol == scope)
    ]
    if not trades:
        return [("仮想口座の取引", "件数0")]
    metrics = trade_metrics(trades)
    factor = "損失なし" if metrics["no_loss"] else f"{metrics['profit_factor']:.2f}"
    lines = [
        ("仮想口座の取引", f"{metrics['count']}件"),
        ("勝率", percent(metrics["win_rate"])),
        ("利益合計÷損失合計", factor),
        ("1回あたりの平均損益", signed_yen(metrics["mean_pnl"])),
        ("損益の合計", signed_yen(metrics["total"])),
    ]
    if metrics["interval"] is not None:
        low, high = metrics["interval"]
        lines.append(("平均損益の幅(90%の区間)", f"{signed_yen(low)}から{signed_yen(high)}"))
    return lines


# {
#   "責務": {"load_view": "保存先のファイルを開いて、画面の表示を作る"},
#   "処理": [
#     "記録のファイルがなければ読めないとする",
#     "開いて表示を作り、読み込みの失敗は全部 StatusDataError にする"
#   ],
#   "引数": {
#     "ledger_path": "記録のファイル", "status_path": "状態のファイル", "now_ms": "現在の時刻"
#   },
#   "戻り値": {"view": "画面の表示"},
#   "エラー": {"StatusDataError": "データベースを読めない、または記録の内容が不正"}
# }
def load_view(ledger_path: Path, status_path: Path, now_ms: int) -> StatusView:
    if not Path(ledger_path).is_file():
        raise StatusDataError(f"記録のファイルがありません: {ledger_path}")
    try:
        with Store(ledger_path) as ledger, StatusStore(status_path) as status:
            return build_view(ledger, status, now_ms)
    except StatusDataError:
        raise
    except (sqlite3.Error, OSError, ValueError, TypeError, KeyError) as error:
        raise StatusDataError(f"データベースを読めません: {error}") from error
