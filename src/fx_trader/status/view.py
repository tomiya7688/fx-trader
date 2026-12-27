# {
#   "責務": {"status.view": "記録とスナップショットから、画面に表示する値を作る"},
#   "補足": [
#     "読み取り専用です。記録を書き換えません",
#     "モードは記録のModeChangeの最新の行から読みます。記録がなければ評価として扱います",
#     "取引の処理の応答が10秒以上ない場合は、停止中として扱います",
#     "仮想口座と実口座は別々に集計し、合算しません",
#     "仮想口座は口座の識別子ごとに panels で表します。損益、建玉、モードは口座ごとの値です",
#     "従来の accounts の仮想の行は、識別子mainの口座(なければ最初の口座)の値です"
#   ]
# }
import sqlite3
from dataclasses import dataclass, field, replace
from datetime import date
from pathlib import Path

from fx_trader.ledger.analytics import by_account, confidence_of, trade_metrics, trading_date
from fx_trader.ledger.journal import load
from fx_trader.ledger.records import ACCOUNT_MAIN, SCOPE_ALL, ModeChange, Prediction, Trade
from fx_trader.modes.state import ModeState, changes_for, restore
from fx_trader.status.fmt import percent, signed_yen
from fx_trader.status.snapshot import (
    AccountDetail,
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
#   "責務": {"AccountPanel": "仮想口座1つの表示を保持する"},
#   "フィールド": {
#     "account_id": "口座の識別子", "policy": "売買の方針", "mode": "口座の全体のモード",
#     "used": "取引の処理が口座の状態を公開しているか", "realized": "当日の確定損益(円)",
#     "unrealized": "含み損益(円)", "day_pnl": "当日の損益(確定と含みの合計)",
#     "total_pnl": "これまでの確定損益の合計(円)", "trade_count": "当日に決済した取引の件数",
#     "available": "使える証拠金。不明ならNone", "positions": "建玉",
#     "evaluation_running": "評価を動かしているか", "needs_review": "見直しが必要か"
#   }
# }
@dataclass(frozen=True)
class AccountPanel:
    account_id: str
    policy: str
    mode: str
    used: bool
    realized: float
    unrealized: float
    day_pnl: float
    total_pnl: float
    trade_count: int
    available: float | None
    positions: tuple[PositionView, ...]
    evaluation_running: bool
    needs_review: bool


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
#     "prediction": "直近の予測。なければNone", "resume": "再開の基準の達成状況。なければNone",
#     "approval": "承認の状態。approval_statesの値。承認がなければNone"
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
    approval: str | None = None


# {
#   "責務": {"StatusView": "画面の全体の表示を保持する"},
#   "フィールド": {
#     "now_ms": "表示の時刻", "overall_mode": "全体のモード", "overall_reason": "停止の理由",
#     "overall_since_ms": "全体のモードが変わった時刻。記録がなければNone",
#     "needs_review": "見直しが必要か", "trader_alive": "取引の処理が動いているか",
#     "heartbeat_ms": "取引の処理の最後の応答の時刻。なければNone",
#     "quote_ms": "価格を受け取った最後の時刻。なければNone", "quote_stale": "それが10秒以上古いか",
#     "approvals": "対象ごとの承認の状態。無い対象は未承認",
#     "evaluation_running": "評価を動かしているか。不明ならNone",
#     "accounts": "仮想と実", "symbols": "銘柄", "alerts": "異常", "requests": "直近の依頼",
#     "panels": "仮想口座の一覧(口座の識別子ごと。mainが先頭)"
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
    panels: tuple[AccountPanel, ...] = ()
    approvals: dict[str, str] = field(default_factory=dict)


# {
#   "責務": {"latest_modes": "口座の、対象ごとの最新のモード変更を返す"},
#   "処理": [
#     "対象ごとに、記録の順で最後の変更を選ぶ",
#     "復元した全体が緊急停止なら、全体は最後の緊急停止の記録を返す"
#   ],
#   "引数": {"ledger": "記録の保存先", "account_id": "口座の識別子。既定はmain"},
#   "戻り値": {"modes": "対象(allか銘柄)から最新のモード変更への辞書"}
# }
def latest_modes(ledger: Store, account_id: str = ACCOUNT_MAIN) -> dict[str, ModeChange]:
    changes = changes_for(load(ledger, ModeChange), account_id)
    found = {change.scope: change for change in changes}
    # 緊急停止の後に行き違いの記録が並んでも、解除の記録まで緊急停止として扱う
    if restore(changes).mode(SCOPE_ALL) == "emergency" and found[SCOPE_ALL].mode != "emergency":
        found[SCOPE_ALL] = next(
            c for c in reversed(changes) if c.scope == SCOPE_ALL and c.mode == "emergency"
        )
    return found


# {
#   "責務": {"approval_states": "口座の、対象ごとの承認の状態を返す"},
#   "処理": [
#     "モード変更の記録から状態を復元する。読めない記録があれば、承認は無い扱いになる",
#     "取り消しの段階があればその段階、なければ承認済みをvalidにする"
#   ],
#   "引数": {"ledger": "記録の保存先", "account_id": "口座の識別子。既定はmain"},
#   "戻り値": {"states": "対象からvalid、requested、retry、failed、doneへの辞書"}
# }
def approval_states(ledger: Store, account_id: str = ACCOUNT_MAIN) -> dict[str, str]:
    state = restore(changes_for(load(ledger, ModeChange), account_id))
    return {
        name: item.revoke or "valid"
        for name, item in state.scopes.items()
        if item.approved or item.revoke is not None
    }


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
#     "仮想口座は識別子ごとに、モード、損益、建玉の表示(panels)を作る",
#     "銘柄ごとに、モード、価格、直近の予測、再開の基準を集める",
#     "取引の処理の応答と価格の受信が10秒以上ないかを調べる"
#   ],
#   "引数": {"ledger": "記録の保存先", "status": "状態の保存先", "now_ms": "現在の時刻"},
#   "戻り値": {"view": "画面の表示"},
#   "エラー": {"StatusDataError": "スナップショットを読めない"}
# }
def build_view(ledger: Store, status: StatusStore, now_ms: int) -> StatusView:
    found = status.snapshot()
    heartbeat, snapshot = (None, None) if found is None else found
    trades = load(ledger, Trade)
    details = _details(snapshot)
    ids = _account_ids(ledger, details, trades)
    main_id = ACCOUNT_MAIN if ACCOUNT_MAIN in ids else ids[0]
    modes = latest_modes(ledger, main_id)
    overall = modes.get(SCOPE_ALL)
    approvals = approval_states(ledger, main_id)
    today = trading_date(now_ms)
    accounts = tuple(
        _account(
            name,
            None
            if snapshot is None
            else (snapshot.virtual if name == "virtual" else snapshot.real),
            [
                t
                for t in trades
                if t.account == name
                and trading_date(t.exit_ms) == today
                and (name != "virtual" or t.account_id == main_id)
            ],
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
        symbols=_symbols(
            ledger,
            snapshot,
            modes,
            now_ms,
            main_id,
            approvals,
            restored=restore(changes_for(load(ledger, ModeChange), main_id)),
        ),
        approvals=approvals,
        alerts=()
        if snapshot is None
        else tuple(sorted(snapshot.alerts, key=lambda a: -a.ts_ms)[:_RECENT_ALERTS]),
        requests=tuple(
            effective_request(request, now_ms)
            for request in reversed(status.requests()[-_RECENT_REQUESTS:])
        ),
        panels=tuple(
            _panel(name, details.get(name), latest_modes(ledger, name), trades, today)
            for name in ids
        ),
    )


# {
#   "責務": {"_details": "スナップショットの仮想口座を、識別子ごとの辞書にする"},
#   "処理": [
#     "口座の一覧があれば、それを公開した順に使う",
#     "古い保存内容(一覧がない)は、仮想口座をmainの1口座として扱う"
#   ],
#   "引数": {"snapshot": "スナップショット。なければNone"},
#   "戻り値": {"details": "識別子から口座の値への辞書"}
# }
def _details(snapshot: Snapshot | None) -> dict[str, AccountDetail]:
    if snapshot is None:
        return {}
    if snapshot.accounts:
        return {item.account_id: item for item in snapshot.accounts}
    virtual = snapshot.virtual
    return {
        ACCOUNT_MAIN: AccountDetail(
            ACCOUNT_MAIN,
            "model",
            _DEFAULT_MODE,
            virtual.balance,
            virtual.positions,
            snapshot.evaluation_running,
            snapshot.needs_review,
        )
    }


# {
#   "責務": {"_account_ids": "画面に出す仮想口座の識別子を、順に返す"},
#   "処理": [
#     "公開した口座を公開した順に並べ、記録に現れて公開にない口座を足す",
#     "公開した口座がなければmainを足す。mainがあれば先頭にする"
#   ],
#   "引数": {"ledger": "記録", "details": "公開した口座", "trades": "取引"},
#   "戻り値": {"ids": "識別子の一覧(1つ以上)"}
# }
def _account_ids(
    ledger: Store, details: dict[str, AccountDetail], trades: list[Trade]
) -> list[str]:
    extra = {change.account_id for change in load(ledger, ModeChange)}
    extra |= {t.account_id for t in trades if t.account == "virtual"}
    ids = [*details, *sorted(extra - set(details))]
    if not details and ACCOUNT_MAIN not in ids:
        ids.append(ACCOUNT_MAIN)
    if ACCOUNT_MAIN in ids:
        ids.remove(ACCOUNT_MAIN)
        ids.insert(0, ACCOUNT_MAIN)
    return ids


# {
#   "責務": {"display_account": "画面が全体のモードと承認を表示する口座を返す"},
#   "処理": ["公開した口座と記録の口座を並べ、mainがあればmain、なければ先頭にする"],
#   "引数": {"ledger": "記録の保存先", "status": "状態の保存先"},
#   "戻り値": {"account_id": "口座の識別子"},
#   "エラー": {"StatusDataError": "スナップショットを読めない"}
# }
def display_account(ledger: Store, status: StatusStore) -> str:
    found = status.snapshot()
    details = _details(None if found is None else found[1])
    return _account_ids(ledger, details, load(ledger, Trade))[0]


# {
#   "責務": {"_panel": "仮想口座1つの表示を作る"},
#   "処理": [
#     "モードは口座の記録の最新の変更、なければ公開した値、なければ評価にする",
#     "当日の確定損益と含み損益を足し、これまでの確定損益の合計を求める"
#   ],
#   "引数": {
#     "account_id": "口座の識別子", "detail": "公開した口座の値。なければNone",
#     "modes": "その口座の最新のモード", "trades": "全部の取引", "today": "当日の取引日"
#   },
#   "戻り値": {"panel": "口座の表示"}
# }
def _panel(
    account_id: str,
    detail: AccountDetail | None,
    modes: dict[str, ModeChange],
    trades: list[Trade],
    today: date,
) -> AccountPanel:
    own = [t for t in by_account(trades, account_id) if t.account == "virtual"]
    now = [t for t in own if trading_date(t.exit_ms) == today]
    positions = () if detail is None else detail.positions
    realized = sum(t.pnl for t in now)
    unrealized = sum(p.unrealized_pnl for p in positions)
    balance = None if detail is None else detail.balance
    recorded = modes.get(SCOPE_ALL)
    mode = (
        recorded.mode if recorded is not None else _DEFAULT_MODE if detail is None else detail.mode
    )
    return AccountPanel(
        account_id=account_id,
        policy="model" if detail is None else detail.policy,
        mode=mode,
        used=detail is not None,
        realized=realized,
        unrealized=unrealized,
        day_pnl=realized + unrealized,
        total_pnl=sum(t.pnl for t in own),
        trade_count=len(now),
        available=None if balance is None else balance.available,
        positions=positions,
        evaluation_running=True if detail is None else detail.evaluation_running,
        needs_review=False if detail is None else detail.needs_review,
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
#     "最新の変更が実践でも、実の注文ができない銘柄は評価と表示する",
#     "直近の予測は、時刻が最新の予測にする"
#   ],
#   "引数": {
#     "ledger": "記録", "snapshot": "スナップショット。なければNone", "modes": "最新のモード",
#     "now_ms": "現在の時刻", "account_id": "予測と取引を読む口座の識別子",
#     "approvals": "対象ごとの承認の状態",
#     "restored": "承認の復元の結果。なければNone（最新の変更をそのまま表示する）"
#   },
#   "戻り値": {"symbols": "銘柄の表示。銘柄の名前順"}
# }
def _symbols(
    ledger: Store,
    snapshot: Snapshot | None,
    modes: dict[str, ModeChange],
    now_ms: int,
    account_id: str = ACCOUNT_MAIN,
    approvals: dict[str, str] | None = None,
    restored: ModeState | None = None,
) -> tuple[SymbolStatus, ...]:
    known = {} if snapshot is None else {item.symbol: item for item in snapshot.symbols}
    latest: dict[str, Prediction] = {}
    for made in by_account(load(ledger, Prediction), account_id):
        if made.symbol not in latest or made.ts_ms >= latest[made.symbol].ts_ms:
            latest[made.symbol] = made
    names = set(known) | set(latest) | (set(modes) - {SCOPE_ALL})
    rows = []
    for name in sorted(names):
        item = known.get(name)
        made = latest.get(name)
        price_ms = None if item is None else item.price_ms
        shown = modes[name].mode if name in modes else _DEFAULT_MODE
        # 実の注文ができない銘柄（承認なし、全体が実践でない、取り消し中）は、実践と表示しない
        if shown == "practice" and restored is not None and not restored.can_trade_real(name):
            shown = "evaluation"
        rows.append(
            SymbolStatus(
                symbol=name,
                mode=shown,
                price=None if item is None else item.price,
                price_ms=price_ms,
                price_stale=price_ms is not None and is_stale(price_ms, now_ms),
                prediction=None
                if made is None
                else PredictionView(
                    made.ts_ms, made.horizon_min, made.direction, confidence_of(made)
                ),
                resume=None if item is None else item.resume,
                approval=(approvals or {}).get(name),
            )
        )
    return tuple(rows)


# 取引の処理が口座の値を公開していない時の表示。画面(窓)とWebで同じ文を使う
UNKNOWN_TEXT = "不明(取引の処理の情報がありません)"


# {
#   "責務": {"panel_texts": "口座の一覧の、公開の有無で変わる3つの文を作る"},
#   "処理": [
#     "公開がある口座は、当日の損益の内訳、建玉の件数、評価の状態を出す",
#     "公開がない口座は、確定の損益だけを出し、含み、建玉、評価は不明にする(0件や動作中と言わない)"
#   ],
#   "引数": {"panel": "口座の表示"},
#   "戻り値": {"texts": "(当日の損益, 建玉, 評価)の文"}
# }
def panel_texts(panel: AccountPanel) -> tuple[str, str, str]:
    if not panel.used:
        return f"確定 {signed_yen(panel.realized)}(含みは不明)", "不明", UNKNOWN_TEXT
    pnl = (
        f"{signed_yen(panel.day_pnl)}(確定 {signed_yen(panel.realized)}、"
        f"含み {signed_yen(panel.unrealized)})"
    )
    evaluation = "動作中" if panel.evaluation_running else "停止中(設定)"
    review = "、見直しが必要" if panel.needs_review else ""
    return pnl, f"{len(panel.positions)}件", f"{evaluation}{review}"


# {
#   "責務": {"judgement_lines": "承認の確認の画面に出す、判定の内容を作る"},
#   "処理": ["対象の仮想口座の取引から、件数、勝率、損益の指標を求める"],
#   "引数": {
#     "ledger": "記録の保存先", "scope": "allか銘柄", "account_id": "口座の識別子。既定はmain"
#   },
#   "戻り値": {"lines": "(項目, 値)の一覧。件数が0なら件数だけ"}
# }
def judgement_lines(
    ledger: Store, scope: str, account_id: str = ACCOUNT_MAIN
) -> list[tuple[str, str]]:
    trades = [
        trade
        for trade in load(ledger, Trade)
        if trade.account == "virtual"
        and trade.account_id == account_id
        and (scope == SCOPE_ALL or trade.symbol == scope)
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
#   "責務": {"_sqlite_message": "sqlite3の失敗を、利用者に出す日本語の文に変える"},
#   "処理": [
#     "破損(SQLITE_CORRUPT・SQLITE_NOTADB)だけを「壊れている」の文にする",
#     "それ以外(開けない・使用中など)は「接続できない」の文にする"
#   ],
#   "引数": {"error": "sqlite3.Error（sqlite_errorcodeを持つ）"},
#   "戻り値": {"message": "利用者に出す日本語の文"}
# }
def _sqlite_message(error: sqlite3.Error) -> str:
    # 拡張コードの下位8ビットが基本のコード。Python 3.11未満ではコードが無いので接続の文にする
    code = getattr(error, "sqlite_errorcode", None)
    base = code & 0xFF if code is not None else None
    if base in _SQLITE_BROKEN_CODES:
        return "データベースを読めません(ファイルが壊れているか、データベースではありません)"
    return "データベースに接続できません(ファイルを開けない、または他の処理が使用中です)"


# 破損を表すsqlite3の基本コード。11はSQLITE_CORRUPT、26はSQLITE_NOTADB
_SQLITE_BROKEN_CODES = frozenset({11, 26})


# {
#   "責務": {"plain_error": "例外を、利用者に出せる日本語の文にする。英語の文は出さない"},
#   "処理": [
#     "状態の例外(StatusDataError)は、その文をそのまま使う",
#     "sqlite3の例外は _sqlite_message の文にする",
#     "OSErrorは「ファイルを開けません」、他は「想定外の内容のため処理できません」にする"
#   ],
#   "引数": {"error": "発生した例外"},
#   "戻り値": {"message": "利用者に出す日本語の文"},
#   "補足": ["原因の詳しい文は、呼び出し元の例外チェーン(from)に残す"]
# }
def plain_error(error: BaseException) -> str:
    if isinstance(error, StatusDataError):
        return str(error)
    if isinstance(error, sqlite3.Error):
        return _sqlite_message(error)
    if isinstance(error, OSError):
        return "ファイルを開けません"
    return "想定外の内容のため処理できませんでした"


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
        raise StatusDataError(f"記録を読めません(記録のファイルがありません: {ledger_path})")
    try:
        with Store(ledger_path) as ledger, StatusStore(status_path) as status:
            return build_view(ledger, status, now_ms)
    except StatusDataError:
        raise
    except (sqlite3.Error, OSError, ValueError, TypeError, KeyError) as error:
        # 例外の英語の文は利用者に出さない。原因の文は from で残す
        if isinstance(error, sqlite3.Error):
            raise StatusDataError(_sqlite_message(error)) from error
        if isinstance(error, OSError):
            raise StatusDataError("データベースを読めません(ファイルを開けません)") from error
        raise StatusDataError("データベースを読めません(記録の内容が正しくありません)") from error
