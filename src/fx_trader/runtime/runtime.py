# {
#   "責務": {
#     "runtime.runtime": "価格の到着から予測、注文、決済、記録、モード判定、画面の公開を通す運転"
#   },
#   "補足": [
#     "実際の業者へは注文を送りません。口座は仮想口座(VirtualAccount)だけです",
#     "時刻と価格と予測は、Providersと tick の引数で受け取ります。",
#     "テストは合成の値で数日を高速に回します",
#     "tick を一定の間隔(1秒)で呼びます。1回の tick で、価格、画面の依頼、予測の結果、新しい予測、",
#     "運用モード、画面のスナップショットの順に処理します",
#     "記録(ledger)の保存に失敗したら、新規注文を止める緊急停止にします。",
#     "解除は利用者の操作だけです",
#     "建玉の決済(損切り、時間幅、全決済)は止めません。",
#     "決済の約定と取引の記録は、保存できるまで再試行します",
#     "仮想口座はメモリだけにあります。再起動で建玉は残らないので、",
#     "起動時に前回公開した建玉と照合します"
#   ]
# }
import logging
import sqlite3
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial

from fx_trader.ledger import records as led
from fx_trader.ledger.analytics import Pair, join_outcomes
from fx_trader.ledger.journal import LedgerWriteError, load, save
from fx_trader.market_hours import is_open
from fx_trader.models import MINUTE_MS, Quote
from fx_trader.modes.gate import guarded_submit
from fx_trader.modes.manager import ModeError, ModeManager
from fx_trader.modes.market_days import market_open_days
from fx_trader.modes.promotion import ModeData
from fx_trader.modes.rules import day_of
from fx_trader.modes.state import DATA_EMERGENCY_CODES, restore
from fx_trader.predict.backtest import Costs
from fx_trader.predict.sessions import label_end_ms, next_close_all
from fx_trader.runtime.convert import (
    LedgerOrderJournal,
    asset_of_source,
    fill_id,
    ledger_fill,
    ledger_prediction,
    ledger_trade,
    trade_id,
)
from fx_trader.runtime.entry import Candidate, EntryContext, plan_entries
from fx_trader.runtime.types import Providers, RuntimeConfig, Target
from fx_trader.status.snapshot import (
    AlertView,
    ResumeProgress,
    Snapshot,
    StatusDataError,
    SymbolSnapshot,
    account_from_trading,
)
from fx_trader.status.store import Request, StatusStore
from fx_trader.storage import Store
from fx_trader.trading.records import UNSETTLED_STATES, Alert, Position
from fx_trader.trading.risk import exit_reason
from fx_trader.trading.trader import Trader
from fx_trader.trading.virtual import VirtualAccount, VirtualConfig

__all__ = ["Providers", "Runtime", "RuntimeConfig", "Target", "run_loop"]

_logger = logging.getLogger("fx_trader")
_DAY_MS = 24 * 3_600_000
# 取引日の番号から、その日の始め(日本時間7時)への差
_DAY_SHIFT_MS = 2 * 3_600_000
# 起動した時に、さかのぼって読む気配の長さ。直近の価格を知るため
_PRIME_MS = 5 * MINUTE_MS
# 最後の価格がこれより古ければ、予測を処理しない(中値を決められないため)
_STALE_QUOTE_MS = 2 * MINUTE_MS
# 画面の異常の一覧に出す件数
_ALERT_LIMIT = 20
# 気配が届かない異常を調べる間隔
_GAP_CHECK_MS = MINUTE_MS


# {
#   "責務": {"_Pending": "結果がまだ出ていない予測1件を持つ"},
#   "フィールド": {"made": "記録した予測", "due_ms": "時間幅の終わりの時刻"}
# }
@dataclass(frozen=True)
class _Pending:
    made: led.Prediction
    due_ms: int


# {
#   "責務": {"_Entry": "建てた注文1件の、決済と記録に必要な値を持つ"},
#   "フィールド": {
#     "key": "元の予測の鍵", "stop_price": "損切りの価格", "horizon_min": "予想の時間幅(分)",
#     "expected_pnl": "建てた時に予想した利益(円)"
#   }
# }
@dataclass(frozen=True)
class _Entry:
    key: str
    stop_price: float
    horizon_min: int
    expected_pnl: float


# {
#   "責務": {"Runtime": "仮想口座の運転1つを持ち、tick で1回分を進める"},
#   "フィールド": {
#     "account": "仮想口座", "trader": "注文の窓口", "manager": "運用モードの管理",
#     "targets": "採用した版の対象", "source": "気配の取得元(1回の運転で1つだけ)"
#   },
#   "エラー": {"ValueError": "対象がない、取得元が複数、手数料の設定がない"}
# }
class Runtime:
    # {
    #   "責務": {"__init__": "仮想口座、注文の窓口、運用モードの管理を作る"},
    #   "引数": {
    #     "ledger": "記録の保存先", "status": "状態の保存先", "config": "設定",
    #     "targets": "対象の一覧", "providers": "差し替える部品"
    #   },
    #   "戻り値": []
    # }
    def __init__(
        self,
        ledger: Store,
        status: StatusStore,
        config: RuntimeConfig,
        targets: list[Target] | tuple[Target, ...],
        providers: Providers,
    ) -> None:
        if not targets:
            raise ValueError("対象がありません")
        sources = {target.source for target in targets}
        if len(sources) != 1:
            raise ValueError(f"取得元は1つだけにします: {sorted(sources)}")
        (self.source,) = sources
        if self.source not in config.predict.fee_rates:
            raise ValueError(f"手数料の設定がありません: {self.source}")
        self.ledger = ledger
        self.status = status
        self.config = config
        self.providers = providers
        self.targets = tuple(targets)
        self.symbols = tuple(dict.fromkeys(target.symbol for target in targets))
        costs = Costs(config.predict.fee_rates[self.source], config.predict.slippage_spreads)
        self.account = VirtualAccount(
            self.source, config.risk.budget_yen, VirtualConfig(costs), rate=providers.rate
        )
        self._entries: dict[str, _Entry] = {}
        self._by_position: dict[str, _Entry] = {}
        # 建てた注文のうち、まだ建玉の番号を対応づけていないもの
        self._unmapped: set[str] = set()
        journal = LedgerOrderJournal(
            ledger, lambda symbol: asset_of_source(self.source), self._key_of
        )
        self.trader = Trader(self.account, journal)
        self.manager = ModeManager.open(ledger, config.modes, self.symbols)
        self._open_days = market_open_days(
            dict.fromkeys(self.symbols, self.source), config.fx_holidays
        )
        self._alerts: list[Alert] = []
        self._last_alert: dict[str, int] = {}
        self._last_quote: dict[str, Quote] = {}
        self._last_quote_ms: dict[str, int] = {}
        self._since: dict[str, int] = {}
        self._next_predict: dict[Target, int] = {}
        # (銘柄, 時間幅) -> (有効な時刻の終わり, 建てる向き)
        self._directions: dict[tuple[str, int], tuple[int, int]] = {}
        self._processed: set[str] = set()
        self._pending: list[_Pending] = []
        self._trades: list[led.Trade] = []
        self._pairs: list[Pair] = []
        self._saved_fills: set[str] = set()
        self._saved_trades: set[str] = set()
        self._resume: dict[str, ResumeProgress] = {}
        self._resume_ms = -1
        self._mode_tick_ms = -1
        self._gap_ms = -1
        self._day = 0
        self._started_ms = 0
        self._results_changed = False
        self._evaluating = True
        self._stopping = False

    # {
    #   "責務": {"stopping": "止める手順の途中かを返す"},
    #   "戻り値": {"stopping": "request_stop の後ならTrue"}
    # }
    @property
    def stopping(self) -> bool:
        return self._stopping

    # {
    #   "責務": {"finished": "止める手順が終わったかを返す"},
    #   "戻り値": {"finished": "止める手順の途中で、建玉も確定していない建ての注文もなければTrue"}
    # }
    @property
    def finished(self) -> bool:
        return self._stopping and not self._busy()

    # {
    #   "責務": {"start": "起動時の処理。記録を読み、前回の建玉と照合し、記録の緊急停止を引き継ぐ"},
    #   "処理": [
    #     "記録した予測と結果、取引を読み、結果の出ていない予測を結果待ちに戻す",
    #     "前回公開した仮想の建玉と、今の口座の建玉を照合する。一致しなければ緊急停止にする",
    #     "公開した状態を読めない場合も緊急停止にする",
    #     "モードが緊急停止のままなら(データの異常だけの場合を除き)、新規注文を止める",
    #     "銘柄ごとに、採用した版(同じ銘柄の最初の対象)をモードの記録に固定する",
    #     "最初のスナップショットを公開する"
    #   ],
    #   "引数": {"now_ms": "現在の時刻"},
    #   "戻り値": {"problems": "建玉の不一致の内容。一致していれば空"},
    #   "エラー": {"sqlite3.Error": "記録を読めない(起動しない)"}
    # }
    def start(self, now_ms: int) -> list[str]:
        self._started_ms = now_ms
        self._day = day_of(now_ms)
        self._load_history(now_ms)
        recorded, stops = self._recorded_positions(now_ms)
        problems = self.trader.startup(recorded, stops, now_ms)
        self._adopt_recorded_emergency(now_ms)
        self._fix_versions(now_ms)
        for symbol in self.symbols:
            self._since[symbol] = now_ms - _PRIME_MS
        self._publish(now_ms)
        return problems

    # {
    #   "責務": {"tick": "1回分を進める"},
    #   "処理": [
    #     "運用モードの記録を読み直す(画面が緊急停止を追記するため)",
    #     "画面からの依頼を実行する",
    #     "届いた気配を口座へ渡し、決済の条件を調べ、約定と取引を記録する",
    #     "時間幅が過ぎた予測の結果を記録する",
    #     "新しい予測を記録し、建てる判定をして注文する",
    #     "運用モードの判定を呼ぶ",
    #     "スナップショットを公開する"
    #   ],
    #   "引数": {"now_ms": "現在の時刻"},
    #   "戻り値": []
    # }
    def tick(self, now_ms: int) -> None:
        self._reload_modes()
        self._serve_requests(now_ms)
        self._ingest(now_ms)
        self._resolve_outcomes(now_ms)
        self._predict(now_ms)
        self._manage(now_ms)
        self._judge(now_ms)
        self._publish(now_ms)

    # {
    #   "責務": {"request_stop": "止める手順を始める。新規注文を止め、建玉を決済する"},
    #   "引数": {"now_ms": "現在の時刻"},
    #   "戻り値": [],
    #   "補足": ["建玉が閉じたら finished が真になります。決済は tick の中で続きます"]
    # }
    def request_stop(self, now_ms: int) -> None:
        if not self._stopping:
            self._stopping = True
            self._note(now_ms, "warning", "runtime_stopping", "運転を止めます。建玉を決済します")

    # {
    #   "責務": {"fault": "tick が失敗した時の扱い。新規注文を止める"},
    #   "処理": ["緊急停止にして、記録できれば状態を公開する"],
    #   "引数": {"now_ms": "現在の時刻", "error": "起きた例外"},
    #   "戻り値": [],
    #   "補足": ["建玉は自動で決済しません。損切りは口座側の逆指値が働きます"]
    # }
    def fault(self, now_ms: int, error: Exception) -> None:
        self.trader.emergency_stop(
            "runtime_error", f"運転の処理で異常が起きました: {type(error).__name__}", now_ms
        )
        self._publish(now_ms)

    # {
    #   "責務": {"close": "止まる時の最後の処理。止まったことを通知して、状態を公開する"},
    #   "引数": {"now_ms": "現在の時刻"},
    #   "戻り値": []
    # }
    def close(self, now_ms: int) -> None:
        self._note(now_ms, "warning", "runtime_stopped", "運転を止めました。再起動すると照合します")
        self._publish(now_ms)

    # {
    #   "責務": {"_key_of": "建ての注文の番号から、元の予測の鍵を返す(注文の記録に付ける)"},
    #   "引数": {"client_id": "注文の番号"},
    #   "戻り値": {"key": "予測の鍵。建て以外の注文はNone"}
    # }
    def _key_of(self, client_id: str) -> str | None:
        entry = self._entries.get(client_id)
        return None if entry is None else entry.key

    # {
    #   "責務": {"_busy": "口座に建玉か、結果が確定していない建ての注文があるかを返す"},
    #   "戻り値": {"busy": "あればTrue"}
    # }
    def _busy(self) -> bool:
        return bool(self.account.list_positions() or self._unmapped or self.trader.closing)

    # {
    #   "責務": {"_note": "運転の通知を足す。口座の通知と一緒に画面へ出す"},
    #   "引数": {
    #     "now_ms": "時刻", "level": "warningかcritical", "code": "原因の名前", "message": "文",
    #     "symbol": "銘柄。なければNone"
    #   },
    #   "戻り値": []
    # }
    def _note(
        self, now_ms: int, level: str, code: str, message: str, symbol: str | None = None
    ) -> None:
        self._alerts.append(Alert(now_ms, level, code, message, symbol))
        _logger.warning("%s: %s", code, message)

    # {
    #   "責務": {"_note_once": "同じ原因の通知は、設定の間隔を空けて足す"},
    #   "引数": {"now_ms": "時刻", "code": "原因の名前", "message": "文", "symbol": "銘柄"},
    #   "戻り値": []
    # }
    def _note_once(self, now_ms: int, code: str, message: str, symbol: str | None = None) -> None:
        last = self._last_alert.get(code)
        if last is None or now_ms - last >= self.config.alert_interval_ms:
            self._last_alert[code] = now_ms
            self._note(now_ms, "warning", code, message, symbol)

    # {
    #   "責務": {"_ledger_failed": "記録に失敗した時の扱い。新規注文を止める緊急停止にする"},
    #   "引数": {"now_ms": "時刻", "error": "失敗の内容"},
    #   "戻り値": []
    # }
    def _ledger_failed(self, now_ms: int, error: Exception) -> None:
        _logger.error("記録を保存できません: %s", error)
        self.trader.emergency_stop("ledger_failed", f"記録を保存できません: {error}", now_ms)

    # {
    #   "責務": {"_save": "記録を保存する。失敗したら新規注文を止める"},
    #   "引数": {"records": "記録", "now_ms": "時刻"},
    #   "戻り値": {"ok": "保存できたらTrue"}
    # }
    def _save(self, records: list, now_ms: int) -> bool:
        try:
            save(self.ledger, records)
        except (LedgerWriteError, ValueError, TypeError) as error:
            self._ledger_failed(now_ms, error)
            return False
        return True

    # {
    #   "責務": {"_mode_call": "運用モードの操作を呼ぶ。保存の失敗は緊急停止にする"},
    #   "引数": {"now_ms": "時刻", "call": "引数のない呼び出し"},
    #   "戻り値": {"changes": "保存した変更。失敗したら空"}
    # }
    def _mode_call(self, now_ms: int, call: Callable[[], list[led.ModeChange]]) -> list:
        try:
            return call()
        except LedgerWriteError as error:
            self._ledger_failed(now_ms, error)
        except ModeError as error:
            self._note_once(now_ms, "mode_error", f"運用モードを変えられません: {error}")
        return []

    # {
    #   "責務": {"_reload_modes": "記録から運用モードの状態を読み直す"},
    #   "処理": ["読めない場合は、今の状態を残す"],
    #   "戻り値": []
    # }
    def _reload_modes(self) -> None:
        try:
            self.manager.state = restore(load(self.ledger, led.ModeChange))
        except (sqlite3.Error, KeyError, TypeError, ValueError) as error:
            _logger.warning("運用モードの記録を読み直せません: %s", error)

    # {
    #   "責務": {"_load_history"},
    #   "処理": ["予測、結果、取引を読み、結果待ちと、処理済みの予測の鍵を作る"],
    #   "引数": {"now_ms": "現在の時刻"},
    #   "戻り値": []
    # }
    def _load_history(self, now_ms: int) -> None:
        predictions = load(self.ledger, led.Prediction)
        outcomes = load(self.ledger, led.Outcome)
        self._trades = load(self.ledger, led.Trade)
        self._pairs = join_outcomes(predictions, outcomes)
        self._processed = {made.key for made in predictions}
        done = {outcome.prediction_key for outcome in outcomes}
        for made in predictions:
            due = int(label_end_ms(made.ts_ms, made.horizon_min))
            known = any(made.symbol == target.symbol for target in self.targets)
            if made.key not in done and known and now_ms - due <= self.config.outcome_giveup_ms:
                self._pending.append(_Pending(made, due))

    # {
    #   "責務": {"_recorded_positions"},
    #   "処理": [
    #     "前回公開したスナップショットの仮想の建玉を、記録した建玉にする",
    #     "公開した状態を読めなければ緊急停止にする"
    #   ],
    #   "引数": {"now_ms": "現在の時刻"},
    #   "戻り値": {"found": "(記録した建玉, 建玉の番号ごとの損切りの価格)"}
    # }
    def _recorded_positions(self, now_ms: int) -> tuple[list[Position], dict[str, float]]:
        try:
            found = self.status.snapshot()
        except StatusDataError as error:
            self.trader.emergency_stop(
                "status_unreadable", f"前回の建玉を確認できません: {error}", now_ms
            )
            return [], {}
        if found is None:
            return [], {}
        recorded, stops = [], {}
        for view in found[1].virtual.positions:
            recorded.append(
                Position(
                    view.position_id, view.symbol, view.side, view.units, 0.0, 0, 1.0, 0.0, True
                )
            )
            if view.stop_price is not None:
                stops[view.position_id] = view.stop_price
        return recorded, stops

    # {
    #   "責務": {"_adopt_recorded_emergency"},
    #   "処理": ["記録のモードが緊急停止なら、データの異常だけの場合を除き、新規注文を止める"],
    #   "引数": {"now_ms": "現在の時刻"},
    #   "戻り値": []
    # }
    def _adopt_recorded_emergency(self, now_ms: int) -> None:
        state = self.manager.state
        if state.mode("all") != "emergency":
            return
        codes = state.emergencies[-1].codes if state.emergencies else ()
        blocking = [code for code in codes if code not in DATA_EMERGENCY_CODES]
        if blocking or not codes:
            self.trader.emergency_stop(
                blocking[0] if blocking else "user_stop", "記録に緊急停止が残っています", now_ms
            )

    # {
    #   "責務": {"_fix_versions"},
    #   "処理": [
    #     "銘柄ごとに、最初の対象の版が固定した版と違えば、版の固定を記録する",
    #     "昇格と再開の期間は、この固定の翌取引日から数える。実践中は固定できず、通知する"
    #   ],
    #   "引数": {"now_ms": "現在の時刻"},
    #   "戻り値": [],
    #   "補足": ["同じ銘柄に複数の版を使う時は、最初の版だけを固定します(固定は銘柄ごとに1つ)"]
    # }
    def _fix_versions(self, now_ms: int) -> None:
        first: dict[str, str] = {}
        for target in self.targets:
            first.setdefault(target.symbol, target.version)
        for symbol, version in first.items():
            if self.manager.state.model_of(symbol)[1] != version:
                fix = partial(self.manager.fix_model, version, now_ms, symbol=symbol)
                self._mode_call(now_ms, fix)

    # {
    #   "責務": {"_fetch": "気配を取得する。失敗は通知して空にする"},
    #   "引数": {
    #     "symbol": "銘柄", "start_ms": "開始", "end_ms": "終了(含まない)", "now_ms": "時刻"
    #   },
    #   "戻り値": {"quotes": "気配の一覧"}
    # }
    def _fetch(self, symbol: str, start_ms: int, end_ms: int, now_ms: int) -> list[Quote]:
        try:
            return list(self.providers.fetch_quotes(self.source, symbol, start_ms, end_ms))
        except Exception as error:
            _logger.exception("気配を取得できません")
            self._note_once(now_ms, "quote_fetch_failed", f"気配を取得できません: {error}", symbol)
            return []

    # {
    #   "責務": {"_ingest"},
    #   "処理": [
    #     "銘柄ごとの新しい気配を時刻の順に口座へ渡す",
    #     "建玉か注文があれば窓口の定期の処理を進め、決済の条件を調べる",
    #     "最後に約定と取引を記録する"
    #   ],
    #   "引数": {"now_ms": "現在の時刻"},
    #   "戻り値": []
    # }
    def _ingest(self, now_ms: int) -> None:
        quotes: list[Quote] = []
        for symbol in self.symbols:
            found = self._fetch(symbol, self._since.get(symbol, now_ms), now_ms + 1, now_ms)
            quotes.extend(found)
            if found:
                self._since[symbol] = max(quote.ts_ms for quote in found) + 1
        quotes.sort(key=lambda quote: (quote.ts_ms, quote.symbol))
        for quote in quotes:
            self.account.on_quote(quote)
            self._last_quote[quote.symbol] = quote
            self._last_quote_ms[quote.symbol] = quote.ts_ms
            if self._busy():
                self.trader.step(quote.ts_ms)
                self._map_positions()
                self._check_exits(quote)
        self._flush_account(now_ms)

    # {
    #   "責務": {"_map_positions"},
    #   "処理": ["約定した建ての注文の建玉の番号を、決済と記録の値に対応づける"],
    #   "戻り値": []
    # }
    def _map_positions(self) -> None:
        for client_id in list(self._unmapped):
            order = self.account.get_order(client_id)
            if order is None:
                continue
            if order.position_id is not None and order.state.value == "filled":
                self._by_position[order.position_id] = self._entries[client_id]
                self._unmapped.discard(client_id)
            elif order.state.value in ("rejected", "canceled"):
                self._unmapped.discard(client_id)

    # {
    #   "責務": {"_check_exits"},
    #   "処理": ["気配の銘柄の建玉ごとに、決済の条件を調べ、当てはまれば決済の手順を始める"],
    #   "引数": {"quote": "気配"},
    #   "戻り値": []
    # }
    def _check_exits(self, quote: Quote) -> None:
        closing = self.trader.closing
        for position in self.account.list_positions():
            if position.symbol != quote.symbol or position.position_id in closing:
                continue
            entry = self._by_position.get(position.position_id)
            reason = exit_reason(
                position,
                quote,
                quote.ts_ms,
                stop_price=None if entry is None else entry.stop_price,
                horizon_min=None if entry is None else entry.horizon_min,
                emergency=self.trader.emergency,
            )
            if reason is not None:
                self.trader.request_close(position.position_id, reason, quote.ts_ms)

    # {
    #   "責務": {"_flush_account"},
    #   "処理": [
    #     "まだ記録していない約定と決済した取引を、1回の保存で追記する",
    #     "保存できたら、取引を運用モードの元の値に足す。できなければ次の呼び出しでやり直す"
    #   ],
    #   "引数": {"now_ms": "現在の時刻"},
    #   "戻り値": []
    # }
    def _flush_account(self, now_ms: int) -> None:
        fills = [f for f in self.account.list_fills() if fill_id(f) not in self._saved_fills]
        closed = [t for t in self.account.closed_trades() if trade_id(t) not in self._saved_trades]
        if not fills and not closed:
            return
        asset = asset_of_source(self.source)
        try:
            records = [ledger_fill(item) for item in fills]
            trades = []
            for item in closed:
                entry = self._by_position.get(item.position_id)
                trades.append(
                    ledger_trade(
                        item,
                        asset,
                        None if entry is None else entry.key,
                        None if entry is None else entry.expected_pnl,
                    )
                )
        except ValueError as error:
            self._ledger_failed(now_ms, error)
            return
        if not self._save([*records, *trades], now_ms):
            return
        self._saved_fills.update(fill_id(item) for item in fills)
        self._saved_trades.update(trade_id(item) for item in closed)
        if trades:
            self._trades.extend(trades)
            self._results_changed = True

    # {
    #   "責務": {"_resolve_outcomes"},
    #   "処理": [
    #     "時間幅の終わりを過ぎた予測の、終わりの時刻以前で最後の気配の中値から結果を作る",
    #     "気配がなければ待ち、設定の時間を過ぎたらあきらめる。作れた結果は1回で保存する"
    #   ],
    #   "引数": {"now_ms": "現在の時刻"},
    #   "戻り値": []
    # }
    def _resolve_outcomes(self, now_ms: int) -> None:
        outcomes, resolved = [], []
        for item in self._pending:
            if now_ms < item.due_ms:
                continue
            found = self._fetch(
                item.made.symbol,
                item.due_ms - self.config.outcome_lookback_ms,
                item.due_ms + 1,
                now_ms,
            )
            if found:
                last = max(found, key=lambda quote: quote.ts_ms)
                mid = (float(last.bid) + float(last.ask)) / 2
                outcomes.append(led.judge_outcome(item.made, mid, now_ms))
                resolved.append(item)
            elif now_ms - item.due_ms > self.config.outcome_giveup_ms:
                resolved.append(item)
                self._note_once(now_ms, "outcome_lost", f"予測の結果を作れません: {item.made.key}")
        if not resolved:
            return
        if outcomes and not self._save(outcomes, now_ms):
            return
        self._pending = [item for item in self._pending if item not in resolved]
        by_key = {item.made.key: item.made for item in resolved}
        self._pairs.extend((by_key[o.prediction_key], o) for o in outcomes)
        if outcomes:
            self._results_changed = True

    # {
    #   "責務": {"_predict"},
    #   "処理": [
    #     "対象ごとに、次の時刻になっていれば予測を作る(作れなければ1分後に再び試す)",
    #     "処理済みの予測と、価格が古い間の予測は除く",
    #     "同じ時刻の予測をまとめて、記録と判定に渡す"
    #   ],
    #   "引数": {"now_ms": "現在の時刻"},
    #   "戻り値": []
    # }
    def _predict(self, now_ms: int) -> None:
        batch: list[Candidate] = []
        for target in self.targets:
            if now_ms < self._next_predict.get(target, 0):
                continue
            self._next_predict[target] = (now_ms // MINUTE_MS + 1) * MINUTE_MS
            try:
                prediction = self.providers.predict(target, now_ms)
            except Exception as error:
                _logger.exception("予測を作れません: %s", target.version)
                self._note_once(
                    now_ms,
                    "predict_failed",
                    f"予測を作れません: {type(error).__name__}: {error}",
                    target.symbol,
                )
                continue
            if prediction is None:
                continue
            key = led.prediction_key(
                prediction.ts_ms, target.symbol, target.horizon_min, target.version
            )
            if key in self._processed:
                continue
            quote = self._last_quote.get(target.symbol)
            if quote is None or now_ms - quote.ts_ms > _STALE_QUOTE_MS:
                self._note_once(
                    now_ms, "quote_stale", "価格が古いため予測を処理しません", target.symbol
                )
                continue
            mid = (float(quote.bid) + float(quote.ask)) / 2
            try:
                made = ledger_prediction(target, prediction, mid, float(quote.ask - quote.bid))
            except ValueError as error:
                self._processed.add(key)
                self._note_once(now_ms, "prediction_invalid", f"予測を記録できません: {error}")
                continue
            self._processed.add(key)
            self._next_predict[target] = max(
                self._next_predict[target], prediction.ts_ms + target.step_min * MINUTE_MS
            )
            batch.append(Candidate(target, prediction, made, quote))
        if batch:
            self._decide(batch, now_ms)

    # {
    #   "責務": {"_decide"},
    #   "処理": [
    #     "予測を保存する。保存できなければ、建てずに緊急停止にする",
    #     "建てる判定をして、仮想口座へ注文を送る。モードが許さない注文は送らない",
    #     "予測ごとの判定(建てたか、理由)を保存し、結果待ちに加える"
    #   ],
    #   "引数": {"batch": "同じ時刻の予測", "now_ms": "現在の時刻"},
    #   "戻り値": []
    # }
    def _decide(self, batch: list[Candidate], now_ms: int) -> None:
        if not self._save([item.made for item in batch], now_ms):
            return
        for item in batch:
            self._pending.append(
                _Pending(item.made, int(label_end_ms(item.made.ts_ms, item.made.horizon_min)))
            )
            self._directions[(item.target.symbol, item.target.horizon_min)] = (
                now_ms + item.target.horizon_min * MINUTE_MS,
                item.prediction.entry,
            )
        plans = plan_entries(batch, self._context(now_ms), self.config, self.providers)
        decisions = []
        for plan in plans:
            reason, entered = plan.reason, False
            if plan.request is not None and plan.stop_price is not None:
                self._entries[plan.request.client_id] = _Entry(
                    plan.candidate.made.key,
                    plan.stop_price,
                    plan.candidate.target.horizon_min,
                    plan.expected_pnl,
                )
                result = guarded_submit(
                    self.manager, self.trader, plan.request, plan.stop_price, "virtual"
                )
                entered = result.reason == "ok"
                reason = result.reason
                if entered:
                    self._unmapped.add(plan.request.client_id)
                else:
                    del self._entries[plan.request.client_id]
            decisions.append(
                led.Decision(plan.candidate.made.key, "virtual", now_ms, entered, reason or "ok")
            )
        self._save(decisions, now_ms)

    # {
    #   "責務": {"_context"},
    #   "処理": ["判定に使う口座の状態と、同じ銘柄の他の時間幅の向きを集める"],
    #   "引数": {"now_ms": "現在の時刻"},
    #   "戻り値": {"context": "判定の時点の状態"}
    # }
    def _context(self, now_ms: int) -> EntryContext:
        positions = self.account.list_positions()
        open_symbols = {position.symbol for position in positions}
        open_symbols.update(
            order.symbol
            for order in self.trader.orders
            if order.purpose == "entry" and order.state in UNSETTLED_STATES
        )
        others: dict[tuple[str, int], tuple[int, ...]] = {}
        for symbol, horizon in self._directions:
            others[(symbol, horizon)] = tuple(
                direction
                for (other_symbol, other_horizon), (until, direction) in self._directions.items()
                if other_symbol == symbol and other_horizon != horizon and until > now_ms
            )
        return EntryContext(
            ts_ms=now_ms,
            balance=self.account.get_balance(),
            realized_today=self.account.realized_pnl(now_ms),
            positions=positions,
            stop_of={
                position.position_id: self._by_position[position.position_id].stop_price
                for position in positions
                if position.position_id in self._by_position
            },
            open_symbols=frozenset(open_symbols),
            others=others,
            stopped=self.trader.emergency or not self._evaluating or self._stopping,
        )

    # {
    #   "責務": {"_manage"},
    #   "処理": [
    #     "窓口の定期の処理を進める",
    #     "止める手順の間は、建玉の決済を始める",
    #     "約定と取引を記録する"
    #   ],
    #   "引数": {"now_ms": "現在の時刻"},
    #   "戻り値": []
    # }
    def _manage(self, now_ms: int) -> None:
        self.trader.step(now_ms)
        self._map_positions()
        if self._stopping and self.account.list_positions():
            self.trader.close_all("shutdown", now_ms)
        self._flush_account(now_ms)

    # {
    #   "責務": {"_mode_data"},
    #   "戻り値": {"data": "運用モードが読む、取引と予測の結果と、市場が開いた取引日を返す関数"}
    # }
    def _mode_data(self) -> ModeData:
        return ModeData(self._trades, self._pairs, self._open_days)

    # {
    #   "責務": {"_judge"},
    #   "処理": [
    #     "評価を止めていなければ、結果が出た時の on_result、一定の間隔の on_tick、",
    #     "日本時間7時を過ぎた時の on_day_end を呼ぶ",
    #     "価格が届かない異常を調べ、窓口の緊急停止をモードの記録に取り込む"
    #   ],
    #   "引数": {"now_ms": "現在の時刻"},
    #   "戻り値": []
    # }
    def _judge(self, now_ms: int) -> None:
        if self._evaluating:
            data = self._mode_data()
            if self._results_changed:
                self._results_changed = False
                self._mode_call(now_ms, lambda: self.manager.on_result(now_ms, data))
            if now_ms - self._mode_tick_ms >= self.config.mode_interval_ms:
                self._mode_tick_ms = now_ms
                balance = self.account.get_balance()
                unrealized = {"virtual": balance.equity - balance.cash, "real": 0.0}
                self._mode_call(now_ms, lambda: self.manager.on_tick(now_ms, data, unrealized))
            today = day_of(now_ms)
            if today > self._day:
                self._day = today
                boundary = today * _DAY_MS - _DAY_SHIFT_MS
                self._mode_call(now_ms, lambda: self.manager.on_day_end(boundary, data))
        if now_ms - self._gap_ms >= _GAP_CHECK_MS:
            self._gap_ms = now_ms
            open_at = self._is_open
            for symbol in self.symbols:
                last = self._last_quote_ms.get(symbol, self._started_ms)
                check = partial(
                    self.manager.check_price_gap, symbol, self.source, last, now_ms, open_at
                )
                self._mode_call(now_ms, check)
        self._mode_call(now_ms, lambda: self.manager.sync_emergency(self.trader, now_ms))

    # {
    #   "責務": {"_is_open": "時刻に、取得元の市場が開いているかを返す"},
    #   "引数": {"ts_ms": "時刻"},
    #   "戻り値": {"open": "開いていればTrue"}
    # }
    def _is_open(self, ts_ms: int) -> bool:
        return is_open(self.source, ts_ms, self.config.fx_holidays)

    # {
    #   "責務": {"_serve_requests"},
    #   "処理": ["画面の依頼を受け取り、実行して、結果を書く。実行の失敗は結果に書く"],
    #   "引数": {"now_ms": "現在の時刻"},
    #   "戻り値": []
    # }
    def _serve_requests(self, now_ms: int) -> None:
        try:
            requests = self.status.claim(now_ms)
        except sqlite3.Error as error:
            _logger.warning("画面の依頼を読めません: %s", error)
            return
        for request in requests:
            try:
                ok, message = self._execute(request, now_ms)
            except Exception as error:
                _logger.exception("依頼を実行できません: %s", request.kind)
                ok, message = False, f"実行に失敗しました: {type(error).__name__}: {error}"
            try:
                self.status.finish(request.id, ok, message, now_ms)
            except sqlite3.Error as error:
                _logger.warning("依頼の結果を書けません: %s", error)

    # {
    #   "責務": {"_execute"},
    #   "処理": [
    #     "emergency_stop: 新規注文を止め、建玉の決済を始める(仮想口座だけなので閉じる)",
    #     "close_all: 建玉の決済を始める。release_emergency: 窓口の緊急停止を解除する",
    #     "approve: 運用モードの承認。evaluation_stop と evaluation_start: 評価の停止と再開",
    #     "export_review と知らない依頼は失敗にする"
    #   ],
    #   "引数": {"request": "依頼", "now_ms": "現在の時刻"},
    #   "戻り値": {"result": "(成功か, 結果の文)"}
    # }
    def _execute(self, request: Request, now_ms: int) -> tuple[bool, str]:
        kind = request.kind
        if kind == "emergency_stop":
            if self.manager.mode("all") != "emergency":
                self._mode_call(now_ms, lambda: self.manager.user_stop(now_ms))
            self.trader.emergency_stop("user_stop", "利用者の緊急停止の操作", now_ms)
            ids = self.trader.close_all("user", now_ms)
            self._flush_account(now_ms)
            return True, f"新規の注文を止めました。建玉{len(ids)}件の決済を始めました"
        if kind == "close_all":
            ids = self.trader.close_all("user", now_ms)
            self._flush_account(now_ms)
            return True, f"建玉{len(ids)}件の決済を始めました"
        if kind == "release_emergency":
            if self.manager.mode("all") == "emergency":
                self._mode_call(now_ms, lambda: self.manager.release_emergency(now_ms))
            self.trader.release_emergency(now_ms)
            return True, "緊急停止を解除しました。評価モードで再開します"
        if kind == "approve":
            return self._approve(str(request.params.get("scope", "")), now_ms)
        if kind in ("evaluation_stop", "evaluation_start"):
            self._evaluating = kind == "evaluation_start"
            return True, "評価を再開しました" if self._evaluating else "評価を止めました"
        if kind == "export_review":
            return False, "調査用の資料の出力は未実装です"
        return False, f"知らない操作です: {kind}"

    # {
    #   "責務": {"_approve"},
    #   "処理": ["全体か銘柄の承認を運用モードに頼む。条件を満たさなければ理由を返す"],
    #   "引数": {"scope": "allか銘柄", "now_ms": "現在の時刻"},
    #   "戻り値": {"result": "(成功か, 結果の文)"}
    # }
    def _approve(self, scope: str, now_ms: int) -> tuple[bool, str]:
        try:
            if scope == "all":
                self.manager.approve_global(now_ms)
            else:
                self.manager.approve_symbol(scope, now_ms, self._mode_data())
        except ModeError as error:
            return False, str(error)
        except LedgerWriteError as error:
            self._ledger_failed(now_ms, error)
            return False, f"記録に書けませんでした: {error}"
        return True, f"{scope}を実践にしました"

    # {
    #   "責務": {"_publish"},
    #   "処理": ["スナップショットを作って公開する。保存できなくても取引は止めない"],
    #   "引数": {"now_ms": "現在の時刻"},
    #   "戻り値": []
    # }
    def _publish(self, now_ms: int) -> None:
        try:
            self.status.publish(self._snapshot(now_ms), now_ms)
        except sqlite3.Error as error:
            _logger.warning("状態を公開できません: %s", error)

    # {
    #   "責務": {"_snapshot"},
    #   "処理": [
    #     "口座の残高と建玉、銘柄の価格と再開の基準の達成状況、異常の一覧を、画面の型にする"
    #   ],
    #   "引数": {"now_ms": "現在の時刻"},
    #   "戻り値": {"snapshot": "スナップショット"}
    # }
    def _snapshot(self, now_ms: int) -> Snapshot:
        positions = self.account.list_positions()
        marks = {
            symbol: (float(quote.bid) + float(quote.ask)) / 2
            for symbol, quote in self._last_quote.items()
        }
        stops, exits = {}, {}
        for position in positions:
            entry = self._by_position.get(position.position_id)
            if entry is None:
                continue
            stops[position.position_id] = entry.stop_price
            exits[position.position_id] = min(
                int(next_close_all(position.entry_ms)),
                position.entry_ms + entry.horizon_min * MINUTE_MS,
            )
        virtual = account_from_trading(self.account.get_balance(), positions, marks, stops, exits)
        self._refresh_resume(now_ms)
        symbols = tuple(
            SymbolSnapshot(
                symbol,
                marks.get(symbol),
                self._last_quote_ms.get(symbol),
                self._resume.get(symbol),
            )
            for symbol in self.symbols
        )
        alerts = sorted([*self.trader.alerts, *self._alerts], key=lambda alert: alert.ts_ms)
        shown = tuple(
            AlertView(alert.ts_ms, alert.level, alert.code, alert.message, alert.symbol)
            for alert in alerts[-_ALERT_LIMIT:]
        )
        return Snapshot(
            virtual=virtual,
            symbols=symbols,
            alerts=shown,
            last_quote_ms=max(self._last_quote_ms.values(), default=None),
            needs_review=any(self.manager.state.in_review(s) for s in ("all", *self.symbols)),
            evaluation_running=self._evaluating,
        )

    # {
    #   "責務": {"_refresh_resume"},
    #   "処理": ["一定の間隔で、評価の銘柄の再開の基準の達成状況を作り直す。作れなければ空"],
    #   "引数": {"now_ms": "現在の時刻"},
    #   "戻り値": []
    # }
    def _refresh_resume(self, now_ms: int) -> None:
        if now_ms - self._resume_ms < self.config.resume_interval_ms:
            return
        self._resume_ms = now_ms
        try:
            found = self.manager.candidates(now_ms, self._mode_data())
        except Exception:
            _logger.exception("再開の基準を計算できません")
            self._resume = {}
            return
        self._resume = {
            symbol: ResumeProgress(item.days, item.requirement[0], item.trades, item.requirement[1])
            for symbol, item in found.items()
        }


# {
#   "責務": {"run_loop": "運転を一定の間隔で進め、停止の指示で建玉を決済してから止まる"},
#   "処理": [
#     "停止の指示があれば、止める手順を始める",
#     "tick を呼ぶ。失敗したら緊急停止にして続ける。続けて失敗が上限に達したら終わる",
#     "止める手順が終わるか、待ちの上限に達したら終わる"
#   ],
#   "引数": {
#     "runtime": "運転", "clock": "現在の時刻を返す関数", "sleep": "待つ関数",
#     "tick_s": "tick の間隔(秒)", "should_stop": "停止の指示があればTrueを返す関数",
#     "max_faults": "続けて失敗してよい回数", "drain_s": "止める手順を待つ上限(秒)",
#     "max_ticks": "tick の回数の上限(テスト用)。Noneは無制限"
#   },
#   "戻り値": {"ticks": "tick を呼んだ回数"},
#   "エラー": {"Exception": "続けて失敗が上限に達した時の最後の例外"}
# }
def run_loop(
    runtime: Runtime,
    clock: Callable[[], int],
    sleep: Callable[[float], None],
    *,
    tick_s: float = 1.0,
    should_stop: Callable[[], bool] = lambda: False,
    max_faults: int = 5,
    drain_s: float = 60.0,
    max_ticks: int | None = None,
) -> int:
    ticks = faults = 0
    stop_ms = 0
    while max_ticks is None or ticks < max_ticks:
        now = clock()
        if should_stop() and not runtime.stopping:
            runtime.request_stop(now)
            stop_ms = now
        try:
            runtime.tick(now)
            faults = 0
        except Exception as error:
            _logger.exception("運転の処理が失敗しました")
            faults += 1
            runtime.fault(now, error)
            if faults >= max_faults:
                raise
        ticks += 1
        if runtime.stopping and (runtime.finished or now - stop_ms >= drain_s * 1000):
            break
        sleep(tick_s)
    runtime.close(clock())
    return ticks
