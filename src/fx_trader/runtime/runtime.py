# {
#   "責務": {
#     "runtime.runtime": "価格の到着から予測、注文、決済、記録、モード判定、画面の公開を通す運転"
#   },
#   "補足": [
#     "実際の業者へは注文を送りません。口座は仮想口座(VirtualAccount)だけです",
#     "仮想口座は複数持てます。口座(AccountSlot)ごとに、資金、建玉、損益、注文の状態、",
#     "取引の窓口(Trader)、運用モード(ModeManager)、リスクの上限を分けます。",
#     "指定がなければ、識別子mainの1口座で、これまでと同じに動きます",
#     "予測の取得と価格の読み込みは、口座で共有します。同じ対象と時刻の予測は1回だけ呼びます",
#     "「同じ銘柄に建玉1つ」の制限は、口座の中だけです。別の口座は同じ銘柄に別々に建てられます",
#     "口座の売買の方針は、model(採用した版の予測で建てる)と、",
#     "external(戦略のオブジェクトが建てる向きを返す)です",
#     "時刻と価格と予測は、Providersと tick の引数で受け取ります。",
#     "テストは合成の値で数日を高速に回します",
#     "tick を一定の間隔(1秒)で呼びます。1回の tick で、価格、画面の依頼、予測の結果、新しい予測、",
#     "運用モード、画面のスナップショットの順に、全口座を処理します",
#     "記録(ledger)の保存に失敗したら、全口座の新規注文を止める緊急停止にします。",
#     "運転の失敗も全口座を止めます。口座の緊急停止と停止ルールは、その口座だけです。",
#     "解除は利用者の操作だけです",
#     "建玉の決済(損切り、時間幅、全決済)は止めません。",
#     "決済の約定と取引の記録は、保存できるまで再試行します",
#     "仮想口座はメモリだけにあります。再起動で建玉は残らないので、",
#     "起動時に前回公開した口座ごとの建玉と照合します"
#   ]
# }
import logging
import sqlite3
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path

from fx_trader.ledger import records as led
from fx_trader.ledger.analytics import Pair, by_account, join_outcomes
from fx_trader.ledger.journal import LedgerWriteError, load, save
from fx_trader.market_hours import is_open
from fx_trader.models import MINUTE_MS, Quote
from fx_trader.modes.gate import advance_revocations, confirm_revoked, guarded_submit
from fx_trader.modes.manager import ModeError, ModeManager
from fx_trader.modes.market_days import market_open_days
from fx_trader.modes.promotion import CHECKS, STRICT_CHECKS, ModeData
from fx_trader.modes.promotion_ledger import LedgerError as PromotionLedgerError
from fx_trader.modes.promotion_ledger import PromotionLedger, build_mode_data
from fx_trader.modes.rules import day_of
from fx_trader.modes.state import DATA_EMERGENCY_CODES, changes_for, restore
from fx_trader.modes.status import REVOKE_TEXT
from fx_trader.predict.backtest import Costs
from fx_trader.predict.models import Prediction as ModelPrediction
from fx_trader.predict.sessions import label_end_ms, next_close_all
from fx_trader.runtime.accounts import (
    AccountSpec,
    ExternalStrategy,
    StrategyView,
    default_accounts,
)
from fx_trader.runtime.convert import (
    LedgerOrderJournal,
    asset_of_source,
    fill_id,
    ledger_fill,
    ledger_prediction,
    ledger_trade,
    trade_id,
)
from fx_trader.runtime.entry import Candidate, EntryContext, PendingEntry, plan_entries
from fx_trader.runtime.live_wire import LiveSettings, wire_live
from fx_trader.runtime.paper_account_trades import PaperTradesError, load_paper_trades
from fx_trader.runtime.types import Providers, RuntimeConfig, Target
from fx_trader.status.snapshot import (
    AccountDetail,
    AccountSnapshot,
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
from fx_trader.trading.risk import RiskConfig, exit_reason
from fx_trader.trading.trader import Trader
from fx_trader.trading.virtual import VirtualAccount, VirtualConfig

__all__ = ["AccountSlot", "Providers", "Runtime", "RuntimeConfig", "Target", "run_loop"]

_logger = logging.getLogger("fx_trader")
_DAY_MS = 24 * 3_600_000
# 取引日の番号から、その日の始め(日本時間7時)への差
_DAY_SHIFT_MS = 2 * 3_600_000
# 起動した時に、さかのぼって読む気配の長さ。直近の価格を知るため
_PRIME_MS = 5 * MINUTE_MS
# 最後の価格がこれより古ければ、予測を処理しない(中値を決められないため)
_STALE_QUOTE_MS = 2 * MINUTE_MS
# 仮想口座の成行が約定するまでの遅れ(ミリ秒)。注文のAPIの往復の仮定で、実測するまで500にする
# (以前は0で、ペーパー取引の成績が実際より良く出ていた。2026-12-02)
PAPER_LATENCY_MS = 500
# 画面の異常の一覧に出す件数
_ALERT_LIMIT = 20
# 気配が届かない異常を調べる間隔
_GAP_CHECK_MS = MINUTE_MS
# 外部の戦略の予測の自信。どちらとも言えない値(戦略は自信を持たない)
_EXTERNAL_CONFIDENCE = 0.5
# 利用者の解除の操作が要る、実口座を止めた理由
_LIVE_STOP_REASONS = ("reconcile_mismatch", "reconcile_failed", "real_stopped")
# 版が無い間に画面の異常の一覧へ出す文
_NO_VERSIONS = "採用された予想の組み合わせが無いため、取引は0件です(承認と停止は受け付けます)"


# {
#   "責務": {"_unmet_names": "判定の結果から、満たしていない基準の名前を判定の順に集める"},
#   "処理": ["CHECKSとSTRICT_CHECKSの順に、判定が偽の名前だけを残す"],
#   "引数": {"checks": "基準の名前から真偽への辞書"},
#   "戻り値": {"names": "満たしていない基準の名前の並び"}
# }
def _unmet_names(checks: dict[str, bool]) -> tuple[str, ...]:
    # candidatesは昇格の基準(strict。C1〜C10を含む)で判定するため、判定の名前はすべて数える
    return tuple(name for name in (*CHECKS, *STRICT_CHECKS) if name in checks and not checks[name])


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
#     "expected_pnl": "建てた時に予想した利益(円)",
#     "margin": "割り当てた証拠金(円)。約定を待つ間、使える額から引く",
#     "loss": "損切りの時の損失の見込み(円)。約定を待つ間、同時の損失に数える"
#   }
# }
@dataclass(frozen=True)
class _Entry:
    key: str
    stop_price: float
    horizon_min: int
    expected_pnl: float
    margin: float = 0.0
    loss: float = 0.0


# {
#   "責務": {"AccountSlot": "仮想口座1つの状態を持つ。口座どうしは何も共有しない"},
#   "フィールド": {
#     "account_id": "口座の識別子", "spec": "口座の設定", "policy": "売買の方針",
#     "strategy": "外部の戦略。modelならNone", "targets": "この口座が使う対象",
#     "symbols": "この口座が扱う銘柄", "risk": "この口座のリスクの設定",
#     "config": "この口座の運転の設定(リスクと運用モードの基準予算は口座の資金)",
#     "account": "仮想口座", "trader": "注文の窓口", "manager": "運用モードの管理",
#     "trades": "記録した取引", "pairs": "予測と結果の組", "evaluating": "評価を動かしているか"
#   }
# }
class AccountSlot:
    # {
    #   "責務": {"__init__": "口座の設定から、仮想口座、注文の窓口、運用モードの管理を作る"},
    #   "引数": {
    #     "listed": "版が無い間に、運用モードの管理が扱う銘柄",
    #     "ledger": "記録の保存先", "config": "全体の設定", "source": "気配の取得元",
    #     "spec": "口座の設定", "targets": "この口座が使う対象",
    #     "strategy": "外部の戦略。なければNone", "rate": "円の値の関数"
    #   },
    #   "戻り値": [],
    #   "エラー": {"ConfigError": "リスクの上書きが範囲の外"}
    # }
    def __init__(
        self,
        ledger: Store,
        config: RuntimeConfig,
        source: str,
        spec: AccountSpec,
        targets: Sequence[Target],
        strategy: ExternalStrategy | None,
        rate,
        listed: Sequence[str] = (),
    ) -> None:
        self.account_id = spec.account_id
        self.spec = spec
        self.policy = spec.policy
        self.strategy = strategy
        self.targets = tuple(targets)
        self.symbols = tuple(dict.fromkeys(target.symbol for target in targets))
        self.risk: RiskConfig = spec.risk_config(config.risk)
        modes = config.modes
        if self.risk.budget_yen != config.risk.budget_yen:
            modes = replace(modes, budget_yen=self.risk.budget_yen)
        self.config = replace(config, risk=self.risk, modes=modes)
        costs = Costs(config.predict.fee_rates[source], config.predict.slippage_spreads)
        self.account = VirtualAccount(
            source,
            self.risk.budget_yen,
            VirtualConfig(costs, latency_ms=PAPER_LATENCY_MS),
            rate=rate,
        )
        self.entries: dict[str, _Entry] = {}
        self.by_position: dict[str, _Entry] = {}
        # 建てた注文のうち、まだ建玉の番号を対応づけていないもの
        self.unmapped: set[str] = set()
        journal = LedgerOrderJournal(
            ledger, lambda symbol: asset_of_source(source), self.key_of, self.account_id
        )
        self.trader = Trader(self.account, journal)
        self.manager = ModeManager.open(ledger, modes, self.symbols or listed, self.account_id)
        # (銘柄, 時間幅) -> (有効な時刻の終わり, 建てる向き)
        self.directions: dict[tuple[str, int], tuple[int, int]] = {}
        self.processed: set[str] = set()
        self.pending: list[_Pending] = []
        self.trades: list[led.Trade] = []
        self.pairs: list[Pair] = []
        self.saved_fills: set[str] = set()
        self.saved_trades: set[str] = set()
        self.resume: dict[str, ResumeProgress] = {}
        self.resume_ms = -1
        self.mode_tick_ms = -1
        self.gap_ms = -1
        self.day = 0
        self.results_changed = False
        self.evaluating = True

    # {
    #   "責務": {"key_of": "建ての注文の番号から、元の予測の鍵を返す(注文の記録に付ける)"},
    #   "引数": {"client_id": "注文の番号"},
    #   "戻り値": {"key": "予測の鍵。建て以外の注文はNone"}
    # }
    def key_of(self, client_id: str) -> str | None:
        entry = self.entries.get(client_id)
        return None if entry is None else entry.key

    # {
    #   "責務": {"busy": "口座に建玉か、結果が確定していない建ての注文があるかを返す"},
    #   "戻り値": {"busy": "あればTrue"}
    # }
    def busy(self) -> bool:
        return bool(self.account.list_positions() or self.unmapped or self.trader.closing)

    # {
    #   "責務": {"label": "通知に付ける口座の名前を返す"},
    #   "戻り値": {"label": "mainは空、他は[識別子]と空白"}
    # }
    def label(self) -> str:
        return "" if self.account_id == led.ACCOUNT_MAIN else f"[{self.account_id}] "


# {
#   "責務": {"Runtime": "仮想口座の運転を持ち、tick で1回分を進める"},
#   "フィールド": {
#     "slots": "口座の識別子から口座の状態への辞書(設定の順)",
#     "targets": "採用した版の対象", "source": "気配の取得元(1回の運転で1つだけ)",
#     "idle": "採用した版が無く、取引をしない運転ならTrue"
#   },
#   "エラー": {
#     "ValueError": "対象がない、取得元が複数、手数料の設定がない、口座の識別子の重複、",
#     "ValueError(続き)": "戦略のない外部の口座、口座のない戦略、使う版がない"
#   }
# }
class Runtime:
    # {
    #   "責務": {"__init__": "口座ごとの仮想口座、注文の窓口、運用モードの管理を作る"},
    #   "引数": {
    #     "ledger": "記録の保存先", "status": "状態の保存先", "config": "設定",
    #     "targets": "対象の一覧", "providers": "差し替える部品",
    #     "accounts": "口座の設定の一覧。Noneは識別子mainの1口座",
    #     "strategies": "口座の識別子から外部の戦略への辞書",
    #     "promotion": "昇格の登録台帳(試行、確認期間)。Noneなら台帳を使わず、C6とC9は欠損になる",
    #     "model_ids": "運用の版の名前から台帳の版IDへの対応。無い版は確認期間を引けない",
    #     "paper_db": "paperの仮想取引の記録の場所。NoneならC7は欠損になる",
    #     "source": "版が無い時の取得元。対象がある時は使わない",
    #     "listed_symbols": "版が無い時に、承認と画面の対象にする銘柄",
    #     "live": "実口座の組み立ての設定。Noneなら組み立てを試さない"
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
        accounts: Sequence[AccountSpec] | None = None,
        strategies: Mapping[str, ExternalStrategy] | None = None,
        promotion: PromotionLedger | None = None,
        model_ids: Mapping[str, str] | None = None,
        paper_db: Path | None = None,
        source: str | None = None,
        listed_symbols: Sequence[str] = (),
        live: LiveSettings | None = None,
    ) -> None:
        # 版が無い時は、取得元を指定した場合だけ、取引をしない運転にする
        self.idle = not targets
        if self.idle and source is None:
            raise ValueError("対象がありません")
        sources = {target.source for target in targets} or {source}
        if len(sources) != 1:
            raise ValueError(f"取得元は1つだけにします: {sorted(sources)}")
        (self.source,) = sources
        if self.source not in config.predict.fee_rates:
            raise ValueError(f"手数料の設定がありません: {self.source}")
        self.ledger = ledger
        # 実口座の trader。実の業者への接続がない間はNone。承認の取り消しで未約定注文を消すのに使う
        self.real_trader: Trader | None = None
        # 実口座の組み立ての設定と結果。live_trader は運転の建てに使わない(門の経路は別)
        self.live = live
        self.live_trader: Trader | None = None
        self.live_reason: str | None = None
        self.promotion = promotion
        self.model_ids: dict[str, str] = dict(model_ids or {})
        self.paper_db = paper_db
        self._paper_error: str | None = None
        self.status = status
        self.config = config
        self.providers = providers
        self.targets = tuple(targets)
        self.symbols = tuple(dict.fromkeys(target.symbol for target in targets))
        self._listed = self.symbols or tuple(dict.fromkeys(listed_symbols))
        specs = tuple(accounts) if accounts else default_accounts()
        given = dict(strategies or {})
        self.slots: dict[str, AccountSlot] = {}
        for spec in specs:
            if spec.account_id in self.slots:
                raise ValueError(f"口座の識別子が重なっています: {spec.account_id}")
            self.slots[spec.account_id] = AccountSlot(
                ledger,
                config,
                self.source,
                spec,
                self._targets_of(spec),
                given.get(spec.account_id) if spec.policy == "external" else None,
                providers.rate,
                self._listed,
            )
            if spec.policy == "external" and spec.account_id not in given and not self.idle:
                raise ValueError(f"{spec.account_id}: 方針externalの口座に戦略がありません")
        unknown = set(given) - set(self.slots)
        if unknown:
            raise ValueError(f"戦略を渡した口座がありません: {sorted(unknown)}")
        self.account_ids = tuple(self.slots)
        self._main = self.slots.get(led.ACCOUNT_MAIN) or next(iter(self.slots.values()))
        # 対象ごとの、その対象を使う口座
        self._users: dict[Target, list[AccountSlot]] = {
            target: [slot for slot in self.slots.values() if target in slot.targets]
            for target in self.targets
        }
        self._open_days = market_open_days(
            dict.fromkeys(self.symbols, self.source), config.fx_holidays
        )
        self._alerts: list[Alert] = []
        self._last_alert: dict[str, int] = {}
        self._last_quote: dict[str, Quote] = {}
        self._last_quote_ms: dict[str, int] = {}
        self._since: dict[str, int] = {}
        self._next_predict: dict[Target, int] = {}
        self._outcome_quotes: dict[tuple[str, int, int], list[Quote]] = {}
        self._started_ms = 0
        self._stopping = False

    # {
    #   "責務": {"_targets_of": "口座が使う対象を返す"},
    #   "処理": ["版が無い運転は空。版の指定がなければ全部、あればその版の対象だけ"],
    #   "引数": {"spec": "口座の設定"},
    #   "戻り値": {"targets": "対象の一覧"},
    #   "エラー": {"ValueError": "指定した版がない"}
    # }
    def _targets_of(self, spec: AccountSpec) -> tuple[Target, ...]:
        if self.idle or not spec.versions:
            return self.targets
        known = {target.version for target in self.targets}
        missing = [name for name in spec.versions if name not in known]
        if missing:
            raise ValueError(f"{spec.account_id}: 版がありません: {missing}")
        return tuple(target for target in self.targets if target.version in spec.versions)

    # {
    #   "責務": {"account"},
    #   "戻り値": {"account": "mainの口座(なければ最初の口座)の仮想口座。互換のための別名"}
    # }
    @property
    def account(self) -> VirtualAccount:
        return self._main.account

    # {
    #   "責務": {"trader"},
    #   "戻り値": {"trader": "mainの口座(なければ最初の口座)の注文の窓口。互換のための別名"}
    # }
    @property
    def trader(self) -> Trader:
        return self._main.trader

    # {
    #   "責務": {"manager"},
    #   "戻り値": {"manager": "mainの口座(なければ最初の口座)の運用モードの管理。互換のための別名"}
    # }
    @property
    def manager(self) -> ModeManager:
        return self._main.manager

    # {
    #   "責務": {"stopping": "止める手順の途中かを返す"},
    #   "戻り値": {"stopping": "request_stop の後ならTrue"}
    # }
    @property
    def stopping(self) -> bool:
        return self._stopping

    # {
    #   "責務": {"finished": "止める手順が終わったかを返す"},
    #   "戻り値": {
    #     "finished": "止める手順の途中で、どの口座にも建玉も確定していない建ての注文もなければTrue"
    #   }
    # }
    @property
    def finished(self) -> bool:
        return self._stopping and not any(slot.busy() for slot in self.slots.values())

    # {
    #   "責務": {"start": "起動時の処理。記録を読み、前回の建玉と照合し、記録の緊急停止を引き継ぐ"},
    #   "処理": [
    #     "記録した予測と結果、取引を口座ごとに読み、結果の出ていない予測を結果待ちに戻す",
    #     "前回公開した口座ごとの仮想の建玉と、今の口座の建玉を照合する。",
    #     "一致しない口座は緊急停止にする",
    #     "公開した状態を読めない場合は、全口座を緊急停止にする",
    #     "口座のモードが緊急停止のままなら、その口座の新規注文を止める。",
    #     "ただし、データの異常だけの場合を除く",
    #     "銘柄ごとに、採用した版(同じ銘柄の最初の対象)を口座のモードの記録に固定する",
    #     "最初のスナップショットを公開する"
    #   ],
    #   "引数": {"now_ms": "現在の時刻"},
    #   "戻り値": {"problems": "建玉の不一致の内容。一致していれば空"},
    #   "エラー": {"sqlite3.Error": "記録を読めない(起動しない)"}
    # }
    def start(self, now_ms: int) -> list[str]:
        self._started_ms = now_ms
        day = day_of(now_ms)
        self._load_history(now_ms)
        published = self._published(now_ms)
        problems: list[str] = []
        for slot in self.slots.values():
            slot.day = day
            recorded, stops = self._recorded_positions(slot, published)
            found = slot.trader.startup(recorded, stops, now_ms)
            problems += [f"{slot.label()}{item}" for item in found]
            self._adopt_recorded_emergency(slot, now_ms)
            self._fix_versions(slot, now_ms)
        for symbol in self.symbols:
            self._since[symbol] = now_ms - _PRIME_MS
        self._note_idle(now_ms)
        self._wire_live(now_ms)
        self._publish(now_ms)
        return problems

    # {
    #   "責務": {"_wire_live": "実口座の組み立てを試し、作れなければ理由を状態に出す"},
    #   "処理": [
    #     "設定が無い時は何もしない",
    #     "mainの口座の管理と記録の窓口で wire_live を呼ぶ。",
    #     "結果は live_trader と live_reason に残す",
    #     "理由がある時は通知に出す(間隔は alert_interval_ms で絞る)。仮想の運転は止めない",
    #     "照合の失敗と保存した停止が理由の時は、解除の操作も知らせる"
    #   ],
    #   "引数": {"now_ms": "現在の時刻"},
    #   "戻り値": []
    # }
    def _wire_live(self, now_ms: int) -> None:
        if self.live is None:
            return
        slot = self.slots.get(led.ACCOUNT_MAIN)
        if slot is None:
            self.live_trader, self.live_reason = None, "account"
        else:
            journal = LedgerOrderJournal(
                self.ledger,
                lambda symbol: asset_of_source(self.source),
                slot.key_of,
                led.ACCOUNT_MAIN,
            )
            wiring = wire_live(
                self.live,
                manager=slot.manager,
                journal=journal,
                store=self.ledger,
                data=partial(self._mode_data, slot),
            )
            self.live_trader, self.live_reason = wiring.trader, wiring.reason
        if self.live_reason is not None:
            self._note_once(
                now_ms,
                self.live_reason,
                f"実際の注文はできません(理由: {self.live_reason})。"
                "仮想の運転は続けます。実際の注文は出ません"
                + (
                    "。実口座の停止は、状態の画面の「緊急停止の解除」で解除します"
                    if self.live_reason in _LIVE_STOP_REASONS
                    else ""
                ),
            )

    # {
    #   "責務": {"tick": "1回分を進める"},
    #   "処理": [
    #     "運用モードの記録を読み直す(画面が緊急停止を追記するため)",
    #     "画面からの依頼を実行する",
    #     "届いた気配を口座へ渡し、決済の条件を調べ、約定と取引を記録する",
    #     "時間幅が過ぎた予測の結果を記録する",
    #     "新しい予測を口座ごとに記録し、建てる判定をして注文する",
    #     "運用モードの判定を呼ぶ",
    #     "スナップショットを公開する"
    #   ],
    #   "引数": {"now_ms": "現在の時刻"},
    #   "戻り値": []
    # }
    def tick(self, now_ms: int) -> None:
        self._reload_modes()
        self._serve_requests(now_ms)
        self._advance_revocations(now_ms)
        self._ingest(now_ms)
        self._resolve_outcomes(now_ms)
        self._predict(now_ms)
        self._manage(now_ms)
        self._judge(now_ms)
        self._note_idle(now_ms)
        self._publish(now_ms)

    # {
    #   "責務": {"_note_idle": "版が無い運転である理由を、間隔を空けて通知に足す"},
    #   "引数": {"now_ms": "現在の時刻"},
    #   "戻り値": []
    # }
    def _note_idle(self, now_ms: int) -> None:
        if self.idle:
            self._note_once(now_ms, "no_adopted_versions", _NO_VERSIONS)

    # {
    #   "責務": {"request_stop": "止める手順を始める。全口座の新規注文を止め、建玉を決済する"},
    #   "引数": {"now_ms": "現在の時刻"},
    #   "戻り値": [],
    #   "補足": ["建玉が閉じたら finished が真になります。決済は tick の中で続きます"]
    # }
    def request_stop(self, now_ms: int) -> None:
        if not self._stopping:
            self._stopping = True
            self._note(now_ms, "warning", "runtime_stopping", "運転を止めます。建玉を決済します")

    # {
    #   "責務": {"fault": "tick が失敗した時の扱い。全口座の新規注文を止める"},
    #   "処理": ["全口座を緊急停止にして、記録できれば状態を公開する"],
    #   "引数": {"now_ms": "現在の時刻", "error": "起きた例外"},
    #   "戻り値": [],
    #   "補足": ["建玉は自動で決済しません。損切りは口座側の逆指値が働きます"]
    # }
    def fault(self, now_ms: int, error: Exception) -> None:
        self._emergency_all(
            "runtime_error", f"運転の処理で異常が起きました: {type(error).__name__}", now_ms
        )
        self._publish(now_ms)

    # {
    #   "責務": {"give_up": "失敗の上限で運転を終える時、理由を通知に残し状態を公開する"},
    #   "処理": [
    #     "critical の通知 runtime_fault_exit を、例外の型と連続回数つきで足す",
    #     "状態の公開を試す。失敗は元の例外を隠さないようログに残すだけにする"
    #   ],
    #   "引数": {
    #     "now_ms": "現在の時刻", "error": "最後に起きた例外", "faults": "続けて失敗した回数"
    #   },
    #   "戻り値": [],
    #   "副作用": ["通知を足す", "状態の保存先へ公開する"],
    #   "補足": ["建玉は決済しません。終わった後は tick が無いため、仮想の建玉は監視されません"]
    # }
    def give_up(self, now_ms: int, error: Exception, faults: int) -> None:
        self._note(
            now_ms,
            "critical",
            "runtime_fault_exit",
            f"続けて{faults}回失敗したため運転を終えます({type(error).__name__})。"
            "仮想の建玉は監視されません。再起動すると照合します",
        )
        try:
            self._publish(now_ms)
        except Exception:  # noqa: BLE001  公開の失敗で元の例外を隠さない
            _logger.exception("終了の理由の公開に失敗しました")

    # {
    #   "責務": {"close": "止まる時の最後の処理。止まったことを通知して、状態を公開する"},
    #   "引数": {"now_ms": "現在の時刻"},
    #   "戻り値": []
    # }
    def close(self, now_ms: int) -> None:
        self._note(now_ms, "warning", "runtime_stopped", "運転を止めました。再起動すると照合します")
        self._publish(now_ms)

    # {
    #   "責務": {"_emergency_all": "全口座の窓口と実の trader を緊急停止にする(全体の異常)"},
    #   "引数": {"code": "原因の名前", "message": "文", "now_ms": "時刻"},
    #   "戻り値": []
    # }
    def _emergency_all(self, code: str, message: str, now_ms: int) -> None:
        for slot in self.slots.values():
            slot.trader.emergency_stop(code, message, now_ms)
        if self.real_trader is not None:
            self.real_trader.emergency_stop(code, message, now_ms)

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
    #   "責務": {"_ledger_failed": "記録に失敗した時の扱い。全口座を緊急停止にする"},
    #   "引数": {"now_ms": "時刻", "error": "失敗の内容"},
    #   "戻り値": []
    # }
    def _ledger_failed(self, now_ms: int, error: Exception) -> None:
        _logger.error("記録を保存できません: %s", error)
        self._emergency_all("ledger_failed", f"記録を保存できません: {error}", now_ms)

    # {
    #   "責務": {"_save": "記録を保存する。失敗したら全口座の新規注文を止める"},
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
    #   "責務": {"_reload_modes": "記録から口座ごとの運用モードの状態を読み直す"},
    #   "処理": [
    #     "モード変更を1回で読み、口座ごとに状態を復元する。読めない場合は、今の状態を残す",
    #     "読めない間は、承認を確かめられないので、実の新規注文を出さない"
    #   ],
    #   "戻り値": []
    # }
    def _reload_modes(self) -> None:
        try:
            changes = load(self.ledger, led.ModeChange)
            restored = {name: restore(changes_for(changes, name)) for name in self.slots}
        except (sqlite3.Error, KeyError, TypeError, ValueError) as error:
            _logger.warning("運用モードの記録を読み直せません: %s", error)
            for slot in self.slots.values():
                slot.manager.readable = False
            return
        for name, state in restored.items():
            self.slots[name].manager.state = state
            self.slots[name].manager.readable = True

    # {
    #   "責務": {"_advance_revocations": "承認の取り消し中の口座の、注文の取消と段階を進める"},
    #   "処理": [
    #     "取り消し中の口座だけ、記録の注文を読んで modes.gate に渡す",
    #     "実の trader はmainの口座にだけ渡す。注文を読めない時は取消要求のままにする",
    #     "取消失敗は、注文か建玉の番号を付けて利用者に通知する"
    #   ],
    #   "引数": {"now_ms": "現在の時刻"},
    #   "戻り値": []
    # }
    def _advance_revocations(self, now_ms: int) -> None:
        for slot in self.slots.values():
            manager = slot.manager
            if not manager.pending_revocations():
                continue
            try:
                recorded = load(self.ledger, led.Order)
            except (sqlite3.Error, KeyError, TypeError, ValueError) as error:
                _logger.warning("注文の記録を読めません: %s", error)
                continue
            trader = self.real_trader if slot.account_id == led.ACCOUNT_MAIN else None
            call = partial(advance_revocations, manager, now_ms, trader, recorded)
            for change in self._mode_call(now_ms, call):
                if change.reason.startswith("revoke:failed"):
                    self._note(
                        now_ms,
                        "critical",
                        "revoke_failed",
                        f"{change.scope}の取り消しを完了できません。業者の画面で確認してください。"
                        + change.reason.partition(" ")[2],
                        None if change.scope == "all" else change.scope,
                    )

    # {
    #   "責務": {"_load_history"},
    #   "処理": [
    #     "予測、結果、取引を読み、口座ごとに、結果待ちと、処理済みの予測の鍵を作る"
    #   ],
    #   "引数": {"now_ms": "現在の時刻"},
    #   "戻り値": []
    # }
    def _load_history(self, now_ms: int) -> None:
        predictions = load(self.ledger, led.Prediction)
        outcomes = load(self.ledger, led.Outcome)
        trades = load(self.ledger, led.Trade)
        done = {outcome.prediction_key for outcome in outcomes}
        for slot in self.slots.values():
            mine = by_account(predictions, slot.account_id)
            slot.trades = by_account(trades, slot.account_id)
            slot.pairs = join_outcomes(mine, outcomes)
            slot.processed = {made.key for made in mine}
            for made in mine:
                due = int(label_end_ms(made.ts_ms, made.horizon_min))
                known = any(made.symbol == target.symbol for target in slot.targets)
                if made.key not in done and known and now_ms - due <= self.config.outcome_giveup_ms:
                    slot.pending.append(_Pending(made, due))

    # {
    #   "責務": {"_published": "前回公開したスナップショットを読む"},
    #   "処理": ["読めなければ全口座を緊急停止にして、なしとして扱う"],
    #   "引数": {"now_ms": "現在の時刻"},
    #   "戻り値": {"snapshot": "前回のスナップショット。なければNone"}
    # }
    def _published(self, now_ms: int) -> Snapshot | None:
        try:
            found = self.status.snapshot()
        except StatusDataError as error:
            self._emergency_all("status_unreadable", f"前回の建玉を確認できません: {error}", now_ms)
            return None
        return None if found is None else found[1]

    # {
    #   "責務": {"_recorded_positions"},
    #   "処理": [
    #     "前回公開したスナップショットの、口座の仮想の建玉を、記録した建玉にする",
    #     "口座の一覧のない古い保存内容は、仮想口座をmainの口座の建玉として読む"
    #   ],
    #   "引数": {"slot": "口座", "published": "前回のスナップショット。なければNone"},
    #   "戻り値": {"found": "(記録した建玉, 建玉の番号ごとの損切りの価格)"}
    # }
    def _recorded_positions(
        self, slot: AccountSlot, published: Snapshot | None
    ) -> tuple[list[Position], dict[str, float]]:
        if published is None:
            return [], {}
        if published.accounts:
            found = {item.account_id: item.positions for item in published.accounts}
            views = found.get(slot.account_id, ())
        elif slot is self._main:
            views = published.virtual.positions
        else:
            views = ()
        recorded, stops = [], {}
        for view in views:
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
    #   "処理": [
    #     "口座の記録のモードが緊急停止なら、データの異常だけの場合を除き、",
    #     "その口座の新規注文を止める"
    #   ],
    #   "引数": {"slot": "口座", "now_ms": "現在の時刻"},
    #   "戻り値": []
    # }
    def _adopt_recorded_emergency(self, slot: AccountSlot, now_ms: int) -> None:
        state = slot.manager.state
        if state.mode("all") != "emergency":
            return
        codes = state.emergencies[-1].codes if state.emergencies else ()
        blocking = [code for code in codes if code not in DATA_EMERGENCY_CODES]
        if blocking or not codes:
            slot.trader.emergency_stop(
                blocking[0] if blocking else "user_stop", "記録に緊急停止が残っています", now_ms
            )

    # {
    #   "責務": {"_fix_versions"},
    #   "処理": [
    #     "方針modelの口座で、銘柄ごとに、最初の対象の版が固定した版と違えば、版の固定を記録する",
    #     "昇格と再開の期間は、この固定の翌取引日から数える。実践中は固定できず、通知する"
    #   ],
    #   "引数": {"slot": "口座", "now_ms": "現在の時刻"},
    #   "戻り値": [],
    #   "補足": [
    #     "同じ銘柄に複数の版を使う時は、最初の版だけを固定します(固定は銘柄ごとに1つ)。",
    #     "方針externalの口座は版を使わないので、固定しません"
    #   ]
    # }
    def _fix_versions(self, slot: AccountSlot, now_ms: int) -> None:
        if slot.policy != "model":
            return
        first: dict[str, str] = {}
        for target in slot.targets:
            first.setdefault(target.symbol, target.version)
        for symbol, version in first.items():
            if slot.manager.state.model_of(symbol)[1] != version:
                fix = partial(slot.manager.fix_model, version, now_ms, symbol=symbol)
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
    #     "銘柄ごとの新しい気配を時刻の順に、その銘柄を扱う口座へ渡す",
    #     "建玉か注文がある口座は窓口の定期の処理を進め、決済の条件を調べる",
    #     "最後に口座ごとの約定と取引を記録する"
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
            self._last_quote[quote.symbol] = quote
            self._last_quote_ms[quote.symbol] = quote.ts_ms
            for slot in self.slots.values():
                if quote.symbol not in slot.symbols:
                    continue
                slot.account.on_quote(quote)
                if slot.busy():
                    slot.trader.step(quote.ts_ms)
                    self._map_positions(slot)
                    self._check_exits(slot, quote)
        for slot in self.slots.values():
            self._flush_account(slot, now_ms)

    # {
    #   "責務": {"_map_positions"},
    #   "処理": ["約定した建ての注文の建玉の番号を、決済と記録の値に対応づける"],
    #   "引数": {"slot": "口座"},
    #   "戻り値": []
    # }
    def _map_positions(self, slot: AccountSlot) -> None:
        for client_id in list(slot.unmapped):
            order = slot.account.get_order(client_id)
            if order is None:
                continue
            if order.position_id is not None and order.state.value == "filled":
                slot.by_position[order.position_id] = slot.entries[client_id]
                slot.unmapped.discard(client_id)
            elif order.state.value in ("rejected", "canceled"):
                slot.unmapped.discard(client_id)

    # {
    #   "責務": {"_check_exits"},
    #   "処理": ["気配の銘柄の建玉ごとに、決済の条件を調べ、当てはまれば決済の手順を始める"],
    #   "引数": {"slot": "口座", "quote": "気配"},
    #   "戻り値": []
    # }
    def _check_exits(self, slot: AccountSlot, quote: Quote) -> None:
        closing = slot.trader.closing
        for position in slot.account.list_positions():
            if position.symbol != quote.symbol or position.position_id in closing:
                continue
            entry = slot.by_position.get(position.position_id)
            reason = exit_reason(
                position,
                quote,
                quote.ts_ms,
                stop_price=None if entry is None else entry.stop_price,
                horizon_min=None if entry is None else entry.horizon_min,
                emergency=slot.trader.emergency,
            )
            if reason is not None:
                slot.trader.request_close(position.position_id, reason, quote.ts_ms)

    # {
    #   "責務": {"_flush_account"},
    #   "処理": [
    #     "まだ記録していない約定と決済した取引を、口座の識別子を付けて1回の保存で追記する",
    #     "保存できたら、取引を口座の運用モードの元の値に足す。できなければ次の呼び出しでやり直す"
    #   ],
    #   "引数": {"slot": "口座", "now_ms": "現在の時刻"},
    #   "戻り値": []
    # }
    def _flush_account(self, slot: AccountSlot, now_ms: int) -> None:
        fills = [f for f in slot.account.list_fills() if fill_id(f) not in slot.saved_fills]
        closed = [t for t in slot.account.closed_trades() if trade_id(t) not in slot.saved_trades]
        if not fills and not closed:
            return
        asset = asset_of_source(self.source)
        try:
            records = [ledger_fill(item, slot.account_id) for item in fills]
            trades = []
            for item in closed:
                entry = slot.by_position.get(item.position_id)
                trades.append(
                    ledger_trade(
                        item,
                        asset,
                        None if entry is None else entry.key,
                        None if entry is None else entry.expected_pnl,
                        slot.account_id,
                    )
                )
        except ValueError as error:
            self._ledger_failed(now_ms, error)
            return
        if not self._save([*records, *trades], now_ms):
            return
        slot.saved_fills.update(fill_id(item) for item in fills)
        slot.saved_trades.update(trade_id(item) for item in closed)
        if trades:
            slot.trades.extend(trades)
            slot.results_changed = True

    # {
    #   "責務": {"_outcome_quotes_of": "結果に使う気配を取得する。同じ回の同じ範囲は1回だけ"},
    #   "引数": {"symbol": "銘柄", "start_ms": "開始", "end_ms": "終了", "now_ms": "時刻"},
    #   "戻り値": {"quotes": "気配の一覧"}
    # }
    def _outcome_quotes_of(
        self, symbol: str, start_ms: int, end_ms: int, now_ms: int
    ) -> list[Quote]:
        key = (symbol, start_ms, end_ms)
        if key not in self._outcome_quotes:
            self._outcome_quotes[key] = self._fetch(symbol, start_ms, end_ms, now_ms)
        return self._outcome_quotes[key]

    # {
    #   "責務": {"_resolve_outcomes"},
    #   "処理": [
    #     "口座ごとに、時間幅の終わりを過ぎた予測の、",
    #     "終わりの時刻以前で最後の気配の中値から結果を作る",
    #     "気配がなければ待ち、設定の時間を過ぎたらあきらめる。作れた結果は口座ごとに1回で保存する"
    #   ],
    #   "引数": {"now_ms": "現在の時刻"},
    #   "戻り値": []
    # }
    def _resolve_outcomes(self, now_ms: int) -> None:
        self._outcome_quotes = {}
        for slot in self.slots.values():
            self._resolve_slot_outcomes(slot, now_ms)

    # {
    #   "責務": {"_resolve_slot_outcomes"},
    #   "処理": ["口座の結果待ちの予測のうち、時間幅の終わりを過ぎたものの結果を作って保存する"],
    #   "引数": {"slot": "口座", "now_ms": "現在の時刻"},
    #   "戻り値": []
    # }
    def _resolve_slot_outcomes(self, slot: AccountSlot, now_ms: int) -> None:
        outcomes, resolved = [], []
        for item in slot.pending:
            if now_ms < item.due_ms:
                continue
            found = self._outcome_quotes_of(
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
        slot.pending = [item for item in slot.pending if item not in resolved]
        by_key = {item.made.key: item.made for item in resolved}
        slot.pairs.extend((by_key[o.prediction_key], o) for o in outcomes)
        if outcomes:
            slot.results_changed = True

    # {
    #   "責務": {"_model_prediction": "対象のモデルの予測を、同じ回に1回だけ取得する"},
    #   "処理": [
    #     "方針modelの口座がなければ呼ばない",
    #     "失敗は通知して、予測なしにする"
    #   ],
    #   "引数": {"target": "対象", "users": "対象を使う口座", "now_ms": "現在の時刻"},
    #   "戻り値": {"prediction": "予測。なければNone"}
    # }
    def _model_prediction(
        self, target: Target, users: Sequence[AccountSlot], now_ms: int
    ) -> ModelPrediction | None:
        if not any(slot.policy == "model" for slot in users):
            return None
        try:
            return self.providers.predict(target, now_ms)
        except Exception as error:
            _logger.exception("予測を作れません: %s", target.version)
            self._note_once(
                now_ms,
                "predict_failed",
                f"予測を作れません: {type(error).__name__}: {error}",
                target.symbol,
            )
            return None

    # {
    #   "責務": {"_strategy_direction": "外部の戦略に、建てる向きを聞く"},
    #   "処理": ["戦略を呼ぶ。失敗、または1、-1、0以外の値は、通知して、建てない(None)にする"],
    #   "引数": {
    #     "slot": "口座", "target": "対象", "ts_ms": "予測の時刻", "quote": "最新の気配",
    #     "now_ms": "現在の時刻"
    #   },
    #   "戻り値": {"direction": "1、-1、0。使えなければNone"}
    # }
    def _strategy_direction(
        self, slot: AccountSlot, target: Target, ts_ms: int, quote: Quote, now_ms: int
    ) -> int | None:
        held = [p.side for p in slot.account.list_positions() if p.symbol == target.symbol]
        view = StrategyView(
            slot.account_id,
            target.symbol,
            target.source,
            target.horizon_min,
            ts_ms,
            float(quote.bid),
            float(quote.ask),
            held[0] if held else 0,
            target.step_min,
        )
        try:
            direction = slot.strategy.entry_direction(view)  # type: ignore[union-attr]
        except Exception as error:
            _logger.exception("戦略が失敗しました: %s", slot.account_id)
            message = f"{slot.label()}戦略が失敗しました: {type(error).__name__}: {error}"
            self._note_once(now_ms, "strategy_failed", message, target.symbol)
            return None
        if type(direction) is not int or direction not in (1, -1, 0):
            message = f"{slot.label()}戦略が不正な向きを返しました: {direction!r}"
            self._note_once(now_ms, "strategy_failed", message, target.symbol)
            return None
        return direction

    # {
    #   "責務": {"_predict"},
    #   "処理": [
    #     "対象ごとに、次の時刻になっていれば、モデルの予測を1回だけ取得する。",
    #     "作れなければ1分後に再び試す",
    #     "口座ごとに、処理済みの予測と、価格が古い間の予測は除く",
    #     "方針externalの口座は、戦略に建てる向きを聞いて、予測にする",
    #     "同じ時刻の予測を、口座ごとにまとめて、記録と判定に渡す"
    #   ],
    #   "引数": {"now_ms": "現在の時刻"},
    #   "戻り値": []
    # }
    def _predict(self, now_ms: int) -> None:
        batches: dict[str, list[Candidate]] = {}
        for target in self.targets:
            if now_ms < self._next_predict.get(target, 0):
                continue
            self._next_predict[target] = (now_ms // MINUTE_MS + 1) * MINUTE_MS
            users = self._users[target]
            prediction = self._model_prediction(target, users, now_ms)
            quote = self._last_quote.get(target.symbol)
            step_ms = target.step_min * MINUTE_MS
            for slot in users:
                if slot.policy == "model":
                    if prediction is None:
                        continue
                    ts_ms, version = prediction.ts_ms, target.version
                else:
                    ts_ms = now_ms // step_ms * step_ms
                    version = getattr(slot.strategy, "name", "") or slot.account_id
                key = led.prediction_key(
                    ts_ms, target.symbol, target.horizon_min, version, slot.account_id
                )
                if key in slot.processed:
                    continue
                if quote is None or now_ms - quote.ts_ms > _STALE_QUOTE_MS:
                    self._note_once(
                        now_ms, "quote_stale", "価格が古いため予測を処理しません", target.symbol
                    )
                    continue
                item = prediction
                if slot.policy == "external":
                    direction = self._strategy_direction(slot, target, ts_ms, quote, now_ms)
                    if direction is None:
                        continue
                    item = ModelPrediction(
                        ts_ms,
                        direction,
                        _EXTERNAL_CONFIDENCE,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        decision="external",
                        entry=direction,
                    )
                mid = (float(quote.bid) + float(quote.ask)) / 2
                try:
                    made = ledger_prediction(
                        target, item, mid, float(quote.ask - quote.bid), slot.account_id, version
                    )
                except ValueError as error:
                    slot.processed.add(key)
                    self._note_once(now_ms, "prediction_invalid", f"予測を記録できません: {error}")
                    continue
                slot.processed.add(key)
                self._next_predict[target] = max(self._next_predict[target], ts_ms + step_ms)
                batches.setdefault(slot.account_id, []).append(
                    Candidate(target, item, made, quote, slot.policy == "external")
                )
        for slot in self.slots.values():
            batch = batches.get(slot.account_id)
            if batch:
                self._decide(slot, batch, now_ms)

    # {
    #   "責務": {"_decide"},
    #   "処理": [
    #     "口座の予測を保存する。保存できなければ、建てずに全口座を緊急停止にする",
    #     "建てる判定をして、口座の仮想口座へ注文を送る。モードが許さない注文は送らない",
    #     "予測ごとの判定(建てたか、理由)を保存し、結果待ちに加える"
    #   ],
    #   "引数": {"slot": "口座", "batch": "同じ時刻の予測", "now_ms": "現在の時刻"},
    #   "戻り値": []
    # }
    def _decide(self, slot: AccountSlot, batch: list[Candidate], now_ms: int) -> None:
        if not self._save([item.made for item in batch], now_ms):
            return
        for item in batch:
            slot.pending.append(
                _Pending(item.made, int(label_end_ms(item.made.ts_ms, item.made.horizon_min)))
            )
            # 保持期限は予想の時刻から数える(判断の時刻からではない)。待機中の予測と同じ式にそろえる
            slot.directions[(item.target.symbol, item.target.horizon_min)] = (
                int(label_end_ms(item.made.ts_ms, item.made.horizon_min)),
                item.prediction.entry,
            )
        plans = plan_entries(batch, self._context(slot, now_ms), slot.config, self.providers)
        decisions = []
        for plan in plans:
            reason, entered = plan.reason, False
            if plan.request is not None and plan.stop_price is not None:
                slot.entries[plan.request.client_id] = _Entry(
                    plan.candidate.made.key,
                    plan.stop_price,
                    plan.candidate.target.horizon_min,
                    plan.expected_pnl,
                    plan.margin,
                    plan.loss,
                )
                result = guarded_submit(
                    slot.manager, slot.trader, plan.request, plan.stop_price, "virtual"
                )
                entered = result.reason == "ok"
                reason = result.reason
                if entered:
                    slot.unmapped.add(plan.request.client_id)
                else:
                    del slot.entries[plan.request.client_id]
            decisions.append(
                led.Decision(
                    plan.candidate.made.key,
                    "virtual",
                    now_ms,
                    entered,
                    reason or "ok",
                    slot.account_id,
                )
            )
        self._save(decisions, now_ms)

    # {
    #   "責務": {"_context"},
    #   "処理": [
    #     "判定に使う口座の状態と、同じ銘柄の他の時間幅の向きを集める",
    #     "約定を待つ建ての注文の証拠金と損失を集める。証拠金が分からない注文があれば印をつける"
    #   ],
    #   "引数": {"slot": "口座", "now_ms": "現在の時刻"},
    #   "戻り値": {"context": "判定の時点の状態"}
    # }
    def _context(self, slot: AccountSlot, now_ms: int) -> EntryContext:
        positions = slot.account.list_positions()
        open_symbols = {position.symbol for position in positions}
        open_symbols.update(
            order.symbol
            for order in slot.trader.orders
            if order.purpose == "entry" and order.state in UNSETTLED_STATES
        )
        others: dict[tuple[str, int], tuple[int, ...]] = {}
        for symbol, horizon in slot.directions:
            others[(symbol, horizon)] = tuple(
                direction
                for (other_symbol, other_horizon), (until, direction) in slot.directions.items()
                if other_symbol == symbol and other_horizon != horizon and until > now_ms
            )
        # 約定を待つ建ての注文は、残高と建玉にまだ入らないので、別に集める
        pending: list[PendingEntry] = []
        pending_unknown = False
        for order in slot.trader.orders:
            if order.purpose != "entry" or order.state not in UNSETTLED_STATES:
                continue
            entry = slot.entries.get(order.client_id)
            if entry is None:
                pending_unknown = True
                continue
            pending.append(PendingEntry(order.symbol, entry.margin, entry.loss))
        return EntryContext(
            ts_ms=now_ms,
            balance=slot.account.get_balance(),
            pending=tuple(pending),
            pending_unknown=pending_unknown,
            realized_today=slot.account.realized_pnl(now_ms),
            positions=positions,
            stop_of={
                position.position_id: slot.by_position[position.position_id].stop_price
                for position in positions
                if position.position_id in slot.by_position
            },
            open_symbols=frozenset(open_symbols),
            others=others,
            stopped=slot.trader.emergency or not slot.evaluating or self._stopping,
        )

    # {
    #   "責務": {"_manage"},
    #   "処理": [
    #     "口座ごとに、窓口の定期の処理を進める",
    #     "止める手順の間は、建玉の決済を始める",
    #     "約定と取引を記録する"
    #   ],
    #   "引数": {"now_ms": "現在の時刻"},
    #   "戻り値": []
    # }
    def _manage(self, now_ms: int) -> None:
        for slot in self.slots.values():
            slot.trader.step(now_ms)
            self._map_positions(slot)
            if self._stopping and slot.account.list_positions():
                slot.trader.close_all("shutdown", now_ms)
            self._flush_account(slot, now_ms)

    # {
    #   "責務": {"_mode_data": "運用モードが読む、口座の取引と予測の結果と、市場が開いた取引日"},
    #   "引数": {"slot": "口座"},
    #   "戻り値": {"data": "運用モードが読む、口座の取引と予測の結果と、市場が開いた取引日"}
    # }
    def _mode_data(self, slot: AccountSlot) -> ModeData:
        return ModeData(slot.trades, slot.pairs, self._open_days)

    # {
    #   "責務": {"_promotion_data": "昇格の判定が読む成績の元を、全口座の取引と登録台帳から作る"},
    #   "処理": [
    #     "全口座の仮想の取引を渡す",
    #     "C7の2つ目の口座として、paperの記録の取引を別の欄で渡す(他の基準には混ぜない)",
    #     "試行の数、分散、確認期間は登録台帳から読む。読めなければ欠損になる"
    #   ],
    #   "引数": {"slot": "口座"},
    #   "戻り値": {"data": "昇格の判定に使う成績の元"},
    #   "補足": [
    #     "停止と見直しの判定は _mode_data の、口座ごとの取引を使う(口座どうしで影響させない)"
    #   ]
    # }
    def _promotion_data(self, slot: AccountSlot) -> ModeData:
        trades = [item for other in self.slots.values() for item in other.trades]
        return build_mode_data(
            self.promotion,
            trades=trades,
            pairs=slot.pairs,
            open_days=self._open_days,
            state=slot.manager.state,
            symbols=slot.manager.symbols,
            model_ids=self.model_ids,
            paper_trades=self._paper_trades(slot.manager.symbols),
        )

    # {
    #   "責務": {"_paper_trades": "paperの記録から、昇格の判定に使う取引を読む"},
    #   "処理": ["読めない時は欠損(None)にする。同じ理由の警告は1回だけ出す"],
    #   "引数": {"symbols": "扱う銘柄"},
    #   "戻り値": {"trades": "取引の一覧。記録の指定が無い、無い、壊れている時はNone"}
    # }
    def _paper_trades(self, symbols: Sequence[str]) -> list[led.Trade] | None:
        if self.paper_db is None:
            return None
        try:
            return load_paper_trades(self.paper_db, self.source, symbols)
        except PaperTradesError as error:
            if str(error) != self._paper_error:
                self._paper_error = str(error)
                _logger.warning("paperの記録を使えません。C7は欠損として扱います: %s", error)
            return None

    # {
    #   "責務": {"_judge"},
    #   "処理": [
    #     "口座ごとに、評価を止めていなければ、結果が出た時の on_result、一定の間隔の on_tick、",
    #     "日本時間7時を過ぎた時の on_day_end を呼ぶ",
    #     "価格が届かない異常を調べ、窓口の緊急停止を口座のモードの記録に取り込む"
    #   ],
    #   "引数": {"now_ms": "現在の時刻"},
    #   "戻り値": []
    # }
    def _judge(self, now_ms: int) -> None:
        for slot in self.slots.values():
            self._judge_slot(slot, now_ms)

    # {
    #   "責務": {"_judge_slot"},
    #   "処理": ["口座1つのモードの判定を呼ぶ"],
    #   "引数": {"slot": "口座", "now_ms": "現在の時刻"},
    #   "戻り値": []
    # }
    def _judge_slot(self, slot: AccountSlot, now_ms: int) -> None:
        manager = slot.manager
        if slot.evaluating:
            data = self._mode_data(slot)
            if slot.results_changed:
                slot.results_changed = False
                self._mode_call(now_ms, lambda: manager.on_result(now_ms, data))
            if now_ms - slot.mode_tick_ms >= self.config.mode_interval_ms:
                slot.mode_tick_ms = now_ms
                balance = slot.account.get_balance()
                unrealized = {"virtual": balance.equity - balance.cash, "real": 0.0}
                self._mode_call(now_ms, lambda: manager.on_tick(now_ms, data, unrealized))
            today = day_of(now_ms)
            if today > slot.day:
                slot.day = today
                boundary = today * _DAY_MS - _DAY_SHIFT_MS
                # 昇格の判定は主口座だけ。確認期間は台帳で1回だけ使うため、他の口座では使わない
                if slot.account_id == led.ACCOUNT_MAIN:
                    promotion = self._promotion_data(slot)
                    claim = self._claim_holdout
                else:
                    promotion, claim = None, None
                self._mode_call(
                    now_ms,
                    lambda: manager.on_day_end(boundary, data, promotion=promotion, claim=claim),
                )
        if now_ms - slot.gap_ms >= _GAP_CHECK_MS:
            slot.gap_ms = now_ms
            open_at = self._is_open
            for symbol in slot.symbols:
                last = self._last_quote_ms.get(symbol, self._started_ms)
                check = partial(manager.check_price_gap, symbol, self.source, last, now_ms, open_at)
                self._mode_call(now_ms, check)
        self._mode_call(now_ms, lambda: manager.sync_emergency(slot.trader, now_ms))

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
    #     "依頼の引数にaccount_idがあればその口座だけ、なければ全口座を対象にする",
    #     "emergency_stop: 新規注文を止め、建玉の決済を始める(仮想口座だけなので閉じる)",
    #     "close_all: 建玉の決済を始める。release_emergency: 窓口の緊急停止を解除する",
    #     "release_emergency は、mainの口座を含む時は実の trader の緊急停止も解除する",
    #     "approve: 運用モードの承認(口座の指定がなければmainの口座)。",
    #     "evaluation_stop と evaluation_start: 評価の停止と再開",
    #     "export_review と知らない依頼は失敗にする"
    #   ],
    #   "引数": {"request": "依頼", "now_ms": "現在の時刻"},
    #   "戻り値": {"result": "(成功か, 結果の文)"}
    # }
    def _execute(self, request: Request, now_ms: int) -> tuple[bool, str]:
        kind = request.kind
        wanted = request.params.get("account_id")
        if wanted is None:
            chosen = list(self.slots.values())
        elif str(wanted) in self.slots:
            chosen = [self.slots[str(wanted)]]
        else:
            return False, f"知らない口座です: {wanted}"
        if kind == "emergency_stop":
            ids: list[str] = []
            for slot in chosen:
                if slot.manager.mode("all") != "emergency":
                    self._mode_call(now_ms, partial(slot.manager.user_stop, now_ms))
                slot.trader.emergency_stop("user_stop", "利用者の緊急停止の操作", now_ms)
                ids += slot.trader.close_all("user", now_ms)
                self._flush_account(slot, now_ms)
            return True, f"新規の注文を止めました。建玉{len(ids)}件の決済を始めました"
        if kind == "close_all":
            ids = []
            for slot in chosen:
                ids += slot.trader.close_all("user", now_ms)
                self._flush_account(slot, now_ms)
            return True, f"建玉{len(ids)}件の決済を始めました"
        if kind == "release_emergency":
            for slot in chosen:
                if slot.manager.mode("all") == "emergency":
                    self._mode_call(now_ms, partial(slot.manager.release_emergency, now_ms))
                slot.trader.release_emergency(now_ms)
                if slot.account_id == led.ACCOUNT_MAIN and self.real_trader is not None:
                    self.real_trader.release_emergency(now_ms)
            return True, "緊急停止を解除しました。評価モードで再開します"
        if kind == "approve":
            slot = self._main if wanted is None else chosen[0]
            return self._approve(slot, str(request.params.get("scope", "")), now_ms)
        if kind in ("revoke_approval", "confirm_revoked"):
            slot = self._main if wanted is None else chosen[0]
            scope = str(request.params.get("scope", ""))
            close_now = request.params.get("close_now") == "1"
            return self._revoke(slot, kind, scope, close_now, now_ms)
        if kind in ("evaluation_stop", "evaluation_start"):
            for slot in chosen:
                slot.evaluating = kind == "evaluation_start"
            return True, "評価を再開しました" if kind == "evaluation_start" else "評価を止めました"
        if kind == "export_review":
            return False, "調査用の資料の出力は未実装です"
        return False, f"知らない操作です: {kind}"

    # {
    #   "責務": {"_approve": "利用者の承認を、口座の運用モードに記録させる。実践にはしない"},
    #   "処理": [
    #     "全体か銘柄の承認を記録する。基準は見ない。確認期間もここでは使わない",
    #     "取り消し中の銘柄は拒否する",
    #     "実践への昇格は、基準を満たした時に日末の判定が自動で行う(承認だけでは取引しない)"
    #   ],
    #   "引数": {"slot": "口座", "scope": "allか銘柄", "now_ms": "現在の時刻"},
    #   "戻り値": {"result": "(成功か, 結果の文)"}
    # }
    def _approve(self, slot: AccountSlot, scope: str, now_ms: int) -> tuple[bool, str]:
        try:
            if scope == "all":
                slot.manager.permit_global(now_ms)
            else:
                slot.manager.permit_symbol(scope, now_ms)
        except ModeError as error:
            return False, str(error)
        except LedgerWriteError as error:
            self._ledger_failed(now_ms, error)
            return False, f"記録に書けませんでした: {error}"
        return True, f"{scope}の承認を記録しました。取引は、基準を満たして実践になるまで行いません"

    # {
    #   "責務": {"_claim_holdout": "確認期間を使用済みにする。台帳の拒否は使えないとして返す"},
    #   "処理": [
    #     "台帳の確認期間の記録を追加する",
    #     "使用済み、未確定などで台帳が拒否した時は、警告を出してFalseを返す"
    #   ],
    #   "引数": {
    #     "symbol": "銘柄", "version": "版ID", "period": "確認期間の名前", "today": "今日の取引日"
    #   },
    #   "戻り値": {"claimed": "使用済みにできたならTrue"}
    # }
    def _claim_holdout(self, symbol: str, version: str, period: str, today: int) -> bool:
        if self.promotion is None:
            return False
        try:
            self.promotion.claim_holdout(symbol, version, period, today)
        except PromotionLedgerError as error:
            _logger.warning("確認期間を使えません。昇格しません: %s", error)
            return False
        return True

    # {
    #   "責務": {"_revoke": "承認の取り消しの開始か、取消失敗の確認を、口座の運用モードに頼む"},
    #   "処理": [
    #     "取り消しは、記録した時点で実の新規注文が止まる。続けて注文の取消を1回進める",
    #     "取消失敗の確認は modes.gate に渡し、即時決済を始められない間は断る",
    #     "記録できない時は、全口座の新規注文を止める"
    #   ],
    #   "引数": {
    #     "slot": "口座", "kind": "revoke_approvalかconfirm_revoked", "scope": "allか銘柄",
    #     "close_now": "建玉を即時に決済するか", "now_ms": "現在の時刻"
    #   },
    #   "戻り値": {"result": "(成功か, 結果の文)"}
    # }
    def _revoke(
        self, slot: AccountSlot, kind: str, scope: str, close_now: bool, now_ms: int
    ) -> tuple[bool, str]:
        try:
            if kind == "confirm_revoked":
                trader = self.real_trader if slot.account_id == led.ACCOUNT_MAIN else None
                confirm_revoked(slot.manager, scope, now_ms, trader)
                return True, f"{scope}を取消済みにしました"
            slot.manager.request_revoke(scope, now_ms, close_now=close_now)
        except ModeError as error:
            return False, str(error)
        except LedgerWriteError as error:
            self._ledger_failed(now_ms, error)
            return False, f"記録に書けませんでした: {error}"
        self._advance_revocations(now_ms)
        stage = slot.manager.state.scope(scope).revoke or "requested"
        message = f"{scope}の新規の注文を止めました({REVOKE_TEXT[stage]})"
        if close_now and self.real_trader is None:
            message += (
                "。実の業者の接続がないため、実の建玉を確認も決済もできません。"
                "業者の画面で確認してください"
            )
        return True, message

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
    #   "責務": {"_account_view"},
    #   "処理": ["口座の残高と建玉を、損切りの価格と決済の予定を添えて、画面の型にする"],
    #   "引数": {"slot": "口座", "marks": "銘柄ごとの現在の価格"},
    #   "戻り値": {"view": "口座の表示用の値"}
    # }
    def _account_view(self, slot: AccountSlot, marks: Mapping[str, float]) -> AccountSnapshot:
        positions = slot.account.list_positions()
        stops, exits = {}, {}
        for position in positions:
            entry = slot.by_position.get(position.position_id)
            if entry is None:
                continue
            stops[position.position_id] = entry.stop_price
            exits[position.position_id] = min(
                int(next_close_all(position.entry_ms)),
                position.entry_ms + entry.horizon_min * MINUTE_MS,
            )
        return account_from_trading(slot.account.get_balance(), positions, marks, stops, exits)

    # {
    #   "責務": {"_snapshot"},
    #   "処理": [
    #     "口座ごとの残高と建玉とモード、銘柄の価格とmainの口座の再開の基準の達成状況、",
    #     "異常の一覧を、画面の型にする",
    #     "従来の仮想口座の欄は、mainの口座(なければ最初の口座)の値にする"
    #   ],
    #   "引数": {"now_ms": "現在の時刻"},
    #   "戻り値": {"snapshot": "スナップショット"}
    # }
    def _snapshot(self, now_ms: int) -> Snapshot:
        marks = {
            symbol: (float(quote.bid) + float(quote.ask)) / 2
            for symbol, quote in self._last_quote.items()
        }
        views = {name: self._account_view(slot, marks) for name, slot in self.slots.items()}
        details = tuple(
            AccountDetail(
                name,
                slot.policy,
                slot.manager.mode("all"),
                views[name].balance,
                views[name].positions,
                slot.evaluating,
                any(slot.manager.state.in_review(s) for s in ("all", *slot.symbols)),
            )
            for name, slot in self.slots.items()
        )
        self._refresh_resume(self._main, now_ms)
        symbols = tuple(
            SymbolSnapshot(
                symbol,
                marks.get(symbol),
                self._last_quote_ms.get(symbol),
                self._main.resume.get(symbol),
            )
            for symbol in self._listed
        )
        found = [(alert, "") for alert in self._alerts]
        for slot in self.slots.values():
            found += [(alert, slot.label()) for alert in slot.trader.alerts]
        found.sort(key=lambda row: row[0].ts_ms)
        shown = tuple(
            AlertView(alert.ts_ms, alert.level, alert.code, f"{label}{alert.message}", alert.symbol)
            for alert, label in found[-_ALERT_LIMIT:]
        )
        return Snapshot(
            virtual=views[self._main.account_id],
            symbols=symbols,
            alerts=shown,
            last_quote_ms=max(self._last_quote_ms.values(), default=None),
            needs_review=any(item.needs_review for item in details),
            evaluation_running=all(slot.evaluating for slot in self.slots.values()),
            accounts=details,
        )

    # {
    #   "責務": {"_refresh_resume"},
    #   "処理": ["一定の間隔で、評価の銘柄の再開の基準の達成状況を作り直す。作れなければ空"],
    #   "引数": {"slot": "口座", "now_ms": "現在の時刻"},
    #   "戻り値": []
    # }
    def _refresh_resume(self, slot: AccountSlot, now_ms: int) -> None:
        if now_ms - slot.resume_ms < self.config.resume_interval_ms:
            return
        slot.resume_ms = now_ms
        try:
            found = slot.manager.candidates(now_ms, self._promotion_data(slot))
        except Exception:
            _logger.exception("再開の基準を計算できません")
            slot.resume = {}
            return
        slot.resume = {
            symbol: ResumeProgress(
                item.days,
                item.requirement[0],
                item.trades,
                item.requirement[1],
                unmet=_unmet_names(item.checks),
            )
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
                runtime.give_up(now, error, faults)
                raise
        ticks += 1
        if runtime.stopping and (runtime.finished or now - stop_ms >= drain_s * 1000):
            break
        sleep(tick_s)
    runtime.close(clock())
    return ticks
