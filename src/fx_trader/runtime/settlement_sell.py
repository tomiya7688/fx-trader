# {
#   "責務": {
#     "runtime.settlement_sell": "決済日の仲値の後の円クロス売りを、仮想口座で建てて返し記録する"
#   },
#   "補足": [
#     "仮想口座(VirtualAccount)だけを使います。実の業者、鍵、通信には触れません",
#     "元手、倍率の上限、組、時刻の決まりは、前向き記録の固定値を読みます",
#     "判断は、判断の時刻までに届いた気配だけを使います",
#     "再起動の時は、記録から建玉と残高を戻します。記録が読めないか食い違う時は建てません",
#     "決済日の部分は試行数の補正で不合格です(R43)。仮想の記録を集めるための脚です",
#     "キャリーの脚は未実装です(docs/features/virtual-settlement.md の未決事項)"
#   ]
# }
import datetime as dt
import logging
import math
import sqlite3
import tomllib
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from zoneinfo import ZoneInfo

from fx_trader.config import ConfigError
from fx_trader.flows import forward
from fx_trader.ledger import records as led
from fx_trader.ledger.journal import LedgerWriteError, load, save
from fx_trader.models import Quote
from fx_trader.modes.config import ModesConfig
from fx_trader.modes.gate import guarded_submit
from fx_trader.modes.manager import ModeManager
from fx_trader.modes.rules import day_of
from fx_trader.predict.backtest import Costs
from fx_trader.runtime.convert import (
    LedgerOrderJournal,
    fill_id,
    ledger_fill,
    ledger_trade,
    trade_id,
)
from fx_trader.runtime.runtime import Runtime
from fx_trader.runtime.types import FetchQuotes
from fx_trader.runtime.virtual_restore import RestoreError, recorded_state
from fx_trader.storage import Store
from fx_trader.trading.records import UNSETTLED_STATES, OrderRequest, OrderState, Position
from fx_trader.trading.trader import Trader
from fx_trader.trading.virtual import VirtualAccount, VirtualConfig

_logger = logging.getLogger("fx_trader")
_SOURCE = "gmo_fx"
_ASSET = "fx"
_SELL = -1
# 国内の個人のFXの証拠金の上限の倍率
_MAX_ORDER_LEVERAGE = 25.0
# この脚の版の倍率(建玉の総額÷元手)の上限。これより大きい固定値は読まない
_MAX_CAP = 10.0
# 判断に使う気配の古さの上限(ミリ秒)。前向きの記録と同じ値
_MAX_AGE_MS = forward.MAX_AGE_MS
# 緊急停止中に、返しの時刻の決済を通すための理由。Traderの自動の理由(AUTO_REASONS)に含まれない
_EMERGENCY_EXIT_REASON = "unprotected"


# {
#   "責務": {"SettlementSettings": "脚の固定値を保持する"},
#   "フィールド": {
#     "account_id": "仮想口座の識別子", "capital_jpy": "元手(円)",
#     "cap": "建玉の総額÷元手の上限", "day_budget_jpy": "日の損失の予算(円)。逆指値の幅に使う",
#     "worst_day_floor_jpy": "1日の損益がこれ以下なら、以後は建てない(負)",
#     "latency_ms": "成行の約定の遅れ", "lot": "数量の単位(通貨)",
#     "order_leverage": "注文のレバレッジ", "max_late_s": "判断できる秒数",
#     "max_fill_s": "建ての約定を待つ秒数", "spec": "固定した時刻の決まり"
#   }
# }
@dataclass(frozen=True)
class SettlementSettings:
    account_id: str
    capital_jpy: float
    cap: float
    day_budget_jpy: float
    worst_day_floor_jpy: float
    latency_ms: int
    lot: int
    order_leverage: float
    max_late_s: int
    max_fill_s: int
    spec: forward.Frozen

    # {
    #   "責務": {"pairs": "対象の組"},
    #   "処理": ["固定の決まりの組を返す"],
    #   "引数": {},
    #   "戻り値": {"pairs": "銘柄の組"}
    # }
    @property
    def pairs(self) -> tuple[str, ...]:
        return self.spec.pairs

    # {
    #   "責務": {"exit_s": "仲値の時刻から返しまでの秒"},
    #   "処理": ["固定の決まりの値を返す"],
    #   "引数": {},
    #   "戻り値": {"exit_s": "秒"}
    # }
    @property
    def exit_s(self) -> int:
        return self.spec.exit_s


# {
#   "責務": {"load_settlement_settings": "設定と、参照する固定値を読んで検査する"},
#   "処理": [
#     "設定の allocator と、固定値の frozen_config は、設定と同じフォルダから読む",
#     "主の版の倍率の上限と遅れ、決まりの名前、元手と日の予算、停止の床を写す",
#     "倍率、レバレッジ、数量の単位、秒数、口座の識別子、決まりの向きと時刻を調べる"
#   ],
#   "引数": {"path": "設定ファイル"},
#   "戻り値": {"settings": "固定値"},
#   "エラー": {"ConfigError": "ファイルが読めない、項目が無い、値が範囲の外"}
# }
def load_settlement_settings(path: Path) -> SettlementSettings:
    try:
        own = tomllib.loads(path.read_text(encoding="utf-8"))
        allocator = tomllib.loads((path.parent / own["allocator"]).read_text(encoding="utf-8"))
        frozen_name = Path(allocator["settlement"]["frozen_config"]).name
        frozen = tomllib.loads((path.parent / frozen_name).read_text(encoding="utf-8"))
        main = allocator["main"]
        item = next(f for f in frozen["frozen"] if f["name"] == main["name_rule"])
        spec = forward.Frozen(
            **{
                **item,
                "registered": dt.date.fromisoformat(item["registered"]),
                "pairs": tuple(item["pairs"]),
                "latencies_ms": tuple(item["latencies_ms"]),
            }
        )
        settings = SettlementSettings(
            account_id=str(own["account_id"]),
            capital_jpy=float(allocator["capital_jpy"]),
            cap=float(main["settlement_cap"]),
            day_budget_jpy=float(allocator["day_budget_jpy"]),
            worst_day_floor_jpy=float(allocator["verdict"]["worst_day_floor_jpy"]),
            latency_ms=int(main["latency_ms"]),
            lot=int(own["lot"]),
            order_leverage=float(own["order_leverage"]),
            max_late_s=int(own["max_late_s"]),
            max_fill_s=int(own["max_fill_s"]),
            spec=spec,
        )
    except (OSError, KeyError, TypeError, ValueError, StopIteration) as error:
        raise ConfigError(f"決済日の脚の設定を読めません: {path.name}: {error}") from error
    valid = (
        led.valid_account_id(settings.account_id)
        and settings.account_id != led.ACCOUNT_MAIN
        and settings.capital_jpy > 0
        and 0 < settings.cap <= _MAX_CAP
        and settings.day_budget_jpy > 0
        and settings.worst_day_floor_jpy < 0
        and settings.latency_ms >= 0
        and settings.lot >= 1
        and 1 <= settings.order_leverage <= _MAX_ORDER_LEVERAGE
        # 建玉の証拠金が元手を超えない
        and settings.cap <= settings.order_leverage
        and 0 < settings.max_late_s <= settings.max_fill_s < spec.exit_s
        and spec.side == _SELL
        and spec.days == "settlement"
        and spec.entry_s == 0
        and all(pair.endswith("_JPY") for pair in spec.pairs)
    )
    if not valid:
        raise ConfigError(f"決済日の脚の設定の値が範囲の外です: {path.name}")
    return settings


# {
#   "責務": {"SettlementLeg": "決済日の売りの脚を、仮想口座1つで進める"},
#   "フィールド": {
#     "account": "仮想口座", "trader": "注文の窓口", "manager": "運用モードの管理",
#     "blocked": "真の間は新しく建てない関数。返しと逆指値は止めない",
#     "unrestored": "記録から口座を戻せなかったなら真。建てない",
#     "resume": "戻した建玉と逆指値の価格。最初の tick で窓口に引き継ぐまで持つ"
#   },
#   "補足": [
#     "残高と建玉は、記録の注文、約定、取引から戻します",
#     "建ての注文の番号は日と組で決まり、記録にあれば送り直しません"
#   ]
# }
class SettlementLeg:
    # {
    #   "責務": {"__init__": "仮想口座と注文の窓口を作り、記録から口座の状態を戻す"},
    #   "処理": ["口座を元手で作る", "記録から注文の番号、日の損益、建玉と残高を戻す"],
    #   "引数": {
    #     "ledger": "記録の保存先", "settings": "脚の固定値", "fetch": "気配を読む関数",
    #     "modes": "運用モードの設定", "costs": "手数料と滑り", "fx_holidays": "FXの休日(MM-DD)",
    #     "blocked": "新しい建てを止める関数"
    #   },
    #   "戻り値": [],
    #   "エラー": {"なし": "記録の失敗は緊急停止にして、建てない状態にする"}
    # }
    def __init__(
        self,
        ledger: Store,
        settings: SettlementSettings,
        fetch: FetchQuotes,
        modes: ModesConfig,
        costs: Costs,
        fx_holidays: Sequence[str],
        blocked: Callable[[], bool] = lambda: False,
    ) -> None:
        self.ledger = ledger
        self.settings = settings
        self.fetch = fetch
        self.blocked = blocked
        self.holidays = frozenset(fx_holidays)
        self.zone = ZoneInfo(settings.spec.tz)
        self.anchor = dt.time.fromisoformat(settings.spec.anchor)
        name = f"{_SOURCE}-{settings.account_id}"
        self.account = VirtualAccount(
            name, settings.capital_jpy, VirtualConfig(costs, latency_ms=settings.latency_ms)
        )
        journal = LedgerOrderJournal(
            ledger, lambda symbol: _ASSET, lambda client_id: None, settings.account_id
        )
        self.trader = Trader(self.account, journal)
        self.manager = ModeManager.open(
            ledger,
            replace(modes, budget_yen=settings.capital_jpy),
            settings.pairs,
            settings.account_id,
        )
        self.sent: set[str] = set()
        self.day_pnl: dict[int, float] = {}
        self.unrestored = False
        self.resume: tuple[list[Position], dict[str, float]] | None = None
        self._restore()
        self.last: dict[str, Quote] = {}
        self.since: dict[str, int] = {}
        # 約定を待つ建ての注文の番号と、待つ期限
        self.waiting: dict[str, int] = {}
        self.saved: set[str] = set()
        self.logged = 0
        self.skipped: dt.date | None = None
        self.stopping = False

    # {
    #   "責務": {"_restore": "記録から、送った注文の番号、日の損益、建玉と残高を戻す"},
    #   "処理": [
    #     "この口座の注文の番号と、取引の日の損益を読む",
    #     "未決済の建玉と残高を口座へ戻し、逆指値の価格は最初の tick まで持つ",
    #     "読めないか食い違う時は、建玉を戻さず緊急停止にする"
    #   ],
    #   "引数": {},
    #   "戻り値": []
    # }
    def _restore(self) -> None:
        account_id = self.settings.account_id
        try:
            orders = load(self.ledger, led.Order)
            fills = load(self.ledger, led.Fill)
            trades = load(self.ledger, led.Trade)
            state = recorded_state(orders, fills, trades, account_id, self.settings.capital_jpy)
            foreign = [h.symbol for h in state.holdings if h.symbol not in self.settings.pairs]
            if foreign:
                raise RestoreError(f"この脚の組でない建玉があります: {foreign}")
            positions = self.account.restore(state.holdings, state.cash, state.serial)
        except (sqlite3.Error, AttributeError, KeyError, TypeError, ValueError) as error:
            _logger.error("決済日の脚は記録から戻せないため、建てません: %s", error)
            self.unrestored = True
            self.trader.emergency_stop("restore_failed", f"記録から戻せません: {error}", 0)
            return
        self.sent = {o.order_id for o in orders if o.account_id == account_id}
        for trade in trades:
            if trade.account_id == account_id:
                self._count(trade.exit_ms, trade.pnl)
        if positions:
            stops = {
                p.position_id: price
                for p, price in zip(positions, state.stop_prices, strict=True)
                if price is not None
            }
            self.resume = (list(positions), stops)
            _logger.warning("決済日の脚の建玉を記録から戻しました: %d件", len(positions))

    # {
    #   "責務": {"finished": "止める手順が終わったかを返す"},
    #   "処理": ["止める途中で、建玉も確定していない注文も無いか調べる"],
    #   "引数": {},
    #   "戻り値": {"finished": "終わっていれば真"}
    # }
    @property
    def finished(self) -> bool:
        pending = any(
            o.state in UNSETTLED_STATES for o in self.trader.orders if o.purpose != "stop"
        )
        return self.stopping and not self.account.list_positions() and not pending

    # {
    #   "責務": {"request_stop": "新しい建てをやめて、建玉を返す手順を始める"},
    #   "処理": ["止める印を付ける。返しは次の tick で行う"],
    #   "引数": {"now_ms": "現在の時刻"},
    #   "戻り値": []
    # }
    def request_stop(self, now_ms: int) -> None:
        self.stopping = True

    # {
    #   "責務": {"tick": "気配を口座へ渡し、返し、建て、記録を1回分進める"},
    #   "処理": [
    #     "戻した建玉があれば、最初に逆指値の価格と合わせて窓口へ引き継ぐ",
    #     "今の時刻までの新しい気配を時刻の順に渡す。期限を過ぎた建ての注文は先に取り消す",
    #     "止める途中は建玉を返す。それ以外は返しの時刻の建玉を返し、建てる条件なら建てる",
    #     "窓口の定期の処理を進め、約定と取引を記録する"
    #   ],
    #   "引数": {"now_ms": "現在の時刻"},
    #   "戻り値": [],
    #   "エラー": {"sqlite3.Error": "気配か記録を読み書きできない"}
    # }
    def tick(self, now_ms: int) -> None:
        # 気配より先に引き継ぐ。逆指値の価格が無いまま step すると、建玉は決済される
        if self.resume is not None:
            self.trader.startup(*self.resume, now_ms)
            self.resume = None
        self._ingest(now_ms)
        self._expire(now_ms)
        if self.stopping:
            for client_id in list(self.waiting):
                self._cancel(client_id, now_ms)
            if self.account.list_positions():
                self.trader.close_all("shutdown", now_ms)
        else:
            self._exit(now_ms)
            self._enter(now_ms)
        self.trader.step(now_ms)
        self._flush()

    # {
    #   "責務": {"close": "残った約定と取引を記録する"},
    #   "処理": ["記録の追記を行う"],
    #   "引数": {"now_ms": "現在の時刻"},
    #   "戻り値": []
    # }
    def close(self, now_ms: int) -> None:
        self._flush()

    # {
    #   "責務": {"_ingest": "今の時刻までの新しい気配を口座へ渡す"},
    #   "処理": [
    #     "組ごとに前回の続きから読む。最初は古さの上限だけ遡る",
    #     "気配の時刻の順に、期限切れの取消、約定、窓口の処理を行う"
    #   ],
    #   "引数": {"now_ms": "現在の時刻"},
    #   "戻り値": []
    # }
    def _ingest(self, now_ms: int) -> None:
        quotes: list[Quote] = []
        for pair in self.settings.pairs:
            start = self.since.get(pair, now_ms - _MAX_AGE_MS)
            found = self.fetch(_SOURCE, pair, start, now_ms + 1)
            quotes.extend(found)
            if found:
                self.since[pair] = max(q.ts_ms for q in found) + 1
        for quote in sorted(quotes, key=lambda q: (q.ts_ms, q.symbol)):
            self._expire(quote.ts_ms)
            self.last[quote.symbol] = quote
            self.account.on_quote(quote)
            if self.account.list_positions() or self.waiting:
                self.trader.step(quote.ts_ms)

    # {
    #   "責務": {"_expire": "約定の期限を過ぎた建ての注文を取り消す"},
    #   "処理": ["約定や拒否で終わった注文は待ちから外す", "期限を過ぎた受付済みの注文は取り消す"],
    #   "引数": {"ts_ms": "時刻"},
    #   "戻り値": []
    # }
    def _expire(self, ts_ms: int) -> None:
        for client_id, until in list(self.waiting.items()):
            order = self.account.get_order(client_id)
            if order is None or order.state != OrderState.ACCEPTED:
                del self.waiting[client_id]
            elif ts_ms >= until:
                self._cancel(client_id, ts_ms)

    # {
    #   "責務": {"_cancel": "建ての注文を取り消して記録する"},
    #   "処理": ["口座の注文を取り消し、窓口の定期の処理で記録する"],
    #   "引数": {"client_id": "注文の番号", "ts_ms": "時刻"},
    #   "戻り値": []
    # }
    def _cancel(self, client_id: str, ts_ms: int) -> None:
        order = self.account.get_order(client_id)
        if order is not None and order.state == OrderState.ACCEPTED:
            self.account.cancel_order(client_id, ts_ms)
            self.trader.step(ts_ms)
        self.waiting.pop(client_id, None)

    # {
    #   "責務": {"_anchor_ms": "日付の仲値の時刻をミリ秒にする"},
    #   "処理": ["現地の日付と時刻を合わせる"],
    #   "引数": {"day": "現地の日付"},
    #   "戻り値": {"ts_ms": "UTCのエポックミリ秒"}
    # }
    def _anchor_ms(self, day: dt.date) -> int:
        return int(dt.datetime.combine(day, self.anchor, self.zone).timestamp() * 1000)

    # {
    #   "責務": {"_local_day": "時刻の現地の日付を返す"},
    #   "処理": ["決まりの時間帯に直す"],
    #   "引数": {"ts_ms": "時刻"},
    #   "戻り値": {"day": "日付"}
    # }
    def _local_day(self, ts_ms: int) -> dt.date:
        return dt.datetime.fromtimestamp(ts_ms / 1000, self.zone).date()

    # {
    #   "責務": {"_exit": "返しの時刻を過ぎた建玉を返す。緊急停止中でも返す"},
    #   "処理": [
    #     "建てた日の仲値の時刻に返しまでの秒を足した時刻で、返しの手順を始める",
    #     "緊急停止中は、Traderが自動の理由horizonを登録しないため、理由unprotectedで登録する",
    #     "通常時の理由はhorizonのままにする"
    #   ],
    #   "引数": {"now_ms": "現在の時刻"},
    #   "戻り値": [],
    #   "補足": [
    #     "unprotectedは、緊急停止中も決済を通す理由(計画の11番)。逆指値の失敗の意味では使わない",
    #     "記録の検証では、緊急停止中のunprotectedを返しとして読む"
    #   ]
    # }
    def _exit(self, now_ms: int) -> None:
        closing = self.trader.closing
        reason = _EMERGENCY_EXIT_REASON if self.trader.emergency else "horizon"
        for position in self.account.list_positions():
            due = self._anchor_ms(self._local_day(position.entry_ms)) + self.settings.exit_s * 1000
            if now_ms >= due and position.position_id not in closing:
                self.trader.request_close(position.position_id, reason, now_ms)

    # {
    #   "責務": {"_enter": "決済日の仲値の直後なら、全部の組を売る"},
    #   "処理": [
    #     "仲値の時刻から判断できる秒数の間だけ。対象の日で、FXの休日でないことを調べる",
    #     "止められている時と、停止の床より悪い日が記録にある時は建てない",
    #     "全部の組に新しい気配があり、最小の数量に届く時だけ建てる",
    #     "建玉の総額の上限を組の数で割り、判断の時の買値で数量の単位に切り下げる",
    #     "逆指値は、全部の組が届いた時の損失が日の予算になる幅にする"
    #   ],
    #   "引数": {"now_ms": "現在の時刻"},
    #   "戻り値": []
    # }
    def _enter(self, now_ms: int) -> None:
        s = self.settings
        day = self._local_day(now_ms)
        start = self._anchor_ms(day)
        if not start <= now_ms < start + s.max_late_s * 1000:
            return
        if day.strftime("%m-%d") in self.holidays or day not in forward.target_days(s.spec, day):
            return
        ids = {pair: f"{s.account_id}-{day:%Y%m%d}-{pair}" for pair in s.pairs}
        if self.unrestored:
            return self._skip(day, "記録から口座を戻せていません")
        if self.sent.intersection(ids.values()):
            return
        if self.blocked():
            return self._skip(day, "運転が緊急停止か評価の停止の状態です")
        if any(pnl <= s.worst_day_floor_jpy for pnl in self.day_pnl.values()):
            return self._skip(day, "1日の損失が停止の床に達した記録があります")
        per_pair = s.cap * s.capital_jpy / len(s.pairs)
        sizes: dict[str, tuple[float, float]] = {}
        for pair in s.pairs:
            quote = self.last.get(pair)
            if (
                quote is None
                or now_ms - quote.ts_ms > _MAX_AGE_MS
                or not 0 < quote.bid <= quote.ask
            ):
                # 判断できる秒数の間は、次の tick でやり直す
                return self._skip(day, f"気配が古いか不正です: {pair}")
            bid = float(quote.bid)
            units = math.floor(per_pair / bid / s.lot) * s.lot
            if units < s.lot:
                return self._skip(day, f"最小の数量に届きません: {pair}")
            sizes[pair] = (units, bid)
        stop_ratio = s.day_budget_jpy / (s.cap * s.capital_jpy)
        for pair, (units, bid) in sizes.items():
            client_id = ids[pair]
            self.sent.add(client_id)
            request = OrderRequest(client_id, pair, _SELL, units, s.order_leverage, now_ms)
            result = guarded_submit(
                self.manager, self.trader, request, bid * (1 + stop_ratio), "virtual"
            )
            if result.reason == "ok":
                self.waiting[client_id] = start + s.max_fill_s * 1000
            else:
                _logger.warning("決済日の脚の注文を送れません: %s: %s", pair, result.reason)

    # {
    #   "責務": {"_skip": "建てない理由を、1日に1回だけログに残す"},
    #   "処理": ["同じ日の2回目からは出さない"],
    #   "引数": {"day": "日付", "why": "理由"},
    #   "戻り値": []
    # }
    def _skip(self, day: dt.date, why: str) -> None:
        if self.skipped != day:
            self.skipped = day
            _logger.warning("決済日の脚は建てません(%s): %s", day, why)

    # {
    #   "責務": {"_count": "決済した取引の損益を、取引日ごとに足す"},
    #   "処理": ["決済の時刻の取引日に足す"],
    #   "引数": {"exit_ms": "決済の時刻", "pnl": "損益(円)"},
    #   "戻り値": []
    # }
    def _count(self, exit_ms: int, pnl: float) -> None:
        day = day_of(exit_ms)
        self.day_pnl[day] = self.day_pnl.get(day, 0.0) + pnl

    # {
    #   "責務": {"_flush": "まだ記録していない約定と取引を追記し、窓口の通知をログに出す"},
    #   "処理": [
    #     "1回の保存で追記し、できなければ緊急停止にして次の呼び出しでやり直す",
    #     "保存できた取引は日の損益に足す"
    #   ],
    #   "引数": {},
    #   "戻り値": []
    # }
    def _flush(self) -> None:
        for alert in self.trader.alerts[self.logged :]:
            _logger.warning("決済日の脚: %s %s", alert.code, alert.message)
        self.logged = len(self.trader.alerts)
        fills = [f for f in self.account.list_fills() if fill_id(f) not in self.saved]
        closed = [t for t in self.account.closed_trades() if trade_id(t) not in self.saved]
        if not fills and not closed:
            return
        account_id = self.settings.account_id
        records = [ledger_fill(f, account_id) for f in fills]
        records += [ledger_trade(t, _ASSET, None, None, account_id) for t in closed]
        try:
            save(self.ledger, records)
        except LedgerWriteError as error:
            _logger.error("決済日の脚の記録に失敗しました: %s", error)
            self.trader.emergency_stop(
                "ledger_write_failed", "記録を書けません", self.account.now_ms
            )
            return
        self.saved.update(fill_id(f) for f in fills)
        self.saved.update(trade_id(t) for t in closed)
        for trade in closed:
            self._count(trade.exit_ms, trade.pnl)


# {
#   "責務": {"WithSettlement": "運転と決済日の脚を、run_loop の1つの対象として進める"},
#   "フィールド": {"runtime": "版で取引する運転", "leg": "決済日の脚"},
#   "補足": [
#     "運転のどれかの口座が緊急停止か評価の停止の間は、脚も新しく建てません",
#     "脚の処理の失敗は運転の失敗として扱い、運転も緊急停止になります"
#   ]
# }
class WithSettlement:
    # {
    #   "責務": {"__init__": "運転と脚を束ね、脚の止める条件を運転につなぐ"},
    #   "処理": ["版が決まって運転を作り直した場合に備え、脚の止める印を戻す"],
    #   "引数": {"runtime": "運転", "leg": "脚"},
    #   "戻り値": []
    # }
    def __init__(self, runtime: Runtime, leg: SettlementLeg) -> None:
        self.runtime = runtime
        self.leg = leg
        if leg.settings.account_id in runtime.account_ids:
            raise ConfigError(f"口座の識別子が重なっています: {leg.settings.account_id}")
        leg.stopping = False
        leg.blocked = lambda: any(
            slot.trader.emergency or not slot.evaluating for slot in runtime.slots.values()
        )

    # {
    #   "責務": {"stopping": "止める手順の途中かを返す"},
    #   "処理": ["運転の値を返す"],
    #   "引数": {},
    #   "戻り値": {"stopping": "途中なら真"}
    # }
    @property
    def stopping(self) -> bool:
        return self.runtime.stopping

    # {
    #   "責務": {"finished": "運転と脚の両方の止める手順が終わったかを返す"},
    #   "処理": ["両方の値を調べる"],
    #   "引数": {},
    #   "戻り値": {"finished": "終わっていれば真"}
    # }
    @property
    def finished(self) -> bool:
        return self.runtime.finished and self.leg.finished

    # {
    #   "責務": {"tick": "運転と脚を1回分進める"},
    #   "処理": ["運転の後に脚を進める"],
    #   "引数": {"now_ms": "現在の時刻"},
    #   "戻り値": []
    # }
    def tick(self, now_ms: int) -> None:
        self.runtime.tick(now_ms)
        self.leg.tick(now_ms)

    # {
    #   "責務": {"request_stop": "両方の止める手順を始める"},
    #   "処理": ["運転と脚へ渡す"],
    #   "引数": {"now_ms": "現在の時刻"},
    #   "戻り値": []
    # }
    def request_stop(self, now_ms: int) -> None:
        self.runtime.request_stop(now_ms)
        self.leg.request_stop(now_ms)

    # {
    #   "責務": {"fault": "tick の失敗を運転へ渡す"},
    #   "処理": ["運転が全口座を緊急停止にする。脚は建てなくなる"],
    #   "引数": {"now_ms": "現在の時刻", "error": "例外"},
    #   "戻り値": []
    # }
    def fault(self, now_ms: int, error: Exception) -> None:
        self.runtime.fault(now_ms, error)

    # {
    #   "責務": {"give_up": "続けて失敗した時の扱いを運転へ渡す"},
    #   "処理": ["運転の処理を呼ぶ"],
    #   "引数": {"now_ms": "現在の時刻", "error": "例外", "faults": "回数"},
    #   "戻り値": []
    # }
    def give_up(self, now_ms: int, error: Exception, faults: int) -> None:
        self.runtime.give_up(now_ms, error, faults)

    # {
    #   "責務": {"close": "脚の記録を書いてから、運転を閉じる"},
    #   "処理": ["両方の終わりの処理を呼ぶ"],
    #   "引数": {"now_ms": "現在の時刻"},
    #   "戻り値": []
    # }
    def close(self, now_ms: int) -> None:
        self.leg.close(now_ms)
        self.runtime.close(now_ms)
