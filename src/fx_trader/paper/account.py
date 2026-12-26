# {
#   "責務": {"paper.account": "1分ずつ届く足で、注文、約定、決済を進める仮想の口座"},
#   "補足": [
#     "注文は送りません",
#     "約定と決済の価格は、過去データの模擬(executionとbacktest)と同じ関数で求めます",
#     "枠、証拠金、損失の見込み、日の損失の上限は、portfolioの口座の模擬と同じ決まりです",
#     "決済の方式は、終わった足と、期限内に出た同じ版の合図だけで判定します",
#     "1日後の建玉は3時30分で閉じず、日の締めで評価と持ち越しの費用の行を足します",
#     "評価の値は、区切りの前に終わった最後の足の終値です。区切りに始まる足の終値を使う",
#     "過去データの模擬とは、日への分け方が1分の値動きの分だけ違います。取引の損益は同じです",
#     "金額はDecimalで計算します。価格はfloatで判定し、Decimal(str(値))にして使います",
#     "約定の足の始まりの2秒前までに終わらない判断は、注文にせず遅れ(late)として残します",
#     "口座は保存せず、追記する行を返します。呼び出し側がまとめて保存します"
#   ]
# }
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from decimal import ROUND_FLOOR, Decimal
from types import SimpleNamespace
from typing import Protocol

import numpy as np

from fx_trader.equities import trading_venue
from fx_trader.models import MINUTE_MS
from fx_trader.paper.store import AccountState, Row
from fx_trader.predict.backtest import (
    Costs,
    InstrumentCarry,
    _fill,
    _passed,
    _stop_price,
    carry_days,
    entry_start_ms,
    market_exit_price,
    open_exit_reason,
    stop_touched,
)
from fx_trader.predict.config import POSITION_MODES, PredictConfig
from fx_trader.predict.execution import (
    ExitState,
    Plan,
    entry_limit_price,
    reprediction_exit,
    step_exit,
    take_profit_offset,
)
from fx_trader.predict.portfolio import (
    Options,
    _group_of,
    _lot_size,
    _market_class,
    _plan,
    _quote_currency,
    _spot_sell,
    _venue_order,
    asset_of,
    price_key,
)
from fx_trader.predict.registry import LiveSignal
from fx_trader.predict.series import Series
from fx_trader.predict.sessions import (
    TRADING_DAY_SHIFT_MS,
    day_boundaries,
    day_start,
    forced_exit_ms,
    is_day_horizon,
    next_close_all,
    no_entry,
    trading_day,
    venue_market,
)

# 判定の口座と研究の口座の名前
JUDGE = "judge"
RESEARCH = "research"
# 候補の口座の名前。判定の口座と同じ予算、1倍、quote_tail の制限で、新しい組み合わせを比べる
CANDIDATE = "candidate"
_SYMBOL_PREFIX = "symbol:"
# 上限の比較の許し。口座の模擬と同じ値
_TOLERANCE = Decimal("1e-9")
# これ以下の取引額は建てない。口座の模擬と同じ値
_MIN_AMOUNT_SHARE = Decimal("1e-9")
_DAY_MS = 86_400_000
_HOUR_MS = 3_600_000
# 判断は、最初の約定の足の始まりの、この時間より前に終わらせる
_DECISION_MARGIN_MS = 2_000
# 決済の時刻をこれだけ過ぎても足が届かない1日後の建玉は、最後の足で決済する。
# 週末と休日の閉じた時間より長くする
_STALE_MS = 4 * _DAY_MS
# 新しく建てる判断に使う円の値の古さの上限。週末と年末年始の休場を超える長さにする。
# 気配の取得が止まった時に、何日も前の値で建てないための上限。決済と評価には使わない
ENTRY_RATE_MAX_AGE_MS = 5 * _DAY_MS


# {
#   "責務": {"BarRow": "1分の中値の足を保持する"},
#   "フィールド": {
#     "ts_ms": "足の開始", "open": "始値", "high": "高値", "low": "安値", "close": "終値",
#     "spread": "足の終わりのスプレッド"
#   }
# }
@dataclass(frozen=True)
class BarRow:
    ts_ms: int
    open: float
    high: float
    low: float
    close: float
    spread: float


# {
#   "責務": {"Rates": "価格の通貨を円に直す値を返すものの形を表す"},
#   "フィールド": {}
# }
class Rates(Protocol):
    # {
    #   "責務": {"at": "指定の時刻以前に終わった足の、円の値を返す"},
    #   "処理": ["実装ごとに値を探す"],
    #   "引数": {
    #     "currency": "通貨", "ts_ms": "時刻", "venue": "取引先",
    #     "max_age_ms": "使う足の古さの上限。Noneなら上限なし"
    #   },
    #   "戻り値": {"rate": "円の値。分からなければNone"}
    # }
    def at(
        self, currency: str, ts_ms: int, venue: str, *, max_age_ms: int | None = None
    ) -> float | None: ...


# {
#   "責務": {"AccountSpec": "仮想の口座の名前、予算、レバレッジ、対象の銘柄を保持する"},
#   "フィールド": {
#     "name": "口座の名前", "budget_yen": "基準予算(円)",
#     "leverage": "区分ごとのレバレッジ。ない区分は1倍", "symbols": "対象の価格のキー。Noneは全部"
#   }
# }
@dataclass
class AccountSpec:
    name: str
    budget_yen: Decimal
    leverage: Mapping[str, Decimal]
    symbols: frozenset | None


# {
#   "責務": {"symbol_account": "銘柄ごとの台帳の名前を作る"},
#   "処理": ["取得元と銘柄をつなぐ"],
#   "引数": {"source": "取得元", "symbol": "銘柄"},
#   "戻り値": {"name": "symbol:取得元:銘柄"}
# }
def symbol_account(source: str, symbol: str) -> str:
    return _SYMBOL_PREFIX + price_key(source, symbol)


# {
#   "責務": {"account_specs": "判定、研究、候補、銘柄ごとの台帳の口座を作る"},
#   "処理": [
#     "判定の口座は基準予算の1倍にする",
#     "研究の口座は研究の予算と、設定のレバレッジにする",
#     "候補の口座は、判定の口座と同じ基準予算の1倍にする",
#     "銘柄ごとの台帳は、基準予算の1倍で、その銘柄だけにする"
#   ],
#   "引数": {"config": "予測の設定", "symbols": "(取得元, 銘柄)の一覧"},
#   "戻り値": {"specs": "判定、研究、候補、銘柄の順の口座"}
# }
def account_specs(config: PredictConfig, symbols: Sequence[tuple[str, str]]) -> list[AccountSpec]:
    settings = config.portfolio
    budget = _money(settings.budget_yen)
    leverage = {name: _money(value) for name, value in settings.research_leverage.items()}
    specs = [
        AccountSpec(JUDGE, budget, {}, None),
        AccountSpec(RESEARCH, _money(settings.research_budget_yen), leverage, None),
        AccountSpec(CANDIDATE, budget, {}, None),
    ]
    for source, symbol in symbols:
        keys = frozenset((price_key(source, symbol),))
        specs.append(AccountSpec(symbol_account(source, symbol), budget, {}, keys))
    return specs


# {
#   "責務": {"_Booked": "持ち越した建玉の、締めた取引日の評価と費用を保持する"},
#   "フィールド": {
#     "day": "取引日", "price": "評価の値(中値)", "amount": "その日の評価と費用の合計(円)"
#   }
# }
@dataclass(frozen=True)
class _Booked:
    day: int
    price: Decimal
    amount: Decimal


# {
#   "責務": {"_Order": "枠を持つ建ての注文と、約定した後の建玉を保持する"},
#   "フィールド": {
#     "version": "版", "pred_ms": "予測の時刻", "source": "取引先", "symbol": "取引先の銘柄",
#     "direction": "向き", "entry": "marketかlimit", "limit_price": "指値",
#     "quantity": "数量", "margin": "確保した証拠金", "risk": "確保した損失の見込み",
#     "rate": "建てる判断の時の円の値", "first_ms": "約定する最初の足の開始",
#     "last_ms": "指値が有効な最後の足の開始", "release_ms": "約定しない場合に枠を返す時刻",
#     "stop_width": "損切りの幅", "target_offset": "利益確定までの価格差。0はなし",
#     "horizon_min": "建玉を持つ最長の分", "asset": "通貨の名前", "group": "証拠金のグループ",
#     "next_ms": "待ちの注文が次に調べる足の開始", "entry_ms": "約定した足の開始。待ちはNone",
#     "entry_price": "建値", "last": "建玉で最後に調べた足", "touched": "損切りの水準に届いたか",
#     "trade_ms": "建てた合図の入力の最後の約定の足の開始。なければNone",
#     "quote_tail": "建てた合図の入力に、気配の中値の足が混じればTrue",
#     "atr": "建てた合図のATR。有限でなければnan", "trail_start_atr": "追いかけ始める倍率",
#     "trail_gap_atr": "追いかける水準までの倍率。0は追いかけない",
#     "repredict": "予想し直して決済する場合はTrue",
#     "exit_state": "追いかける決済の状態", "trailed": "最後の足が届いた追いかける水準",
#     "previous": "建玉で最後の足の1つ前に調べた足",
#     "booked": "締めた取引日の評価と費用(古い順)"
#   }
# }
@dataclass(eq=False)
class _Order:
    version: str
    pred_ms: int
    source: str
    symbol: str
    direction: int
    entry: str
    limit_price: float | None
    quantity: Decimal
    margin: Decimal
    risk: Decimal
    rate: Decimal
    first_ms: int
    last_ms: int
    release_ms: int
    stop_width: float
    target_offset: float
    horizon_min: int
    asset: str
    group: str
    next_ms: int
    entry_ms: int | None = None
    entry_price: float | None = None
    last: BarRow | None = None
    touched: bool = False
    trade_ms: int | None = None
    quote_tail: bool = False
    atr: float = math.nan
    trail_start_atr: float = 0.0
    trail_gap_atr: float = 0.0
    repredict: bool = False
    exit_state: ExitState = ExitState()
    trailed: float | None = None
    previous: BarRow | None = None
    booked: list[_Booked] = field(default_factory=list)

    # {
    #   "責務": {"key": "価格のキーを返す"},
    #   "処理": ["取引先と銘柄をつなぐ"],
    #   "引数": {},
    #   "戻り値": {"key": "キー"}
    # }
    @property
    def key(self) -> str:
        return price_key(self.source, self.symbol)

    # {
    #   "責務": {"level": "損切りの水準を返す"},
    #   "処理": ["建値から幅の分だけ不利にする"],
    #   "引数": {},
    #   "戻り値": {"level": "価格"}
    # }
    @property
    def level(self) -> float:
        return self.entry_price - self.direction * self.stop_width

    # {
    #   "責務": {"target": "利益確定の指値を返す"},
    #   "処理": ["幅があれば建値から有利にする"],
    #   "引数": {},
    #   "戻り値": {"target": "指値。置かなければNone"}
    # }
    @property
    def target(self) -> float | None:
        if not self.target_offset > 0:
            return None
        return float(self.entry_price + self.direction * self.target_offset)

    # {
    #   "責務": {"carried": "3時30分で閉じずに持ち越す、1日後の注文か返す"},
    #   "処理": ["時間幅が1日後か調べる"],
    #   "引数": {},
    #   "戻り値": {"carried": "1日後ならTrue"}
    # }
    @property
    def carried(self) -> bool:
        return is_day_horizon(self.horizon_min)

    # {
    #   "責務": {"close_all_ms": "建玉の全決済の時刻を返す"},
    #   "処理": ["約定した足の後の最初の3時30分にする。1日後は全決済しない"],
    #   "引数": {},
    #   "戻り値": {"close_ms": "時刻。全決済しない建玉はNone"}
    # }
    @property
    def close_all_ms(self) -> int | None:
        return None if self.carried else int(next_close_all(self.entry_ms))

    # {
    #   "責務": {"horizon_ms": "建玉の時間の期限を返す"},
    #   "処理": [
    #     "1日後は、市場の種類で決まる1日後の決済の時刻にする",
    #     "他は、約定した足の開始に時間幅を足す"
    #   ],
    #   "引数": {},
    #   "戻り値": {"horizon_ms": "時刻"}
    # }
    @property
    def horizon_ms(self) -> int:
        if self.carried:
            return forced_exit_ms(self.entry_ms, self.horizon_min, venue_market(self.source))
        return self.entry_ms + self.horizon_min * MINUTE_MS


# {
#   "責務": {"PaperAccount": "1つの仮想の口座の注文と建玉を進める"},
#   "フィールド": {
#     "spec": "口座の条件", "config": "予測の設定", "_orders": "待ちの注文と建玉",
#     "_cancelled": "取り消したが、枠をまだ返していない注文",
#     "_realized": "取引日ごとの確定損益", "_counts": "取引日ごとの取引数",
#     "_earlier": "決済の取引日ごとの、確定損益のうち前の日の評価と費用にした分",
#     "_signals": "予想し直して決済する版の、予測の時刻と(向き, 期待値)",
#     "_closed": "締めた最後の取引日。締めていなければNone",
#     "_parts": "決済の取引日ごとの、(版, 予測の時刻)ごとの確定損益から前の日の分を引いた値"
#   },
#   "処理": [
#     "同じ時刻の合図を受けて、建てるか決める",
#     "足を受けて、約定と決済を進める",
#     "全決済と、持ち越す建玉の評価と、日の締めをする"
#   ]
# }
class PaperAccount:
    # {
    #   "責務": {"__init__": "口座の条件と、組み立て直した状態から口座を作る"},
    #   "処理": [
    #     "待ちの注文は、最後に処理した足の次から調べる",
    #     "建玉は、最後に処理した足で損切りに届いたか調べ直す",
    #     "建玉の追いかける決済の状態と、締めた日の評価と費用を戻す",
    #     "予想し直す決済の合図を戻す"
    #   ],
    #   "引数": {
    #     "spec": "口座の条件", "config": "予測の設定",
    #     "state": "状態。建玉がある場合は、last_barsにそのキーの最後の足が必要"
    #   },
    #   "戻り値": [],
    #   "エラー": {"KeyError": "建玉のキーの足がない"}
    # }
    def __init__(self, spec: AccountSpec, config: PredictConfig, state: AccountState) -> None:
        self.spec = spec
        self.config = config
        self._realized = dict(state.realized)
        self._counts = dict(state.trade_counts)
        self._earlier = dict(state.earlier)
        self._signals = {version: dict(found) for version, found in state.signals.items()}
        self._closed = state.closed_day
        self._parts = {day: dict(found) for day, found in state.parts.items()}
        self._orders: list[_Order] = []
        for record in state.positions:
            order = _restored(record)
            order.entry_ms = record["entry_ms"]
            order.entry_price = float(record["entry_price"])
            order.last = state.last_bars[order.key]
            order.touched = stop_touched(_series(order.last), 0, order.direction, order.level)
            order.previous = state.previous_bars.get(order.key)
            _restore_exit(order, record.get("exit"))
            order.booked = _restored_booked(record.get("marks") or ())
            self._orders.append(order)
        for record in state.pending:
            order = _restored(record)
            cursor = state.cursors.get(order.key)
            if cursor is not None:
                order.next_ms = max(order.first_ms, cursor + MINUTE_MS)
            self._orders.append(order)
        self._cancelled = [_restored(record) for record in state.cancelled]

    # {
    #   "責務": {"open_keys": "待ちの注文か建玉がある価格のキーを返す"},
    #   "処理": ["キーを集める"],
    #   "引数": {},
    #   "戻り値": {"keys": "キーの集合"}
    # }
    def open_keys(self) -> set[str]:
        return {order.key for order in self._orders}

    # {
    #   "責務": {"pending_next": "待ちの注文が次に必要な足の開始を、キーごとに返す"},
    #   "処理": ["キーごとに最も早い時刻を選ぶ"],
    #   "引数": {},
    #   "戻り値": {"needed": "キーと足の開始"}
    # }
    def pending_next(self) -> dict[str, int]:
        needed: dict[str, int] = {}
        for order in self._orders:
            if order.entry_ms is None:
                needed[order.key] = min(order.next_ms, needed.get(order.key, order.next_ms))
        return needed

    # {
    #   "責務": {"overdue_keys": "指定の全決済の時刻を過ぎて残る建玉と待ちのキーを返す"},
    #   "処理": ["全決済の対象の注文のキーを集める"],
    #   "引数": {"close_ms": "全決済の時刻"},
    #   "戻り値": {"keys": "キーの集合"}
    # }
    def overdue_keys(self, close_ms: int) -> set[str]:
        return {order.key for order in self._orders if _due_for_close(order, close_ms)}

    # {
    #   "責務": {"traded": "取引日に決済した取引があるか返す"},
    #   "処理": ["取引数を調べる"],
    #   "引数": {"day": "取引日"},
    #   "戻り値": {"traded": "あればTrue"}
    # }
    def traded(self, day: int) -> bool:
        return self._counts.get(day, 0) > 0

    # {
    #   "責務": {"closed_pnl": "取引日に決済した取引の損益のうち、その日の分を返す"},
    #   "処理": ["確定損益から、前の日の評価と費用にした分を引く"],
    #   "引数": {"day": "取引日"},
    #   "戻り値": {"pnl": "円。取引がなければ0"},
    #   "補足": ["その日の評価と費用の行を足すと、記録のday_pnlと同じ値になります"]
    # }
    def closed_pnl(self, day: int) -> Decimal:
        return self._realized.get(day, Decimal(0)) - self._earlier.get(day, Decimal(0))

    # {
    #   "責務": {"closed_parts": "取引日に決済した取引の、その日の分の損益を建玉ごとに返す"},
    #   "処理": ["(版, 予測の時刻)ごとの、確定損益から前の日の評価と費用を引いた値を写す"],
    #   "引数": {"day": "取引日"},
    #   "戻り値": {"parts": "(版, 予測の時刻)と円の対応"}
    # }
    def closed_parts(self, day: int) -> dict[tuple[str, int], Decimal]:
        return dict(self._parts.get(day, {}))

    # {
    #   "責務": {"_exit_day": "決済を数える取引日を返す"},
    #   "処理": ["決済の時刻の取引日と、締めた最後の日の次の日の、遅い方にする"],
    #   "引数": {"exit_ms": "決済の時刻"},
    #   "戻り値": {"day": "取引日"},
    #   "補足": ["締めた日の記録と、後で読み直す日の損益を食い違わせないためです"]
    # }
    def _exit_day(self, exit_ms: int) -> int:
        day = int(trading_day(exit_ms))
        return day if self._closed is None else max(day, self._closed + 1)

    # {
    #   "責務": {"on_signal": "合図1件で、建てるか決める"},
    #   "処理": ["同じ時刻の合図が1件の場合として扱う"],
    #   "引数": {"signal": "合図", "options": "版の条件", "rates": "円の値"},
    #   "戻り値": {"rows": "追記する行"}
    # }
    def on_signal(self, signal: LiveSignal, options: Options, rates: Rates) -> list[Row]:
        return self.on_signals([(signal, options)], rates)

    # {
    #   "責務": {"on_signals": "同じ予測の時刻の合図をまとめて受けて、建てるか決める"},
    #   "処理": [
    #     "予測の時刻の足までを処理した後に呼ぶ",
    #     "建玉の枠と向きの対立は、symbolは通貨ごと、horizonは通貨と時間幅の組ごとにする",
    #     "枠を返す時刻を過ぎた取消を忘れる",
    #     "対象の銘柄で、予測の時刻に分かる値で建てられる合図を残す",
    #     "判定と候補の口座は、気配の足を含む入力の合図を理由quote_tailで拒否し、判断から外す",
    #     "期待値÷費用の順にし、同じ通貨は費用の小さい取引先を先にする",
    #     "次の足で必ず決済する建玉は、枠を返したものとし、見込みの損益を日の損失に入れる",
    #     "日の損失は、その取引日の確定した損益と、持っている1日後の建玉の評価損益の合計にする",
    #     "使える予算から引くのは、確定した損と使用中の証拠金だけにする",
    #     "horizonでは、1回の損失の見込みは版の割合と、1回の上限から同じ通貨の建玉の分を",
    #     "引いた残りの小さい方にする。1銘柄の証拠金の上限からも同じ通貨の分を引く",
    #     "向きの対立、現物の売り、同じ銘柄、日の損失、上限、最小数量を調べて注文する",
    #     "建てない合図は、理由を付けた注文の行にする"
    #   ],
    #   "引数": {
    #     "batch": "(合図, 版の条件)の一覧。全部が同じ予測の時刻", "rates": "円の値",
    #     "clock": "現在の時刻を返す関数。Noneは時刻を調べない過去データの模擬",
    #     "position_mode": "建玉の数え方。symbolかhorizon"
    #   },
    #   "戻り値": {"rows": "追記する行。注文の行は判断の時刻decided_msを持つ"},
    #   "エラー": {"ValueError": "予測の時刻が違う合図が混じる、建玉の数え方が不明"},
    #   "補足": [
    #     "判断の時刻は、注文ごとに円の値と数量を決めた後に調べます",
    #     "期限(decision_deadline_ms)以後の判断は、理由lateの建てない注文にします",
    #     "判定の口座の制限は、気配の中値と学習の約定の足の差を測るまでの扱いです。",
    #     "拒否する合図は、向きの対立や枠の判断に影響しません"
    #   ]
    # }
    def on_signals(
        self,
        batch: Sequence[tuple[LiveSignal, Options]],
        rates: Rates,
        clock: Callable[[], int] | None = None,
        position_mode: str = "symbol",
    ) -> list[Row]:
        if position_mode not in POSITION_MODES:
            raise ValueError(f"建玉の数え方が不明です: {position_mode}")
        if not batch:
            return []
        now = batch[0][0].pred_ms
        if any(signal.pred_ms != now for signal, _ in batch):
            raise ValueError("予測の時刻が違う合図が混じっています")
        self._cancelled = [order for order in self._cancelled if order.release_ms > now]
        usable = [item for item in batch if self._usable(*item)]
        rows: list[Row] = []
        # 判定と候補の口座は、学習と入力の作り方が違う合図では建てない。
        # 候補は判定の口座と同じ条件で比べるため、同じ制限にする
        if self.spec.name in (JUDGE, CANDIDATE):
            for signal, options in [item for item in usable if item[0].quote_tail]:
                decided = None if clock is None else int(clock())
                rows += _rejected(self.spec.name, signal, options, "quote_tail", decided)
            usable = [item for item in usable if not item[0].quote_tail]
        usable.sort(key=lambda item: -abs(item[0].ev) / item[0].cost)
        if not usable:
            return rows
        venues = [
            SimpleNamespace(
                venue=signal.source,
                venue_symbol=signal.symbol,
                # 費用と区分を決める取引先。株式の市場の取引先名を含む
                trade_venue=trading_venue(signal.source, signal.symbol),
                symbol=signal.base_symbol or signal.symbol,
            )
            for signal, _ in usable
        ]
        items = [
            (
                venue,
                options,
                SimpleNamespace(
                    direction=[signal.direction], cost_ratio=np.array([signal.cost / signal.price])
                ),
            )
            for venue, (signal, options) in zip(venues, usable, strict=True)
        ]
        assets = [asset_of(venue.venue, venue.venue_symbol) for venue in venues]
        order_rows = [
            (now, -abs(signal.ev) / signal.cost, number, 0)
            for number, (signal, _) in enumerate(usable)
        ]
        by_horizon = position_mode == "horizon"
        # 建玉の枠。symbolは通貨ごと、horizonは通貨と時間幅の組ごと
        slots = [
            (asset, signal.horizon_min if by_horizon else 0)
            for asset, (signal, _) in zip(assets, usable, strict=True)
        ]
        sides: dict[tuple[str, int], set[int]] = {}
        for slot, (signal, _) in zip(slots, usable, strict=True):
            sides.setdefault(slot, set()).add(signal.direction)

        settings = self.config.portfolio
        budget = self.spec.budget_yen
        day = int(trading_day(now))
        # 前の日の評価と費用にした分は、今の取引日の損益に数えない
        realized = self._realized.get(day, Decimal(0)) - self._earlier.get(day, Decimal(0))
        active = []
        for order in self._orders:
            if self._closing_by(order, now):
                if self._exit_day(order.last.ts_ms + MINUTE_MS) == day:
                    realized += self._expected_pnl(order)
            else:
                active.append(order)
        active += self._cancelled
        busy = {(order.asset, order.horizon_min if by_horizon else 0) for order in active}
        group_margin: dict[str, Decimal] = {}
        asset_margin: dict[str, Decimal] = {}
        asset_risk: dict[str, Decimal] = {}
        margin_used = risk_used = Decimal(0)
        for order in active:
            group_margin[order.group] = group_margin.get(order.group, Decimal(0)) + order.margin
            asset_margin[order.asset] = asset_margin.get(order.asset, Decimal(0)) + order.margin
            asset_risk[order.asset] = asset_risk.get(order.asset, Decimal(0)) + order.risk
            margin_used += order.margin
            risk_used += order.risk
        # 使える予算は確定した損だけを引く。含み益で確定した損を打ち消して大きくしない
        realized_loss = max(Decimal(0), -realized)
        unrealized = sum(
            (
                self._unrealized(order, now, rates)
                for order in active
                if order.carried and order.entry_ms is not None
            ),
            Decimal(0),
        )
        day_loss = max(Decimal(0), -(realized + unrealized))

        for _, _, number, _ in _venue_order(order_rows, items, assets):
            signal, options = usable[number]
            venue, asset, slot = venues[number], assets[number], slots[number]
            group = _group_of(venue, settings.money_groups)
            currency = _quote_currency(signal.symbol)
            rate_value = None
            lever = Decimal(1)
            # 判定と候補の口座と銘柄ごとの台帳は、設定に関係なく1倍
            if self.spec.name == RESEARCH:
                market = _market_class(signal.source, signal.symbol)
                lever = self.spec.leverage.get(market, Decimal(1))
            if len(sides[slot]) > 1:
                reason = "opposite"
            elif _spot_sell(venue, signal.direction):
                reason = "spot_sell"
            elif slot in busy:
                reason = "symbol_busy"
            elif day_loss >= budget * _money(settings.daily_loss_share) * (1 - _TOLERANCE):
                reason = "daily_loss"
            else:
                # 新しく建てる判断だけ、古い気配を使わない上限をつける
                rate_value = rates.at(
                    currency, now, signal.source, max_age_ms=ENTRY_RATE_MAX_AGE_MS
                )
                reason = None if rate_value is not None and rate_value > 0 else "no_rate"
            if reason is None:
                rate = _money(rate_value)
                price = _money(signal.price)
                risk_unit = _money(signal.stop_width + signal.cost)
                risk_cap = budget * _money(options.risk_share)
                held_margin = Decimal(0)
                if by_horizon:
                    # 版の割合のままで、同じ通貨の合計は1回の上限までにする
                    left = budget * _money(settings.trade_risk_share)
                    risk_cap = min(risk_cap, left - asset_risk.get(asset, Decimal(0)))
                    held_margin = asset_margin.get(asset, Decimal(0))
                limits = {
                    "risk": risk_cap * price / risk_unit,
                    "symbol": (budget * _money(settings.symbol_share) - held_margin) * lever,
                    "open_risk": (budget * _money(settings.open_risk_share) - risk_used)
                    * price
                    / risk_unit,
                    "group": (
                        budget * _money(settings.group_share) - group_margin.get(group, Decimal(0))
                    )
                    * lever,
                    "budget": (budget - realized_loss - margin_used) * lever,
                }
                sized_by = min(limits, key=lambda name: limits[name])
                amount = limits[sized_by]
                if amount <= budget * _MIN_AMOUNT_SHARE:
                    reason = sized_by
                else:
                    # 重みは上限で決めた取引額に掛ける。上限を超えないよう、1を超える分は使わない
                    amount *= _money(min(signal.prediction.weight, 1.0))
                    if amount <= budget * _MIN_AMOUNT_SHARE:
                        reason = "weight"
            if reason is None:
                quantity = amount / (price * rate)
                lot = _lot_size(venue, self.config)
                if lot is not None:
                    step = _money(lot)
                    count = (quantity / step + _TOLERANCE).to_integral_value(ROUND_FLOOR)
                    quantity = count * step
                    if quantity < step * (1 - _TOLERANCE):
                        reason = "lot"
            decided = None
            if clock is not None:
                # 注文を確定する直前に調べる。約定の価格が分かり得る時刻の判断は注文にしない
                decided = int(clock())
                if decided >= decision_deadline_ms(now):
                    reason = "late"
            if reason is not None:
                rows += _rejected(self.spec.name, signal, options, reason, decided)
                continue
            amount = quantity * price * rate
            order = self._new_order(signal, options, asset, group)
            order.quantity = quantity
            order.margin = amount / lever
            order.risk = quantity * risk_unit * rate
            order.rate = rate
            self._orders.append(order)
            busy.add(slot)
            group_margin[group] = group_margin.get(group, Decimal(0)) + order.margin
            asset_margin[asset] = asset_margin.get(asset, Decimal(0)) + order.margin
            asset_risk[asset] = asset_risk.get(asset, Decimal(0)) + order.risk
            margin_used += order.margin
            risk_used += order.risk
            limit_price = None if order.limit_price is None else _money(order.limit_price)
            values = _order_row(self.spec.name, signal, options) | {
                "quantity": quantity,
                "amount": amount,
                "margin": order.margin,
                "risk": order.risk,
                "rate": rate,
                "limit_price": limit_price,
                "first_ms": order.first_ms,
                "expires_ms": order.last_ms + MINUTE_MS,
                "release_ms": order.release_ms,
                "stop_width": _money(order.stop_width),
                "target_offset": _money(order.target_offset),
                "horizon_min": order.horizon_min,
                "asset": asset,
                "grp": group,
                "sized_by": sized_by,
                "decided_ms": decided,
                "atr": _money(order.atr) if math.isfinite(order.atr) else None,
                "trail_start_atr": _money(order.trail_start_atr),
                "trail_gap_atr": _money(order.trail_gap_atr),
                "repredict": int(order.repredict),
            }
            rows.append(Row("orders", values))
            rows.append(self._event(order, "open", "pending", now))
        return rows

    # {
    #   "責務": {"observe": "期限内に出た合図を、予想し直す決済の判定に使うために覚える"},
    #   "処理": ["同じ版の予想し直して決済する注文がある場合だけ、予測の時刻ごとに残す"],
    #   "引数": {"signal": "合図"},
    #   "戻り値": [],
    #   "副作用": {"self": "合図を覚える"},
    #   "補足": ["期限を過ぎた予測の合図は渡しません。口座の対象の銘柄の注文の版だけを残します"]
    # }
    def observe(self, signal: LiveSignal) -> None:
        if any(order.repredict and order.version == signal.version for order in self._orders):
            found = self._signals.setdefault(signal.version, {})
            found[signal.pred_ms] = (signal.direction, signal.ev)

    # {
    #   "責務": {"watched": "予想し直して決済する注文の版を返す"},
    #   "処理": ["版と入力の銘柄と時間幅を集める"],
    #   "引数": {},
    #   "戻り値": {"watched": "(版, 取引先, 銘柄, 時間幅)の集合"}
    # }
    def watched(self) -> set[tuple[str, str, str, int]]:
        return {
            (order.version, order.source, order.symbol, order.horizon_min)
            for order in self._orders
            if order.repredict
        }

    # {
    #   "責務": {"on_bar": "終わった足1本で、建玉の決済と待ちの注文の約定を進める"},
    #   "処理": ["先に建玉の決済を調べる", "次に待ちの注文を調べる"],
    #   "引数": {"key": "価格のキー", "bar": "足。キーごとに古い順に渡す", "rates": "円の値"},
    #   "戻り値": {"rows": "追記する行"}
    # }
    def on_bar(self, key: str, bar: BarRow, rates: Rates) -> list[Row]:
        held = [order for order in self._orders if order.key == key]
        rows: list[Row] = []
        for order in held:
            if order.entry_ms is not None:
                rows += self._advance(order, bar, rates)
        for order in held:
            if order.entry_ms is None:
                rows += self._fill_waiting(order, bar, rates)
        return rows

    # {
    #   "責務": {"on_gap": "足がないと分かった期間の足を待つ注文を取り消す"},
    #   "処理": [
    #     "次に必要な足が期間の中にある待ちの注文を取り消す",
    #     "建玉は、次に届く足の始値で決済するので、ここでは変えない"
    #   ],
    #   "引数": {"key": "価格のキー", "start_ms": "足がない期間の開始(含む)", "end_ms": "終了"},
    #   "戻り値": {"rows": "追記する行"}
    # }
    def on_gap(self, key: str, start_ms: int, end_ms: int) -> list[Row]:
        rows: list[Row] = []
        for order in list(self._orders):
            if order.key == key and order.entry_ms is None and start_ms <= order.next_ms < end_ms:
                rows.append(self._cancel(order, end_ms, "gap"))
        return rows

    # {
    #   "責務": {"close_all": "全決済の時刻の建玉を成行で決済し、待ちの注文を取り消す"},
    #   "処理": [
    #     "時刻より前の予測の待ちの注文を取り消す",
    #     "全決済の時刻を過ぎた建玉を、最後に処理した足の終値の成行で決済する。1日後は残す",
    #     "損切りか追いかける水準に届いた建玉は、その決済にする"
    #   ],
    #   "引数": {
    #     "ts_ms": "全決済の時刻", "rates": "円の値",
    #     "keys": "対象の価格のキー。Noneは全部"
    #   },
    #   "戻り値": {"rows": "追記する行"}
    # }
    def close_all(self, ts_ms: int, rates: Rates, keys: set[str] | None = None) -> list[Row]:
        rows: list[Row] = []
        for order in list(self._orders):
            if not _due_for_close(order, ts_ms) or (keys is not None and order.key not in keys):
                continue
            if order.entry_ms is None:
                rows.append(self._cancel(order, ts_ms, "close_all"))
                continue
            price, reason = self._expected_exit(order)
            rows += self._close(order, ts_ms, price, reason, rates)
        return rows

    # {
    #   "責務": {"stale_keys": "決済の時刻を過ぎても足が届かない1日後の建玉のキーを返す"},
    #   "処理": ["決済の時刻から4日が過ぎた建玉のキーを集める"],
    #   "引数": {"now_ms": "現在の分"},
    #   "戻り値": {"keys": "キーの集合"}
    # }
    def stale_keys(self, now_ms: int) -> set[str]:
        return {order.key for order in self._orders if _stale(order, now_ms)}

    # {
    #   "責務": {"close_stale": "足が届かないままの1日後の建玉を、最後の足で決済する"},
    #   "処理": ["対象の建玉を、最後に処理した足の値で決済する。理由はgap"],
    #   "引数": {"ts_ms": "決済の時刻", "rates": "円の値", "keys": "対象の価格のキー"},
    #   "戻り値": {"rows": "追記する行"}
    # }
    def close_stale(self, ts_ms: int, rates: Rates, keys: set[str]) -> list[Row]:
        rows: list[Row] = []
        for order in list(self._orders):
            if order.key in keys and _stale(order, ts_ms):
                price, reason = self._expected_exit(order, "gap")
                rows += self._close(order, ts_ms, price, reason, rates)
        return rows

    # {
    #   "責務": {"mark_day": "取引日の終わりに持ち越す建玉の、評価と費用の行を作る"},
    #   "処理": ["1日後の建玉ごとに、取引日の終わりの区切りまでの行を作る"],
    #   "引数": {"day": "終わる取引日", "rates": "円の値"},
    #   "戻り値": {"rows": "marksの行"},
    #   "副作用": {"self": "締めた日の評価と費用を建玉に残す"}
    # }
    def mark_day(self, day: int, rates: Rates) -> list[Row]:
        end_ms = (day + 1) * _DAY_MS - TRADING_DAY_SHIFT_MS
        rows: list[Row] = []
        for order in self._orders:
            if order.carried and order.entry_ms is not None:
                rows += self._book(order, end_ms, rates)
        return rows

    # {
    #   "責務": {"end_day": "残る注文を確かめて、取引日の記録を作る"},
    #   "処理": [
    #     "待ちの注文か、1日後でない建玉があれば失敗にする",
    #     "始めの残高は、予算に前の取引日までの確定損益を足す",
    #     "締めた最後の日を、この取引日にする"
    #   ],
    #   "引数": {"day": "取引日", "status": "日の状態", "reason": "状態の理由"},
    #   "戻り値": {"rows": "dailyの行"},
    #   "エラー": {"RuntimeError": "持ち越さない建玉か待ちの注文が残っている"}
    # }
    def end_day(self, day: int, status: str = "ok", reason: str | None = None) -> list[Row]:
        left = {o.key for o in self._orders if o.entry_ms is None or not o.carried}
        if left:
            keys = ", ".join(sorted(left))
            raise RuntimeError(f"建玉か待ちの注文が残っています: {self.spec.name}: {keys}")
        self._cancelled = []
        self._closed = day if self._closed is None else max(self._closed, day)
        before = sum((pnl for other, pnl in self._realized.items() if other < day), Decimal(0))
        # 取引日の始まり(日本時間7時)の後の最初の3時30分
        close_ms = int(next_close_all(day * _DAY_MS - 2 * _HOUR_MS))
        return [
            Row(
                "daily",
                {
                    "account": self.spec.name,
                    "day": day,
                    "status": status,
                    "reason": reason,
                    "start_balance_yen": self.spec.budget_yen + before,
                    "realized_yen": self._realized.get(day, Decimal(0)),
                    "trades": self._counts.get(day, 0),
                    "close_all_ms": close_ms,
                },
            )
        ]

    # {
    #   "責務": {"_usable": "予測の時刻に分かる値で、建てる対象になる合図か調べる"},
    #   "処理": [
    #     "対象の銘柄で、除く時間帯でないか調べる",
    #     "向き、損切りの幅、費用、期待値、利益確定と追いかける決済に必要なATRを調べる",
    #     "日の初めだけに建てる指定の1日後の版は、日の初めでない合図を除く",
    #     "約定の足が建てない時間帯に始まる合図を除く"
    #   ],
    #   "引数": {"signal": "合図", "options": "版の条件"},
    #   "戻り値": {"usable": "対象ならTrue"}
    # }
    def _usable(self, signal: LiveSignal, options: Options) -> bool:
        key = price_key(signal.source, signal.symbol)
        if self.spec.symbols is not None and key not in self.spec.symbols:
            return False
        if (signal.pred_ms // _HOUR_MS + 9) % 24 in options.excluded_hours:
            return False
        # nanは比較がFalseになるので、一緒に除ける
        if signal.direction == 0 or not signal.stop_width > 0 or not signal.cost > 0:
            return False
        # 重み0は、過去データの模擬と同じく建てない
        if not signal.prediction.weight > 0:
            return False
        if not math.isfinite(signal.ev) or not signal.price > 0:
            return False
        plan = _plan(options, self.config)
        if take_profit_offset(plan, signal.atr) is None:
            return False
        if plan.trail_gap_atr > 0 and not signal.atr > 0:
            return False
        if is_day_horizon(signal.horizon_min) and options.day_entry == "start":
            if not day_start(signal.pred_ms, venue_market(signal.source)):
                return False
        return not no_entry(entry_start_ms(signal.pred_ms))

    # {
    #   "責務": {"_new_order": "合図から、待ちの注文を作る"},
    #   "処理": [
    #     "指値は合図の足の気配にする",
    #     "約定を調べる足の範囲と、約定しない場合に枠を返す時刻を決める"
    #   ],
    #   "引数": {"signal": "合図", "options": "版の条件", "asset": "通貨", "group": "グループ"},
    #   "戻り値": {"order": "数量と金額が未設定の注文"}
    # }
    def _new_order(self, signal: LiveSignal, options: Options, asset: str, group: str) -> _Order:
        first_ms = entry_start_ms(signal.pred_ms)
        minutes = self.config.portfolio.limit_minutes if options.entry == "limit" else 1
        wait = minutes if options.entry == "limit" else 0
        limit_price = None
        if options.entry == "limit":
            limit_price = entry_limit_price(signal.price, signal.spread, signal.direction)
        plan = _plan(options, self.config)
        return _Order(
            version=signal.version,
            pred_ms=signal.pred_ms,
            source=signal.source,
            symbol=signal.symbol,
            direction=signal.direction,
            entry=options.entry,
            limit_price=limit_price,
            quantity=Decimal(0),
            margin=Decimal(0),
            risk=Decimal(0),
            rate=Decimal(1),
            first_ms=first_ms,
            last_ms=first_ms + (minutes - 1) * MINUTE_MS,
            release_ms=signal.pred_ms + (1 + wait) * MINUTE_MS,
            stop_width=float(signal.stop_width),
            target_offset=take_profit_offset(plan, signal.atr),
            horizon_min=signal.horizon_min,
            asset=asset,
            group=group,
            next_ms=first_ms,
            trade_ms=signal.trade_ms,
            quote_tail=signal.quote_tail,
            atr=float(signal.atr),
            trail_start_atr=float(plan.trail_start_atr),
            trail_gap_atr=float(plan.trail_gap_atr),
            repredict=plan.repredict,
        )

    # {
    #   "責務": {"_fill_waiting": "待ちの注文が、足で約定するか調べる"},
    #   "処理": [
    #     "約定を調べる足より前の足は無視する",
    #     "必要な足が欠けたか、建てない時間帯なら取り消す",
    #     "成行は始値で約定する。指値は通り抜けた場合に約定し、期限を過ぎたら取り消す",
    #     "約定した足で、損切りと利益確定を調べる"
    #   ],
    #   "引数": {"order": "待ちの注文", "bar": "足", "rates": "円の値"},
    #   "戻り値": {"rows": "追記する行"}
    # }
    def _fill_waiting(self, order: _Order, bar: BarRow, rates: Rates) -> list[Row]:
        if bar.ts_ms < order.next_ms:
            return []
        if bar.ts_ms != order.next_ms:
            return [self._cancel(order, bar.ts_ms, "gap")]
        if no_entry(bar.ts_ms):
            return [self._cancel(order, bar.ts_ms, "no_entry")]
        series = _series(bar)
        if order.entry == "market":
            costs = self._costs(order)
            price = _fill(series.open[0], series.spread[0], order.direction, costs)
        elif _passed(series, 0, order.direction, order.limit_price):
            price = order.limit_price
        else:
            order.next_ms += MINUTE_MS
            if order.next_ms > order.last_ms:
                return [self._cancel(order, bar.ts_ms + MINUTE_MS, "expired")]
            return []
        order.entry_ms, order.entry_price = bar.ts_ms, price
        rows = [self._event(order, "open", "filled", bar.ts_ms, price=price)]
        return rows + self._hold(order, bar, rates)

    # {
    #   "責務": {"_advance": "建玉を次の足まで進める"},
    #   "処理": [
    #     "処理した足以前の足は無視する",
    #     "前の足で損切りに届いていれば、損切りで決済する",
    #     "前の足で追いかける水準に届いていれば、水準で決済する",
    #     "欠け、3時30分、時間の期限に当たれば、始値の成行で決済する",
    #     "予想し直した結果が決済なら、始値の成行で決済する",
    #     "残れば、足の中の損切り、追いかける水準、利益確定を調べる"
    #   ],
    #   "引数": {"order": "建玉", "bar": "足", "rates": "円の値"},
    #   "戻り値": {"rows": "追記する行"}
    # }
    def _advance(self, order: _Order, bar: BarRow, rates: Rates) -> list[Row]:
        last = order.last
        if bar.ts_ms <= last.ts_ms:
            return []
        costs = self._costs(order)
        if order.touched:
            price = _stop_price(
                _series(last, bar), 0, bar.open, 1, order.direction, order.level, costs
            )
            return self._close(order, bar.ts_ms, price, "stop", rates)
        if order.trailed is not None:
            price = _stop_price(
                _series(last, bar), 0, bar.open, 1, order.direction, order.trailed, costs
            )
            return self._close(order, bar.ts_ms, price, "trail", rates)
        reason = open_exit_reason(bar.ts_ms, last.ts_ms, order.close_all_ms, order.horizon_ms)
        if reason is None and self._leaves_early(order, bar.ts_ms):
            reason = "repredict"
        if reason:
            price = market_exit_price(bar.open, bar.spread, order.direction, order.target, costs)
            return self._close(order, bar.ts_ms, price, reason, rates)
        return self._hold(order, bar, rates)

    # {
    #   "責務": {"_hold": "建玉の足の中の、損切り、追いかける水準、利益確定を調べる"},
    #   "処理": [
    #     "損切りの水準に届いたか記録する。決済は次の足",
    #     "追いかける決済は、前の足までの水準に届いたか調べて、次の足の水準を進める",
    #     "どちらにも届かなければ、利益確定の指値を通り抜けたか調べる",
    #     "指値で建てた足は、追いかける水準と利益確定の対象にしない"
    #   ],
    #   "引数": {"order": "建玉", "bar": "足", "rates": "円の値"},
    #   "戻り値": {"rows": "追記する行"}
    # }
    def _hold(self, order: _Order, bar: BarRow, rates: Rates) -> list[Row]:
        series = _series(bar)
        order.previous, order.last = order.last, bar
        order.touched = stop_touched(series, 0, order.direction, order.level)
        order.trailed = None
        # 指値で建てた足は、高値と安値の順が分からない
        from_ms = order.entry_ms + (MINUTE_MS if order.entry == "limit" else 0)
        if bar.ts_ms < from_ms:
            return []
        rows = self._trail(order, series, bar.ts_ms) if order.trail_gap_atr > 0 else []
        target = order.target
        if target is not None and not order.touched and order.trailed is None:
            if _passed(series, 0, -order.direction, target):
                return rows + self._close(
                    order, bar.ts_ms + MINUTE_MS, target, "take_profit", rates
                )
        return rows

    # {
    #   "責務": {"_trail": "終わった足で、追いかける決済の状態を進める"},
    #   "処理": [
    #     "step_exitで状態と届いた水準を求める",
    #     "状態が変わったか水準に届いた足は、再起動で戻せるように行にする"
    #   ],
    #   "引数": {"order": "建玉", "series": "終わった足1本", "ts_ms": "足の開始"},
    #   "戻り値": {"rows": "exit_statesの行。変わらなければ空"}
    # }
    def _trail(self, order: _Order, series: Series, ts_ms: int) -> list[Row]:
        plan = Plan(
            order.entry,
            0.0,
            self.config.portfolio.limit_minutes,
            order.trail_start_atr,
            order.trail_gap_atr,
        )
        state, hit = step_exit(
            order.exit_state,
            series,
            0,
            order.direction,
            order.entry_price,
            order.atr,
            plan,
            self._costs(order),
        )
        changed = state != order.exit_state or hit is not None
        order.exit_state, order.trailed = state, hit
        if not changed:
            return []
        values = {
            "account": self.spec.name,
            "version": order.version,
            "pred_ms": order.pred_ms,
            "ts_ms": ts_ms,
            "best_quote": _optional(state.best_quote),
            "trail_level": _optional(state.trail_level),
            "hit": _optional(hit),
        }
        return [Row("exit_states", values)]

    # {
    #   "責務": {"_leaves_early": "指定の分に始まる足の始値で、予想し直して決済するか調べる"},
    #   "処理": [
    #     "直前の2本の足が続いていて、2本前の足が建てた後の場合だけ調べる",
    #     "2本前の足の終わりを予測の時刻とする合図があれば、reprediction_exitで判定する"
    #   ],
    #   "引数": {"order": "建玉", "ts_ms": "決済する足の開始"},
    #   "戻り値": {"leaves": "決済する場合はTrue"},
    #   "補足": ["決済する足の値は使いません。過去データの模擬と同じ判定です"]
    # }
    def _leaves_early(self, order: _Order, ts_ms: int) -> bool:
        known, last = order.previous, order.last
        if not order.repredict or known is None or last.ts_ms != ts_ms - MINUTE_MS:
            return False
        if known.ts_ms != ts_ms - 2 * MINUTE_MS or known.ts_ms < order.entry_ms:
            return False
        signal = self._signals.get(order.version, {}).get(known.ts_ms + MINUTE_MS)
        if signal is None:
            return False
        return reprediction_exit(
            signal,
            known_ms=known.ts_ms,
            close=known.close,
            spread=known.spread,
            entry_ms=order.entry_ms,
            direction=order.direction,
            entry_price=order.entry_price,
            horizon_min=order.horizon_min,
            costs=self._costs(order),
            market=venue_market(order.source),
            carry=self._carry(order),
        )

    # {
    #   "責務": {"_closing_by": "指定の時刻までに必ず決済する建玉か調べる"},
    #   "処理": [
    #     "指定の時刻の直前の足まで処理した建玉で、損切りか追いかける水準に届いたか、",
    #     "時間か全決済の期限になったか、予想し直した結果が決済のものを選ぶ"
    #   ],
    #   "引数": {"order": "注文か建玉", "now_ms": "予測の時刻"},
    #   "戻り値": {"closing": "次の足の始値で決済する場合はTrue"},
    #   "補足": ["決済の価格は次の足で決まるので、記録は次の足で作ります"]
    # }
    def _closing_by(self, order: _Order, now_ms: int) -> bool:
        if order.entry_ms is None or order.last.ts_ms + MINUTE_MS < now_ms:
            return False
        if order.touched or order.trailed is not None or order.horizon_ms <= now_ms:
            return True
        if order.close_all_ms is not None and order.close_all_ms <= now_ms:
            return True
        return self._leaves_early(order, now_ms)

    # {
    #   "責務": {"_expected_exit": "次の足がない場合の、決済の価格と理由を求める"},
    #   "処理": [
    #     "損切りに届いていれば、最後の終値を次の価格にした損切りにする",
    #     "追いかける水準に届いていれば、同じように水準の決済にする",
    #     "他は、最後の終値の成行にする"
    #   ],
    #   "引数": {"order": "建玉", "reason": "成行にする場合の理由"},
    #   "戻り値": ["決済の価格", "理由。stop、trail、指定の理由"]
    # }
    def _expected_exit(self, order: _Order, reason: str = "close_all") -> tuple[float, str]:
        last, costs = order.last, self._costs(order)
        for level, name in (
            (order.level if order.touched else None, "stop"),
            (order.trailed, "trail"),
        ):
            if level is not None:
                price = _stop_price(_series(last), 0, last.close, 0, order.direction, level, costs)
                return price, name
        price = market_exit_price(last.close, last.spread, order.direction, order.target, costs)
        return price, reason

    # {
    #   "責務": {"_expected_pnl": "次の足で決済する建玉の、今の取引日の見込みの損益を返す"},
    #   "処理": [
    #     "最後の足の値で決済の価格を見積もり、建てた時の円の値で損益にする",
    #     "1日後の建玉は、前の日の評価と費用にした分を引く"
    #   ],
    #   "引数": {"order": "建玉"},
    #   "戻り値": {"pnl": "円の見込み。記録には使わない"}
    # }
    def _expected_pnl(self, order: _Order) -> Decimal:
        price, _ = self._expected_exit(order)
        exit_ms = order.last.ts_ms + MINUTE_MS
        pnl = self._amounts(order, price, order.rate, exit_ms)[1]
        return pnl - sum((item.amount for item in order.booked), Decimal(0))

    # {
    #   "責務": {"_unrealized": "持っている1日後の建玉の、今の取引日の評価損益を返す"},
    #   "処理": [
    #     "最後に処理した足の終値(中値)で評価する",
    #     "締めた日がある建玉は、最後の評価の値との差にする",
    #     "この取引日に建てた建玉は、建値との差から建てた手数料を引く"
    #   ],
    #   "引数": {"order": "建玉", "now_ms": "判定の時刻", "rates": "円の値"},
    #   "戻り値": {"value": "円の損益"}
    # }
    def _unrealized(self, order: _Order, now_ms: int, rates: Rates) -> Decimal:
        entry = _money(order.entry_price)
        if order.booked:
            reference, fee = order.booked[-1].price, Decimal(0)
        else:
            reference, fee = entry, _money(self.config.fee_rates[order.source]) * entry
        value = order.direction * (_money(order.last.close) - reference) - fee
        found = rates.at(_quote_currency(order.symbol), now_ms, order.source)
        return order.quantity * value * (order.rate if found is None else _money(found))

    # {
    #   "責務": {"_carry": "建玉に引く持ち越しの費用の条件を返す"},
    #   "処理": ["1日後の建玉だけ、設定の取引先と銘柄の条件にする"],
    #   "引数": {"order": "建玉"},
    #   "戻り値": {"carry": "条件。1日後でなければNone"},
    #   "エラー": {"ValueError": "使う費用の設定がない"}
    # }
    def _carry(self, order: _Order) -> InstrumentCarry | None:
        if not order.carried:
            return None
        return self.config.portfolio.carry.instrument(order.source, order.symbol)

    # {
    #   "責務": {"_book": "指定の時刻までに越えた区切りの、評価と費用の行を作る"},
    #   "処理": [
    #     "まだ締めていない区切りごとに、最後に処理した足の終値を評価の値にする",
    #     "評価は、前の評価の値(最初は建値)との差にする。最初の日は建てた手数料を引く",
    #     "締めた日の区切りは行にしない。その分は後の日の行か決済の日に入る",
    #     "費用は、区切りの回数(3日分の曜日は3回)で数える",
    #     "区切りの時刻の円の値を使う。値がなければ建てた時の値を使う"
    #   ],
    #   "引数": {"order": "1日後の建玉", "until_ms": "この時刻までの区切り", "rates": "円の値"},
    #   "戻り値": {"rows": "区切りごとのmarkとcarryの行"},
    #   "副作用": {"order": "締めた日を足す"}
    # }
    def _book(self, order: _Order, until_ms: int, rates: Rates) -> list[Row]:
        carry = self._carry(order)
        done = {item.day for item in order.booked}
        counts = carry_days(order.entry_ms, until_ms, carry.triple_weekday)
        rows: list[Row] = []
        boundaries = day_boundaries(order.entry_ms, until_ms)
        for boundary, (day, count) in zip(boundaries, counts, strict=True):
            # 締めた日の行は足さない。その日の値動きと費用は、後の日の行か決済の日に入る
            if day in done or (self._closed is not None and day <= self._closed):
                continue
            found = rates.at(_quote_currency(order.symbol), boundary, order.source)
            rate = order.rate if found is None else _money(found)
            entry, mark = _money(order.entry_price), _money(order.last.close)
            if order.booked:
                previous, fee = order.booked[-1].price, Decimal(0)
            else:
                previous, fee = entry, _money(self.config.fee_rates[order.source]) * entry
            value = order.quantity * (order.direction * (mark - previous) - fee) * rate
            daily = entry * _money(carry.rate_on(order.direction, day))
            cost = -order.quantity * daily * count * rate
            shared = {
                "account": self.spec.name,
                "version": order.version,
                "pred_ms": order.pred_ms,
                "day": day,
                "ts_ms": boundary,
            }
            marked = {"kind": "mark", "price": mark, "amount_yen": value}
            carried = {"kind": "carry", "days": count, "amount_yen": cost}
            rows += [Row("marks", shared | marked), Row("marks", shared | carried)]
            order.booked.append(_Booked(day, mark, value + cost))
        return rows

    # {
    #   "責務": {"_amounts": "決済の価格から、手数料と損益の円を計算する"},
    #   "処理": ["両方の約定の手数料と、決済の時刻までの持ち越しの費用を引く"],
    #   "引数": {
    #     "order": "建玉", "exit_price": "決済の価格", "rate": "円の値", "exit_ms": "決済の時刻"
    #   },
    #   "戻り値": ["手数料(円)", "手数料と持ち越しの費用を引いた損益(円)"]
    # }
    def _amounts(
        self, order: _Order, exit_price: float, rate: Decimal, exit_ms: int
    ) -> tuple[Decimal, Decimal]:
        entry, leave = _money(order.entry_price), _money(exit_price)
        fee = _money(self.config.fee_rates[order.source]) * (entry + leave)
        pnl = order.direction * (leave - entry) - fee
        carry = self._carry(order)
        if carry is not None:
            days = carry_days(order.entry_ms, exit_ms, carry.triple_weekday)
            pnl -= entry * _money(carry.total(order.direction, days))
        return order.quantity * fee * rate, order.quantity * pnl * rate

    # {
    #   "責務": {"_close": "建玉を決済して、注文と取引の行を作る"},
    #   "処理": [
    #     "1日後の建玉は、締めていない区切りの評価と費用の行を先に作る",
    #     "決済の時刻の円の値で損益を計算する。値がなければ建てた時の値を使う",
    #     "確定損益と取引数と、前の日の評価と費用にした分と建玉ごとの内訳を足して、建玉を外す",
    #     "数える取引日は、決済の時刻の取引日と、締めた最後の日の次の日の遅い方にする"
    #   ],
    #   "引数": {
    #     "order": "建玉", "exit_ms": "決済の時刻", "price": "決済の価格", "reason": "理由",
    #     "rates": "円の値"
    #   },
    #   "戻り値": {"rows": "評価と費用、決済の注文、状態、取引の行"}
    # }
    def _close(
        self, order: _Order, exit_ms: int, price: float, reason: str, rates: Rates
    ) -> list[Row]:
        booked = self._book(order, exit_ms, rates) if order.carried else []
        found = rates.at(_quote_currency(order.symbol), exit_ms, order.source)
        rate = order.rate if found is None else _money(found)
        fee, pnl = self._amounts(order, price, rate, exit_ms)
        # 締めた日より前の時刻の決済も、締めていない最初の日に数える
        day = self._exit_day(exit_ms)
        self._realized[day] = self._realized.get(day, Decimal(0)) + pnl
        self._counts[day] = self._counts.get(day, 0) + 1
        earlier = sum((item.amount for item in order.booked), Decimal(0))
        self._earlier[day] = self._earlier.get(day, Decimal(0)) + earlier
        self._parts.setdefault(day, {})[(order.version, order.pred_ms)] = pnl - earlier
        self._remove(order)
        kind = {"stop": "stop", "take_profit": "limit"}.get(reason, "market")
        close_order = Row(
            "orders",
            {
                "account": self.spec.name,
                "version": order.version,
                "pred_ms": order.pred_ms,
                "kind": "close",
                "source": order.source,
                "symbol": order.symbol,
                "direction": -order.direction,
                "type": kind,
                "quantity": order.quantity,
                "trade_ms": order.trade_ms,
                "quote_tail": int(order.quote_tail),
            },
        )
        trade = Row(
            "trades",
            {
                "account": self.spec.name,
                "version": order.version,
                "pred_ms": order.pred_ms,
                "source": order.source,
                "symbol": order.symbol,
                "direction": order.direction,
                "quantity": order.quantity,
                "entry_ms": order.entry_ms,
                "exit_ms": exit_ms,
                "entry_price": _money(order.entry_price),
                "exit_price": _money(price),
                "fee_yen": fee,
                "pnl_yen": pnl,
                "reason": reason,
                "exit_day": day,
            },
        )
        event = self._event(order, "close", "filled", exit_ms, price=price, reason=reason)
        return [*booked, close_order, event, trade]

    # {
    #   "責務": {"_cancel": "待ちの注文を取り消す"},
    #   "処理": ["注文を外し、枠を返す時刻より前なら、時刻まで枠を残す"],
    #   "引数": {"order": "待ちの注文", "ts_ms": "取り消した時刻", "reason": "理由"},
    #   "戻り値": {"row": "状態の行"}
    # }
    def _cancel(self, order: _Order, ts_ms: int, reason: str) -> Row:
        self._remove(order)
        if order.release_ms > ts_ms:
            self._cancelled.append(order)
        return self._event(order, "open", "cancelled", ts_ms, reason=reason)

    # {
    #   "責務": {"_remove": "注文か建玉を外す"},
    #   "処理": ["外して、同じ版の予想し直す注文がなければ、版の合図を忘れる"],
    #   "引数": {"order": "注文か建玉"},
    #   "戻り値": []
    # }
    def _remove(self, order: _Order) -> None:
        self._orders.remove(order)
        if not any(item.repredict and item.version == order.version for item in self._orders):
            self._signals.pop(order.version, None)

    # {
    #   "責務": {"_event": "注文の状態の行を作る"},
    #   "処理": ["口座と注文の組に、状態、時刻、価格、理由を付ける"],
    #   "引数": {
    #     "order": "注文", "kind": "openかclose", "status": "状態", "ts_ms": "時刻",
    #     "price": "価格", "reason": "理由"
    #   },
    #   "戻り値": {"row": "order_eventsの行"}
    # }
    def _event(
        self,
        order: _Order,
        kind: str,
        status: str,
        ts_ms: int,
        *,
        price: float | None = None,
        reason: str | None = None,
    ) -> Row:
        return Row(
            "order_events",
            {
                "account": self.spec.name,
                "version": order.version,
                "pred_ms": order.pred_ms,
                "kind": kind,
                "status": status,
                "ts_ms": ts_ms,
                "price": None if price is None else _money(price),
                "reason": reason,
            },
        )

    # {
    #   "責務": {"_costs": "注文の取引先の費用の条件を作る"},
    #   "処理": ["手数料と、設定のすべりを使う"],
    #   "引数": {"order": "注文"},
    #   "戻り値": {"costs": "費用の条件"},
    #   "エラー": {"KeyError": "取引先の手数料の設定がない"}
    # }
    def _costs(self, order: _Order) -> Costs:
        return Costs(self.config.fee_rates[order.source], self.config.slippage_spreads)


# {
#   "責務": {"decision_deadline_ms": "予測の時刻の注文の判断を終える期限を返す"},
#   "処理": ["最初の約定の足の始まりから、余裕の2秒を引く"],
#   "引数": {"pred_ms": "予測の時刻"},
#   "戻り値": {"ts_ms": "この時刻より前に終わった判断だけを注文にする"}
# }
def decision_deadline_ms(pred_ms: int) -> int:
    return int(entry_start_ms(pred_ms)) - _DECISION_MARGIN_MS


# {
#   "責務": {"_money": "数値を、表示の桁のままDecimalにする"},
#   "処理": ["文字列を経てDecimalにする"],
#   "引数": {"value": "整数か小数"},
#   "戻り値": {"amount": "Decimal"}
# }
def _money(value: float) -> Decimal:
    return Decimal(str(float(value)))


# {
#   "責務": {"_series": "足を、模擬の関数に渡す配列にする"},
#   "処理": ["項目ごとに配列にする"],
#   "引数": {"bars": "古い順の足"},
#   "戻り値": {"series": "1分足"}
# }
def _series(*bars: BarRow) -> Series:
    return Series(
        np.array([bar.ts_ms for bar in bars], dtype=np.int64),
        *(
            np.array([getattr(bar, name) for bar in bars], dtype=np.float64)
            for name in ("open", "high", "low", "close", "spread")
        ),
    )


# {
#   "責務": {"_due_for_close": "全決済の対象か調べる"},
#   "処理": ["建玉は全決済の時刻、待ちは予測の時刻で調べる。1日後の建玉は対象にしない"],
#   "引数": {"order": "注文か建玉", "ts_ms": "全決済の時刻"},
#   "戻り値": {"due": "対象ならTrue"}
# }
def _due_for_close(order: _Order, ts_ms: int) -> bool:
    if order.entry_ms is None:
        return order.pred_ms < ts_ms
    return order.close_all_ms is not None and order.close_all_ms <= ts_ms


# {
#   "責務": {"_stale": "決済の時刻を過ぎても足が届かない1日後の建玉か調べる"},
#   "処理": ["1日後の建玉で、決済の時刻から4日が過ぎたかを調べる"],
#   "引数": {"order": "注文か建玉", "now_ms": "現在の分"},
#   "戻り値": {"stale": "対象ならTrue"}
# }
def _stale(order: _Order, now_ms: int) -> bool:
    if order.entry_ms is None or not order.carried:
        return False
    return order.horizon_ms + _STALE_MS <= now_ms


# {
#   "責務": {"_optional": "ない場合もある価格を、保存する形にする"},
#   "処理": ["値があればDecimalにする"],
#   "引数": {"value": "小数かNone"},
#   "戻り値": {"value": "DecimalかNone"}
# }
def _optional(value: float | None) -> Decimal | None:
    return None if value is None else _money(value)


# {
#   "責務": {"_restore_exit": "保存した追いかける決済の状態を、建玉に戻す"},
#   "処理": [
#     "最後の行の状態を戻す",
#     "行が最後に処理した足のものなら、届いた水準も戻す"
#   ],
#   "引数": {"order": "最後の足を戻した建玉", "row": "exit_statesの最後の行。なければNone"},
#   "戻り値": [],
#   "副作用": {"order": "状態と届いた水準を変える"}
# }
def _restore_exit(order: _Order, row: Mapping | None) -> None:
    if row is None:
        return
    values = {
        name: None if row[name] is None else float(row[name])
        for name in ("best_quote", "trail_level", "hit")
    }
    order.exit_state = ExitState(values["best_quote"], values["trail_level"])
    if row["ts_ms"] == order.last.ts_ms:
        order.trailed = values["hit"]


# {
#   "責務": {"_restored_booked": "保存した評価と費用の行を、締めた日の一覧にする"},
#   "処理": ["日ごとに評価と費用を足し、評価の行の値を残す"],
#   "引数": {"marks": "1つの建玉のmarksの行(日の順)"},
#   "戻り値": {"booked": "締めた日の一覧"}
# }
def _restored_booked(marks: Sequence[Mapping]) -> list[_Booked]:
    prices = {row["day"]: row["price"] for row in marks if row["kind"] == "mark"}
    return [
        _Booked(day, price, sum((r["amount_yen"] for r in marks if r["day"] == day), Decimal(0)))
        for day, price in sorted(prices.items())
    ]


# {
#   "責務": {"_order_row": "建ての注文の行の、合図で決まる値を作る"},
#   "処理": ["口座、版、銘柄、向き、建て方、合図の足の値、入力の出所の印をまとめる"],
#   "引数": {"account": "口座", "signal": "合図", "options": "版の条件"},
#   "戻り値": {"values": "ordersの値"}
# }
def _order_row(account: str, signal: LiveSignal, options: Options) -> dict:
    return {
        "account": account,
        "version": signal.version,
        "pred_ms": signal.pred_ms,
        "kind": "open",
        "source": signal.source,
        "symbol": signal.symbol,
        "direction": signal.direction,
        "type": options.entry,
        "signal_price": _money(signal.price),
        "trade_ms": signal.trade_ms,
        "quote_tail": int(signal.quote_tail),
    }


# {
#   "責務": {"_rejected": "建てない合図の、理由を残す行を作る"},
#   "処理": ["数量のない注文と、拒否の状態を作る"],
#   "引数": {
#     "account": "口座", "signal": "合図", "options": "版の条件", "reason": "理由",
#     "decided_ms": "判断の時刻。調べていなければNone"
#   },
#   "戻り値": {"rows": "注文と状態の行"}
# }
def _rejected(
    account: str, signal: LiveSignal, options: Options, reason: str, decided_ms: int | None
) -> list[Row]:
    event = {
        "account": account,
        "version": signal.version,
        "pred_ms": signal.pred_ms,
        "kind": "open",
        "status": "rejected",
        "ts_ms": signal.pred_ms,
        "reason": reason,
    }
    order = _order_row(account, signal, options) | {"decided_ms": decided_ms}
    return [Row("orders", order), Row("order_events", event)]


# {
#   "責務": {"_restored": "保存した注文の行から、注文を作る"},
#   "処理": ["金額はDecimalのまま、価格は小数にする"],
#   "引数": {"record": "ordersの行"},
#   "戻り値": {"order": "待ちの注文"}
# }
def _restored(record: Mapping) -> _Order:
    limit_price = record["limit_price"]
    return _Order(
        version=record["version"],
        pred_ms=record["pred_ms"],
        source=record["source"],
        symbol=record["symbol"],
        direction=record["direction"],
        entry=record["type"],
        limit_price=None if limit_price is None else float(limit_price),
        quantity=record["quantity"],
        margin=record["margin"],
        risk=record["risk"],
        rate=record["rate"],
        first_ms=record["first_ms"],
        last_ms=record["expires_ms"] - MINUTE_MS,
        release_ms=record["release_ms"],
        stop_width=float(record["stop_width"]),
        target_offset=float(record["target_offset"]),
        horizon_min=record["horizon_min"],
        asset=record["asset"],
        group=record["grp"],
        next_ms=record["first_ms"],
        trade_ms=record["trade_ms"],
        quote_tail=bool(record["quote_tail"]),
        atr=math.nan if record["atr"] is None else float(record["atr"]),
        trail_start_atr=float(record["trail_start_atr"] or 0),
        trail_gap_atr=float(record["trail_gap_atr"] or 0),
        repredict=bool(record["repredict"]),
    )
