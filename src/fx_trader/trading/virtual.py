# {
#   "責務": {"virtual": "現在の価格で注文と約定を模擬する仮想口座を持つ。実際のお金はかからない"},
#   "補足": [
#     "約定の価格、すべり、手数料は、過去データの模擬(predict/backtest)と同じ関数と費用を使います",
#     "買いは売値(Ask)、売りは買値(Bid)から不利な側へ、スプレッドの倍率のすべりを加えます",
#     "注文は、判断の時刻より後に届いた価格で約定します。判断に使った価格では約定しません",
#     "約定の遅れ(latency_ms)を指定すると、判断から遅れの時間が過ぎた後の最初の価格で約定します",
#     "逆指値は業者側で動くので、遅れを足しません",
#     "逆指値は、水準に届いた価格の次の価格で約定します",
#     "価格が欠けた後の最初の価格が水準を超えていれば、その価格で約定します",
#     "板の数量は考慮しません。損益は円で数え、円以外の通貨は、約定の時刻の円の値で直します",
#     "価格は on_quote で渡します。口座の時計は、渡した価格の最新の時刻です"
#   ]
# }
import math
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace

from fx_trader.models import MINUTE_MS, Quote
from fx_trader.predict.backtest import Costs, _fill
from fx_trader.predict.portfolio import _HOME, _quote_currency
from fx_trader.predict.sessions import trading_day
from fx_trader.trading.broker import OrderNotFound
from fx_trader.trading.records import (
    Balance,
    ClosedTrade,
    CloseRequest,
    Fill,
    Order,
    OrderRequest,
    OrderState,
    Position,
    StopRequest,
)

# 銘柄と時刻から、価格の通貨を円に直す値を返す関数。値がなければNone
RateFn = Callable[[str, int], float | None]
# 価格が欠けたとみなす間隔の初期値(ミリ秒)。1分足の模擬の「欠け」と同じ間隔の倍数
_DEFAULT_GAP_MS = 2 * MINUTE_MS
# 数量の比較の誤差の許し
_TOLERANCE = 1e-9


# {
#   "責務": {"jpy_only": "価格の通貨が円の銘柄だけ、円の値1を返す。仮想口座の初期の円の値の関数"},
#   "処理": ["銘柄の価格の通貨が円なら1、他はNoneにする"],
#   "引数": {"symbol": "銘柄", "ts_ms": "時刻(使わない)"},
#   "戻り値": {"rate": "円の値。直せない通貨はNone"}
# }
def jpy_only(symbol: str, ts_ms: int) -> float | None:
    return 1.0 if _quote_currency(symbol) == _HOME else None


# {
#   "責務": {"VirtualConfig": "仮想口座の費用と欠けの条件を保持する"},
#   "フィールド": {
#     "costs": "手数料の割合とすべりのスプレッド倍率(過去データの模擬と同じ型)",
#     "gap_ms": "これより長く価格が届かなかった後の最初の価格を、欠けの後とみなす間隔(ミリ秒)",
#     "latency_ms": "成行が約定するまでの遅れ(ミリ秒)。数秒保有の1から3秒を模擬する。0は遅れなし"
#   },
#   "エラー": {"ValueError": "手数料かすべりが負、間隔が1未満、遅れが負"}
# }
@dataclass(frozen=True)
class VirtualConfig:
    costs: Costs
    gap_ms: int = _DEFAULT_GAP_MS
    latency_ms: int = 0

    # {
    #   "責務": {"__post_init__": "条件の範囲を確かめる"},
    #   "処理": ["手数料とすべりが0以上の有限の値、間隔が1以上か調べる"],
    #   "引数": {},
    #   "戻り値": [],
    #   "エラー": {"ValueError": "範囲の外"}
    # }
    def __post_init__(self) -> None:
        # nanは比較がFalseになるので、一緒に除ける
        if not (self.costs.fee_rate >= 0 and self.costs.slippage_spreads >= 0):
            raise ValueError("手数料とすべりは0以上にします")
        if self.gap_ms < 1:
            raise ValueError("欠けの間隔は1以上にします")
        if self.latency_ms < 0:
            raise ValueError("約定の遅れは0以上にします")


# {
#   "責務": {"Holding": "再起動の前から持つ建玉1件の、戻すのに要る値を保持する"},
#   "フィールド": {
#     "symbol": "銘柄", "side": "向き", "units": "数量", "entry_price": "費用を含む建値",
#     "entry_ms": "建てた時刻", "leverage": "レバレッジ", "entry_fee": "建ての手数料(円)"
#   }
# }
@dataclass(frozen=True)
class Holding:
    symbol: str
    side: int
    units: float
    entry_price: float
    entry_ms: int
    leverage: float
    entry_fee: float


# {
#   "責務": {"_Open": "仮想口座の中で、建玉の途中の状態を持つ"},
#   "フィールド": {
#     "position_id": "建玉の番号", "symbol": "銘柄", "side": "向き", "units": "残りの数量",
#     "entry_price": "費用を含む建値", "entry_ms": "建てた時刻", "leverage": "レバレッジ",
#     "entry_rate": "建てた時の円の値", "entry_fee_left": "決済に配分していない建ての手数料(円)"
#   }
# }
@dataclass
class _Open:
    position_id: str
    symbol: str
    side: int
    units: float
    entry_price: float
    entry_ms: int
    leverage: float
    entry_rate: float
    entry_fee_left: float


# {
#   "責務": {"VirtualAccount": "Brokerを実装する仮想口座。価格の到着で注文を約定する"},
#   "フィールド": {
#     "name": "口座の名前(取引先の名前)", "virtual": "常にTrue",
#     "now_ms": "最新の価格の時刻。価格がなければ0"
#   },
#   "処理": [
#     "注文は受け付けて、判断より後の最初の価格で約定する",
#     "逆指値は、価格が届いた次の価格で約定する",
#     "建玉の証拠金は建ての約定の額÷レバレッジで、使える額を超える建ては拒否する"
#   ],
#   "補足": [
#     "同じ銘柄の建玉の数は制限しません。1つの銘柄に建玉1つの制限は、取引の窓口(trader)が行います",
#     "拒否は状態が拒否のOrderで返します。存在しない注文の取消だけ、OrderNotFoundを起こします"
#   ]
# }
class VirtualAccount:
    # {
    #   "責務": {"__init__": "初期の残高と条件から、空の口座を作る"},
    #   "処理": ["残高、条件、円の値の関数を持つ", "注文、建玉、約定、取引の記録を空にする"],
    #   "引数": {
    #     "name": "口座の名前", "initial_cash": "初期の残高(円、正)", "config": "費用と欠けの条件",
    #     "rate": "価格の通貨を円に直す値の関数。省略は円の銘柄だけ"
    #   },
    #   "戻り値": [],
    #   "エラー": {"ValueError": "初期の残高が正でない"}
    # }
    def __init__(
        self,
        name: str,
        initial_cash: float,
        config: VirtualConfig,
        rate: RateFn | None = None,
    ) -> None:
        if not initial_cash > 0:
            raise ValueError(f"初期の残高は正の数にします: {initial_cash}")
        self.name = name
        self.virtual = True
        self.config = config
        self.now_ms = 0
        self._rate = rate if rate is not None else jpy_only
        self._cash = float(initial_cash)
        self._orders: dict[str, Order] = {}
        self._positions: dict[str, _Open] = {}
        self._fills: list[Fill] = []
        self._closed: list[ClosedTrade] = []
        self._last: dict[str, Quote] = {}
        # 届いた価格を記録した、逆指値の番号と、その時の決済側の価格
        self._triggered: dict[str, float] = {}
        self._realized: Counter = Counter()
        self._serial = 0

    # {
    #   "責務": {"restore": "空の口座へ、記録から求めた建玉と残高を戻す"},
    #   "処理": [
    #     "注文も建玉も無い口座だけを受け付ける",
    #     "建玉の番号は、使い済みの連番の次から付ける。前の取引の番号と重ならないように",
    #     "約定と取引の記録は作らない。残高は、手数料を引いた後の値をそのまま使う"
    #   ],
    #   "引数": {
    #     "holdings": "建玉の一覧", "cash": "確定した残高(円)",
    #     "serial": "記録で使い済みの建玉の連番の最大"
    #   },
    #   "戻り値": {"positions": "戻した建玉(holdingsの順)"},
    #   "エラー": {"ValueError": "空でない口座、残高が有限でない、円の値に直せない銘柄"},
    #   "補足": ["取引日ごとの確定した損益(realized_pnl)は戻しません"]
    # }
    def restore(
        self, holdings: Sequence[Holding], cash: float, serial: int
    ) -> tuple[Position, ...]:
        if self._orders or self._positions:
            raise ValueError("注文か建玉がある口座には戻せません")
        if not math.isfinite(cash):
            raise ValueError(f"残高が不正です: {cash}")
        rates = [self._rate(h.symbol, h.entry_ms) for h in holdings]
        if any(rate is None or not rate > 0 for rate in rates):
            raise ValueError("円の値に直せない銘柄の建玉は戻せません")
        self._serial = serial
        for held, rate in zip(holdings, rates, strict=True):
            self._serial += 1
            position_id = f"{self.name}-p{self._serial}"
            self._positions[position_id] = _Open(
                position_id,
                held.symbol,
                held.side,
                held.units,
                held.entry_price,
                held.entry_ms,
                held.leverage,
                rate,
                held.entry_fee,
            )
        self._cash = float(cash)
        return self.list_positions()

    # {
    #   "責務": {"place_order": "建ての成行の注文を受け付ける"},
    #   "処理": [
    #     "同じ番号の注文があれば、そのまま返す",
    #     "向き、数量、レバレッジが正しくなければ拒否する",
    #     "受付済みにして、判断より後の価格を待つ"
    #   ],
    #   "引数": {"request": "注文の依頼"},
    #   "戻り値": {"order": "受付済みか拒否の注文"}
    # }
    def place_order(self, request: OrderRequest) -> Order:
        known = self._orders.get(request.client_id)
        if known is not None:
            return known
        created = max(request.ts_ms, self.now_ms)
        order = Order(
            request.client_id,
            request.symbol,
            request.side,
            request.units,
            "entry",
            "market",
            OrderState.ACCEPTED,
            created,
            created,
            leverage=request.leverage,
            virtual=True,
        )
        valid = (
            request.side in (1, -1)
            and request.units > 0
            and request.leverage > 0
            and request.units == request.units
            and request.leverage == request.leverage
        )
        if not valid:
            order = replace(order, state=OrderState.REJECTED, reason="invalid")
        self._orders[request.client_id] = order
        return order

    # {
    #   "責務": {"place_stop": "建玉を守る逆指値を受け付ける"},
    #   "処理": [
    #     "同じ番号の注文があれば、そのまま返す",
    #     "建玉がなければ拒否する",
    #     "決済側の最新の価格がすでに水準に届いていれば拒否する",
    #     "受付済みにする"
    #   ],
    #   "引数": {"request": "逆指値の依頼"},
    #   "戻り値": {"order": "受付済みか拒否の注文"}
    # }
    def place_stop(self, request: StopRequest) -> Order:
        known = self._orders.get(request.client_id)
        if known is not None:
            return known
        position = self._positions.get(request.position_id)
        created = max(request.ts_ms, self.now_ms)
        order = Order(
            request.client_id,
            position.symbol if position else "",
            -position.side if position else 0,
            position.units if position else 0.0,
            "stop",
            "stop",
            OrderState.ACCEPTED,
            created,
            created,
            stop_price=request.stop_price,
            position_id=request.position_id,
            virtual=True,
        )
        reason = ""
        if position is None:
            reason = "no_position"
        elif not request.stop_price > 0:
            reason = "invalid"
        else:
            last = self._last.get(position.symbol)
            if last is not None and _breached(
                position.side, request.stop_price, _exit_price(position.side, last)
            ):
                reason = "stop_breached"
        if reason:
            order = replace(order, state=OrderState.REJECTED, reason=reason)
        self._orders[request.client_id] = order
        return order

    # {
    #   "責務": {"close_position": "建玉を指定した成行の決済を受け付ける"},
    #   "処理": [
    #     "同じ番号の注文があれば、そのまま返す",
    #     "建玉がないか数量が建玉を超えれば拒否する",
    #     "受付済みにして、依頼より後の価格を待つ"
    #   ],
    #   "引数": {"request": "決済の依頼"},
    #   "戻り値": {"order": "受付済みか拒否の注文"}
    # }
    def close_position(self, request: CloseRequest) -> Order:
        known = self._orders.get(request.client_id)
        if known is not None:
            return known
        position = self._positions.get(request.position_id)
        units = (
            request.units if request.units is not None else (position.units if position else 0.0)
        )
        created = max(request.ts_ms, self.now_ms)
        order = Order(
            request.client_id,
            position.symbol if position else "",
            -position.side if position else 0,
            units,
            "close",
            "market",
            OrderState.ACCEPTED,
            created,
            created,
            position_id=request.position_id,
            reason=request.reason,
            virtual=True,
        )
        if position is None:
            order = replace(order, state=OrderState.REJECTED, reason="no_position")
        elif not 0 < units <= position.units * (1 + _TOLERANCE):
            order = replace(order, state=OrderState.REJECTED, reason="invalid")
        self._orders[request.client_id] = order
        return order

    # {
    #   "責務": {"cancel_order": "受付済みの注文を取り消す"},
    #   "処理": ["受付済みなら取消済みにする", "他の状態は今の状態のまま返す"],
    #   "引数": {"client_id": "注文の番号", "ts_ms": "依頼の時刻"},
    #   "戻り値": {"order": "取り消した後か、今の注文"},
    #   "エラー": {"OrderNotFound": "注文を知らない"}
    # }
    def cancel_order(self, client_id: str, ts_ms: int) -> Order:
        order = self._orders.get(client_id)
        if order is None:
            raise OrderNotFound(f"注文を知りません: {client_id}")
        if order.state == OrderState.ACCEPTED:
            self._triggered.pop(client_id, None)
            order = self._set(order, OrderState.CANCELED, max(ts_ms, self.now_ms), "canceled")
        return order

    # {
    #   "責務": {"get_order": "番号から注文を返す"},
    #   "引数": {"client_id": "注文の番号"},
    #   "戻り値": {"order": "注文。なければNone"}
    # }
    def get_order(self, client_id: str) -> Order | None:
        return self._orders.get(client_id)

    # {
    #   "責務": {"list_orders": "終わった注文を含む注文の一覧を返す"},
    #   "戻り値": {"orders": "作った順の一覧"}
    # }
    def list_orders(self) -> tuple[Order, ...]:
        return tuple(self._orders.values())

    # {
    #   "責務": {"list_fills": "約定の一覧を返す"},
    #   "戻り値": {"fills": "約定した順の一覧"}
    # }
    def list_fills(self) -> tuple[Fill, ...]:
        return tuple(self._fills)

    # {
    #   "責務": {"list_positions": "今の建玉の一覧を返す"},
    #   "戻り値": {"positions": "建てた順の一覧"}
    # }
    def list_positions(self) -> tuple[Position, ...]:
        return tuple(
            Position(
                p.position_id,
                p.symbol,
                p.side,
                p.units,
                p.entry_price,
                p.entry_ms,
                p.leverage,
                self._margin(p),
                virtual=True,
            )
            for p in self._positions.values()
        )

    # {
    #   "責務": {"closed_trades": "決済を終えた取引の記録を返す"},
    #   "戻り値": {"trades": "決済した順の一覧。記録と分析が使う"}
    # }
    def closed_trades(self) -> tuple[ClosedTrade, ...]:
        return tuple(self._closed)

    # {
    #   "責務": {"realized_pnl": "指定の時刻の取引日に確定した損益を返す"},
    #   "処理": ["取引日(日本時間7時区切り)ごとに、決済した取引の手数料を引いた損益を足す"],
    #   "引数": {"ts_ms": "取引日に含まれる時刻"},
    #   "戻り値": {"pnl": "確定した損益(円)。損失は負"}
    # }
    def realized_pnl(self, ts_ms: int) -> float:
        return float(self._realized[int(trading_day(ts_ms))])

    # {
    #   "責務": {"get_balance": "残高と含み損益を円で返す"},
    #   "処理": [
    #     "建玉ごとに、決済する側の最新の価格との差を、円の値で円にする",
    #     "確定した残高に足して、証拠金を引いた使える額を求める"
    #   ],
    #   "戻り値": {"balance": "残高"}
    # }
    def get_balance(self) -> Balance:
        unrealized = 0.0
        margin = 0.0
        for position in self._positions.values():
            margin += self._margin(position)
            last = self._last.get(position.symbol)
            if last is None:
                continue
            rate = self._rate(position.symbol, self.now_ms) or position.entry_rate
            diff = _exit_price(position.side, last) - position.entry_price
            unrealized += position.side * diff * position.units * rate
        equity = self._cash + unrealized
        return Balance(self._cash, equity, margin, equity - margin, self.now_ms)

    # {
    #   "責務": {"on_quote": "新しい価格で、逆指値と成行の注文を約定する"},
    #   "処理": [
    #     "時計を進める(古い価格では戻さない)",
    #     "受付済みの逆指値を調べる。届いた記録があれば約定し、なければ届いたかを調べる",
    #     "欠けの後の最初の価格が水準を超えていれば、その価格で約定する",
    #     "判断より後の成行の注文を、時刻の順に約定する"
    #   ],
    #   "引数": {"quote": "買値と売値(models.Quote)。sourceは使わない"},
    #   "戻り値": {"fills": "この価格で約定した一覧"}
    # }
    def on_quote(self, quote: Quote) -> list[Fill]:
        previous = self._last.get(quote.symbol)
        self.now_ms = max(self.now_ms, quote.ts_ms)
        if previous is not None and quote.ts_ms <= previous.ts_ms:
            return []
        self._last[quote.symbol] = quote
        gap = previous is not None and quote.ts_ms - previous.ts_ms > self.config.gap_ms
        fills: list[Fill] = []
        for order in [o for o in self._orders.values() if _is_live(o, "stop", quote.symbol)]:
            position = self._positions.get(order.position_id or "")
            if position is None:
                self._triggered.pop(order.client_id, None)
                self._set(order, OrderState.CANCELED, quote.ts_ms, "no_position")
                continue
            now = _exit_price(position.side, quote)
            assert order.stop_price is not None
            if order.client_id in self._triggered:
                reached = self._triggered.pop(order.client_id)
                fills.extend(
                    self._fill_stop(order, position, quote, (order.stop_price, reached, now))
                )
            elif _breached(position.side, order.stop_price, now):
                if gap:
                    fills.extend(self._fill_stop(order, position, quote, (order.stop_price, now)))
                else:
                    self._triggered[order.client_id] = now
        for order in [o for o in self._orders.values() if _is_live(o, "market", quote.symbol)]:
            # 成行は、判断より後で、約定の遅れが過ぎた後に届いた最初の価格で約定する
            if (
                order.created_ms >= quote.ts_ms
                or quote.ts_ms < order.created_ms + self.config.latency_ms
            ):
                continue
            if order.purpose == "entry":
                fills.extend(self._fill_entry(order, quote))
            else:
                fills.extend(self._fill_close(order, quote))
        return fills

    # {
    #   "責務": {"_fill_entry": "建ての注文を、価格の売値か買値から不利な側で約定する"},
    #   "処理": [
    #     "円の値がなければ拒否する",
    #     "約定の価格と手数料から必要な証拠金を求め、使える額を超えれば拒否する",
    #     "建玉と約定を作り、手数料を残高から引く"
    #   ],
    #   "引数": {"order": "受付済みの建ての注文", "quote": "約定に使う価格"},
    #   "戻り値": {"fills": "約定の一覧(拒否なら空)"}
    # }
    def _fill_entry(self, order: Order, quote: Quote) -> list[Fill]:
        rate = self._rate(order.symbol, quote.ts_ms)
        if rate is None or not rate > 0:
            self._set(order, OrderState.REJECTED, quote.ts_ms, "no_rate")
            return []
        price = _fill(_mid(quote), _spread(quote), order.side, self.config.costs)
        fee = self.config.costs.fee_rate * price * order.units * rate
        margin = price * order.units * rate / order.leverage
        if margin > self.get_balance().available * (1 + _TOLERANCE):
            self._set(order, OrderState.REJECTED, quote.ts_ms, "margin")
            return []
        self._serial += 1
        position_id = f"{self.name}-p{self._serial}"
        self._positions[position_id] = _Open(
            position_id,
            order.symbol,
            order.side,
            order.units,
            price,
            quote.ts_ms,
            order.leverage,
            rate,
            fee,
        )
        self._cash -= fee
        self._set(
            order,
            OrderState.FILLED,
            quote.ts_ms,
            "",
            position_id=position_id,
            filled_units=order.units,
            fill_price=price,
        )
        return [
            self._record_fill(order, order.side, order.units, price, fee, quote.ts_ms, position_id)
        ]

    # {
    #   "責務": {"_fill_close": "決済の注文を、決済する側の価格から不利な側で約定する"},
    #   "処理": ["建玉がなければ拒否する", "約定の価格を求めて、建玉を減らし、損益を確定する"],
    #   "引数": {"order": "受付済みの決済の注文", "quote": "約定に使う価格"},
    #   "戻り値": {"fills": "約定の一覧(拒否なら空)"}
    # }
    def _fill_close(self, order: Order, quote: Quote) -> list[Fill]:
        position = self._positions.get(order.position_id or "")
        if position is None:
            self._set(order, OrderState.REJECTED, quote.ts_ms, "no_position")
            return []
        price = _fill(_mid(quote), _spread(quote), -position.side, self.config.costs)
        return [self._settle(order, position, min(order.units, position.units), price, quote.ts_ms)]

    # {
    #   "責務": {"_fill_stop": "届いた逆指値を、最も不利な価格で約定する"},
    #   "処理": [
    #     "水準、届いた価格、次の価格のうち、決済する側で最も不利な値を選ぶ",
    #     "約定する価格のスプレッドから求めたすべりを、さらに不利な側へ加える"
    #   ],
    #   "引数": {
    #     "order": "逆指値の注文", "position": "守る建玉", "quote": "約定に使う価格",
    #     "levels": "比べる決済側の価格(水準を含む)"
    #   },
    #   "戻り値": {"fills": "約定の一覧"}
    # }
    def _fill_stop(
        self, order: Order, position: _Open, quote: Quote, levels: tuple[float, ...]
    ) -> list[Fill]:
        worst = min(levels) if position.side > 0 else max(levels)
        slip = self.config.costs.slippage_spreads * _spread(quote)
        price = worst - position.side * slip
        return [self._settle(order, position, position.units, price, quote.ts_ms)]

    # {
    #   "責務": {"_settle": "決済の約定を反映し、取引の記録を作る"},
    #   "処理": [
    #     "決済の手数料と、建ての手数料の按分を求める",
    #     "円の値で、手数料を引く前の損益を円にする",
    #     "残高と取引日の損益に足し、建玉を減らして、残りがなければ消す"
    #   ],
    #   "引数": {
    #     "order": "決済か逆指値の注文", "position": "建玉", "units": "決済する数量",
    #     "price": "約定の価格", "ts_ms": "約定の時刻"
    #   },
    #   "戻り値": {"fill": "約定"}
    # }
    def _settle(
        self, order: Order, position: _Open, units: float, price: float, ts_ms: int
    ) -> Fill:
        rate = self._rate(position.symbol, ts_ms) or position.entry_rate
        fee = self.config.costs.fee_rate * price * units * rate
        share = units / position.units
        entry_fee = position.entry_fee_left * share
        gross = position.side * (price - position.entry_price) * units * rate
        reason = "stop" if order.purpose == "stop" else (order.reason or "close")
        net = gross - fee - entry_fee
        self._cash += gross - fee
        self._realized[int(trading_day(ts_ms))] += net
        self._closed.append(
            ClosedTrade(
                position.position_id,
                position.symbol,
                position.side,
                units,
                position.leverage,
                position.entry_ms,
                ts_ms,
                position.entry_price,
                price,
                fee + entry_fee,
                net,
                reason,
                virtual=True,
            )
        )
        position.entry_fee_left -= entry_fee
        position.units -= units
        if position.units <= _TOLERANCE:
            del self._positions[position.position_id]
            self._cancel_stops(position.position_id, ts_ms)
        self._set(
            order,
            OrderState.FILLED,
            ts_ms,
            order.reason,
            filled_units=units,
            fill_price=price,
        )
        return self._record_fill(
            order, -position.side, units, price, fee, ts_ms, position.position_id, reason, gross
        )

    # {
    #   "責務": {"_cancel_stops": "建玉がなくなった後に残った逆指値を取り消す"},
    #   "処理": ["受付済みの逆指値を取消済みにし、届いた記録を消す。新しい建玉を作らないため"],
    #   "引数": {"position_id": "なくなった建玉", "ts_ms": "時刻"},
    #   "戻り値": []
    # }
    def _cancel_stops(self, position_id: str, ts_ms: int) -> None:
        for order in list(self._orders.values()):
            if order.kind == "stop" and order.position_id == position_id:
                if order.state == OrderState.ACCEPTED:
                    self._triggered.pop(order.client_id, None)
                    self._set(order, OrderState.CANCELED, ts_ms, "no_position")

    # {
    #   "責務": {"_record_fill": "約定を一覧に足して返す"},
    #   "引数": {
    #     "order": "注文", "side": "約定の向き", "units": "数量", "price": "価格",
    #     "fee": "手数料(円)",
    #     "ts_ms": "時刻", "position_id": "建玉", "reason": "決済の理由", "pnl": "確定した損益"
    #   },
    #   "戻り値": {"fill": "約定"}
    # }
    def _record_fill(
        self,
        order: Order,
        side: int,
        units: float,
        price: float,
        fee: float,
        ts_ms: int,
        position_id: str,
        reason: str = "",
        pnl: float | None = None,
    ) -> Fill:
        fill = Fill(
            f"{self.name}-f{len(self._fills) + 1}",
            order.client_id,
            order.symbol,
            side,
            units,
            price,
            fee,
            ts_ms,
            position_id,
            order.purpose,
            reason=reason,
            pnl=pnl,
            virtual=True,
        )
        self._fills.append(fill)
        return fill

    # {
    #   "責務": {"_set": "注文の状態を変えて保存する"},
    #   "引数": {
    #     "order": "今の注文", "state": "新しい状態", "ts_ms": "時刻", "reason": "理由",
    #     "changes": "他に変える項目"
    #   },
    #   "戻り値": {"order": "変えた注文"}
    # }
    def _set(self, order: Order, state: OrderState, ts_ms: int, reason: str, **changes) -> Order:
        new = replace(order, state=state, updated_ms=ts_ms, reason=reason, **changes)
        self._orders[order.client_id] = new
        return new

    # {
    #   "責務": {"_margin": "建玉の証拠金を円で返す"},
    #   "引数": {"position": "建玉"},
    #   "戻り値": {"margin": "建値×数量×円の値÷レバレッジ"}
    # }
    def _margin(self, position: _Open) -> float:
        return position.entry_price * position.units * position.entry_rate / position.leverage


# {
#   "責務": {"_is_live": "指定の種類の、受付済みの注文かを判定する"},
#   "引数": {"order": "注文", "kind": "marketかstop", "symbol": "銘柄"},
#   "戻り値": {"live": "受付済みで、種類と銘柄が合えばTrue"}
# }
def _is_live(order: Order, kind: str, symbol: str) -> bool:
    return order.state == OrderState.ACCEPTED and order.kind == kind and order.symbol == symbol


# {
#   "責務": {"_mid": "買値と売値の中値を返す"},
#   "引数": {"quote": "価格"},
#   "戻り値": {"mid": "中値"}
# }
def _mid(quote: Quote) -> float:
    return (float(quote.bid) + float(quote.ask)) / 2


# {
#   "責務": {"_spread": "売値と買値の差を返す"},
#   "引数": {"quote": "価格"},
#   "戻り値": {"spread": "価格差"}
# }
def _spread(quote: Quote) -> float:
    return float(quote.ask) - float(quote.bid)


# {
#   "責務": {"_exit_price": "建玉を決済する側の価格を返す"},
#   "引数": {"side": "建玉の向き", "quote": "価格"},
#   "戻り値": {"price": "買い建玉は買値、売り建玉は売値"}
# }
def _exit_price(side: int, quote: Quote) -> float:
    return float(quote.bid) if side > 0 else float(quote.ask)


# {
#   "責務": {"_breached": "決済側の価格が、逆指値の水準に届いたかを判定する"},
#   "引数": {"side": "建玉の向き", "level": "水準", "price": "決済側の価格"},
#   "戻り値": {"breached": "買い建玉は水準以下、売り建玉は水準以上でTrue"}
# }
def _breached(side: int, level: float, price: float) -> bool:
    return side * (price - level) <= 0
