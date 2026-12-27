# {
#   "責務": {"runtime.virtual_restore": "記録(ledger)から、仮想口座の建玉と残高を求める"},
#   "補足": [
#     "読むだけです。記録は書き換えません",
#     "建ての約定と取引は、銘柄と建てた時刻で対応づけます。約定の記録に建玉の番号が無いためです",
#     "一部だけの決済は扱いません。記録が食い違う時はエラーにします"
#   ]
# }
import re
from collections.abc import Sequence
from dataclasses import dataclass

from fx_trader.ledger import records as led
from fx_trader.trading.virtual import Holding

# 建玉の番号の連番。取引の番号と、逆指値と決済の注文の番号に入る
_SERIAL = re.compile(r"-p(\d+)(?=[-@])")


# {
#   "責務": {"RestoreError": "記録が食い違い、口座の状態を決められないことを表す"}
# }
class RestoreError(ValueError):
    pass


# {
#   "責務": {"RecordedState": "記録から求めた口座の状態を保持する"},
#   "フィールド": {
#     "holdings": "未決済の建玉", "stop_prices": "holdingsの順の逆指値の価格。記録が無ければNone",
#     "cash": "確定した残高(円)", "serial": "使い済みの建玉の連番の最大"
#   }
# }
@dataclass(frozen=True)
class RecordedState:
    holdings: tuple[Holding, ...]
    stop_prices: tuple[float | None, ...]
    cash: float
    serial: int


# {
#   "責務": {"recorded_state": "1つの口座の記録から、未決済の建玉と残高を求める"},
#   "処理": [
#     "注文は番号ごとに最後の行を今の状態にする",
#     "約定済みの建ての注文には約定が必要。約定には注文の記録が必要",
#     "建ての約定と同じ銘柄と建てた時刻の取引が無ければ未決済、数量が同じなら決済済み",
#     "逆指値の価格は、建てた後の同じ銘柄の、最後の逆指値の注文から取る",
#     "残高は、元手に取引の損益を足し、未決済の建ての手数料を引く"
#   ],
#   "引数": {
#     "orders": "注文の記録(追記の順)", "fills": "約定の記録", "trades": "取引の記録",
#     "account_id": "口座の識別子", "capital": "元手(円)"
#   },
#   "戻り値": {"state": "口座の状態"},
#   "エラー": {"RestoreError": "記録が食い違う、同じ銘柄の未決済が2件以上ある"}
# }
def recorded_state(
    orders: Sequence[led.Order],
    fills: Sequence[led.Fill],
    trades: Sequence[led.Trade],
    account_id: str,
    capital: float,
) -> RecordedState:
    mine = [o for o in orders if o.account_id == account_id]
    latest = {o.order_id: o for o in mine}
    filled = [f for f in fills if f.account_id == account_id]
    closed = [t for t in trades if t.account_id == account_id]
    unknown = [f.fill_id for f in filled if f.order_id not in latest]
    if unknown:
        raise RestoreError(f"注文の記録が無い約定があります: {unknown}")
    entries = sorted(
        (f for f in filled if latest[f.order_id].kind == "entry"), key=lambda f: f.ts_ms
    )
    done = {f.order_id for f in entries}
    missing = [
        o.order_id
        for o in latest.values()
        if o.kind == "entry" and o.state == "filled" and o.order_id not in done
    ]
    if missing:
        raise RestoreError(f"約定の記録が無い約定済みの建ての注文があります: {missing}")
    entry_keys = {(f.symbol, f.ts_ms) for f in entries}
    orphans = [t.trade_id for t in closed if (t.symbol, t.entry_ms) not in entry_keys]
    if orphans:
        raise RestoreError(f"建ての約定が無い取引があります: {orphans}")
    holdings: list[Holding] = []
    stops: list[float | None] = []
    for fill in entries:
        returned = sum(t.qty for t in closed if (t.symbol, t.entry_ms) == (fill.symbol, fill.ts_ms))
        if returned == fill.qty:
            continue
        if returned or any(h.symbol == fill.symbol for h in holdings):
            raise RestoreError(f"未決済の建玉を決められません: {fill.symbol}")
        side = 1 if fill.side == "buy" else -1
        leverage = latest[fill.order_id].leverage
        holdings.append(
            Holding(fill.symbol, side, fill.qty, fill.price, fill.ts_ms, leverage, fill.fee)
        )
        prices = [
            o.price
            for o in mine
            if o.kind == "stop" and o.symbol == fill.symbol and o.ts_ms >= fill.ts_ms
        ]
        stops.append(prices[-1] if prices else None)
    cash = capital + sum(t.pnl for t in closed) - sum(h.entry_fee for h in holdings)
    ids = [t.trade_id for t in closed] + list(latest)
    serial = max((int(m) for ident in ids for m in _SERIAL.findall(ident)), default=0)
    return RecordedState(tuple(holdings), tuple(stops), cash, max(serial, len(entries)))
