# {
#   "責務": {"runtime.convert": "口座の型を記録の型に変え、注文の記録先を実装する"},
#   "補足": [
#     "口座の部品(trading)と記録(ledger)は互いに依存しないので、変換はここに置きます",
#     "約定と取引の番号は、再起動で口座の連番が1に戻っても重ならないように、時刻を足します",
#     "記録の型に入らない値は ValueError になります。保存先の失敗は LedgerWriteError です",
#     "口座の識別子(account_id)は、変換の引数で渡します。省略はmainです"
#   ]
# }
import math
from collections.abc import Callable

from fx_trader.ledger import records as led
from fx_trader.ledger.journal import LedgerWriteError, save
from fx_trader.predict.models import Prediction as ModelPrediction
from fx_trader.runtime.types import Target
from fx_trader.storage import Store
from fx_trader.trading import records as acc
from fx_trader.trading.trader import JournalError

# 口座の注文の状態から、記録の注文の状態への対応。綴りが違うのは取消済みだけ
_STATES = {state: state.value for state in acc.OrderState} | {acc.OrderState.CANCELED: "cancelled"}
# 口座の注文の目的から、記録の目的への対応
_PURPOSES = {"entry": "entry", "stop": "stop", "close": "exit"}


# {
#   "責務": {"asset_of_source": "取得元から、税の区分になる銘柄の種類を返す"},
#   "処理": ["GMOコインのFXはfx、他の取得元はcryptoにする"],
#   "引数": {"source": "取得元"},
#   "戻り値": {"asset": "fxかcrypto"}
# }
def asset_of_source(source: str) -> str:
    return "fx" if source == "gmo_fx" else "crypto"


# {
#   "責務": {"_account": "仮想か実際かを、記録の口座の名前にする"},
#   "引数": {"virtual": "仮想口座ならTrue"},
#   "戻り値": {"account": "virtualかreal"}
# }
def _account(virtual: bool) -> str:
    return "virtual" if virtual else "real"


# {
#   "責務": {"_side": "買いが1、売りが-1の向きを、記録の売買の名前にする"},
#   "引数": {"side": "向き"},
#   "戻り値": {"side": "buyかsell。他の値は空で、記録の型の検査で弾かれる"}
# }
def _side(side: int) -> str:
    return {1: "buy", -1: "sell"}.get(side, "")


# {
#   "責務": {"trade_id": "取引の記録の番号を作る"},
#   "処理": ["建玉の番号に、建てた時刻を付ける。再起動後の同じ番号と区別するため"],
#   "引数": {"trade": "決済した取引"},
#   "戻り値": {"trade_id": "番号"}
# }
def trade_id(trade: acc.ClosedTrade) -> str:
    return f"{trade.position_id}@{trade.entry_ms}"


# {
#   "責務": {"fill_id": "約定の記録の番号を作る"},
#   "処理": ["口座の約定の番号に、約定の時刻を付ける"],
#   "引数": {"fill": "約定"},
#   "戻り値": {"fill_id": "番号"}
# }
def fill_id(fill: acc.Fill) -> str:
    return f"{fill.fill_id}@{fill.ts_ms}"


# {
#   "責務": {"ledger_order": "口座の注文を、記録の注文にする"},
#   "処理": ["向き、状態、目的を記録の名前にする", "逆指値は価格、成行はNoneにする"],
#   "引数": {
#     "order": "口座の注文", "asset": "銘柄の種類", "prediction_key": "元の予測の鍵。なければNone",
#     "account_id": "口座の識別子"
#   },
#   "戻り値": {"order": "記録の注文"},
#   "エラー": {"ValueError": "記録の型に入らない値(建玉がない逆指値の数量0など)"}
# }
def ledger_order(
    order: acc.Order, asset: str, prediction_key: str | None, account_id: str = led.ACCOUNT_MAIN
) -> led.Order:
    return led.Order(
        order.client_id,
        _account(order.virtual),
        order.symbol,
        asset,
        _side(order.side),
        order.units,
        order.leverage,
        _PURPOSES[order.purpose],
        _STATES[order.state],
        order.updated_ms,
        order.stop_price,
        prediction_key,
        account_id,
    )


# {
#   "責務": {"ledger_fill": "口座の約定を、記録の約定にする"},
#   "引数": {"fill": "口座の約定", "account_id": "口座の識別子"},
#   "戻り値": {"fill": "記録の約定。業者の約定の番号はNone"},
#   "エラー": {"ValueError": "記録の型に入らない値"}
# }
def ledger_fill(fill: acc.Fill, account_id: str = led.ACCOUNT_MAIN) -> led.Fill:
    return led.Fill(
        fill_id(fill),
        fill.client_id,
        _account(fill.virtual),
        fill.symbol,
        _side(fill.side),
        fill.units,
        fill.price,
        fill.fee,
        fill.ts_ms,
        None,
        account_id,
    )


# {
#   "責務": {"ledger_trade": "決済した取引を、記録の取引にする"},
#   "処理": ["費用は手数料にする。スプレッドとすべりは、建値と決済の価格に含まれている"],
#   "引数": {
#     "trade": "決済した取引", "asset": "銘柄の種類",
#     "prediction_key": "元の予測の鍵。なければNone",
#     "expected_pnl": "建てた時に予想した利益(円)。なければNone", "account_id": "口座の識別子"
#   },
#   "戻り値": {"trade": "記録の取引"},
#   "エラー": {"ValueError": "記録の型に入らない値"}
# }
def ledger_trade(
    trade: acc.ClosedTrade,
    asset: str,
    prediction_key: str | None,
    expected_pnl: float | None,
    account_id: str = led.ACCOUNT_MAIN,
) -> led.Trade:
    return led.Trade(
        trade_id(trade),
        _account(trade.virtual),
        asset,
        trade.symbol,
        _side(trade.side),
        trade.units,
        trade.leverage,
        trade.entry_ms,
        trade.exit_ms,
        trade.entry_price,
        trade.exit_price,
        trade.fees,
        trade.pnl,
        trade.reason,
        prediction_key,
        expected_pnl,
        account_id,
    )


# {
#   "責務": {"ledger_prediction": "予測を、記録の予測にする"},
#   "処理": [
#     "上がる見込みは、上がる方向なら自信、下がる方向なら1から自信を引いた値、他は0.5",
#     "値幅の自信が有限でなければNoneにする"
#   ],
#   "引数": {
#     "target": "対象", "prediction": "予測", "mid": "予測を処理した時点の中値",
#     "spread": "その時点のスプレッド", "account_id": "口座の識別子",
#     "version": "記録する版の名前。Noneは対象の版(外部の戦略の口座は戦略の名前)"
#   },
#   "戻り値": {"prediction": "記録の予測"},
#   "エラー": {"ValueError": "記録の型に入らない値"},
#   "補足": ["方向がどちらでもない予測は、上がる見込みが分からないので0.5にします"]
# }
def ledger_prediction(
    target: Target,
    prediction: ModelPrediction,
    mid: float,
    spread: float,
    account_id: str = led.ACCOUNT_MAIN,
    version: str | None = None,
) -> led.Prediction:
    prob_up = {1: prediction.confidence, -1: 1.0 - prediction.confidence}.get(
        prediction.direction, 0.5
    )
    confidence = prediction.range_confidence
    return led.Prediction(
        prediction.ts_ms,
        target.symbol,
        target.horizon_min,
        target.version if version is None else version,
        prediction.direction,
        prob_up,
        prediction.expected,
        prediction.low,
        prediction.high,
        confidence if math.isfinite(confidence) else None,
        mid,
        spread,
        account_id,
    )


# {
#   "責務": {"LedgerOrderJournal": "Traderの注文の記録先。状態が変わるたびに、記録へ追記する"},
#   "補足": [
#     "保存できない時と、記録の型に入らない時は JournalError にします。Traderは新規注文を止めます"
#   ]
# }
class LedgerOrderJournal:
    # {
    #   "責務": {"__init__": "保存先と、銘柄と注文の番号から値を引く関数を持つ"},
    #   "引数": {
    #     "store": "記録の保存先", "asset_of": "銘柄から銘柄の種類を返す関数",
    #     "key_of": "注文の番号から元の予測の鍵(なければNone)を返す関数",
    #     "account_id": "口座の識別子"
    #   },
    #   "戻り値": []
    # }
    def __init__(
        self,
        store: Store,
        asset_of: Callable[[str], str],
        key_of: Callable[[str], str | None],
        account_id: str = led.ACCOUNT_MAIN,
    ) -> None:
        self._account_id = account_id
        self._store = store
        self._asset_of = asset_of
        self._key_of = key_of

    # {
    #   "責務": {"record": "注文の今の状態を、記録の注文として追記する"},
    #   "引数": {"order": "口座の注文"},
    #   "戻り値": [],
    #   "エラー": {"JournalError": "保存できない、または記録の型に入らない"}
    # }
    def record(self, order: acc.Order) -> None:
        try:
            made = ledger_order(
                order, self._asset_of(order.symbol), self._key_of(order.client_id), self._account_id
            )
            save(self._store, [made])
        except (LedgerWriteError, ValueError, KeyError) as error:
            raise JournalError(f"注文を記録できません: {error}") from error
