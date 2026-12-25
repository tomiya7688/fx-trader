# {
#   "責務": {"ledger.reconcile": "実口座の約定の記録と、業者の約定の一覧を照合する"},
#   "補足": [
#     "業者の一覧の取得と通知は、口座の部品が行います。ここは差を返すだけです",
#     "仮想口座の約定は、業者に対応がないため照合しません"
#   ]
# }
import math
from collections.abc import Iterable
from dataclasses import dataclass

from fx_trader.ledger.records import Fill


# {
#   "責務": {"BrokerFill": "業者の約定の一覧の1件を表す"},
#   "フィールド": {
#     "broker_fill_id": "業者の約定番号", "symbol": "銘柄", "side": "売買", "qty": "数量",
#     "price": "約定価格", "ts_ms": "約定の時刻"
#   }
# }
@dataclass(frozen=True)
class BrokerFill:
    broker_fill_id: str
    symbol: str
    side: str
    qty: float
    price: float
    ts_ms: int


# {
#   "責務": {"Difference": "照合で見つかった差を1件表す"},
#   "フィールド": {
#     "kind": "missing_at_broker(記録だけにある)、missing_in_ledger(業者だけにある)、"
#     "mismatch(両方にあるが内容が違う)、missing_broker_id(実口座の約定に業者の番号がない)、"
#     "duplicate_in_ledger(実口座の約定で同じ業者の番号が2件以上ある)、"
#     "duplicate_at_broker(業者の一覧で同じ番号が2件以上ある)",
#     "broker_fill_id": "業者の約定番号。ない場合は空", "detail": "内容"
#   }
# }
@dataclass(frozen=True)
class Difference:
    kind: str
    broker_fill_id: str
    detail: str


# {
#   "責務": {"compare_fills": "実口座の約定の記録と業者の一覧を照合する"},
#   "処理": [
#     "業者の番号がない実口座の約定を差にする",
#     "同じ業者の番号が2件以上の約定と一覧は、最初の1件で比べ、重複を差にする(隠さない)",
#     "業者の番号で組にし、片方にしかない約定と、銘柄、売買、数量、価格が違う約定を差にする"
#   ],
#   "引数": {"fills": "記録した約定", "broker_fills": "業者の約定の一覧"},
#   "戻り値": {"differences": "差の一覧。なければ空"},
#   "補足": ["時刻は、業者と手元で測る点が違うため比べません"]
# }
def compare_fills(fills: Iterable[Fill], broker_fills: Iterable[BrokerFill]) -> list[Difference]:
    found: list[Difference] = []
    ledger: dict[str, Fill] = {}
    for fill in fills:
        if fill.account != "real":
            continue
        if fill.broker_fill_id is None:
            found.append(Difference("missing_broker_id", "", f"約定{fill.fill_id}"))
        elif fill.broker_fill_id in ledger:
            # 同じ業者の約定を2回記録すると、後の行で前の行を上書きして隠れるため、差にする
            found.append(
                Difference(
                    "duplicate_in_ledger",
                    fill.broker_fill_id,
                    f"約定{ledger[fill.broker_fill_id].fill_id}と{fill.fill_id}",
                )
            )
        else:
            ledger[fill.broker_fill_id] = fill
    at_broker: dict[str, BrokerFill] = {}
    for item in broker_fills:
        if item.broker_fill_id in at_broker:
            found.append(
                Difference(
                    "duplicate_at_broker", item.broker_fill_id, "業者の一覧に同じ番号が2件あります"
                )
            )
        else:
            at_broker[item.broker_fill_id] = item
    for broker_id in sorted(ledger.keys() | at_broker.keys()):
        mine, theirs = ledger.get(broker_id), at_broker.get(broker_id)
        if theirs is None:
            found.append(Difference("missing_at_broker", broker_id, "業者の一覧にありません"))
        elif mine is None:
            found.append(Difference("missing_in_ledger", broker_id, "記録にありません"))
        elif not _same(mine, theirs):
            found.append(
                Difference(
                    "mismatch",
                    broker_id,
                    f"記録 {mine.symbol} {mine.side} {mine.qty} {mine.price}、"
                    f"業者 {theirs.symbol} {theirs.side} {theirs.qty} {theirs.price}",
                )
            )
    return found


# {
#   "責務": {"_same": "記録の約定と業者の約定の内容が同じかを返す"},
#   "処理": ["銘柄と売買が同じで、数量と価格がほぼ等しいかを調べる"],
#   "引数": {"mine": "記録した約定", "theirs": "業者の約定"},
#   "戻り値": {"same": "同じならTrue"}
# }
def _same(mine: Fill, theirs: BrokerFill) -> bool:
    return (
        mine.symbol == theirs.symbol
        and mine.side == theirs.side
        and math.isclose(mine.qty, theirs.qty, rel_tol=1e-9)
        and math.isclose(mine.price, theirs.price, rel_tol=1e-9)
    )
