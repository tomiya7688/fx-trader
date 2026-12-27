# {
#   "責務": {"ledger.journal": "記録を追記だけで保存し、種類ごとに読み出す"},
#   "補足": [
#     "保存に失敗したら LedgerWriteError にします。呼ぶ側は新規注文を止めます",
#     "同じ鍵の記録は、後の行が前の行を訂正します。前の行も消さず、履歴で読めます",
#     "注文とモードは状態の履歴なので、訂正で置き換えず、全部を返します"
#   ]
# }
import sqlite3
from collections.abc import Sequence
from typing import Any

from fx_trader.ledger.records import (
    KINDS,
    LiveStop,
    ModeChange,
    Order,
    from_dict,
    key_of,
    kind_of,
    to_dict,
)
from fx_trader.storage import Store

# 訂正で置き換えず、全部の行を返す型
_EVENT_LOGS = (Order, ModeChange)


# {
#   "責務": {"LedgerWriteError": "記録を保存できなかったことを表す。注文を止める合図にする"}
# }
class LedgerWriteError(Exception):
    pass


# {
#   "責務": {"save": "記録を1回のトランザクションで追記する"},
#   "処理": [
#     "全部の記録の種類と鍵と内容を先に作る",
#     "保存先に追記する。失敗したら全部を取り消して、LedgerWriteErrorにする"
#   ],
#   "引数": {"store": "保存先", "records": "ledger.records の型の記録"},
#   "戻り値": {"ids": "行の番号。追記の順に大きくなる"},
#   "エラー": {
#     "TypeError": "記録の型でない。何も保存しない",
#     "LedgerWriteError": "保存できなかった。何も保存しない"
#   }
# }
def save(store: Store, records: Sequence[object]) -> list[int]:
    rows = [(kind_of(record), key_of(record), to_dict(record)) for record in records]
    try:
        return store.append_ledger(rows)
    except (sqlite3.Error, TypeError, ValueError) as error:
        raise LedgerWriteError(f"記録を保存できません: {error}") from error


# {
#   "責務": {"load": "指定の型の記録を、追記した順に読み出す"},
#   "処理": [
#     "種類の行を読み、型に戻す",
#     "履歴を求めない場合は、同じ鍵の行を後の行だけにする。注文とモードは全部を返す"
#   ],
#   "引数": {"store": "保存先", "cls": "記録の型", "history": "Trueなら訂正前の行も返す"},
#   "戻り値": {"records": "記録の一覧。訂正した記録は、最後に追記した位置に並ぶ"}
# }
def load[T](store: Store, cls: type[T], *, history: bool = False) -> list[T]:
    rows = store.ledger_rows(kind_of_type(cls))
    if not history and cls not in _EVENT_LOGS:
        latest: dict[str, tuple[int, dict[str, Any]]] = {}
        for row_id, key, _, body in rows:
            latest[key] = (row_id, body)
        rows = [(row_id, key, "", body) for key, (row_id, body) in latest.items()]
        rows.sort(key=lambda row: row[0])
    return [from_dict(cls, body) for _, _, _, body in rows]


# {
#   "責務": {"latest_live_stop": "実口座の停止の、今の状態の記録を返す"},
#   "処理": ["鍵が空の同じ記録なので、読み出すと最後の1件だけになる"],
#   "引数": {"store": "保存先"},
#   "戻り値": {"stop": "最後の記録。一度も無ければNone"},
#   "エラー": {"KeyError, TypeError, ValueError": "記録が壊れている"}
# }
def latest_live_stop(store: Store) -> LiveStop | None:
    found = load(store, LiveStop)
    return found[-1] if found else None


# {
#   "責務": {"kind_of_type": "記録の型から種類の名前を返す"},
#   "処理": ["型から種類を探す"],
#   "引数": {"cls": "記録の型"},
#   "戻り値": {"kind": "種類の名前"},
#   "エラー": {"TypeError": "記録の型でない"}
# }
def kind_of_type(cls: type) -> str:
    for kind, known in KINDS.items():
        if known is cls:
            return kind
    raise TypeError(f"記録の型ではありません: {cls.__name__}")
