# {
#   "責務": {"allocation.state": "見直しの結果を ledger に追記して保存し、再起動で復元する"},
#   "補足": [
#     "ledger の種類は allocation_review、鍵は見直しの時刻です。記録は追記だけで、変えません",
#     "最後の記録が今の順位と割合です。読めない記録は飛ばします(捨てた件数は skipped)",
#     "保存に失敗したら LedgerWriteError を上げ、状態は変えません"
#   ]
# }
import math
import sqlite3
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from fx_trader.allocation.config import AllocationConfig
from fx_trader.allocation.review import STATUSES, Entry, Review, decide_review, is_due
from fx_trader.allocation.scoring import Pair, score_symbols
from fx_trader.ledger.journal import LedgerWriteError
from fx_trader.ledger.records import Trade
from fx_trader.storage import Store

KIND = "allocation_review"


# {
#   "責務": {"AllocationState": "見直しの履歴と、今の順位と割合を保持する"},
#   "フィールド": {"reviews": "追記した順の見直し", "skipped": "読めずに飛ばした記録の件数"}
# }
@dataclass
class AllocationState:
    reviews: list[Review] = field(default_factory=list)
    skipped: int = 0

    # {
    #   "責務": {"latest": "最後の見直しを返す"},
    #   "戻り値": {"review": "最後の見直し。なければNone"}
    # }
    @property
    def latest(self) -> Review | None:
        return self.reviews[-1] if self.reviews else None

    # {
    #   "責務": {"shares": "今の割合を返す"},
    #   "戻り値": {"shares": "商品の名前から割合への辞書。見直しがなければ空"}
    # }
    def shares(self) -> dict[str, float]:
        return {e.symbol: e.share for e in self.latest.entries} if self.latest else {}


# {
#   "責務": {"_to_dict": "見直しをJSONにできる辞書にする"},
#   "引数": {"review": "見直し"},
#   "戻り値": {"body": "辞書"}
# }
def _to_dict(review: Review) -> dict[str, Any]:
    return {
        "ts_ms": review.ts_ms,
        "day": review.day,
        "entries": [
            {
                "symbol": e.symbol,
                "kind": e.kind,
                "status": e.status,
                "rank": e.rank,
                "trust": e.trust,
                "count": e.count,
                "target": e.target,
                "share": e.share,
                "reason": e.reason,
            }
            for e in review.entries
        ],
    }


# {
#   "責務": {"_number": "有限の数を返す"},
#   "引数": {"value": "値"},
#   "戻り値": {"number": "値"},
#   "エラー": {"ValueError": "数でない、nan、無限大"}
# }
def _number(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        raise ValueError(f"数が不正です: {value!r}")
    return float(value)


# {
#   "責務": {"_from_dict": "辞書から見直しを作り、値を検査する"},
#   "引数": {"body": "保存した辞書"},
#   "戻り値": {"review": "見直し"},
#   "エラー": {"ValueError": "項目の過不足、型、範囲の違反"}
# }
def _from_dict(body: Any) -> Review:
    try:
        entries = []
        for raw in body["entries"]:
            share = _number(raw["share"])
            rank = raw["rank"]
            if raw["status"] not in STATUSES or not 0 <= share <= 1:
                raise ValueError("状態か割合が不正です")
            if rank is not None and (isinstance(rank, bool) or not isinstance(rank, int)):
                raise ValueError("順位が不正です")
            if not isinstance(raw["symbol"], str) or not raw["symbol"]:
                raise ValueError("名前が不正です")
            entries.append(
                Entry(
                    raw["symbol"],
                    str(raw["kind"]),
                    raw["status"],
                    rank,
                    _number(raw["trust"]),
                    int(_number(raw["count"])),
                    _number(raw["target"]),
                    share,
                    str(raw.get("reason", "")),
                )
            )
        return Review(int(_number(body["ts_ms"])), int(_number(body["day"])), tuple(entries))
    except (KeyError, TypeError) as error:
        raise ValueError(f"見直しの記録を読めません: {error}") from error


# {
#   "責務": {"save_review": "見直しを ledger に追記する"},
#   "引数": {"store": "保存先", "review": "見直し"},
#   "戻り値": [],
#   "エラー": {"LedgerWriteError": "保存できない"}
# }
def save_review(store: Store, review: Review) -> None:
    try:
        store.append_ledger([(KIND, str(review.ts_ms), _to_dict(review))])
    except (sqlite3.Error, TypeError, ValueError) as error:
        raise LedgerWriteError(f"見直しを保存できません: {error}") from error


# {
#   "責務": {"load_reviews": "保存した見直しを、追記した順に読む"},
#   "処理": ["読めない記録は飛ばす"],
#   "引数": {"store": "保存先"},
#   "戻り値": {"reviews": "見直しの一覧"}
# }
def load_reviews(store: Store) -> list[Review]:
    return restore_reviews(store)[0]


# {
#   "責務": {"restore_reviews": "保存した見直しと、飛ばした件数を返す"},
#   "引数": {"store": "保存先"},
#   "戻り値": {"result": "(見直しの一覧, 飛ばした件数)"}
# }
def restore_reviews(store: Store) -> tuple[list[Review], int]:
    reviews = []
    skipped = 0
    for _, _, _, body in store.ledger_rows(KIND):
        try:
            reviews.append(_from_dict(body))
        except ValueError:
            skipped += 1
    return reviews, skipped


# {
#   "責務": {"restore": "見直しの一覧から、状態を復元する"},
#   "引数": {"reviews": "追記した順の見直し", "skipped": "飛ばした件数"},
#   "戻り値": {"state": "状態。最後の見直しが今の順位と割合"}
# }
def restore(reviews: Iterable[Review], skipped: int = 0) -> AllocationState:
    return AllocationState(list(reviews), skipped)


# {
#   "責務": {"review_if_due": "見直しの時期なら、成績を求めて順位と割合を決め、保存する"},
#   "処理": [
#     "前の見直しから周期がたっていなければ何もしない",
#     "見直しの時刻までに確定した記録から成績を求め、順位と割合を決める",
#     "保存してから、状態に加える"
#   ],
#   "引数": {
#     "store": "保存先", "state": "状態", "as_of_ms": "今の時刻",
#     "symbols": "対象の商品の名前。新しい商品が入ったら、ここに加える",
#     "trades": "取引の一覧", "pairs": "(予測, 結果)の一覧", "config": "設定",
#     "ineligible_of": "適格性がない商品の名前と、除外の理由の文を返す関数。見直しの時にだけ呼ぶ"
#   },
#   "戻り値": {"review": "行った見直し。時期でなければNone"},
#   "エラー": {"LedgerWriteError": "保存できない(状態は変えない)"}
# }
def review_if_due(
    store: Store,
    state: AllocationState,
    as_of_ms: int,
    symbols: Iterable[str],
    trades: Sequence[Trade],
    pairs: Sequence[Pair],
    config: AllocationConfig,
    ineligible_of: Callable[[], Mapping[str, str]] | None = None,
) -> Review | None:
    if not is_due(state.latest, as_of_ms, config):
        return None
    names = sorted(set(symbols))
    scores = score_symbols(names, trades, pairs, as_of_ms, config)
    # 予算や価格が変われば適格性も変わるので、見直しのたびに判定し直す
    ineligible = ineligible_of() if ineligible_of is not None else None
    made = decide_review(
        as_of_ms, [scores[name] for name in names], state.latest, config, ineligible
    )
    save_review(store, made)
    state.reviews.append(made)
    return made


# {
#   "責務": {"known_symbols": "設定の種類の表の商品と、取引のある商品を合わせた一覧を返す"},
#   "引数": {"config": "設定", "trades": "取引の一覧", "extra": "加える名前"},
#   "戻り値": {"symbols": "名前の順の一覧"}
# }
def known_symbols(
    config: AllocationConfig, trades: Iterable[Trade], extra: Iterable[str] = ()
) -> list[str]:
    names = {name for listed in config.kinds.values() for name in listed}
    names |= {
        item.symbol
        for item in trades
        if item.account == config.account
        and (config.account_id is None or item.account_id == config.account_id)
    }
    return sorted(names | set(extra))
