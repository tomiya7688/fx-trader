# {
#   "責務": {"allocation.review": "成績から、順位と割合を決める。見直しの周期の判定もする"},
#   "補足": [
#     "割合は、使える証拠金に対する割合です。合計は1以下で、余った分は使いません",
#     "順位の重みは、risk.allocate と同じ(順位の数から1まで1つずつ減らす)です",
#     "最初の見直しは、前の割合がないので平滑化しません",
#     "成績が負の商品は、平滑化せずにすぐ0にします(損失を続けさせないため)"
#   ]
# }
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from fx_trader.allocation.config import AllocationConfig, kind_of
from fx_trader.allocation.scoring import Score
from fx_trader.predict.sessions import trading_day

STATUSES = ("ranked", "probation", "excluded")
_TOLERANCE = 1e-12


# {
#   "責務": {"Entry": "見直しの結果の、商品1つ分を保持する"},
#   "フィールド": {
#     "symbol": "商品の名前", "kind": "種類",
#     "status": "rankedは順位つき、probationは仮組み入れ、excludedは除外",
#     "rank": "順位(1が最上位)。割合が0の商品はNone", "trust": "信頼度",
#     "count": "窓の中の取引の件数",
#     "target": "平滑化の前の目標の割合", "share": "割り当てる割合(平滑化と上限の後)"
#   }
# }
@dataclass(frozen=True)
class Entry:
    symbol: str
    kind: str
    status: str
    rank: int | None
    trust: float
    count: int
    target: float
    share: float
    reason: str = ""


# {
#   "責務": {"Review": "見直し1回の結果を保持する"},
#   "フィールド": {
#     "ts_ms": "見直しの時刻", "day": "見直しの取引日の番号",
#     "entries": "商品ごとの結果。順位の順、順位のない商品は名前の順で後ろ"
#   }
# }
@dataclass(frozen=True)
class Review:
    ts_ms: int
    day: int
    entries: tuple[Entry, ...]


# {
#   "責務": {"is_due": "見直しの時期かを返す"},
#   "処理": ["前の見直しがなければ真", "前の見直しの取引日から、周期の取引日がたっていれば真"],
#   "引数": {"previous": "前の見直し。なければNone", "as_of_ms": "今の時刻", "config": "設定"},
#   "戻り値": {"due": "見直す時期ならTrue"}
# }
def is_due(previous: Review | None, as_of_ms: int, config: AllocationConfig) -> bool:
    if previous is None:
        return True
    return int(trading_day(as_of_ms)) - previous.day >= config.review_days


# {
#   "責務": {"decide_review": "成績から、順位と割合を決める"},
#   "処理": [
#     "件数が足りない商品を仮組み入れ、信頼度が下限未満の商品を除外、他を順位つきにする",
#     "仮組み入れの目標は、1商品の割合(合計の上限まで)。残りを順位の重みで、順位つきの商品に分ける",
#     "前の割合から目標へ、smoothing の割合だけ近づける。前にない商品は initial_share から始める",
#     "合計が1を超えたら比例して下げ、1商品の上限、種類ごとの上限で切る(切った分は他へ回さない)",
#     "割合の大きい順(同じなら信頼度、名前の順)に、順位をつける"
#   ],
#   "引数": {
#     "ts_ms": "見直しの時刻", "scores": "商品ごとの成績", "previous": "前の見直し。なければNone",
#     "config": "設定"
#   },
#   "戻り値": {"review": "見直しの結果"}
# }
def decide_review(
    ts_ms: int,
    scores: Sequence[Score],
    previous: Review | None,
    config: AllocationConfig,
    ineligible: Mapping[str, str] | None = None,
) -> Review:
    ineligible = ineligible or {}
    status = {item.symbol: _status(item, config) for item in scores}
    # 取引の適格性がない商品は、成績に関わらず除外する(統計と記録は続ける)
    status |= {name: "excluded" for name in ineligible if name in status}
    probation = [item.symbol for item in scores if status[item.symbol] == "probation"]
    ranked = sorted(
        (item for item in scores if status[item.symbol] == "ranked"),
        key=lambda item: (-item.trust, item.symbol),
    )
    each = config.probation_share
    if probation and each * len(probation) > config.probation_total:
        each = config.probation_total / len(probation)
    pool = 1.0 - each * len(probation)
    target = dict.fromkeys(status, 0.0)
    for name in probation:
        target[name] = each
    total = len(ranked) * (len(ranked) + 1) / 2
    for number, item in enumerate(ranked):
        target[item.symbol] = pool * (len(ranked) - number) / total
    before = {} if previous is None else {e.symbol: e.share for e in previous.entries}
    share = {}
    for name in status:
        if status[name] == "excluded":
            share[name] = 0.0
        elif previous is None:
            share[name] = target[name]
        else:
            start = before.get(name, config.initial_share)
            share[name] = start + config.smoothing * (target[name] - start)
    _cut(share, config, {item.symbol: kind_of(item.symbol, config) for item in scores})
    by_symbol = {item.symbol: item for item in scores}
    order = sorted(
        (name for name in share if share[name] > _TOLERANCE),
        key=lambda name: (-share[name], -by_symbol[name].trust, name),
    )
    rank = {name: number + 1 for number, name in enumerate(order)}
    entries = [
        Entry(
            name,
            kind_of(name, config),
            status[name],
            rank.get(name),
            by_symbol[name].trust,
            by_symbol[name].count,
            target[name],
            share[name] if name in rank else 0.0,
            ineligible.get(name, ""),
        )
        for name in share
    ]
    entries.sort(key=lambda e: (e.rank is None, e.rank or 0, e.symbol))
    return Review(ts_ms, int(trading_day(ts_ms)), tuple(entries))


# {
#   "責務": {"_status": "商品の扱い(順位つき、仮組み入れ、除外)を決める"},
#   "処理": ["窓の中の取引が min_count 未満なら仮組み入れ", "信頼度が exclude_below 未満なら除外"],
#   "引数": {"score": "成績", "config": "設定"},
#   "戻り値": {"status": "STATUSESのどれか"}
# }
def _status(score: Score, config: AllocationConfig) -> str:
    if score.count < config.min_count:
        return "probation"
    return "excluded" if score.trust < config.exclude_below else "ranked"


# {
#   "責務": {"_cut": "割合の合計と、1商品、種類ごとの上限で、割合を切る(辞書を直接変える)"},
#   "処理": [
#     "合計が1を超えたら、全部を比例して下げる",
#     "1商品の上限を超える分を切る",
#     "種類ごとの合計が上限を超えたら、その種類の商品を比例して下げる(順位の順は変わらない)"
#   ],
#   "引数": {"share": "商品ごとの割合", "config": "設定", "kinds": "商品ごとの種類"},
#   "戻り値": []
# }
def _cut(share: dict[str, float], config: AllocationConfig, kinds: dict[str, str]) -> None:
    total = sum(share.values())
    if total > 1.0:
        for name in share:
            share[name] /= total
    for name in share:
        share[name] = min(share[name], config.symbol_share)
    for kind in set(kinds.values()):
        names = [name for name in share if kinds[name] == kind]
        used = sum(share[name] for name in names)
        cap = config.kind_cap(kind)
        if used > cap:
            for name in names:
                share[name] *= cap / used
