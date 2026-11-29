# {
#   "責務": {"allocation.status": "今の順位と割合を、利用者が読める文の一覧にする"},
#   "補足": ["allocation コマンドと状態の画面が使います。保存した記録は変えません"]
# }
from fx_trader.allocation.config import AllocationConfig
from fx_trader.allocation.review import Entry
from fx_trader.allocation.state import AllocationState
from fx_trader.ledger.analytics import trading_date

_STATUS = {"ranked": "順位つき", "probation": "仮組み入れ", "excluded": "除外"}


# {
#   "責務": {"describe_entry": "商品1つの順位と割合を、1行の文にする"},
#   "引数": {"entry": "見直しの商品1つ分"},
#   "戻り値": {"line": "順位、名前、種類、扱い、割合、信頼度、取引の件数"}
# }
def describe_entry(entry: Entry) -> str:
    rank = "-" if entry.rank is None else str(entry.rank)
    return (
        f"{rank:>3} {entry.symbol} ({entry.kind}) {_STATUS[entry.status]}"
        f" 割合 {entry.share:.1%} 信頼度 {entry.trust:+.2f} 取引 {entry.count}件"
        + (f" {entry.reason}" if entry.reason else "")
    )


# {
#   "責務": {"describe": "最後の見直しの順位と割合を、1行ずつの文にする"},
#   "処理": [
#     "見直しがなければ、その旨を1行で返す",
#     "見直しの取引日と次の見直しの目安、割合の合計、順位の順の商品を並べる",
#     "読めずに飛ばした記録があれば、最後に知らせる"
#   ],
#   "引数": {"state": "見直しの状態", "config": "設定"},
#   "戻り値": {"lines": "文の一覧"}
# }
def describe(state: AllocationState, config: AllocationConfig) -> list[str]:
    latest = state.latest
    if latest is None:
        return ["見直しの記録がありません。allocation --review で作ります"]
    day = trading_date(latest.ts_ms).isoformat()
    total = sum(entry.share for entry in latest.entries)
    lines = [
        f"見直し: {day}の取引日(周期 {config.review_days}取引日) 割合の合計 {total:.1%}"
        "(残りは使いません)"
    ]
    lines.extend(describe_entry(entry) for entry in latest.entries)
    if state.skipped:
        lines.append(f"読めない見直しの記録を{state.skipped}件飛ばしました")
    return lines
