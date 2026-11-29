# {
#   "責務": {"allocation.wiring": "見直しの割合を、trading.risk.allocate の配分につなぐ"},
#   "補足": [
#     "allocate は、信頼度と割合を計算済みの値として受け取ります。計算はこのパッケージが行います",
#     "割合は、使える証拠金に対する割合です。基準予算に対する1商品40%とグループ60%の上限は、",
#     "allocate が掛けます",
#     "見直しにない商品(新しい商品)は、initial_share で配分します"
#   ]
# }
from collections.abc import Callable, Iterable, Mapping

from fx_trader.allocation.config import AllocationConfig
from fx_trader.allocation.state import AllocationState
from fx_trader.trading.risk import Allocation, AllocationCandidate, RiskConfig, allocate


# {
#   "責務": {"allocate_by_state": "今の見直しの割合で、取引できる商品に証拠金を割り当てる"},
#   "処理": [
#     "取引できる商品ごとに、今の割合を探す(見直しにない商品は initial_share)",
#     "割合を信頼度として並べ、割合つきで allocate を呼ぶ"
#   ],
#   "引数": {
#     "state": "見直しの状態", "config": "見直しの設定", "risk": "リスクの設定",
#     "symbols": "今、取引できる商品の名前", "usable": "使える証拠金(usable_margin)",
#     "used_by_symbol": "商品ごとの、使っている証拠金",
#     "used_by_group": "グループごとの、使っている証拠金",
#     "group_of": "商品の名前からグループへ。省略すると、商品ごとに単独のグループ"
#   },
#   "戻り値": {"allocations": "割合の大きい順の配分。合計は使える証拠金以下"}
# }
def allocate_by_state(
    state: AllocationState,
    config: AllocationConfig,
    risk: RiskConfig,
    symbols: Iterable[str],
    usable: float,
    used_by_symbol: Mapping[str, float] | None = None,
    used_by_group: Mapping[str, float] | None = None,
    group_of: Callable[[str], str] | None = None,
) -> list[Allocation]:
    known = state.shares()
    shares = {name: known.get(name, config.initial_share) for name in symbols}
    candidates = [
        AllocationCandidate(name, group_of(name) if group_of else name, share)
        for name, share in shares.items()
    ]
    return allocate(candidates, risk, usable, used_by_symbol, used_by_group, shares=shares)
