# {
#   "責務": {"allocation.scoring": "商品ごとの信頼度を、確定した記録だけから計算する"},
#   "補足": [
#     "見直しの時刻より後に確定した記録(取引の決済、予測の結果の確定)は使いません",
#     "窓の外の古い記録は使わず、窓の中は新しい記録ほど重くします(半減期)",
#     "成績は-1から1の間で、件数が少ないほど0に近づけます"
#   ]
# }
import statistics
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from fx_trader.allocation.config import AllocationConfig
from fx_trader.ledger.records import Outcome, Prediction, Trade

_DAY_MS = 86_400_000

type Pair = tuple[Prediction, Outcome]


# {
#   "責務": {"Score": "商品1つの成績を保持する"},
#   "フィールド": {
#     "symbol": "商品の名前", "count": "窓の中の取引の件数(順位をつけるかの判定に使う)",
#     "weight": "取引の重みの合計", "pnl_edge": "損益の成績(-1から1)",
#     "accuracy_edge": "正解率の成績(-1から1)", "trust": "信頼度(-1から1)"
#   }
# }
@dataclass(frozen=True)
class Score:
    symbol: str
    count: int
    weight: float
    pnl_edge: float
    accuracy_edge: float
    trust: float


# {
#   "責務": {"_decay": "記録の古さに応じた重みを返す"},
#   "引数": {"age_ms": "見直しの時刻からの経過(ミリ秒)", "config": "設定"},
#   "戻り値": {"weight": "0.5の(経過日数÷半減期)乗"}
# }
def _decay(age_ms: int, config: AllocationConfig) -> float:
    return 0.5 ** (age_ms / _DAY_MS / config.half_life_days)


# {
#   "責務": {"score_symbols": "商品ごとに、見直しの時刻までの確定した記録から成績を求める"},
#   "処理": [
#     "取引は設定の口座(と、指定があれば口座の識別子)のもので、",
#     "決済の時刻が(時刻-窓)より後で、見直しの時刻以前のみ使う",
#     "予測は、結果が確定した時刻が同じ範囲にあり、方向を出して値が動いたものだけ使う",
#     "損益の成績 = 重み付きの損益の合計 ÷ (重み付きの損益の絶対値の合計 + 仮想の件数×1件の損益の絶対値の中央値)",
#     "正解率の成績 = 重み付きの(当たり-外れ) ÷ (重みの合計 + prior_count)",
#     "信頼度は、2つの成績を重みで平均した値"
#   ],
#   "引数": {
#     "symbols": "対象の商品の名前", "trades": "取引の一覧(口座が混ざってよい)",
#     "pairs": "(予測, 結果)の一覧", "as_of_ms": "見直しの時刻", "config": "設定"
#   },
#   "戻り値": {"scores": "商品の名前から Score への辞書。記録がなければ全部0"},
#   "補足": ["時刻は、取引が決済の時刻、予測が結果の確定の時刻です。予測の時刻ではありません"]
# }
def score_symbols(
    symbols: Iterable[str],
    trades: Sequence[Trade],
    pairs: Sequence[Pair],
    as_of_ms: int,
    config: AllocationConfig,
) -> dict[str, Score]:
    names = set(symbols)
    start = as_of_ms - config.lookback_days * _DAY_MS
    pnl_sum = dict.fromkeys(names, 0.0)
    abs_sum = dict.fromkeys(names, 0.0)
    weight_sum = dict.fromkeys(names, 0.0)
    counts = dict.fromkeys(names, 0)
    sizes: dict[str, list[float]] = {name: [] for name in names}
    for item in trades:
        if item.symbol not in names or item.account != config.account:
            continue
        if config.account_id is not None and item.account_id != config.account_id:
            continue
        if not start < item.exit_ms <= as_of_ms:
            continue
        weight = _decay(as_of_ms - item.exit_ms, config)
        pnl_sum[item.symbol] += weight * item.pnl
        abs_sum[item.symbol] += weight * abs(item.pnl)
        weight_sum[item.symbol] += weight
        counts[item.symbol] += 1
        sizes[item.symbol].append(abs(item.pnl))
    hit_sum = dict.fromkeys(names, 0.0)
    hit_weight = dict.fromkeys(names, 0.0)
    for made, result in pairs:
        if made.symbol not in names or made.direction == 0 or result.direction == 0:
            continue
        if config.account_id is not None and made.account_id != config.account_id:
            continue
        if not start < result.resolved_ms <= as_of_ms:
            continue
        weight = _decay(as_of_ms - result.resolved_ms, config)
        hit_sum[made.symbol] += weight * (1.0 if made.direction == result.direction else -1.0)
        hit_weight[made.symbol] += weight
    total = config.pnl_weight + config.accuracy_weight
    scores = {}
    for name in sorted(names):
        # 事前値は、窓の中の1件の損益の絶対値の中央値(0なら設定値)。数十円の取引でも成績が0に張り付かない
        unit = config.prior_pnl_yen
        if config.prior_scale == "median" and sizes[name]:
            unit = statistics.median(sizes[name]) or config.prior_pnl_yen
        pnl_base = abs_sum[name] + config.prior_count * unit
        hit_base = hit_weight[name] + config.prior_count
        pnl_edge = pnl_sum[name] / pnl_base if pnl_base > 0 else 0.0
        accuracy_edge = hit_sum[name] / hit_base if hit_base > 0 else 0.0
        trust = (config.pnl_weight * pnl_edge + config.accuracy_weight * accuracy_edge) / total
        scores[name] = Score(name, counts[name], weight_sum[name], pnl_edge, accuracy_edge, trust)
    return scores
