# {
#   "責務": {"allocation.budget": "取引ごとの建玉を、日のリスク予算と容量と最小の数量で決める"},
#   "補足": [
#     "建玉は、容量の最適点・日の予算÷見込みの同時件数・証拠金の空き・ストレス損失の余りの最小です",
#     "判断には、建てる時刻までに分かる値だけを使います。実現の値幅は、決済の時刻の後にだけ使います",
#     "日の止めは、停止ルールのG1(modes.rules.global_live)に結びます。設計: docs/features/risk-budget-allocator.md"
#   ]
# }
import heapq
import math
from dataclasses import dataclass, replace

import numpy as np

from fx_trader.modes.config import ModesConfig
from fx_trader.modes.rules import day_of, global_live

REASONS = ("日の止め", "値幅が費用以下", "証拠金", "日の予算", "最小の数量")


# {
#   "責務": "配分器へ渡す取引の列",
#   "フィールド": {
#     "ts": "建てる時刻(ms、昇順)", "exit": "決済の時刻(ms)",
#     "edge_gross_bp": "カードが見込む費用の前の値幅(縮めた後)",
#     "cost_bp": "取引×建玉の格子の往復の費用", "gross_bp": "実現の費用の前の値幅",
#     "adverse": "保有時間あたりの不利な動きの分位(割合)",
#     "expected_concurrency": "見込みの同時件数", "price": "建てる前の価格(円)。無ければNaN",
#     "min_unit": "最小の数量(刻みも同じ)"
#   }
# }
@dataclass
class Trades:
    ts: np.ndarray
    exit: np.ndarray
    edge_gross_bp: np.ndarray
    cost_bp: np.ndarray
    gross_bp: np.ndarray
    adverse: np.ndarray
    expected_concurrency: np.ndarray
    price: np.ndarray
    min_unit: np.ndarray


# {
#   "責務": "配分の上限",
#   "フィールド": {
#     "capital_jpy": "元手", "leverage": "証拠金の倍率の上限",
#     "day_budget_jpy": "日のリスク予算(円)", "grid_jpy": "建玉の格子(円、昇順)"
#   }
# }
@dataclass(frozen=True)
class Limits:
    capital_jpy: float
    leverage: float
    day_budget_jpy: float
    grid_jpy: np.ndarray


# {
#   "責務": "配分の結果",
#   "フィールド": {
#     "notional": "取引ごとの建玉(円)。0は見送り", "pnl": "取引ごとの損益(円)",
#     "reasons": "見送りの理由ごとの件数"
#   }
# }
@dataclass
class Result:
    notional: np.ndarray
    pnl: np.ndarray
    reasons: dict


# {
#   "責務": {"floor_quantity": "建玉を数量の刻みへ切り下げる。最小の数量に届かなければ0"},
#   "引数": {"notional": "建玉(円)", "price": "価格(円)", "min_unit": "最小の数量"},
#   "戻り値": ["切り下げた建玉(円)。値が有限の正でなければ0"]
# }
def floor_quantity(notional: float, price: float, min_unit: float) -> float:
    if not all(math.isfinite(x) and x > 0 for x in (notional, price, min_unit)):
        return 0.0
    # 浮動小数の誤差でちょうど1刻みが落ちないように、わずかに足してから切り下げる
    steps = math.floor(notional / (price * min_unit) + 1e-9)
    return steps * min_unit * price


# {
#   "責務": {"open_notional": "各取引を建てた直後の、開いている建玉の合計を返す"},
#   "処理": ["建てる時刻までに決済した取引は外す"],
#   "引数": {"t": "取引の列(建てる時刻の昇順)", "notional": "取引ごとの建玉(円)"},
#   "戻り値": ["取引ごとの、開いている建玉の合計(円)"]
# }
def open_notional(t: Trades, notional: np.ndarray) -> np.ndarray:
    order = np.argsort(t.exit, kind="stable")
    released = np.concatenate([[0.0], np.cumsum(notional[order])])
    return np.cumsum(notional) - released[np.searchsorted(t.exit[order], t.ts, side="right")]


# {
#   "責務": {"capacity_notional": "建玉×(値幅-費用)が最大の格子の建玉を返す"},
#   "引数": {"grid": "建玉の格子", "edge_gross_bp": "費用の前の値幅", "cost_bp": "格子ごとの費用"},
#   "戻り値": ["建玉(円)", "その時の期待の円。正の格子がなければ(0, 0)"]
# }
def capacity_notional(grid: np.ndarray, edge_gross_bp: float, cost_bp: np.ndarray):
    value = grid * (edge_gross_bp - cost_bp) / 1e4
    best = int(np.argmax(value))
    if not value[best] > 0:
        return 0.0, 0.0
    return float(grid[best]), float(value[best])


# {
#   "責務": {"_cost_at": "1取引の費用を、建玉の対数で格子から補間する"},
#   "引数": {"grid": "建玉の格子", "row": "格子ごとの費用", "notional": "建玉"},
#   "戻り値": ["費用bp。格子の外は端の値"]
# }
def _cost_at(grid: np.ndarray, row: np.ndarray, notional: float) -> float:
    return float(np.interp(math.log(notional), np.log(grid), row))


# {
#   "責務": {"run": "取引を時刻順に見て、リスク予算の中で建玉を決める"},
#   "処理": [
#     "建てる時刻までに決済した建玉を外し、その損益を決済の取引日に足す",
#     "その取引日の確定損益がG1に当たれば建てない",
#     "不利な動きが非有限か0以下の取引は、日の予算の理由で見送る(上限を計れないため)",
#     "容量の最適点・予算÷同時件数・証拠金の空き・ストレス損失の余りの最小を取る",
#     "数量の刻みへ切り下げ、最小の数量に届かなければ見送る"
#   ],
#   "引数": {"t": "取引の列", "limits": "上限"},
#   "戻り値": ["配分の結果"],
#   "エラー": ["時刻が昇順でない時(ValueError)"]
# }
def run(t: Trades, limits: Limits) -> Result:
    n = len(t.ts)
    if np.any(np.diff(t.ts) < 0):
        raise ValueError("取引は建てる時刻の昇順にします")
    stop = replace(
        ModesConfig(),
        budget_yen=limits.capital_jpy,
        g1_loss_yen=limits.day_budget_jpy,
        g2_loss_share=limits.day_budget_jpy / limits.capital_jpy,
    )
    notional, pnl = np.zeros(n), np.zeros(n)
    reasons = dict.fromkeys(REASONS, 0)
    opened: list[tuple[int, int]] = []
    open_n = open_stress = 0.0
    realized: dict[int, float] = {}
    for i in range(n):
        now = int(t.ts[i])
        while opened and opened[0][0] <= now:
            end, j = heapq.heappop(opened)
            open_n -= notional[j]
            open_stress -= notional[j] * t.adverse[j]
            key = day_of(end)
            realized[key] = realized.get(key, 0.0) + pnl[j]
        if not opened:
            # 引き算の誤差が残らないように、全部決済した時は0に戻す
            open_n = open_stress = 0.0
        today = realized.get(day_of(now), 0.0)
        if {"G1", "G2"} & set(global_live(stop, today)):
            reasons["日の止め"] += 1
            continue
        best, _ = capacity_notional(limits.grid_jpy, t.edge_gross_bp[i], t.cost_bp[i])
        if best == 0:
            reasons["値幅が費用以下"] += 1
            continue
        free = limits.capital_jpy * limits.leverage - open_n
        if free <= 0:
            reasons["証拠金"] += 1
            continue
        # 不利な動きが非有限か0以下だと、予算の上限を計れない。min()はNaNを無視して上限を外すので、建てない
        if not (math.isfinite(t.adverse[i]) and t.adverse[i] > 0):
            reasons["日の予算"] += 1
            continue
        room = limits.day_budget_jpy - max(0.0, -today) - open_stress
        if room <= 1e-9:
            reasons["日の予算"] += 1
            continue
        share = limits.day_budget_jpy / (max(1.0, t.expected_concurrency[i]) * t.adverse[i])
        size = min(best, share, free, room / t.adverse[i])
        size = floor_quantity(size, t.price[i], t.min_unit[i])
        # 切り下げた建玉でも、費用の後の期待が正であることを確かめる
        if size == 0 or t.edge_gross_bp[i] <= _cost_at(limits.grid_jpy, t.cost_bp[i], size):
            reasons["最小の数量"] += 1
            continue
        notional[i] = size
        pnl[i] = size * (t.gross_bp[i] - _cost_at(limits.grid_jpy, t.cost_bp[i], size)) / 1e4
        open_n += size
        open_stress += size * t.adverse[i]
        heapq.heappush(opened, (int(t.exit[i]), i))
    return Result(notional, pnl, reasons)


# {
#   "責務": {"fixed": "全取引を同じ建玉で建てる比較の相手"},
#   "引数": {
#     "t": "取引の列", "notional": "1件の建玉(円)", "limits": "費用の格子を持つ上限",
#     "min_quantity": "最小の数量を守り、届かない取引と価格のない取引を見送るか"
#   },
#   "戻り値": ["配分の結果"]
# }
def fixed(t: Trades, notional: float, limits: Limits, min_quantity: bool) -> Result:
    n = len(t.ts)
    sizes, pnl = np.zeros(n), np.zeros(n)
    reasons = dict.fromkeys(REASONS, 0)
    for i in range(n):
        size = floor_quantity(notional, t.price[i], t.min_unit[i]) if min_quantity else notional
        if size == 0:
            reasons["最小の数量"] += 1
            continue
        sizes[i] = size
        pnl[i] = size * (t.gross_bp[i] - _cost_at(limits.grid_jpy, t.cost_bp[i], size)) / 1e4
    return Result(sizes, pnl, reasons)


# {
#   "責務": {"reprice": "決めた建玉を変えずに、別の費用で損益を出し直す(辛い版)"},
#   "引数": {"t": "取引の列", "notional": "取引ごとの建玉", "grid": "建玉の格子", "cost_bp": "取引×格子の費用"},
#   "戻り値": ["取引ごとの損益(円)"]
# }
def reprice(t: Trades, notional: np.ndarray, grid: np.ndarray, cost_bp: np.ndarray) -> np.ndarray:
    out = np.zeros(len(notional))
    for i in np.flatnonzero(notional > 0):
        out[i] = notional[i] * (t.gross_bp[i] - _cost_at(grid, cost_bp[i], notional[i])) / 1e4
    return out


# {
#   "責務": {"past_adverse": "各行について、それより前の行だけから不利な動きの分位を出す"},
#   "引数": {
#     "values": "時刻順の損益の割合", "quantile": "不利な側の分位(0.99なら下位1%)",
#     "min_rows": "必要な前の行数", "floor": "下限の割合"
#   },
#   "戻り値": ["不利な動きの割合(正)。行が足りない所はNaN"]
# }
def past_adverse(values: np.ndarray, quantile: float, min_rows: int, floor: float) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    out = np.full(len(values), np.nan)
    # 前の行が1つもない行は分位を求められないので、min_rows が0でも最初の行はNaNのままにする
    for i in range(max(min_rows, 1), len(values)):
        out[i] = max(floor, -float(np.quantile(values[:i], 1 - quantile)))
    return out


# {
#   "責務": {"verdict": "結果を見る前に固定した合否を返す"},
#   "処理": [
#     "件数か建玉の合計が足りなければ、取引しないだけの合格を避けて判定不能",
#     "年の円が比較の相手以上、最悪日が下限以上、半分を割る確率が上限以下なら合格"
#   ],
#   "引数": {
#     "result": "年の円・最悪日の円・半分を割る確率の辞書", "baseline_year_jpy": "比較の相手の年の円",
#     "trades": "建てた件数", "turnover": "建玉の合計の、比較の相手に対する割合", "rules": "固定した合否の値"
#   },
#   "戻り値": ["合格、不合格、判定不能のどれか"]
# }
def verdict(
    result: dict, baseline_year_jpy: float, trades: int, turnover: float, rules: dict
) -> str:
    if trades < rules["min_trades_second_half"] or turnover < rules["min_turnover_share"]:
        return "判定不能"
    passed = (
        result["年の円"] >= baseline_year_jpy
        and result["最悪日の円"] >= rules["worst_day_floor_jpy"]
        and result["半分を割る確率"] <= rules["max_half_probability"]
    )
    return "合格" if passed else "不合格"
