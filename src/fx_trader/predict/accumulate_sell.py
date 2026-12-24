"""時間で定額を積み立てて、上がった時に売る方式を、1銘柄の日足で模擬する部品。

確かめること（tests/test_accumulate_sell.py）:
# - 判断は日tの引けまでの値だけで行い、売りは翌日の寄りで約定する。
#   後の行を変えても前の約定は変わらない
- 現金は負にならず、買った額は積立ての額と売った代金の合計を超えない（1倍、借りない）
- 最小数量の整数倍だけ買う。届かない買付は建てず件数に数え、現金は次の回へ繰り越す
- 費用は片道の割合として、買う時の寄り、売る時の寄り、期末の評価に入れる

設計: docs/features/accumulate-sell.md。
読み込みと合否は scripts/research/accumulate_sell_run.py が行う。
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field

import numpy as np

_EPOCH = dt.date(1970, 1, 1)


# {
#   "責務": {"contribution_days": "積立ての日（週または月の最初の取引日）の位置を返す"},
#   "処理": ["日の番号を日付にし、週（ISO年と週番号）または月（年と月）が変わる最初の位置を集める"],
#   "引数": {"days": "日の番号の配列（昇順）", "freq": "weekly（週）または monthly（月）"},
#   "戻り値": {"idx": "積立ての日の位置（int64、昇順）"},
#   "エラー": ["freq が weekly・monthly 以外なら ValueError"]
# }
def contribution_days(days: np.ndarray, freq: str) -> np.ndarray:
    if freq not in ("weekly", "monthly"):
        raise ValueError(f"未知の頻度: {freq}")
    out: list[int] = []
    prev = None
    for i, d in enumerate(days):
        date = _EPOCH + dt.timedelta(days=int(d))
        key = date.isocalendar()[:2] if freq == "weekly" else (date.year, date.month)
        if key != prev:
            out.append(i)
            prev = key
    return np.asarray(out, dtype=np.int64)


# {
#   "責務": {"SymbolRun": "1銘柄の模擬の結果（日ごとの口座の値と損益、約定、件数）を持つ"},
#   "フィールド": {
#     "value": "日ごとの口座の値（現金＋保有の時価−片道費用）", "pnl":
#     "日ごとの損益（値の増え−その日の入金）",
#     "contrib": "日ごとの入金額", "invested": "入金の合計", "spent_total":
#     "買付の合計（費用込み）",
#     "proceeds_total": "売却の代金の合計（費用の後）", "realized":
#     "実現した損益（売却代金−売った分の買付額）",
#     "final_value": "期末の口座の値（引けで時価評価、片道費用の後）", "cash_min": "現金の最小値",
#     "buys": "建てた回数", "buy_failed": "買えなかった積立ての回数", "sells": "全部売った回数",
#     "starved": "日ごとに、現金が1最小数量の買付額に届かないか（初回の入金の後だけ）",
#     "fills": "約定の一覧 (位置, 種類 buy/sell, 数量, 価格, 売買後の現金)",
#     "sell_day_skips": "売った日と積立ての日が重なり、入金だけして買わなかった回の数"
#   }
# }
@dataclass
class SymbolRun:
    value: np.ndarray
    pnl: np.ndarray
    contrib: np.ndarray
    invested: float
    spent_total: float
    proceeds_total: float
    realized: float
    final_value: float
    cash_min: float
    buys: int
    buy_failed: int
    sells: int
    starved: np.ndarray
    fills: list[tuple] = field(default_factory=list)
    sell_day_skips: int = 0


# {
#   "責務": {"simulate_symbol":
#     "1銘柄を、積立ての日と売りの規則で日足に沿って模擬し、日ごとの口座の値と損益を返す"},
#   "処理": [
#     "各日の順に、前日の引けで決まった売りを寄りで約定する（全部）",
#     "積立ての日なら入金し、寄りの買付額で買えるだけ（最小数量の整数倍）買う。
#     買えなければ件数に数え、現金を残す",
#     "引けで口座の値（現金＋保有×引け×(1−費用)）と日の損益を記録する",
#     "保有があり売りの規則があれば、平均取得価格に対する引けの純損益（費用込み）を見て、
#     目標か損切りに達したら翌日の売りを決める"
#   ],
#   "引数": {
#     "days": "日の番号（昇順）", "opens": "寄値（円）", "closes": "終値（円）",
#     "slot": "1銘柄の枠（円、記録用）", "cost": "片道の費用（割合）", "unit":
#     "最小数量（＝買付の刻み）。スカラーか日ごとの配列（分割の前は比の分だけ多い）",
#     "contrib_idx": "積立ての日の位置", "amount": "1回の入金額（円）",
#     "target": "利益の目標（割合、無しは None）", "stop": "損切りの水準（割合、無しは None）"
#   },
#   "戻り値": {"run": "SymbolRun"},
#   "エラー": ["配列の長さが揃わない時は ValueError"]
# }
def simulate_symbol(
    days: np.ndarray,
    opens: np.ndarray,
    closes: np.ndarray,
    *,
    slot: float,
    cost: float,
    unit: float | np.ndarray,
    contrib_idx: np.ndarray,
    amount: float,
    target: float | None = None,
    stop: float | None = None,
) -> SymbolRun:
    n = len(days)
    if not (len(opens) == n and len(closes) == n):
        raise ValueError("日・寄値・終値の長さが揃っていません")
    # 日ごとの最小数量（調整後の株数）。スカラーなら全日同じ。買付の刻みにだけ使う
    units = np.broadcast_to(np.asarray(unit, dtype=float), (n,))
    if not np.all(np.isfinite(units)) or np.any(units <= 0):
        raise ValueError("最小数量は正の有限な値にしてください")
    contrib = np.zeros(n)
    contrib[np.asarray(contrib_idx, dtype=np.int64)] += amount
    is_contrib = contrib > 0
    value = np.zeros(n)
    pnl = np.zeros(n)
    starved = np.zeros(n, dtype=bool)
    fills: list[tuple] = []
    cash = 0.0
    q = 0.0  # 保有の株数（調整後の株数。分割の前後で単位が変わっても、保有の株数は変えない）
    spent = 0.0  # 保有分の買付額（費用込み）
    invested = 0.0
    spent_total = 0.0
    proceeds_total = 0.0
    realized = 0.0
    cash_min = 0.0
    buys = buy_failed = sells = 0
    pending_sell = False
    prev_value = 0.0
    sell_day_skips = 0
    for i in range(n):
        # 前日の引けで決まった売りを、寄りで全部売る
        sold_today = False
        if pending_sell and q > 0:
            qty = q
            proceeds = qty * opens[i] * (1.0 - cost)
            cash += proceeds
            proceeds_total += proceeds
            realized += proceeds - spent
            fills.append((i, "sell", qty, float(opens[i]), cash))
            q = 0.0
            spent = 0.0
            sells += 1
            sold_today = True
        pending_sell = False
        # 積立ての日は入金する。売った日は買わず、次の積立ての回まで現金に残す（事前登録の規則）
        if is_contrib[i]:
            cash += contrib[i]
            invested += contrib[i]
        if is_contrib[i] and sold_today:
            sell_day_skips += 1
        # 売っていない積立ての日は、寄りの買付額で買えるだけ買う
        if is_contrib[i] and not sold_today:
            buy_price = opens[i] * (1.0 + cost)
            u = float(units[i])
            m = int(np.floor(cash / (buy_price * u) + 1e-12))
            if m >= 1:
                spend = m * u * buy_price
                cash -= spend
                q += m * u
                spent += spend
                spent_total += spend
                buys += 1
                fills.append((i, "buy", m * u, float(opens[i]), cash))
            else:
                buy_failed += 1
        cash_min = min(cash_min, cash)
        # 引けの口座の値と、その日の損益（値の増え−入金）
        value[i] = cash + q * closes[i] * (1.0 - cost)
        pnl[i] = value[i] - prev_value - contrib[i]
        prev_value = value[i]
        starved[i] = invested > 0 and cash < float(units[i]) * closes[i] * (1.0 + cost)
        # 売りの規則: 平均取得価格に対する引けの純損益（費用込み）
        if q > 0 and (target is not None or stop is not None):
            avg = spent / q
            net = closes[i] * (1.0 - cost) / avg - 1.0
            if (target is not None and net >= target) or (stop is not None and net <= stop):
                pending_sell = True
    final_value = float(value[-1]) if n else 0.0
    return SymbolRun(
        value=value,
        pnl=pnl,
        contrib=contrib,
        invested=float(invested),
        spent_total=float(spent_total),
        proceeds_total=float(proceeds_total),
        realized=float(realized),
        final_value=final_value,
        cash_min=float(cash_min),
        buys=buys,
        buy_failed=buy_failed,
        sells=sells,
        starved=starved,
        fills=fills,
        sell_day_skips=sell_day_skips,
    )


# {
#   "責務": {"max_drawdown_jpy": "累計の損益の山からの最大の下げ（円、負の値）を返す"},
#   "処理": ["始点0を含む累計の列を作り、各時点で過去の最大値からの差の最小を取る"],
#   "引数": {"pnl": "日ごとの損益（円）"},
#   "戻り値": {"dd": "最大の下落（円、0以下）"}
# }
def max_drawdown_jpy(pnl: np.ndarray) -> float:
    cum = np.concatenate([[0.0], np.cumsum(np.asarray(pnl, dtype=float))])
    peak = np.maximum.accumulate(cum)
    return float((cum - peak).min())


# {
#   "責務": {"total_on_axis": "銘柄ごとの日の損益を、市場の日の軸（和集合）に足し合わせる"},
#   "処理": ["銘柄の日の位置を和集合の軸の位置へ対応させ、同じ日の損益を足す"],
#   "引数": {"axis": "市場の日の和集合（昇順）", "runs": "銘柄の日の番号と SymbolRun の組の列"},
#   "戻り値": {"pnl": "市場の日ごとの損益（円）"}
# }
def total_on_axis(axis: np.ndarray, runs: list[tuple[np.ndarray, SymbolRun]]) -> np.ndarray:
    out = np.zeros(len(axis))
    for days, run in runs:
        pos = np.searchsorted(axis, days)
        out[pos] += run.pnl
    return out


# {
#   "責務": {"lower_bound_block":
#     "日の損益の差の平均の下限（片側、Bonferroni後の水準）を、
#     日ごとの20日ブロックの再標本で求める"},
#   "処理": [
#   "処理": ["日の位置を block_days ごとの区間に分け、
#     fx_trader.predict.trend_trade.block_interval で区間を出す",
#     "片側の水準 alpha_adj は両側の alpha=2×alpha_adj の下側の分位"],
#     "片側の水準 alpha_adj は両側の alpha=2×alpha_adj の下側の分位"],
#   "引数": {"diff": "日ごとの差（円）", "block_days": "ブロックの長さ（日）", "n":
#     "再標本の回数", "seed": "乱数の種",
#     "alpha_adj": "Bonferroni後の片側の水準"},
#   "戻り値": {"res": "平均（mean）と下限（lower）の辞書"}
# }
def lower_bound_block(
    diff: np.ndarray, block_days: int, n: int, seed: int, alpha_adj: float
) -> dict:
    from fx_trader.predict.trend_trade import block_interval

    block = np.arange(len(diff)) // block_days
    return block_interval(np.asarray(diff, dtype=float), block, n, seed, 2.0 * alpha_adj)


# {
#   "責務": {"asof_value": "各日に、その日以前で最後の系列の値を当てる（前の値が無い日は NaN）"},
#   "処理": ["系列の日の番号で二分探索し、求める日以前で最後の値を取る"],
#   "引数": {"src_days": "系列の日の番号（昇順）", "src_values": "系列の値",
#     "days": "求める日の番号の配列"},
#   "戻り値": {"out": "各日の値（前の値が無い日は NaN）"}
# }
def asof_value(src_days: np.ndarray, src_values: np.ndarray, days: np.ndarray) -> np.ndarray:
    idx = np.searchsorted(src_days, days, side="right") - 1
    out = np.full(len(days), np.nan)
    ok = idx >= 0
    out[ok] = src_values[idx[ok]]
    return out


# {
#   "責務": {"convert_to_jpy":
#     "ドル建ての日足を円に直す。寄値は前日までに分かる為替、終値は当日の為替で換算する"},
#   "処理": [
#     "寄値用の為替は、日の番号−1以前で最後の値（寄りの前に確定している値）",
#     "終値用の為替は、当日以前で最後の値（NY昼の値。終値の後に確定する）",
#     "どちらかが無い日は落とし、残った日だけを返す"
#   ],
#   "引数": {
#     "days": "日の番号（昇順）", "opens": "寄値（ドル）", "closes": "終値（ドル）",
#     "fx_days": "為替の日の番号（昇順）", "fx_values": "為替の値（円/ドル）"
#   },
#   "戻り値": {"days": "換算できた日", "opens": "寄値（円）", "closes": "終値（円）"},
#   "補足": ["為替が1つも無い時は、3つとも空の配列を返す（呼び出し側が理由付きで除外する）"]
# }
def convert_to_jpy(
    days: np.ndarray,
    opens: np.ndarray,
    closes: np.ndarray,
    fx_days: np.ndarray,
    fx_values: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    days = np.asarray(days, dtype=np.int64)
    fx_open = asof_value(fx_days, fx_values, days - 1)
    fx_close = asof_value(fx_days, fx_values, days)
    ok = np.isfinite(fx_open) & np.isfinite(fx_close)
    return (
        days[ok],
        np.asarray(opens, dtype=float)[ok] * fx_open[ok],
        np.asarray(closes, dtype=float)[ok] * fx_close[ok],
    )


# {
#   "責務": {"variant_label": "売る版の名前を、頻度・目標・損切りの設定の値から作る"},
#   "処理": ["頻度、目標（％を整数にする）、損切り（0 または None は損切りなし）から名前を組む"],
#   "引数": {"freq": "weekly または monthly", "target": "利益の目標（割合）",
#     "stop": "損切りの水準（割合、無しは None）"},
#   "戻り値": {"name": "版の名前"}
# }
def variant_label(freq: str, target: float, stop: float | None) -> str:
    stop_text = "損切りなし" if stop is None else f"損切り{round(stop * 100)}%"
    return f"積立て・{freq}・目標{round(target * 100)}%・{stop_text}"


# {
#   "責務": {"day_index_with_shift": "時刻を、設定の時差（日の境）をずらして日の番号にする"},
#   "処理": ["(時刻＋時差)を1日の長さで割った商を日の番号にする"],
#   "引数": {"t_ms": "時刻（エポックのミリ秒）", "shift_ms": "日の境をずらす量（ミリ秒）"},
#   "戻り値": {"n": "日の番号（整数）"}
# }
def day_index_with_shift(t_ms: int, shift_ms: int) -> int:
    return (int(t_ms) + int(shift_ms)) // 86_400_000
