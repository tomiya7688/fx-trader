"""bpの成績を、元手の円と最小の注文数量で見直します。"""

import datetime as dt

import numpy as np


# {
#   "責務": {"yen_summary": "日の損益(bp)を、元手と倍率の円の損益にする"},
#   "処理": [
#     "建玉は元手×倍率で、毎回同じにする(複利にしない)",
#     "年ごとの合計、全期間の合計、最悪の日、最大の落ち込みを円で出す"
#   ],
#   "引数": {
#     "days": "日の番号の列", "net_bp": "その日の建玉に対する損益(bp)", "capital_jpy": "元手(円)",
#     "multiple": "建玉÷元手", "limit": "倍率の上限"
#   },
#   "戻り値": {"found": "円の成績の辞書"},
#   "エラー": {"ValueError": "倍率が0以下か上限超え、入力が空の時"}
# }
def yen_summary(
    days: np.ndarray,
    net_bp: np.ndarray,
    capital_jpy: float,
    multiple: float,
    limit: float = 20.0,
) -> dict:
    if not 0 < multiple <= limit:
        raise ValueError("倍率が範囲外です")
    if days.size == 0 or days.size != net_bp.size:
        raise ValueError("日と損益の列が空か、長さが違います")
    notional = capital_jpy * multiple
    order = np.argsort(days, kind="stable")
    day, yen = days[order], net_bp[order] * notional * 1e-4
    year = np.array([(dt.date(1970, 1, 1) + dt.timedelta(days=int(d))).year for d in day])
    total = np.cumsum(yen)
    fall = np.maximum.accumulate(np.maximum(total, 0)) - total
    return {
        "capital_jpy": capital_jpy,
        "notional_jpy": notional,
        "years": {str(y): float(yen[year == y].sum()) for y in np.unique(year)},
        "total_jpy": float(total[-1]),
        "worst_day_jpy": float(yen.min()),
        "max_drawdown_jpy": float(fall.max()),
    }


# {
#   "責務": {"orders": "建玉を銘柄へ等分した数量が、最小の注文数量に届くかを返す"},
#   "引数": {
#     "capital_jpy": "元手(円)", "multiple": "建玉÷元手", "prices": "銘柄ごとの円の価格",
#     "min_units": "最小の注文数量(通貨)"
#   },
#   "戻り値": {"found": "銘柄ごとの数量と、全部の銘柄が建てられるか"},
#   "エラー": {"ValueError": "銘柄が無いか、価格が0以下の時"}
# }
def orders(capital_jpy: float, multiple: float, prices: dict[str, float], min_units: int) -> dict:
    if not prices or min(prices.values()) <= 0:
        raise ValueError("価格が空か0以下です")
    each = capital_jpy * multiple / len(prices)
    units = {name: int(each // price) for name, price in prices.items()}
    return {"units": units, "possible": all(u >= min_units for u in units.values())}
