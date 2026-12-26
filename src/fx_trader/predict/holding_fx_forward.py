# ruff: noqa: E501
# {
#   "責務": {"holding_fx_forward": "版Bの持つ分(1306.Tの現物)を前向きに記録する、凍結した買付と日ごとの行の純粋な計算"},
#   "処理": [
#     "開始日以後の最初の日の寄りで買い、以後は各日の終値で売った場合の円(費用の後)を1日1行で追記する",
#     "買付の値は最初の行に凍結し、後の行を足しても過去の行は変えない",
#     "保存済みの値と取り込み直した値が違えば、停止する"
#   ],
#   "フィールド": {},
#   "補足": [
#     "設定: config/holding_fx_forward.toml。台本: scripts/ops/holding_fx_forward.py",
#     "B−Aの日の円は持つ分の円と一致する(為替の建玉は版で同じ)",
#     "行の日付は暦日(UTC)。当日の足は確定前のため、台本は今日より前の日だけを書く"
#   ]
# }
from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np

from fx_trader.predict.holding_fx import buy_and_hold

# 1日の行の値の比べる許容(浮動小数の誤差だけを許す)
_TOLERANCE = 1e-9


# {
#   "責務": {"buy_plan": "開始日の寄りで予算の範囲で買う数量と代金を決め、買付の凍結値を返す"},
#   "処理": ["既存の buy_and_hold で数量を決める(刻みで切り捨て、費用込みの代金が予算内)", "寄値を買値として凍結する"],
#   "引数": {
#     "day": "買付日(ISO形式の暦日)",
#     "open_price": "買付日の寄値",
#     "budget": "予算の円",
#     "cost_side": "片道の費用の割合",
#     "step": "数量の刻み(調整後の単元)"
#   },
#   "戻り値": {"date": "買付日", "open": "寄値", "units": "買った数量", "step": "刻み", "cost_side": "片道の費用", "spent_yen": "費用込みの代金の円"}
# }
def buy_plan(day: str, open_price: float, budget: float, cost_side: float, step: float) -> dict:
    held = buy_and_hold(
        opens=_one(open_price),
        closes=_one(open_price),
        budget=budget,
        cost_side=cost_side,
        step=step,
    )
    return {
        "date": day,
        "open": open_price,
        "units": held.units,
        "step": step,
        "cost_side": cost_side,
        "spent_yen": held.spent,
    }


# {
#   "責務": {"_one": "1要素の配列を作る"},
#   "引数": {"value": "値"},
#   "戻り値": "1要素のnumpy配列"
# }
def _one(value: float) -> np.ndarray:
    return np.array([value], dtype=float)


# {
#   "責務": {"value_row": "1日の行を、その日の終値で売った場合の円として作る"},
#   "処理": [
#     "売った場合の円 = 数量 × 終値 × (1 − 片道の費用) − 買付の代金",
#     "日の円は、前の行からの差。最初の行は買付の費用を含む",
#     "最高値と落ち込みは、前の行だけから決まる"
#   ],
#   "引数": {"buy": "凍結した買付", "day": "行の日付", "close": "その日の終値", "prev": "前の行(無ければNone)"},
#   "戻り値": {
#     "date": "日付", "close": "終値", "cumulative_sell_now_yen": "売った場合の円",
#     "daily_yen": "前の行からの差", "peak_yen": "それまでの最高", "drawdown_yen": "最高からの下げ"
#   }
# }
def value_row(buy: dict, day: str, close: float, prev: dict | None) -> dict:
    cum = buy["units"] * close * (1.0 - buy["cost_side"]) - buy["spent_yen"]
    prev_cum = float(prev["cumulative_sell_now_yen"]) if prev else 0.0
    prev_peak = float(prev["peak_yen"]) if prev else 0.0
    peak = max(prev_peak, cum)
    return {
        "date": day,
        "close": close,
        "cumulative_sell_now_yen": cum,
        "daily_yen": cum - prev_cum,
        "peak_yen": peak,
        "drawdown_yen": peak - cum,
    }


# {
#   "責務": {"extend": "保存済みの行の後に、新しい日の行だけを作る"},
#   "処理": [
#     "開始日より前と、今日以後の足は使わない",
#     "保存済みの最後の日より後の日だけを作る(同じ日を二重に書かない)",
#     "保存済みの行が無ければ、最初の日の寄りで買付を凍結する"
#   ],
#   "引数": {
#     "rows": "保存済みの行(古い順)",
#     "bars": "(日付, 寄値, 終値)の列(古い順)",
#     "start": "開始日(ISO)",
#     "today": "今日(UTC)。この日は含まない",
#     "make_buy": "(日付, 寄値) → 買付の凍結値を返す関数。保存済みの行が無い時だけ呼ぶ"
#   },
#   "戻り値": "追加する行の列(無ければ空)"
# }
def extend(
    rows: Sequence[dict],
    bars: Sequence[tuple[str, float, float]],
    start: str,
    today: str,
    make_buy: Callable[[str, float], dict],
) -> list[dict]:
    last = rows[-1]["date"] if rows else None
    eligible = [b for b in bars if start <= b[0] < today and (last is None or b[0] > last)]
    if not eligible:
        return []
    out: list[dict] = []
    prev = rows[-1] if rows else None
    buy = rows[0]["buy"] if rows else None
    if buy is None:
        day, opened, _ = eligible[0]
        buy = make_buy(day, opened)
    for day, _, close in eligible:
        row = value_row(buy, day, close, prev)
        if prev is None:
            row["buy"] = buy
        out.append(row)
        prev = row
    return out


# {
#   "責務": {"check_frozen": "保存済みの買付と終値が、取り込み直した足と一致するかを確かめる"},
#   "処理": [
#     "買付日の寄値が違えば、分割や訂正の可能性があるため停止する",
#     "保存済みの各日の終値が違えば停止する(過去の行を黙って書き換えない)"
#   ],
#   "引数": {"rows": "保存済みの行(古い順)", "bars": "(日付, 寄値, 終値)の列"},
#   "戻り値": [],
#   "エラー": {"ValueError": "買付日の足が無い、または保存済みの値と食い違う"}
# }
def check_frozen(rows: Sequence[dict], bars: Sequence[tuple[str, float, float]]) -> None:
    if not rows:
        return
    by_day = {b[0]: b for b in bars}
    buy = rows[0]["buy"]
    found = by_day.get(buy["date"])
    if found is None:
        raise ValueError(f"買付日の足が見つかりません: {buy['date']}")
    if abs(found[1] - buy["open"]) > _TOLERANCE:
        raise ValueError(
            f"買付日の寄値が変わりました({buy['date']}): 分割か訂正の可能性があるため停止します"
        )
    for row in rows:
        b = by_day.get(row["date"])
        if b is None:
            raise ValueError(f"保存済みの日の足が見つかりません: {row['date']}")
        if abs(b[2] - row["close"]) > _TOLERANCE:
            raise ValueError(
                f"保存済みの終値が変わりました({row['date']}): 過去の行は書き換えません"
            )
