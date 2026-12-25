# ruff: noqa: E501
# {
#   "責務": {"holding_fx": "持つ分(ETF・現物)と為替の口座を分ける形の、純粋な計算"},
#   "処理": ["初日の寄りで買って持つ日の損益", "証拠金の維持率の判定", "開始日と落ち込み"],
#   "フィールド": {},
#   "補足": ["設定: config/holding_fx_account.toml。読み手: scripts/research/holding_fx_account_run.py"]
# }
from __future__ import annotations

import datetime as dt
import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

_EPOCH = dt.date(1970, 1, 1)


# {
#   "責務": {"Held": "買って持った結果"},
#   "フィールド": {"units": "買った数量(調整後)", "spent": "買付の代金と費用(円)", "pnl": "日ごとの円", "gross": "費用の前の合計の円"}
# }
@dataclass(frozen=True)
class Held:
    units: float
    spent: float
    pnl: np.ndarray
    gross: float


# {
#   "責務": {"buy_and_hold": "初日の寄りで予算の範囲だけ買い、期末の引けで売る費用を引いた日の損益を返す"},
#   "処理": [
#     "費用込みの代金が予算を超えない数量を、刻みで切り捨てる。刻み0は端数のまま全額",
#     "最小数量に届かなければ買わない",
#     "初日は引けと寄りの差から買いの費用を引き、以後は引けの差、最終日は売りの費用を引く"
#   ],
#   "引数": {"opens": "寄値", "closes": "引け値", "budget": "予算の円", "cost_side": "片道の費用の割合", "step": "数量の刻み", "minimum": "最小数量"},
#   "戻り値": "Held"
# }
def buy_and_hold(
    opens: np.ndarray,
    closes: np.ndarray,
    budget: float,
    cost_side: float,
    step: float,
    minimum: float = 0.0,
) -> Held:
    price = float(opens[0])
    units = budget / (price * (1 + cost_side))
    if step > 0:
        # 浮動小数の誤差で刻みの境を落とさないように、わずかな余裕を足して切り捨てる
        units = math.floor(units / step + 1e-9) * step
    if units < minimum - 1e-12:
        units = 0.0
    previous = np.concatenate(([price], closes[:-1]))
    pnl = units * (closes - previous)
    pnl[0] -= units * price * cost_side
    pnl[-1] -= units * float(closes[-1]) * cost_side
    return Held(
        units=units,
        spent=units * price * (1 + cost_side),
        pnl=pnl,
        gross=units * (float(closes[-1]) - price),
    )


# {
#   "責務": {"margin_ratios": "開始日からの、日ごとの証拠金維持率を返す"},
#   "処理": ["元手 + 開始日から前の日までの損益 + 当日の逆行を、当日の必要証拠金で割る。建玉の無い日は無限大"],
#   "引数": {"pnl": "為替の口座の日の円", "adverse": "当日の日の中の逆行の円(0以下)", "required": "当日の必要証拠金の円", "capital": "口座の元手", "start": "開始日の添字"},
#   "戻り値": "開始日以後の維持率の配列"
# }
def margin_ratios(
    pnl: np.ndarray, adverse: np.ndarray, required: np.ndarray, capital: float, start: int
) -> np.ndarray:
    past = np.concatenate(([0.0], np.cumsum(pnl[start:])[:-1]))
    equity = capital + past + adverse[start:]
    need = required[start:]
    return np.divide(equity, need, out=np.full(len(need), np.inf), where=need > 0)


# {
#   "責務": {"shortfall_summary": "全部の開始日の維持率の最小と、足りない回数をまとめる"},
#   "引数": {"pnl": "日の円", "adverse": "当日の逆行の円", "required": "必要証拠金", "capital": "口座の元手", "starts": "開始日の添字(先頭が初日)"},
#   "戻り値": "最小の維持率、初日開始の足りない日数、足りない開始日の数、開始日の数の辞書"
# }
def shortfall_summary(
    pnl: np.ndarray,
    adverse: np.ndarray,
    required: np.ndarray,
    capital: float,
    starts: Sequence[int],
) -> dict:
    ratios = [margin_ratios(pnl, adverse, required, capital, s) for s in starts]
    return {
        "最小の維持率": float(min(r.min() for r in ratios)),
        "初日開始の足りない日数": int((ratios[0] < 1.0).sum()),
        "足りない開始日の数": int(sum(bool((r < 1.0).any()) for r in ratios)),
        "開始日の数": len(starts),
    }


# {
#   "責務": {"month_start_indices": "期間の初日と、以後の各月の1日の添字を返す"},
#   "引数": {"first": "期間の最初の日番号", "end": "終わりの日番号(含まない)"},
#   "戻り値": "暦日の列の添字"
# }
def month_start_indices(first: int, end: int) -> list[int]:
    later = [n - first for n in range(first + 1, end) if (_EPOCH + dt.timedelta(days=n)).day == 1]
    return [0, *later]


# {
#   "責務": {"adverse_excursion": "売りの建玉の日の中の逆行(負の割合)を返す"},
#   "引数": {"entry": "建てた時の値(買値)", "highs": "持つ間の売値の高値"},
#   "戻り値": "0以下の割合"
# }
def adverse_excursion(entry: float, highs: np.ndarray) -> float:
    return min(0.0, 1.0 - float(np.max(highs)) / entry)


# {
#   "責務": {"max_drawdown": "固定の建玉の日の円の、最大の落ち込みの円"},
#   "引数": {"yen": "日の円"},
#   "戻り値": "累計の山(0以上)からの下げの最大"
# }
def max_drawdown(yen: np.ndarray) -> float:
    total = np.cumsum(yen)
    return float(np.max(np.maximum.accumulate(np.maximum(total, 0.0)) - total))


# {
#   "責務": {"adverse_window": "窓の全部の分足がそろう時だけ、売りの建玉の逆行を返す"},
#   "処理": ["買値と売値のそれぞれで、窓の全部の分の足があるか確かめる", "最初の買値の始値と、売値の高値の最大から逆行を出す"],
#   "引数": {"bid": "(開始ms, 始値, 高値)の列", "ask": "同じ形の売値の列", "start": "窓の始まりのms", "minutes": "分の数"},
#   "戻り値": "0以下の割合",
#   "エラー": {"ValueError": "足が欠けて測定不能"}
# }
def adverse_window(bid: Sequence, ask: Sequence, start: int, minutes: int) -> float:
    need = {start + i * 60_000 for i in range(minutes)}
    for name, rows in (("bid", bid), ("ask", ask)):
        missing = need - {int(r[0]) for r in rows}
        if missing:
            raise ValueError(f"測定不能: {name}の分足が{len(missing)}本欠けています(開始{start})")
    entry = min(bid, key=lambda r: r[0])[1]
    return adverse_excursion(entry, np.array([r[2] for r in ask]))


# {
#   "責務": {"require_series": "価格の系列が無い、または期間の両端を覆わない時は停止する"},
#   "引数": {"name": "系列の名前", "days": "日番号(昇順)", "first": "期間の最初の日", "end": "期間の終わり(含まない)", "slack": "休場を許す日数"},
#   "戻り値": [],
#   "エラー": {"ValueError": "系列が欠けている"}
# }
def require_series(name: str, days: np.ndarray, first: int, end: int, slack: int = 10) -> None:
    if len(days) == 0 or days[0] > first + slack or days[-1] < end - 1 - slack:
        raise ValueError(f"価格の系列が欠けています: {name}({first}〜{end})")
