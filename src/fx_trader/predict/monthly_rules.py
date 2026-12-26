# ruff: noqa: E501
# {
#   "責務": {"monthly_rules": "月次の売買(10か月線の出し入れ、12か月の乗り換え)の信号と口座の純粋な計算"},
#   "処理": ["確定した月末の値で翌月の建玉を決める", "寄りで売買する複利の口座を作る", "落ち込みと半分を割る確率を出す"],
#   "フィールド": {},
#   "補足": ["設定: config/monthly_rules.toml。読み手: scripts/research/monthly_rules_run.py"]
# }
from __future__ import annotations

import datetime as dt
import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

# 建玉の印: CASH は現金、UNKNOWN は信号を作れる履歴が無い(現金と同じ扱い)。0以上は資産の番号
CASH = -1
UNKNOWN = -2
_EPOCH = dt.date(1970, 1, 1)


# {"責務": {"month_ids": "日番号を、年月の通し番号にする"}, "処理": ["暦の日付に直して年×12+月にする"], "引数": {"days": "日番号"}, "戻り値": "年月の番号の配列"}
def month_ids(days: np.ndarray) -> np.ndarray:
    dates = [_EPOCH + dt.timedelta(days=int(d)) for d in days]
    return np.array([d.year * 12 + d.month for d in dates], dtype=np.int64)


# {
#   "責務": {"month_end_indices": "確定した月末の添字を返す"},
#   "処理": ["次の行の年月が変わる行を取る。後の月の行が無い最後の月は確定しないので含めない"],
#   "引数": {"days": "日番号(昇順)"},
#   "戻り値": "添字の配列"
# }
def month_end_indices(days: np.ndarray) -> np.ndarray:
    ids = month_ids(days)
    return np.flatnonzero(ids[1:] != ids[:-1])


# {
#   "責務": {"_spread": "月末ごとの判断を、翌月の行から次の判断の前までに当てる"},
#   "処理": ["月末の添字の次の行から、後ろの全部に値を書き、次の判断で上書きする"],
#   "引数": {"n": "行数", "ends": "月末の添字", "choices": "月末ごとの判断(UNKNOWNは信号なし)"},
#   "戻り値": "日ごとの建玉"
# }
def _spread(n: int, ends: np.ndarray, choices: list[int]) -> np.ndarray:
    target = np.full(n, UNKNOWN, dtype=np.int64)
    for end, choice in zip(ends, choices, strict=True):
        target[end + 1 :] = choice
    return target


# {
#   "責務": {"ma_target": "月末の終値が直近の月末の平均より上なら翌月持つ、という日ごとの建玉を返す"},
#   "処理": ["当月を含む months 本の月末の終値の平均と比べる。本数が足りない月は UNKNOWN"],
#   "引数": {"days": "日番号", "closes": "終値", "months": "平均の月数"},
#   "戻り値": "日ごとの建玉(0は持つ、CASH、UNKNOWN)"
# }
def ma_target(days: np.ndarray, closes: np.ndarray, months: int) -> np.ndarray:
    ends = month_end_indices(days)
    month_close = closes[ends]
    choices = [
        UNKNOWN
        if i + 1 < months
        else (0 if month_close[i] > month_close[i + 1 - months : i + 1].mean() else CASH)
        for i in range(len(ends))
    ]
    return _spread(len(days), ends, choices)


# {
#   "責務": {"momentum_target": "過去の騰落が最大の資産を翌月持ち、0以下なら現金、という日ごとの建玉を返す"},
#   "処理": ["月末の終値の、lookback か月前の月末からの比を資産ごとに出す", "履歴が足りない月は UNKNOWN"],
#   "引数": {"days": "日番号", "closes": "行×資産の終値", "lookback": "騰落を測る月数"},
#   "戻り値": "日ごとの建玉(資産の番号、CASH、UNKNOWN)"
# }
def momentum_target(days: np.ndarray, closes: np.ndarray, lookback: int) -> np.ndarray:
    ends = month_end_indices(days)
    month_close = closes[ends]
    choices: list[int] = []
    for i in range(len(ends)):
        if i < lookback:
            choices.append(UNKNOWN)
            continue
        change = month_close[i] / month_close[i - lookback] - 1.0
        best = int(np.argmax(change))
        choices.append(best if change[best] > 0 else CASH)
    return _spread(len(days), ends, choices)


# {
#   "責務": {"assert_no_lookahead": "各月の最初の行の建玉が、その行より前の値だけで決まることを確かめる"},
#   "処理": [
#     "月末の次の行までで切った列を作り、その行の終値を壊してから信号を作り直す",
#     "全部の列で作った信号と、切った範囲が一致しなければ例外にする"
#   ],
#   "引数": {"build": "(日, 終値)から建玉を作る関数", "days": "日番号", "closes": "終値"},
#   "戻り値": "確かめた月の数",
#   "エラー": {"AssertionError": "未来の値を使っている"}
# }
def assert_no_lookahead(
    build: Callable[[np.ndarray, np.ndarray], np.ndarray], days: np.ndarray, closes: np.ndarray
) -> int:
    full = build(days, closes)
    firsts = month_end_indices(days) + 1
    for i in firsts:
        cut = closes[: i + 1].copy()
        cut[i] = cut[i] * 7.0 + 1.0
        if not np.array_equal(build(days[: i + 1], cut), full[: i + 1]):
            raise AssertionError(f"信号が未来の値を使っています: 行{i}")
    return len(firsts)


# {
#   "責務": {"Run": "口座の動かした結果"},
#   "フィールド": {"equity": "日の引けの口座の円(最終日は売る費用を引く)", "trades": "売りと買いの回数(期末の売りを含まない)", "invested_days": "引けで建玉がある日数", "units_by_day": "日の引けの数量"}
# }
@dataclass(frozen=True)
class Run:
    equity: np.ndarray
    trades: int
    invested_days: int
    units_by_day: np.ndarray


# {
#   "責務": {"simulate": "日ごとの建玉に従い、寄りで売買する複利の口座を作る"},
#   "処理": [
#     "建玉が変わる日の寄りで、持っている物を売り、次の資産を現金の全部で買う(片道の費用を引く)",
#     "単元に届かず買えない時は現金のままにし、次の月の最初の行でもう一度試す",
#     "最終日の引けの値から、売る費用を引く"
#   ],
#   "引数": {"opens": "行×資産の寄値", "closes": "行×資産の終値", "target": "日ごとの建玉", "capital": "元手の円", "cost": "資産ごとの片道の費用の割合", "step": "行×資産の数量の刻み(Noneは端数可)", "days": "日番号(刻みがある時の月の区切りに使う)"},
#   "戻り値": "Run"
# }
def simulate(
    opens: np.ndarray,
    closes: np.ndarray,
    target: np.ndarray,
    capital: float,
    cost: np.ndarray,
    step: np.ndarray | None = None,
    days: np.ndarray | None = None,
) -> Run:
    n = len(target)
    months = month_ids(days) if days is not None else np.zeros(n, dtype=np.int64)
    cash, units, asset, trades = capital, 0.0, CASH, 0
    equity, held = np.zeros(n), np.zeros(n)
    for i in range(n):
        want = max(int(target[i]), CASH)
        retry = want >= 0 and units == 0.0 and i > 0 and months[i] != months[i - 1]
        if want != asset or retry:
            if units > 0:
                cash += units * opens[i, asset] * (1 - cost[asset])
                units, trades = 0.0, trades + 1
            asset = want
            if asset >= 0:
                unit_price = opens[i, asset] * (1 + cost[asset])
                amount = cash / unit_price
                if step is not None:
                    size = step[i, asset]
                    amount = math.floor(amount / size + 1e-9) * size
                if amount > 0:
                    units, trades = amount, trades + 1
                    cash -= amount * unit_price
        held[i] = units
        equity[i] = cash + (units * closes[i, asset] if units > 0 else 0.0)
    if units > 0:
        equity[-1] -= units * closes[-1, asset] * cost[asset]
    return Run(equity, trades, int((held > 0).sum()), held)


# {
#   "責務": {"summarize": "口座の列から、円と落ち込みの指標を出す"},
#   "処理": ["元手を始点にして日の円を作り、山(元手以上)からの下げの最大を取る", "年の円は暦の年数で割る"],
#   "引数": {"days": "日番号", "equity": "日の口座の円", "capital": "元手"},
#   "戻り値": "指標の辞書"
# }
def summarize(days: np.ndarray, equity: np.ndarray, capital: float) -> dict:
    path = np.concatenate(([capital], equity))
    pnl = np.diff(path)
    peak = np.maximum.accumulate(path)
    drop = peak - path
    years = (int(days[-1]) - int(days[0]) + 1) / 365.25
    total = float(equity[-1] - capital)
    fall = float(drop.max())
    return {
        "合計の円": total,
        "年数": years,
        "年の円": total / years,
        "年率の複利": float((equity[-1] / capital) ** (1 / years) - 1),
        "最大の落ち込みの円": fall,
        "最大の落ち込みの割合": float((drop / peak).max()),
        "年の円÷最大の落ち込み": total / years / fall if fall > 0 else None,
        "最悪の日の円": float(pnl.min()),
    }


# {
#   "責務": {"half_probability": "日の騰落のブロックの再標本で、口座が元手の半分を下回る道筋の割合を出す"},
#   "処理": ["輪にした列から長さ block の塊を選んで元の長さの道筋を作り、累積の積の最小を見る"],
#   "引数": {"returns": "日の騰落の割合", "block": "塊の日数", "paths": "道筋の数", "seed": "乱数の種"},
#   "戻り値": "0〜1の割合"
# }
def half_probability(returns: np.ndarray, block: int, paths: int, seed: int) -> float:
    n = len(returns)
    rng = np.random.default_rng(seed)
    count = math.ceil(n / block)
    hit = 0
    for _ in range(paths):
        starts = rng.integers(0, n, size=count)
        pick = (starts[:, None] + np.arange(block)).ravel()[:n] % n
        hit += bool(np.cumprod(1.0 + returns[pick]).min() < 0.5)
    return hit / paths
