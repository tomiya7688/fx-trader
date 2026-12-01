# {
#   "責務": {"carry": "スワップを受け取る側の建玉の戦略を、日足で費用を引いて測る"},
#   "補足": [
#     "価格は読みません。呼ぶ側が渡す日足の終値、スプレッド、スワップの年率だけを使います",
#     "取引日は日本時間7時の区切りで分けます。日の番号は、その取引日が始まる日本時間の日付です",
#     "建てる判定は、その日の終値までの情報だけで行い、翌取引日の損益に使います(先読みなし)",
#     "スワップの年率は取得元の履歴の全期間で一定と仮定します。実際は金利で変わるので限界です",
#     "設計は docs/features/carry-research.md です"
#   ]
# }
import math
from datetime import date
from typing import Any

import numpy as np

from fx_trader.predict.config import CarryConfig
from fx_trader.predict.guard import required_z

_DAY_MS = 86_400_000
# 1970-01-01の日付の通し番号(日の番号に足すと日付になる)
_EPOCH_ORDINAL = date(1970, 1, 1).toordinal()
# 日本時間7時の区切りは、UTCの22時。2時間足すとUTCの0時になる
_ROLLOVER_SHIFT_MS = 2 * 3_600_000
# 1年のスワップの日数(カレンダーの日数で積む。週末と3日分は暦の日数で近似する)
_SWAP_DAYS = 365.0
# 日足の年換算に使う1年の日数
_YEAR_DAYS = 365.25
# 事前に固定した戦略。試した数に数える
STRATEGIES = ("always", "vol_filter", "vol_trend_filter")
# 日ごとの成績の判定で下限にする、tの値
MIN_T = 2.0


# {
#   "責務": {"day_of": "日付を、日の番号(1970-01-01からの日数)にする"},
#   "引数": {"value": "日付"},
#   "戻り値": {"day": "日の番号"}
# }
def day_of(value: date) -> int:
    return value.toordinal() - _EPOCH_ORDINAL


# {
#   "責務": {"day_to_text": "日の番号を、YYYY-MM-DDの文字にする"},
#   "引数": {"day": "日の番号"},
#   "戻り値": {"text": "日付の文字"}
# }
def day_to_text(day: int) -> str:
    return date.fromordinal(int(day) + _EPOCH_ORDINAL).isoformat()


# {
#   "責務": {"daily_from_minutes": "1分足を、日本時間7時の区切りの日足にする"},
#   "処理": [
#     "時刻に2時間足して、UTCの日で取引日を分ける",
#     "取引日ごとに最後の足の終値と、スプレッドの中央値を取る"
#   ],
#   "引数": {
#     "ts_ms": "足の開始時刻(UTCのミリ秒、昇順)", "close": "終値",
#     "spread": "足のスプレッド(価格差)"
#   },
#   "戻り値": {"days": "日の番号", "close": "日の終値", "spread": "日のスプレッドの中央値"}
# }
def daily_from_minutes(
    ts_ms: np.ndarray, close: np.ndarray, spread: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ids = (np.asarray(ts_ms, dtype=np.int64) + _ROLLOVER_SHIFT_MS) // _DAY_MS
    if not len(ids):
        empty = np.zeros(0)
        return ids, empty, empty
    # 取引日が変わる位置。各取引日の最後の足はその1つ前
    starts = np.flatnonzero(np.diff(ids)) + 1
    lasts = np.append(starts - 1, len(ids) - 1)
    groups = np.split(np.asarray(spread, dtype=np.float64), starts)
    mid = np.array([float(np.median(group)) if len(group) else math.nan for group in groups])
    return ids[lasts], np.asarray(close, dtype=np.float64)[lasts], mid


# {
#   "責務": {"complete_days_mask": "終わりが境目以前の取引日だけを選ぶ印を返す"},
#   "処理": ["取引日の終わり(翌日の日本時間7時)が境目以前かを調べる"],
#   "引数": {"days": "日の番号", "end_ms": "読む終わり(含まない。最終確認の境目)"},
#   "戻り値": {"mask": "完結した取引日がTrue"},
#   "補足": ["境目をまたぐ日は、境目より後の足を含むので使いません"]
# }
def complete_days_mask(days: np.ndarray, end_ms: int) -> np.ndarray:
    day_end_ms = (np.asarray(days, dtype=np.int64) + 1) * _DAY_MS - _ROLLOVER_SHIFT_MS
    return day_end_ms <= end_ms


# {
#   "責務": {"carry_side": "スワップの表から、受け取る側の向きと年率を返す"},
#   "処理": ["買いと売りの大きい方を選ぶ", "0以下なら対象にしない"],
#   "引数": {"long": "買いのスワップの年率", "short": "売りのスワップの年率"},
#   "戻り値": {"side": "(向き(買い1、売り-1)、年率)。受け取れる側がなければNone"}
# }
def carry_side(long: float, short: float) -> tuple[int, float] | None:
    best = max(long, short)
    if not best > 0:
        return None
    return (1, long) if long >= short else (-1, short)


# {
#   "責務": {"realized_vol": "各日の、直近の対数収益率の標準偏差(実現ボラ)を返す"},
#   "処理": ["対数収益率を作る", "各日まで(その日を含む)のwindow個の標準偏差を取る"],
#   "引数": {"close": "日の終値", "window": "日数"},
#   "戻り値": {"vol": "実現ボラ。足りない先頭はNaN"}
# }
def realized_vol(close: np.ndarray, window: int) -> np.ndarray:
    vol = np.full(len(close), math.nan)
    if len(close) <= window:
        return vol
    logret = np.diff(np.log(np.asarray(close, dtype=np.float64)))
    windows = np.lib.stride_tricks.sliding_window_view(logret, window)
    # windows[i]は日 i+1 から i+window までの収益率で、日 i+window の値になる
    vol[window:] = windows.std(axis=1, ddof=1)
    return vol


# {
#   "責務": {"vol_cap": "各日の、過去のボラの分位(その日を含む)を返す"},
#   "処理": ["その日までのlookback個のボラの分位を取る", "個数がmin_history未満ならNaN"],
#   "引数": {
#     "vol": "実現ボラ", "lookback": "過去の日数", "min_history": "必要な個数", "quantile": "分位"
#   },
#   "戻り値": {"cap": "各日の水準。作れない日はNaN"},
#   "補足": ["その日より後の値は使いません"]
# }
def vol_cap(vol: np.ndarray, lookback: int, min_history: int, quantile: float) -> np.ndarray:
    cap = np.full(len(vol), math.nan)
    for index in range(len(vol)):
        past = vol[max(0, index - lookback + 1) : index + 1]
        past = past[~np.isnan(past)]
        if len(past) >= min_history:
            cap[index] = float(np.quantile(past, quantile))
    return cap


# {
#   "責務": {"moving_average": "各日の、直近の終値の移動平均(その日を含む)を返す"},
#   "引数": {"close": "日の終値", "window": "日数"},
#   "戻り値": {"ma": "移動平均。足りない先頭はNaN"}
# }
def moving_average(close: np.ndarray, window: int) -> np.ndarray:
    ma = np.full(len(close), math.nan)
    if len(close) >= window:
        windows = np.lib.stride_tricks.sliding_window_view(
            np.asarray(close, dtype=np.float64), window
        )
        ma[window - 1 :] = windows.mean(axis=1)
    return ma


# {
#   "責務": {"first_index": "全ての戦略の判定が作れる、最初の日の位置を返す"},
#   "処理": ["ボラの水準と移動平均の、両方が作れる位置の大きい方を返す"],
#   "引数": {"config": "キャリーの設定"},
#   "戻り値": {"index": "最初の位置(0始まり)"},
#   "補足": ["戦略の間で同じ期間を比べるため、フィルターのない戦略もここから測ります"]
# }
def first_index(config: CarryConfig) -> int:
    return max(config.vol_window + config.vol_min_history - 1, config.trend_window - 1)


# {
#   "責務": {"active_flags": "戦略ごとに、各日の終値の後で建てるかを返す"},
#   "処理": [
#     "alwaysは、測る期間の全ての日で建てる",
#     "vol_filterは、実現ボラが過去の水準を超えた日に見送る",
#     "vol_trend_filterは、vol_filterに加えて終値が移動平均を下回る日に見送る",
#     "判定の材料が足りない日は見送る"
#   ],
#   "引数": {"close": "日の終値", "strategy": "戦略の名前", "config": "キャリーの設定"},
#   "戻り値": {"flags": "建てる日がTrue。位置iの値は、位置i以前の終値だけで決まる"},
#   "エラー": {"ValueError": "知らない戦略"}
# }
def active_flags(close: np.ndarray, strategy: str, config: CarryConfig) -> np.ndarray:
    if strategy not in STRATEGIES:
        raise ValueError(f"知らない戦略です: {strategy}")
    flags = np.zeros(len(close), dtype=bool)
    start = first_index(config)
    if len(close) <= start:
        return flags
    flags[start:] = True
    if strategy == "always":
        return flags
    vol = realized_vol(close, config.vol_window)
    cap = vol_cap(vol, config.vol_lookback, config.vol_min_history, config.vol_quantile)
    with np.errstate(invalid="ignore"):
        calm = vol <= cap
    flags &= calm & ~np.isnan(cap)
    if strategy == "vol_trend_filter":
        ma = moving_average(close, config.trend_window)
        with np.errstate(invalid="ignore"):
            above = np.asarray(close, dtype=np.float64) >= ma
        flags &= above & ~np.isnan(ma)
    return flags


# {
#   "責務": {"simulate": "1つの戦略を、銘柄を等配分で、スワップとスプレッドを入れて模擬する"},
#   "処理": [
#     "スワップが受け取れる側のある銘柄だけを対象にし、建玉の倍率を等配分する",
#     "日iの終値の後で建て、翌取引日の値動きとスワップ(経過日数÷365×年率)を足す",
#     "建てる状態が変わる時に、スプレッドの半分を建玉の額にかける(建てる・決済の各回)",
#     "最後の日に建てていれば、決済のスプレッドも引く"
#   ],
#   "引数": {
#     "days": "日の番号(全銘柄で共通。昇順)", "closes": "銘柄ごとの日の終値",
#     "spread_rates": "銘柄ごとの、価格に対するスプレッドの割合(日ごと)",
#     "swaps": "銘柄ごとの(買い, 売り)の年率。日ごとの配列の組でもよい(動く金利差)",
#     "strategy": "戦略の名前", "config": "設定"
#   },
#   "戻り値": {
#     "rows": "日の番号と、証拠金に対する割合の価格・スワップ・費用・露出年数。対象がなければNone"
#   },
#   "補足": [
#     "損益は証拠金に対する割合で、複利にしません(担保は一定)",
#     "見送った分の建玉は他の銘柄へ配り直しません",
#     "スワップが日ごとの配列なら、受け取る側を日ごとに決め、向きが変わる日は2回分の費用を払います"
#   ]
# }
def simulate(
    days: np.ndarray,
    closes: dict[str, np.ndarray],
    spread_rates: dict[str, np.ndarray],
    swaps: dict[str, tuple[Any, Any]],
    strategy: str,
    config: CarryConfig,
) -> dict[str, np.ndarray] | None:
    # 銘柄ごとの、日ごとの向き(買い1、売り-1、見送り0)と受け取る年率
    sides: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for pair in sorted(closes):
        if pair not in swaps:
            continue
        sign, rate = _daily_sides(swaps[pair], len(days))
        if np.any(sign != 0):
            sides[pair] = (sign, rate)
    start = first_index(config)
    count = len(days) - 1 - start
    if not sides or count <= 0:
        return None
    weight = config.leverage / len(sides)
    price = np.zeros(count)
    swap = np.zeros(count)
    cost = np.zeros(count)
    exposure = np.zeros(count)
    # 経過日数(翌取引日までのカレンダーの日数)
    elapsed = np.diff(days)[start:].astype(np.float64)
    index = np.arange(start, start + count)
    for pair, (signs, rates) in sides.items():
        close = np.asarray(closes[pair], dtype=np.float64)
        flags = active_flags(close, strategy, config)[start : start + count].astype(np.float64)
        # 日iの終わりに決める建玉。向きはその日に分かる金利差で決める
        position = flags * signs[index]
        held = np.abs(position)
        change = close[index + 1] / close[index] - 1.0
        price += weight * position * change
        swap += weight * held * rates[index] * elapsed / _SWAP_DAYS
        exposure += weight * held * elapsed / _SWAP_DAYS
        previous = np.concatenate(([0.0], position[:-1]))
        half = np.asarray(spread_rates[pair], dtype=np.float64)[index] / 2
        # 向きが逆になる日は、決済と建ての2回分になる
        cost += weight * np.abs(position - previous) * half
        # 最後に建てていれば、決済の費用を最後の行に足す
        cost[-1] += weight * held[-1] * half[-1]
    return {
        "days": days[index + 1],
        "price": price,
        "swap": swap,
        "cost": cost,
        "exposure": exposure,
    }


# {
#   "責務": {"_daily_sides": "スワップの(買い, 売り)を、日ごとの向きと受け取る年率の配列にする"},
#   "処理": [
#     "数なら全部の日に同じ値を並べる",
#     "日ごとに、買いと売りの大きい方を選ぶ。どちらも0以下の日は見送り(向き0、年率0)"
#   ],
#   "引数": {"swap": "(買い, 売り)。数か日ごとの配列", "count": "日の数"},
#   "戻り値": ["向きの配列(1、-1、0)", "受け取る年率の配列"]
# }
def _daily_sides(swap: tuple[Any, Any], count: int) -> tuple[np.ndarray, np.ndarray]:
    long = np.broadcast_to(np.asarray(swap[0], dtype=np.float64), (count,))
    short = np.broadcast_to(np.asarray(swap[1], dtype=np.float64), (count,))
    best = np.maximum(long, short)
    sign = np.where(best > 0, np.where(long >= short, 1.0, -1.0), 0.0)
    return sign, np.where(best > 0, best, 0.0)


# {
#   "責務": {"rate_swaps": "通貨ごとの短期金利から、銘柄ごとの日ごとのスワップの年率を近似する"},
#   "処理": [
#     "銘柄の名前(A_B)から2つの通貨を取り出す",
#     "各日に、その日の前の月までに公表された月の値(前の月の値)を使う",
#     "買いはAの金利−Bの金利−取り分、売りはBの金利−Aの金利−取り分にする"
#   ],
#   "引数": {
#     "days": "日の番号", "rates": "通貨ごとの(月の始めの日の番号の配列, 年率の配列)。年率は割合",
#     "pairs": "銘柄の名前", "markup": "業者の取り分(年率の割合)。買いと売りの両方から引く"
#   },
#   "戻り値": {"swaps": "銘柄ごとの(買いの年率の配列, 売りの年率の配列)"},
#   "エラー": {"ValueError": "通貨の金利がない、または最初の日より前の値がない"},
#   "補足": [
#     "月の値はその月の平均なので、同じ月の日には使いません(先の値を使わないため)",
#     "実際のスワップは業者が決めます。これは金利差からの近似で、未確認の値です"
#   ]
# }
def rate_swaps(
    days: np.ndarray,
    rates: dict[str, tuple[np.ndarray, np.ndarray]],
    pairs: list[str],
    markup: float,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    known: dict[str, np.ndarray] = {}
    for currency, (starts, values) in rates.items():
        # 月の値は、その翌月の始めの日から使える(同じ月の日には使わない)
        usable_from = np.asarray(starts, dtype=np.int64)[1:]
        usable = np.asarray(values, dtype=np.float64)[:-1]
        position = np.searchsorted(usable_from, days, side="right") - 1
        if np.any(position < 0):
            raise ValueError(f"最初の日より前の金利がありません: {currency}")
        known[currency] = usable[position]
    swaps = {}
    for pair in pairs:
        base, quote = pair.split("_", 1)
        missing = [name for name in (base, quote) if name not in known]
        if missing:
            raise ValueError(f"金利がありません: {missing}")
        diff = known[base] - known[quote]
        swaps[pair] = (diff - markup, -diff - markup)
    return swaps


# {
#   "責務": {"t_value": "日ごとの損益の平均が0より大きいかのtの値を返す"},
#   "処理": ["平均÷(標準偏差÷√日数)"],
#   "引数": {"daily": "日ごとの損益"},
#   "戻り値": {"t": "tの値。2日未満か標準偏差が0ならNone"}
# }
def t_value(daily: np.ndarray) -> float | None:
    if len(daily) < 2:
        return None
    spread = float(np.std(daily, ddof=1))
    if not spread > 0:
        return None
    return float(np.mean(daily)) / (spread / math.sqrt(len(daily)))


# {
#   "責務": {"break_even_swap": "費用と価格の損益を埋めて、純損益が0になるスワップの年率を返す"},
#   "処理": ["全ての建玉に同じ年率rを受け取るとして、価格+r×露出年数-費用=0を解く"],
#   "引数": {
#     "price": "価格の損益の合計", "cost": "費用の合計", "exposure": "建玉の額÷担保の露出年数の合計"
#   },
#   "戻り値": {"rate": "必要な年率(建玉の額に対する割合)。露出がなければNone"},
#   "補足": ["負の値は、価格の損益だけで費用を埋められていることを表します"]
# }
def break_even_swap(price: float, cost: float, exposure: float) -> float | None:
    if not exposure > 0:
        return None
    return (cost - price) / exposure


# {
#   "責務": {"max_drawdown": "累積損益の、最高値からの最大の落ち込み(担保に対する割合)を返す"},
#   "引数": {"daily": "日ごとの損益(担保に対する割合)"},
#   "戻り値": {"drawdown": "0以上の値。損益がなければ0"}
# }
def max_drawdown(daily: np.ndarray) -> float:
    if not len(daily):
        return 0.0
    equity = np.concatenate(([0.0], np.cumsum(daily)))
    return float(np.max(np.maximum.accumulate(equity) - equity))


# {
#   "責務": {"period_stats": "ある期間の日ごとの成績(収益、ボラ、シャープ、落ち込みなど)を作る"},
#   "処理": [
#     "価格・スワップ・費用の合計と、円への換算を作る",
#     "年換算の収益、ボラ、シャープ、最大の落ち込み、最悪の日、勝ちの日の割合、tを作る",
#     "スワップが0になる年率を作る"
#   ],
#   "引数": {"rows": "simulateの行(同じ期間に切ったもの)", "margin_yen": "担保(円)"},
#   "戻り値": {"stats": "成績の表。日がなければ空の値"},
#   "補足": [
#     "勝ちの日の割合の分母は、測った全ての日です(見送った日は勝ちに数えません)",
#     "年換算は、日数÷暦の年数を1年の日数とします。シャープは無リスク金利を引きません"
#   ]
# }
def period_stats(rows: dict[str, np.ndarray], margin_yen: float) -> dict[str, float | int | None]:
    days = rows["days"]
    count = len(days)
    if count == 0:
        return {"days": 0, "net_yen": 0.0, "price_yen": 0.0, "swap_yen": 0.0, "cost_yen": 0.0}
    net = rows["price"] + rows["swap"] - rows["cost"]
    years = max((int(days[-1]) - int(days[0]) + 1) / _YEAR_DAYS, 1 / _YEAR_DAYS)
    per_year = count / years
    mean = float(net.mean())
    vol = float(net.std(ddof=1)) * math.sqrt(per_year) if count > 1 else 0.0
    annual = mean * per_year
    return {
        "days": count,
        "annual_return": annual,
        "annual_vol": vol,
        "sharpe": annual / vol if vol > 0 else None,
        "max_drawdown": max_drawdown(net),
        "worst_day": float(net.min()),
        "win_day_ratio": float(np.mean(net > 0)),
        "net_yen": float(net.sum()) * margin_yen,
        "price_yen": float(rows["price"].sum()) * margin_yen,
        "swap_yen": float(rows["swap"].sum()) * margin_yen,
        "cost_yen": float(rows["cost"].sum()) * margin_yen,
        "t": t_value(net),
        "break_even_swap_annual": break_even_swap(
            float(rows["price"].sum()), float(rows["cost"].sum()), float(rows["exposure"].sum())
        ),
    }


# {
#   "責務": {"slice_rows": "simulateの行を、日の番号の範囲で切る"},
#   "引数": {"rows": "simulateの行", "first": "最初の日(含む)", "last": "最後の日(含む)"},
#   "戻り値": {"rows": "範囲内の行"}
# }
def slice_rows(rows: dict[str, np.ndarray], first: int, last: int) -> dict[str, np.ndarray]:
    mask = (rows["days"] >= first) & (rows["days"] <= last)
    return {key: value[mask] for key, value in rows.items()}


# {
#   "責務": {"split_halves": "行を、前半(境目の日まで)と後半に分ける"},
#   "引数": {"rows": "simulateの行", "first_end": "前半の最後の日の番号"},
#   "戻り値": {"halves": "(前半の行, 後半の行)"},
#   "補足": ["前半の最後の日の翌日からが後半です。重なりも抜けもありません"]
# }
def split_halves(
    rows: dict[str, np.ndarray], first_end: int
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    early = rows["days"] <= first_end
    return (
        {key: value[early] for key, value in rows.items()},
        {key: value[~early] for key, value in rows.items()},
    )


# {
#   "責務": {"yearly_table": "行を暦年ごとに分けて、円の損益(価格・スワップ・費用)を返す"},
#   "引数": {"rows": "simulateの行", "margin_yen": "担保(円)"},
#   "戻り値": {"table": "年ごとの{year, days, net_yen, price_yen, swap_yen, cost_yen}の一覧"}
# }
def yearly_table(rows: dict[str, np.ndarray], margin_yen: float) -> list[dict[str, float | int]]:
    years = np.array([date.fromordinal(int(d) + _EPOCH_ORDINAL).year for d in rows["days"]])
    table = []
    for year in sorted(set(years.tolist())):
        part = years == year
        price = float(rows["price"][part].sum()) * margin_yen
        swap = float(rows["swap"][part].sum()) * margin_yen
        cost = float(rows["cost"][part].sum()) * margin_yen
        table.append(
            {
                "year": int(year),
                "days": int(part.sum()),
                "net_yen": price + swap - cost,
                "price_yen": price,
                "swap_yen": swap,
                "cost_yen": cost,
            }
        )
    return table


# {
#   "責務": {"judge": "全体と前後半の成績から、お金が増えるかと勝ちの日の基準を判定する"},
#   "処理": [
#     "お金の基準は、前半と後半の純損益がともに正で、全体のtが補正後の下限以上",
#     "勝ちの日の基準は、全体の勝ちの日の割合が採用の下限以上"
#   ],
#   "引数": {
#     "whole": "全体の成績", "first": "前半の成績", "second": "後半の成績",
#     "t_min": "tの下限(試した数で補正した値)", "win_ratio_min": "勝ちの日の割合の下限"
#   },
#   "戻り値": {"verdict": "{money_ok, win_day_ok, both_halves_positive, t_ok}"}
# }
def judge(
    whole: dict,
    first: dict,
    second: dict,
    t_min: float,
    win_ratio_min: float,
) -> dict[str, bool]:
    halves = bool(first.get("net_yen", 0.0) > 0 and second.get("net_yen", 0.0) > 0)
    t = whole.get("t")
    t_ok = t is not None and t >= t_min
    ratio = whole.get("win_day_ratio")
    return {
        "both_halves_positive": halves,
        "t_ok": bool(t_ok),
        "money_ok": halves and bool(t_ok),
        "win_day_ok": ratio is not None and ratio >= win_ratio_min,
    }


# {
#   "責務": {"evaluate": "事前に決めた3戦略を測り、全体・前後半・年ごと・判定をまとめる"},
#   "処理": [
#     "戦略ごとに模擬し、全体と前後半の成績と年ごとの表を作る",
#     "試した数(戦略の数)で補正したtの下限を求める(guard.required_zと、2の大きい方)",
#     "判定を付ける"
#   ],
#   "引数": {
#     "days": "日の番号", "closes": "銘柄ごとの日の終値",
#     "spread_rates": "銘柄ごとのスプレッドの割合",
#     "swaps": "銘柄ごとの(買い, 売り)の年率", "config": "設定",
#     "first_end": "前半の最後の日の番号", "alpha": "偶然の確率", "correction": "補正の方法",
#     "win_ratio_min": "勝ちの日の割合の下限", "extra_trials": "戦略の他に数える試した数"
#   },
#   "戻り値": {"result": "戦略ごとの成績と判定、試した数、tの下限"},
#   "エラー": {"ValueError": "対象の銘柄も日もない"}
# }
def evaluate(
    days: np.ndarray,
    closes: dict[str, np.ndarray],
    spread_rates: dict[str, np.ndarray],
    swaps: dict[str, tuple[float, float]],
    config: CarryConfig,
    first_end: int,
    alpha: float,
    correction: str,
    win_ratio_min: float,
    extra_trials: int = 0,
) -> dict:
    trials = len(STRATEGIES) + extra_trials
    t_min = max(MIN_T, required_z(trials, alpha, correction))
    result: dict = {"trials": trials, "t_min": t_min, "strategies": {}}
    for strategy in STRATEGIES:
        rows = simulate(days, closes, spread_rates, swaps, strategy, config)
        if rows is None:
            raise ValueError("測れません: スワップを受け取れる銘柄がないか、日が足りません")
        early, late = split_halves(rows, first_end)
        whole = period_stats(rows, config.margin_yen)
        first = period_stats(early, config.margin_yen)
        second = period_stats(late, config.margin_yen)
        result["strategies"][strategy] = {
            "whole": whole,
            "first_half": first,
            "second_half": second,
            "yearly": yearly_table(rows, config.margin_yen),
            "verdict": judge(whole, first, second, t_min, win_ratio_min),
        }
    return result
