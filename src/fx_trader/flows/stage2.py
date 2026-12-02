# {
#   "責務": {"stage2": "点検の2段目(FX1・FX3・FX4)の合図を作り、約定できる価格で損益を分解する"},
#   "補足": [
#     "決まりは config/fx_stage2.toml に、結果を見る前に固定しました(2026-12-02)",
#     "設計: docs/features/fx-stage2-flows.md",
#     "向きは、建てる前に分かる値だけで決めます(試験で確かめます)"
#   ]
# }
import datetime as dt
from collections.abc import Sequence

import numpy as np

from fx_trader.flows.calendar import local_ms
from fx_trader.flows.prices import MIN_MS, Quotes, lookup
from fx_trader.flows.windows import Trades

_EPOCH = dt.date(1970, 1, 1)


# {
#   "責務": {"signal_trades": "行ごとの入り・出・向きから、約定できる価格で損益を分解する"},
#   "処理": [
#     "入りと出の時刻の分の、買値と売値の始値を引く",
#     "買いは売値で建てて買値で閉じる。売りは逆にする",
#     "中値の損益との差を価格差の費用にし、片道の手数料の2回分を引く",
#     "向きが0の行と、入りか出の分が無い行は除く"
#   ],
#   "引数": {
#     "quotes": "Quotes", "day": "行の日の番号", "entry_ms": "入りの時刻", "exit_ms": "出の時刻",
#     "side": "1は買い、-1は売り、0は建てない", "fee_bp": "片道の手数料(bp)"
#   },
#   "戻り値": {"trades": "Trades"}
# }
def signal_trades(
    quotes: Quotes,
    day: np.ndarray,
    entry_ms: np.ndarray,
    exit_ms: np.ndarray,
    side: np.ndarray,
    fee_bp: float = 0.0,
) -> Trades:
    side = np.asarray(side, dtype=np.int64)
    bid_in, ask_in = lookup(quotes, np.asarray(entry_ms, dtype=np.int64))
    bid_out, ask_out = lookup(quotes, np.asarray(exit_ms, dtype=np.int64))
    mid_in, mid_out = (bid_in + ask_in) / 2, (bid_out + ask_out) / 2
    long = side > 0
    gross = np.where(long, mid_out / mid_in - 1, mid_in / mid_out - 1) * 1e4
    done = np.where(long, bid_out / ask_in - 1, bid_in / ask_out - 1) * 1e4
    ok = np.isfinite(done) & (side != 0)
    fee = np.full(int(ok.sum()), 2 * fee_bp)
    return Trades(
        np.asarray(day)[ok],
        np.asarray(entry_ms)[ok],
        gross[ok],
        (gross - done)[ok],
        fee,
        done[ok] - 2 * fee_bp,
    )


# {
#   "責務": {"month_end_days": "各月の、ロンドンの最終営業日を返す"},
#   "処理": ["月の最後の日から、土日とイングランドの祝日をさかのぼって除く"],
#   "引数": {"start": "最初の日(含む)", "end": "最後の日(含まない)"},
#   "戻り値": {"days": "日付の一覧(古い順)"}
# }
def month_end_days(start: dt.date, end: dt.date) -> list[dt.date]:
    import holidays

    found = holidays.country_holidays("GB", years=range(start.year, end.year + 1))
    days = []
    month = dt.date(start.year, start.month, 1)
    while month < end:
        following = dt.date(month.year + month.month // 12, month.month % 12 + 1, 1)
        day = following - dt.timedelta(days=1)
        while day.weekday() >= 5 or day in found:
            day -= dt.timedelta(days=1)
        if start <= day < end:
            days.append(day)
        month = following
    return days


# {
#   "責務": {"month_to_date": "月の最終営業日の前の日までの、月初からの変化率を返す"},
#   "処理": [
#     "日付が対象の日より前の終値だけを使う(対象の日の終値は使わない)",
#     "基準は、前の月の最後の取引日の終値にする"
#   ],
#   "引数": {"dates": "終値の日付(古い順)", "closes": "終値", "day": "対象の日"},
#   "戻り値": {"change": "変化率。値が無ければnan"}
# }
def month_to_date(dates: Sequence[dt.date], closes: np.ndarray, day: dt.date) -> float:
    first = dt.date(day.year, day.month, 1)
    before_month = [i for i, d in enumerate(dates) if d < first]
    before_day = [i for i, d in enumerate(dates) if d < day]
    if not before_month or not before_day or before_day[-1] <= before_month[-1]:
        return float("nan")
    return float(closes[before_day[-1]] / closes[before_month[-1]] - 1)


# {
#   "責務": {"month_end_hedge_signals": "FX1の、月末のヘッジの調整の向きを日ごとに求める"},
#   "処理": [
#     "米国株と外国株の、月初から前の日までの変化率の差を求める",
#     "差が正ならドル売り。ドルが先の銘柄(USD_JPY)は売り、後の銘柄(EUR_USD)は買い"
#   ],
#   "引数": {
#     "days": "月の最終営業日", "us": "米国株の(日付, 終値)", "foreign": "外国株の(日付, 終値)",
#     "usd_base": "ドルが先の銘柄ならTrue"
#   },
#   "戻り値": ["向き(int64)", "差(float64)"]
# }
def month_end_hedge_signals(
    days: Sequence[dt.date],
    us: tuple[Sequence[dt.date], np.ndarray],
    foreign: tuple[Sequence[dt.date], np.ndarray],
    usd_base: bool,
) -> tuple[np.ndarray, np.ndarray]:
    diff = np.array(
        [month_to_date(*us, day) - month_to_date(*foreign, day) for day in days], dtype=np.float64
    )
    usd_sell = np.where(np.isfinite(diff), np.sign(diff), 0.0)
    side = -usd_sell if usd_base else usd_sell
    return side.astype(np.int64), diff


# {
#   "責務": {"release_drift_signals": "FX3の、発表の直後の動きの向きと、入りと出の時刻を求める"},
#   "処理": [
#     "発表の1分前の始値と、observe_min分後の始値の中値の動きを求める",
#     "動きの大きさが、入りの足のスプレッド(bp)以下なら建てない(向き0)",
#     "入りは発表のobserve_min+entry_delay_min分後、出は入りのhold_min分後"
#   ],
#   "引数": {
#     "quotes": "Quotes", "events_ms": "発表の時刻(分の始まりにそろえる)",
#     "observe_min": "見る分", "entry_delay_min": "見た後に入るまでの分", "hold_min": "持つ分"
#   },
#   "戻り値": ["向き", "入りの時刻", "出の時刻"]
# }
def release_drift_signals(
    quotes: Quotes,
    events_ms: np.ndarray,
    observe_min: int,
    entry_delay_min: int,
    hold_min: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    t0 = np.asarray(events_ms, dtype=np.int64) // MIN_MS * MIN_MS
    bid_pre, ask_pre = lookup(quotes, t0 - MIN_MS)
    bid_obs, ask_obs = lookup(quotes, t0 + observe_min * MIN_MS)
    entry = t0 + (observe_min + entry_delay_min) * MIN_MS
    bid_in, ask_in = lookup(quotes, entry)
    move = ((bid_obs + ask_obs) / (bid_pre + ask_pre) - 1) * 1e4
    spread = (ask_in - bid_in) / ((ask_in + bid_in) / 2) * 1e4
    side = np.where(np.isfinite(move) & (np.abs(move) > spread), np.sign(move), 0.0)
    side = np.where(np.isfinite(spread), side, 0.0)
    return side.astype(np.int64), entry, entry + hold_min * MIN_MS


# {
#   "責務": {"tokyo_fade_signals": "FX4の、東京時間の動きの逆の向きと、入りと出の時刻を求める"},
#   "処理": [
#     "日ごとに、日本時間の開始と見る時刻の始値の中値の動きを求める",
#     "前のlookback日(その日を含まない)の動きの大きさの中央値を超える日だけ、動きの逆に建てる",
#     "skip_daysの日は建てない"
#   ],
#   "引数": {
#     "quotes": "Quotes", "days": "日本時間の日付", "start": "開始HH:MM", "observe": "見るHH:MM",
#     "entry": "入りHH:MM", "exit": "出HH:MM", "lookback": "基準の日数",
#     "skip_days": "建てない日付の集合"
#   },
#   "戻り値": ["向き", "入りの時刻", "出の時刻", "動き(bp)"]
# }
def tokyo_fade_signals(
    quotes: Quotes,
    days: Sequence[dt.date],
    start: str,
    observe: str,
    entry: str,
    exit: str,
    lookback: int,
    skip_days: set[dt.date],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    tz = "Asia/Tokyo"
    bid_a, ask_a = lookup(quotes, local_ms(days, start, tz))
    bid_b, ask_b = lookup(quotes, local_ms(days, observe, tz))
    move = ((bid_b + ask_b) / (bid_a + ask_a) - 1) * 1e4
    side = np.zeros(len(days), dtype=np.int64)
    history: list[float] = []
    for i, day in enumerate(days):
        value = move[i]
        if np.isfinite(value):
            if len(history) >= lookback and day not in skip_days:
                base = float(np.median(np.abs(history[-lookback:])))
                if abs(value) > base:
                    side[i] = -int(np.sign(value))
            # 基準には、その日の値を後から足す(その日の判断には使わない)
            history.append(float(value))
    return side, local_ms(days, entry, tz), local_ms(days, exit, tz), move


# {
#   "責務": {"day_number": "日付を、1970年1月1日からの日数にする"},
#   "引数": {"days": "日付の一覧"},
#   "戻り値": {"numbers": "日数(int64)"}
# }
def day_number(days: Sequence[dt.date]) -> np.ndarray:
    return np.array([(day - _EPOCH).days for day in days], dtype=np.int64)
