"""営業日、五十日、月末、現地時間の変換です。"""

import datetime as dt
from calendar import monthrange
from collections.abc import Iterable
from zoneinfo import ZoneInfo

import holidays
import numpy as np

# 取引所と中央銀行の休日の符号。ほかは国の符号です
_FINANCIAL = {"XNYS", "XECB"}


# {
#   "責務": {"holiday_dates": "指定の市場の休日を返す"},
#   "処理": [
#     "市場の符号が取引所なら金融の休日、国なら祝日を引く",
#     "日本は年末年始の銀行の休みを足す"
#   ],
#   "引数": {"start": "開始日", "end": "終了日(含む)", "market": "JP、GB、US、XNYS、XECB"},
#   "戻り値": {"found": "休日の集合"}
# }
def holiday_dates(start: dt.date, end: dt.date, market: str) -> set[dt.date]:
    years = range(start.year, end.year + 1)
    if market in _FINANCIAL:
        table = holidays.financial_holidays(market, years=years)
    else:
        table = holidays.country_holidays(market, years=years)
    found = set(table.keys())
    if market == "JP":
        for year in years:
            found |= {dt.date(year, 1, 2), dt.date(year, 1, 3), dt.date(year, 12, 31)}
    return {day for day in found if start <= day <= end}


# {
#   "責務": {"business_days": "土日と休日を除いた日を古い順に返す"},
#   "処理": ["期間の日を並べる", "土日と休日を除く"],
#   "引数": {"start": "開始日", "end": "終了日(含む)", "market": "市場の符号"},
#   "戻り値": {"days": "営業日の列"}
# }
def business_days(start: dt.date, end: dt.date, market: str) -> list[dt.date]:
    closed = holiday_dates(start, end, market)
    count = (end - start).days + 1
    days = (start + dt.timedelta(days=i) for i in range(count))
    return [day for day in days if day.weekday() < 5 and day not in closed]


# {
#   "責務": {"gotobi_days": "日本の五十日(5、10、15、20、25、30日)の実際の日を返す"},
#   "処理": [
#     "月ごとの5の倍数の日を作る。30日が無い月は月の最後の日にする",
#     "営業日でない場合は直前の営業日へ繰り上げる",
#     "翌月の五十日が前の月へ繰り上がる分も数える"
#   ],
#   "引数": {"start": "開始日", "end": "終了日(含む)"},
#   "戻り値": {"found": "五十日の集合"}
# }
def gotobi_days(start: dt.date, end: dt.date) -> set[dt.date]:
    first = start - dt.timedelta(days=40)
    last = end + dt.timedelta(days=40)
    open_days = set(business_days(first, last, "JP"))
    found = set()
    month = first.replace(day=1)
    while month <= last:
        length = monthrange(month.year, month.month)[1]
        for nominal in (5, 10, 15, 20, 25, min(30, length)):
            day = month.replace(day=nominal)
            while day >= first and day not in open_days:
                day -= dt.timedelta(days=1)
            if start <= day <= end:
                found.add(day)
        month = (month + dt.timedelta(days=32)).replace(day=1)
    return found


# {
#   "責務": {"gotobi_mask": "日付の列の各日が、日本の五十日(gotobi_days)にあたるかを返す"},
#   "処理": [
#     "日付の列を日の単位にする",
#     "最小と最大の日の間の五十日を gotobi_days で求める",
#     "各日が五十日の集合に入るかを調べる"
#   ],
#   "引数": {"dates": "日付の列(datetime64[D]へ直せるもの。1970年1月1日からの日数の整数も可)"},
#   "戻り値": {"mask": "日ごとの真偽(bool)の列"},
#   "補足": [
#     "五十日の判定の共有の入口です",
#     "特徴(engine、predict)と戦略(signals)はこれを使い、別の実装を持ちません"
#   ]
# }
def gotobi_mask(dates: np.ndarray) -> np.ndarray:
    days = np.asarray(dates).astype("datetime64[D]")
    if not days.size:
        return np.zeros(days.shape, dtype=bool)
    found = gotobi_days(days.min().astype(object), days.max().astype(object))
    return np.isin(days, np.array(sorted(found), dtype="datetime64[D]"))


# {
#   "責務": {"month_end_days": "月の最後の営業日を返す"},
#   "処理": ["終了日の月の末日まで営業日を作り、月ごとの最後の日を選ぶ"],
#   "引数": {"start": "開始日", "end": "終了日(含む)", "market": "市場の符号"},
#   "戻り値": {"found": "期間の中の月末の営業日の集合"}
# }
def month_end_days(start: dt.date, end: dt.date, market: str) -> set[dt.date]:
    close = end.replace(day=monthrange(end.year, end.month)[1])
    last: dict[tuple[int, int], dt.date] = {}
    for day in business_days(start, close, market):
        last[day.year, day.month] = day
    return {day for day in last.values() if start <= day <= end}


# {
#   "責務": {"local_ms": "現地の日付と時刻を、UTCのエポックミリ秒にする"},
#   "処理": ["日付ごとに現地の時刻を作り、夏時間を含めてUTCへ直す"],
#   "引数": {"days": "現地の日付の列", "clock": "HH:MM", "tz": "時間帯の名前"},
#   "戻り値": {"ms": "int64の列"}
# }
def local_ms(days: Iterable[dt.date], clock: str, tz: str) -> np.ndarray:
    zone = ZoneInfo(tz)
    at = dt.time.fromisoformat(clock)
    stamps = (dt.datetime.combine(day, at, zone).timestamp() for day in days)
    return np.array([int(stamp * 1000) for stamp in stamps], dtype=np.int64)
