# {
#   "責務": {"fxclock": "為替の主要な市場の現地の時刻を、夏時間を入れて配列で速く求める"},
#   "補足": [
#     "米国は2007年以降の規則(3月の第2日曜の現地2時から、11月の第1日曜の現地2時まで)です",
#     "欧州は1996年以降の規則(3月の最終日曜のUTC1時から、10月の最終日曜のUTC1時まで)です",
#     "日本に夏時間はありません",
#     "zoneinfoを1行ずつ呼ぶと遅いので、年ごとの切り替えの時刻を求めて、配列で判定します",
#     "試験で、zoneinfoの結果と一致することを確かめます"
#   ]
# }
from datetime import date, timedelta
from functools import lru_cache

import numpy as np

_MINUTE_MS = 60_000
_HOUR_MS = 60 * _MINUTE_MS
_DAY_MS = 24 * _HOUR_MS
_EPOCH = date(1970, 1, 1)

# 市場の名前と、標準時のUTCとの差(時)と、夏時間の規則
ZONES: dict[str, tuple[int, str | None]] = {
    "tokyo": (9, None),
    "london": (0, "eu"),
    "frankfurt": (1, "eu"),
    "new_york": (-5, "us"),
}

# 為替の決まった時刻(現地の0時からの分)。名前、市場
FIXINGS: dict[str, tuple[str, int]] = {
    # 東京の仲値(9時55分)
    "tokyo_fix": ("tokyo", 9 * 60 + 55),
    # ECBの参照レート(中欧時間14時15分)
    "ecb_fix": ("frankfurt", 14 * 60 + 15),
    # WM/ロイターのロンドンのフィックス(ロンドン16時)
    "london_fix": ("london", 16 * 60),
    # ニューヨークのオプションの期日(ニューヨーク10時)
    "ny_cut": ("new_york", 10 * 60),
    # 日の区切りとスワップの付与(ニューヨーク17時)
    "ny_close": ("new_york", 17 * 60),
}


# {
#   "責務": {"_dst_range": "年の夏時間の始まりと終わりを、UTCのエポックミリ秒で返す"},
#   "処理": [
#     "usは3月の第2日曜と11月の第1日曜の現地2時をUTCにする",
#     "euは3月と10月の最終日曜のUTC1時にする"
#   ],
#   "引数": {"year": "年", "rule": "usかeu", "standard_hours": "標準時のUTCとの差(時)"},
#   "戻り値": {"range": "(始まり, 終わり)。始まりは含み、終わりは含まない"},
#   "エラー": {"ValueError": "規則の名前が違う"}
# }
@lru_cache(maxsize=1024)
def _dst_range(year: int, rule: str, standard_hours: int) -> tuple[int, int]:
    if rule == "us":
        march = date(year, 3, 1)
        start_day = march + timedelta(days=(6 - march.weekday()) % 7 + 7)
        november = date(year, 11, 1)
        end_day = november + timedelta(days=(6 - november.weekday()) % 7)
        start = (start_day - _EPOCH).days * _DAY_MS + (2 - standard_hours) * _HOUR_MS
        # 終わりは夏時間の現地2時(標準時の1時)
        end = (end_day - _EPOCH).days * _DAY_MS + (2 - standard_hours - 1) * _HOUR_MS
        return start, end
    if rule == "eu":
        start_day = _last_sunday(year, 3)
        end_day = _last_sunday(year, 10)
        start = (start_day - _EPOCH).days * _DAY_MS + _HOUR_MS
        end = (end_day - _EPOCH).days * _DAY_MS + _HOUR_MS
        return start, end
    raise ValueError(f"夏時間の規則が違います: {rule}")


# {
#   "責務": {"_last_sunday": "月の最終日曜の日付を返す"},
#   "処理": ["翌月の1日の前日から、日曜までさかのぼる"],
#   "引数": {"year": "年", "month": "月(1から11)"},
#   "戻り値": {"day": "日付"}
# }
def _last_sunday(year: int, month: int) -> date:
    last = date(year, month + 1, 1) - timedelta(days=1)
    return last - timedelta(days=(last.weekday() + 1) % 7)


# {
#   "責務": {"utc_offset_ms": "市場の現地の時刻とUTCの差を、時刻ごとに返す"},
#   "処理": [
#     "標準時の差を全部の行に入れる",
#     "夏時間のある市場は、行の年ごとに切り替えの時刻を求め、範囲の中の行に1時間を足す"
#   ],
#   "引数": {"ts_ms": "UTCのエポックミリ秒(int64の配列)", "zone": "ZONESの名前"},
#   "戻り値": {"offset": "ミリ秒(int64の配列)"},
#   "エラー": {"KeyError": "市場の名前がない"}
# }
def utc_offset_ms(ts_ms: np.ndarray, zone: str) -> np.ndarray:
    standard, rule = ZONES[zone]
    ts = np.asarray(ts_ms, dtype=np.int64)
    offset = np.full(ts.shape, standard * _HOUR_MS, dtype=np.int64)
    if rule is None or ts.size == 0:
        return offset
    years = ts.astype("datetime64[ms]").astype("datetime64[Y]").astype(np.int64) + 1970
    for year in np.unique(years):
        start, end = _dst_range(int(year), rule, standard)
        inside = (years == year) & (ts >= start) & (ts < end)
        offset[inside] += _HOUR_MS
    return offset


# {
#   "責務": {"local_minute": "市場の現地の時刻の、0時からの分を返す"},
#   "処理": ["UTCとの差を足して、1日の中の分にする"],
#   "引数": {"ts_ms": "UTCのエポックミリ秒(int64の配列)", "zone": "ZONESの名前"},
#   "戻り値": {"minute": "0から1439(int64の配列)"}
# }
def local_minute(ts_ms: np.ndarray, zone: str) -> np.ndarray:
    ts = np.asarray(ts_ms, dtype=np.int64)
    return (ts + utc_offset_ms(ts, zone)) % _DAY_MS // _MINUTE_MS


# {
#   "責務": {"local_weekday": "市場の現地の曜日を返す"},
#   "処理": ["現地の日の番号から、月曜を0とする番号を求める"],
#   "引数": {"ts_ms": "UTCのエポックミリ秒(int64の配列)", "zone": "ZONESの名前"},
#   "戻り値": {"weekday": "0が月曜、6が日曜(int64の配列)"}
# }
def local_weekday(ts_ms: np.ndarray, zone: str) -> np.ndarray:
    ts = np.asarray(ts_ms, dtype=np.int64)
    # 1970-01-01は木曜なので、3を足すと月曜が0になる
    return ((ts + utc_offset_ms(ts, zone)) // _DAY_MS + 3) % 7


# {
#   "責務": {"in_local_hours": "時刻が、現地の時刻の範囲の中かを返す"},
#   "処理": ["現地の分が開始以上で終わり未満か調べる。日をまたぐ範囲は、開始の後か終わりの前"],
#   "引数": {
#     "ts_ms": "UTCのエポックミリ秒(int64の配列)", "zone": "ZONESの名前",
#     "start_min": "現地の開始(0時からの分)", "end_min": "現地の終わり(含まない)"
#   },
#   "戻り値": {"inside": "範囲の中ならTrue(boolの配列)"}
# }
def in_local_hours(ts_ms: np.ndarray, zone: str, start_min: int, end_min: int) -> np.ndarray:
    minute = local_minute(ts_ms, zone)
    if start_min < end_min:
        return (minute >= start_min) & (minute < end_min)
    return (minute >= start_min) | (minute < end_min)


# {
#   "責務": {"minutes_to_fixing": "次の決まった時刻までの分を、1日を1とした割合で返す"},
#   "処理": ["現地の分と、決まった時刻の現地の分の差を、1日で割った余りにする"],
#   "引数": {"ts_ms": "UTCのエポックミリ秒(int64の配列)", "name": "FIXINGSの名前"},
#   "戻り値": {"fraction": "0以上1未満(float64の配列)。決まった時刻ちょうどは0"},
#   "エラー": {"KeyError": "名前がない"},
#   "補足": ["夏時間の切り替えの日は、その日だけ1時間の誤差が出ることがあります"]
# }
def minutes_to_fixing(ts_ms: np.ndarray, name: str) -> np.ndarray:
    zone, fixing = FIXINGS[name]
    minute = local_minute(ts_ms, zone)
    return ((fixing - minute) % (24 * 60)) / (24 * 60)


# {
#   "責務": {"fixing_times": "期間の中の、決まった時刻のUTCエポックミリ秒を返す"},
#   "処理": [
#     "期間の現地の日ごとに、決まった時刻の現地の時刻をUTCに直す",
#     "UTCとの差は、その時刻の前後の両方で求めて、現地の時刻が合う方を使う",
#     "土曜と日曜(現地)は除く"
#   ],
#   "引数": {"start_ms": "期間の始め", "end_ms": "期間の終わり(含まない)", "name": "FIXINGSの名前"},
#   "戻り値": {"times": "古い順のUTCエポックミリ秒(int64の配列)"}
# }
def fixing_times(start_ms: int, end_ms: int, name: str) -> np.ndarray:
    zone, fixing = FIXINGS[name]
    first_day = start_ms // _DAY_MS - 1
    last_day = end_ms // _DAY_MS + 1
    days = np.arange(first_day, last_day + 1, dtype=np.int64)
    local = days * _DAY_MS + fixing * _MINUTE_MS
    # 標準時で仮に直し、その時刻の差で直し直す
    standard = ZONES[zone][0] * _HOUR_MS
    guess = local - standard
    utc = local - utc_offset_ms(guess, zone)
    utc = np.where(local_minute(utc, zone) == fixing, utc, guess)
    weekday = (days + 3) % 7
    keep = (weekday < 5) & (utc >= start_ms) & (utc < end_ms)
    return utc[keep]


# 祝日を調べる市場と、holidaysの国の名前
_HOLIDAY_COUNTRIES = {"tokyo": "JP", "new_york": "US", "london": "GB"}


# {
#   "責務": {"local_holiday": "時刻の、市場の現地の日付が祝日かを返す"},
#   "処理": [
#     "現地の日付を求める",
#     "出てくる年の祝日をholidaysで求め(結果は再利用する)、日付が含まれるかを調べる"
#   ],
#   "引数": {"ts_ms": "UTCのエポックミリ秒(int64の配列)", "zone": "tokyo、new_york、london"},
#   "戻り値": {"holiday": "祝日ならTrue(boolの配列)"},
#   "エラー": {"KeyError": "祝日を扱わない市場"},
#   "補足": ["英国はイングランドの祝日です。週末は祝日に含めません"]
# }
def local_holiday(ts_ms: np.ndarray, zone: str) -> np.ndarray:
    country = _HOLIDAY_COUNTRIES[zone]
    ts = np.asarray(ts_ms, dtype=np.int64)
    days = (ts + utc_offset_ms(ts, zone)) // _DAY_MS
    if days.size == 0:
        return np.zeros(ts.shape, dtype=bool)
    years = np.unique(
        (days.astype("datetime64[D]").astype("datetime64[Y]").astype(np.int64)) + 1970
    )
    marked = np.concatenate([_holiday_days(country, int(year)) for year in years])
    return np.isin(days, marked)


# {
#   "責務": {"_holiday_days": "国の1年の祝日を、1970-01-01からの日数で返す"},
#   "引数": {"country": "国の名前", "year": "年"},
#   "戻り値": {"days": "日数(int64の配列)"}
# }
@lru_cache(maxsize=256)
def _holiday_days(country: str, year: int) -> np.ndarray:
    import holidays

    found = holidays.country_holidays(country, years=year)
    return np.array(sorted((day - _EPOCH).days for day in found), dtype=np.int64)
