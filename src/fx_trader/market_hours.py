# {
#   "責務": {"market_hours": "取得元ごとに、市場が開いている時刻かを判定する"}
# }
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from functools import lru_cache

from fx_trader.models import MINUTE_MS

_JST_MS = 9 * 3_600_000
_DAY_MIN = 1440
_WEEK_MIN = 7 * _DAY_MIN
# 1970-01-01は木曜。月曜0時を週の起点にするための差(分)
_EPOCH_OFFSET_MIN = 3 * _DAY_MIN

# FXの週末は日本時間の土曜5時から月曜7時まで(公式資料で未確認の初期値)
_FX_CLOSE = 5 * _DAY_MIN + 5 * 60
_FX_OPEN = 7 * 60
# GMOコインの暗号資産は土曜9時から11時がメンテナンス
_CRYPTO_CLOSE = 5 * _DAY_MIN + 9 * 60
_CRYPTO_OPEN = 5 * _DAY_MIN + 11 * 60
# bitFlyerは毎日4時から4時10分がメンテナンス
_BITFLYER_CLOSE = 4 * 60
_BITFLYER_OPEN = 4 * 60 + 10
_HOUR_MS = 3_600_000
_DAY_MS = _DAY_MIN * MINUTE_MS
_EPOCH = date(1970, 1, 1)
# 取引所の開いている分を調べる範囲の上限(日)。1分足の取得できる範囲に合わせる
_SCAN_DAYS = 5


# {
#   "責務": {"load_numpy": "numpyを必要になった時に読み込む"},
#   "処理": ["読み込んで返す"],
#   "引数": {},
#   "戻り値": {"numpy": "numpyモジュール"},
#   "補足": ["記録の常駐は、整数の時刻だけを使い、numpyのメモリを使いません"]
# }
def load_numpy():
    import numpy

    return numpy


# {
#   "責務": {"Exchange": "株式の取引所1つの、取引時間、休み時間、休場、時刻の基準を表す"},
#   "フィールド": {
#     "name": "取引所の名前", "open_min": "開く時刻(現地の0時からの分)",
#     "close_min": "閉じる時刻(現地の0時からの分)",
#     "utc_offset_min": "標準時のUTCとの差(分)",
#     "breaks": "休み時間の(開始, 終了)の分の一覧",
#     "holidays": "休場の現地の日付(YYYY-MM-DD)", "early_closes": "日付ごとの、早く閉じる時刻の分",
#     "us_dst": "米国の夏時間の規則を使うか"
#   },
#   "補足": [
#     "夏時間は、3月の第2日曜の現地2時から11月の第1日曜の現地2時までです",
#     "時刻の変換は、タイムゾーンのデータに頼りません",
#     "時刻の引数は、整数(numpyなしで計算)にも整数の配列にも使えます"
#   ]
# }
@dataclass(frozen=True)
class Exchange:
    name: str
    open_min: int
    close_min: int
    utc_offset_min: int
    breaks: tuple[tuple[int, int], ...] = ()
    holidays: frozenset[str] = frozenset()
    early_closes: Mapping[str, int] = field(default_factory=dict)
    us_dst: bool = False
    _holiday_set: frozenset[int] = field(init=False, repr=False, compare=False)
    _early_by_day: dict[int, int] = field(init=False, repr=False, compare=False)

    # {
    #   "責務": {"__post_init__": "休場と早く閉じる日を、日数にして持つ"},
    #   "処理": ["日付の文字列を日数にする"],
    #   "引数": {},
    #   "戻り値": []
    # }
    def __post_init__(self) -> None:
        object.__setattr__(self, "_holiday_set", frozenset(map(_day_number, self.holidays)))
        early = {_day_number(text): minutes for text, minutes in self.early_closes.items()}
        object.__setattr__(self, "_early_by_day", early)

    # {
    #   "責務": {"offset_ms": "時刻の、現地時間とUTCの差を返す"},
    #   "処理": ["夏時間の規則がなければ標準時の差", "あれば年ごとの切り替えの時刻で選ぶ"],
    #   "引数": {"ts_ms": "UTCのエポックミリ秒(整数か配列)"},
    #   "戻り値": {"offset_ms": "差(ミリ秒。整数か配列)"}
    # }
    def offset_ms(self, ts_ms):
        standard = self.utc_offset_min * MINUTE_MS
        if type(ts_ms) is int:
            if not self.us_dst:
                return standard
            start, end = _us_dst_range(datetime.fromtimestamp(ts_ms // 1000, UTC).year, standard)
            return standard + _HOUR_MS if start <= ts_ms < end else standard
        np = load_numpy()
        values = np.asarray(ts_ms, dtype=np.int64)
        result = np.full(values.shape, standard, dtype=np.int64)
        if self.us_dst:
            years = values.astype("datetime64[ms]").astype("datetime64[Y]").astype(int) + 1970
            for year in np.unique(years).tolist():
                start, end = _us_dst_range(year, standard)
                result[(years == year) & (values >= start) & (values < end)] = standard + _HOUR_MS
        return result.item() if values.ndim == 0 else result

    # {
    #   "責務": {"local_day": "時刻の、現地の日付の番号(1970-01-01からの日数)を返す"},
    #   "処理": ["現地時間にして日で割る"],
    #   "引数": {"ts_ms": "UTCのエポックミリ秒(整数か配列)"},
    #   "戻り値": {"day": "日の番号"}
    # }
    def local_day(self, ts_ms):
        if type(ts_ms) is int:
            return (ts_ms + self.offset_ms(ts_ms)) // _DAY_MS
        return (load_numpy().asarray(ts_ms, dtype="int64") + self.offset_ms(ts_ms)) // _DAY_MS

    # {
    #   "責務": {"is_trading_day": "現地の日が、立会のある日かを返す"},
    #   "処理": ["土曜と日曜と休場を除く"],
    #   "引数": {"day": "日の番号(整数か配列)"},
    #   "戻り値": {"trading": "立会があればTrue(bool。配列も可)"}
    # }
    def is_trading_day(self, day):
        # 1970-01-01は木曜。月曜を0にする
        if type(day) is int:
            return (day + 3) % 7 < 5 and day not in self._holiday_set
        np = load_numpy()
        days = np.asarray(day, dtype=np.int64)
        closed = np.isin(days, np.array(sorted(self._holiday_set), dtype=np.int64))
        result = ((days + 3) % 7 < 5) & ~closed
        return result.item() if days.ndim == 0 else result

    # {
    #   "責務": {"close_min_of": "現地の日の閉じる時刻(分)を返す"},
    #   "処理": ["早く閉じる日ならその時刻、でなければ通常の時刻"],
    #   "引数": {"day": "日の番号(整数か配列)"},
    #   "戻り値": {"minutes": "閉じる時刻の分"}
    # }
    def close_min_of(self, day):
        if type(day) is int:
            return self._early_by_day.get(day, self.close_min)
        np = load_numpy()
        days = np.asarray(day, dtype=np.int64)
        result = np.full(days.shape, self.close_min, dtype=np.int64)
        for early_day, minutes in self._early_by_day.items():
            result[days == early_day] = minutes
        return result.item() if days.ndim == 0 else result

    # {
    #   "責務": {"open_ms": "現地の日の開く時刻のUTCエポックミリ秒を返す"},
    #   "処理": ["現地の日の開く時刻から、その日の差を引く"],
    #   "引数": {"day": "日の番号(整数か配列)"},
    #   "戻り値": {"ms": "UTCエポックミリ秒"}
    # }
    def open_ms(self, day):
        return self._utc_of(day, self.open_min)

    # {
    #   "責務": {"close_ms": "時刻と同じ現地の日の、閉じる時刻のUTCエポックミリ秒を返す"},
    #   "処理": ["現地の日を求め、その日の閉じる時刻をUTCにする"],
    #   "引数": {"ts_ms": "UTCエポックミリ秒(整数か配列)"},
    #   "戻り値": {"ms": "UTCエポックミリ秒"}
    # }
    def close_ms(self, ts_ms):
        return self.close_ms_of_day(self.local_day(ts_ms))

    # {
    #   "責務": {"close_ms_of_day": "現地の日の閉じる時刻のUTCエポックミリ秒を返す"},
    #   "処理": ["その日の閉じる時刻(早く閉じる日を含む)をUTCにする"],
    #   "引数": {"day": "日の番号(整数か配列)"},
    #   "戻り値": {"ms": "UTCエポックミリ秒"}
    # }
    def close_ms_of_day(self, day):
        return self._utc_of(day, self.close_min_of(day))

    # {
    #   "責務": {"_utc_of": "現地の日と分を、UTCエポックミリ秒にする"},
    #   "処理": ["その日の正午の差で変換する。切り替えは現地の2時なので正午の差で足りる"],
    #   "引数": {"day": "日の番号", "minutes": "現地の0時からの分(日と同じ形)"},
    #   "戻り値": {"ms": "UTCエポックミリ秒"}
    # }
    def _utc_of(self, day, minutes):
        shift = 12 * _HOUR_MS - self.utc_offset_min * MINUTE_MS
        if type(day) is int:
            offset = self.offset_ms(day * _DAY_MS + shift)
            return day * _DAY_MS + minutes * MINUTE_MS - offset
        np = load_numpy()
        days = np.asarray(day, dtype=np.int64)
        offset = self.offset_ms(days * _DAY_MS + shift)
        result = days * _DAY_MS + np.asarray(minutes, dtype=np.int64) * MINUTE_MS - offset
        return result.item() if days.ndim == 0 else result

    # {
    #   "責務": {"is_open": "指定の時刻に立会中かを返す"},
    #   "処理": [
    #     "立会のある日か調べる",
    #     "現地の分が開く時刻以上、閉じる時刻未満で、休み時間でないか調べる"
    #   ],
    #   "引数": {"ts_ms": "UTCエポックミリ秒(整数か配列)"},
    #   "戻り値": {"open": "立会中ならTrue(整数ならbool、配列ならbool配列)"}
    # }
    def is_open(self, ts_ms):
        if type(ts_ms) is int:
            local = ts_ms + self.offset_ms(ts_ms)
            day, minute = divmod(local, _DAY_MS)
            minute //= MINUTE_MS
            if not self.open_min <= minute < self.close_min_of(day):
                return False
            if any(start <= minute < end for start, end in self.breaks):
                return False
            return self.is_trading_day(day)
        np = load_numpy()
        values = np.asarray(ts_ms, dtype=np.int64)
        local = values + self.offset_ms(values)
        day = local // _DAY_MS
        minute = local % _DAY_MS // MINUTE_MS
        inside = (minute >= self.open_min) & (minute < self.close_min_of(day))
        for start, end in self.breaks:
            inside &= ~((minute >= start) & (minute < end))
        result = inside & self.is_trading_day(day)
        return result.item() if values.ndim == 0 else result

    # {
    #   "責務": {"opened_between": "期間の中に、立会中の分があるかを返す"},
    #   "処理": ["開始の分から終了まで、5日分までを1分ずつ調べる"],
    #   "引数": {"start_ms": "開始(含む)", "end_ms": "終了(含む)"},
    #   "戻り値": {"opened": "あればTrue"}
    # }
    def opened_between(self, start_ms: int, end_ms: int) -> bool:
        first = max(start_ms - start_ms % MINUTE_MS, end_ms - _SCAN_DAYS * _DAY_MS)
        return any(self.is_open(minute) for minute in range(first, end_ms + 1, MINUTE_MS))


# {
#   "責務": {"is_open": "指定の時刻に取引できるかを返す"},
#   "処理": ["日本時間の週と日の中の分を求める", "取得元ごとの休みと比べる"],
#   "引数": {
#     "source": "取得元", "ts_ms": "UTCのエポックミリ秒", "fx_holidays": "FXの休日(MM-DD)",
#     "exchange": "株式の取得元(yahoo)で使う取引所"
#   },
#   "戻り値": {"open": "開いていればTrue"},
#   "エラー": {"ValueError": "知らない取得元。取引所のない株式の取得元"}
# }
def is_open(
    source: str, ts_ms: int, fx_holidays: Sequence[str], *, exchange: Exchange | None = None
) -> bool:
    if source == "yahoo":
        if exchange is None:
            raise ValueError("yahooは取引所の指定が必要です")
        return exchange.is_open(ts_ms)
    local_min = (ts_ms + _JST_MS) // MINUTE_MS
    week_min = (local_min + _EPOCH_OFFSET_MIN) % _WEEK_MIN
    if source in ("gmo_fx", "histdata"):
        if week_min >= _FX_CLOSE or week_min < _FX_OPEN:
            return False
        return _month_day(local_min // _DAY_MIN) not in fx_holidays
    if source == "gmo_crypto":
        return not _CRYPTO_CLOSE <= week_min < _CRYPTO_OPEN
    if source == "bitflyer":
        return not _BITFLYER_CLOSE <= local_min % _DAY_MIN < _BITFLYER_OPEN
    raise ValueError(f"知らない取得元です: {source}")


# {
#   "責務": {"_month_day": "起点からの日数をMM-DDにする"},
#   "処理": ["日付を計算して整形する。結果は再利用する"],
#   "引数": {"day_number": "1970-01-01からの日数"},
#   "戻り値": {"text": "MM-DD"}
# }
@lru_cache(maxsize=4096)
def _month_day(day_number: int) -> str:
    return (_EPOCH + timedelta(days=day_number)).strftime("%m-%d")


# {
#   "責務": {"_day_number": "YYYY-MM-DDを、1970-01-01からの日数にする"},
#   "処理": ["日付にして起点との差を求める。結果は再利用する"],
#   "引数": {"text": "YYYY-MM-DD"},
#   "戻り値": {"day": "日数"}
# }
@lru_cache(maxsize=1024)
def _day_number(text: str) -> int:
    return (date.fromisoformat(text) - _EPOCH).days


# {
#   "責務": {"_us_dst_range": "米国の夏時間の始まりと終わりをUTCのエポックミリ秒で返す"},
#   "処理": ["3月の第2日曜と11月の第1日曜を求め、現地の2時をUTCにする。結果は再利用する"],
#   "引数": {"year": "年", "standard_ms": "標準時のUTCとの差(ミリ秒)"},
#   "戻り値": {"range": "(始まり, 終わり)。始まりは含み、終わりは含まない"}
# }
@lru_cache(maxsize=256)
def _us_dst_range(year: int, standard_ms: int) -> tuple[int, int]:
    march = date(year, 3, 1)
    second_sunday = march + timedelta(days=(6 - march.weekday()) % 7 + 7)
    november = date(year, 11, 1)
    first_sunday = november + timedelta(days=(6 - november.weekday()) % 7)
    two = 2 * _HOUR_MS
    start = (second_sunday - _EPOCH).days * _DAY_MS + two - standard_ms
    end = (first_sunday - _EPOCH).days * _DAY_MS + two - (standard_ms + _HOUR_MS)
    return start, end
