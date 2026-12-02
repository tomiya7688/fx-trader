"""FXの時刻の流れ(NYの17時、ロンドン16時のフィックス、東京の仲値)を、夏時間を考慮した現地時刻から作る。

日本時間の固定の時刻で書くと、米・英の夏時間の切り替えで1時間ずれる(docs/features/fx-pro-review.md D1)。
米と英は夏時間の切り替えの日が違い、3月と10〜11月に数週間ずれる。
"""

import datetime as dt
from zoneinfo import ZoneInfo

NY = ZoneInfo("America/New_York")
LONDON = ZoneInfo("Europe/London")
JST = ZoneInfo("Asia/Tokyo")


# {
#   "責務": {"_local_to_utc": "現地の日付と時刻から、UTCの時刻を作る"},
#   "処理": ["現地のタイムゾーンで時刻を作り、UTCへ変換する(夏時間は zoneinfo が判定)"],
#   "引数": {"day": "現地の日付", "hour": "現地の時", "minute": "現地の分", "tz": "タイムゾーン"},
#   "戻り値": ["UTCのdatetime"]
# }
def _local_to_utc(day: dt.date, hour: int, minute: int, tz: ZoneInfo) -> dt.datetime:
    return dt.datetime(day.year, day.month, day.day, hour, minute, tzinfo=tz).astimezone(dt.UTC)


# {
#   "責務": {"ny_close_utc": "その日(NYの日付)のNY17時(FXの1日の区切り、スワップの付与)のUTC時刻を返す"},
#   "引数": {"day": "NYの日付"},
#   "戻り値": ["UTCのdatetime。冬はUTC22時、夏はUTC21時"]
# }
def ny_close_utc(day: dt.date) -> dt.datetime:
    return _local_to_utc(day, 17, 0, NY)


# {
#   "責務": {"london_fix_utc": "その日(ロンドンの日付)のロンドン16時のフィックスのUTC時刻を返す"},
#   "引数": {"day": "ロンドンの日付"},
#   "戻り値": ["UTCのdatetime。冬はUTC16時、夏はUTC15時"]
# }
def london_fix_utc(day: dt.date) -> dt.datetime:
    return _local_to_utc(day, 16, 0, LONDON)


# {
#   "責務": {"tokyo_fix_utc": "その日の東京の仲値(日本時間9時55分)のUTC時刻を返す"},
#   "引数": {"day": "東京の日付"},
#   "戻り値": ["UTCのdatetime(日本は夏時間なし)。UTC0時55分"]
# }
def tokyo_fix_utc(day: dt.date) -> dt.datetime:
    return _local_to_utc(day, 9, 55, JST)


# {
#   "責務": {"jst_hour": "UTCの時刻を、日本時間の「時」(0〜23)にして返す"},
#   "引数": {"ts": "タイムゾーン付きのdatetime"},
#   "戻り値": ["日本時間の時"]
# }
def jst_hour(ts: dt.datetime) -> int:
    return ts.astimezone(JST).hour
