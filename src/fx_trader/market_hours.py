# {
#   "責務": {"market_hours": "取得元ごとに、市場が開いている時刻かを判定する"}
# }
from collections.abc import Sequence
from datetime import date, timedelta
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


# {
#   "責務": {"is_open": "指定の時刻に取引できるかを返す"},
#   "処理": ["日本時間の週と日の中の分を求める", "取得元ごとの休みと比べる"],
#   "引数": {"source": "取得元", "ts_ms": "UTCのエポックミリ秒", "fx_holidays": "FXの休日(MM-DD)"},
#   "戻り値": {"open": "開いていればTrue"},
#   "エラー": {"ValueError": "知らない取得元"}
# }
def is_open(source: str, ts_ms: int, fx_holidays: Sequence[str]) -> bool:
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
    return (date(1970, 1, 1) + timedelta(days=day_number)).strftime("%m-%d")
