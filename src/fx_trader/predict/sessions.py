# {
#   "責務": {"sessions": "取引日の区切り、建てない時間帯、全決済の時刻と、時間幅ごとの窓を決める"},
#   "補足": [
#     "時刻はUTCのエポックミリ秒です。予測の時刻は、使う最後の足の開始の1分後です",
#     "取引日は日本時間の7時で区切ります。新しく建てないのは3時から7時の前、全決済は3時30分です",
#     "時間幅の1440は、当日の終わり(次の全決済の時刻)までを表します",
#     "時間幅の11440は1日後で、24時間後に決済します。3時30分の全決済では閉じません",
#     "FXの1日後の決済は、週末と休日の閉じた時間にしません",
#     "1日後の時刻の決まりは、市場の種類(fxかcrypto)で変わります",
#     "取引日、全決済、建てない時間帯、1日後の時刻の計算は、配列にも1つの整数にも使えます"
#   ]
# }
import math

import numpy as np

from fx_trader.models import MINUTE_MS

# 当日の終わりまでを表す時間幅(分)
EOD_HORIZON = 1440
# 全決済までの残りがこれ未満の時刻は、当日の終わりまでの予想をしない(分)
EOD_MIN_REMAINING_MIN = 120
# 1日後の時間幅。10000に持つ分を足して、「日の初めに建てる」を表す
DAY_HORIZON = 11440
# 1日後の建玉を持つ最長の分
DAY_HOLD_MIN = 1440
# 市場の種類ごとの日の初め(日本時間の0時からの分)
DAY_START_JST_MIN = {"fx": 540, "crypto": 420}
# 決済までの残りがこれ未満の時刻は、1日後の予想をしない(分)
DAY_MIN_REMAINING_MIN = 120
# 市場の種類がcryptoになる取引先。他の取引先はfx
CRYPTO_VENUES = ("gmo_crypto", "bitflyer")
# FXの休日(日本時間のMM-DD)。config/default.tomlのfx_holidaysと同じ値(テストで一致を確かめる)
FX_HOLIDAYS = ("01-01", "12-25")
# 休日を、月×100+日の数にした値
_HOLIDAY_NUMBERS = tuple(int(text.replace("-", "")) for text in FX_HOLIDAYS)
# 市場の区分と、1日後の時刻の決まりに使う市場の種類の対応
_MARKET_KINDS = {"fx": "fx", "crypto_margin": "crypto", "crypto_spot": "crypto"}
# 曜日の番号。月曜が0
_TUESDAY = 1
_FRIDAY = 4
_SATURDAY = 5
# 日本時間の7時で区切るためのずれ。日本時間はUTCより9時間先なので、UTCに2時間を足して日にする
TRADING_DAY_SHIFT_MS = 2 * 3_600_000
_HOUR_MS = 3_600_000
_DAY_MS = 24 * _HOUR_MS
_JST_MS = 9 * _HOUR_MS
# 新しく建てない時間帯(日本時間の0時からの時間)
_NO_ENTRY_FROM_MS = 3 * _HOUR_MS
_NO_ENTRY_UNTIL_MS = 7 * _HOUR_MS
# 建玉をすべて決済する時刻(日本時間の3時30分)
_CLOSE_ALL_MS = 3 * _HOUR_MS + 30 * MINUTE_MS
# この分までの時間幅は、時刻の窓を付けず、全部の時刻で予想する
_ALL_DAY_MAX_HORIZON_MIN = 60
# 当日の終わりまでと1日後の損切りの幅に使う足の分
_LONG_STOP_BASIS_MIN = 240


# {
#   "責務": {"trading_day": "時刻を、日本時間の7時で区切る取引日の番号にする"},
#   "処理": ["時刻をずらして、1日の長さで割る"],
#   "引数": {"ts_ms": "UTCのエポックミリ秒(int64の配列か整数)"},
#   "戻り値": {"day": "順に並ぶ日の番号(int64)"}
# }
def trading_day(ts_ms: np.ndarray) -> np.ndarray:
    return (ts_ms + TRADING_DAY_SHIFT_MS) // _DAY_MS


# {
#   "責務": {"next_close_all": "指定の時刻より後の、最初の日本時間3時30分を返す"},
#   "処理": ["同じ日の3時30分を求め、時刻以前なら翌日にする"],
#   "引数": {"ts_ms": "UTCのエポックミリ秒(int64の配列か整数)"},
#   "戻り値": {"close_ms": "全決済の時刻のUTCエポックミリ秒"}
# }
def next_close_all(ts_ms: np.ndarray) -> np.ndarray:
    local = ts_ms + _JST_MS
    close_local = local - local % _DAY_MS + _CLOSE_ALL_MS
    return close_local + _DAY_MS * (close_local <= local) - _JST_MS


# {
#   "責務": {"no_entry": "新しく建てない時間帯かを判定する"},
#   "処理": ["日本時間の時刻が3時から7時の前かを調べる"],
#   "引数": {"ts_ms": "UTCのエポックミリ秒(int64の配列か整数)"},
#   "戻り値": {"closed": "建てない時間帯ならTrue"}
# }
def no_entry(ts_ms: np.ndarray) -> np.ndarray:
    local = (ts_ms + _JST_MS) % _DAY_MS
    return (local >= _NO_ENTRY_FROM_MS) & (local < _NO_ENTRY_UNTIL_MS)


# {
#   "責務": {"is_day_horizon": "日の初めに建てて1日持つ時間幅かを判定する"},
#   "処理": ["1日後の時間幅と同じかを調べる"],
#   "引数": {"horizon_min": "予想の時間幅(分)"},
#   "戻り値": {"is_day": "1日後ならTrue"}
# }
def is_day_horizon(horizon_min: int) -> bool:
    return horizon_min == DAY_HORIZON


# {
#   "責務": {"hold_minutes": "時間幅の建玉を持つ最長の分を返す"},
#   "処理": ["1日後は1440分、他は時間幅の分にする"],
#   "引数": {"horizon_min": "予想の時間幅(分)"},
#   "戻り値": {"minutes": "分"}
# }
def hold_minutes(horizon_min: int) -> int:
    return DAY_HOLD_MIN if is_day_horizon(horizon_min) else horizon_min


# {
#   "責務": {"market_kind": "市場の区分から、1日後の時刻の決まりに使う市場の種類を返す"},
#   "処理": ["証拠金と現物の暗号資産はcryptoにまとめる"],
#   "引数": {"market_class": "fx、crypto_margin、crypto_spotのどれか"},
#   "戻り値": {"market": "fxかcrypto"},
#   "エラー": {"ValueError": "知らない区分"}
# }
def market_kind(market_class: str) -> str:
    if market_class not in _MARKET_KINDS:
        raise ValueError(f"知らない市場の区分です: {market_class}")
    return _MARKET_KINDS[market_class]


# {
#   "責務": {"venue_market": "入力の取引先の市場の種類を返す"},
#   "処理": ["暗号資産の取引先はcrypto、他はfxにする"],
#   "引数": {"venue": "入力の取引先(取得元)"},
#   "戻り値": {"market": "fxかcrypto"}
# }
def venue_market(venue: str) -> str:
    return "crypto" if venue in CRYPTO_VENUES else "fx"


# {
#   "責務": {"venue_class": "取引先と銘柄の区分(fx、crypto_margin、crypto_spot)を返す"},
#   "処理": [
#     "gmo_cryptoは_JPYで終わる銘柄を証拠金、他を現物にする",
#     "bitflyerはFX_で始まる銘柄を証拠金、他を現物にする",
#     "それ以外の取引先はfxにする"
#   ],
#   "引数": {"venue": "取引先(取得元)", "symbol": "取引先の銘柄"},
#   "戻り値": {"name": "区分"}
# }
def venue_class(venue: str, symbol: str) -> str:
    if venue == "gmo_crypto":
        margin = symbol.endswith("_JPY")
    elif venue == "bitflyer":
        margin = symbol.startswith("FX_")
    else:
        return "fx"
    return "crypto_margin" if margin else "crypto_spot"


# {
#   "責務": {"day_boundaries": "建玉を持つ間に越えた、取引日の区切り(日本時間7時)を返す"},
#   "処理": ["建てた時刻より後の最初の区切りから、決済の時刻以前の区切りまでを並べる"],
#   "引数": {"entry_ms": "約定した足の開始", "exit_ms": "決済の時刻"},
#   "戻り値": {"boundaries": "区切りのUTCエポックミリ秒(古い順)"},
#   "補足": [
#     "区切りの時刻に決済した場合は越えたと数え、区切りの時刻に建てた場合は数えません"
#   ]
# }
def day_boundaries(entry_ms: int, exit_ms: int) -> list[int]:
    first = (int(trading_day(entry_ms)) + 1) * _DAY_MS - TRADING_DAY_SHIFT_MS
    return list(range(first, exit_ms + 1, _DAY_MS))


# {
#   "責務": {"weekday": "日本時間の曜日の番号を返す"},
#   "処理": ["日本時間の日の番号から、月曜を0とする番号を求める"],
#   "引数": {"ts_ms": "UTCのエポックミリ秒(int64の配列か整数)"},
#   "戻り値": {"weekday": "0が月曜、6が日曜"}
# }
def weekday(ts_ms: np.ndarray) -> np.ndarray:
    # 1970-01-01は木曜なので、3を足すと月曜が0になる
    return ((ts_ms + _JST_MS) // _DAY_MS + 3) % 7


# {
#   "責務": {"day_start": "予測の時刻が、日の初めかを判定する"},
#   "処理": ["日本時間の0時からの時間が、市場の種類の日の初めと同じかを調べる"],
#   "引数": {"ts_ms": "予測の時刻のUTCエポックミリ秒(int64の配列か整数)", "market": "fxかcrypto"},
#   "戻り値": {"is_start": "日の初めならTrue"},
#   "エラー": {"ValueError": "市場の種類がfxでもcryptoでもない"}
# }
def day_start(ts_ms: np.ndarray, market: str) -> np.ndarray:
    _require_market(market)
    return (ts_ms + _JST_MS) % _DAY_MS == DAY_START_JST_MIN[market] * MINUTE_MS


# {
#   "責務": {"day_exit_ms": "予測の時刻ごとに、1日後の建玉の決済の時刻を返す"},
#   "処理": [
#     "予測の時刻の24時間後にする",
#     "FXは、24時間後の日本時間が土曜か日曜なら、週末の前の最後の全決済より後にしない",
#     "最後の全決済は予測の時刻より後の最初の全決済で、それが金曜ならその次の土曜の分にする",
#     "FXは、その時刻の日本時間の日付が休日なら、休日の前の最後の全決済にする",
#     "その全決済が予測の時刻より前なら、予測の時刻にする(持てる時間がない)"
#   ],
#   "引数": {"ts_ms": "予測の時刻のUTCエポックミリ秒(int64の配列か整数)", "market": "fxかcrypto"},
#   "戻り値": {"exit_ms": "決済の時刻のUTCエポックミリ秒"},
#   "エラー": {"ValueError": "市場の種類がfxでもcryptoでもない"},
#   "補足": [
#     "金曜の3時30分より前の予測で、24時間後が土曜3時30分より前なら、24時間後に決済します",
#     "休日で決済の時刻が予測の時刻になる行は、予想の窓の外になり、正解も作りません",
#     "暗号資産は曜日と休日で変えません"
#   ]
# }
def day_exit_ms(ts_ms: np.ndarray, market: str | None) -> np.ndarray:
    _require_market(market)
    exit_ms = ts_ms + DAY_HOLD_MIN * MINUTE_MS
    if market == "crypto":
        return exit_ms
    close_ms = next_close_all(ts_ms)
    # 金曜の全決済の後も市場は開いているので、週末の前の最後は次の土曜の全決済
    close_ms = close_ms + _DAY_MS * (weekday(close_ms) == _FRIDAY)
    weekend = weekday(exit_ms) >= _SATURDAY
    exit_ms = np.where(weekend, np.minimum(exit_ms, close_ms), exit_ms)
    holiday = _holiday(exit_ms)
    if np.any(holiday):
        before = np.maximum(_close_all_before_holiday(exit_ms), ts_ms)
        exit_ms = np.where(holiday, before, exit_ms)
    # [()]は、整数を渡した場合の0次元の配列を値にする
    return exit_ms[()]


# {
#   "責務": {"forced_exit_ms": "建玉を時間で閉じる最初の時刻を返す"},
#   "処理": [
#     "1日後は、約定の足の開始の1分前を予測の時刻として、1日後の決済の時刻にする",
#     "他は、次の全決済と時間幅の期限の早い方にする"
#   ],
#   "引数": {
#     "entry_ms": "約定した足の開始のUTCエポックミリ秒", "horizon_min": "予想の時間幅(分)",
#     "market": "fxかcrypto。1日後の場合だけ使う。他の時間幅はNoneでよい"
#   },
#   "戻り値": {"exit_ms": "時刻"},
#   "エラー": {"ValueError": "1日後で、市場の種類がfxでもcryptoでもない"}
# }
def forced_exit_ms(entry_ms: int, horizon_min: int, market: str | None) -> int:
    if is_day_horizon(horizon_min):
        return int(day_exit_ms(entry_ms - MINUTE_MS, market))
    return int(min(next_close_all(entry_ms), entry_ms + horizon_min * MINUTE_MS))


# {
#   "責務": {"prediction_window": "時間幅ごとに、予想する予測の時刻かを判定する"},
#   "処理": [
#     "60分までの時間幅は、全部の時刻を予想する",
#     "長い時間幅は、建てない時間帯を除き、次の全決済までの残りが足りる時刻にする",
#     "必要な残りは、当日の終わりまでは120分、他は時間幅の分にする",
#     "1日後は、建てない時間帯を除き、1日後の決済までの残りが120分以上の時刻にする"
#   ],
#   "引数": {
#     "ts_ms": "予測の時刻のUTCエポックミリ秒(int64)", "horizon_min": "予想の時間幅(分)",
#     "market": "fxかcrypto。1日後の場合は必ず指定する"
#   },
#   "戻り値": {"window": "予想する時刻ならTrue(bool)"},
#   "エラー": {"ValueError": "1日後で、市場の種類の指定がない"},
#   "補足": ["1日後を除く長い時間幅の正解は、全決済の時刻をまたがないようにします"]
# }
def prediction_window(
    ts_ms: np.ndarray, horizon_min: int, *, market: str | None = None
) -> np.ndarray:
    if is_day_horizon(horizon_min):
        enough = day_exit_ms(ts_ms, market) - ts_ms >= DAY_MIN_REMAINING_MIN * MINUTE_MS
        return enough & np.logical_not(no_entry(ts_ms))
    if horizon_min <= _ALL_DAY_MAX_HORIZON_MIN:
        return np.ones(np.shape(ts_ms), dtype=bool)
    minimum = EOD_MIN_REMAINING_MIN if horizon_min == EOD_HORIZON else horizon_min
    enough = next_close_all(ts_ms) - ts_ms >= minimum * MINUTE_MS
    return enough & np.logical_not(no_entry(ts_ms))


# {
#   "責務": {"label_end_ms": "予測の時刻ごとに、正解の終わりの時刻を返す"},
#   "処理": [
#     "当日の終わりまでは次の全決済の時刻、1日後は1日後の決済の時刻にする",
#     "他は時間幅の後の時刻にする"
#   ],
#   "引数": {
#     "ts_ms": "予測の時刻のUTCエポックミリ秒(int64)", "horizon_min": "予想の時間幅(分)",
#     "market": "fxかcrypto。1日後の場合は必ず指定する"
#   },
#   "戻り値": {"end_ms": "正解の終わりのUTCエポックミリ秒"},
#   "エラー": {"ValueError": "1日後で、市場の種類の指定がない"}
# }
def label_end_ms(ts_ms: np.ndarray, horizon_min: int, *, market: str | None = None) -> np.ndarray:
    if is_day_horizon(horizon_min):
        return day_exit_ms(ts_ms, market)
    if horizon_min == EOD_HORIZON:
        return next_close_all(ts_ms)
    return ts_ms + horizon_min * MINUTE_MS


# {
#   "責務": {"stop_basis_min": "損切りの幅のATRに使う足の分を返す"},
#   "処理": ["当日の終わりまでと1日後は240分、他は時間幅と同じ分にする"],
#   "引数": {"horizon_min": "予想の時間幅(分)"},
#   "戻り値": {"basis_min": "まとめる足の分"},
#   "補足": ["1440分の足はUTCの0時で区切られ、全部の分がそろわないので使いません"]
# }
def stop_basis_min(horizon_min: int) -> int:
    if horizon_min == EOD_HORIZON or is_day_horizon(horizon_min):
        return _LONG_STOP_BASIS_MIN
    return horizon_min


# {
#   "責務": {"stop_scale": "損切りの幅に掛ける倍率を返す"},
#   "処理": [
#     "1日後は、持つ分とATRの足の分の比の平方根にする(値動きの幅は時間の平方根で広がる)",
#     "他は1にする"
#   ],
#   "引数": {"horizon_min": "予想の時間幅(分)"},
#   "戻り値": {"scale": "倍率"}
# }
def stop_scale(horizon_min: int) -> float:
    if is_day_horizon(horizon_min):
        return math.sqrt(DAY_HOLD_MIN / _LONG_STOP_BASIS_MIN)
    return 1.0


# {
#   "責務": {"_holiday": "日本時間の日付が、FXの休日かを判定する"},
#   "処理": ["日本時間の日の番号から月と日を求めて、休日の表と比べる"],
#   "引数": {"ts_ms": "UTCのエポックミリ秒(int64の配列か整数)"},
#   "戻り値": {"holiday": "休日ならTrue"}
# }
def _holiday(ts_ms: np.ndarray) -> np.ndarray:
    days = np.asarray((ts_ms + _JST_MS) // _DAY_MS).astype("datetime64[D]")
    months = days.astype("datetime64[M]")
    number = (months.astype(np.int64) % 12 + 1) * 100 + (days - months).astype(np.int64) + 1
    return np.isin(number, _HOLIDAY_NUMBERS)


# {
#   "責務": {"_close_all_before_holiday": "指定の時刻の日より前で、最後の全決済の時刻を返す"},
#   "処理": [
#     "前の日の3時30分から順にさかのぼる",
#     "市場が開いている3時30分(火曜から土曜で、休日でない日)で止める"
#   ],
#   "引数": {"ts_ms": "UTCのエポックミリ秒(int64の配列か整数)"},
#   "戻り値": {"close_ms": "全決済の時刻のUTCエポックミリ秒"},
#   "補足": ["日曜と月曜の3時30分は、週末で市場が閉じています"]
# }
def _close_all_before_holiday(ts_ms: np.ndarray) -> np.ndarray:
    local = ts_ms + _JST_MS
    close_ms = local - local % _DAY_MS - _DAY_MS + _CLOSE_ALL_MS - _JST_MS
    while True:
        day = weekday(close_ms)
        closed = (day < _TUESDAY) | (day > _SATURDAY) | _holiday(close_ms)
        if not np.any(closed):
            return close_ms
        close_ms = close_ms - _DAY_MS * closed


# {
#   "責務": {"_require_market": "日の初めを決めている市場の種類が指定されたことを確かめる"},
#   "処理": ["市場の種類が、日の初めの表にあるか調べる"],
#   "引数": {"market": "市場の種類"},
#   "戻り値": [],
#   "エラー": {"ValueError": "fxでもcryptoでもない。指定がない場合を含む"}
# }
def _require_market(market: str | None) -> None:
    if market not in DAY_START_JST_MIN:
        raise ValueError(f"1日後の時刻には市場の種類(fxかcrypto)が必要です: {market!r}")
