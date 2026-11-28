# {
#   "責務": {"sessions": "取引日の区切り、建てない時間帯、全決済の時刻と、時間幅ごとの窓を決める"},
#   "補足": [
#     "時刻はUTCのエポックミリ秒です。予測の時刻は、使う最後の足の開始の1分後です",
#     "取引日は日本時間の7時で区切ります。新しく建てないのは3時から7時の前、全決済は3時30分です",
#     "時間幅の1440は、当日の終わり(次の全決済の時刻)までを表します",
#     "取引日、全決済、建てない時間帯の計算は、配列にも1つの整数にも使えます"
#   ]
# }
import numpy as np

from fx_trader.models import MINUTE_MS

# 当日の終わりまでを表す時間幅(分)
EOD_HORIZON = 1440
# 全決済までの残りがこれ未満の時刻は、当日の終わりまでの予想をしない(分)
EOD_MIN_REMAINING_MIN = 120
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
# 当日の終わりまでの損切りの幅に使う足の分
_EOD_STOP_BASIS_MIN = 240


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
#   "責務": {"prediction_window": "時間幅ごとに、予想する予測の時刻かを判定する"},
#   "処理": [
#     "60分までの時間幅は、全部の時刻を予想する",
#     "長い時間幅は、建てない時間帯を除き、次の全決済までの残りが足りる時刻にする",
#     "必要な残りは、当日の終わりまでは120分、他は時間幅の分にする"
#   ],
#   "引数": {"ts_ms": "予測の時刻のUTCエポックミリ秒(int64)", "horizon_min": "予想の時間幅(分)"},
#   "戻り値": {"window": "予想する時刻ならTrue(bool)"},
#   "補足": ["長い時間幅の正解が、全決済の時刻をまたがないようにします"]
# }
def prediction_window(ts_ms: np.ndarray, horizon_min: int) -> np.ndarray:
    if horizon_min <= _ALL_DAY_MAX_HORIZON_MIN:
        return np.ones(np.shape(ts_ms), dtype=bool)
    minimum = EOD_MIN_REMAINING_MIN if horizon_min == EOD_HORIZON else horizon_min
    enough = next_close_all(ts_ms) - ts_ms >= minimum * MINUTE_MS
    return enough & np.logical_not(no_entry(ts_ms))


# {
#   "責務": {"label_end_ms": "予測の時刻ごとに、正解の終わりの時刻を返す"},
#   "処理": ["当日の終わりまでは次の全決済の時刻、他は時間幅の後の時刻にする"],
#   "引数": {"ts_ms": "予測の時刻のUTCエポックミリ秒(int64)", "horizon_min": "予想の時間幅(分)"},
#   "戻り値": {"end_ms": "正解の終わりのUTCエポックミリ秒"}
# }
def label_end_ms(ts_ms: np.ndarray, horizon_min: int) -> np.ndarray:
    if horizon_min == EOD_HORIZON:
        return next_close_all(ts_ms)
    return ts_ms + horizon_min * MINUTE_MS


# {
#   "責務": {"stop_basis_min": "損切りの幅のATRに使う足の分を返す"},
#   "処理": ["当日の終わりまでは240分、他は時間幅と同じ分にする"],
#   "引数": {"horizon_min": "予想の時間幅(分)"},
#   "戻り値": {"basis_min": "まとめる足の分"},
#   "補足": ["1440分の足はUTCの0時で区切られ、全部の分がそろわないので使いません"]
# }
def stop_basis_min(horizon_min: int) -> int:
    return _EOD_STOP_BASIS_MIN if horizon_min == EOD_HORIZON else horizon_min
