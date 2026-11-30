# {
#   "責務": {"diagnose_extra": "diagnoseの中だけの追加の特徴を、足から作る"},
#   "補足": [
#     "予測の時刻までの足だけを使います(行の足の位置 pos より後は読みません)",
#     "本番の特徴(features.py)と特徴の版は変えません",
#     "足が欠けて間隔が合わない行は、値を0にします(中立)",
#     "設計は docs/features/diagnose-methods.md です"
#   ]
# }
import numpy as np

from fx_trader.models import MINUTE_MS
from fx_trader.predict.diagnose_frame import Frame

# lagsで見る、予測の時刻から過去へ向かう分(5分、15分、60分、240分、1日)
LAG_MINUTES = (5, 15, 60, 240, 1440)
# lagsの値を切る幅(ATRの倍数)。外れ値でRidgeが振れないようにする
LAG_LIMIT = 10.0
# 値動きの変化を見る窓の長さ(分)
RANGE_MINUTES = 60
_DAY_MS = 86_400_000
_JST_MS = 9 * 3_600_000
# 1970-01-01は木曜日。月曜日を0にする足し算
_THURSDAY = 3


# {
#   "責務": {"_need_series": "足とATRがあることを確かめて返す"},
#   "引数": {"frame": "行"},
#   "戻り値": {"parts": "足、足の位置、ATR(bp)"},
#   "エラー": {"ValueError": "足かATRがない行"}
# }
def _need_series(frame: Frame):
    if frame.series is None or frame.pos is None or frame.atr_bp is None:
        raise ValueError("1分足がない行では、追加の特徴を作れません")
    return frame.series, frame.pos, frame.atr_bp


# {
#   "責務": {"lag_columns": "過去へ向かう複数の時間幅の変化率の並び(ATRで割る)を作る"},
#   "処理": [
#     "現在の終値と、N分前の終値の差を、現在の終値で割ってbpにする",
#     "予測の時刻のATR(bp)で割り、±10で切る",
#     "N分前の足がない、または間隔が合わない行は0にする"
#   ],
#   "引数": {"frame": "足とATRを持つ行"},
#   "戻り値": {"names": "lag_5からlag_1440", "matrix": "行×5列"},
#   "エラー": {"ValueError": "足かATRがない行"}
# }
def lag_columns(frame: Frame) -> tuple[tuple[str, ...], np.ndarray]:
    series, pos, atr_bp = _need_series(frame)
    columns = []
    for minutes in LAG_MINUTES:
        columns.append(_lag(series, pos, atr_bp, minutes))
    return tuple(f"lag_{m}" for m in LAG_MINUTES), np.column_stack(columns)


# {
#   "責務": {"_lag": "N分の変化率をATRで割った1列を作る"},
#   "引数": {"series": "足", "pos": "足の位置", "atr_bp": "ATR(bp)", "minutes": "分"},
#   "戻り値": {"values": "行ごとの値。作れない行は0"}
# }
def _lag(series, pos: np.ndarray, atr_bp: np.ndarray, minutes: int) -> np.ndarray:
    before = pos - minutes
    inside = before >= 0
    safe = np.where(inside, before, 0)
    aligned = inside & (series.ts_ms[pos] - series.ts_ms[safe] == minutes * MINUTE_MS)
    change = (series.close[pos] / series.close[safe] - 1.0) * 1e4
    ratio = np.divide(
        change, atr_bp, out=np.zeros(len(pos)), where=np.isfinite(atr_bp) & (atr_bp > 0)
    )
    return np.where(aligned, np.clip(ratio, -LAG_LIMIT, LAG_LIMIT), 0.0)


# {
#   "責務": {"calendar_columns": "日本時間の時(24)と曜日(7)の one-hot を作る"},
#   "引数": {"frame": "行"},
#   "戻り値": {"names": "hour_00からhour_23、dow_0からdow_6(月曜が0)", "matrix": "行×31列"}
# }
def calendar_columns(frame: Frame) -> tuple[tuple[str, ...], np.ndarray]:
    hour = frame.hour.astype(int)
    day = (frame.ts_ms + _JST_MS) // _DAY_MS
    weekday = ((day + _THURSDAY) % 7).astype(int)
    matrix = np.zeros((len(hour), 31))
    matrix[np.arange(len(hour)), hour] = 1.0
    matrix[np.arange(len(hour)), 24 + weekday] = 1.0
    names = (*(f"hour_{h:02d}" for h in range(24)), *(f"dow_{d}" for d in range(7)))
    return names, matrix


# {
#   "責務": {"range_change_column": "直前60分とその前60分の高安の幅の比の対数(出来高の代わり)"},
#   "処理": ["120本の足から2つの窓の幅を求める", "足が欠けた行と、幅が0の行は0にする"],
#   "引数": {"frame": "足を持つ行"},
#   "戻り値": {"values": "行ごとの値(±3で切る)"},
#   "エラー": {"ValueError": "足がない行"}
# }
def range_change_column(frame: Frame) -> np.ndarray:
    if frame.series is None or frame.pos is None:
        raise ValueError("1分足がない行では、追加の特徴を作れません")
    series, pos = frame.series, frame.pos
    span = 2 * RANGE_MINUTES
    inside = pos >= span - 1
    safe = np.where(inside, pos, span - 1)
    aligned = inside & (
        series.ts_ms[safe] - series.ts_ms[safe - (span - 1)] == (span - 1) * MINUTE_MS
    )
    offsets = np.arange(span)[::-1]
    index = safe[:, None] - offsets[None, :]
    high, low = series.high[index], series.low[index]
    recent = high[:, RANGE_MINUTES:].max(axis=1) - low[:, RANGE_MINUTES:].min(axis=1)
    older = high[:, :RANGE_MINUTES].max(axis=1) - low[:, :RANGE_MINUTES].min(axis=1)
    usable = aligned & (recent > 0) & (older > 0)
    ratio = np.log(np.where(usable, recent, 1.0) / np.where(usable, older, 1.0))
    return np.where(usable, np.clip(ratio, -3.0, 3.0), 0.0)
