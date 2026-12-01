# {
#   "責務": {"timing": "日足の特徴を、取引日(日本時間7:00境)に『その朝の7:00までに確定している最新の値』として割り当てる(未来を使わない時間の整合)"},
#   "補足": [
#     "日足の日付Dは現地の日付です。米国の引け(現地16時)は日本時間D+1の5〜6時なので、取引日D+1の開始前に確定します",
#     "日本・アジア・欧州の日足Dは、取引日D(またはD+1の未明)の中で確定するので、取引日の予測には『日付 <= 取引日-1』だけを使います。米国も同じ規則(日付 <= 取引日-1)で統一でき、これが最も安全側です",
#     "週末・祝日は、直前の確定値がそのまま続きます(古さを age で返し、特徴にもできます)"
#   ]
# }
import numpy as np


# {
#   "責務": {"date_to_day": "YYYY-MM-DD の文字列を、取引日の番号(1970-01-01からの日数)にする"},
#   "引数": {"dates": "日付文字列の配列"}, "戻り値": {"days": "整数配列"}
# }
def date_to_day(dates):
    return np.asarray(dates, dtype="datetime64[D]").astype(np.int64)


# {
#   "責務": {"asof_index": "各取引日について、日付が『取引日-lag』以下の最新の観測の位置を返す(無ければ-1)"},
#   "引数": {"obs_days": "観測の日の番号(昇順)", "days": "取引日の番号", "lag": "最低の遅れ(日)。既定1=前日まで"},
#   "戻り値": {"pos": "位置の配列"}
# }
def asof_index(obs_days, days, lag: int = 1):
    obs_days = np.asarray(obs_days)
    return np.searchsorted(obs_days, np.asarray(days) - lag, side="right") - 1


# {
#   "責務": {"asof_value": "観測の値を、取引日の並びへ『前日までの最新値』として割り当てる。age(古さ、日)も返す"},
#   "引数": {"obs_days": "観測の日", "values": "観測の値", "days": "取引日", "lag": "遅れ"},
#   "戻り値": {"out": "値(無ければNaN)", "age": "取引日-観測日(無ければ-1)"}
# }
def asof_value(obs_days, values, days, lag: int = 1):
    pos = asof_index(obs_days, days, lag)
    ok = pos >= 0
    out = np.full(len(days), np.nan)
    age = np.full(len(days), -1, dtype=np.int64)
    out[ok] = np.asarray(values, dtype=float)[pos[ok]]
    age[ok] = np.asarray(days)[ok] - np.asarray(obs_days)[pos[ok]]
    return out, age
