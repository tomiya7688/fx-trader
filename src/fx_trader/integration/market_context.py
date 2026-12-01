# {
#   "責務": {
#     "market_context": "市場側の場面(BTCの荒さ、ドル円の荒さ、指標日、曜日)を日ごとの整数にそろえ、統合器の場面(context)へ渡す部品"
#   },
#   "補足": [
#     "日の番号は、日本時間7:00を境にした取引日の番号(streams.trading_day)です",
#     "荒さは regime.causal_labels と同じく、その日より前の日だけで決めます。指標日は予定が事前に分かるので、その日の値を使えます",
#     "複数の場面は combine_context で1つの整数にします(0は『どれか不明』)。統合器の ctx・hier は整数を比べるだけなので、組の数が増えるほど各組の日数が減る点に注意します"
#   ]
# }
import numpy as np

from fx_trader.integration.regime import causal_labels, daily_features
from fx_trader.integration.streams import trading_day


# {
#   "責務": {"event_flags": "指標発表(予定の時刻)から、取引日ごとに『当日・前日・翌日』の印を作る"},
#   "引数": {"event_ts_ms": "指標のUTCミリ秒の配列", "days": "判定したい取引日の番号"},
#   "戻り値": {"flags": "(当日, 前日, 翌日)の真偽配列の組。いずれも len(days)"}
# }
def event_flags(event_ts_ms, days):
    ev = np.unique(trading_day(np.asarray(event_ts_ms, dtype=np.int64)))
    days = np.asarray(days)
    on = np.isin(days, ev)
    before = np.isin(days + 1, ev) & ~on
    after = np.isin(days - 1, ev) & ~on
    return on, before, after


# {
#   "責務": {"event_context": "指標の影響を3値にする(0=通常、1=指標日、2=前日または翌日)"},
#   "引数": {"event_ts_ms": "指標のUTCミリ秒", "days": "取引日の番号"},
#   "戻り値": {"label": "長さlen(days)の整数(0〜2)"}
# }
def event_context(event_ts_ms, days):
    on, before, after = event_flags(event_ts_ms, days)
    return np.where(on, 1, np.where(before | after, 2, 0)).astype(int)


# {
#   "責務": {"weekday_of": "取引日の番号から、曜日(月=0〜日=6)を返す。取引日は日本時間7:00始まりなので、その日付の曜日"},
#   "引数": {"days": "取引日の番号"}, "戻り値": {"wd": "曜日の整数"}
# }
def weekday_of(days):
    return (np.asarray(days) + 3) % 7


# {
#   "責務": {"rough_context": "5分足などの終値から、その日の荒さ(前日までで決めた3段階)を、日の番号つきで返す"},
#   "引数": {"t0_ms": "最初の足の時刻", "step_ms": "足の間隔", "close": "終値", "volume": "出来高(任意)"},
#   "戻り値": {"days": "日の番号", "level": "荒さ(0=不明、1=静か、2=普通、3=荒い)", "label6": "causal_labelsの6場面(0=不明)"}
# }
def rough_context(t0_ms, step_ms, close, volume=None):
    days, rv, _, eff = daily_features(t0_ms, step_ms, close, volume)
    label6, _ = causal_labels(rv, eff)
    level = np.where(label6 == 0, 0, (label6 - 1) // 2 + 1)
    return days, level.astype(int), label6


# {
#   "責務": {"align": "場面の配列(日の番号つき)を、別の日の並びへそろえる(無い日は0)"},
#   "引数": {"src_days": "元の日の番号", "src_label": "元の場面", "days": "合わせ先の日の番号"},
#   "戻り値": {"label": "合わせ先の場面"}
# }
def align(src_days, src_label, days):
    out = np.zeros(len(days), dtype=int)
    pos = np.searchsorted(src_days, days)
    ok = (pos < len(src_days)) & (np.asarray(src_days)[np.minimum(pos, len(src_days) - 1)] == days)
    out[ok] = np.asarray(src_label)[pos[ok]]
    return out


# {
#   "責務": {"combine_context": "複数の場面(小さな整数)を、1つの整数の組にする。どれかが0(不明)なら全体も0"},
#   "引数": {"labels": "同じ長さの整数配列(0以上)", "sizes": "各場面の取りうる値の数(0を除く、1始まりのものは値の最大)"},
#   "戻り値": {"label": "0=不明、1以上=組の番号"}
# }
def combine_context(labels, sizes):
    out = np.zeros(len(labels[0]), dtype=np.int64)
    unknown = np.zeros(len(labels[0]), dtype=bool)
    for lab, size in zip(labels, sizes, strict=True):
        lab = np.asarray(lab)
        unknown |= lab < 0
        out = out * (size + 1) + np.clip(lab, 0, size)
    out = out + 1
    out[unknown] = 0
    return out.astype(int)
