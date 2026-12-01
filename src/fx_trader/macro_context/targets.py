# {
#   "責務": {"targets": "予測する対象(その日の実現変動と3段階の荒さ、流れの日損益)を、取引日の表にそろえる"},
#   "補足": ["荒さの3段階は regime.causal_labels と同じ『直前の日までの365日の3分位』。対象の定義は当日の値、閾値は過去だけ"]
# }
import numpy as np

from fx_trader.integration.regime import daily_features


# {
#   "責務": {"rough_target": "5分足の終値から、取引日ごとの対数実現変動と、荒い日(過去365日の上位3分の1より大きい)・静かな日(下位3分の1)の印を返す"},
#   "引数": {"t0_ms": "最初の足の時刻", "step_ms": "足の間隔", "close": "終値", "history": "閾値を求める過去の日数", "min_days": "最低の過去日数"},
#   "戻り値": {"days": "取引日", "lrv": "対数のRV(欠けはNaN)", "level": "0=不明,1=静か,2=普通,3=荒い(その日の値を過去の閾値と比べた3段階)"}
# }
def rough_target(t0_ms: int, step_ms: int, close, history: int = 365, min_days: int = 90):
    days, rv, _, _ = daily_features(t0_ms, step_ms, close)
    lrv = np.where(rv > 0, np.log(np.where(rv > 0, rv, 1.0)), np.nan)
    level = np.zeros(len(days), dtype=int)
    for t in range(len(days)):
        past = lrv[max(0, t - history) : t]
        past = past[np.isfinite(past)]
        if len(past) < min_days or not np.isfinite(lrv[t]):
            continue
        q1, q2 = np.quantile(past, [1 / 3, 2 / 3])
        level[t] = 1 if lrv[t] <= q1 else (2 if lrv[t] <= q2 else 3)
    return days, lrv, level


# {
#   "責務": {"own_history": "対象自身の過去の荒さの特徴(前日のlog RV、直近5日・20日の平均との差)。取引日tには t-1 までを使う"},
#   "引数": {"lrv": "日ごとのlog RV"}, "戻り値": {"feat": "名前→配列"}
# }
def own_history(lrv):
    x = np.asarray(lrv, dtype=float)
    prev = np.r_[np.nan, x[:-1]]
    m5 = np.full(len(x), np.nan)
    m20 = np.full(len(x), np.nan)
    for t in range(1, len(x)):
        a = x[max(0, t - 5) : t]
        b = x[max(0, t - 20) : t]
        if np.isfinite(a).sum() >= 3:
            m5[t] = np.nanmean(a)
        if np.isfinite(b).sum() >= 10:
            m20[t] = np.nanmean(b)
    return {"own_prev": prev, "own_m5": m5, "own_m20": m20}


# {
#   "責務": {"weekday_dummies": "取引日の曜日(月〜日)を、土日の2つの印にする(暗号資産の週末は別の動きをする)"},
#   "引数": {"days": "取引日"}, "戻り値": {"feat": "名前→配列"}
# }
def weekday_dummies(days):
    wd = (np.asarray(days) + 3) % 7
    return {
        "wd_sat": (wd == 5).astype(float),
        "wd_sun": (wd == 6).astype(float),
        "wd_mon": (wd == 0).astype(float),
    }


# {
#   "責務": {"daily_sum": "日の番号つきの損益(bp)を、取引日の配列へそろえる(無い日はNaN)"},
#   "引数": {"src_days": "流れの日", "pnl": "日損益", "days": "取引日"}, "戻り値": {"v": "日損益。取引の無い日はNaN"}
# }
def daily_sum(src_days, pnl, days):
    out = np.full(len(days), np.nan)
    pos = np.searchsorted(days, src_days)
    ok = (pos < len(days)) & (np.asarray(days)[np.minimum(pos, len(days) - 1)] == src_days)
    out[pos[ok]] = np.asarray(pnl)[ok]
    return out
