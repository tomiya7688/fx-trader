# {
#   "責務": {
#     "regime": "『今日は荒い日か』を、市場のデータから判定する(流れの成績ではなく、市場の変動・出来高・動きの向きから。その日より前だけを使う)"
#   },
#   "補足": [
#     "判定の材料は、直前の日の実現変動(RV)、直前の日の出来高、直前の日の動きの向き(トレンドか往復か)です",
#     "分位の境目は、過去の日だけから求める(その日の値で境目が動かない)",
#     "場面の番号は 変動の3段階×(トレンド/往復)の6通り。数が足りない間は0(不明)です"
#   ]
# }
import numpy as np

# 日の境界(日本時間7:00)で日に割るための、UTCミリ秒のずれ
_DAY_SHIFT_MS = 2 * 3_600_000
_DAY_MS = 86_400_000


# {
#   "責務": {"daily_features": "等間隔の終値から、取引日ごとの実現変動・出来高・向きの強さを求める"},
#   "処理": [
#     "終値の対数収益を日ごとに二乗和して実現変動を作る",
#     "欠けの多い日（有効な収益の件数が、日の件数の中央値の半分未満）の実現変動を NaN にする",
#     "causal_min_count が真なら、欠けの閾値は、その日までの日だけの中央値から求める（先読みなし）。偽なら全期間の中央値（従来どおり）"
#   ],
#   "引数": {
#     "t0_ms": "最初の足の時刻(UTCミリ秒)", "step_ms": "足の間隔", "close": "終値", "volume": "出来高(任意)",
#     "causal_min_count": "真なら欠けの閾値を、判断の日までの日だけで決める（既定は偽＝従来の全期間）"
#   },
#   "戻り値": {"days": "取引日の番号", "rv": "日の実現変動(対数収益の二乗和の平方根)", "vol": "日の出来高の合計", "eff": "日の向きの強さ=|合計の変化|÷実現変動(1に近いほどトレンド)"}
# }
def daily_features(t0_ms: int, step_ms: int, close, volume=None, causal_min_count: bool = False):
    close = np.asarray(close, dtype=float)
    ok = np.isfinite(close) & (close > 0)
    lc = np.where(ok, np.log(np.where(ok, close, 1.0)), np.nan)
    ret = np.r_[np.nan, np.diff(lc)]
    ts = t0_ms + step_ms * np.arange(len(close))
    day = (ts + _DAY_SHIFT_MS) // _DAY_MS
    ud, inv = np.unique(day, return_inverse=True)
    good = np.isfinite(ret)
    sq = np.bincount(inv[good], ret[good] ** 2, minlength=len(ud))
    net = np.bincount(inv[good], ret[good], minlength=len(ud))
    cnt = np.bincount(inv[good], minlength=len(ud))
    rv = np.sqrt(sq)
    eff = np.where(rv > 0, np.abs(net) / np.where(rv > 0, rv, 1.0), 0.0)
    vol = (
        np.bincount(inv, np.nan_to_num(np.asarray(volume, dtype=float)), minlength=len(ud))
        if volume is not None
        else np.zeros(len(ud))
    )
    if causal_min_count:
        # 日ごとの閾値は、その日までの日の件数の中央値（将来の日の欠けを見ない）
        thr = np.array(
            [
                0.5 * np.median(cnt[: i + 1][cnt[: i + 1] > 0])
                if np.any(cnt[: i + 1] > 0)
                else np.nan
                for i in range(len(cnt))
            ]
        )
        rv[cnt < thr] = np.nan  # 欠けの多い日は不明
    else:
        rv[cnt < 0.5 * np.median(cnt[cnt > 0])] = np.nan  # 欠けの多い日は不明（全期間の中央値）
    return ud, rv, vol, eff


# {
#   "責務": {"causal_labels": "各日の場面を、その日より前の日だけで決める(変動3段階×トレンド/往復)"},
#   "引数": {"rv": "日の実現変動", "eff": "日の向きの強さ", "history": "分位を求める過去の日数", "min_days": "最低の過去の日数"},
#   "戻り値": {"label": "場面の番号(0=不明、1〜6)", "rough": "荒い日(変動が上位3分の1)の真偽"}
# }
def causal_labels(rv, eff, history: int = 365, min_days: int = 60):
    n = len(rv)
    label = np.zeros(n, dtype=int)
    rough = np.zeros(n, dtype=bool)
    for t in range(1, n):
        # t日の場面は、t-1日までの値(直前の日)で決める
        pr = rv[max(0, t - 1 - history) : t]
        pr = pr[np.isfinite(pr)]
        if len(pr) < min_days or not np.isfinite(rv[t - 1]) or not np.isfinite(eff[t - 1]):
            continue
        q1, q2 = np.quantile(pr, [1 / 3, 2 / 3])
        level = 0 if rv[t - 1] <= q1 else (1 if rv[t - 1] <= q2 else 2)
        trend = int(eff[t - 1] >= np.nanmedian(eff[max(0, t - 1 - history) : t]))
        label[t] = 1 + level * 2 + trend
        rough[t] = level == 2
    return label, rough
