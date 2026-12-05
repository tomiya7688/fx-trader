# {
#   "責務": {"regime_alloc": "流れの得意な局面と不得意な局面を、前の日までの成績で配分に使う部品"},
#   "補足": [
#     "行は暦の連続した日です。局面の列は整数で、0は不明です。不明の日は基準(Fu)の重みを使います",
#     "版と合否は docs/features/regime-allocation.md にあります"
#   ]
# }
import numpy as np
import pandas as pd

WIN = 250  # 基準の平均を取る行数
MINP = 60  # 基準で重みを持つための稼働日
REGIME_WIN = 500  # 同じ局面の成績を探す暦の行数
REGIME_MIN = 30  # 局面の成績を使うための稼働日
SHRINK = 60  # 全体の平均へ縮める強さ(日数)
VARIANTS = ("V1", "V2", "V3")


# {
#   "責務": {"group_stats": "各日について、同じ局面だった過去の日の、流れごとの合計と稼働日数を返す"},
#   "処理": ["局面ごとに累積和を作る", "直前のwindow行(その日を含まない)の差を取る"],
#   "引数": {"m": "日×流れの損益(欠けは非数)", "label": "日ごとの局面", "window": "さかのぼる行数"},
#   "戻り値": {"total": "日×流れの合計", "count": "日×流れの稼働日数"}
# }
def group_stats(m, label, window: int = REGIME_WIN):
    m = np.asarray(m, dtype=float)
    label = np.asarray(label)
    active = np.isfinite(m)
    value = np.where(active, m, 0.0)
    total = np.zeros(m.shape)
    count = np.zeros(m.shape, dtype=np.int64)
    n = len(m)
    start = np.maximum(np.arange(n) - window, 0)
    for g in np.unique(label):
        rows = np.nonzero(label == g)[0]
        mine = (label == g)[:, None]
        for source, out in ((value, total), (active, count)):
            acc = np.zeros((n + 1, m.shape[1]), dtype=out.dtype)
            np.cumsum(np.where(mine, source, 0), axis=0, out=acc[1:], dtype=out.dtype)
            out[rows] = acc[rows] - acc[start[rows]]
    return total, count


# {
#   "責務": {"overall_mean": "直近の行の、稼働日だけの平均を、その日を含めずに返す"},
#   "引数": {"m": "日×流れの損益"},
#   "戻り値": {"mean": "日×流れの平均(稼働日が足りない所は非数)"}
# }
def overall_mean(m):
    return pd.DataFrame(m).rolling(WIN, min_periods=MINP).mean().shift(1).to_numpy()


# {
#   "責務": {"weights": "版ごとの重みと、損益を割る分母を返す"},
#   "処理": [
#     "基準(Fu)は直近の平均の正の部分",
#     "V1は同じ局面の平均の正の部分、V2は全体の平均へ縮めた値の正の部分",
#     "V3は基準の重みから不得意な流れを外し、分母は基準のままにして外した分を現金にする",
#     "局面が不明の日は基準と同じにする"
#   ],
#   "引数": {"kind": "Fu、V1、V2、V3", "m": "日×流れの損益", "label": "日ごとの局面",
#            "mean": "overall_meanの控え(省くと計算)", "stats": "group_statsの控え(省くと計算)",
#            "min_days": "V1とV3で局面の成績を使う稼働日の下限"},
#   "戻り値": {"w": "日×流れの重み(建てない日と流れは0)", "denom": "日ごとの分母"},
#   "エラー": ["未知の版はValueError"]
# }
def weights(kind: str, m, label, mean=None, stats=None, min_days: int = REGIME_MIN):
    m = np.asarray(m, dtype=float)
    label = np.asarray(label)
    active = np.isfinite(m)
    mean = overall_mean(m) if mean is None else mean
    base = np.where(active, np.nan_to_num(np.clip(mean, 0.0, None)), 0.0)
    if kind == "Fu":
        return base, base.sum(axis=1)
    if kind not in VARIANTS:
        raise ValueError(f"未知の版です: {kind}")
    total, count = group_stats(m, label) if stats is None else stats
    regime = total / np.maximum(count, 1)
    unknown = label == 0
    if kind == "V3":
        bad = (count >= min_days) & (regime <= 0.0) & ~unknown[:, None]
        return np.where(bad, 0.0, base), base.sum(axis=1)
    if kind == "V1":
        score = np.where(count >= min_days, np.clip(regime, 0.0, None), 0.0)
    else:
        score = np.clip((total + SHRINK * mean) / (count + SHRINK), 0.0, None)
        score = np.nan_to_num(score)
    w = np.where(unknown[:, None], base, np.where(active, score, 0.0))
    return w, w.sum(axis=1)


# {
#   "責務": {"portfolio": "重みと分母から、日ごとの損益を返す(建てない日は0)"},
#   "引数": {"m": "日×流れの損益", "w": "重み", "denom": "分母"},
#   "戻り値": {"pnl": "日ごとの損益"}
# }
def portfolio(m, w, denom):
    gross = (w * np.nan_to_num(np.asarray(m, dtype=float))).sum(axis=1)
    return np.divide(gross, denom, out=np.zeros(len(gross)), where=denom > 0)


# {
#   "責務": {"sharpe": "日の損益の、年率にしないシャープを返す"},
#   "引数": {"x": "日の損益"},
#   "戻り値": {"value": "平均÷標準偏差。標準偏差が0なら0"}
# }
def sharpe(x) -> float:
    x = np.asarray(x, dtype=float)
    sd = x.std(ddof=1)
    return float(x.mean() / sd) if sd > 0 else 0.0


# {
#   "責務": {"tercile_labels": "各日を、前の日までの値の3段階(1=低、2=中、3=高)にする"},
#   "引数": {"value": "日ごとの値(欠けは非数)", "history": "分位を取る過去の日数", "min_days": "最低の過去の日数"},
#   "戻り値": {"label": "日ごとの段階(0=不明)"}
# }
def tercile_labels(value, history: int = 250, min_days: int = 60):
    value = np.asarray(value, dtype=float)
    label = np.zeros(len(value), dtype=int)
    for t in range(1, len(value)):
        past = value[max(0, t - history) : t]
        past = past[np.isfinite(past)]
        if len(past) < min_days or not np.isfinite(value[t - 1]):
            continue
        low, high = np.quantile(past, [1 / 3, 2 / 3])
        label[t] = 1 if value[t - 1] <= low else (2 if value[t - 1] <= high else 3)
    return label


# {
#   "責務": {"weekend_labels": "日番号を平日(1)と週末(2)にする"},
#   "引数": {"days": "日番号"},
#   "戻り値": {"label": "1=平日、2=土日"}
# }
def weekend_labels(days):
    return np.where((np.asarray(days) + 3) % 7 >= 5, 2, 1)


# {
#   "責務": {"null_shifts": "帰無の円環のずれを引く"},
#   "処理": ["両端からmin_shift日以上離す", "折り返しの前後で曜日が実物と重ならないよう7の倍数を除く"],
#   "引数": {"length": "ずらす区間の行数", "count": "引く数", "seed": "乱数の種", "min_shift": "最小のずれ"},
#   "戻り値": {"shifts": "ずれの配列"}
# }
def null_shifts(length: int, count: int, seed: int, min_shift: int = 60):
    s = np.arange(min_shift, length - min_shift + 1)
    s = s[(s % 7 != 0) & ((length - s) % 7 != 0)]
    return np.random.default_rng(seed).choice(s, size=count)


# {
#   "責務": {"p_values": "帰無から、版ごとの確率と、全部の版の最大で調整した確率を返す"},
#   "引数": {"observed": "版ごとの実データの差", "null": "回数×版の帰無の差"},
#   "戻り値": {"raw": "版ごとの片側の確率", "adjusted": "最大値で調整した確率"}
# }
def p_values(observed, null):
    observed = np.asarray(observed, dtype=float)
    null = np.asarray(null, dtype=float)
    n = len(null)
    raw = (1 + (null >= observed).sum(axis=0)) / (1 + n)
    adjusted = (1 + (null.max(axis=1)[:, None] >= observed).sum(axis=0)) / (1 + n)
    return raw, adjusted
