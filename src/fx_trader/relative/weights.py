# ruff: noqa: E501
# {
#   "責務": {"weights": "時間減衰(半減期つき)の重みと、未来を使わない指数移動の平均・分散・相関"},
#   "補足": ["半減期の単位は、呼び出し側の足の本数", "ewm_* の時刻tの値は、t以前だけから決まる(shiftは呼び出し側で行う)"]
# }
import numpy as np


# {
#   "責務": {"decay_weights": "経過の長さから、半減期つきの指数の重みを返す"},
#   "引数": {"age": "各標本の経過(新しいほど小さい。0以上)", "half_life": "半減期(同じ単位)。Noneか0以下で全て1"},
#   "戻り値": {"w": "重み(0〜1)"}
# }
def decay_weights(age, half_life) -> np.ndarray:
    age = np.asarray(age, dtype=float)
    if half_life is None or half_life <= 0:
        return np.ones_like(age)
    return 0.5 ** (np.maximum(age, 0.0) / half_life)


# {
#   "責務": {"ewm_mean": "欠損を飛ばす指数移動の平均(時刻tはt以前だけ)"},
#   "引数": {"x": "(T,)または(T,N)", "half_life": "半減期(本数)"},
#   "戻り値": {"m": "同じ形。まだ値が無い所はnan"}
# }
def ewm_mean(x, half_life: float) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    a = 1.0 - 0.5 ** (1.0 / half_life)
    out = np.full(x.shape, np.nan)
    m = np.full(x.shape[1:], np.nan)
    for t in range(x.shape[0]):
        v = x[t]
        ok = ~np.isnan(v)
        m = np.where(ok, np.where(np.isnan(m), v, m + a * (v - m)), m)
        out[t] = m
    return out


# {
#   "責務": {"ewm_var": "指数移動の分散(平均は同じ半減期の指数移動の平均)。時刻tはt以前だけ"},
#   "引数": {"x": "(T,)または(T,N)", "half_life": "半減期(本数)"},
#   "戻り値": {"v": "同じ形"}
# }
def ewm_var(x, half_life: float) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    a = 1.0 - 0.5 ** (1.0 / half_life)
    out = np.full(x.shape, np.nan)
    m = np.full(x.shape[1:], np.nan)
    v = np.full(x.shape[1:], np.nan)
    for t in range(x.shape[0]):
        xt = x[t]
        ok = ~np.isnan(xt)
        first = ok & np.isnan(m)
        d = np.where(ok & ~first, xt - m, 0.0)
        m = np.where(first, xt, np.where(ok, m + a * d, m))
        v = np.where(
            first, 0.0, np.where(ok, (1 - a) * (np.where(np.isnan(v), 0.0, v) + a * d * d), v)
        )
        out[t] = v
    return out


# {
#   "責務": {"decayed_sum": "値を毎本、半減期で減衰させながら足し込む(多時間幅の持ち越し。時刻tはt以前だけ)"},
#   "引数": {"x": "(T,)または(T,N)。nanは0扱い", "half_life": "半減期(本数)"},
#   "戻り値": {"s": "同じ形"}
# }
def decayed_sum(x, half_life: float) -> np.ndarray:
    x = np.nan_to_num(np.asarray(x, dtype=float))
    lam = 0.5 ** (1.0 / half_life)
    out = np.empty_like(x)
    acc = np.zeros(x.shape[1:])
    for t in range(x.shape[0]):
        acc = lam * acc + x[t]
        out[t] = acc
    return out


# {
#   "責務": {"ewm_corr": "2系列の指数移動の相関(時刻tはt以前だけ)"},
#   "引数": {"x": "(T,)", "y": "(T,)", "half_life": "半減期(本数)"},
#   "戻り値": {"c": "(T,) 相関。分散が0の所はnan"}
# }
def ewm_corr(x, y, half_life: float) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    a = 1.0 - 0.5 ** (1.0 / half_life)
    n = len(x)
    out = np.full(n, np.nan)
    mx = my = sxx = syy = sxy = 0.0
    seen = False
    for t in range(n):
        if np.isnan(x[t]) or np.isnan(y[t]):
            out[t] = out[t - 1] if t else np.nan
            continue
        if not seen:
            mx, my, seen = x[t], y[t], True
        else:
            dx, dy = x[t] - mx, y[t] - my
            mx += a * dx
            my += a * dy
            sxx = (1 - a) * (sxx + a * dx * dx)
            syy = (1 - a) * (syy + a * dy * dy)
            sxy = (1 - a) * (sxy + a * dx * dy)
        den = np.sqrt(sxx * syy)
        out[t] = sxy / den if den > 0 else np.nan
    return out
