# ruff: noqa: E501
# {
#   "責務": {
#     "token_basis": "実物・為替に連動するトークンと元の相場の間の、先行遅行(遅れ別の相互相関)・乖離の収れん・休場の隙間(ギャップ)の予測を測る純粋な計算部品"
#   },
#   "補足": [
#     "未来を使う関数は無い。expanding_forecast は i 番目の予測に i 番目より前の標本だけを使います",
#     "時刻は『UTCのエポック分』の整数配列で渡します。取引の無い分は配列に存在しない(欠けとして扱う)前提です",
#     "設計は docs/features/commodity-tokens.md です"
#   ]
# }
import numpy as np


# {
#   "責務": {"dense": "(分, 値)を、分の連続した配列(欠けはnan)に広げる"},
#   "引数": {"m": "UTC分(昇順・重複なし)", "v": "値", "lo": "配列の先頭の分", "hi": "配列の末尾の分"},
#   "戻り値": {"arr": "長さ hi-lo+1 の配列"}
# }
def dense(m, v, lo: int, hi: int) -> np.ndarray:
    out = np.full(hi - lo + 1, np.nan)
    k = (m >= lo) & (m <= hi)
    out[m[k] - lo] = v[k]
    return out


# {
#   "責務": {"lagged_corr": "2本の収益率の、遅れ別の相関。遅れ k>0 は x が先行(x の時刻 t と y の時刻 t+k)"},
#   "引数": {"x": "収益率(nan可)", "y": "収益率(nan可、同じ格子)", "lags": "遅れ(格子の個数)の並び"},
#   "戻り値": {"corr": "遅れごとの相関(両方が有限の組が30未満ならnan)", "n": "遅れごとの組の数"}
# }
def lagged_corr(x, y, lags) -> tuple[np.ndarray, np.ndarray]:
    x, y = np.asarray(x, float), np.asarray(y, float)
    cs, ns = [], []
    for k in lags:
        k = int(k)
        a, b = (x[: len(x) - k], y[k:]) if k >= 0 else (x[-k:], y[: len(y) + k])
        ok = np.isfinite(a) & np.isfinite(b)
        n = int(ok.sum())
        ns.append(n)
        cs.append(
            float(np.corrcoef(a[ok], b[ok])[0, 1])
            if n >= 30 and a[ok].std() > 0 and b[ok].std() > 0
            else np.nan
        )
    return np.array(cs), np.array(ns)


# {
#   "責務": {"half_life": "乖離の系列を1次の自己回帰で近似し、半減期(格子の個数)を返す"},
#   "引数": {"dev": "乖離の系列(nan可)", "step": "連続した標本だけを使う(隣がnanの組は捨てる)"},
#   "戻り値": {"result": "(自己回帰係数, 半減期)。係数が[0,1)に無ければ半減期はinf"}
# }
def half_life(dev) -> tuple[float, float]:
    d = np.asarray(dev, float)
    a, b = d[:-1], d[1:]
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 30 or a[ok].std() == 0:
        return float("nan"), float("nan")
    phi = float(np.polyfit(a[ok], b[ok], 1)[0])
    return phi, (float(np.log(0.5) / np.log(phi)) if 0 < phi < 1 else float("inf"))


# {
#   "責務": {"wilson_low": "勝ち日数の割合の、95%区間(Wilson)の下限"},
#   "引数": {"k": "勝ち日数", "n": "日数"},
#   "戻り値": {"low": "下限(n=0ならnan)"}
# }
def wilson_low(k: int, n: int) -> float:
    if n <= 0:
        return float("nan")
    z, p = 1.96, k / n
    return float(
        (p + z * z / (2 * n) - z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / (1 + z * z / n)
    )


# {
#   "責務": {"expanding_forecast": "ギャップの予測 beta_i * x_i。beta_i は i より前の標本だけの原点を通る回帰の傾き"},
#   "引数": {"x": "トークンの休場中の動き", "gap": "元の相場のギャップ", "min_n": "予測を始める最小の標本数"},
#   "戻り値": {"pred": "予測(最初のmin_n件はnan)", "beta": "その時点の傾き"}
# }
def expanding_forecast(x, gap, min_n: int = 30) -> tuple[np.ndarray, np.ndarray]:
    x, gap = np.asarray(x, float), np.asarray(gap, float)
    pred = np.full(len(x), np.nan)
    beta = np.full(len(x), np.nan)
    sxy = sxx = 0.0
    for i in range(len(x)):
        if i >= min_n and sxx > 0 and np.isfinite(x[i]):
            beta[i] = sxy / sxx
            pred[i] = beta[i] * x[i]
        if np.isfinite(x[i]) and np.isfinite(gap[i]):
            sxy += x[i] * gap[i]
            sxx += x[i] * x[i]
    return pred, beta


# {
#   "責務": {"gap_events": "分の配列から、隙間(連続した分の間が min_gap 分以上空いた所)を見つける"},
#   "引数": {"m": "元の相場のUTC分(昇順)", "min_gap": "隙間とみなす最小の分数"},
#   "戻り値": {"events": "(閉じる直前の分, 再開の最初の分, 空いた分数)の配列(行ごと)"}
# }
def gap_events(m, min_gap: int = 30) -> np.ndarray:
    m = np.asarray(m, dtype=np.int64)
    d = np.diff(m)
    i = np.where(d >= min_gap)[0]
    return np.stack([m[i], m[i + 1], d[i]], axis=1) if len(i) else np.zeros((0, 3), dtype=np.int64)


# {
#   "責務": {"last_at": "指定の分以前の最後の値を返す。古すぎる(max_stale分より前)ならnan"},
#   "引数": {"m": "UTC分(昇順)", "v": "値", "t": "分(配列可)", "max_stale": "許す古さ(分)"},
#   "戻り値": {"val": "値(配列)"}
# }
def last_at(m, v, t, max_stale: int = 720) -> np.ndarray:
    t = np.atleast_1d(np.asarray(t, dtype=np.int64))
    i = np.searchsorted(m, t, side="right") - 1
    ok = (i >= 0) & (t - m[np.clip(i, 0, None)] <= max_stale)
    out = np.full(len(t), np.nan)
    out[ok] = v[i[ok]]
    return out
