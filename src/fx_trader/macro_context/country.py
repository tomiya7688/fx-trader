# {
#   "責務": {"country": "国・通貨ごとの大型株(または国の指数)の収益が、通貨・暗号資産の収益を先行/説明するかを、全件走査する部品(相関・遅れ相関・Granger・前半後半・イベント)"},
#   "補足": [
#     "日付(現地の日)で並べます。閉まる順は 東京→香港→ロンドン→NY。通貨・暗号資産の日足は日付の終わり(UTC)の値なので、同じ日付の株(アジア・欧州・米国)の引けは通貨の日足の終値より前です。ただし取引日に使う予測は『株の日付<=取引日-1』だけ(遅れ1)で、同じ日付の関係は『説明』の目安に留めます",
#     "多重検定はBenjamini-Hochbergで補正します"
#   ]
# }
import numpy as np
from scipy import stats


# {
#   "責務": {"ret_by_date": "終値の系列を、日付→対数収益の辞書にする"},
#   "引数": {"days": "日の番号", "close": "終値"}, "戻り値": {"series": "(日の番号, 収益)"}
# }
def ret_by_date(days, close):
    c = np.asarray(close, dtype=float)
    r = np.r_[np.nan, np.diff(np.log(np.where(c > 0, c, np.nan)))]
    return np.asarray(days), r


# {
#   "責務": {"pair_arrays": "株の収益xと通貨の収益yを、カレンダー日で合わせ、x(t-lag)とy(t)の組を返す。lagは暦の日数ではなく『取引のあった直前の観測』の遅れ(lag=1: 前の観測日のxと、その次の日のy)"},
#   "引数": {"sx": "(日, 収益)", "sy": "(日, 収益)", "lag": "0=同じ日付, 1=xはyの日付より前の最新"},
#   "戻り値": {"x": "x", "y": "y", "d": "yの日"}
# }
def pair_arrays(sx, sy, lag: int = 1):
    dx, rx = sx
    dy, ry = sy
    pos = np.searchsorted(dx, dy - lag, side="right") - 1 if lag else np.searchsorted(dx, dy)
    ok = pos >= 0
    if not lag:
        ok &= (pos < len(dx)) & (dx[np.minimum(pos, len(dx) - 1)] == dy)
    pos = np.clip(pos, 0, len(dx) - 1)
    x = rx[pos]
    m = ok & np.isfinite(x) & np.isfinite(ry)
    return x[m], ry[m], dy[m]


# {
#   "責務": {"granger_p": "yの自分の過去p期に、xの(すでに1観測遅らせて合わせた)当期から過去p期を足すと予測が良くなるかのF検定のp値"},
#   "引数": {"x": "x", "y": "y", "p": "遅れの数"}, "戻り値": {"p": "p値(標本不足はNaN)"}
# }
def granger_p(x, y, p: int = 3):
    n = len(y)
    if n < 10 * p + 30:
        return float("nan")
    Y = y[p:]
    own = np.column_stack([y[p - k - 1 : n - k - 1] for k in range(p)] + [np.ones(n - p)])
    full = np.column_stack([own] + [x[p - k : n - k] for k in range(p)])
    rss0 = np.sum((Y - own @ np.linalg.lstsq(own, Y, rcond=None)[0]) ** 2)
    rss1 = np.sum((Y - full @ np.linalg.lstsq(full, Y, rcond=None)[0]) ** 2)
    df2 = len(Y) - full.shape[1]
    F = ((rss0 - rss1) / p) / (rss1 / df2)
    return float(stats.f.sf(F, p, df2))


# {
#   "責務": {"bh": "Benjamini-Hochbergの補正後p値(q値)"},
#   "引数": {"p": "p値の配列(NaN可)"}, "戻り値": {"q": "q値"}
# }
def bh(p):
    p = np.asarray(p, dtype=float)
    q = np.full(len(p), np.nan)
    ok = np.where(np.isfinite(p))[0]
    if not len(ok):
        return q
    o = ok[np.argsort(p[ok])]
    m = len(o)
    adj = p[o] * m / (np.arange(m) + 1)
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    q[o] = np.minimum(adj, 1.0)
    return q


# {
#   "責務": {"lag_table": "1組(株→通貨)について、遅れ0・1の相関とp値、逆向き(通貨→株の翌観測)の相関、Granger p、前半・後半・直近365日の遅れ1の相関を出す"},
#   "引数": {"sx": "株の(日,収益)", "sy": "通貨の(日,収益)"}, "戻り値": {"row": "辞書(標本不足ならNone)"}
# }
def lag_table(sx, sy):
    x1, y1, d1 = pair_arrays(sx, sy, 1)
    if len(x1) < 300:
        return None
    x0, y0, _ = pair_arrays(sx, sy, 0)
    xr, yr, _ = pair_arrays(sy, sx, 1)
    c0 = stats.pearsonr(x0, y0) if len(x0) > 100 else (np.nan, np.nan)
    c1 = stats.pearsonr(x1, y1)
    cr = stats.pearsonr(xr, yr) if len(xr) > 100 else (np.nan, np.nan)
    h = len(x1) // 2
    last = d1 >= d1[-1] - 365
    cc = lambda a, b: float(np.corrcoef(a, b)[0, 1]) if len(a) > 30 else float("nan")  # noqa: E731
    return {"n": int(len(x1)), "c0": float(c0[0]), "c1": float(c1[0]), "p1": float(c1[1]), "crev": float(cr[0]), "prev": float(cr[1]),
            "granger_p": granger_p(x1, y1), "c1_h1": cc(x1[:h], y1[:h]), "c1_h2": cc(x1[h:], y1[h:]), "c1_r365": cc(x1[last], y1[last])}  # fmt: skip


# {
#   "責務": {"event_effect": "株の大きな動きの日(その株の過去250日の標準偏差の3倍超)の翌観測の通貨の収益について、(a)動きの大きさ(絶対値)が通常日より大きいか、(b)株の向きに沿った収益の平均、を並べ替え検定で測る"},
#   "引数": {"sx": "株の(日,収益)", "sy": "通貨の(日,収益)", "runs": "並べ替えの回数"},
#   "戻り値": {"row": "辞書(事象が少なければNone)"}
# }
def event_effect(sx, sy, runs: int = 2000, seed: int = 0):
    dx, rx = sx
    sd = np.array(
        [np.nanstd(rx[max(0, i - 250) : i]) if i > 60 else np.nan for i in range(len(rx))]
    )
    ev = np.isfinite(sd) & (np.abs(rx) > 3 * sd) & (np.abs(rx) > 0.04)
    x, y, d = pair_arrays(
        (dx, np.where(ev, rx, np.nan)), sy, 1
    )  # 事象日の翌観測のyだけ(NaNは除かれる)
    x_all, y_all, _ = pair_arrays(sx, sy, 1)
    if len(y) < 15:
        return None
    rng = np.random.default_rng(seed)
    base_abs = np.abs(y_all).mean()
    obs_abs = np.abs(y).mean()
    sgn = float((np.sign(x) * y).mean())
    ca = cs = 0
    for _ in range(runs):
        idx = rng.integers(0, len(y_all), len(y))
        ca += np.abs(y_all[idx]).mean() >= obs_abs
        cs += abs((np.sign(x_all[idx]) * y_all[idx]).mean()) >= abs(sgn)
    return {
        "events": int(len(y)),
        "abs_ratio": float(obs_abs / base_abs),
        "p_abs": (ca + 1) / (runs + 1),
        "signed_mean": sgn,
        "p_signed": (cs + 1) / (runs + 1),
    }
