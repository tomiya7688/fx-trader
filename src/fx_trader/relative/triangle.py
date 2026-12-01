# ruff: noqa: E501
# {
#   "責務": {"triangle": "直接のレートと、他のペア経由の合成レートのずれ(三角の乖離)を出し、減衰つきのz得点にする"},
#   "補足": ["乖離 d = lp(a,b) + lp(b,c) - lp(a,c)(対数価格、bp)。ペアの向きは自動で反転する", "z得点の平均・分散は、直前までの指数移動で求める(未来を使わない)"]
# }
import itertools

import numpy as np

from fx_trader.relative.weights import ewm_mean, ewm_var


# {
#   "責務": {"pair_lookup": "通貨の組(x,y)から、ペアの列番号と向き(+1:そのまま、-1:反転)を引く辞書を作る"},
#   "引数": {"base": "基準通貨の番号", "quote": "相手通貨の番号"},
#   "戻り値": {"table": "(x,y)→(列番号, 符号)"}
# }
def pair_lookup(base, quote) -> dict:
    table = {}
    for k, (b, q) in enumerate(zip(base, quote, strict=True)):
        table[(int(b), int(q))] = (k, 1.0)
        table[(int(q), int(b))] = (k, -1.0)
    return table


# {
#   "責務": {"triangles": "存在するペアだけで閉じる三角(a,b,c)の一覧を返す"},
#   "引数": {"base": "基準", "quote": "相手", "n": "通貨数", "must_include": "必ず含む通貨の番号(Noneで全部)"},
#   "戻り値": {"tris": "(a,b,c)の列"}
# }
def triangles(base, quote, n: int, must_include=None) -> list[tuple[int, int, int]]:
    tab = pair_lookup(base, quote)
    out = []
    for a, b, c in itertools.combinations(range(n), 3):
        if must_include is not None and must_include not in (a, b, c):
            continue
        if (a, b) in tab and (b, c) in tab and (a, c) in tab:
            out.append((a, b, c))
    return out


# {
#   "責務": {"triangle_deviation": "三角ごとの乖離の水準(bp)を、時刻ごとに出す"},
#   "引数": {"logp": "(T,P)対数価格", "base": "基準", "quote": "相手", "tris": "三角の列"},
#   "戻り値": {"d": "(T,K)の乖離(bp)", "legs": "三角ごとの(列番号,符号)3つ(乖離>0の時の売り買いの向きに使う)"}
# }
def triangle_deviation(logp, base, quote, tris) -> tuple[np.ndarray, list]:
    tab = pair_lookup(base, quote)
    logp = np.asarray(logp, dtype=float)
    d = np.zeros((logp.shape[0], len(tris)))
    legs = []
    for k, (a, b, c) in enumerate(tris):
        (i1, s1), (i2, s2), (i3, s3) = tab[(a, b)], tab[(b, c)], tab[(a, c)]
        d[:, k] = 1e4 * (s1 * logp[:, i1] + s2 * logp[:, i2] - s3 * logp[:, i3])
        legs.append(((i1, s1), (i2, s2), (i3, -s3)))
    return d, legs


# {
#   "責務": {"deviation_z": "乖離を、直前までの指数移動の平均・標準偏差でz得点にする(時刻tの値は、t-1までで求めた平均・標準偏差を使う)"},
#   "引数": {"d": "(T,K)乖離", "half_life": "半減期(本数)"},
#   "戻り値": {"z": "(T,K)"}
# }
def deviation_z(d, half_life: float) -> np.ndarray:
    m = ewm_mean(d, half_life)
    v = ewm_var(d, half_life)
    m1 = np.vstack([np.full((1, d.shape[1]), np.nan), m[:-1]])
    v1 = np.vstack([np.full((1, d.shape[1]), np.nan), v[:-1]])
    return (d - m1) / np.sqrt(np.where(v1 > 1e-12, v1, np.nan))
