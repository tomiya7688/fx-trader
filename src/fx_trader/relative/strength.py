# ruff: noqa: E501
# {
#   "責務": {"strength": "全ペアの対数収益 r_pair = s_base - s_quote を、最小二乗(合計0の制約)で通貨ごとの強弱sに分解し、水準・変化・順位・散らばり・減衰つきの持ち越しを出す"},
#   "補足": [
#     "ペアの有無が時刻で違ってもよい(欠けたペアは除いて解く)",
#     "合計0の制約は、最小ノルム解で自動的に満たされる(グラフが連結の時)。1通貨に1本もペアが無い時はその通貨がnan",
#     "窓の変化は、窓の両端の対数価格の差を分解する(線形なので、細かい強弱を足し込んだものと同じ)。時刻tの値はt以前の価格だけを使う"
#   ]
# }
import numpy as np

from fx_trader.relative.weights import decayed_sum

CURRENCIES = ("USD", "EUR", "GBP", "JPY", "AUD", "NZD", "CAD", "CHF")


# {
#   "責務": {"pair_index": "ペアの名前(EURUSDやEUR_USD)を、通貨の番号の組にする"},
#   "引数": {"pairs": "ペア名の列", "currencies": "通貨の並び"},
#   "戻り値": {"base": "基準通貨の番号の配列", "quote": "相手通貨の番号の配列"}
# }
def pair_index(pairs, currencies=CURRENCIES) -> tuple[np.ndarray, np.ndarray]:
    pos = {c: i for i, c in enumerate(currencies)}
    base, quote = [], []
    for p in pairs:
        s = p.replace("_", "").replace("/", "").upper()
        base.append(pos[s[:3]])
        quote.append(pos[s[3:6]])
    return np.array(base), np.array(quote)


# {
#   "責務": {"design_matrix": "ペア×通貨の計画行列(基準が+1、相手が-1)を作る"},
#   "引数": {"base": "基準通貨の番号", "quote": "相手通貨の番号", "n": "通貨の数"},
#   "戻り値": {"A": "(P,n)の行列"}
# }
def design_matrix(base, quote, n: int) -> np.ndarray:
    a = np.zeros((len(base), n))
    a[np.arange(len(base)), base] = 1.0
    a[np.arange(len(base)), quote] = -1.0
    return a


# {
#   "責務": {"solve_strength": "対数収益の行列を、通貨の強弱へ分解する(重みつき最小二乗、合計0)"},
#   "引数": {"r": "(T,P)の対数収益。nan可", "base": "基準通貨の番号", "quote": "相手通貨の番号", "n": "通貨の数", "pair_w": "ペアの重み(P,)。Noneで均等"},
#   "戻り値": {"s": "(T,n)の強弱。観測が無い通貨はnan", "resid": "(T,P)の残差(r - (s_base - s_quote))。欠けはnan"}
# }
def solve_strength(r, base, quote, n: int, pair_w=None) -> tuple[np.ndarray, np.ndarray]:
    r = np.asarray(r, dtype=float)
    base, quote = np.asarray(base), np.asarray(quote)
    t_len, p_len = r.shape
    w = np.ones(p_len) if pair_w is None else np.asarray(pair_w, dtype=float)
    a_full = design_matrix(base, quote, n)
    s = np.full((t_len, n), np.nan)
    resid = np.full((t_len, p_len), np.nan)
    mask = ~np.isnan(r)
    keys, inv = np.unique(np.packbits(mask, axis=1), axis=0, return_inverse=True)
    inv = inv.ravel()
    for k in range(len(keys)):
        rows = np.where(inv == k)[0]
        m = mask[rows[0]]
        if not m.any():
            continue
        sw = np.sqrt(w[m])[:, None]
        a = a_full[m] * sw
        sol = np.linalg.pinv(a) @ (np.nan_to_num(r[np.ix_(rows, np.where(m)[0])]).T * sw)
        sol = sol.T
        covered = (a_full[m] != 0).any(axis=0)
        sol[:, ~covered] = np.nan
        s[rows] = sol
        fit = np.nan_to_num(sol) @ a_full[m].T
        resid[np.ix_(rows, np.where(m)[0])] = r[np.ix_(rows, np.where(m)[0])] - fit
    return s, resid


# {
#   "責務": {"rank_scores": "各行の値を、強い順に[-1,+1]へ写す順位の得点にする(最強が+1、最弱が-1。nanはnan)"},
#   "引数": {"x": "(T,n)"},
#   "戻り値": {"score": "同じ形"}
# }
def rank_scores(x) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    out = np.full(x.shape, np.nan)
    ok = ~np.isnan(x)
    cnt = ok.sum(axis=1)
    order = np.argsort(np.where(ok, x, -np.inf), axis=1)
    rk = np.empty_like(order)
    np.put_along_axis(rk, order, np.arange(x.shape[1])[None, :].repeat(x.shape[0], 0), axis=1)
    # nanは最小側に並ぶので、有効数nだけ上の順位へ詰め直す
    pos = rk - (x.shape[1] - cnt)[:, None]
    good = ok & (cnt[:, None] > 1)
    out[good] = (2.0 * pos[good] / (np.repeat(cnt, x.shape[1]).reshape(x.shape)[good] - 1)) - 1.0
    return out


# {
#   "責務": {"strength_changes": "窓ごとの強弱の変化(窓の両端の対数価格の差を分解)と、順位・散らばりを出す"},
#   "引数": {"logp": "(T,P)の対数価格(等間隔の格子、欠けは直前値で埋めた後)", "base": "基準", "quote": "相手", "n": "通貨数", "windows": "窓の本数の列", "rows": "値を出す行の番号の配列(Noneで全行)", "pair_w": "ペアの重み"},
#   "戻り値": {"out": "辞書。change[w]=(R,n)、rank[w]=(R,n)、disp[w]=(R,)、resid[w]=(R,P)"}
# }
def strength_changes(logp, base, quote, n, windows, rows=None, pair_w=None) -> dict:
    logp = np.asarray(logp, dtype=float)
    rows = np.arange(logp.shape[0]) if rows is None else np.asarray(rows)
    out = {"change": {}, "rank": {}, "disp": {}, "resid": {}}
    for w in windows:
        prev = rows - w
        ok = prev >= 0
        d = np.full((len(rows), logp.shape[1]), np.nan)
        d[ok] = logp[rows[ok]] - logp[prev[ok]]
        s, res = solve_strength(d, base, quote, n, pair_w)
        out["change"][w] = s
        out["rank"][w] = rank_scores(s)
        out["disp"][w] = np.nanstd(s, axis=1)
        out["resid"][w] = res
    return out


# {
#   "責務": {"decayed_strength": "毎本の強弱を、複数の半減期で減衰させながら足し込んだ持ち越し(水準)を出す"},
#   "引数": {"s": "(T,n)の毎本の強弱", "half_lives": "半減期(本数)の列"},
#   "戻り値": {"out": "半減期→(T,n)の辞書"}
# }
def decayed_strength(s, half_lives) -> dict:
    return {h: decayed_sum(s, h) for h in half_lives}
