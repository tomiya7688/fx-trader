# ruff: noqa: E501
"""新しい他の手法・第2弾(新しく集めたデータ用)の測定部品。1秒格子の約定の買い売りの側の価格で、実コストの流れを作る。"""

from __future__ import annotations

import numpy as np
from numba import njit


# {
#   "責務": {"dense_from_sparse": "約定のある秒だけの疎な配列を、開始時刻t0(秒)からn秒の密な格子に載せる(約定の無い秒はNaN/0)"},
#   "引数": {"t": "約定のある秒(unix秒)", "vals": "同じ長さの値の配列", "t0": "格子の開始(unix秒)", "n": "格子の長さ(秒)", "fill": "欠けの値(既定NaN)"},
#   "戻り値": {"arr": "長さnの配列"}
# }
def dense_from_sparse(t, vals, t0: int, n: int, fill: float = np.nan) -> np.ndarray:
    arr = np.full(n, fill, dtype=np.float64)
    i = np.asarray(t, dtype=np.int64) - t0
    ok = (i >= 0) & (i < n)
    arr[i[ok]] = np.asarray(vals, dtype=np.float64)[ok]
    return arr


# {
#   "責務": {"next_valid": "各位置i以後で最初に値のある位置とその値を返す(買い・売りの約定の側の価格の『次の約定』を引くため)"},
#   "引数": {"x": "値の配列(約定の無い所はNaN)"},
#   "戻り値": {"idx": "次の有効な位置(無ければ巨大値)", "px": "その値(無ければNaN)"}
# }
@njit(cache=True)
def next_valid(x):
    n = len(x)
    idx = np.empty(n, dtype=np.int64)
    px = np.empty(n)
    nxt = np.int64(1 << 60)
    val = np.nan
    for i in range(n - 1, -1, -1):
        if x[i] == x[i]:
            nxt = i
            val = x[i]
        idx[i] = nxt
        px[i] = val
    return idx, px


# {
#   "責務": {"sided_trades": "合図の位置から、買い売りの側の約定価格で入り・出る取引を重ならないように作る(買いは買い手主導の約定価格で入り、売り手主導の約定価格で出る)"},
#   "処理": ["合図iからdelay秒後以降の最初の約定で入る(待ちがmaxwait秒を超えたら見送り)", "入りからhold秒後以降の最初の反対側の約定で出る", "建玉中の合図は捨てる"],
#   "引数": {"idx": "合図の位置(昇順)", "direction": "+1買い/-1売り", "bi/bp": "次の買い手主導の約定の位置と価格", "si/sp": "同じく売り手主導", "hold": "保有秒", "delay": "合図から入りまでの秒", "maxwait": "約定待ちの上限秒"},
#   "戻り値": {"entry": "入りの位置", "pnl": "費用前の損益(bp、スプレッドは約定の側で含まれる)"},
#   "補足": "スプレッドは側の価格に入っているので二重に引かない。手数料は呼び出し側で引く"
# }
@njit(cache=True)
def sided_trades(idx, direction, bi, bp, si, sp, hold, delay, maxwait):
    n = len(bi)
    ent = np.empty(len(idx), dtype=np.int64)
    pnl = np.empty(len(idx))
    k = 0
    free = -1
    for j in range(len(idx)):
        i = idx[j]
        if i < free:
            continue
        a = i + delay
        if a >= n:
            break
        if direction[j] > 0:
            ea, pa = bi[a], bp[a]
        else:
            ea, pa = si[a], sp[a]
        if ea - a > maxwait or ea >= n or not pa > 0:
            continue
        b = ea + hold
        if b >= n:
            break
        if direction[j] > 0:
            eb, pb = si[b], sp[b]
        else:
            eb, pb = bi[b], bp[b]
        if eb - b > maxwait or eb >= n or not pb > 0:
            continue
        ent[k] = ea
        pnl[k] = direction[j] * (pb / pa - 1.0) * 1e4
        k += 1
        free = eb
    return ent[:k], pnl[:k]


# {
#   "責務": {"maker_trades": "指値(板の最良気配)で入るメイカー型の取引。逆張りの合図で最良気配に置き、価格が指値を『またいで』約定した時だけ入り、保有後に反対側の約定価格で出る"},
#   "処理": ["買い(direction>0)は、合図時点の売り手主導の最後の価格(最良買い気配の近似)に指値を置く", "その後wait秒の間に、売り手主導の約定価格が指値より厳密に安くなった時だけ約定(待ち行列の先頭でない保守的な条件)", "約定のhold秒後以降の最初の反対側の約定価格で成行で出る"],
#   "引数": {"idx": "合図の位置", "direction": "+1買い/-1売り", "bid": "各秒の最後の売り手主導の価格(ffill)", "ask": "同じく買い手主導", "sell_min/buy_max": "各秒の売り手主導の最安・買い手主導の最高の約定価格(約定の無い秒NaN)", "bi/bp/si/sp": "次の約定", "hold/wait/maxwait": "保有・指値の有効・出の待ちの上限(秒)"},
#   "戻り値": {"entry": "約定の位置", "pnl": "費用前の損益(bp)"},
#   "補足": "約定の無かった指値は損益0ではなく取引なし。入りのスプレッドは払わず、出のスプレッドは払う"
# }
@njit(cache=True)
def maker_trades(idx, direction, bid, ask, sell_min, buy_max, bi, bp, si, sp, hold, wait, maxwait):
    n = len(bid)
    ent = np.empty(len(idx), dtype=np.int64)
    pnl = np.empty(len(idx))
    k = 0
    free = -1
    for j in range(len(idx)):
        i = idx[j]
        if i < free or i + wait + hold + maxwait + 2 >= n:
            continue
        if direction[j] > 0:
            lim = bid[i]
        else:
            lim = ask[i]
        if not lim > 0:
            continue
        fill = -1
        for t in range(i + 1, i + wait + 1):
            if direction[j] > 0:
                if sell_min[t] == sell_min[t] and sell_min[t] < lim:
                    fill = t
                    break
            else:
                if buy_max[t] == buy_max[t] and buy_max[t] > lim:
                    fill = t
                    break
        if fill < 0:
            continue
        b = fill + hold
        if direction[j] > 0:
            eb, pb = si[b], sp[b]
        else:
            eb, pb = bi[b], bp[b]
        if eb - b > maxwait or eb >= n or not pb > 0:
            continue
        ent[k] = fill
        if direction[j] > 0:
            pnl[k] = (pb / lim - 1.0) * 1e4
        else:
            pnl[k] = (lim / pb - 1.0) * 1e4
        k += 1
        free = eb
    return ent[:k], pnl[:k]


# {
#   "責務": {"rolling_mean": "先頭が欠けのない配列の、直前w個(その時点を含む)の移動平均。欠けは前の値で埋めてから計算する"},
#   "引数": {"x": "値の配列", "w": "窓の長さ"},
#   "戻り値": {"m": "移動平均(最初のw個は窓が短い平均)"}
# }
def rolling_mean(x, w: int) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    c = np.cumsum(np.insert(x, 0, 0.0))
    i = np.arange(1, len(x) + 1)
    lo = np.maximum(i - w, 0)
    return (c[i] - c[lo]) / (i - lo)


# {
#   "責務": {"rolling_sum": "直前w個(その時点を含む)の合計。欠けは0として扱う"},
#   "引数": {"x": "値の配列", "w": "窓の長さ"},
#   "戻り値": {"s": "移動合計"}
# }
def rolling_sum(x, w: int) -> np.ndarray:
    x = np.nan_to_num(np.asarray(x, dtype=np.float64))
    c = np.cumsum(np.insert(x, 0, 0.0))
    i = np.arange(1, len(x) + 1)
    return c[i] - c[np.maximum(i - w, 0)]


# {
#   "責務": {"ffill": "NaNを直前の値で埋める(先頭のNaNは残る)"},
#   "引数": {"x": "値の配列"},
#   "戻り値": {"y": "埋めた配列"}
# }
def ffill(x) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    ok = x == x
    i = np.where(ok, np.arange(len(x)), 0)
    np.maximum.accumulate(i, out=i)
    y = x[i]
    y[: np.argmax(ok)] = np.nan if ok.any() else np.nan
    return y


# {
#   "責務": {"cross_events": "合図の連続を『境界を越えた最初の1点』にする(閾値を超え続ける間は最初だけ取り、次の取引の候補を減らす)"},
#   "引数": {"cond": "真偽の配列", "gap": "同じ向きの合図を再び取るまでの最小間隔(秒)"},
#   "戻り値": {"idx": "合図の位置"}
# }
def cross_events(cond, gap: int = 1) -> np.ndarray:
    cond = np.asarray(cond, dtype=bool)
    idx = np.flatnonzero(cond & ~np.r_[False, cond[:-1]])
    if gap <= 1 or len(idx) == 0:
        return idx
    keep = [idx[0]]
    for i in idx[1:]:
        if i - keep[-1] >= gap:
            keep.append(i)
    return np.asarray(keep, dtype=np.int64)


# {
#   "責務": {"deflated_sharpe": "試した数による割引をかけたシャープ(DSR、Bailey・Lopez de Prado)の確率を返す。値が大きいほど、試行の最大値を上回る本物らしさが高い"},
#   "処理": ["試行したシャープの分散から、n_trials本の最大の期待値SR0を出す", "標本の歪度・尖度で補正した標準誤差で、(SR-SR0)をzにして正規の累積確率にする"],
#   "引数": {"pnl": "日の損益の配列", "n_trials": "試した流れの数", "sr_var": "試した流れの日シャープの分散"},
#   "戻り値": {"dsr": "0〜1の確率。標本が5日未満ならNaN"}
# }
def deflated_sharpe(pnl, n_trials: int, sr_var: float) -> float:
    from math import sqrt

    from scipy.stats import kurtosis, norm, skew

    x = np.asarray(pnl, dtype=float)
    t = len(x)
    if t < 5 or x.std(ddof=1) == 0:
        return float("nan")
    sr = x.mean() / x.std(ddof=1)
    g = 0.5772156649
    # 試行が1つ以下なら選択による割引は無いので、基準のシャープは0(max(n,2)で2本分の割引を入れない)
    if n_trials <= 1:
        sr0 = 0.0
    else:
        sr0 = sqrt(max(sr_var, 1e-12)) * (
            (1 - g) * norm.ppf(1 - 1.0 / n_trials) + g * norm.ppf(1 - 1.0 / (n_trials * np.e))
        )
    sk, ku = float(skew(x)), float(kurtosis(x, fisher=False))
    den = sqrt(max(1 - sk * sr + (ku - 1) / 4 * sr * sr, 1e-9))
    return float(norm.cdf((sr - sr0) * sqrt(t - 1) / den))
