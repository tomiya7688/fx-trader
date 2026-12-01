# {
#   "責務": {
#     "series_features":
#       "金融に限らない分野の時系列の手法で、各時点の特徴を過去だけから計算する"
#   },
#   "補足": [
#     "行iの値は、行0からiまでの足だけで決まります(未来を使いません)",
#     "値が作れない行はnanです",
#     "zは、値動きを1本前までの標準偏差で割った値です",
#     "分野は、情報理論、統計物理、生態学、信号処理、制御工学、地震学、品質管理、幾何、需要予測です"
#   ]
# }
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.signal import lfilter

# zの標準偏差を測る本数
_VOL_BARS = 480
_Z_LIMIT = 10.0
# 窓のFFTを一度に作る行の数
_FFT_ROWS = 16_384
# 文脈の木の1つの節が持つ件数の上限。超えたら半分にして、古い値を軽くする
_NODE_LIMIT = 256.0


# {
#   "責務": {"_total": "各位置で終わる直近の本数の合計を返す"},
#   "処理": ["窓の中の値が全部有限の位置だけ合計を入れる"],
#   "引数": {"x": "値", "n": "本数"},
#   "戻り値": {"total": "合計。そろわない位置はnan"}
# }
def _total(x: np.ndarray, n: int) -> np.ndarray:
    out = np.full(len(x), np.nan)
    if len(x) < n:
        return out
    finite = np.isfinite(x)
    summed = np.concatenate(([0.0], np.cumsum(np.where(finite, x, 0.0))))
    count = np.concatenate(([0], np.cumsum(finite)))
    full = count[n:] - count[:-n] == n
    out[n - 1 :] = np.where(full, summed[n:] - summed[:-n], np.nan)
    return out


# {
#   "責務": {"_mean": "直近の本数の平均を返す"},
#   "引数": {"x": "値", "n": "本数"},
#   "戻り値": {"mean": "平均"}
# }
def _mean(x: np.ndarray, n: int) -> np.ndarray:
    return _total(x, n) / n


# {
#   "責務": {"_variance": "直近の本数の母分散を返す"},
#   "引数": {"x": "値", "n": "本数"},
#   "戻り値": {"variance": "分散(丸め誤差の負は0)"}
# }
def _variance(x: np.ndarray, n: int) -> np.ndarray:
    mean = _mean(x, n)
    return np.maximum(_mean(x * x, n) - mean * mean, 0.0)


# {
#   "責務": {"_divide": "分母が正の位置だけ割る"},
#   "引数": {"a": "分子", "b": "分母"},
#   "戻り値": {"q": "商。分母が0以下かnanの位置はnan"}
# }
def _divide(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(b > 1e-24, a / np.where(b > 1e-24, b, 1.0), np.nan)


# {
#   "責務": {"_back": "値を決まった本数だけ後ろへずらす"},
#   "引数": {"x": "値", "n": "本数"},
#   "戻り値": {"shifted": "行iがx[i-n]の配列。先頭はnan"}
# }
def _back(x: np.ndarray, n: int) -> np.ndarray:
    out = np.full(len(x), np.nan)
    out[n:] = x[: len(x) - n]
    return out


# {
#   "責務": {"_pattern_shares": "直近の窓の、3点の大小の並びの割合を返す"},
#   "引数": {"x": "値", "window": "並びを数える本数"},
#   "戻り値": {"shares": "行×8の割合。そろわない行はnan"}
# }
def _pattern_shares(x: np.ndarray, window: int) -> np.ndarray:
    a, b, c = _back(x, 2), _back(x, 1), x
    valid = np.isfinite(a) & np.isfinite(b) & np.isfinite(c)
    code = (a < b) * 4 + (a < c) * 2 + (b < c)
    shares = [_mean(np.where(valid, (code == k).astype(float), np.nan), window) for k in range(8)]
    return np.column_stack(shares)


# {
#   "責務": {"permutation_entropy": "3点の大小の並びの散らばり(0から1)を返す"},
#   "引数": {"x": "値", "window": "並びを数える本数"},
#   "戻り値": {"entropy": "0は同じ並びだけ、1は全部の並びが同じ割合"}
# }
def permutation_entropy(x: np.ndarray, window: int) -> np.ndarray:
    shares = _pattern_shares(np.asarray(x, dtype=float), window)
    with np.errstate(invalid="ignore", divide="ignore"):
        terms = np.where(shares > 0, shares * np.log(shares), 0.0)
    entropy = -terms.sum(axis=1) / np.log(6)
    return np.where(np.isfinite(shares[:, 0]), np.clip(entropy, 0.0, 1.0), np.nan)


# {
#   "責務": {"ordinal_asymmetry": "続けて上がる並びと、続けて下がる並びの割合の差を返す"},
#   "引数": {"x": "値", "window": "並びを数える本数"},
#   "戻り値": {"asymmetry": "-1から1"}
# }
def ordinal_asymmetry(x: np.ndarray, window: int) -> np.ndarray:
    shares = _pattern_shares(np.asarray(x, dtype=float), window)
    return shares[:, 7] - shares[:, 0]


# {
#   "責務": {"context_tree_probability": "文脈の木の重み付け(CTW)で、次の向きが上の確率を返す"},
#   "処理": [
#     "直前の向きの列を文脈にして、長さ0からdepthの節の件数を逐次に更新する",
#     "節の予想と子の予想を、当たり方の比で重み付けする",
#     "件数が上限を超えた節は半分にして、新しい値を重くする",
#     "行iの値は、行iの向きまで学んだ後の、次の向きの予想"
#   ],
#   "引数": {"signs": "向き(正は上、負は下、0とnanは飛ばす)", "depth": "文脈の長さの上限"},
#   "戻り値": {"p": "次の向きが上の確率"}
# }
def context_tree_probability(signs: np.ndarray, depth: int = 8) -> np.ndarray:
    nodes: dict[int, list[float]] = {}
    mask = (1 << depth) - 1
    history, seen, current = 0, 0, 0.5
    out = np.full(len(signs), 0.5)
    for row, value in enumerate(np.asarray(signs, dtype=float).tolist()):
        if value > 0 or value < 0:
            symbol = 1 if value > 0 else 0
            if seen >= depth:
                child = None
                for d in range(depth, -1, -1):
                    key = (1 << d) | (history & ((1 << d) - 1))
                    node = nodes.get(key)
                    if node is None:
                        node = nodes[key] = [0.0, 0.0, 1.0]
                    own = (node[symbol] + 0.5) / (node[0] + node[1] + 1.0)
                    if child is None:
                        child = own
                    else:
                        mixed = (node[2] * own + child) / (node[2] + 1.0)
                        node[2] = min(max(node[2] * own / child, 1e-12), 1e12)
                        child = mixed
                    node[symbol] += 1.0
                    if node[0] + node[1] > _NODE_LIMIT:
                        node[0] *= 0.5
                        node[1] *= 0.5
            history = ((history << 1) | symbol) & mask
            seen += 1
            if seen >= depth:
                current = None
                for d in range(depth, -1, -1):
                    node = nodes.get((1 << d) | (history & ((1 << d) - 1)))
                    own = 0.5 if node is None else (node[1] + 0.5) / (node[0] + node[1] + 1.0)
                    if current is None:
                        current = own
                    else:
                        beta = 1.0 if node is None else node[2]
                        current = (beta * own + current) / (beta + 1.0)
        out[row] = current
    return out


# {
#   "責務": {"variance_ratio": "q本の値動きの分散と、1本の分散のq倍の比を返す"},
#   "引数": {"r": "1本の値動き", "q": "まとめる本数", "window": "分散を測る本数"},
#   "戻り値": {"ratio": "1より大きいと続きやすく、小さいと戻りやすい"}
# }
def variance_ratio(r: np.ndarray, q: int, window: int) -> np.ndarray:
    r = np.asarray(r, dtype=float)
    return _divide(_variance(_total(r, q), window), q * _variance(r, window))


# {
#   "責務": {"haar_details": "段階ごとに、直近の平均とその前の平均の差(因果のHaarの差)を返す"},
#   "引数": {
#     "logp": "価格の対数", "sigma": "1本の標準偏差",
#     "levels": "段階の数。段階jの幅は2のj-1乗"
#   },
#   "戻り値": {"details": "段階から、幅の平方根と標準偏差でそろえた差への辞書"}
# }
def haar_details(logp: np.ndarray, sigma: np.ndarray, levels: int = 9) -> dict[int, np.ndarray]:
    logp = np.asarray(logp, dtype=float)
    details = {}
    for level in range(1, levels + 1):
        width = 2 ** (level - 1)
        mean = _mean(logp, width)
        details[level] = _divide(mean - _back(mean, width), sigma * np.sqrt(width))
    return details


# {
#   "責務": {"cycle": "直近の窓で一番強い周期の、次の位置の値と、集中の度合いを返す"},
#   "引数": {"z": "そろえた値動き", "window": "周期を調べる本数"},
#   "戻り値": ["一番強い周期を次の位置へ延ばした値", "その周期の力の割合", "周期の本数の対数"]
# }
def cycle(z: np.ndarray, window: int = 256) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    z = np.asarray(z, dtype=float)
    ahead, share, period = (np.full(len(z), np.nan) for _ in range(3))
    if len(z) < window:
        return ahead, share, period
    views = sliding_window_view(z, window)
    for start in range(0, len(views), _FFT_ROWS):
        block = views[start : start + _FFT_ROWS]
        valid = np.isfinite(block).all(axis=1)
        spectrum = np.fft.rfft(np.where(valid[:, None], block, 0.0), axis=1)[:, 1:]
        power = np.abs(spectrum) ** 2
        best = power.argmax(axis=1)
        picked = spectrum[np.arange(len(best)), best]
        at = slice(start + window - 1, start + window - 1 + len(block))
        ahead[at] = np.where(valid, 2 * picked.real / window, np.nan)
        share[at] = np.where(valid, _divide(power.max(axis=1), power.sum(axis=1)), np.nan)
        period[at] = np.where(valid, np.log(window / (best + 1)), np.nan)
    return ahead, share, period


# {
#   "責務": {"kalman_trend": "水準と傾きの状態を逐次に推定し、傾きと予想の外れを返す"},
#   "処理": [
#     "観測の誤差の分散は標準偏差の2乗の4分の1、水準の揺れは標準偏差の2乗",
#     "傾きの揺れは、標準偏差の2乗のratio倍",
#     "標準偏差がない行は状態を変えない"
#   ],
#   "引数": {"logp": "価格の対数", "sigma": "1本の標準偏差", "ratio": "傾きの変わりやすさ"},
#   "戻り値": ["傾き÷標準偏差", "予想の外れ÷その標準偏差"]
# }
def kalman_trend(
    logp: np.ndarray, sigma: np.ndarray, ratio: float
) -> tuple[np.ndarray, np.ndarray]:
    slopes = np.full(len(logp), np.nan)
    surprises = np.full(len(logp), np.nan)
    state = None
    for row, (value, spread) in enumerate(zip(logp.tolist(), sigma.tolist(), strict=True)):
        if not spread > 0:
            continue
        variance = spread * spread
        if state is None:
            state = [value, 0.0, variance, 0.0, variance]
            continue
        level, slope, p00, p01, p11 = state
        level += slope
        p00, p01, p11 = p00 + 2 * p01 + p11 + variance, p01 + p11, p11 + ratio * variance
        miss = value - level
        total = p00 + 0.25 * variance
        k0, k1 = p00 / total, p01 / total
        level += k0 * miss
        slope += k1 * miss
        state = [level, slope, p00 * (1 - k0), p01 * (1 - k0), p11 - k1 * p01]
        slopes[row] = slope / spread
        surprises[row] = miss / np.sqrt(total)
    return slopes, surprises


# {
#   "責務": {"rls_forecast": "忘却のある逐次の最小2乗で、直近の値から次の値を予想する"},
#   "処理": [
#     "行iの値で重みを直した後に、行iまでの値で次を予想する",
#     "状態が大きくなりすぎたら縮める"
#   ],
#   "引数": {"z": "そろえた値動き(nanは0)", "order": "使う直近の本数", "forget": "忘却の割合"},
#   "戻り値": {"forecast": "次の値の予想。初めの行はnan"}
# }
def rls_forecast(z: np.ndarray, order: int = 12, forget: float = 0.999) -> np.ndarray:
    values = np.nan_to_num(np.asarray(z, dtype=float))
    out = np.full(len(values), np.nan)
    weights = np.zeros(order)
    state = np.eye(order)
    for row in range(order, len(values)):
        past = values[row - order : row][::-1]
        spread = state @ past
        gain = spread / (forget + past @ spread)
        weights += gain * (values[row] - weights @ past)
        state = (state - np.outer(gain, spread)) / forget
        size = np.trace(state)
        if size > 100 * order:
            state *= 100 * order / size
        if row >= 4 * order:
            out[row] = weights @ values[row - order + 1 : row + 1][::-1]
    return out


# {
#   "責務": {"shock_intensity": "大きな動きの後に減っていく発生の強さと、向きの偏りを返す"},
#   "処理": ["閾値を超えた動きを1と数え、半減の本数で減らして足す"],
#   "引数": {"z": "そろえた値動き", "half_life": "半分になる本数", "threshold": "大きな動きの閾値"},
#   "戻り値": [
#     "強さ", "上と下の偏り(-1から1)",
#     "直前の大きな動きからの本数のlog(1+n)。前がなければnan"
#   ]
# }
def shock_intensity(
    z: np.ndarray, half_life: float, threshold: float = 2.0
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    z = np.nan_to_num(np.asarray(z, dtype=float))
    decay = 0.5 ** (1.0 / half_life)
    up = lfilter([1.0], [1.0, -decay], (z > threshold).astype(float))
    down = lfilter([1.0], [1.0, -decay], (z < -threshold).astype(float))
    total = up + down
    with np.errstate(invalid="ignore"):
        imbalance = np.where(total > 0, (up - down) / np.where(total > 0, total, 1.0), 0.0)
    rows = np.arange(len(z))
    last = np.maximum.accumulate(np.where(np.abs(z) > threshold, rows, -1))
    since = np.where(last >= 0, np.log1p(rows - last), np.nan)
    return total, imbalance, since


# {
#   "責務": {"cusum": "小さな持続的な変化を見つけるCUSUMの値と、直近の知らせの向きを返す"},
#   "処理": ["上と下の積み上げを別に持ち、限度を超えたら向きを記録して0に戻す"],
#   "引数": {"z": "そろえた値動き", "drift": "毎回引く量", "limit": "知らせを出す大きさ"},
#   "戻り値": ["上の積み上げ", "下の積み上げ", "直近の知らせの向き(1、-1、まだなしは0)"]
# }
def cusum(
    z: np.ndarray, drift: float = 0.5, limit: float = 5.0
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    values = np.nan_to_num(np.asarray(z, dtype=float)).tolist()
    ups, downs, sides = (np.zeros(len(values)) for _ in range(3))
    up = down = side = 0.0
    for row, value in enumerate(values):
        up = max(0.0, up + value - drift)
        down = max(0.0, down - value - drift)
        if up > limit:
            side, up = 1.0, 0.0
        if down > limit:
            side, down = -1.0, 0.0
        ups[row], downs[row], sides[row] = up, down, side
    return ups, downs, sides


# {
#   "責務": {"efficiency": "直近の窓の正味の動きと、道のりの比を返す"},
#   "引数": {"logp": "価格の対数", "window": "本数"},
#   "戻り値": {"ratio": "-1から1。動きがない窓は0"}
# }
def efficiency(logp: np.ndarray, window: int) -> np.ndarray:
    logp = np.asarray(logp, dtype=float)
    path = _total(np.abs(logp - _back(logp, 1)), window)
    net = logp - _back(logp, window)
    return np.where(path > 0, np.nan_to_num(_divide(net, path)), np.where(path == 0, 0.0, np.nan))


# {
#   "責務": {"levy_area": "値動きと値動きの大きさの2つの道がつくる面積(経路の特徴)を返す"},
#   "処理": ["値動きの累積と、大きさの累積の、窓の始点からの面積を累積和で求める"],
#   "引数": {"z": "そろえた値動き", "window": "本数"},
#   "戻り値": {"area": "窓の本数の1.5乗でそろえた面積。正は、大きさが先で上げが後"}
# }
def levy_area(z: np.ndarray, window: int) -> np.ndarray:
    z = np.asarray(z, dtype=float)
    step = np.nan_to_num(z)
    x = np.cumsum(step)
    y = np.cumsum(np.abs(step))
    cross_x = np.where(np.isfinite(z), (x - step) * np.abs(step), np.nan)
    cross_y = np.where(np.isfinite(z), (y - np.abs(step)) * step, np.nan)
    area = _total(cross_x, window) - _total(cross_y, window)
    area -= _back(x, window) * (y - _back(y, window))
    area += _back(y, window) * (x - _back(x, window))
    return 0.5 * area / window**1.5


# {
#   "責務": {"climatology": "次の足の曜日と時刻の、過去の平均の値動きと値動きの大きさを返す"},
#   "処理": [
#     "行iまでの値を、曜日と時刻の区分ごとに足す",
#     "次の区分の平均は、件数にshrinkを足して0へ寄せる",
#     "大きさは、全体の平均の大きさとの比"
#   ],
#   "引数": {"z": "そろえた値動き", "slot": "行の区分(0から167)", "shrink": "0へ寄せる件数"},
#   "戻り値": ["次の区分の平均", "次の区分の大きさの比"]
# }
def climatology(
    z: np.ndarray, slot: np.ndarray, shrink: float = 20.0
) -> tuple[np.ndarray, np.ndarray]:
    sums, sizes, counts = [0.0] * 168, [0.0] * 168, [0] * 168
    total_size, total = 0.0, 0
    means = np.full(len(z), np.nan)
    ratios = np.full(len(z), np.nan)
    for row, (value, own) in enumerate(zip(z.tolist(), slot.tolist(), strict=True)):
        if value == value:
            sums[own] += value
            sizes[own] += abs(value)
            counts[own] += 1
            total_size += abs(value)
            total += 1
        ahead = (own + 1) % 168
        if counts[ahead] + shrink > 0:
            means[row] = sums[ahead] / (counts[ahead] + shrink)
        if counts[ahead] and total_size > 0:
            ratios[row] = (sizes[ahead] / counts[ahead]) / (total_size / total)
    return means, ratios


# {
#   "責務": {"intrabar": "足の内側の1分の値動きから、足ごとの効率、大きさ、飛びの割合、歪みを返す"},
#   "処理": [
#     "足をまたぐ変化は使わない",
#     "飛びの割合は、2乗の和のうち、隣どうしの積の和(飛びに強い大きさ)を超える分"
#   ],
#   "引数": {"close": "1分足の終値", "starts": "足ごとの最初の1分の位置(昇順)"},
#   "戻り値": {"out": "eff、size、jump、skewの辞書"}
# }
def intrabar(close: np.ndarray, starts: np.ndarray) -> dict[str, np.ndarray]:
    step = np.diff(np.log(close), prepend=np.log(close[0]))
    step[starts] = 0.0
    size = np.abs(step)
    square = np.add.reduceat(step * step, starts)
    pairs = np.add.reduceat(size * np.concatenate(([0.0], size[:-1])), starts) * np.pi / 2
    path = np.add.reduceat(size, starts)
    net = np.add.reduceat(step, starts)
    cubes = np.add.reduceat(step**3, starts)
    count = np.diff(np.append(starts, len(close)))
    moved = square > 0
    with np.errstate(invalid="ignore", divide="ignore"):
        return {
            "eff": np.where(moved, net / np.where(moved, path, 1.0), 0.0),
            "size": np.sqrt(square),
            "jump": np.where(
                moved, np.maximum(square - pairs, 0.0) / np.where(moved, square, 1.0), 0.0
            ),
            "skew": np.where(
                moved, np.sqrt(count) * cubes / np.where(moved, square, 1.0) ** 1.5, 0.0
            ),
        }


# {
#   "責務": {"group_features": "銘柄の同期の強さと、仲間の平均からのずれを返す"},
#   "処理": ["同期は、組ごとの直近の相関の平均", "ずれは、自分と他の平均の差を直近の本数で足す"],
#   "引数": {
#     "z": "銘柄×時刻のそろえた値動き(同じ時刻の列)", "window": "相関の本数",
#     "span": "ずれを足す本数"
#   },
#   "戻り値": ["同期(時刻)", "ずれ(銘柄×時刻)"]
# }
def group_features(
    z: np.ndarray, window: int = 240, span: int = 24
) -> tuple[np.ndarray, np.ndarray]:
    z = np.asarray(z, dtype=float)
    count = len(z)
    pairs = []
    for a in range(count):
        for b in range(a + 1, count):
            product = _mean(z[a] * z[b], window) - _mean(z[a], window) * _mean(z[b], window)
            scale = np.sqrt(_variance(z[a], window) * _variance(z[b], window))
            pairs.append(_divide(product, scale))
    pairs = np.vstack(pairs)
    known = np.isfinite(pairs).sum(axis=0)
    sync = np.where(known > 0, np.nansum(pairs, axis=0) / np.maximum(known, 1), np.nan)
    apart = []
    for own in range(count):
        others = np.delete(z, own, axis=0).mean(axis=0)
        apart.append(_total(z[own] - others, span) / np.sqrt(span))
    return sync, np.vstack(apart)


# {
#   "責務": {"feature_bank": "1つの銘柄の足の列から、全部の分野の特徴を名前ごとに返す"},
#   "処理": [
#     "値動きを、1本前までの標準偏差で割ったzにする",
#     "分野ごとの部品を呼ぶ"
#   ],
#   "引数": {
#     "close": "終値(正)", "high": "高値", "low": "安値",
#     "slot": "足の終わりの曜日と時刻の区分(0から167の整数)"
#   },
#   "戻り値": {"features": "名前から、足と同じ長さの配列への辞書"}
# }
def feature_bank(
    close: np.ndarray, high: np.ndarray, low: np.ndarray, slot: np.ndarray
) -> dict[str, np.ndarray]:
    logp = np.log(np.asarray(close, dtype=float))
    r = logp - _back(logp, 1)
    sigma = _back(np.sqrt(_variance(r, _VOL_BARS)), 1)
    z = np.clip(_divide(r, sigma), -_Z_LIMIT, _Z_LIMIT)
    out: dict[str, np.ndarray] = {}

    # 情報理論
    for window in (120, 720):
        out[f"info_entropy{window}"] = permutation_entropy(logp, window)
        out[f"info_asym{window}"] = ordinal_asymmetry(logp, window)
    for depth in (4, 8):
        p = context_tree_probability(np.nan_to_num(r), depth)
        out[f"info_ctw{depth}"] = p - 0.5

    # 統計物理
    for q, window in ((4, 240), (4, 960), (24, 960)):
        out[f"phys_vr{q}_{window}"] = variance_ratio(z, q, window)
    before = _back(z, 1)
    for window in (120, 720):
        out[f"phys_tasym{window}"] = _mean(z * z * before - z * before * before, window)
    mean = _mean(z, 120)
    spread = np.sqrt(_variance(z, 120))
    second, third = _mean(z**2, 120), _mean(z**3, 120)
    fourth = _mean(z**4, 120)
    out["phys_skew120"] = _divide(third - 3 * mean * second + 2 * mean**3, spread**3)
    out["phys_kurt120"] = _divide(
        fourth - 4 * mean * third + 6 * mean**2 * second - 3 * mean**4, spread**4
    )

    # 生態学と気候: 急変の前触れ(自己相関とばらつきの変化)
    for window in (120, 720):
        cross = _mean(z * before, window) - _mean(z, window) * _mean(before, window)
        scale = np.sqrt(_variance(z, window) * _variance(before, window))
        out[f"eco_ac1_{window}"] = _divide(cross, scale)
    out["eco_ac1_change"] = out["eco_ac1_120"] - out["eco_ac1_720"]
    for near, far in ((24, 240), (120, 960)):
        out[f"eco_vol{near}_{far}"] = np.sqrt(_divide(_variance(z, near), _variance(z, far)))

    # 信号処理
    for level, values in haar_details(logp, sigma).items():
        out[f"sig_haar{level}"] = values
    out["sig_cycle_next"], out["sig_cycle_share"], out["sig_cycle_period"] = cycle(z)

    # 制御工学
    for ratio in (0.001, 0.01, 0.1):
        slope, surprise = kalman_trend(logp, sigma, ratio)
        out[f"ctl_slope{ratio}"] = slope
        if ratio == 0.01:
            out["ctl_surprise"] = surprise
    ready = np.isfinite(z)
    for order in (12, 48):
        out[f"ctl_rls{order}"] = np.where(ready, rls_forecast(z, order), np.nan)

    # 地震学
    for half_life in (4, 24, 168):
        total, imbalance, since = shock_intensity(z, half_life)
        out[f"quake_total{half_life}"] = np.where(ready, total, np.nan)
        out[f"quake_imbalance{half_life}"] = np.where(ready, imbalance, np.nan)
    out["quake_since"] = np.where(ready, since, np.nan)

    # 品質管理
    for name, values in zip(("up", "down", "side"), cusum(z), strict=True):
        out[f"qc_cusum_{name}"] = np.where(ready, values, np.nan)

    # 幾何
    for window in (24, 168):
        out[f"geo_eff{window}"] = efficiency(logp, window)
        out[f"geo_area{window}"] = levy_area(z, window)

    # 需要予測の気候値(曜日と時刻)
    mean_next, size_next = climatology(z, np.asarray(slot, dtype=np.int64))
    out["clim_mean"] = np.where(ready, mean_next, np.nan)
    out["clim_size"] = np.where(ready, size_next, np.nan)

    # 値幅
    width = np.log(np.asarray(high, dtype=float) / np.asarray(low, dtype=float))
    near, far = _mean(width, 24), _mean(width, 480)
    out["range_level"] = _divide(near, sigma)
    out["range_ratio"] = _divide(near, far)
    return out
