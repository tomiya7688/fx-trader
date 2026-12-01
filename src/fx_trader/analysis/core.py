# ruff: noqa: E501
# {
#   "責務": {"core": "分析の共通部品。日の境界、信頼区間、順位、クラスタ頑健なt値、ドローダウン、再抽出"},
#   "補足": ["日の境界は日本時間7:00(UTC22:00)です", "すべて純粋関数で、乱数は引数のseedだけで決まります"]
# }
from math import ceil, erfc, sqrt
from statistics import NormalDist

import numpy as np

DAY_MS = 86_400_000
HOUR_MS = 3_600_000


# {
#   "責務": {"day_index": "時刻(ミリ秒)から、日本時間7:00区切りの取引日の番号を返す"},
#   "引数": {"ts_ms": "UTCのミリ秒の配列"},
#   "戻り値": {"day": "取引日の番号(整数配列)"}
# }
def day_index(ts_ms) -> np.ndarray:
    return (np.asarray(ts_ms, dtype=np.int64) + 2 * HOUR_MS) // DAY_MS


# {
#   "責務": {"jst_parts": "時刻(ミリ秒)から日本時間の時・曜日(月=0)・月・年を返す"},
#   "引数": {"ts_ms": "UTCのミリ秒の配列"},
#   "戻り値": {"parts": "hour, dow, month, year の辞書(整数配列)"}
# }
def jst_parts(ts_ms) -> dict[str, np.ndarray]:
    t = np.asarray(ts_ms, dtype=np.int64) + 9 * HOUR_MS
    days = t // DAY_MS
    dt = t.astype("datetime64[ms]")
    return {
        "hour": ((t // HOUR_MS) % 24).astype(int),
        "dow": ((days + 3) % 7).astype(int),  # 1970-01-01は木曜(月=0なら3)
        "month": (dt.astype("datetime64[M]").astype(np.int64) % 12 + 1).astype(int),
        "year": (dt.astype("datetime64[Y]").astype(np.int64) + 1970).astype(int),
    }


# {
#   "責務": {"norm_sf": "標準正規分布の上側確率を返す"},
#   "引数": {"z": "値"},
#   "戻り値": {"p": "上側確率"}
# }
def norm_sf(z: float) -> float:
    return 0.5 * erfc(z / sqrt(2.0))


# {
#   "責務": {"two_sided_p": "t値(正規近似)の両側p値を返す。nanはnan"},
#   "引数": {"t": "t値"},
#   "戻り値": {"p": "両側p値"}
# }
def two_sided_p(t: float) -> float:
    if t is None or not np.isfinite(t):
        return float("nan")
    return min(1.0, 2.0 * norm_sf(abs(t)))


# {
#   "責務": {"bonferroni_z": "試した数nで補正した、片側の有意水準alphaに必要なz値を返す"},
#   "引数": {"alpha": "全体の水準", "n": "試した数"},
#   "戻り値": {"z": "必要なz"}
# }
def bonferroni_z(alpha: float, n: int) -> float:
    return NormalDist().inv_cdf(1.0 - alpha / max(int(n), 1))


# {
#   "責務": {"wilson": "割合のWilson信頼区間(下限, 上限)を返す"},
#   "引数": {"wins": "成功数", "n": "試行数", "z": "正規分布の値(既定1.96)"},
#   "戻り値": {"interval": "(下限, 上限)。n=0は(nan, nan)"}
# }
def wilson(wins: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n <= 0:
        return (float("nan"), float("nan"))
    p = wins / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


# {
#   "責務": {"ranks": "同順位は平均順位にした順位(1始まり)を返す"},
#   "引数": {"x": "値の配列"},
#   "戻り値": {"r": "順位の配列"}
# }
def ranks(x) -> np.ndarray:
    _, inv, cnt = np.unique(np.asarray(x), return_inverse=True, return_counts=True)
    avg = np.cumsum(cnt) - (cnt - 1) / 2.0
    return avg[inv]


# {
#   "責務": {"pearson": "ピアソン相関を返す。標本が3未満か分散0ならnan"},
#   "引数": {"a": "配列", "b": "配列"},
#   "戻り値": {"r": "相関"}
# }
def pearson(a, b) -> float:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 3:
        return float("nan")
    a, b = a[m] - a[m].mean(), b[m] - b[m].mean()
    d = sqrt(float((a * a).sum() * (b * b).sum()))
    return float((a * b).sum() / d) if d > 0 else float("nan")


# {
#   "責務": {"spearman": "順位相関を返す"},
#   "引数": {"a": "配列", "b": "配列"},
#   "戻り値": {"r": "順位相関"}
# }
def spearman(a, b) -> float:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 3:
        return float("nan")
    return pearson(ranks(a[m]), ranks(b[m]))


# {
#   "責務": {"cluster_t": "平均のt値を、同じ日をひとまとめ(クラスタ)にした頑健な標準誤差で返す"},
#   "引数": {"x": "値の配列", "groups": "クラスタ(日)の番号"},
#   "戻り値": {"result": "mean, se, t, clusters の辞書。標本不足はnan"}
# }
def cluster_t(x, groups) -> dict[str, float]:
    x = np.asarray(x, dtype=float)
    n = len(x)
    if n < 2:
        return {
            "mean": float(x.mean()) if n else float("nan"),
            "se": float("nan"),
            "t": float("nan"),
            "clusters": n,
        }
    _, inv = np.unique(np.asarray(groups), return_inverse=True)
    g = int(inv.max()) + 1
    mean = float(x.mean())
    s = np.bincount(inv, weights=x - mean, minlength=g)
    if g < 2:
        return {"mean": mean, "se": float("nan"), "t": float("nan"), "clusters": g}
    var = float((s * s).sum()) / (n * n) * g / (g - 1)
    se = sqrt(var)
    return {"mean": mean, "se": se, "t": mean / se if se > 0 else float("nan"), "clusters": g}


# {
#   "責務": {"group_sum": "同じ番号ごとに値を合計し、(番号の昇順配列, 合計, 件数)を返す"},
#   "引数": {"x": "値", "groups": "番号"},
#   "戻り値": {"result": "(keys, sums, counts)"}
# }
def group_sum(x, groups):
    keys, inv = np.unique(np.asarray(groups), return_inverse=True)
    sums = np.bincount(inv, weights=np.asarray(x, dtype=float), minlength=len(keys))
    cnt = np.bincount(inv, minlength=len(keys))
    return keys, sums, cnt


# {
#   "責務": {"drawdown": "日損益の累積から、最大ドローダウンの深さ・期間・回復までの日数を返す"},
#   "引数": {"days": "取引日の番号(昇順)", "pnl": "日損益"},
#   "戻り値": {"result": "depth(深さ)、duration_days(山から回復または末尾までの日数)、recovery_days(谷から回復までの日数。未回復はNone)"}
# }
def drawdown(days, pnl) -> dict[str, float | None]:
    days = np.asarray(days, dtype=np.int64)
    pnl = np.asarray(pnl, dtype=float)
    if len(pnl) == 0:
        return {"depth": 0.0, "duration_days": 0, "recovery_days": 0}
    # 開始時点の0を山の候補に含める
    cum = np.concatenate([[0.0], np.cumsum(pnl)])
    dd = np.concatenate([[days[0] - 1], days])
    peak = np.maximum.accumulate(cum)
    depth_arr = peak - cum
    t = int(np.argmax(depth_arr))
    depth = float(depth_arr[t])
    if depth <= 0:
        return {"depth": 0.0, "duration_days": 0, "recovery_days": 0}
    p = int(np.argmax(cum[: t + 1]))
    after = np.nonzero(cum[t + 1 :] >= peak[t])[0]
    if len(after):
        j = t + 1 + int(after[0])
        return {
            "depth": depth,
            "duration_days": int(dd[j] - dd[p]),
            "recovery_days": int(dd[j] - dd[t]),
        }
    return {"depth": depth, "duration_days": int(dd[-1] - dd[p]), "recovery_days": None}


# {
#   "責務": {"block_bootstrap": "日の系列をブロックで再抽出し、統計量の95%区間を返す"},
#   "引数": {"x": "日損益", "stat": "配列から数を返す関数", "block": "ブロックの長さ(日)", "runs": "回数", "seed": "乱数の種"},
#   "戻り値": {"interval": "(2.5%点, 97.5%点)"}
# }
def block_bootstrap(
    x, stat, block: int = 5, runs: int = 1000, seed: int = 0
) -> tuple[float, float]:
    x = np.asarray(x, dtype=float)
    n = len(x)
    if n < 2 * block:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    nb = ceil(n / block)
    vals = np.empty(runs)
    for r in range(runs):
        starts = rng.integers(0, n - block + 1, size=nb)
        idx = (starts[:, None] + np.arange(block)[None, :]).ravel()[:n]
        vals[r] = stat(x[idx])
    return (float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5)))


# {
#   "責務": {"win_rate": "正の値の割合を返す(空はnan)"},
#   "引数": {"x": "値の配列"},
#   "戻り値": {"rate": "割合"}
# }
def win_rate(x) -> float:
    x = np.asarray(x, dtype=float)
    return float((x > 0).mean()) if len(x) else float("nan")


# {
#   "責務": {"skew_kurt": "歪度と超過尖度を返す(標本不足・分散0はnan)"},
#   "引数": {"x": "値の配列"},
#   "戻り値": {"result": "(歪度, 超過尖度)"}
# }
def skew_kurt(x) -> tuple[float, float]:
    x = np.asarray(x, dtype=float)
    if len(x) < 4 or x.std() == 0:
        return (float("nan"), float("nan"))
    z = (x - x.mean()) / x.std()
    return (float((z**3).mean()), float((z**4).mean() - 3.0))


# {
#   "責務": {"top_mask": "値が大きい上位 frac の割合(同値でも件数は ceil(frac*n) 件)を真にした配列を返す"},
#   "引数": {"x": "値(自信)", "frac": "割合(0〜1)"},
#   "戻り値": {"mask": "真偽の配列"}
# }
def top_mask(x, frac: float) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    m = np.zeros(len(x), dtype=bool)
    k = min(len(x), max(1, ceil(frac * len(x)))) if len(x) else 0
    if k:
        m[np.argsort(-x, kind="stable")[:k]] = True
    return m
