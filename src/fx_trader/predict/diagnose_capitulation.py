# {
#   "責務": {
#     "diagnose_capitulation": "暗号資産の急落後の反発(capitulation_pool)の特徴と学習"
#   },
#   "補足": [
#     "5分の間隔の終値の並びから、自分の動き(自分の1日の変動で割る)とBTCの直近の動きを作ります",
#     "予測の時刻までに終わった足だけを使います(各行の時刻より後の足は読みません)",
#     "BTCの動きは、行の時刻に合わせて、BTCの足から同じ式で作ります(他の銘柄の特徴に渡す)",
#     "build_featuresのothersは15分の変化率1列だけなので、ここで別に作ります(本番の特徴と版は不変)",
#     "参照実装は scripts/research/evalm.py。出来高の特徴は、足に出来高がないので除きます",
#     "直前の1日に取引のない5分がある行を除く条件が、参照実装の優位の源です(設計書の原因の節)",
#     "設計は docs/features/capitulation-leadlag.md です"
#   ]
# }
from collections.abc import Mapping

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

from fx_trader.models import MINUTE_MS
from fx_trader.predict.diagnose_frame import Frame
from fx_trader.predict.series import Series

# 手法の名前
METHOD_NAME = "capitulation_pool"
# プールする銘柄と、動きを他に渡す先頭の銘柄
CAP_SYMBOLS = ("BTC", "ETH", "XRP", "SOL")
LEAD_SYMBOL = "BTC"
# 特徴を作る5分の格子の間隔(分)と、1行で読む格子の点の数(1日=288本の動きと、その直前の1点と現在)
LATTICE_MIN = 5
WINDOW = 290
# 取引が途切れていないことを求める直近の5分の本数(1日)。参照実装は、直前の1日の5分足に
# 欠け(取引のない5分)がある行を作らない(rolling(288)が欠けで未定義になるため)
ACTIVE_BARS = 288
# 自分の動きを見る本数(5分の本数)。1=5分、3=15分、36=3時間、288=1日
Z_BARS = (1, 3, 6, 12, 36, 72, 288)
# BTCの動きとして他の銘柄に渡す本数
LEAD_BARS = (1, 3, 12, 72)
# 分位の変動を求めるのに必要な、有効な5分の動きの本数
_MIN_SIGMA_BARS = 200
# 欠けた分を直前の終値で埋める上限(分)。短い欠けだけ埋める
_FILL_MAX_MIN = 3
# 1回に作る行数。作業の配列を大きくしないため
_CHUNK = 4000
# 学習に必要な行数の下限。これ未満なら予測は0(見送り)
_MIN_TRAIN_ROWS = 2000
_DAY_MS = 86_400_000
_HOUR_MS = 3_600_000

# 特徴の列の名前。この順に作る
OWN_NAMES = (
    *(f"z{k}" for k in Z_BARS), "rv12_288", "rv72_288", "semi", "jump", "pos288", "dev288",
    "h_sin", "h_cos", "wkend",
)  # fmt: skip
LEAD_NAMES = tuple(f"m_z{k}" for k in LEAD_BARS)
FEATURE_NAMES = (*OWN_NAMES, *LEAD_NAMES)


# {
#   "責務": {"_dense_log_close": "終値の対数を1分ごとの密な配列にする(短い欠けは直前の値で埋める)"},
#   "引数": {"series": "1分足", "traded_ms": "取引があった分の開始時刻。なければ値幅のある分"},
#   "戻り値": {
#     "base": "配列の先頭の分の開始時刻(ms)", "dense": "対数の終値。作れない分はnan",
#     "busy": "その分で終わる直近5分の、値幅のある分の数(0なら取引のない5分)"
#   }
# }
def _dense_log_close(
    series: Series, traded_ms: np.ndarray | None = None
) -> tuple[int, np.ndarray, np.ndarray]:
    base = int(series.ts_ms[0])
    size = int((series.ts_ms[-1] - base) // MINUTE_MS) + 1
    dense = np.full(size, np.nan)
    slot = ((series.ts_ms - base) // MINUTE_MS).astype(np.int64)
    dense[slot] = np.log(series.close)
    valid = np.isfinite(dense)
    last = np.maximum.accumulate(np.where(valid, np.arange(size), -1))
    fillable = ~valid & (last >= 0) & (np.arange(size) - last <= _FILL_MAX_MIN)
    dense[fillable] = dense[last[fillable]]
    # 値幅のある分(取引があった分)の印。埋めた平らな足と、足のない分は0
    busy = np.zeros(size)
    if traded_ms is None:
        busy[slot] = (series.high > series.low).astype(float)
    else:
        real = (np.asarray(traded_ms) - base) // MINUTE_MS
        busy[real[(real >= 0) & (real < size)]] = 1.0
    total = np.cumsum(busy)
    recent = total - np.r_[np.zeros(LATTICE_MIN), total[:-LATTICE_MIN]]
    return base, dense, recent


# {
#   "責務": {"_windows": "各行の時刻から5分ずつ過去へさかのぼった、対数の終値の窓を作る"},
#   "引数": {
#     "dense": "_dense_log_closeの結果", "ts_ms": "行の予測の時刻(5分の格子上)",
#     "which": "1なら対数の終値、2なら直近5分の値幅のある分の数"
#   },
#   "戻り値": {"windows": "行×WINDOW。最後の列が現在。足がない点はnan(値幅の数は範囲外が0)"}
# }
def _windows(
    dense: tuple[int, np.ndarray, np.ndarray], ts_ms: np.ndarray, which: int = 1
) -> np.ndarray:
    base, values = dense[0], dense[which]
    back = np.arange(WINDOW - 1, -1, -1) * LATTICE_MIN * MINUTE_MS
    # 時刻Tの点は、Tで終わる1分足(開始はT-1分)の終値
    slot = (ts_ms[:, None] - back[None, :] - MINUTE_MS - base) // MINUTE_MS
    inside = (slot >= 0) & (slot < len(values))
    return np.where(
        inside, values[np.clip(slot, 0, len(values) - 1)], np.nan if which == 1 else 0.0
    )


# {
#   "責務": {"_nan_sum": "nanを0として合計し、有効な件数も返す"},
#   "引数": {"values": "行×列"},
#   "戻り値": {"total": "行ごとの合計", "count": "行ごとの有効な件数"}
# }
def _nan_sum(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    good = np.isfinite(values)
    return np.where(good, values, 0.0).sum(axis=1), good.sum(axis=1)


# {
#   "責務": {"_own_block": "窓の行から、自分の動きの特徴と、5分の動きの変動を作る"},
#   "処理": [
#     "5分ごとの動き(窓の差分)の、直前の288本の標準偏差を、現在の動きを含めずに求める",
#     "k本の動きを標準偏差×√kで割る。実現分散の比、符号つき分散、最大の動き、日内の位置も作る"
#   ],
#   "引数": {"window": "行×WINDOW"},
#   "戻り値": {"columns": "z1からdev288までの辞書", "sigma": "5分の動きの変動(行ごと)"}
# }
def _own_block(window: np.ndarray) -> tuple[dict[str, np.ndarray], np.ndarray]:
    move = np.diff(window, axis=1)
    history = move[:, :-1]
    total, count = _nan_sum(history)
    mean = total / np.maximum(count, 1)
    square, _ = _nan_sum(np.where(np.isfinite(history), (history - mean[:, None]) ** 2, np.nan))
    sigma = np.sqrt(square / np.maximum(count - 1, 1))
    sigma = np.where((count >= _MIN_SIGMA_BARS) & (sigma > 0), sigma, np.nan)
    now = window[:, -1]
    columns: dict[str, np.ndarray] = {}
    for bars in Z_BARS:
        columns[f"z{bars}"] = (now - window[:, -1 - bars]) / (sigma * np.sqrt(bars))

    def realized(bars: int) -> np.ndarray:
        total, count = _nan_sum(move[:, -bars:] ** 2)
        return np.where(count >= bars // 2, total, np.nan)

    rv12, rv72, rv288 = realized(12), realized(72), realized(288)
    columns["rv12_288"] = np.log(rv12 / rv288 * 24 + 1e-12)
    columns["rv72_288"] = np.log(rv72 / rv288 * 4 + 1e-12)
    last72 = move[:, -72:]
    up, _ = _nan_sum(np.clip(last72, 0, None) ** 2)
    down, _ = _nan_sum(np.clip(last72, None, 0) ** 2)
    columns["semi"] = (up - down) / (rv72 + 1e-18)
    biggest = np.where(np.isfinite(last72), np.abs(last72), 0.0).max(axis=1)
    columns["jump"] = biggest / np.sqrt(rv72 + 1e-18)
    day = window[:, -288:]
    good = np.isfinite(day)
    enough = good.sum(axis=1) >= _MIN_SIGMA_BARS
    high = np.where(good, day, -np.inf).max(axis=1)
    low = np.where(good, day, np.inf).min(axis=1)
    total, count = _nan_sum(day)
    columns["pos288"] = np.where(enough, (now - low) / (high - low + 1e-12), np.nan)
    columns["dev288"] = np.where(
        enough, (now - total / np.maximum(count, 1)) / (sigma * np.sqrt(288)), np.nan
    )
    return columns, sigma


# {
#   "責務": {"_time_columns": "時刻(UTC)から、時の周期の値と週末の印を作る"},
#   "引数": {"ts_ms": "行の時刻"},
#   "戻り値": {"columns": "h_sin、h_cos、wkendの辞書"},
#   "補足": ["wkendは、UTCの土曜と日曜を1にします(1970-01-01は木曜日)"]
# }
def _time_columns(ts_ms: np.ndarray) -> dict[str, np.ndarray]:
    hour = (ts_ms // _HOUR_MS % 24).astype(float)
    weekday = ((ts_ms // _DAY_MS) + 3) % 7
    return {
        "h_sin": np.sin(2 * np.pi * hour / 24),
        "h_cos": np.cos(2 * np.pi * hour / 24),
        "wkend": (weekday >= 5).astype(float),
    }


# {
#   "責務": {"capitulation_features": "行ごとの、急落後の反発の特徴(自分の動きとBTCの動き)を作る"},
#   "処理": [
#     "自分の足とBTCの足から、行の時刻までの5分の格子の窓を作る(チャンクごと)",
#     "直前の1日に取引のない5分がある行は、値をnanにする(参照実装の行の条件。下の補足)",
#     "自分の特徴と、BTCのk本の動き(m_z)を、同じ式で作って並べる"
#   ],
#   "引数": {
#     "own": "自分の1分足", "lead": "BTCの1分足(自分がBTCなら同じもの)",
#     "ts_ms": "行の予測の時刻(5分の格子上)",
#     "traded_ms": "自分の、取引があった分の開始時刻(埋めた足を除く)。なければ値幅のある分"
#   },
#   "戻り値": {"matrix": "行×FEATURE_NAMES。作れない値はnan"},
#   "エラー": {"ValueError": "時刻が5分の格子の上にない"}
# }
def capitulation_features(
    own: Series, lead: Series, ts_ms: np.ndarray, traded_ms: np.ndarray | None = None
) -> np.ndarray:
    ts_ms = np.asarray(ts_ms, dtype=np.int64)
    if len(ts_ms) and (ts_ms % (LATTICE_MIN * MINUTE_MS)).any():
        raise ValueError(f"予測の時刻が{LATTICE_MIN}分の格子の上にありません")
    own_dense = _dense_log_close(own, traded_ms)
    lead_dense = own_dense if lead is own else _dense_log_close(lead, None)
    out = np.full((len(ts_ms), len(FEATURE_NAMES)), np.nan)
    for start in range(0, len(ts_ms), _CHUNK):
        part = ts_ms[start : start + _CHUNK]
        columns, _ = _own_block(_windows(own_dense, part))
        # 直前の1日(288本の5分)に、取引のない5分が1本でもある行は作らない(薄い時間帯を除く)
        quiet = (_windows(own_dense, part, 2)[:, -ACTIVE_BARS:] <= 0).any(axis=1)
        lead_columns = (
            columns if lead_dense is own_dense else _own_block(_windows(lead_dense, part))[0]
        )
        columns = columns | _time_columns(part)
        columns |= {f"m_z{k}": lead_columns[f"z{k}"] for k in LEAD_BARS}
        for number, name in enumerate(FEATURE_NAMES):
            out[start : start + len(part), number] = np.where(quiet, np.nan, columns[name])
    out[~np.isfinite(out).all(axis=1)] = np.nan
    return out


# {
#   "責務": {"capitulation_fit": "プールした行で、ロジスティックと浅い勾配ブースティングを学習"},
#   "処理": [
#     "学習の行の平均と標準偏差で標準化する(ロジスティックのC=0.05)",
#     "勾配ブースティングは、深さ3、学習率0.05、150本、葉の最小件数は行数に応じて最大800",
#     "予測は、2つの上がる確率の平均から0.5を引いた値(正が上がる、大きさが自信)"
#   ],
#   "引数": {"matrix": "学習の行×特徴(nanなし)", "up": "先リターンが正なら1", "sample_weight": "行ごとの時間減衰の重み(省略は全部同じ)"},
#   "戻り値": {"predict": "特徴の行列から、確率-0.5を返す関数"},
#   "補足": ["片方の向きしか学習の行にない場合は、確率を一定にして見送りに近づけます"]
# }
def capitulation_fit(matrix: np.ndarray, up: np.ndarray, sample_weight: np.ndarray | None = None):
    mean, spread = matrix.mean(axis=0), matrix.std(axis=0)
    spread = np.where(spread > 1e-9, spread, 1.0)
    if up.min() == up.max():
        constant = float(up[0]) - 0.5
        return lambda values: np.full(len(values), constant)
    logit = LogisticRegression(C=0.05, max_iter=300).fit(
        (matrix - mean) / spread, up, sample_weight=sample_weight
    )
    boost = HistGradientBoostingClassifier(
        max_depth=3, max_iter=150, learning_rate=0.05, l2_regularization=10.0,
        min_samples_leaf=int(min(800, max(20, len(up) // 200))), random_state=0,
    ).fit(matrix, up, sample_weight=sample_weight)  # fmt: skip

    def predict(values: np.ndarray) -> np.ndarray:
        first = logit.predict_proba((values - mean) / spread)[:, 1]
        second = boost.predict_proba(values)[:, 1]
        return (first + second) / 2.0 - 0.5

    return predict


# {
#   "責務": {"pool_members": "プールする銘柄の行と、動きを渡すBTCの行を選ぶ"},
#   "引数": {"frame": "対象の行(銘柄名、足、peersを持つ)"},
#   "戻り値": {"members": "銘柄から行の表(対象を含む)", "lead": "BTCの1分足"},
#   "エラー": {"ValueError": "銘柄名や足がない、対象が暗号資産の4銘柄でない、BTCの足がない"}
# }
def pool_members(frame: Frame) -> tuple[Mapping[str, Frame], Series]:
    if frame.symbol is None or frame.series is None or frame.pos is None:
        raise ValueError("銘柄名か1分足がない行では、急落後の反発の手法を使えません")
    if frame.symbol not in CAP_SYMBOLS:
        raise ValueError(f"対象の銘柄が{'、'.join(CAP_SYMBOLS)}ではありません: {frame.symbol}")
    if frame.step_min % LATTICE_MIN:
        raise ValueError(f"予測の間隔が{LATTICE_MIN}分の倍数ではありません")
    members = {frame.symbol: frame}
    for name, item in (frame.peers or {}).items():
        if name in CAP_SYMBOLS and name != frame.symbol and item.series is not None:
            members[name] = item
    if LEAD_SYMBOL not in members:
        raise ValueError(f"{LEAD_SYMBOL}の足がありません(動きを渡せません)")
    lead = members[LEAD_SYMBOL].series
    assert lead is not None
    return members, lead
