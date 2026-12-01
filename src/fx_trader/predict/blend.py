# {
#   "責務": {"blend": "予想役の予想を、場面ごとの成績で重み付けして1つの期待値に合算する"},
#   "補足": [
#     "予想は価格差の期待値です。向きは期待値の符号、建てるかは期待値と費用の比べ方で決めます",
#     "重みと学習は、結果が確定した成績だけを使います。確定の時刻が予測の時刻以前の行です",
#     "3方式は、均等(基準)、成績で重み付け、学習で重み付けです"
#   ]
# }
from dataclasses import dataclass

import numpy as np

# 3方式の名前。均等が基準
METHODS: tuple[str, ...] = ("equal", "performance", "learned")
# 場面の数。時間帯4×値動き2×流れの強さ2
SCENE_COUNT = 16
# 結果が確定しない行の、確定の時刻。どの予測の時刻より後
NEVER_KNOWN_MS = 2**62
_DAY_MS = 86_400_000
_HOUR_MS = 3_600_000
# 日本時間はUTCより9時間先
_JST_HOURS = 9
# 成績のばらつきがこれ以下なら、割り算をしない
_TINY = 1e-12
# 成績(平均÷ばらつき)を求めるのに必要な件数。2件では偶然の高い成績に重みが集中するので30にする
_MIN_COUNT = 30
# ばらつきの下限。損益の二乗平均の平方根に対する割合。ばらつきが極小の少件数に重みが集中しない
_SPREAD_FLOOR_SHARE = 0.25
# 成績(平均÷ばらつき)の上限。1件ごとのシャープがこれを超えるのは偶然とみなす
_SCORE_CAP = 1.0
# 時間帯の境目(日本時間の時)。早朝は3時から9時、東京は9時から16時、欧州は16時から22時、残りが米国
_BAND_STARTS = (3, 9, 16, 22)
# 場面の軸ごとの、ワンホットの列の数。時間帯4、値動き2、流れの強さ2
_AXIS_WIDTH = 8


# {
#   "責務": {"BlendSettings": "合算の初期値を保持する。値は提案で、結果を見て見直す"},
#   "フィールド": {
#     "half_life_days": "古い成績が半分の重みになる日数",
#     "shrink_count": "場面の成績を全場面に近づける件数。件数÷(件数+この値)が場面の側の重み",
#     "adx_min": "流れが強いとするADXの下限(ADX÷100の値)",
#     "vol_window_days": "値動きが大きいかを比べる、直近の平均の日数",
#     "refit_days": "学習で重み付けする模型を学習し直す日数",
#     "min_fit_rows": "模型を学習するのに必要な、結果が確定した行の数",
#     "ridge": "模型の正則化の強さ。入力の二乗の平均に対する倍率"
#   }
# }
@dataclass(frozen=True)
class BlendSettings:
    half_life_days: float = 20.0
    shrink_count: int = 100
    adx_min: float = 0.25
    vol_window_days: int = 20
    refit_days: int = 7
    min_fit_rows: int = 200
    ridge: float = 1.0


# {
#   "責務": {"Blended": "合算した期待値と、予想役ごとの重みを保持する"},
#   "フィールド": {
#     "ev": "行ごとの合算した期待値(価格差)。建てない行はnan",
#     "weights": "行と予想役ごとの重み。使える予想役で合計が1。重みがない行は全部0"
#   }
# }
@dataclass(frozen=True, eq=False)
class Blended:
    ev: np.ndarray
    weights: np.ndarray | None


# {
#   "責務": {"scene_codes": "予測の時刻と2つの条件から、場面の番号を作る"},
#   "処理": [
#     "日本時間の時から、早朝、東京、欧州、米国の時間帯を決める",
#     "時間帯×4、値動きが大きいか×2、流れが強いか+1の番号にする"
#   ],
#   "引数": {
#     "ts_ms": "予測の時刻のUTCエポックミリ秒", "high_vol": "値動きが直近の平均を超える行はTrue",
#     "strong_trend": "ADXが下限以上の行はTrue"
#   },
#   "戻り値": {"codes": "0からSCENE_COUNT-1の番号(int8)"}
# }
def scene_codes(ts_ms: np.ndarray, high_vol: np.ndarray, strong_trend: np.ndarray) -> np.ndarray:
    hour = (np.asarray(ts_ms) // _HOUR_MS + _JST_HOURS) % 24
    band = np.select(
        [
            (hour >= _BAND_STARTS[0]) & (hour < _BAND_STARTS[1]),
            (hour >= _BAND_STARTS[1]) & (hour < _BAND_STARTS[2]),
            (hour >= _BAND_STARTS[2]) & (hour < _BAND_STARTS[3]),
        ],
        [0, 1, 2],
        default=3,
    )
    return (band * 4 + 2 * np.asarray(high_vol, dtype=int) + np.asarray(strong_trend)).astype(
        np.int8
    )


# {
#   "責務": {"trailing_mean": "各時刻で終わる、直近の期間の値の平均を返す"},
#   "処理": ["累積和から、時刻の前の期間(時刻から期間を引いた時刻より後、時刻まで)の平均を求める"],
#   "引数": {
#     "ts_ms": "時刻(昇順)", "values": "有限な値", "window_ms": "期間の長さ"
#   },
#   "戻り値": {"mean": "行ごとの平均。その時刻より後の値は使わない"}
# }
def trailing_mean(ts_ms: np.ndarray, values: np.ndarray, window_ms: int) -> np.ndarray:
    total = np.concatenate([[0.0], np.cumsum(np.asarray(values, dtype=np.float64))])
    first = np.searchsorted(ts_ms, ts_ms - window_ms, side="right")
    stop = np.arange(1, len(ts_ms) + 1)
    return (total[stop] - total[first]) / (stop - first)


# {
#   "責務": {"expert_net": "予想役ごとに、予想の向きで建てた場合の、費用を引いた損益を求める"},
#   "処理": [
#     "予想の符号×実際の変化−費用を、予想の向きがあり結果がある行だけ求める"
#   ],
#   "引数": {
#     "forecasts": "行×予想役の期待値(価格差)。予想がない行はnan", "cost": "行ごとの往復の費用",
#     "outcome": "行ごとの実際の変化。結果がない行はnan"
#   },
#   "戻り値": {"net": "行×予想役の損益。成績に入らない行はnan"}
# }
def expert_net(forecasts: np.ndarray, cost: np.ndarray, outcome: np.ndarray) -> np.ndarray:
    side = np.sign(forecasts)
    net = side * np.asarray(outcome)[:, None] - np.asarray(cost)[:, None]
    return np.where((side != 0) & np.isfinite(net), net, np.nan)


# {
#   "責務": {"equal_blend": "使える予想役の期待値を、同じ重みで平均する(基準)"},
#   "処理": ["予想がある予想役だけを同じ重みにして平均する。1つもなければnan"],
#   "引数": {"forecasts": "行×予想役の期待値。予想がない行はnan"},
#   "戻り値": {"blended": "合算した期待値と重み"}
# }
def equal_blend(forecasts: np.ndarray) -> Blended:
    available = np.isfinite(forecasts)
    return _combine(forecasts, available.astype(np.float64))


# {
#   "責務": {"performance_blend": "場面ごとの確定した成績で重み付けして、期待値を合算する"},
#   "処理": [
#     "予想役ごとに、確定した行の損益から、場面ごとと全場面の重み付きの平均とばらつきを求める",
#     "結果が確定した時刻が予測の時刻以前の行だけを、時刻の順に加えていく",
#     "古い成績は、半減期で重みを小さくする",
#     "成績は平均÷ばらつき。場面の成績は、件数÷(件数+shrink_count)で全場面の成績に近づける",
#     "成績が0以下か、成績がない予想役は重み0にする。残りは成績に比例させる",
#     "予想がある予想役の重みで期待値を平均する。重みが全部0なら建てない(nan)"
#   ],
#   "引数": {
#     "ts_ms": "予測の時刻(昇順)", "forecasts": "行×予想役の期待値", "cost": "行ごとの往復の費用",
#     "outcome": "行ごとの実際の変化",
#     "known_ms": "行ごとの、結果が確定する時刻。確定しない行はNEVER_KNOWN_MS",
#     "scene": "行ごとの場面の番号", "settings": "合算の設定"
#   },
#   "戻り値": {"blended": "合算した期待値と重み"},
#   "補足": [
#     "結果が確定する前の行の成績は、どの行の重みにも入りません",
#     "重みは行ごとに、その行の時刻で確定した成績だけから決まります"
#   ]
# }
def performance_blend(
    *,
    ts_ms: np.ndarray,
    forecasts: np.ndarray,
    cost: np.ndarray,
    outcome: np.ndarray,
    known_ms: np.ndarray,
    scene: np.ndarray,
    settings: BlendSettings,
) -> Blended:
    rows, count = forecasts.shape
    net = expert_net(forecasts, cost, outcome)
    order = np.argsort(known_ms, kind="stable")
    # 行ごとに、確定した結果の数。確定の時刻が予測の時刻以前の行を数える
    known = np.searchsorted(known_ms[order], ts_ms, side="right")
    origin = int(ts_ms[0]) if rows else 0
    half_life_ms = settings.half_life_days * _DAY_MS
    # 時刻の差で重みを小さくする代わりに、新しい成績ほど大きい重みを持たせる。比で使うので同じ結果
    total = _Totals(count)
    weights = np.zeros((rows, count))
    cache: dict[int, np.ndarray] = {}
    added = 0
    for row in range(rows):
        if known[row] > added:
            batch = order[added : known[row]]
            age = (known_ms[batch] - origin) / half_life_ms
            total.add(scene[batch], net[batch], np.exp2(age))
            added = int(known[row])
            cache.clear()
        code = int(scene[row])
        if code not in cache:
            cache[code] = total.weights(code, settings.shrink_count)
        weights[row] = cache[code]
    return _combine(forecasts, weights)


# {
#   "責務": {"learned_blend": "予想役の出力と場面から、合算する模型を学習して期待値を求める"},
#   "処理": [
#     "予想役の期待値をATRで割り、場面の軸ごとのワンホットとの積も入力にする",
#     "目標は実際の変化÷ATR。入力と目標がそろう行で、リッジ回帰を学習する",
#     "学習し直す日数ごとの区間の開始の時刻より前に、結果が確定した行だけで学習する",
#     "区間の行を予測して、ATRを掛けて価格差にする。学習の行が足りない区間は建てない(nan)"
#   ],
#   "引数": {
#     "ts_ms": "予測の時刻(昇順)", "forecasts": "行×予想役の期待値", "atr": "行ごとのATR",
#     "outcome": "行ごとの実際の変化", "known_ms": "行ごとの、結果が確定する時刻",
#     "scene": "行ごとの場面の番号", "settings": "合算の設定"
#   },
#   "戻り値": {"ev": "行ごとの合算した期待値。出せない行はnan"},
#   "補足": ["区間の開始の時刻は、最初の行から学習し直す日数ずつ進めた時刻です"]
# }
def learned_blend(
    *,
    ts_ms: np.ndarray,
    forecasts: np.ndarray,
    atr: np.ndarray,
    outcome: np.ndarray,
    known_ms: np.ndarray,
    scene: np.ndarray,
    settings: BlendSettings,
) -> np.ndarray:
    rows = len(ts_ms)
    ev = np.full(rows, np.nan)
    if not rows:
        return ev
    valid_atr = np.isfinite(atr) & (atr > 0)
    safe_atr = np.where(valid_atr, atr, 1.0)
    inputs = _design(np.nan_to_num(forecasts / safe_atr[:, None]), scene)
    # 予想役が1つもない行は、予測も学習もしない
    usable = valid_atr & np.isfinite(forecasts).any(axis=1)
    target = outcome / safe_atr
    trainable = usable & np.isfinite(target)
    step_ms = settings.refit_days * _DAY_MS
    origin = int(ts_ms[0])
    block = (ts_ms - origin) // step_ms
    for number in np.unique(block):
        rows_in = np.flatnonzero((block == number) & usable)
        if not len(rows_in):
            continue
        edge = origin + int(number) * step_ms
        fit = np.flatnonzero(trainable & (known_ms <= edge))
        if len(fit) < settings.min_fit_rows:
            continue
        beta = _ridge(inputs[fit], target[fit], settings.ridge)
        ev[rows_in] = inputs[rows_in] @ beta * atr[rows_in]
    return ev


# {
#   "責務": {"_Totals": "場面と予想役ごとの、重み付きの損益の合計を保持する"},
#   "フィールド": {
#     "weight": "場面×予想役の重みの合計", "first": "重み×損益の合計",
#     "second": "重み×損益の二乗の合計",
#     "count": "場面×予想役の件数"
#   }
# }
class _Totals:
    # {
    #   "責務": {"__init__": "全部0の合計を作る"},
    #   "処理": ["場面と予想役の大きさの配列を作る"],
    #   "引数": {"experts": "予想役の数"},
    #   "戻り値": []
    # }
    def __init__(self, experts: int) -> None:
        shape = (SCENE_COUNT, experts)
        self.weight = np.zeros(shape)
        self.first = np.zeros(shape)
        self.second = np.zeros(shape)
        self.count = np.zeros(shape)

    # {
    #   "責務": {"add": "確定した行の損益を、場面ごとに合計へ加える"},
    #   "処理": ["損益がある予想役だけ、重みと損益と二乗を加える"],
    #   "引数": {
    #     "scene": "行ごとの場面の番号", "net": "行×予想役の損益。nanは加えない",
    #     "weight": "行ごとの重み"
    #   },
    #   "戻り値": [],
    #   "副作用": {"合計": "加える"}
    # }
    def add(self, scene: np.ndarray, net: np.ndarray, weight: np.ndarray) -> None:
        present = np.isfinite(net)
        values = np.where(present, net, 0.0)
        weights = weight[:, None] * present
        np.add.at(self.weight, scene, weights)
        np.add.at(self.first, scene, weights * values)
        np.add.at(self.second, scene, weights * values * values)
        np.add.at(self.count, scene, present)

    # {
    #   "責務": {"weights": "場面での、予想役ごとの重みを求める"},
    #   "処理": [
    #     "全場面と場面の成績(平均÷ばらつき)を求める",
    #     "場面の件数が下限以上なら、件数÷(件数+縮める件数)で全場面に近づける",
    #     "全場面の件数が足りない予想役と、成績が0以下の予想役は0にする"
    #   ],
    #   "引数": {"code": "場面の番号", "shrink": "縮める件数"},
    #   "戻り値": {"weights": "予想役ごとの0以上の重み(合計は1とは限らない)"}
    # }
    def weights(self, code: int, shrink: int) -> np.ndarray:
        everything = _score(
            self.weight.sum(axis=0),
            self.first.sum(axis=0),
            self.second.sum(axis=0),
            self.count.sum(axis=0),
        )
        local = _score(self.weight[code], self.first[code], self.second[code], self.count[code])
        count = self.count[code]
        share = np.where(count >= _MIN_COUNT, count / (count + shrink), 0.0)
        score = share * local + (1 - share) * everything
        has_record = self.count.sum(axis=0) >= _MIN_COUNT
        return np.where(has_record, np.maximum(score, 0.0), 0.0)


# {
#   "責務": {"_score": "重み付きの合計から、平均÷ばらつきを求める"},
#   "処理": ["件数が30未満の予想役は0にする", "ばらつきは二乗平均の平方根の25%を下限にし、成績は1を上限にする"],
#   "引数": {
#     "weight": "重みの合計", "first": "重み×損益の合計", "second": "重み×損益の二乗の合計",
#     "count": "件数"
#   },
#   "戻り値": {"score": "予想役ごとの成績"}
# }
def _score(
    weight: np.ndarray, first: np.ndarray, second: np.ndarray, count: np.ndarray
) -> np.ndarray:
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = first / weight
        spread = np.sqrt(np.maximum(second / weight - mean * mean, 0.0))
        # ばらつきが極小でも、二乗平均の平方根の一定割合を下限にして、少件数の高い成績を避ける
        spread = np.maximum(spread, _SPREAD_FLOOR_SHARE * np.sqrt(np.maximum(second / weight, 0.0)))
        score = np.minimum(mean / spread, _SCORE_CAP)
    return np.where((count >= _MIN_COUNT) & (spread > _TINY) & np.isfinite(score), score, 0.0)


# {
#   "責務": {"_combine": "予想がある予想役の重みで期待値を平均する"},
#   "処理": [
#     "予想がない予想役の重みは0にして、重みの合計を1にする",
#     "重みの合計が0の行は、期待値をnanにする"
#   ],
#   "引数": {"forecasts": "行×予想役の期待値", "weights": "行×予想役の0以上の重み"},
#   "戻り値": {"blended": "合算した期待値と、正規化した重み"}
# }
def _combine(forecasts: np.ndarray, weights: np.ndarray) -> Blended:
    used = np.where(np.isfinite(forecasts), weights, 0.0)
    total = used.sum(axis=1)
    normal = np.divide(used, total[:, None], out=np.zeros_like(used), where=total[:, None] > 0)
    ev = np.where(total > 0, (normal * np.nan_to_num(forecasts)).sum(axis=1), np.nan)
    return Blended(ev, normal)


# {
#   "責務": {"_design": "予想役の値と場面から、模型の入力の行列を作る"},
#   "処理": [
#     "予想役の値、予想役の値×場面の軸のワンホットの順に並べる",
#     "ワンホットは、時間帯4、値動き2、流れの強さ2"
#   ],
#   "引数": {"scaled": "行×予想役のATRで割った期待値(欠けは0)", "scene": "行ごとの場面の番号"},
#   "戻り値": {"matrix": "行×(予想役の数×9)の行列"}
# }
def _design(scaled: np.ndarray, scene: np.ndarray) -> np.ndarray:
    code = np.asarray(scene, dtype=int)
    hot = np.zeros((len(code), _AXIS_WIDTH))
    rows = np.arange(len(code))
    hot[rows, code // 4] = 1.0
    hot[rows, 4 + (code // 2) % 2] = 1.0
    hot[rows, 6 + code % 2] = 1.0
    products = (scaled[:, :, None] * hot[:, None, :]).reshape(len(code), -1)
    return np.hstack([scaled, products])


# {
#   "責務": {"_ridge": "リッジ回帰の係数を、閉じた式で求める"},
#   "処理": ["正則化は、入力の二乗の平均の合計に比例させて、入力の大きさによらない強さにする"],
#   "引数": {"x": "入力の行列", "y": "目標", "strength": "正則化の強さの倍率"},
#   "戻り値": {"beta": "係数。切片はなし"}
# }
def _ridge(x: np.ndarray, y: np.ndarray, strength: float) -> np.ndarray:
    gram = x.T @ x
    alpha = strength * np.trace(gram) / max(gram.shape[0], 1) + _TINY
    return np.linalg.solve(gram + alpha * np.eye(gram.shape[0]), x.T @ y)
