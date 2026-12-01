# {
#   "責務": {"sim": "記録した先行遅行を遅れと気配で模擬し、前半で選んだ条件を後半で判定する"},
#   "補足": [
#     "合図は、Binanceの値動きとGMOコインの中値の値動きの差(遅れの残り)です",
#     "合図の大きさの基準は、過去1時間の差のばらつきです。先の値は使いません",
#     "建ては合図に遅れを足した時刻の売値(売りは買値)、決済は保有の後の反対側です",
#     "時刻は全部、手元で受け取った時刻です。手元で判断と注文ができる時刻だからです",
#     "条件の組は事前に決めた27通りで、前半で1つ選び、後半だけで判定します。遅れは選びません",
#     "設計は docs/features/lead-lag.md です"
#   ]
# }
import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from statistics import NormalDist

import numpy as np

# 事前に決めた条件の組。窓(ミリ秒)、合図の大きさ(ばらつきの倍数)、保有(秒)
WINDOWS_MS: tuple[int, ...] = (1000, 3000, 10000)
THRESHOLDS: tuple[float, ...] = (3.0, 4.0, 5.0)
HOLDS_S: tuple[int, ...] = (10, 30, 60)
# 合図の基準のばらつきを測る過去の長さ(ミリ秒)
SIGMA_LOOKBACK_MS = 3_600_000
# 気配の記録がこれより長く途切れたら、その間は建てない(ミリ秒)
MAX_QUOTE_GAP_MS = 30_000
# 暗号資産の証拠金の持ち越し費用の時刻(日本時間6時 = UTC21時)と1回の割合
_CARRY_UTC_HOUR = 21
_CARRY_RATE = 0.0004
_DAY_MS = 86_400_000
_HOUR_MS = 3_600_000


# {
#   "責務": {"SimConfig": "1つの条件の組"},
#   "フィールド": {
#     "window_ms": "値動きを測る窓(ミリ秒)", "threshold": "合図の大きさ(ばらつきの倍数)",
#     "hold_s": "保有の秒数", "latency_ms": "合図から約定までの遅れ(ミリ秒)"
#   }
# }
@dataclass(frozen=True)
class SimConfig:
    window_ms: int
    threshold: float
    hold_s: int
    latency_ms: int

    # {
    #   "責務": {"label": "条件の組を短い文字にする"},
    #   "処理": ["窓、倍数、保有、遅れを並べる"],
    #   "引数": {},
    #   "戻り値": {"text": "表示の文字"}
    # }
    def label(self) -> str:
        return (
            f"窓{self.window_ms / 1000:g}s {self.threshold:g}σ "
            f"保有{self.hold_s}s 遅れ{self.latency_ms / 1000:g}s"
        )


# {
#   "責務": {"Trade": "模擬の取引の1件"},
#   "フィールド": {
#     "entry_ms": "建てた時刻", "exit_ms": "決済した時刻", "side": "買いは1、売りは-1",
#     "entry_price": "建値", "exit_price": "決済の価格", "net_bp": "費用を引いた損益(bp)",
#     "thin": "最良の気配の数量が注文の数量より少なかったか"
#   }
# }
@dataclass(frozen=True)
class Trade:
    entry_ms: int
    exit_ms: int
    side: int
    entry_price: float
    exit_price: float
    net_bp: float
    thin: bool


# {
#   "責務": {"Summary": "取引の成績のまとめ"},
#   "フィールド": {
#     "n": "取引の数", "mean_bp": "1回の平均(bp)", "t": "時間ごとに束ねたt値",
#     "hit": "勝った取引の割合", "days": "取引のあった日の数", "win_days": "勝ちの日の割合",
#     "yen_total": "注文の金額で直した損益の合計(円)", "yen_per_day": "日の平均(円)",
#     "worst_day_yen": "最も悪い日(円)", "thin_ratio": "数量が足りなかった取引の割合"
#   }
# }
@dataclass(frozen=True)
class Summary:
    n: int
    mean_bp: float
    t: float
    hit: float
    days: int
    win_days: float
    yen_total: float
    yen_per_day: float
    worst_day_yen: float
    thin_ratio: float


# {
#   "責務": {"Market": "1つの組の、記録を時刻の格子にそろえた系列"},
#   "フィールド": {
#     "times": "格子の時刻(手元で受け取った時刻、ミリ秒)", "lead": "Binanceの価格の対数",
#     "mid": "GMOコインの中値の対数", "bid": "最良の買値", "ask": "最良の売値",
#     "bid_size": "最良の買値の数量", "ask_size": "最良の売値の数量",
#     "live": "両方の記録が新しく、建ててよい格子か"
#   }
# }
@dataclass
class Market:
    times: np.ndarray
    lead: np.ndarray
    mid: np.ndarray
    bid: np.ndarray
    ask: np.ndarray
    bid_size: np.ndarray
    ask_size: np.ndarray
    live: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=bool))


# {
#   "責務": {"_asof": "格子の時刻ごとに、その時刻までに受け取った最後の行の番号を返す"},
#   "処理": ["受け取った時刻の列を二分探索する", "まだ1行もない時刻は-1にする"],
#   "引数": {"event_ms": "行の受け取った時刻(昇順)", "grid": "格子の時刻"},
#   "戻り値": {"index": "行の番号。なければ-1"}
# }
def _asof(event_ms: np.ndarray, grid: np.ndarray) -> np.ndarray:
    return np.searchsorted(event_ms, grid, side="right") - 1


# {
#   "責務": {"build_market": "先行する側の区切りとGMOコインの気配を、同じ時刻の格子にそろえる"},
#   "処理": [
#     "両方がそろう期間に、step_msごとの格子を作る",
#     "格子の時刻までに受け取った最後の値を使う(先の値は使わない)",
#     "両方の最後の受け取りが30秒以内の格子だけを、建ててよい格子にする"
#   ],
#   "引数": {
#     "ticks": "(受け取った時刻, 配信元の時刻, 価格)の列",
#     "tops": "(受け取った時刻, 配信元の時刻, 買値, 買値の数量, 売値, 売値の数量)の列",
#     "step_ms": "格子の間隔(ミリ秒)"
#   },
#   "戻り値": {"market": "そろえた系列。重なる期間がなければNone"},
#   "補足": [
#     "気配は変わった時だけ保存しているため、途切れの判定は先行する側より甘くなります",
#     "先行する側は約定のない時間があるため、途切れの判定に使いません。気配の側だけで判定します"
#   ]
# }
def build_market(
    ticks: Sequence[tuple[int, int, float]],
    tops: Sequence[tuple[int, int, float, float, float, float]],
    step_ms: int = 100,
) -> Market | None:
    if not ticks or not tops:
        return None
    tick_ms = np.fromiter((row[0] for row in ticks), dtype=np.int64, count=len(ticks))
    tick_px = np.fromiter((row[2] for row in ticks), dtype=np.float64, count=len(ticks))
    top_arr = np.asarray([row[:1] + row[2:] for row in tops], dtype=np.float64)
    top_ms = top_arr[:, 0].astype(np.int64)
    start = max(int(tick_ms[0]), int(top_ms[0]))
    end = min(int(tick_ms[-1]), int(top_ms[-1]))
    if end - start < step_ms * 10:
        return None
    grid = np.arange(start, end, step_ms, dtype=np.int64)
    ti = _asof(tick_ms, grid)
    qi = _asof(top_ms, grid)
    ok = (ti >= 0) & (qi >= 0)
    ti = np.clip(ti, 0, None)
    qi = np.clip(qi, 0, None)
    bid = top_arr[qi, 1]
    bid_size = top_arr[qi, 2]
    ask = top_arr[qi, 3]
    ask_size = top_arr[qi, 4]
    # 気配の受け取りが途切れた格子では建てない。変わらない気配は保存しないため厳しめ
    gap = np.diff(top_ms, prepend=top_ms[0])
    next_gap = np.r_[gap[1:], 0][qi]
    fresh = (grid - top_ms[qi] <= MAX_QUOTE_GAP_MS) & (next_gap <= MAX_QUOTE_GAP_MS)
    valid = ok & fresh & (bid > 0) & (ask >= bid)
    with np.errstate(divide="ignore", invalid="ignore"):
        mid = np.log((bid + ask) / 2)
        lead = np.log(tick_px[ti])
    return Market(grid, lead, mid, bid, ask, bid_size, ask_size, valid)


# {
#   "責務": {"_rolling_sigma": "差の系列の、過去の長さのばらつきを格子ごとに求める"},
#   "処理": [
#     "累積和で、各格子より前のlookback個の平均と二乗の平均を出す",
#     "その格子自身は含めない(先の値を使わない)",
#     "個数が足りない格子はNaNにする"
#   ],
#   "引数": {"values": "差の系列(NaNは0として数えない)", "lookback": "過去の格子の数"},
#   "戻り値": {"sigma": "ばらつき"}
# }
def _rolling_sigma(values: np.ndarray, lookback: int) -> np.ndarray:
    finite = np.isfinite(values)
    x = np.where(finite, values, 0.0)
    c1 = np.r_[0.0, np.cumsum(x)]
    c2 = np.r_[0.0, np.cumsum(x * x)]
    cn = np.r_[0, np.cumsum(finite.astype(np.int64))]
    idx = np.arange(len(values))
    lo = np.clip(idx - lookback, 0, None)
    # [lo, idx) の範囲。idx自身は含めない
    n = cn[idx] - cn[lo]
    s1 = c1[idx] - c1[lo]
    s2 = c2[idx] - c2[lo]
    with np.errstate(divide="ignore", invalid="ignore"):
        mean = s1 / n
        var = s2 / n - mean * mean
    sigma = np.sqrt(np.clip(var, 0.0, None))
    sigma[n < lookback // 2] = np.nan
    return sigma


# {
#   "責務": {"_crosses_carry": "建玉が持ち越しの時刻をまたぐ回数を数える"},
#   "処理": ["UTC21時の区切りの番号の差を取る"],
#   "引数": {"entry_ms": "建てた時刻", "exit_ms": "決済した時刻"},
#   "戻り値": {"count": "またいだ回数"}
# }
def _crosses_carry(entry_ms: int, exit_ms: int) -> int:
    offset = (24 - _CARRY_UTC_HOUR) * _HOUR_MS
    return (exit_ms + offset) // _DAY_MS - (entry_ms + offset) // _DAY_MS


# {
#   "責務": {"simulate": "1つの条件の組で、記録の期間を模擬して取引の列を返す"},
#   "処理": [
#     "窓の値動きの差を求め、過去1時間のばらつきで割って合図にする",
#     "合図が出た格子から遅れの後の格子で、買いは売値、売りは買値で建てる",
#     "保有の秒数の後の格子で反対側の気配で決済する",
#     "建玉は1つだけにし、決済の後の合図だけを使う",
#     "手数料と持ち越し費用を引く"
#   ],
#   "引数": {
#     "market": "そろえた系列", "config": "条件の組", "step_ms": "格子の間隔",
#     "notional_yen": "1回の注文の金額(円)。気配の数量との比べに使う",
#     "fee_rate": "片道の手数料の割合",
#     "start_ms": "建ててよい期間の始め(含む)", "end_ms": "建ててよい期間の終わり(含まない)"
#   },
#   "戻り値": {"trades": "取引の列"}
# }
def simulate(
    market: Market,
    config: SimConfig,
    *,
    step_ms: int = 100,
    notional_yen: float = 0.0,
    fee_rate: float = 0.0,
    start_ms: int | None = None,
    end_ms: int | None = None,
) -> list[Trade]:
    w = max(1, config.window_ms // step_ms)
    lat = max(0, -(-config.latency_ms // step_ms))
    hold = max(1, config.hold_s * 1000 // step_ms)
    n = len(market.times)
    if n <= w + lat + hold:
        return []
    gap = np.full(n, np.nan)
    gap[w:] = (market.lead[w:] - market.lead[:-w]) - (market.mid[w:] - market.mid[:-w])
    gap[~(market.live & np.r_[np.zeros(w, dtype=bool), market.live[:-w]])] = np.nan
    sigma = _rolling_sigma(gap, SIGMA_LOOKBACK_MS // step_ms)
    with np.errstate(divide="ignore", invalid="ignore"):
        z = gap / sigma
    fire = np.isfinite(z) & (np.abs(z) > config.threshold)
    if start_ms is not None:
        fire &= market.times >= start_ms
    if end_ms is not None:
        fire &= market.times < end_ms
    trades: list[Trade] = []
    free_at = -1
    for i in np.flatnonzero(fire):
        if i < free_at:
            continue
        e = i + lat
        x = e + hold
        if x >= n or not (market.live[e] and market.live[x]):
            continue
        side = 1 if z[i] > 0 else -1
        if side > 0:
            entry, exit_ = market.ask[e], market.bid[x]
            qty = notional_yen / entry
            thin = qty > 0 and (market.ask_size[e] < qty or market.bid_size[x] < qty)
        else:
            entry, exit_ = market.bid[e], market.ask[x]
            qty = notional_yen / entry
            thin = qty > 0 and (market.bid_size[e] < qty or market.ask_size[x] < qty)
        gross = side * math.log(exit_ / entry) * 1e4
        entry_ms = int(market.times[e])
        exit_ms = int(market.times[x])
        cost = 2 * fee_rate * 1e4 + _crosses_carry(entry_ms, exit_ms) * _CARRY_RATE * 1e4
        trades.append(
            Trade(entry_ms, exit_ms, side, float(entry), float(exit_), gross - cost, thin)
        )
        free_at = x + 1
    return trades


# {
#   "責務": {"summarize": "取引の列を成績にまとめる"},
#   "処理": [
#     "1回の平均と勝った割合を出す",
#     "t値は、1時間ごとの損益の和で束ねた標準誤差で出す(近い取引の相関を見込む)",
#     "日本時間の日ごとに損益を足し、勝ちの日の割合と日の平均と最も悪い日を出す",
#     "円は、取引ごとに注文の金額を掛けて出す"
#   ],
#   "引数": {"trades": "取引の列", "notional_yen": "1回の注文の金額(円)"},
#   "戻り値": {"summary": "成績"}
# }
def summarize(trades: Sequence[Trade], notional_yen: float) -> Summary:
    if not trades:
        return Summary(0, 0.0, 0.0, 0.0, 0, 0.0, 0.0, 0.0, 0.0, 0.0)
    bp = np.array([trade.net_bp for trade in trades])
    entry = np.array([trade.entry_ms for trade in trades], dtype=np.int64)
    yen = bp / 1e4 * notional_yen
    mean = float(bp.mean())
    hours, inverse = np.unique(entry // _HOUR_MS, return_inverse=True)
    sums = np.bincount(inverse, bp)
    counts = np.bincount(inverse)
    se = math.sqrt(float(((sums - mean * counts) ** 2).sum())) / len(bp)
    t = mean / se if se > 0 else 0.0
    # 日本時間の日(UTC+9)で日を分ける
    days, day_inv = np.unique((entry + 9 * _HOUR_MS) // _DAY_MS, return_inverse=True)
    day_yen = np.bincount(day_inv, yen)
    return Summary(
        n=len(bp),
        mean_bp=mean,
        t=float(t),
        hit=float((bp > 0).mean()),
        days=len(days),
        win_days=float((day_yen > 0).mean()),
        yen_total=float(yen.sum()),
        yen_per_day=float(day_yen.mean()),
        worst_day_yen=float(day_yen.min()),
        thin_ratio=float(np.mean([trade.thin for trade in trades])),
    )


# {
#   "責務": {"grid": "事前に決めた条件の組を、決めた遅れで全部作る"},
#   "処理": ["窓、倍数、保有の全部の組み合わせを作る"],
#   "引数": {"latency_ms": "遅れ(ミリ秒)"},
#   "戻り値": {"configs": "条件の組の列(27通り)"}
# }
def grid(latency_ms: int) -> list[SimConfig]:
    return [
        SimConfig(window, threshold, hold, latency_ms)
        for window in WINDOWS_MS
        for threshold in THRESHOLDS
        for hold in HOLDS_S
    ]


# {
#   "責務": {"PairResult": "1つの組の、選んだ条件と判定"},
#   "フィールド": {
#     "symbol": "GMOコインの銘柄", "chosen": "前半で選んだ条件", "select": "前半の成績",
#     "judge": "後半の成績", "sensitivity": "選んだ条件で遅れだけを変えた後半の成績",
#     "passed": "後半で通過したか", "required_t": "通過に要るt値"
#   }
# }
@dataclass(frozen=True)
class PairResult:
    symbol: str
    chosen: SimConfig | None
    select: Summary | None
    judge: Summary | None
    sensitivity: dict[int, Summary]
    passed: bool
    required_t: float


# {
#   "責務": {"required_t": "判定する組の数で補正した、通過に要るt値を返す"},
#   "処理": ["片側5%をボンフェローニで組の数で割り、正規分布の点にする"],
#   "引数": {"trials": "判定する組の数"},
#   "戻り値": {"t": "要るt値"},
#   "補足": ["前半の選択は後半と重ならないため、条件の27通りでは割りません"]
# }
def required_t(trials: int) -> float:
    return NormalDist().inv_cdf(1 - 0.05 / max(1, trials))


# {
#   "責務": {"evaluate_pair": "1つの組で、前半で条件を選び、後半で1回判定する"},
#   "処理": [
#     "前半(split_msより前)で27通りを模擬し、30件以上の中でt値の最も大きい条件を選ぶ",
#     "選んだ条件で後半を模擬する",
#     "後半の取引が30件以上、平均がプラス、t値が要る値以上なら通過にする",
#     "選んだ条件で、遅れだけを変えた後半の成績も出す(選びには使わない)"
#   ],
#   "引数": {
#     "symbol": "GMOコインの銘柄", "market": "そろえた系列", "split_ms": "前半と後半の境目",
#     "latency_ms": "想定の遅れ", "sensitivity_ms": "遅れの感度を見る値",
#     "notional_yen": "1回の注文の金額(円)", "fee_rate": "片道の手数料",
#     "trials": "判定する組の数", "step_ms": "格子の間隔"
#   },
#   "戻り値": {"result": "選んだ条件と判定"}
# }
def evaluate_pair(
    symbol: str,
    market: Market,
    split_ms: int,
    *,
    latency_ms: int,
    sensitivity_ms: Sequence[int],
    notional_yen: float,
    fee_rate: float,
    trials: int,
    step_ms: int = 100,
) -> PairResult:
    need = required_t(trials)
    best: tuple[float, SimConfig, Summary] | None = None
    for config in grid(latency_ms):
        trades = simulate(
            market,
            config,
            step_ms=step_ms,
            notional_yen=notional_yen,
            fee_rate=fee_rate,
            end_ms=split_ms,
        )
        summary = summarize(trades, notional_yen)
        if summary.n < 30:
            continue
        if best is None or summary.t > best[0]:
            best = (summary.t, config, summary)
    if best is None:
        return PairResult(symbol, None, None, None, {}, False, need)
    _, chosen, select = best
    judge = summarize(
        simulate(
            market,
            chosen,
            step_ms=step_ms,
            notional_yen=notional_yen,
            fee_rate=fee_rate,
            start_ms=split_ms,
        ),
        notional_yen,
    )
    sensitivity: dict[int, Summary] = {}
    for latency in sensitivity_ms:
        changed = SimConfig(chosen.window_ms, chosen.threshold, chosen.hold_s, latency)
        sensitivity[latency] = summarize(
            simulate(
                market,
                changed,
                step_ms=step_ms,
                notional_yen=notional_yen,
                fee_rate=fee_rate,
                start_ms=split_ms,
            ),
            notional_yen,
        )
    passed = judge.n >= 30 and judge.mean_bp > 0 and judge.t >= need
    return PairResult(symbol, chosen, select, judge, sensitivity, passed, need)
