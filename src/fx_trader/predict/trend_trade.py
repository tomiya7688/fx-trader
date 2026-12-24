# {
#   "責務": {"trend_trade": "流れの向きに乗る取引を、判断時点までの情報だけで模擬する。保有の長さは基準（経過の長さ・全体の中央値・固定本数）で決める"},
#   "処理": [
#     "判断は閉じた足まで。向きが0でなく、銘柄に建玉が無い時に、次の足の始値で建てる",
#     "決済は建てた足から H 本後の足の始値。決済まで同じ銘柄を建て直さない",
#     "基準は判断時点より前に終わった流れだけで作る（Pool）",
#     "費用は呼び出し側が往復の bp で渡し、円の損益は粗い損益から費用を引いて作る"
#   ],
#   "補足": [
#     "設計: docs/features/trend-duration.md（取引の模擬の節）。事前登録: config/trend_duration.toml の [trade]",
#     "この部品は価格の列だけを読みます。費用の表や取引所の読み込みは呼び出し側（scripts/research/trend_age_trade_run.py）が行います"
#   ]
# }
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np

from fx_trader.predict.trend_duration import DEFAULT_CONFIG, TrendConfig, flows_until

MS_PER_HOUR = 3_600_000
MS_PER_DAY = 86_400_000
ARMS = ("age", "median", "fixed")


# {
#   "責務": {"Trade": "1件の取引（建てと決済、粗い損益、費用の後の円）を持つ"},
#   "フィールド": {
#     "symbol": "銘柄", "side": "向き（1 買い、-1 売り）", "entry": "建てた足の番号", "exit": "決済した足の番号",
#     "hold": "保有の本数", "entry_ms": "建てた足の時刻(ms)", "exit_ms": "決済した足の時刻(ms)",
#     "entry_price": "建値（次の足の始値）", "exit_price": "決済値（決済足の始値）", "notional": "建玉（円）",
#     "gross_bp": "粗い損益(bp、向きを掛けた)", "cost_bp": "費用の往復(bp)", "gross_jpy": "粗い損益(円)",
#     "cost_jpy": "費用(円)", "net_jpy": "費用の後の損益(円)"
#   }
# }
@dataclass(frozen=True)
class Trade:
    symbol: str
    side: int
    entry: int
    exit: int
    hold: int
    entry_ms: int
    exit_ms: int
    entry_price: float
    exit_price: float
    notional: float
    gross_bp: float
    cost_bp: float = float("nan")
    gross_jpy: float = float("nan")
    cost_jpy: float = float("nan")
    net_jpy: float = float("nan")


# {
#   "責務": {"Pool": "同じ市場の銘柄の完了した流れを、終わった時刻の順に持ち、判断時点までの基準を返す"},
#   "フィールド": {
#     "ends_ms": "流れが終わった足の時刻(ms、昇順)", "lengths": "流れの長さ(本数、ends_ms と同じ順)"
#   }
# }
class Pool:
    # {
    #   "責務": {"__init__": "終わった時刻と長さを、時刻の昇順に並べて持つ"},
    #   "処理": ["時刻の昇順に並べ替える"],
    #   "引数": {"ends_ms": "流れが終わった足の時刻(ms)", "lengths": "流れの長さ(本数)"},
    #   "戻り値": []
    # }
    def __init__(self, ends_ms: np.ndarray, lengths: np.ndarray) -> None:
        order = np.argsort(np.asarray(ends_ms, dtype=np.int64), kind="stable")
        self.ends_ms = np.asarray(ends_ms, dtype=np.int64)[order]
        self.lengths = np.asarray(lengths, dtype=float)[order]

    # {
    #   "責務": {"_count": "時刻 t_ms までに終わった流れの数を返す"},
    #   "処理": ["終わった時刻が t_ms 以下のものを数える（t_ms より後は使わない）"],
    #   "引数": {"t_ms": "判断時点の時刻(ms)"},
    #   "戻り値": {"k": "使える流れの数"}
    # }
    def _count(self, t_ms: int) -> int:
        return int(np.searchsorted(self.ends_ms, t_ms, side="right"))

    # {
    #   "責務": {"median_all": "判断時点までに終わった全ての流れの長さの中央値を返す（全体の中央値の基準）"},
    #   "処理": ["使える流れの長さの中央値を取る。無ければ NaN"],
    #   "引数": {"t_ms": "判断時点の時刻(ms)"},
    #   "戻り値": {"median": "中央値（本数）。無い時は NaN"}
    # }
    def median_all(self, t_ms: int) -> float:
        k = self._count(t_ms)
        return float(np.median(self.lengths[:k])) if k else float("nan")

    # {
    #   "責務": {"median_age": "今の向きの経過 age 以上続いた流れの『残り（長さ−age）』の中央値を返す（経過の長さだけの基準）"},
    #   "処理": ["判断時点までに終わった流れのうち長さが age 以上のものを選び、長さ−age の中央値を取る"],
    #   "引数": {"t_ms": "判断時点の時刻(ms)", "age": "今の向きの経過(本数)"},
    #   "戻り値": {"median": "残りの中央値（本数）。無い時は NaN"}
    # }
    def median_age(self, t_ms: int, age: int) -> float:
        k = self._count(t_ms)
        sel = self.lengths[:k]
        sel = sel[sel >= age]
        return float(np.median(sel - age)) if sel.size else float("nan")


# {
#   "責務": {"completed_pool": "同じ市場の全銘柄について、判断時点より前に終わった流れ（打ち切りと先頭の流れを除く）を集める"},
#   "処理": [
#     "銘柄ごとに、全期間の価格から流れを切る（終わった足より後の価格で終わりが変わらないことは flows_until の性質）",
#     "終わった流れだけを、その足の時刻と長さとして集める"
#   ],
#   "引数": {"closes": "銘柄ごとの終値の配列", "times": "銘柄ごとの足の時刻(ms)の配列", "cfg": "流れの固定値"},
#   "戻り値": {"pool": "Pool"}
# }
def completed_pool(
    closes: dict[str, np.ndarray], times: dict[str, np.ndarray], cfg: TrendConfig = DEFAULT_CONFIG
) -> Pool:
    ends: list[int] = []
    lengths: list[int] = []
    for symbol, close in closes.items():
        t_ms = times[symbol]
        for f in flows_until(close, len(close) - 1, cfg):
            if f.ended and not f.truncated:
                ends.append(int(t_ms[f.end]))
                lengths.append(f.end - f.start)
    return Pool(np.asarray(ends, dtype=np.int64), np.asarray(lengths, dtype=float))


# {
#   "責務": {"holds_for_symbol": "1銘柄の判断時点ごとの保有の本数を、腕の決め方で出す"},
#   "処理": [
#     "向きが0の時点は NaN（建てない）",
#     "腕 age は経過の長さだけの基準、腕 median は全体の中央値、腕 fixed は固定本数を使う"
#   ],
#   "引数": {
#     "direction": "時点ごとの向き", "age": "時点ごとの経過", "t_ms": "時刻(ms)",
#     "pool": "同じ市場の完了した流れ", "arm": "腕の名前（age・median・fixed）", "fixed_bars": "固定本数"
#   },
#   "戻り値": {"hold": "時点ごとの保有の本数（基準が無い時は NaN）"}
# }
def holds_for_symbol(direction, age, t_ms, pool: Pool, arm: str, fixed_bars: int) -> np.ndarray:
    if arm not in ARMS:
        raise ValueError(f"腕の名前は {ARMS} のどれかです: {arm}")
    out = np.full(len(direction), np.nan)
    for t in np.flatnonzero(np.asarray(direction) != 0):
        if arm == "age":
            out[t] = pool.median_age(int(t_ms[t]), int(age[t]))
        elif arm == "median":
            out[t] = pool.median_all(int(t_ms[t]))
        else:
            out[t] = float(fixed_bars)
    return out


# {
#   "責務": {"simulate_symbol": "1銘柄の取引を、判断時点ごとに、次の足の始値で建て、H本後の始値で決済して作る"},
#   "処理": [
#     "判断時点 t で向きが0、または保有が NaN なら建てない（NaN の件数を数える）",
#     "H = 保有を四捨五入し1以上にする。建値は t+1 の始値、決済は t+1+H の始値",
#     "決済の足が読む範囲（limit）に入らない時は取引にしない（未決済として数える）",
#     "最小注文（min_units）を満たさない時は建てない（件数を数える）",
#     "決済の足から判断を続け、同じ銘柄の建て直しは決済の後だけにする"
#   ],
#   "引数": {
#     "symbol": "銘柄", "open_": "始値の配列", "t_ms": "時刻(ms)の配列", "direction": "時点ごとの向き",
#     "hold": "時点ごとの保有（NaN は建てない）", "limit": "読む最後の足の番号の次（この番号以上は読まない）",
#     "notional": "1取引の建玉（円）", "min_units": "最小注文の単位（None なら適用しない）",
#     "stats": "件数を数える辞書（None なら数えない）"
#   },
#   "戻り値": {"trades": "取引の列（費用はまだ引いていない）"}
# }
def simulate_symbol(
    symbol: str,
    open_,
    t_ms,
    direction,
    hold,
    limit: int,
    notional: float,
    min_units: float | None = None,
    stats: dict | None = None,
) -> list[Trade]:
    open_ = np.asarray(open_, dtype=float)
    n = len(open_)
    trades: list[Trade] = []
    t = 0
    while t < n - 1 and t < limit:
        if direction[t] == 0:
            t += 1
            continue
        h = hold[t]
        if not np.isfinite(h):
            _count(stats, "no_baseline")
            t += 1
            continue
        bars = max(1, int(np.floor(h + 0.5)))
        e, x = t + 1, t + 1 + bars
        if x >= limit:
            _count(stats, "not_closed")
            break
        price = float(open_[e])
        if min_units is not None and notional / price < min_units:
            _count(stats, "below_min_units")
            t += 1
            continue
        side = int(direction[t])
        gross_bp = side * float(np.log(open_[x] / price)) * 1e4
        trades.append(
            Trade(
                symbol=symbol,
                side=side,
                entry=e,
                exit=x,
                hold=bars,
                entry_ms=int(t_ms[e]),
                exit_ms=int(t_ms[x]),
                entry_price=price,
                exit_price=float(open_[x]),
                notional=float(notional),
                gross_bp=gross_bp,
            )
        )
        _count(stats, "trades")
        t = x
    return trades


# {
#   "責務": {"_count": "件数の辞書に1つ足す（辞書が無ければ何もしない）"},
#   "引数": {"stats": "件数の辞書またはNone", "key": "数える項目"},
#   "戻り値": []
# }
def _count(stats: dict | None, key: str) -> None:
    if stats is not None:
        stats[key] = stats.get(key, 0) + 1


# {
#   "責務": {"with_costs": "往復の費用(bp)を取引に付け、円の粗い損益・費用・費用の後の損益を計算する"},
#   "処理": ["費用(円) = 建玉 × 費用(bp) / 1e4", "費用の後 = 粗い損益 − 費用"],
#   "引数": {"trades": "取引の列", "cost_bp": "取引ごとの往復の費用(bp)"},
#   "戻り値": {"trades": "円の欄を埋めた取引の列"},
#   "エラー": ["長さが違う時（ValueError）"]
# }
def with_costs(trades: Sequence[Trade], cost_bp: Sequence[float]) -> list[Trade]:
    if len(trades) != len(cost_bp):
        raise ValueError("取引と費用の長さが違います")
    out = []
    for tr, c in zip(trades, cost_bp, strict=True):
        gross = tr.notional * tr.gross_bp / 1e4
        cost = tr.notional * float(c) / 1e4
        out.append(
            replace(tr, cost_bp=float(c), gross_jpy=gross, cost_jpy=cost, net_jpy=gross - cost)
        )
    return out


# {
#   "責務": {"daily_pnl": "決済日（UTC）ごとの費用の後の円の合計を、日の列にする"},
#   "処理": ["決済の時刻を日の番号にし、day0 からの位置に足す。取引の無い日は0"],
#   "引数": {"trades": "円の欄を埋めた取引", "day0": "最初の日の番号（UTC、ms ÷ 1日）", "n_days": "日の数"},
#   "戻り値": {"daily": "日ごとの円の列（長さ n_days）"}
# }
def daily_pnl(trades: Sequence[Trade], day0: int, n_days: int) -> np.ndarray:
    out = np.zeros(n_days)
    for tr in trades:
        i = tr.exit_ms // MS_PER_DAY - day0
        if 0 <= i < n_days:
            out[i] += tr.net_jpy
    return out


# {
#   "責務": {"block_interval": "時間ブロックの再標本化で、差の平均の百分位区間を求める"},
#   "処理": [
#     "各ブロックの差の合計と件数を集める",
#     "ブロックを重複ありで選ぶ再標本を n 回作り、各回の平均を求める",
#     "両側 alpha の百分位区間の下限と上限を取る"
#   ],
#   "引数": {"diff": "各日の差", "block": "各日のブロック番号", "n": "再標本の回数", "seed": "乱数の種", "alpha": "両側の有意水準（Bonferroni補正後）"},
#   "戻り値": {"mean": "点推定", "lower": "区間の下限", "upper": "区間の上限"}
# }
def block_interval(diff: np.ndarray, block: np.ndarray, n: int, seed: int, alpha: float) -> dict:
    diff = np.asarray(diff, dtype=float)
    if diff.size == 0:
        return {"mean": float("nan"), "lower": float("nan"), "upper": float("nan")}
    ids, inv = np.unique(block, return_inverse=True)
    sums = np.bincount(inv, weights=diff, minlength=ids.size)
    cnts = np.bincount(inv, minlength=ids.size).astype(float)
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, ids.size, size=(n, ids.size))
    boot = sums[pick].sum(axis=1) / cnts[pick].sum(axis=1)
    lo, hi = np.quantile(boot, [alpha / 2, 1 - alpha / 2])
    return {"mean": float(diff.mean()), "lower": float(lo), "upper": float(hi)}
