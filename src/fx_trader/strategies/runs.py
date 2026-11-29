# {
#   "責務": {
#     "runs": "戦略の合図を、既存の模擬で売買にして、乱数売買の成績の分布と格子の統計を作る"
#   },
#   "補足": [
#     "模擬はpredict.backtest.simulateです。費用、損切り、時間幅、全決済は版の模擬と同じです",
#     "乱数売買の期待値は、費用を引くとマイナスです",
#     "勝てる戦略を探すためでなく、偶然でも出る成績の基準です",
#     "価格は呼ぶ側が最終確認の境目より前で切って渡します"
#   ]
# }
from dataclasses import dataclass, replace

import numpy as np

from fx_trader.models import MINUTE_MS
from fx_trader.predict.backtest import Costs, Trade, simulate
from fx_trader.predict.evaluate import stop_widths
from fx_trader.predict.series import Series
from fx_trader.predict.sessions import FX_CRYPTO_RULE, SessionRule
from fx_trader.strategies.signals import StrategySettings, generate_signals

# 上位5%を超えたかの、既定の水準
DEFAULT_LEVEL = 0.95
_DELAY_MS = MINUTE_MS


# {
#   "責務": {"RunSettings": "模擬の条件を保持する"},
#   "フィールド": {
#     "horizon_min": "建玉を持つ最長の分", "atr_multiple": "損切りの幅のATRに対する倍率",
#     "costs": "費用の条件", "strategy": "戦略の設定"
#   }
# }
@dataclass(frozen=True)
class RunSettings:
    horizon_min: int
    atr_multiple: float
    costs: Costs
    strategy: StrategySettings = StrategySettings()


# {
#   "責務": {"RandomDistribution": "乱数売買を多数回行った、回ごとの成績を保持する"},
#   "フィールド": {
#     "mean": "回ごとの1日の平均損益(割合)", "total": "回ごとの損益の合計(割合)",
#     "trades": "回ごとの取引数", "win_day_ratio": "回ごとの勝ちの日の割合"
#   }
# }
@dataclass(frozen=True, eq=False)
class RandomDistribution:
    mean: np.ndarray
    total: np.ndarray
    trades: np.ndarray
    win_day_ratio: np.ndarray

    # {
    #   "責務": {"quantile": "1日の平均損益の、指定の割合の点を返す"},
    #   "引数": {"level": "0から1の割合"},
    #   "戻り値": {"value": "分位点"}
    # }
    def quantile(self, level: float) -> float:
        return float(np.quantile(self.mean, level))

    # {
    #   "責務": {"rank": "値が、乱数売買の何割を上回ったかを返す"},
    #   "引数": {"value": "候補の1日の平均損益。なければNone"},
    #   "戻り値": {"share": "分布のうち値より小さい割合。valueがNoneならNone"}
    # }
    def rank(self, value: float | None) -> float | None:
        if value is None:
            return None
        return float(np.mean(self.mean < value))


# {
#   "責務": {"beats_random": "候補が、乱数売買の上位5%を超えたかを判定する"},
#   "処理": ["候補の1日の平均損益が、分布の分位点より大きいか調べる。同じ値は超えていない"],
#   "引数": {"value": "候補の1日の平均損益。なければNone", "dist": "乱数の分布", "level": "水準"},
#   "戻り値": {"beats": "超えたらTrue。valueがNoneならFalse"}
# }
def beats_random(
    value: float | None, dist: RandomDistribution, level: float = DEFAULT_LEVEL
) -> bool:
    return value is not None and bool(value > dist.quantile(level))


# {
#   "責務": {"run_strategy": "1つの戦略の合図で、費用を引いた模擬の売買をする"},
#   "処理": ["損切りの幅を求める", "合図を作り、simulateで建てる"],
#   "引数": {
#     "name": "戦略の名前", "series": "1分足", "settings": "模擬の条件", "rule": "取引日の規則",
#     "rng": "乱数。randomだけ", "stop": "損切りの幅の配列。なければ求める"
#   },
#   "戻り値": {"trades": "建てた順の取引"},
#   "エラー": {"ValueError": "generate_signalsと同じ"}
# }
def run_strategy(
    name: str,
    series: Series,
    settings: RunSettings,
    rule: SessionRule = FX_CRYPTO_RULE,
    rng: np.random.Generator | None = None,
    stop: np.ndarray | None = None,
) -> list[Trade]:
    if stop is None:
        stop = stop_widths(series, rule.stop_basis_min(settings.horizon_min), settings.atr_multiple)
    signals = generate_signals(name, series, settings.strategy, rule, rng)
    return simulate(
        series,
        signals,
        horizon_min=settings.horizon_min,
        stop=stop,
        costs=settings.costs,
        rule=rule,
    )


# {
#   "責務": {"random_distribution": "乱数売買を多数回行い、回ごとの成績の分布を作る"},
#   "処理": [
#     "予測の間隔の各時刻のうち、損切りの幅があり、窓の中で、建てられる時刻を候補にする",
#     "回ごとに、乱数の種から候補を選び、向きを等確率で決めてsimulateで建てる",
#     "回ごとに、1日の平均損益と合計と取引数と勝ちの日の割合を求める"
#   ],
#   "引数": {
#     "series": "1分足", "settings": "模擬の条件", "rule": "取引日の規則", "runs": "回数",
#     "seed": "乱数の種。回ごとに(種, 回の番号)から作る",
#     "trade_count": "回ごとに選ぶ時刻の数。なければ設定の確率で選ぶ",
#     "window": "予測の時刻の範囲(開始を含み、終わりも含む)。なければ全部"
#   },
#   "戻り値": {"dist": "分布"},
#   "エラー": {"ValueError": "候補の時刻がない"},
#   "補足": [
#     "同じ時刻に重なる合図は、simulateが先の建玉の決済まで飛ばすので、取引数はtrade_count以下です"
#   ]
# }
def random_distribution(
    series: Series,
    settings: RunSettings,
    rule: SessionRule = FX_CRYPTO_RULE,
    *,
    runs: int,
    seed: int,
    trade_count: int | None = None,
    window: tuple[int, int] | None = None,
) -> RandomDistribution:
    stop = stop_widths(series, rule.stop_basis_min(settings.horizon_min), settings.atr_multiple)
    every = replace(settings.strategy, random_rate=1.0)
    candidates = _candidates(series, every, rule, stop, window)
    if not len(candidates):
        raise ValueError("乱数売買の候補の時刻がありません")
    open_days = _open_days(series, rule, window)
    means, totals, counts, wins = [], [], [], []
    for run in range(runs):
        rng = np.random.default_rng([seed, run])
        if trade_count is None:
            chosen = candidates[rng.random(len(candidates)) < settings.strategy.random_rate]
        else:
            chosen = np.sort(
                rng.choice(candidates, min(trade_count, len(candidates)), replace=False)
            )
        side = np.where(rng.random(len(chosen)) < 0.5, 1, -1)
        trades = simulate(
            series,
            zip(chosen.tolist(), side.tolist(), strict=True),
            horizon_min=settings.horizon_min,
            stop=stop,
            costs=settings.costs,
            rule=rule,
        )
        mean, total, win = _daily_stats(trades, rule, open_days)
        means.append(mean)
        totals.append(total)
        counts.append(len(trades))
        wins.append(win)
    return RandomDistribution(
        np.array(means), np.array(totals), np.array(counts, dtype=np.int64), np.array(wins)
    )


# {
#   "責務": {"stop_horizon_grid": "損切りの倍率と時間幅の格子ごとに、乱数売買の損益の統計を求める"},
#   "処理": [
#     "格子の組ごとに、乱数の取引を回数分まとめる",
#     "取引1件あたりの損益、勝率、損切りで終わる割合、保有分の中央値、平均の標準誤差を求める"
#   ],
#   "引数": {
#     "series": "1分足", "strategy": "戦略の設定", "costs": "費用", "horizons": "時間幅(分)",
#     "multiples": "損切りの倍率", "runs": "組ごとの回数", "seed": "乱数の種", "rule": "規則"
#   },
#   "戻り値": {"rows": "時間幅、倍率の順の表。取引がない組は含めない"},
#   "補足": ["向きが価格と無関係なので、取引1件の損益の平均に偏りがありません"]
# }
def stop_horizon_grid(
    series: Series,
    strategy: StrategySettings,
    costs: Costs,
    *,
    horizons: tuple[int, ...],
    multiples: tuple[float, ...],
    runs: int,
    seed: int,
    rule: SessionRule = FX_CRYPTO_RULE,
) -> list[dict]:
    rows = []
    for horizon in horizons:
        for multiple in multiples:
            settings = RunSettings(horizon, multiple, costs, strategy)
            stop = stop_widths(series, rule.stop_basis_min(horizon), multiple)
            candidates = _candidates(series, replace(strategy, random_rate=1.0), rule, stop, None)
            trades: list[Trade] = []
            for run in range(runs):
                rng = np.random.default_rng([seed, run])
                chosen = candidates[rng.random(len(candidates)) < strategy.random_rate]
                side = np.where(rng.random(len(chosen)) < 0.5, 1, -1)
                trades += simulate(
                    series,
                    zip(chosen.tolist(), side.tolist(), strict=True),
                    horizon_min=horizon,
                    stop=stop,
                    costs=settings.costs,
                    rule=rule,
                )
            if not trades:
                continue
            pnl = np.array([t.pnl_rate for t in trades])
            held = np.array([(t.exit_ms - t.entry_ms) / MINUTE_MS for t in trades])
            rows.append(
                {
                    "horizon_min": horizon,
                    "atr_multiple": multiple,
                    "trades": len(trades),
                    "mean_pnl_rate": float(pnl.mean()),
                    "std_error": float(pnl.std(ddof=1) / np.sqrt(len(pnl)))
                    if len(pnl) > 1
                    else None,
                    "win_rate": float((pnl > 0).mean()),
                    "stop_share": float(np.mean([t.reason == "stop" for t in trades])),
                    "median_hold_min": float(np.median(held)),
                }
            )
    return rows


# {
#   "責務": {"_candidates": "乱数売買で建てる候補になる、足の位置を返す"},
#   "処理": ["全部の予測の時刻の位置から、損切りの幅がない位置と、窓の外の位置を除く"],
#   "引数": {
#     "series": "1分足", "settings": "random_rateが1の戦略の設定", "rule": "規則",
#     "stop": "損切りの幅", "window": "予測の時刻の範囲かNone"
#   },
#   "戻り値": {"positions": "位置の昇順の配列"}
# }
def _candidates(
    series: Series,
    settings: StrategySettings,
    rule: SessionRule,
    stop: np.ndarray,
    window: tuple[int, int] | None,
) -> np.ndarray:
    signals = generate_signals("random", series, settings, rule, np.random.default_rng(0))
    positions = np.array([p for p, _ in signals], dtype=np.int64)
    if not len(positions):
        return positions
    keep = np.isfinite(stop[positions]) & (stop[positions] > 0)
    predicted = series.ts_ms[positions] + MINUTE_MS
    keep &= ~np.asarray(rule.no_entry(predicted + _DELAY_MS))
    if window is not None:
        keep &= (predicted >= window[0]) & (predicted <= window[1])
    return positions[keep]


# {
#   "責務": {"_open_days": "窓の中で、市場が開いていた取引日の一覧を返す"},
#   "処理": ["窓の中の足が規則の本数以上ある取引日を選ぶ"],
#   "引数": {"series": "1分足", "rule": "規則", "window": "範囲かNone"},
#   "戻り値": {"days": "取引日の集合"}
# }
def _open_days(series: Series, rule: SessionRule, window: tuple[int, int] | None) -> set[int]:
    ts_ms = series.ts_ms
    if window is not None:
        ts_ms = ts_ms[(ts_ms + MINUTE_MS >= window[0]) & (ts_ms + MINUTE_MS <= window[1])]
    days, counts = np.unique(np.asarray(rule.trading_day(ts_ms)), return_counts=True)
    return {int(day) for day, count in zip(days, counts, strict=True) if count >= rule.min_day_bars}


# {
#   "責務": {"_daily_stats": "取引から、1日の平均損益と合計と勝ちの日の割合を求める"},
#   "処理": ["開いた日と取引した日の和を日の数にする"],
#   "引数": {"trades": "取引", "rule": "規則", "open_days": "開いた日"},
#   "戻り値": {"stats": "(1日の平均, 合計, 勝ちの日の割合)"}
# }
def _daily_stats(
    trades: list[Trade], rule: SessionRule, open_days: set[int]
) -> tuple[float, float, float]:
    totals: dict[int, float] = {}
    for trade in trades:
        day = int(rule.trading_day(trade.exit_ms))
        totals[day] = totals.get(day, 0.0) + trade.pnl_rate
    days = open_days | totals.keys()
    if not days:
        return 0.0, 0.0, 0.0
    total = float(sum(totals.values()))
    wins = sum(1 for value in totals.values() if value > 0)
    return total / len(days), total, wins / len(days)
