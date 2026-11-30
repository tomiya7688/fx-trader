# {
#   "責務": {"compare_guard": "学習の設定を変えた前と後の版を、同じ検証の期間と同じ価格で比べる"},
#   "補足": [
#     "版は情報と合図だけで読み、模型は読まないので、特徴の版が違っても比べられます",
#     "価格は最終確認の境目より前に始まる足だけを読みます。最終確認は使いません",
#     "前と後は、銘柄、時間幅、取得元、手法、方式、境目が同じ組にします"
#   ]
# }
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from fx_trader.equities import YAHOO_SOURCE, trading_venue
from fx_trader.market_hours import Exchange
from fx_trader.models import MINUTE_MS
from fx_trader.predict.backtest import Costs, simulate
from fx_trader.predict.config import PredictConfig, rate_of
from fx_trader.predict.guard import corrected_level, count_trials
from fx_trader.predict.metrics import daily_performance
from fx_trader.predict.registry import load_meta, load_signals
from fx_trader.predict.series import load_equity_series, load_series, spread_from_table
from fx_trader.predict.sessions import rule_of
from fx_trader.storage import Store
from fx_trader.strategies.runs import (
    DEFAULT_LEVEL,
    RunSettings,
    beats_random,
    random_distribution,
)
from fx_trader.strategies.signals import StrategySettings

# 組を決める項目。前と後で全部が同じでなければならない
_KEYS = ("symbol", "horizon_min", "source", "method", "decision", "holdout_start")
# 最初の合図より前から読む分。足の位置を探すだけなので短くてよい
_LEAD_MS = 60 * MINUTE_MS


# {
#   "責務": {"compare_versions": "前と後の版の組ごとに、重なる検証の期間の成績を求める"},
#   "処理": [
#     "前と後の版を、組の項目で1対1に組にする",
#     "組ごとに、検証の期間の重なりを求める",
#     "重なりの中の合図だけを、境目より前の価格で模擬して、日ごとの成績にする"
#   ],
#   "引数": {
#     "store": "価格の保存先", "root": "模型の保存先", "config": "予測の設定",
#     "before": "前の版の名前", "after": "後の版の名前",
#     "random_runs": "同じ費用と損切りの乱数売買を行う回数。0なら行わない", "seed": "乱数の種",
#     "weight_before": "前の版で、合図の重みを使うか。Falseなら重み1で、向きがある合図を全部建てる",
#     "weight_after": "後の版で、合図の重みを使うか"
#   },
#   "戻り値": {
#     "result": "pairsに組ごとの項目、前と後の成績、重なりの期間、差を持つ表。countは組の数。",
#     "random": "random_runsが正なら、前と後の成績にrandom(上位5%の点、順位、超えたか)を持つ",
#     "guard": "random_runsが正なら、組にguard(試行数、水準、差が乱数と補正を超えたか)"
#   },
#   "エラー": {"ValueError": "組が合わない、重なりがない、合図か価格がない、手数料の設定がない"}
# }
def compare_versions(
    store: Store,
    root: Path,
    config: PredictConfig,
    before: Sequence[str],
    after: Sequence[str],
    exchanges: Mapping[str, Exchange] | None = None,
    random_runs: int = 0,
    seed: int = 0,
    weight_before: bool = True,
    weight_after: bool = True,
) -> dict[str, Any]:
    first, second = _index(root, before, "前"), _index(root, after, "後")
    if first.keys() != second.keys():
        only = sorted(map(str, first.keys() ^ second.keys()))
        raise ValueError(f"前と後で組が合いません: {'; '.join(only)}")
    pairs = []
    for key in sorted(first, key=str):
        old, new = first[key], second[key]
        start_ms = max(old["start_ms"], new["start_ms"])
        end_ms = min(old["end_ms"], new["end_ms"])
        if start_ms > end_ms:
            raise ValueError(f"検証の期間の重なりがありません: {key}")
        names = dict(zip(_KEYS, key, strict=True))
        # 同じ市場と時間幅で、この期間に試した設定の数。補正した水準で乱数と比べる
        trial_count = count_trials(
            store.trials(),
            symbol=names["symbol"],
            horizon_min=names["horizon_min"],
            period=(start_ms, end_ms),
        )
        level = corrected_level(trial_count, config.guard.alpha)
        before_result = _perform(
            store,
            root,
            config,
            old,
            start_ms,
            end_ms,
            exchanges,
            random_runs,
            seed,
            level,
            weight_before,
        )
        after_result = _perform(
            store,
            root,
            config,
            new,
            start_ms,
            end_ms,
            exchanges,
            random_runs,
            seed,
            level,
            weight_after,
        )
        diff = _difference(before_result["mean"], after_result["mean"])
        pair = names | {
            "before_version": old["version"],
            "after_version": new["version"],
            "period": {"start_ms": start_ms, "end_ms": end_ms},
            "before": before_result,
            "after": after_result,
            "difference": diff,
        }
        if random_runs > 0:
            pair["guard"] = _guard_difference(
                trial_count, level, diff, after_result["random"], before_result["random"]
            )
        pairs.append(pair)
    return {"count": len(pairs), "pairs": pairs}


# {
#   "責務": {"run_compare": "前と後を比べて、試行を1件記録する"},
#   "処理": ["比べる", "試した組の数と結果を、kind=compare_guardの試行にして保存する"],
#   "引数": {
#     "store": "価格と試行の保存先", "root": "模型の保存先", "config": "予測の設定",
#     "before": "前の版の名前", "after": "後の版の名前", "now_ms": "現在のUTCエポックミリ秒"
#   },
#   "戻り値": {"record": "保存した試行の内容。idを含む"},
#   "副作用": {"データベース": "試行を1件保存する。最終確認の使用は記録しない"},
#   "エラー": {"ValueError": "compare_versionsと同じ。この場合は何も記録しない"}
# }
def run_compare(
    store: Store,
    root: Path,
    config: PredictConfig,
    before: Sequence[str],
    after: Sequence[str],
    now_ms: int,
    exchanges: Mapping[str, Exchange] | None = None,
    random_runs: int = 0,
    seed: int = 0,
    weight_before: bool = True,
    weight_after: bool = True,
) -> dict[str, Any]:
    result = compare_versions(
        store,
        root,
        config,
        before,
        after,
        exchanges,
        random_runs,
        seed,
        weight_before,
        weight_after,
    )
    record = {
        "kind": "compare_guard",
        "status": "ok",
        "reason": None,
        "now_ms": now_ms,
        "before": list(before),
        "after": list(after),
        "pair_count": result["count"],
        "random_runs": random_runs,
        "weight_before": weight_before,
        "weight_after": weight_after,
        "pairs": result["pairs"],
    }
    record["id"] = store.save_trial(record)
    return record


# {
#   "責務": {"_index": "版の名前の一覧を、組の項目から版の情報への表にする"},
#   "処理": [
#     "情報と検証の期間を読む",
#     "同じ組が2つあれば断る"
#   ],
#   "引数": {"root": "模型の保存先", "versions": "版の名前", "label": "前か後。エラーの文に使う"},
#   "戻り値": {"table": "組の項目の組から、版の名前と情報と検証の期間を持つ表への対応"},
#   "エラー": {"ValueError": "合図がない版、検証の期間がない版、同じ組の重複"}
# }
def _index(root: Path, versions: Sequence[str], label: str) -> dict[tuple, dict[str, Any]]:
    table: dict[tuple, dict[str, Any]] = {}
    for version in versions:
        meta = load_meta(root, version)
        if meta.get("signals") is not True:
            raise ValueError(f"合図を保存していない版です: {version}")
        period = meta.get("test_period") or {}
        if "start_ms" not in period or "end_ms" not in period:
            raise ValueError(f"検証の期間がない版です: {version}")
        key = tuple(meta.get(name) for name in _KEYS)
        if key in table:
            raise ValueError(f"{label}の版に同じ組があります: {version}, {table[key]['version']}")
        table[key] = {
            "version": version,
            "meta": meta,
            "start_ms": int(period["start_ms"]),
            "end_ms": int(period["end_ms"]),
        }
    return table


# {
#   "責務": {"_perform": "1つの版の、期間内の合図を模擬して日ごとの成績にする"},
#   "処理": [
#     "期間内で、向きがあり損切りの幅が正で、建てない時間帯でない合図を選ぶ",
#     "境目より前に始まる足だけを読み、合図の足の位置を求める",
#     "模擬で取引を作り、取引日ごとの成績にする"
#   ],
#   "引数": {
#     "store": "価格の保存先", "root": "模型の保存先", "config": "予測の設定",
#     "item": "_indexの値", "start_ms": "期間の最初の予測の時刻", "end_ms": "最後の予測の時刻",
#     "exchanges": "取引所の表。株式の版に必要", "level": "試行数で補正した水準",
#     "weighted": "合図の重みを使うか。Falseは、重み1で向きがある合図を全部建てる"
#   },
#   "戻り値": {
#     "performance": "meanは1日の平均損益、win_day_ratio、trades、worst、daysを持つ表"
#   },
#   "エラー": {"ValueError": "価格がない、手数料の設定がない"}
# }
def _perform(
    store: Store,
    root: Path,
    config: PredictConfig,
    item: dict[str, Any],
    start_ms: int,
    end_ms: int,
    exchanges: Mapping[str, Exchange] | None = None,
    random_runs: int = 0,
    seed: int = 0,
    level: float = DEFAULT_LEVEL,
    weighted: bool = True,
) -> dict[str, Any]:
    meta, version = item["meta"], item["version"]
    arrays = load_signals(root, version)
    inputs = meta["input"]
    venue, symbol = inputs["source"], inputs["symbol"]
    cost_venue = trading_venue(venue, symbol)
    rule = rule_of(venue, symbol, exchanges, config.sessions)
    if cost_venue not in config.fee_rates:
        raise ValueError(f"手数料の設定がありません: {cost_venue}")
    holdout_ms = int(meta["holdout_start"])
    ts_ms = np.asarray(arrays["ts_ms"], dtype=np.int64)
    inside = (ts_ms >= start_ms) & (ts_ms <= end_ms)
    stop_width = np.asarray(arrays["stop_width"], dtype=np.float64)
    with np.errstate(invalid="ignore"):
        usable = inside & (np.asarray(arrays["direction"]) != 0) & (stop_width > 0)
        if weighted:
            usable &= np.asarray(arrays["weight"], dtype=np.float64) > 0
    usable &= ~np.asarray(rule.no_entry(ts_ms + MINUTE_MS))
    table = (inputs.get("spread_tables") or {}).get(symbol)
    spread = spread_from_table(table, f"{venue} {symbol}") if table else None
    # 最終確認の境目以後に始まる足は読まない
    if venue == YAHOO_SOURCE:
        rate = config.assumed_spread_rates[cost_venue]
        series = load_equity_series(store, venue, symbol, start_ms - _LEAD_MS, holdout_ms, rate)
    else:
        series = load_series(
            store, venue, symbol, start_ms - _LEAD_MS, holdout_ms, spread, prefer_quotes=True
        )
    if not len(series.ts_ms):
        raise ValueError(f"検証の期間の価格がありません: {venue} {symbol}")
    position = np.searchsorted(series.ts_ms, ts_ms - MINUTE_MS)
    found = position < len(series.ts_ms)
    found[found] = series.ts_ms[position[found]] == ts_ms[found] - MINUTE_MS
    stop = np.full(len(series.ts_ms), np.nan)
    chosen = usable & found
    stop[position[chosen]] = stop_width[chosen]
    weight = None
    if weighted:
        # 重みが全部1なら、重みなしと同じ結果なので、渡さない
        saved = np.asarray(arrays["weight"], dtype=np.float64)
        if not (saved[chosen] == 1.0).all():
            weight = np.ones(len(series.ts_ms))
            weight[position[chosen]] = saved[chosen]
    directions = np.asarray(arrays["direction"])[chosen].tolist()
    costs = Costs(
        rate_of(config.fee_rates, config.fx_conversion_rates, cost_venue),
        config.slippage_spreads,
    )
    trades = simulate(
        series,
        zip(position[chosen].tolist(), directions, strict=True),
        horizon_min=int(meta["horizon_min"]),
        stop=stop,
        costs=costs,
        rule=rule,
        weight=weight,
    )
    open_days = set(np.asarray(rule.trading_day(ts_ms[inside])).tolist())
    result = daily_performance(trades, lambda ms: int(rule.trading_day(ms)), open_days)
    performance = {
        "mean": result["mean"],
        "win_day_ratio": result["win_day_ratio"],
        "worst": result["worst"],
        "days": result["days"],
        "trades": len(trades),
    }
    if random_runs > 0:
        # 乱数売買は、同じ費用、損切りの倍率、時間幅、取引数、期間で行う
        settings = RunSettings(
            int(meta["horizon_min"]),
            float(meta["config"]["atr_multiple"]),
            costs,
            StrategySettings(step_min=int(meta["step_min"])),
        )
        dist = random_distribution(
            series,
            settings,
            rule,
            runs=random_runs,
            seed=seed,
            trade_count=len(trades),
            window=(start_ms, end_ms),
        )
        performance["random"] = {
            "runs": random_runs,
            "p95": dist.quantile(DEFAULT_LEVEL),
            "rank": dist.rank(result["mean"]),
            "beats": beats_random(result["mean"], dist),
            "level": level,
            "threshold": dist.quantile(level),
            "beats_corrected": beats_random(result["mean"], dist, level),
            # 乱数の2回の差の分布。前後の差が、乱数だけで出る差を超えたかの基準
            "null_difference": [float(v) for v in np.sort(dist.mean - np.roll(dist.mean, 1))],
        }
    return performance


# {
#   "責務": {"_guard_difference": "前後の差が、乱数と試行数の補正を超えたかを調べる"},
#   "処理": [
#     "乱数の隣り合う2回の平均の差の分布から、補正した水準の点を求める",
#     "後の成績が補正した乱数の点を超えたか、差がその点を超えたかを調べる",
#     "乱数の差の分布は、記録を小さくするため結果から除く"
#   ],
#   "引数": {
#     "trial_count": "試行数", "level": "補正した水準", "difference": "後の平均 - 前の平均",
#     "after": "後のrandom", "before": "前のrandom。差の分布は後のものを使う"
#   },
#   "戻り値": {"guard": "試行数、水準、乱数の差の点、差が超えたか、後が補正した乱数を超えたか"},
#   "副作用": {"after": "null_differenceを除く", "before": "null_differenceを除く"}
# }
def _guard_difference(
    trial_count: int,
    level: float,
    difference: float | None,
    after: dict[str, Any],
    before: dict[str, Any],
) -> dict[str, Any]:
    null = after.pop("null_difference")
    before.pop("null_difference", None)
    threshold = float(np.quantile(null, level))
    return {
        "trial_count": trial_count,
        "level": level,
        "difference": difference,
        "difference_threshold": threshold,
        "difference_exceeds": difference is not None and bool(difference > threshold),
        "after_beats_random": after["beats_corrected"],
    }


# {
#   "責務": {"_difference": "後の1日の平均損益から、前の値を引く"},
#   "処理": ["どちらかがなければNoneにする"],
#   "引数": {"before": "前の平均", "after": "後の平均"},
#   "戻り値": {"difference": "差。求められなければNone"}
# }
def _difference(before: float | None, after: float | None) -> float | None:
    return None if before is None or after is None else after - before
