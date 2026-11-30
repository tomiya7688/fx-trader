# {
#   "責務": {"command": "コマンド strategies の本体。生成戦略を過去データで回して、基準と表を作る"},
#   "補足": [
#     "読む価格は、最終確認の境目より前だけです",
#     "境目がなければ、現在から最終確認の日数を引いた時刻までです",
#     "乱数売買の期待値は費用を引くとマイナスです。勝てる戦略の探索には使いません",
#     "多数の戦略から良いものを選ぶと偶然の勝ちを拾います。表は傾向の把握に使い、選択に使いません",
#     "record=Trueの時だけ、取引を ledger に、試した数を試行に書きます。実口座には流しません",
#     "from_ledger=Trueなら、仮想口座の取引(ledgerのtrade)の口座別の成績表を、結果に足します。",
#     "同じ銘柄と時間幅の取引だけで、保存先は変えません。場面を付けるため、取引の予測の時刻までの",
#     "価格を読みます(ラベル付けだけで、選択には使いません)"
#   ]
# }
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any

import numpy as np

from fx_trader.equities import YAHOO_SOURCE, trading_venue
from fx_trader.market_hours import Exchange
from fx_trader.models import MINUTE_MS
from fx_trader.predict.backtest import Costs
from fx_trader.predict.config import PredictConfig, rate_of
from fx_trader.predict.evaluate import _assumed_price_type, input_for, stop_widths
from fx_trader.predict.series import (
    Series,
    fill_flat_minutes,
    load_equity_series,
    load_series,
    spread_from_table,
    training_spread_table,
)
from fx_trader.predict.sessions import rule_of
from fx_trader.predict.trials import market_key
from fx_trader.storage import Store
from fx_trader.strategies.records import (
    StrategyTrade,
    make_trades,
    save_trades,
    trades_from_ledger,
)
from fx_trader.strategies.runs import (
    DEFAULT_LEVEL,
    RunSettings,
    random_distribution,
    run_strategy,
    stop_horizon_grid,
)
from fx_trader.strategies.signals import STRATEGIES, StrategySettings
from fx_trader.strategies.tables import scene_table, scenes_of

_DAY_MS = 86_400_000
# 場面と指標の特徴を作るために、期間の前から読む日数
_LEAD_DAYS = 45
# 格子の統計の、時間幅と損切りの倍率と、組ごとの回数の上限
_GRID_HORIZONS = (15, 60, 240)
# 取引のない分を直前の終値で埋める、抜けの最大の分(暗号資産の約定の足)
_CRYPTO_FILL_MAX_MIN = 30
_GRID_MULTIPLES = (1.0, 2.0, 3.0)
_GRID_RUNS = 20
# 乱数売買の取引を ledger に残す回の数
_RECORDED_RANDOM_RUNS = 3
# 場面の成績を数える最小の件数
_MIN_SCENE_COUNT = 30


# {
#   "責務": {"run_strategies": "生成戦略と乱数売買を過去データで回し、結果をまとめる"},
#   "処理": [
#     "最終確認の境目より前で、指定の日数の足を読む",
#     "乱数売買を回数分行い、分布にする",
#     "各戦略の取引を作り、場面を付けて、場面ごとの表と、乱数に対する順位を求める",
#     "損切りと時間幅の格子の統計を求める",
#     "record=Trueなら、取引と試した数を保存する"
#   ],
#   "引数": {
#     "store": "価格と記録の保存先", "config": "予測の設定", "source": "取得元", "symbol": "銘柄",
#     "horizon_min": "時間幅(分)", "days": "評価の日数", "runs": "乱数売買の回数",
#     "names": "戦略の名前(randomを除く)。空なら全部", "seed": "乱数の種",
#     "trades_per_day": "乱数売買の1日あたりの建てる回数の目安", "record": "保存するか",
#     "now_ms": "現在のUTCミリ秒", "exchanges": "取引所の表。株式に必要",
#     "progress": "進み具合の文を受け取る関数",
#     "from_ledger": "Trueなら、仮想口座の取引の口座別の成績表を、結果の ledger に足す"
#   },
#   "戻り値": {"result": "期間、乱数の分布の要約、戦略ごとの成績、場面の表、格子の統計、試した数"},
#   "エラー": {"ValueError": "知らない戦略、足がない、手数料の設定がない"}
# }
def run_strategies(
    store: Store,
    config: PredictConfig,
    *,
    source: str,
    symbol: str,
    horizon_min: int,
    days: int,
    runs: int,
    names: Sequence[str] = (),
    seed: int = 0,
    trades_per_day: float = 1.0,
    record: bool = False,
    now_ms: int,
    exchanges: Mapping[str, Exchange] | None = None,
    progress=None,
    from_ledger: bool = False,
) -> dict[str, Any]:
    say = progress or (lambda _: None)
    names = tuple(names) or tuple(name for name in STRATEGIES if name != "random")
    for name in names:
        if name not in STRATEGIES or name == "random":
            raise ValueError(f"知らない戦略です: {name!r}")
    venue = trading_venue(source, symbol)
    if venue not in config.fee_rates:
        raise ValueError(f"手数料の設定がありません: {venue}")
    if horizon_min not in config.step_minutes:
        raise ValueError(f"時間幅の設定がありません: {horizon_min}")
    step_min = config.step_minutes[horizon_min]
    end_ms = _boundary(store, symbol, horizon_min, config, now_ms)
    start_ms = end_ms - days * _DAY_MS
    say("価格の読み込み")
    series = _load(store, source, symbol, start_ms - _LEAD_DAYS * _DAY_MS, end_ms, end_ms, config)
    if not len(series.ts_ms):
        raise ValueError(f"価格がありません: {source} {symbol}")
    rule = rule_of(source, symbol, exchanges, config.sessions)
    costs = Costs(
        rate_of(config.fee_rates, config.fx_conversion_rates, venue), config.slippage_spreads
    )
    per_day = 1440 // step_min
    strategy = StrategySettings(step_min=step_min, random_rate=min(1.0, trades_per_day / per_day))
    settings = RunSettings(horizon_min, config.atr_multiple, costs, strategy)
    window = (start_ms, end_ms)
    say(f"乱数売買 {runs}回")
    dist = random_distribution(series, settings, rule, runs=runs, seed=seed, window=window)
    per_trade = dist.total / np.maximum(dist.trades, 1)
    stop = stop_widths(series, rule.stop_basis_min(horizon_min), config.atr_multiple)
    say("場面の計算")
    scene_ts, scene_codes = scenes_of(series, step_min, rule)
    results: dict[str, Any] = {}
    every: list[StrategyTrade] = []
    for name in names:
        say(f"戦略 {name}")
        trades = [
            t
            for t in run_strategy(name, series, settings, rule, stop=stop)
            if t.entry_ms >= start_ms
        ]
        made = make_trades(
            trades, series, stop, strategy=name, run=0, symbol=symbol, source=source,
            horizon_min=horizon_min, scene_ts=scene_ts, scene_codes=scene_codes,
        )  # fmt: skip
        every += made
        pnl = np.array([t.pnl_rate for t in made])
        mean = float(pnl.mean()) if len(pnl) else None
        table = [row for row in scene_table(made)]
        counted = [row for row in table if row["count"] >= _MIN_SCENE_COUNT]
        results[name] = {
            "trades": len(made),
            "mean_pnl_rate": mean,
            "win_rate": float((pnl > 0).mean()) if len(pnl) else None,
            # 乱数売買の、1取引あたりの損益の分布での位置
            "per_trade_rank": None if mean is None else float(np.mean(per_trade < mean)),
            "beats_random_p95": mean is not None
            and bool(mean > np.quantile(per_trade, DEFAULT_LEVEL)),
            "scenes": table,
            "positive_scene_share": (
                float(np.mean([row["mean_pnl_rate"] > 0 for row in counted])) if counted else None
            ),
        }
    say("損切りと時間幅の格子")
    grid = stop_horizon_grid(
        _window_series(series, start_ms),
        replace(strategy, random_rate=min(1.0, trades_per_day / per_day)),
        costs,
        horizons=_GRID_HORIZONS,
        multiples=_GRID_MULTIPLES,
        runs=min(runs, _GRID_RUNS),
        seed=seed,
        rule=rule,
    )
    tried = len(names) + 1
    result = {
        "source": source,
        "symbol": symbol,
        "horizon_min": horizon_min,
        "period": {"start_ms": start_ms, "end_ms": end_ms},
        "random": {
            "runs": runs,
            "trades_per_day": trades_per_day,
            "mean_daily": _summary(dist.mean),
            "per_trade": _summary(per_trade),
            "trades": float(dist.trades.mean()),
            "positive_share": float(np.mean(dist.mean > 0)),
        },
        "strategies": results,
        "grid": grid,
        "tried": tried,
        "confirm_used": False,
        "holdout_used": False,
    }
    if from_ledger:
        say("仮想運用の取引")
        result["ledger"] = _ledger_section(
            store, config, source, symbol, horizon_min, step_min, rule, end_ms
        )
    if record:
        recorded = list(every)
        for run in range(min(runs, _RECORDED_RANDOM_RUNS)):
            rng = np.random.default_rng([seed, run])
            trades = run_strategy("random", series, settings, rule, rng, stop)
            recorded += make_trades(
                [t for t in trades if t.entry_ms >= start_ms], series, stop, strategy="random",
                run=run, symbol=symbol, source=source, horizon_min=horizon_min,
                scene_ts=scene_ts, scene_codes=scene_codes,
            )  # fmt: skip
        save_trades(store, recorded)
        store.save_trial(
            {
                "kind": "strategies",
                "status": "ok",
                "reason": None,
                "now_ms": now_ms,
                "source": source,
                "symbol": symbol,
                "horizon_min": horizon_min,
                "tried": tried,
                "names": list(names),
                "random_runs": runs,
                "period": result["period"],
                "confirm_used": False,
                "holdout_used": False,
            }
        )
    return result


# {
#   "責務": {"render": "結果を、画面に出す文にする"},
#   "引数": {"result": "run_strategiesの結果"},
#   "戻り値": {"text": "複数行の文"}
# }
def render(result: dict[str, Any]) -> str:
    random = result["random"]
    lines = [
        f"{result['source']} {result['symbol']} {result['horizon_min']}分 "
        f"期間 {_day(result['period']['start_ms'])} から "
        f"{_day(result['period']['end_ms'])} の前まで",
        f"乱数売買 {random['runs']}回 (1回あたり取引 {random['trades']:.0f}件):",
        f"  1日の平均損益 {_stats(random['mean_daily'])}",
        f"  1取引の平均損益 {_stats(random['per_trade'])}",
        f"  1日の平均がプラスだった回 {random['positive_share']:.1%}",
        "戦略(傾向の把握用。選択には使わない):",
    ]
    for name, row in result["strategies"].items():
        mean = "なし" if row["mean_pnl_rate"] is None else f"{row['mean_pnl_rate']:+.5%}"
        rank = "なし" if row["per_trade_rank"] is None else f"{row['per_trade_rank']:.1%}"
        mark = "上位5%超" if row["beats_random_p95"] else ""
        lines.append(
            f"  {name}: 取引 {row['trades']}件 1取引の平均 {mean} 乱数に対する順位 {rank} {mark}"
        )
    lines.append("乱数売買の、損切りの倍率と時間幅ごとの1取引の損益:")
    for row in result["grid"]:
        error = "" if row["std_error"] is None else f" ±{row['std_error']:.5%}"
        lines.append(
            f"  {row['horizon_min']}分 ATR×{row['atr_multiple']:g}: 取引 {row['trades']}件 "
            f"平均 {row['mean_pnl_rate']:+.5%}{error} 勝率 {row['win_rate']:.1%} "
            f"損切り {row['stop_share']:.1%} 保有の中央値 {row['median_hold_min']:.0f}分"
        )
    lines.append(f"試した戦略の数: {result['tried']}(乱数を含む)")
    if "ledger" in result:
        lines += _render_ledger(result["ledger"])
    return "\n".join(lines)


# {
#   "責務": {"_ledger_section": "仮想口座の取引を、口座別の成績と場面ごとの表にする"},
#   "処理": [
#     "同じ銘柄と時間幅の仮想口座の取引を読む(場面は付けずに)",
#     "取引の範囲の価格から場面を求め、取引に付ける。価格がなければ場面は分からない",
#     "口座ごとに、件数、損益の割合の平均、勝率、戦略名、場面ごとの表を求める"
#   ],
#   "引数": {
#     "store": "保存先", "config": "設定", "source": "取得元", "symbol": "銘柄",
#     "horizon_min": "時間幅", "step_min": "予測の間隔", "rule": "規則",
#     "boundary_ms": "最終確認の境目(仮定のスプレッドの表を作る時の終わり)"
#   },
#   "戻り値": {"section": "accounts(口座の識別子から成績)を持つ辞書。取引がなければ空"}
# }
def _ledger_section(
    store: Store,
    config: PredictConfig,
    source: str,
    symbol: str,
    horizon_min: int,
    step_min: int,
    rule: Any,
    boundary_ms: int,
) -> dict[str, Any]:
    empty = (np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int8))
    first = [
        item
        for item in trades_from_ledger(
            store, source=source, scene_ts=empty[0], scene_codes=empty[1], symbol=symbol
        )
        if item.horizon_min == horizon_min
    ]
    if not first:
        return {"accounts": {}}
    start_ms = min(item.entry_ms for item in first) - _LEAD_DAYS * _DAY_MS
    end_ms = max(item.exit_ms for item in first) + MINUTE_MS
    scene_ts, scene_codes = empty
    try:
        series = _load(store, source, symbol, start_ms, end_ms, boundary_ms, config)
        if len(series.ts_ms):
            scene_ts, scene_codes = scenes_of(series, step_min, rule)
    except ValueError:
        pass
    trades = [
        item
        for item in trades_from_ledger(
            store, source=source, scene_ts=scene_ts, scene_codes=scene_codes, symbol=symbol
        )
        if item.horizon_min == horizon_min
    ]
    accounts: dict[str, Any] = {}
    for account_id in sorted({item.account_id for item in trades}):
        mine = [item for item in trades if item.account_id == account_id]
        pnl = np.array([item.pnl_rate for item in mine])
        accounts[account_id] = {
            "strategies": sorted({item.strategy for item in mine}),
            "trades": len(mine),
            "mean_pnl_rate": float(pnl.mean()),
            "win_rate": float((pnl > 0).mean()),
            "scenes": scene_table(mine),
        }
    return {"accounts": accounts}


# {
#   "責務": {"_render_ledger": "仮想運用の口座別の成績を、画面に出す文にする"},
#   "引数": {"section": "_ledger_sectionの結果"},
#   "戻り値": {"lines": "文の一覧"}
# }
def _render_ledger(section: dict[str, Any]) -> list[str]:
    lines = ["仮想運用の口座別の成績(記録した取引。傾向の把握用):"]
    if not section["accounts"]:
        return lines + ["  記録した取引がありません"]
    for account_id, row in section["accounts"].items():
        lines.append(
            f"  {account_id} ({', '.join(row['strategies'])}): 取引 {row['trades']}件 "
            f"1取引の平均 {row['mean_pnl_rate']:+.5%} 勝率 {row['win_rate']:.1%}"
        )
        for scene in row["scenes"]:
            lines.append(
                f"    場面{scene['scene']}: {scene['count']}件 "
                f"平均 {scene['mean_pnl_rate']:+.5%} 勝率 {scene['win_rate']:.1%}"
            )
    return lines


# {
#   "責務": {"_boundary": "価格を読む終わりの時刻を返す"},
#   "処理": [
#     "市場のどの時間幅でも、保存した最終確認の境目の最も早い時刻を使う",
#     "境目がなくても、現在から最終確認の日数を引いた時刻より後は読まない"
#   ],
#   "引数": {
#     "store": "保存先", "symbol": "銘柄", "horizon_min": "時間幅", "config": "設定",
#     "now_ms": "現在"
#   },
#   "戻り値": {"end_ms": "終わり(含まない)"},
#   "補足": ["時間幅ごとに境目が違うので、安全側に最も早い境目にします"]
# }
def _boundary(
    store: Store, symbol: str, horizon_min: int, config: PredictConfig, now_ms: int
) -> int:
    market = market_key(symbol)
    saved = [store.holdout_boundary(market, horizon) for horizon in {horizon_min, *config.horizons}]
    known = [int(value) for value in saved if value is not None]
    return min([now_ms - config.holdout_days * _DAY_MS, *known])


# {
#   "責務": {"_load": "期間の足を、学習と同じ読み方の中値の足にする"},
#   "処理": [
#     "仮定のスプレッドが要る足は、境目より前の気配の表で読む",
#     "他は買値と売値の足を優先する"
#   ],
#   "引数": {
#     "store": "保存先", "source": "取得元", "symbol": "銘柄", "start_ms": "開始",
#     "end_ms": "終了(含まない)", "holdout_ms": "最終確認の境目", "config": "設定"
#   },
#   "戻り値": {"series": "中値の足。なければ長さ0"}
# }
def _load(
    store: Store,
    source: str,
    symbol: str,
    start_ms: int,
    end_ms: int,
    holdout_ms: int,
    config: PredictConfig,
) -> Series:
    assumed = _assumed_price_type(store, source, symbol, end_ms)
    if assumed is None:
        return load_series(store, source, symbol, start_ms, end_ms)
    if source == YAHOO_SOURCE:
        rate = config.assumed_spread_rates.get(trading_venue(source, symbol))
        if rate is None:
            raise ValueError("仮定のスプレッドの割合の設定がありません")
        return load_equity_series(store, source, symbol, start_ms, end_ms, rate)
    venue, name = source, symbol
    if assumed != "trade":
        venue, name, _ = input_for(source, symbol, ())
    elif (rate := config.assumed_spread_rates.get(trading_venue(source, symbol))) is not None:
        # 気配の記録がない約定の足(クラウドの暗号資産)は、設定の割合のスプレッドで読み、
        # 取引のない短い分は直前の終値で埋める
        series = load_equity_series(store, source, symbol, start_ms, end_ms, rate)
        return fill_flat_minutes(series, _CRYPTO_FILL_MAX_MIN)
    table, _ = training_spread_table(store, venue, name, holdout_ms)
    return load_series(
        store, source, symbol, start_ms, end_ms, spread_from_table(table, f"{venue} {name}")
    )


# {
#   "責務": {"_window_series": "指定の時刻以後の足だけを返す"},
#   "引数": {"series": "足", "start_ms": "開始"},
#   "戻り値": {"part": "足"}
# }
def _window_series(series: Series, start_ms: int) -> Series:
    at = int(np.searchsorted(series.ts_ms, start_ms))
    return Series(
        *(
            getattr(series, name)[at:]
            for name in ("ts_ms", "open", "high", "low", "close", "spread")
        )
    )


# {
#   "責務": {"_summary": "値の分布の要約を返す"},
#   "引数": {"values": "値"},
#   "戻り値": {"summary": "平均、5%、50%、95%の点"}
# }
def _summary(values: np.ndarray) -> dict[str, float]:
    low, mid, high = np.quantile(values, [0.05, 0.5, 0.95])
    return {"mean": float(values.mean()), "p05": float(low), "p50": float(mid), "p95": float(high)}


# {
#   "責務": {"_stats": "分布の要約を、1行の文にする"},
#   "引数": {"summary": "_summaryの結果"},
#   "戻り値": {"text": "文"}
# }
def _stats(summary: dict[str, float]) -> str:
    return (
        f"平均 {summary['mean']:+.5%} 5% {summary['p05']:+.5%} 中央 {summary['p50']:+.5%} "
        f"95% {summary['p95']:+.5%}"
    )


# {
#   "責務": {"_day": "UTCのミリ秒を日付の文にする"},
#   "引数": {"ts_ms": "UTCのミリ秒"},
#   "戻り値": {"text": "YYYY-MM-DD"}
# }
def _day(ts_ms: int) -> str:
    return str(np.datetime64(int(ts_ms), "ms").astype("datetime64[D]"))
