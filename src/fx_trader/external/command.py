# {
#   "責務": {"command": "コマンド external-experts の本体。外部の予想役を過去データで測る"},
#   "補足": [
#     "読む価格は、最終確認の境目より前だけです。境目は strategies と同じ求め方です",
#     "測るのは evaluate.evaluate_externals。合算にはまだ渡しません",
#     "record=Trueの時だけ、試した数(種類external)を試行に書きます。実口座には流しません"
#   ]
# }
from collections.abc import Mapping, Sequence
from typing import Any

from fx_trader.equities import trading_venue
from fx_trader.external.evaluate import (
    TRIAL_KIND,
    count_external_trials,
    evaluate_externals,
    trial_keys,
)
from fx_trader.external.experts import external_names
from fx_trader.external.signals import SignalSettings
from fx_trader.market_hours import Exchange
from fx_trader.predict.backtest import Costs
from fx_trader.predict.config import PredictConfig, rate_of
from fx_trader.predict.sessions import rule_of
from fx_trader.storage import Store
from fx_trader.strategies.command import _boundary, _load

_DAY_MS = 86_400_000
# 合図の計算の前に、期間の前から読む日数。最長の見る本数(1920本の15分足は20日)と余裕
_LEAD_DAYS = 45


# {
#   "責務": {"run_externals": "外部の予想役を過去データで測り、結果をまとめる"},
#   "処理": [
#     "最終確認の境目より前で、指定の日数の足を読む",
#     "試した数を、記録済みの外部の試行と今回の数から求める",
#     "evaluate_externalsで測る",
#     "record=Trueなら、試した数を保存する"
#   ],
#   "引数": {
#     "store": "価格と記録の保存先", "config": "予測の設定", "source": "取得元", "symbol": "銘柄",
#     "horizon_min": "時間幅(分)", "days": "測る日数", "runs": "乱数売買の回数。なければ関門の設定",
#     "names": "予想役の名前。空なら全部", "record": "保存するか", "now_ms": "現在のUTCミリ秒",
#     "exchanges": "取引所の表。株式に必要", "progress": "進み具合の文を受け取る関数",
#     "start_ms": "測る開始。なければ境目から日数を引いた時刻"
#   },
#   "戻り値": {"result": "evaluate_externalsの結果に、source、symbolを足したもの"},
#   "エラー": {"ValueError": "足がない、手数料や時間幅の設定がない、知らない予想役"}
# }
def run_externals(
    store: Store,
    config: PredictConfig,
    *,
    source: str,
    symbol: str,
    horizon_min: int,
    days: int,
    runs: int | None = None,
    names: Sequence[str] = (),
    record: bool = False,
    now_ms: int,
    exchanges: Mapping[str, Exchange] | None = None,
    progress=None,
    start_ms: int | None = None,
) -> dict[str, Any]:
    say = progress or (lambda _: None)
    chosen = tuple(names) or external_names()
    unknown = [name for name in chosen if name not in external_names()]
    if unknown:
        raise ValueError(f"知らない外部の予想役です: {unknown}")
    venue = trading_venue(source, symbol)
    if venue not in config.fee_rates:
        raise ValueError(f"手数料の設定がありません: {venue}")
    if horizon_min not in config.step_minutes:
        raise ValueError(f"時間幅の設定がありません: {horizon_min}")
    step_min = config.step_minutes[horizon_min]
    end_ms = _boundary(store, symbol, horizon_min, config, now_ms)
    first_ms = start_ms if start_ms is not None else end_ms - days * _DAY_MS
    say("価格の読み込み")
    series = _load(store, source, symbol, first_ms - _LEAD_DAYS * _DAY_MS, end_ms, end_ms, config)
    if not len(series.ts_ms):
        raise ValueError(f"価格がありません: {source} {symbol}")
    rule = rule_of(source, symbol, exchanges, config.sessions)
    costs = Costs(
        rate_of(config.fee_rates, config.fx_conversion_rates, venue), config.slippage_spreads
    )
    settings = SignalSettings(bar_min=step_min)
    keys = trial_keys(chosen, horizon_min, step_min, settings)
    tried = count_external_trials(store.trials(), symbol=symbol, horizon_min=horizon_min, keys=keys)
    say(f"測定 {len(chosen)}件、試した数 {tried}")
    result = evaluate_externals(
        series,
        start_ms=first_ms,
        horizon_min=horizon_min,
        step_min=step_min,
        atr_multiple=config.atr_multiple,
        costs=costs,
        rule=rule,
        settings=settings,
        names=chosen,
        guard=config.guard,
        trial_count=tried,
        random_runs=runs,
    )
    result |= {"source": source, "symbol": symbol, "confirm_used": False, "holdout_used": False}
    if record:
        store.save_trial(
            {
                "kind": TRIAL_KIND,
                "status": "ok",
                "reason": None,
                "now_ms": now_ms,
                "source": source,
                "symbol": symbol,
                "horizon_min": horizon_min,
                "tried": tried,
                "names": list(chosen),
                "trial_keys": keys,
                "period": result["period"],
                "confirm_used": False,
                "holdout_used": False,
            }
        )
    return result
