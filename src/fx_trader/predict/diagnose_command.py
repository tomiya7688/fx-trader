# {
#   "責務": {"diagnose_command": "コマンド diagnose の本体。診断と、試した数の記録"},
#   "補足": [
#     "読む価格は、最終確認の境目より前だけです。境目は strategies と同じ求め方です",
#     "費用は設定の手数料とすべり(decision.entry_cost と同じ式)です",
#     "予測の間隔と取引日の規則は、取得元と銘柄から設定で決めます(FX、暗号資産、株式)",
#     "record=Trueの時だけ、試した数(種類diagnose)を試行に書きます。実口座には流しません"
#   ]
# }
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import replace
from datetime import UTC, datetime
from typing import Any

from fx_trader.equities import trading_venue
from fx_trader.market_hours import Exchange
from fx_trader.predict.backtest import Costs
from fx_trader.predict.config import PredictConfig, rate_of
from fx_trader.predict.diagnose import STAGES, DiagnoseOptions, diagnose
from fx_trader.predict.diagnose_frame import Frame, build_frame
from fx_trader.predict.diagnose_methods import DEFAULT_METHODS, default_registry, resolve_names
from fx_trader.predict.guard import DIAGNOSE_KIND
from fx_trader.predict.series import load_equity_series
from fx_trader.predict.sessions import rule_of, venue_market
from fx_trader.predict.trials import market_key
from fx_trader.storage import Store
from fx_trader.strategies.command import _assumed_price_type, _boundary, _load

_DAY_MS = 86_400_000
# 特徴の計算の前に、行の開始より前から読む日数(最長の特徴の履歴と余裕)
_LEAD_DAYS = 45
# 銘柄をプールする学習(pooled_ridge)の対象の組。取り込み済みで足がある銘柄だけを使う
POOL_SYMBOLS = ("BTC", "ETH", "SOL", "XRP", "DOGE", "LTC")
# 急落後の反発(capitulation_pool)がプールする銘柄
CAPITULATION_SYMBOLS = ("BTC", "ETH", "SOL", "XRP")


# {
#   "責務": {"prior_diagnose_keys": "記録済みの診断の試行から、同じ市場と時間幅の鍵を集める"},
#   "引数": {"trials": "store.trials()の一覧", "symbol": "銘柄", "horizon_min": "時間幅"},
#   "戻り値": {"keys": "鍵の集合"}
# }
def prior_diagnose_keys(
    trials: Iterable[Mapping[str, Any]], *, symbol: str, horizon_min: int
) -> set[str]:
    market = market_key(symbol)
    found: set[str] = set()
    for record in trials:
        if record.get("kind") != DIAGNOSE_KIND or record.get("status") != "ok":
            continue
        if record.get("horizon_min") != horizon_min:
            continue
        if market_key(str(record.get("symbol") or " ")) != market:
            continue
        found.update(str(key) for key in record.get("trial_keys") or [])
    return found


# {
#   "責務": {"count_diagnose_trials": "記録済みの診断の鍵と今回の鍵から、試した数を返す"},
#   "引数": {"trials": "試行の一覧", "symbol": "銘柄", "horizon_min": "時間幅", "keys": "今回の鍵"},
#   "戻り値": {"count": "試した数。1以上"}
# }
def count_diagnose_trials(
    trials: Iterable[Mapping[str, Any]], *, symbol: str, horizon_min: int, keys: Iterable[str]
) -> int:
    found = prior_diagnose_keys(trials, symbol=symbol, horizon_min=horizon_min) | set(keys)
    return max(1, len(found))


# {
#   "責務": {"_summary": "段階ごとの優位の有無と主な値を、試行の記録に残す要約にする"},
#   "引数": {"result": "diagnoseの結果"},
#   "戻り値": {"summary": "段階から要約の表。edge、any_edgeを含む"}
# }
def _summary(result: Mapping[str, Any]) -> dict[str, Any]:
    summary: dict[str, Any] = {"edge": result["verdict"]["any_edge"]}
    if "ic" in result:
        best = result["ic"]["features"][:1]
        summary["ic"] = {
            "edge": result["ic"]["edge"],
            "top_feature": best[0]["name"] if best else None,
            "top_t": best[0]["t"] if best else None,
        }
    if "decile" in result:
        summary["decile"] = {
            "edge": result["decile"]["edge"],
            "edge_methods": [n for n, m in result["decile"]["methods"].items() if m["edge"]],
        }
    if "scene" in result:
        total = result["scene"]["eval_total"]
        summary["scene"] = {
            "edge": result["scene"]["edge"],
            "tested": result["scene"]["tested"],
            "chosen": len(result["scene"]["chosen"]),
            "eval_net_bp": None if total is None else total["net_bp"],
        }
    if "adaptive" in result:
        summary["adaptive"] = {
            "edge": result["adaptive"]["edge"],
            "runs": [
                {
                    "z": row["z"],
                    "trades": row["trades"],
                    "net_bp": None if row["summary"] is None else row["summary"]["net_bp"],
                }
                for row in result["adaptive"]["runs"]
            ],
        }
    return summary


# {
#   "責務": {"run_diagnose": "価格を読んで診断を行い、結果をまとめる"},
#   "処理": [
#     "最終確認の境目より前の足を読む(行の開始より前の特徴用の足を含む)",
#     "取得元と銘柄から、手数料、取引日の規則、予測の間隔を設定で決める",
#     "行を作り、記録済みの鍵と合わせて試した数を決めて診断する",
#     "record=Trueなら、試した数、期間、条件、要約を試行に保存する"
#   ],
#   "引数": {
#     "store": "価格と記録の保存先", "config": "予測の設定", "source": "取得元", "symbol": "銘柄",
#     "horizon_min": "時間幅(分)", "stages": "段階。空なら全部",
#     "from_year": "行の開始の年(UTC)。なければ最初から", "hl_days": "適応の半減期(日)",
#     "methods": "組み込みに加える手法(外部の予想役の名前も可)", "max_rows": "行数の上限",
#     "record": "保存するか", "now_ms": "現在のUTCミリ秒", "exchanges": "取引所の表。株式に必要",
#     "progress": "進み具合の文を受け取る関数", "feature_groups": "特徴の群。なければ設定",
#     "options": "診断の設定。なければ既定"
#   },
#   "戻り値": {"result": "diagnoseの結果に、取得元、銘柄、費用の条件を足したもの"},
#   "副作用": {"データベース": "recordの時だけ、試行を1件追加する"},
#   "エラー": {"ValueError": "足がない、手数料や時間幅の設定がない、知らない段階や手法"}
# }
def run_diagnose(
    store: Store,
    config: PredictConfig,
    *,
    source: str,
    symbol: str,
    horizon_min: int,
    now_ms: int,
    stages: Sequence[str] = (),
    from_year: int | None = None,
    hl_days: float = 60.0,
    methods: Sequence[str] = (),
    max_rows: int | None = None,
    record: bool = False,
    exchanges: Mapping[str, Exchange] | None = None,
    progress: Callable[[str], None] | None = None,
    feature_groups: Sequence[str] | None = None,
    options: DiagnoseOptions | None = None,
) -> dict[str, Any]:
    say = progress or (lambda _: None)
    chosen = tuple(stages) or STAGES
    unknown = [stage for stage in chosen if stage not in STAGES]
    if unknown:
        raise ValueError(f"知らない段階です: {unknown}。使える段階: {', '.join(STAGES)}")
    names = [*DEFAULT_METHODS, *(n for n in resolve_names(methods) if n not in DEFAULT_METHODS)]
    registry = default_registry()
    venue = trading_venue(source, symbol)
    if venue not in config.fee_rates:
        raise ValueError(f"手数料の設定がありません: {venue}")
    if horizon_min not in config.step_minutes:
        raise ValueError(f"時間幅の設定がありません: {horizon_min}")
    step_min = config.step_minutes[horizon_min]
    end_ms = _boundary(store, symbol, horizon_min, config, now_ms)
    first_ms = 0 if from_year is None else _year_start(from_year)
    say("価格の読み込み")
    series = _load(
        store, source, symbol, max(0, first_ms - _LEAD_DAYS * _DAY_MS), end_ms, end_ms, config
    )
    if not len(series.ts_ms):
        raise ValueError(f"価格がありません: {source} {symbol}")
    rule = rule_of(source, symbol, exchanges, config.sessions)
    costs = Costs(
        rate_of(config.fee_rates, config.fx_conversion_rates, venue), config.slippage_spreads
    )
    say("行の作成")
    groups = tuple(feature_groups) if feature_groups is not None else config.feature_groups
    frame = build_frame(
        series,
        horizon_min=horizon_min,
        step_min=step_min,
        costs=costs,
        groups=groups,
        rule=rule,
        market=venue_market(venue) if rule.exchange is None else None,
        from_ms=first_ms,
        end_ms=end_ms,
        max_rows=max_rows,
        atr_multiple=config.atr_multiple,
        symbol=symbol,
        traded_ms=_traded_minutes(store, config, source, symbol, first_ms, end_ms),
    )
    pool = POOL_SYMBOLS if "pooled_ridge" in names else ()
    if "capitulation_pool" in names:
        pool = pool or CAPITULATION_SYMBOLS
    if pool:
        frame = replace(
            frame,
            peers=_peer_frames(
                store,
                config,
                source,
                symbol,
                horizon_min,
                now_ms,
                first_ms,
                say,
                frame,
                groups,
                pool,
            ),
        )
    options = replace(
        options or DiagnoseOptions(), hl_days=hl_days, from_year=from_year, max_rows=max_rows
    )
    prior = prior_diagnose_keys(store.trials(), symbol=symbol, horizon_min=horizon_min)
    result = diagnose(
        frame,
        methods=names,
        stages=chosen,
        options=options,
        registry=registry,
        prior_keys=prior,
        guard=config.guard,
        progress=progress,
    )
    result["cost"] |= {"fee_rate": costs.fee_rate, "slippage_spreads": costs.slippage_spreads}
    result |= {
        "source": source,
        "symbol": symbol,
        "confirm_used": False,
        "holdout_used": False,
        "boundary_ms": int(end_ms),
    }
    if record:
        store.save_trial(
            {
                "kind": DIAGNOSE_KIND,
                "status": "ok",
                "reason": None,
                "now_ms": now_ms,
                "source": source,
                "symbol": symbol,
                "horizon_min": horizon_min,
                "step_min": step_min,
                "tried": result["trial_count"],
                "trial_keys": result["trial_keys"],
                "periods": {
                    "test_first_ms": result["period"]["first_ms"],
                    "test_last_ms": result["period"]["last_ms"],
                },
                "conditions": {
                    "stages": list(chosen),
                    "methods": result["methods"]["used"],
                    "from_year": from_year,
                    "max_rows": max_rows,
                    "hl_days": hl_days,
                    "train_years": options.train_years,
                    "alpha": result["alpha"],
                    "correction": result["correction"],
                    "rows": result["rows"],
                },
                "summary": _summary(result),
                "confirm_used": False,
                "holdout_used": False,
            }
        )
    return result


# {
#   "責務": {"_year_start": "UTCの年の始まりのミリ秒を返す"},
#   "引数": {"year": "年"},
#   "戻り値": {"ms": "ミリ秒"}
# }
def _year_start(year: int) -> int:
    return int(datetime(year, 1, 1, tzinfo=UTC).timestamp() * 1000)


# {
#   "責務": {"_traded_minutes": "取引があった1分足の開始時刻を返す(約定の足を埋める前の足)"},
#   "処理": ["仮定のスプレッドで読む取得元だけ、埋める前の足を読む", "他はNone(足が全部実在)"],
#   "引数": {
#     "store": "保存先", "config": "設定", "source": "取得元", "symbol": "銘柄",
#     "first_ms": "行の開始", "end_ms": "終わり(含まない。最終確認の境目)"
#   },
#   "戻り値": {"traded_ms": "開始時刻の配列かNone"}
# }
def _traded_minutes(store, config, source, symbol, first_ms, end_ms):
    assumed = _assumed_price_type(store, source, symbol, end_ms)
    rate = config.assumed_spread_rates.get(trading_venue(source, symbol))
    if assumed != "trade" or rate is None:
        return None
    start = max(0, first_ms - _LEAD_DAYS * _DAY_MS)
    return load_equity_series(store, source, symbol, start, end_ms, rate).ts_ms


# {
#   "責務": {"_peer_frames": "銘柄をプールする学習のために、同じ取得元の他の銘柄の行を作る"},
#   "処理": [
#     "対象の銘柄がPOOL_SYMBOLSにない時は、空を返す(pooled_ridgeは飛ばされる)",
#     "他の銘柄ごとに、その銘柄の最終確認の境目より前の足を読み、対象と同じ条件で行を作る",
#     "足がない銘柄は入れない"
#   ],
#   "引数": {
#     "store": "保存先", "config": "設定", "source": "取得元", "symbol": "対象の銘柄",
#     "horizon_min": "時間幅", "now_ms": "現在", "first_ms": "行の開始", "say": "進み具合",
#     "frame": "対象の行(予測の間隔を揃える)", "groups": "特徴の群",
#     "pool": "プールする銘柄(既定はPOOL_SYMBOLS)"
#   },
#   "戻り値": {"peers": "銘柄から行の表"}
# }
def _peer_frames(
    store: Store,
    config: PredictConfig,
    source: str,
    symbol: str,
    horizon_min: int,
    now_ms: int,
    first_ms: int,
    say: Callable[[str], None],
    frame: Frame,
    groups: Sequence[str],
    pool: Sequence[str] = POOL_SYMBOLS,
) -> dict[str, Frame]:
    if symbol not in pool:
        return {}
    venue = trading_venue(source, symbol)
    costs = Costs(
        rate_of(config.fee_rates, config.fx_conversion_rates, venue), config.slippage_spreads
    )
    peers: dict[str, Frame] = {}
    for other in pool:
        if other == symbol:
            continue
        end_ms = _boundary(store, other, horizon_min, config, now_ms)
        say(f"他の銘柄の読み込み {other}")
        series = _load(
            store, source, other, max(0, first_ms - _LEAD_DAYS * _DAY_MS), end_ms, end_ms, config
        )
        if not len(series.ts_ms):
            continue
        rule = rule_of(source, other, None, config.sessions)
        peers[other] = build_frame(
            series,
            horizon_min=horizon_min,
            step_min=frame.step_min,
            costs=costs,
            groups=groups,
            rule=rule,
            market=venue_market(venue) if rule.exchange is None else None,
            from_ms=first_ms,
            end_ms=end_ms,
            atr_multiple=config.atr_multiple,
            symbol=other,
            traded_ms=_traded_minutes(store, config, source, other, first_ms, end_ms),
        )
    return peers
