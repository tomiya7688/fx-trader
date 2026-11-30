# {
#   "責務": {
#     "orchestrate": "予想役を3方式で合算し、選ぶ期間で比べて試行を記録する"
#   },
#   "補足": [
#     "使う期間は、portfolioと同じ選ぶ期間だけです。確かめる期間と最終確認の期間は読みません",
#     "予想役は、保存した版の合図(学習の手法)と、指標の予想役(同じ分割で学習)です",
#     "合算した期待値は、既存の版の合図と同じ形にして、portfolioの口座の模擬で成績を出します",
#     "選ぶ期間で均等より1日の平均損益が大きい方式だけを採用の印にします。注文は送りません"
#   ]
# }
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

from fx_trader.equities import trading_venue
from fx_trader.market_hours import Exchange
from fx_trader.models import MINUTE_MS
from fx_trader.predict.backtest import Costs
from fx_trader.predict.blend import (
    METHODS,
    NEVER_KNOWN_MS,
    BlendSettings,
    equal_blend,
    learned_blend,
    performance_blend,
    scene_codes,
    trailing_mean,
)
from fx_trader.predict.config import PredictConfig, rate_of
from fx_trader.predict.decision import DECISIONS, decide
from fx_trader.predict.evaluate import (
    _assumed_price_type,
    _load_assumed,
    _period_end,
    _plain,
    _reason,
    _slice,
    stop_widths,
)
from fx_trader.predict.experts import (
    INDICATOR_EXPERTS,
    expert_inputs,
    fit_indicator_experts,
    forecast_indicators,
)
from fx_trader.predict.features import build_features, subset
from fx_trader.predict.labels import make_labels
from fx_trader.predict.portfolio import (
    Candidate,
    Chosen,
    Options,
    candidates,
    load_prices,
    periods,
    simulate_account,
    summary,
)
from fx_trader.predict.registry import load_meta, version_macro
from fx_trader.predict.series import Series, load_series
from fx_trader.predict.sessions import FX_CRYPTO_RULE, SessionRule
from fx_trader.predict.splits import walk_forward
from fx_trader.storage import Store
from fx_trader.strategies.experts import GENERATED_GROUP, generated_experts
from fx_trader.strategies.runs import RunSettings
from fx_trader.strategies.signals import StrategySettings

_DAY_MS = 86_400_000
# 模型の予想役の群の名前
MODEL_GROUP = "model"


# {
#   "責務": {"BlendData": "選ぶ期間の行ごとの、予想役の期待値と、合算と成績に使う値を保持する"},
#   "フィールド": {
#     "names": "予想役の名前", "groups": "予想役の群", "ts_ms": "予測の時刻(昇順)",
#     "forecasts": "行×予想役の期待値(価格差)。予想がない行はnan", "cost": "往復の費用",
#     "outcome": "実際の変化。結果がない行はnan",
#     "known_ms": "結果が確定する時刻。結果がない行はNEVER_KNOWN_MS",
#     "scene": "場面の番号", "atr": "ATR", "stop_width": "損切りの幅", "hour": "日本時間の時",
#     "vote": "多数決の向き"
#   }
# }
@dataclass(frozen=True, eq=False)
class BlendData:
    names: tuple[str, ...]
    groups: tuple[str, ...]
    ts_ms: np.ndarray
    forecasts: np.ndarray
    cost: np.ndarray
    outcome: np.ndarray
    known_ms: np.ndarray
    scene: np.ndarray
    atr: np.ndarray
    stop_width: np.ndarray
    hour: np.ndarray
    vote: np.ndarray


# {
#   "責務": {"IndicatorRows": "指標の予想役の、検証の行ごとの期待値と、場面と結果を保持する"},
#   "フィールド": {
#     "ts_ms": "予測の時刻(昇順)", "forecasts": "行×指標の予想役の期待値(INDICATOR_EXPERTSの順)",
#     "scene": "場面の番号", "outcome": "実際の変化。結果がない行はnan",
#     "known_ms": "結果が確定する時刻。結果がない行はNEVER_KNOWN_MS"
#   }
# }
@dataclass(frozen=True, eq=False)
class IndicatorRows:
    ts_ms: np.ndarray
    forecasts: np.ndarray
    scene: np.ndarray
    outcome: np.ndarray
    known_ms: np.ndarray


# {
#   "責務": {"compare_blends": "3方式の合算と、予想役の単独を、選ぶ期間で同じ条件で模擬して比べる"},
#   "処理": [
#     "均等、成績で重み付け、学習で重み付けの期待値を求める",
#     "期待値が費用を超える向きに建てる合図を作り、版の合図と同じ形にする",
#     "portfolioの口座の模擬で、方式ごとと予想役ごとの成績を求める",
#     "成績と学習の重み付けは、取引があり、均等より1日の平均損益が大きい場合だけ採用の印を付ける"
#   ],
#   "引数": {
#     "base": "価格の入力と費用の条件を持つ版", "data": "選ぶ期間の行ごとの値",
#     "prices": "価格の対応表", "start_ms": "選ぶ期間の開始(含む)", "split_ms": "選ぶ期間の終わり",
#     "config": "予測の設定", "settings": "合算の設定"
#   },
#   "戻り値": {"result": "methods、experts、tried、採用した方式"},
#   "エラー": {"ValueError": "行がない、行が選ぶ期間の外にある"},
#   "補足": ["行の時刻が選ぶ期間の外なら、確かめる期間を読まないために失敗にします"]
# }
def compare_blends(
    base: Candidate,
    data: BlendData,
    prices: Mapping[str, Series],
    start_ms: int,
    split_ms: int,
    config: PredictConfig,
    settings: BlendSettings,
) -> dict[str, Any]:
    if not len(data.ts_ms):
        raise ValueError("合算する行がありません")
    if int(data.ts_ms[0]) < start_ms or int(data.ts_ms[-1]) >= split_ms:
        raise ValueError("行が選ぶ期間の外にあります")
    scene = data.scene
    equal = equal_blend(data.forecasts)
    performance = performance_blend(
        ts_ms=data.ts_ms,
        forecasts=data.forecasts,
        cost=data.cost,
        outcome=data.outcome,
        known_ms=data.known_ms,
        scene=scene,
        settings=settings,
    )
    learned = learned_blend(
        ts_ms=data.ts_ms,
        forecasts=data.forecasts,
        atr=data.atr,
        outcome=data.outcome,
        known_ms=data.known_ms,
        scene=scene,
        settings=settings,
    )
    evs = {"equal": equal.ev, "performance": performance.ev, "learned": learned}
    methods: dict[str, Any] = {}
    for name in METHODS:
        row = _simulate(base, data, evs[name], name, prices, start_ms, split_ms, config)
        row["rows_without_signal"] = int(np.count_nonzero(~np.isfinite(evs[name])))
        methods[name] = row
    methods["performance"]["mean_weights"] = _mean_weights(performance.weights, data.names)
    base_mean = methods["equal"]["summary"]["mean"]
    methods["equal"]["adopted"] = None
    for name in METHODS[1:]:
        mean = methods[name]["summary"]["mean"]
        # 取引がない方式は、均等が負けていても採用しない
        traded = methods[name]["summary"]["trades"] > 0
        methods[name]["adopted"] = (
            traded and mean is not None and (base_mean is None or mean > base_mean)
        )
    experts = {
        name: _simulate(
            base, data, data.forecasts[:, number], name, prices, start_ms, split_ms, config
        )
        for number, name in enumerate(data.names)
    }
    return {
        "methods": methods,
        "experts": experts,
        "adopted": [name for name in METHODS[1:] if methods[name]["adopted"]],
        # 試した数。方式と予想役の単独の数
        "tried": len(methods) + len(experts),
    }


# {
#   "責務": {"run_orchestration": "取得元の版を集め、銘柄と時間幅ごとに3方式を比べて記録する"},
#   "処理": [
#     "取得元の版のうち、建てる判定の方式が同じものを、学習の取得元、銘柄、時間幅でまとめる",
#     "まとまりごとに、選ぶ期間を決め、指標の予想役と合算を作って比べる",
#     "まとまりごとに試行を1件記録する。失敗は理由を付けて記録して続ける"
#   ],
#   "引数": {
#     "store": "価格と試行の保存先", "root": "模型の保存先", "config": "予測の設定",
#     "source": "取得元。カンマ区切りの文字か一覧", "now_ms": "現在のUTCミリ秒",
#     "decision": "予想役にする版の、建てる判定の方式", "settings": "合算の設定",
#     "progress": "進み具合の文を受け取る関数。Noneは知らせない",
#     "exchanges": "取引所の表。株式の版に必要",
#     "strategies": "予想役に足す生成戦略の名前。空なら足さない。試した数は試行のtriedに足す",
#     "macro_store": "外部市場の日足の保存先。Noneは価格の保存先。群macroの版に使う"
#   },
#   "戻り値": {"records": "記録した試行の一覧。版がなければ空"},
#   "副作用": {"データベース": "kind=orchestrateの試行をまとまりごとに保存する"}
# }
def run_orchestration(
    store: Store,
    root: Path,
    config: PredictConfig,
    source: str | Sequence[str],
    now_ms: int,
    *,
    decision: str = DECISIONS[0],
    settings: BlendSettings | None = None,
    progress: Callable[[str], None] | None = None,
    exchanges: Mapping[str, Exchange] | None = None,
    strategies: Sequence[str] = (),
    macro_store: Store | None = None,
) -> list[dict[str, Any]]:
    if decision not in DECISIONS:
        raise ValueError(f"知らない建てる判定の方式です: {decision!r}")
    settings = settings or BlendSettings()
    report = progress or (lambda _: None)
    found = [
        item
        for item in candidates(store, root, source, exchanges=exchanges)
        if item.decision == decision
    ]
    groups: dict[tuple, list[Candidate]] = {}
    for item in found:
        groups.setdefault((item.source, item.symbol, item.horizon_min), []).append(item)
    records = []
    for key, items in sorted(groups.items()):
        started = time.monotonic()
        report(f"合算の比較: {key[0]} {key[1]} {key[2]}分")
        record: dict[str, Any] = {
            "kind": "orchestrate",
            "status": "ok",
            "reason": None,
            "source": key[0],
            "symbol": key[1],
            "horizon_min": key[2],
            "decision": decision,
            "settings": asdict(settings),
            "confirm_used": False,
            "holdout_used": False,
        }
        try:
            record |= _run_group(
                store,
                root,
                config,
                sorted(items, key=_version),
                settings,
                report,
                tuple(strategies),
                macro_store,
            )
        except Exception as error:
            record |= {"status": "failed", "reason": _reason(error)}
        record["elapsed_seconds"] = time.monotonic() - started
        record = _plain(record)
        store.save_trial(record)
        records.append(record)
    return records


# {
#   "責務": {"_shape": "予想役を同じ行にそろえるために、版で同じでなければならない値を返す"},
#   "処理": ["最終確認の境目と予測の間隔を返す"],
#   "引数": {"item": "版"},
#   "戻り値": {"shape": "境目と間隔の組"}
# }
def _shape(item: Candidate) -> tuple[int, int]:
    return item.holdout_ms, item.step_min


# {
#   "責務": {"_version": "版の並べ替えの鍵を返す"},
#   "処理": ["版の名前を返す"],
#   "引数": {"item": "版"},
#   "戻り値": {"version": "版の名前"}
# }
def _version(item: Candidate) -> str:
    return item.version


# {
#   "責務": {"_run_group": "1つのまとまりの選ぶ期間の行を作って、3方式を比べる"},
#   "処理": [
#     "最初の版と同じ境目と予測の間隔の版だけを予想役にし、他は理由を残して除く",
#     "選ぶ期間を決め、価格と学習の足を読んで、指標の予想役の行を作る",
#     "学習の手法の合図と指標の予想役の行を、時刻の共通の行にそろえる",
#     "3方式を比べる"
#   ],
#   "引数": {
#     "store": "保存先", "root": "模型の保存先", "config": "予測の設定",
#     "items": "同じ銘柄と時間幅の版(名前の順)", "settings": "合算の設定", "report": "進み具合"
#   },
#   "戻り値": {"fields": "試行に加える内容"},
#   "エラー": {"ValueError": "共通の行がない、特徴が版と合わない"}
# }
def _run_group(
    store: Store,
    root: Path,
    config: PredictConfig,
    items: list[Candidate],
    settings: BlendSettings,
    report: Callable[[str], None],
    strategies: tuple[str, ...] = (),
    macro_store: Store | None = None,
) -> dict[str, Any]:
    base = items[0]
    used = [item for item in items if (item.holdout_ms, item.step_min) == _shape(base)]
    rejected = [
        {"version": item.version, "reason": "最終確認の境目か予測の間隔が違います"}
        for item in items
        if item not in used
    ]
    start_ms, split_ms, end_ms = periods(used, config.portfolio.select_share)
    meta = load_meta(root, base.version)
    report("価格の読み込み")
    prices = load_prices(store, used, config, split_ms=split_ms)
    report("指標の予想役の学習")
    rows = indicator_rows(
        store, meta, settings, start_ms, split_ms, base.rule, macro_store=macro_store
    )
    common = rows.ts_ms
    for item in used:
        common = np.intersect1d(common, item.signals["ts_ms"])
    common = common[(common >= start_ms) & (common < split_ms)]
    if not len(common):
        raise ValueError("版の合図と指標の予想役に、共通の行がありません")
    names = tuple(spec.name for spec in INDICATOR_EXPERTS)
    groups = tuple(spec.group for spec in INDICATOR_EXPERTS)
    model_names = tuple(f"model:{item.method}" for item in used)
    at = np.searchsorted(rows.ts_ms, common)
    columns = [item.signals["ev"][np.searchsorted(item.signals["ts_ms"], common)] for item in used]
    signals = base.signals
    place = np.searchsorted(signals["ts_ms"], common)
    data = BlendData(
        names=(*model_names, *names),
        groups=(*(MODEL_GROUP,) * len(used), *groups),
        ts_ms=common,
        forecasts=np.column_stack([*columns, rows.forecasts[at]]).astype(np.float64),
        cost=signals["cost"][place].astype(np.float64),
        outcome=rows.outcome[at],
        known_ms=rows.known_ms[at],
        scene=rows.scene[at],
        atr=signals["atr"][place].astype(np.float64),
        stop_width=signals["stop_width"][place].astype(np.float64),
        hour=signals["hour"][place],
        vote=signals["vote"][place],
    )
    if strategies:
        report("生成戦略の予想役")
        data = _with_generated(store, config, meta, base, data, rows, strategies, split_ms)
    report("3方式の比較")
    result = compare_blends(base, data, prices, start_ms, split_ms, config, settings)
    return result | {
        "versions": [item.version for item in used],
        "rejected_versions": rejected,
        "experts_list": [
            {"name": name, "group": group}
            for name, group in zip(data.names, data.groups, strict=True)
        ],
        "periods": {"start_ms": start_ms, "split_ms": split_ms, "end_ms": end_ms},
        "rows": len(common),
        "generated": list(strategies),
    }


# {
#   "責務": {"_with_generated": "生成戦略を、予想役として行に足す"},
#   "処理": [
#     "選ぶ期間の終わりで切った足から、戦略の模擬の取引と合図を作る",
#     "確定済みの取引だけから、行ごとの予想を作り、予想役の列に足す"
#   ],
#   "引数": {
#     "store": "価格の保存先", "config": "予測の設定", "meta": "版の情報", "base": "先頭の版",
#     "data": "行ごとの値", "strategies": "生成戦略の名前", "split_ms": "選ぶ期間の終わり"
#   },
#   "戻り値": {"data": "予想役を足した行ごとの値"},
#   "補足": [
#     "最終確認の境目より前で、さらに選ぶ期間の終わりで切るので、確かめる期間の足は読みません"
#   ]
# }
def _with_generated(
    store: Store,
    config: PredictConfig,
    meta: dict,
    base: Candidate,
    data: BlendData,
    rows: IndicatorRows,
    strategies: tuple[str, ...],
    split_ms: int,
) -> BlendData:
    source, symbol = meta["source"], meta["symbol"]
    loaded = _load_before(
        store,
        source,
        symbol,
        int(meta["holdout_start"]),
        meta["config"].get("assumed_spread_rates"),
    )
    series = _slice(loaded, 0, int(np.searchsorted(loaded.ts_ms, split_ms)))
    venue = trading_venue(source, symbol)
    if venue not in config.fee_rates:
        raise ValueError(f"手数料の設定がありません: {venue}")
    costs = Costs(
        rate_of(config.fee_rates, config.fx_conversion_rates, venue), config.slippage_spreads
    )
    run = RunSettings(
        int(meta["horizon_min"]),
        float(meta["config"]["atr_multiple"]),
        costs,
        StrategySettings(step_min=int(meta["step_min"])),
    )
    names, forecasts, _ = generated_experts(
        series,
        strategies,
        run,
        base.rule,
        symbol=symbol,
        source=source,
        ts_ms=data.ts_ms,
        scene=data.scene,
        stop_width=data.stop_width,
    )
    return replace(
        data,
        names=(*data.names, *names),
        groups=(*data.groups, *(GENERATED_GROUP,) * len(names)),
        forecasts=np.column_stack([data.forecasts, forecasts]),
    )


# {
#   "責務": {"indicator_rows": "選ぶ期間の検証の行の、指標の予想役の期待値と場面と結果を作る"},
#   "処理": [
#     "版の情報の条件で、最終確認の境目より前の足と他の銘柄の足を読む",
#     "版の群(macroは版の系列の日足)で特徴と正解を作り、版の特徴の名前と合うか調べる",
#     "学習と同じ分割で、分割ごとに学習の行だけで指標の対応を作り、検証の行を予想する",
#     "選ぶ期間の終わり以後に始まる分割は使わない",
#     "場面は、特徴の値動きと流れの強さから、予測の時刻までの値だけで作る"
#   ],
#   "引数": {
#     "store": "価格の保存先", "meta": "版の情報", "settings": "合算の設定",
#     "start_ms": "選ぶ期間の開始", "split_ms": "選ぶ期間の終わり",
#     "rule": "版の取引日と全決済の規則。既定はFXと暗号資産",
#     "macro_store": "外部市場の日足の保存先。Noneは価格の保存先。群macroの版に使う"
#   },
#   "戻り値": {"rows": "検証の行の指標の予想役の値"},
#   "エラー": {"ValueError": "足か特徴がない、特徴の名前が版と違う、検証の分割がない"}
# }
def indicator_rows(
    store: Store,
    meta: dict,
    settings: BlendSettings,
    start_ms: int,
    split_ms: int,
    rule: SessionRule = FX_CRYPTO_RULE,
    macro_store: Store | None = None,
) -> IndicatorRows:
    source, symbol = meta["source"], meta["symbol"]
    horizon_min, step_min = int(meta["horizon_min"]), int(meta["step_min"])
    holdout_ms = int(meta["holdout_start"])
    saved = meta["config"]
    rates = saved.get("assumed_spread_rates")
    series = _load_before(store, source, symbol, holdout_ms, rates)
    if not len(series.ts_ms):
        raise ValueError(f"学習の取得元に足がありません: {source} {symbol}")
    others = {}
    for name in sorted(meta.get("others") or ()):
        loaded = _load_before(store, source, name, holdout_ms, rates)
        if len(loaded.ts_ms):
            others[name] = Series(loaded.ts_ms, *(loaded.close,) * 5)
    # 版の群と外部市場の系列で作る。版の特徴の列と行をそろえるため
    macro = version_macro(meta, macro_store if macro_store is not None else store, 0, holdout_ms)
    features = build_features(
        series,
        step_min=step_min,
        others=others,
        groups=meta.get("feature_groups", []),
        rule=rule,
        macro=macro,
    )
    features = subset(features, rule.prediction_window(features.ts_ms, horizon_min))
    if list(features.names) != list(meta["features"]):
        raise ValueError("特徴の名前が版と違います。版を作った時と同じ足が必要です")
    labels = make_labels(series, features.index, horizon_min, rule)
    multiple = float(saved["atr_multiple"])
    atr = stop_widths(series, rule.stop_basis_min(horizon_min), multiple)[features.index] / multiple
    inputs = expert_inputs(features)
    # ATRを1とした変化。ATRか正解がない行はnan
    with np.errstate(invalid="ignore", divide="ignore"):
        target = np.where(atr > 0, labels.change / atr, np.nan)
    embargo_min = horizon_min + int(saved["delay_min"]) + 1
    valid = np.flatnonzero(labels.valid)
    valid_ts = features.ts_ms[valid]
    folds = walk_forward(
        valid_ts,
        train_days=int(saved["train_days"]),
        calibrate_days=int(saved["calibrate_days"]),
        test_days=int(saved["test_days"]),
        embargo_min=embargo_min,
        holdout_start_ms=holdout_ms,
    )
    test_ms = int(saved["test_days"]) * _DAY_MS
    parts_rows, parts_forecasts = [], []
    for fold in folds:
        # 学習の検証の行の選び方と同じ。正解の有無では選ばない
        end = _period_end(int(valid_ts[fold.test[0]]), holdout_ms, test_ms)
        bounds = (end - test_ms, min(end, holdout_ms - embargo_min * MINUTE_MS))
        if bounds[0] >= split_ms:
            continue
        test_rows = np.arange(*np.searchsorted(features.ts_ms, bounds))
        maps = fit_indicator_experts(inputs, valid[fold.train], target)
        parts_rows.append(test_rows)
        parts_forecasts.append(forecast_indicators(maps, inputs, test_rows, atr))
    if not parts_rows:
        raise ValueError("選ぶ期間に使える検証の分割がありません")
    rows = np.concatenate(parts_rows)
    # 時刻は昇順で、分割は重ならない
    ts_ms = features.ts_ms[rows]
    atr_rate = features.matrix[:, features.names.index("atr_rate")].astype(np.float64)
    adx = features.matrix[:, features.names.index("adx")]
    high = atr_rate > trailing_mean(features.ts_ms, atr_rate, settings.vol_window_days * _DAY_MS)
    scene = scene_codes(features.ts_ms, high, adx >= settings.adx_min)
    ends = rule.label_end_ms(features.ts_ms, horizon_min)
    known = np.where(labels.valid, ends, NEVER_KNOWN_MS)
    return IndicatorRows(
        ts_ms=ts_ms,
        forecasts=np.vstack(parts_forecasts),
        scene=scene[rows],
        outcome=labels.change[rows],
        known_ms=known[rows],
    )


# {
#   "責務": {"_load_before": "最終確認の境目より前に始まる足を、学習と同じ読み方で読む"},
#   "処理": [
#     "仮定のスプレッドが必要な足は、学習と同じ表で読む",
#     "それ以外は、買値と売値の足を優先して中値にする"
#   ],
#   "引数": {
#     "store": "価格の保存先", "source": "学習の取得元", "symbol": "銘柄",
#     "holdout_ms": "最終確認の境目"
#   },
#   "戻り値": {"series": "境目より前の中値の足。足がなければ長さ0"}
# }
def _load_before(
    store: Store,
    source: str,
    symbol: str,
    holdout_ms: int,
    spread_rates: Mapping[str, float] | None = None,
) -> Series:
    assumed = _assumed_price_type(store, source, symbol, holdout_ms)
    if assumed is None:
        loaded = load_series(store, source, symbol, 0, holdout_ms)
    else:
        marker = {"spread_table_includes_holdout": False}
        loaded = _load_assumed(
            store, marker, source, symbol, assumed, holdout_ms, holdout_ms, spread_rates
        )
    return _slice(loaded, 0, int(np.searchsorted(loaded.ts_ms, holdout_ms)))


# {
#   "責務": {"_simulate": "期待値の列を合図にして、選ぶ期間で口座の模擬の成績を求める"},
#   "処理": [
#     "期待値が費用を超える向きに建て、期待値がない行は建てない",
#     "版の合図と同じ形にして、成行、利益確定なしで口座を模擬する"
#   ],
#   "引数": {
#     "base": "価格の入力と費用の条件を持つ版", "data": "行ごとの値", "ev": "行ごとの期待値",
#     "name": "方式か予想役の名前", "prices": "価格の対応表", "start_ms": "開始",
#     "split_ms": "終わり", "config": "設定"
#   },
#   "戻り値": {"row": "summaryと、建てる合図の数"}
# }
def _simulate(
    base: Candidate,
    data: BlendData,
    ev: np.ndarray,
    name: str,
    prices: Mapping[str, Series],
    start_ms: int,
    split_ms: int,
    config: PredictConfig,
) -> dict[str, Any]:
    # 費用を超える期待値の向きだけを使う。変化の直接予測と同じ判定
    direction = decide("change", 0.5, 0.0, ev, data.cost)
    signals = {
        "ts_ms": data.ts_ms,
        "direction": direction,
        "ev": np.nan_to_num(np.asarray(ev, dtype=np.float64)),
        "cost": data.cost,
        "stop_width": data.stop_width,
        "atr": data.atr,
        "hour": data.hour,
        "vote": data.vote,
    }
    candidate = replace(base, version=f"{base.version}:{name}", method=name, signals=signals)
    options = Options("market", 0.0, (), config.portfolio.trade_risk_share)
    result = simulate_account([Chosen(candidate, options)], prices, start_ms, split_ms, config)
    return {"summary": summary(result, config), "signals": int(np.count_nonzero(direction))}


# {
#   "責務": {"_mean_weights": "予想役ごとの、重みがある行での平均の重みを返す"},
#   "処理": ["重みの合計が正の行だけで平均する。1行もなければ全部0"],
#   "引数": {"weights": "行×予想役の重み", "names": "予想役の名前"},
#   "戻り値": {"mean": "予想役の名前と平均の重みの対応"}
# }
def _mean_weights(weights: np.ndarray, names: Sequence[str]) -> dict[str, float]:
    active = weights.sum(axis=1) > 0
    mean = weights[active].mean(axis=0) if active.any() else np.zeros(weights.shape[1])
    return {name: float(value) for name, value in zip(names, mean, strict=True)}
