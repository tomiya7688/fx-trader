"""版を固定した歩進検証の日次の列(費用の後の円)を作ります。

版の設計で区間ごとに学び直し、常駐の建玉の条件と数量の決め方(runtime/entry.py)を当て、
過去の足で約定と決済を模擬します。保存先には書きません(試行の記録も最終確認の境目も書きません)。
設計: docs/features/symbol-promotion.md
"""

import csv
import math
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from fx_trader.config import Config
from fx_trader.equities import build_exchanges
from fx_trader.models import MINUTE_MS, Quote
from fx_trader.modes.config import ModesConfig
from fx_trader.modes.criteria import HOLDOUT_FIRST_DAY, date_of_day
from fx_trader.modes.market_days import market_open_days
from fx_trader.modes.promotion_ledger import ledger_version_of
from fx_trader.modes.rules import day_of
from fx_trader.predict import evaluate
from fx_trader.predict.backtest import Costs, EdgeWeight, simulate
from fx_trader.predict.config import PredictConfig, predict_config_defaults, rate_of
from fx_trader.predict.decision import decide, entry_cost, entry_weight, method_expected_value
from fx_trader.predict.features import build_features, subset
from fx_trader.predict.models import combine, range_confidence
from fx_trader.predict.registry import version_macro
from fx_trader.predict.sequence import SEQUENCE_METHOD, build_bars, inputs_for
from fx_trader.predict.series import Series, floor_spread, load_series, venue_spread_table
from fx_trader.predict.sessions import (
    hold_minutes,
    is_day_horizon,
    rule_of,
    stop_basis_min,
    venue_market,
)
from fx_trader.predict.splits import walk_forward
from fx_trader.runtime.entry import Candidate, EntryContext, plan_entries
from fx_trader.runtime.types import Providers, RuntimeConfig, Target
from fx_trader.storage import Store
from fx_trader.trading.records import Balance
from fx_trader.trading.risk import RiskConfig
from fx_trader.trading.virtual import jpy_only

_HOUR_MS = 3_600_000
_DAY_MS = 24 * _HOUR_MS
# 取引日の番号から、その日の始め(日本時間7時)への差
_DAY_SHIFT_MS = 2 * _HOUR_MS
# 常駐の spread_limit_from_quotes と同じ値
_LOOKBACK_DAYS = 14
_MIN_SAMPLES = 100
_PERCENTILE = 90.0


# {
#   "責務": {"SeriesTrade": "列に計上した1取引を保持する"},
#   "フィールド": {
#     "day": "計上する取引日", "entry_ms": "建てた時刻", "exit_ms": "決済の時刻",
#     "side": "買いが1、売りが-1", "units": "数量", "entry_price": "建値",
#     "exit_price": "決済の価格", "yen": "両方の手数料を引いた円", "reason": "決済の理由"
#   }
# }
@dataclass(frozen=True)
class SeriesTrade:
    day: int
    entry_ms: int
    exit_ms: int
    side: int
    units: float
    entry_price: float
    exit_price: float
    yen: float
    reason: str


# {
#   "責務": {"SeriesResult": "日次の列の作成の結果を保持する"},
#   "フィールド": {
#     "version": "台帳の版ID", "rows": "(取引日の番号, 円)の一覧。日の順",
#     "trades": "列に計上した取引", "reasons": "建てる合図の判定の理由ごとの件数",
#     "folds": "歩進の区間の数", "folds_without_venue_cost": "取引先の費用の表がない区間の数",
#     "cutoff_ms": "使った足の終わり"
#   }
# }
@dataclass(frozen=True)
class SeriesResult:
    version: str
    rows: list[tuple[int, float]]
    trades: list[SeriesTrade]
    reasons: Counter
    folds: int
    folds_without_venue_cost: int
    cutoff_ms: int


# {
#   "責務": {"day_start_ms": "取引日の始め(日本時間7時)の時刻を返す"},
#   "処理": ["日の番号を時刻にし、時差の分を引く"],
#   "引数": {"day": "取引日の番号"},
#   "戻り値": {"ts_ms": "UTCのエポックミリ秒"}
# }
def day_start_ms(day: int) -> int:
    return day * _DAY_MS - _DAY_SHIFT_MS


# {
#   "責務": {"cutoff_ms": "使ってよい足の終わりを返す"},
#   "処理": ["版の最終確認の境目、2026-08-29の始め、今日の始めのうち、最も早い時刻にする"],
#   "引数": {"meta": "版の情報", "today": "今日の取引日の番号"},
#   "戻り値": {"ts_ms": "この時刻より前に終わる足だけを使う"}
# }
def cutoff_ms(meta: Mapping, today: int) -> int:
    return min(int(meta["holdout_start"]), day_start_ms(min(today, HOLDOUT_FIRST_DAY)))


# {
#   "責務": {"write_csv": "列を、台帳の series が読む CSV に書く"},
#   "処理": ["見出し date,yen と、日付と円の行を書く。既にあるファイルは上書きしない"],
#   "引数": {"path": "書き先", "rows": "(取引日の番号, 円)の一覧"},
#   "戻り値": [],
#   "エラー": {"FileExistsError": "ファイルがある"}
# }
def write_csv(path: Path, rows: Sequence[tuple[int, float]]) -> None:
    with Path(path).open("x", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["date", "yen"])
        writer.writerows((date_of_day(day), repr(float(yen))) for day, yen in rows)


# {
#   "責務": {"_load": "学習と同じ足を、終わりの時刻より前だけ読む"},
#   "処理": ["仮定のスプレッドが要る足は断る", "足を読み、必要な足がなければ失敗にする"],
#   "引数": {
#     "store": "保存先", "source": "取得元", "symbol": "銘柄", "end_ms": "終わり",
#     "required": "足がない時に失敗にするか"
#   },
#   "戻り値": {"series": "1分足"},
#   "エラー": {"ValueError": "仮定のスプレッドが要る、または足がない"}
# }
def _load(store: Store, source: str, symbol: str, end_ms: int, required: bool = True) -> Series:
    if evaluate._assumed_price_type(store, source, symbol, end_ms) is not None:
        raise ValueError(f"仮定のスプレッドが要る取得元には対応していません: {source} {symbol}")
    series = load_series(store, source, symbol, 0, end_ms)
    if required and not len(series.ts_ms):
        raise ValueError(f"足がありません: {source} {symbol}")
    return series


# {
#   "責務": {"_spread_limit": "足のスプレッドから、常駐のスプレッドの上限に代わる値を求める"},
#   "処理": [
#     "過去14日の同じ時の足のスプレッドを集め、100本に満たなければNone",
#     "90%の値の次に大きい数を返す(常駐の判定は上限より小さい時だけ建てるため)"
#   ],
#   "引数": {"ts": "足の始まりの時刻の配列", "spread": "足のスプレッド", "now_ms": "判断の時刻"},
#   "戻り値": {"limit": "上限。足りなければNone"}
# }
def _spread_limit(ts: np.ndarray, spread: np.ndarray, now_ms: int) -> float | None:
    hour = now_ms - now_ms % _HOUR_MS
    parts = []
    for days in range(1, _LOOKBACK_DAYS + 1):
        start = hour - days * _DAY_MS
        low, high = np.searchsorted(ts, (start, start + _HOUR_MS))
        parts.append(spread[low:high])
    samples = np.concatenate(parts)
    if len(samples) < _MIN_SAMPLES:
        return None
    return math.nextafter(float(np.percentile(samples, _PERCENTILE)), math.inf)


# 項目が足された時より前の版は、その時に固定されていた値で学んでいる。
# 読込の既定(predict_config_defaults)と違う項目だけをここに書く。
# spread_percentile は当時の百分位が90で固定、calibration は等張回帰(isotonic)が固定だった
_BEFORE_ADDED = {"spread_percentile": 90, "calibration": "isotonic"}


# {
#   "責務": {"_saved_config": "版の保存設定に、後から足した項目の値を補って返す"},
#   "処理": [
#     "読込の既定と、項目が足される前の値(_BEFORE_ADDED)を合わせ、保存に無い項目だけに入れる",
#     "meta の保存設定は書き換えず、コピーに補う"
#   ],
#   "引数": {"meta": "版の情報。config に保存設定を持つ"},
#   "戻り値": {"saved": "項目名から値への辞書。保存済みの値は変えない"}
# }
def _saved_config(meta: Mapping) -> dict:
    saved = dict(meta["config"])
    for key, value in {**predict_config_defaults(), **_BEFORE_ADDED}.items():
        saved.setdefault(key, value)
    return saved


# {
#   "責務": {"build_series": "版の設計と常駐の建玉の規則を過去に当てて、日次の円の列を作る"},
#   "処理": [
#     "終わりの時刻より前の足だけで、学習と同じ特徴と正解を作る",
#     "区間ごとに、その区間より前のデータだけで学び直し、取引先の費用の表もその前だけで作る",
#     "予想の時刻の順に1件ずつ、常駐の条件と数量(plan_entries)を当て、建てた取引を模擬する",
#     "決済の取引日に円を計上し、市場が開いた取引のない日は0円にする"
#   ],
#   "引数": {
#     "store": "価格の保存先(読むだけ)", "meta": "版の情報", "predict_config": "今の予測の設定",
#     "risk": "口座のリスクの設定。budget_yen が元手", "fx_holidays": "FXの休日(MM-DD)",
#     "today": "今日の取引日の番号", "data_config": "データの設定。群macroと取引所で使う",
#     "macro_store": "外部市場の日足の保存先。Noneは価格の保存先", "progress": "進み具合の表示"
#   },
#   "戻り値": {"result": "版ID、列、取引、判定の理由の件数"},
#   "エラー": {"ValueError": "対応していない版、特徴が版と違う、区間が作れない・飛ぶ"}
# }
def build_series(
    store: Store,
    meta: Mapping,
    *,
    predict_config: PredictConfig,
    risk: RiskConfig,
    fx_holidays: Sequence[str],
    today: int,
    data_config: Config | None = None,
    macro_store: Store | None = None,
    progress: Callable[[str], None] = lambda message: None,
) -> SeriesResult:
    version = ledger_version_of(meta)
    saved = _saved_config(meta)
    config = SimpleNamespace(**saved)
    method, decision = meta["method"], meta["decision"]
    horizon_min, step_min = int(meta["horizon_min"]), int(meta["step_min"])
    source, symbol = meta["source"], meta["symbol"]
    venue, venue_symbol = meta["input"]["source"], meta["input"]["symbol"]
    exchanges = build_exchanges(data_config) if data_config is not None else {}
    rule = rule_of(venue, venue_symbol, exchanges, saved.get("sessions"))
    if rule.exchange is not None or is_day_horizon(horizon_min):
        raise ValueError(f"株式と1日後の時間幅の版には対応していません: {venue} {horizon_min}分")
    if jpy_only(venue_symbol, 0) is None:
        raise ValueError(f"常駐は円建て以外の銘柄を建てないので対応していません: {venue_symbol}")
    if venue not in predict_config.fee_rates:
        raise ValueError(f"手数料の設定がありません: {venue}")
    market = venue_market(venue)
    cutoff = cutoff_ms(meta, today)
    # 終わりの時刻までに終わる足だけを読む
    data_end = cutoff - MINUTE_MS + 1
    embargo_min = hold_minutes(horizon_min) + saved["delay_min"] + 1

    progress(f"読み込み: {source} {symbol}")
    series = _load(store, source, symbol, data_end)
    others: dict[str, Series] = {}
    for name in meta["others"]:
        close = _load(store, source, name, data_end)
        others[name] = Series(close.ts_ms, *(close.close,) * 5)
    peer_series: dict[str, Series] = {}
    # 学習と同じく、他の銘柄を特徴にしない版で設定に組があれば、まとめて学ぶ
    if not meta["others"] and saved["pool_symbols"] and method != SEQUENCE_METHOD:
        for name in sorted(evaluate.other_symbols(saved["groups"], symbol)):
            peer = _load(store, source, name, data_end, required=False)
            if len(peer.ts_ms):
                peer_series[name] = peer
    ids = {name: number for number, name in enumerate(sorted([symbol, *peer_series]))}
    macro = version_macro(
        dict(meta), macro_store if macro_store is not None else store, 0, data_end
    )

    features = build_features(
        series,
        step_min=step_min,
        others=others,
        groups=meta["feature_groups"],
        rule=rule,
        macro=macro,
    )
    features = subset(features, rule.prediction_window(features.ts_ms, horizon_min, market))
    if list(features.names) != list(meta["features"]):
        raise ValueError("作った特徴が版の特徴と違います。版を作った時と実装か設定が違います")
    bars = build_bars(series, others) if method == SEQUENCE_METHOD else None
    labels = evaluate._labels(
        series,
        features.index,
        horizon_min,
        rule,
        market,
        saved["atr_multiple"],
        saved["label_barrier"],
    )
    pool = evaluate._peers(peer_series, config, step_min, horizon_min, rule, market, macro, ids)
    valid = np.flatnonzero(labels.valid)
    valid_ts = features.ts_ms[valid]
    folds = walk_forward(
        valid_ts,
        train_days=saved["train_days"],
        calibrate_days=saved["calibrate_days"],
        test_days=saved["test_days"],
        embargo_min=embargo_min,
        holdout_start_ms=cutoff,
    )
    if not folds:
        raise ValueError("検証に使える区間がありません")

    # 版の費用(予想の判定)と、今の費用(常駐の判定と数量)
    edge_weight = EdgeWeight(**saved.get("edge_weight", {}))
    version_costs = Costs(
        rate_of(saved["fee_rates"], saved.get("fx_conversion_rates"), venue),
        saved["slippage_spreads"],
        saved.get("edge_margin", 1.0),
        edge_weight,
    )
    current_fee = predict_config.fee_rates[venue]
    # 約定と手数料は、版と今の高い方にする
    paid = Costs(
        max(version_costs.fee_rate, current_fee),
        max(version_costs.slippage_spreads, predict_config.slippage_spreads),
    )

    test_ms = saved["test_days"] * _DAY_MS
    spread = series.spread.copy()
    predictions: list[tuple[int, object]] = []
    without_cost = 0
    for number, fold in enumerate(folds, 1):
        progress(f"区間 {number}/{len(folds)}")
        end = evaluate._period_end(int(valid_ts[fold.test[0]]), cutoff, test_ms)
        test_start = end - test_ms
        bounds = (test_start, min(end, cutoff - embargo_min * MINUTE_MS))
        rows = np.arange(*np.searchsorted(features.ts_ms, bounds))
        # 取引先の費用の表は、区間の始めより前の価格だけで作り、以降の足に当てる
        table = {}
        if venue != source:
            table = venue_spread_table(
                store, venue, venue_symbol, test_start, saved["spread_percentile"]
            )
            without_cost += not table
        first = int(np.searchsorted(series.ts_ms, test_start))
        spread[first:] = floor_spread(
            evaluate._slice(series, first, len(series.ts_ms)), table
        ).spread
        # 飛ばした区間があると列に穴が開くので、失敗はそのまま伝える
        bundle = evaluate._fit(
            features,
            labels,
            [method],
            valid[fold.train],
            valid[fold.calibrate],
            bars,
            None,
            profile=saved["model_profile"],
            calibration=saved["calibration"],
            floor_spreads=saved["direction_floor_spreads"],
            pool=pool,
            symbol_id=ids[symbol],
        )[method]
        if not len(rows):
            continue
        x = features.matrix[rows]
        kind = bundle.direction.kind
        device = bundle.direction.model.device if kind == SEQUENCE_METHOD else "cpu"
        inputs = inputs_for(kind, x, features.index[rows], bars, device)
        prob_up = bundle.direction.probability_up(inputs)
        low, mid, high = bundle.range.predict(x)
        confidence = range_confidence(mid, bundle.change_calibrate, bundle.median_calibrate)
        made = combine(
            features.ts_ms[rows], prob_up, low, mid, high, confidence, saved["threshold"]
        )
        size, change = bundle.move.predict(inputs)
        positions = features.index[rows]
        cost = entry_cost(series.close[positions], spread[positions], version_costs)
        floor = cost * version_costs.edge_margin
        entry = decide(decision, prob_up, size, change, floor)
        weight = entry_weight(
            method_expected_value(decision, prob_up, size, change), floor, edge_weight
        )
        for index, position in enumerate(positions.tolist()):
            prediction = replace(
                made[index],
                decision=decision,
                cost=float(cost[index]),
                entry=int(entry[index]),
                weight=float(weight[index]),
            )
            predictions.append((position, prediction))

    traded = replace(series, spread=spread)
    atr = evaluate.stop_widths(series, stop_basis_min(horizon_min), 1.0)
    # 損切りの幅は常駐と同じ(口座の倍率とATR)
    widths = risk.atr_multiple * atr
    runtime = RuntimeConfig(risk, ModesConfig(), predict_config, tuple(fx_holidays))
    target = Target(venue_symbol, venue, version, horizon_min, step_min)

    cash = risk.budget_yen
    free_ms = 0
    booked: dict[int, float] = {}
    trades: list[SeriesTrade] = []
    reasons: Counter = Counter()
    for position, prediction in predictions:
        now_ms = int(prediction.ts_ms)
        # 建玉がある間の合図は、常駐と同じく建てない
        if prediction.entry == 0 or int(series.ts_ms[position]) + MINUTE_MS < free_ms:
            continue
        half = float(spread[position]) / 2
        mid_price = float(series.close[position])
        quote = Quote(
            venue,
            venue_symbol,
            now_ms,
            Decimal(repr(mid_price - half)),
            Decimal(repr(mid_price + half)),
        )
        width = float(atr[position])
        providers = Providers(
            fetch_quotes=None,
            predict=None,
            spread_limit=lambda target, ts: _spread_limit(traded.ts_ms, traded.spread, ts),
            atr=lambda target, ts, value=width: value if value > 0 else None,
            rate=jpy_only,
        )
        today_day = day_of(now_ms)
        context = EntryContext(
            ts_ms=now_ms,
            balance=Balance(cash, cash, 0.0, cash, now_ms),
            realized_today=booked.get(today_day, 0.0),
            positions=(),
            stop_of={},
            open_symbols=frozenset(),
            others={},
            stopped=False,
        )
        plan = plan_entries(
            [Candidate(target, prediction, None, quote)], context, runtime, providers
        )[0]
        reasons[plan.reason] += 1
        if plan.request is None:
            continue
        side, units = plan.request.side, plan.request.units
        found = simulate(
            traded,
            [(position, side)],
            horizon_min=horizon_min,
            stop=widths,
            costs=paid,
            rule=rule,
            market=market,
        )
        if not found:
            continue
        trade = found[0]
        fees = paid.fee_rate * (trade.entry_price + trade.exit_price) * units
        yen = side * (trade.exit_price - trade.entry_price) * units - fees
        # 終わりの時刻ちょうどの決済は、最後の取引日に入れる
        day = min(day_of(trade.exit_ms), day_of(cutoff - 1))
        booked[day] = booked.get(day, 0.0) + yen
        cash += yen
        free_ms = trade.exit_ms
        trades.append(
            SeriesTrade(
                day,
                trade.entry_ms,
                trade.exit_ms,
                side,
                units,
                trade.entry_price,
                trade.exit_price,
                yen,
                trade.reason,
            )
        )
    if not predictions:
        raise ValueError("検証の区間に予想の時刻がありません")
    open_days = market_open_days({venue_symbol: venue}, fx_holidays)(
        venue_symbol, day_of(int(predictions[0][1].ts_ms)), day_of(int(predictions[-1][1].ts_ms))
    )
    days = sorted(set(open_days) | set(booked))
    return SeriesResult(
        version,
        [(day, booked.get(day, 0.0)) for day in days],
        trades,
        reasons,
        len(folds),
        without_cost,
        cutoff,
    )
