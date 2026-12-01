# {
#   "責務": {
#     "frozen_check":
#       "固定した版を、決めた日以降に記録した価格だけで確かめ、250件の取引で1回だけ判定する"
#   },
#   "補足": [
#     "決まりは docs/features/holding-horizons.md の「固定した版の確かめ方」です",
#     "価格は、開始の時刻以降に予測する行だけを使います",
#     "特徴の計算に要る過去の足は、予測の入力としてだけ読みます",
#     "費用は、版に保存した設定(手数料、すべり)と、記録した気配のスプレッドを使います",
#     "今の設定を変えても結果が変わらないようにするためです",
#     "判定は、建てた時刻の早い順の最初の250件だけで決めます",
#     "後から取引が増えても判定は変わりません",
#     "日のt値は、市場が開いた日(取引がない日は損益0)の日ごとの損益に、",
#     "diagnose_stages.t_value を使います(平均を、標準偏差/√日数で割る)",
#     "特徴の版が違う場合は、固定したコミットのコードで実行します",
#     "最終確認の期間の記録や試行の記録は書きません(読むだけです)"
#   ]
# }
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np

from fx_trader.equities import YAHOO_SOURCE, trading_venue
from fx_trader.market_hours import Exchange
from fx_trader.models import MINUTE_MS, to_ms
from fx_trader.predict.backtest import Costs, EdgeWeight, Trade, simulate
from fx_trader.predict.config import rate_of
from fx_trader.predict.decision import decide, entry_cost, entry_weight, method_expected_value
from fx_trader.predict.diagnose_stages import t_value
from fx_trader.predict.evaluate import _predict, instrument_carry, stop_widths
from fx_trader.predict.features import FEATURE_VERSION, HISTORY_MS, build_features, subset
from fx_trader.predict.macro import LEAD_MS
from fx_trader.predict.metrics import daily_performance
from fx_trader.predict.registry import load_meta, load_model, version_macro
from fx_trader.predict.sequence import AUTO_DEVICE, SEQUENCE_METHOD, build_bars, resolve_device
from fx_trader.predict.series import load_series, spread_from_table
from fx_trader.predict.sessions import SessionRule, rule_of, venue_market
from fx_trader.storage import Store

# 固定した版(2026-12-01に決めた版)
FROZEN_VERSION = "USD_JPY_1440m_20261130T172930371Z_17"
# 確かめに使う価格の開始。2026-12-02 00:00 日本時間
FROZEN_START_MS = to_ms(datetime(2026, 12, 1, 15, 0, tzinfo=UTC))
# 判定する取引の件数。この件数がたまった時に1回だけ判定する
JUDGE_TRADES = 250
# 通過に必要な、日のt値の下限
PASS_T = 2.0
# 途中の値に付ける表示
STATUS_INTERIM = "途中（判定に使わない）"
STATUS_PASS = "判定: 通過"
STATUS_FAIL = "判定: 不通過"
# 市場が開いた日とみなす、予測の行の分の合計(evaluateと同じ)
_OPEN_DAY_MIN = 360
# 1(割合)を基準点(bp)にする倍率
_BP = 10_000.0


# {
#   "責務": {"FrozenCheckError": "固定した版の確かめを始められない時の、理由つきのエラー"},
#   "フィールド": {}
# }
class FrozenCheckError(ValueError):
    pass


# {
#   "責務": {"check_feature_version": "版の特徴の版番号が、今のコードと同じか確かめる"},
#   "処理": ["保存した特徴の版番号と、今のコードの版番号を比べる"],
#   "引数": {"meta": "版の情報", "version": "エラーに表示する版の名前"},
#   "戻り値": [],
#   "エラー": {"FrozenCheckError": "版番号が違う。固定したコミットのコードで実行する案内を含む"}
# }
def check_feature_version(meta: Mapping[str, Any], version: str) -> None:
    saved = meta.get("feature_version")
    if saved != FEATURE_VERSION:
        raise FrozenCheckError(
            f"特徴の計算方法の版番号が違うため、今のコードでは確かめられません: {version}"
            f"(版は{saved}、今のコードは{FEATURE_VERSION})。"
            "固定したコミットのコードに切り替えて実行してください"
        )


# {
#   "責務": {"first_trades": "取引を建てた時刻の早い順に並べ、最初の指定の件数だけ返す"},
#   "処理": ["建てた時刻、決済の時刻の順に並べて先頭を取る"],
#   "引数": {"trades": "取引の一覧", "limit": "件数の上限"},
#   "戻り値": {"first": "並べ替えた先頭の取引"}
# }
def first_trades(trades: Iterable[Trade], limit: int) -> list[Trade]:
    ordered = sorted(trades, key=lambda trade: (trade.entry_ms, trade.exit_ms))
    return ordered[:limit]


# {
#   "責務": {"summarize_frozen": "取引から、固定した版の確かめの成績と状態をまとめる"},
#   "処理": [
#     "建てた時刻の早い順に並べ、judge_trades件以上なら先頭のjudge_trades件だけを成績に使う",
#     "市場が開いた日のうち、使う取引の最後の決済の日までと、取引を入れた日で日ごとの損益を求める",
#     "日のt値は、取引がない日を損益0として数えた日ごとの損益のt値にする",
#     "件数が足りなければ途中の表示、足りれば合計がプラスで日のt値がpass_t以上かで判定する"
#   ],
#   "引数": {
#     "trades": "終えた取引", "day_of": "UTCのエポックミリ秒から取引日の整数を返す関数",
#     "open_days": "市場が開いた取引日", "judge_trades": "判定する件数",
#     "pass_t": "通過に必要な日のt値"
#   },
#   "戻り値": {
#     "summary": [
#       "status、passed(途中はNone)、judged、trades(成績に使った件数)、all_trades、",
#       "total_bp、mean_trade_bp、days、daily_mean_bp、daily_t、win_day_ratio、",
#       "max_drawdown_bp、worst_day_bp、first_entry_ms、last_exit_ms"
#     ]
#   },
#   "補足": [
#     "損益はすべて費用を引いた後の値で、建値に対するbpです",
#     "判定の後は、取引が増えても先頭のjudge_trades件の成績のままです",
#     "日のt値が求められない(2日未満か、ばらつきが0)場合は、通過にしません"
#   ]
# }
def summarize_frozen(
    trades: Sequence[Trade],
    day_of: Callable[[int], int],
    open_days: Iterable[int],
    *,
    judge_trades: int = JUDGE_TRADES,
    pass_t: float = PASS_T,
) -> dict[str, Any]:
    ordered = first_trades(trades, len(trades))
    judged = len(ordered) >= judge_trades
    used = ordered[:judge_trades] if judged else ordered
    summary: dict[str, Any] = {
        "judged": judged,
        "trades": len(used),
        "all_trades": len(ordered),
        "judge_trades": judge_trades,
        "pass_t": pass_t,
    }
    if not used:
        return summary | {
            "status": STATUS_INTERIM,
            "passed": None,
            "total_bp": 0.0,
            "mean_trade_bp": None,
            "days": 0,
            "daily_mean_bp": None,
            "daily_t": None,
            "win_day_ratio": None,
            "max_drawdown_bp": 0.0,
            "worst_day_bp": None,
            "first_entry_ms": None,
            "last_exit_ms": None,
        }
    # 判定に使う取引の最後の決済の日までに、日を区切る
    last_day = max(day_of(trade.exit_ms) for trade in used)
    days = {int(day) for day in open_days if day <= last_day}
    performance = daily_performance(used, day_of, days, interval=False)
    daily_bp = [value * _BP for _, value in performance["daily"]]
    total = performance["total"]
    t = t_value(daily_bp)
    passed = None
    status = STATUS_INTERIM
    if judged:
        passed = bool(total > 0 and t is not None and t >= pass_t)
        status = STATUS_PASS if passed else STATUS_FAIL
    return summary | {
        "status": status,
        "passed": passed,
        "total_bp": total * _BP,
        "mean_trade_bp": total * _BP / len(used),
        "days": performance["days"],
        "daily_mean_bp": None if performance["mean"] is None else performance["mean"] * _BP,
        "daily_t": t,
        "win_day_ratio": performance["win_day_ratio"],
        "max_drawdown_bp": performance["max_drawdown"] * _BP,
        "worst_day_bp": None if performance["worst"] is None else performance["worst"] * _BP,
        "first_entry_ms": min(trade.entry_ms for trade in used),
        "last_exit_ms": max(trade.exit_ms for trade in used),
    }


# {
#   "責務": {"open_days_of": "予測の行の時刻から、市場が開いた取引日を求める"},
#   "処理": ["取引日ごとに行の数を数え、行の分の合計が下限以上の日を残す"],
#   "引数": {
#     "ts_ms": "予測の時刻", "step_min": "予測の間隔(分)", "day_of": "取引日を返す関数",
#     "minimum": "市場が開いた日とみなす分の下限"
#   },
#   "戻り値": {"days": "取引日の集合"}
# }
def open_days_of(
    ts_ms: np.ndarray, step_min: int, day_of: Callable[[int], int], minimum: int = _OPEN_DAY_MIN
) -> set[int]:
    rows = Counter(day_of(ts) for ts in ts_ms.tolist())
    return {day for day, count in rows.items() if count * step_min >= minimum}


# {
#   "責務": {
#     "run_frozen_check":
#       "固定した版で、開始の時刻以降の価格の取引を作り、成績と状態を返す"
#   },
#   "処理": [
#     "版の情報を読み、特徴の版番号が今のコードと違えば止める",
#     "開始より前の足は特徴の入力にだけ使い、開始以降の予測の行だけで合図を作る",
#     "版に保存した費用で、建てる向きと重みを求め、模擬の売買にする",
#     "データの終わりまでに決済しなかった取引は数えない(open_trades)",
#     "成績と状態をsummarize_frozenでまとめる"
#   ],
#   "引数": {
#     "store": "価格の保存先", "root": "模型の保存先", "version": "版の名前",
#     "start_ms": "確かめに使う価格の開始", "now_ms": "現在の時刻",
#     "min_start_ms": "開始の下限(固定した開始。テストだけが変える)",
#     "exchanges": "取引所の表。株式の版に必要", "macro_store": "外部市場の日足の保存先",
#     "judge_trades": "判定する取引の件数", "device": "tcnの予測に使う装置"
#   },
#   "戻り値": {"result": "summarize_frozenの結果に、版、期間、予測の行の数、未決済の数を足した表"},
#   "エラー": {
#     "FrozenCheckError": "開始が下限より前、特徴の版番号が違う、株式の版、記録した価格がない",
#     "FileNotFoundError": "版がない",
#     "ModelMismatch": "ライブラリの版などが今の環境と合わない"
#   },
#   "副作用": {"読み取り": "価格の保存先と模型のファイルを読む。何も書かない"}
# }
def run_frozen_check(
    store: Store,
    root: Path,
    version: str,
    start_ms: int,
    now_ms: int,
    *,
    min_start_ms: int = FROZEN_START_MS,
    exchanges: Mapping[str, Exchange] | None = None,
    macro_store: Store | None = None,
    judge_trades: int = JUDGE_TRADES,
    device: str = AUTO_DEVICE,
) -> dict[str, Any]:
    if start_ms < min_start_ms:
        raise FrozenCheckError("開始が、固定した開始より前です。それ以前の価格は使いません")
    check_feature_version(load_meta(root, version), version)
    bundle, meta = load_model(root, version)
    config, inputs = meta["config"], meta["input"]
    source, symbol = inputs["source"], inputs["symbol"]
    if source == YAHOO_SOURCE:
        raise FrozenCheckError("株式の版は、この確かめに対応していません")
    horizon_min, step_min = meta["horizon_min"], meta["step_min"]
    rule = rule_of(source, symbol, exchanges, config.get("sessions"))
    cost_venue = trading_venue(source, symbol)
    # 特徴に要る過去の足から、データの終わりまでを読む
    load_from, load_to = start_ms - HISTORY_MS, now_ms - MINUTE_MS + 1

    def load(name: str):
        table = inputs["spread_tables"].get(name)
        spread = spread_from_table(table, f"{source} {name}") if table else None
        return load_series(store, source, name, load_from, load_to, spread, prefer_quotes=True)

    series = load(symbol)
    others = {name: load(other) for name, other in inputs["others"].items()}
    macro = version_macro(
        meta, macro_store if macro_store is not None else store, load_from - LEAD_MS, load_to
    )
    features = build_features(
        series,
        step_min=step_min,
        others=others,
        groups=meta.get("feature_groups", []),
        rule=rule,
        macro=macro,
    )
    market = venue_market(source) if rule.exchange is None else None
    features = subset(features, rule.prediction_window(features.ts_ms, horizon_min, market))
    # 開始以降の予測の行だけを使う
    rows = np.flatnonzero(features.ts_ms >= start_ms)
    base = {
        "version": version,
        "feature_version": FEATURE_VERSION,
        "start_ms": start_ms,
        "now_ms": now_ms,
        "rows": int(len(rows)),
    }
    day_of = partial(_day_of, rule=rule)
    if not len(rows):
        return (
            base | {"open_trades": 0} | summarize_frozen([], day_of, [], judge_trades=judge_trades)
        )
    sequential = bundle.direction.kind == SEQUENCE_METHOD
    bars = build_bars(series, others) if sequential else None
    predicted = _predict(
        bundle,
        features,
        rows,
        config["threshold"],
        bars,
        resolve_device(device) if sequential else "cpu",
    )
    positions = features.index[rows]
    costs = Costs(
        rate_of(config["fee_rates"], config.get("fx_conversion_rates"), cost_venue),
        config["slippage_spreads"],
        config.get("edge_margin", 1.0),
        EdgeWeight(**config.get("edge_weight", {})),
    )
    price = series.close[positions]
    cost = entry_cost(price, series.spread[positions], costs)
    sides = decide(
        meta["decision"],
        predicted.prob_up,
        predicted.size,
        predicted.expected_change,
        cost * costs.edge_margin,
    )
    weight = None
    if costs.edge_weight.enabled:
        weight = np.ones(len(series.ts_ms), dtype=np.float64)
        weight[positions] = entry_weight(
            method_expected_value(
                meta["decision"], predicted.prob_up, predicted.size, predicted.expected_change
            ),
            cost * costs.edge_margin,
            costs.edge_weight,
        )
    stop = stop_widths(series, rule.stop_basis_min(horizon_min), config["atr_multiple"])
    stop = stop * rule.stop_scale(horizon_min)
    saved_carry = config.get("portfolio", {}).get("carry")
    trades = simulate(
        series,
        zip(positions[sides != 0].tolist(), sides[sides != 0].tolist(), strict=True),
        horizon_min=horizon_min,
        stop=stop,
        costs=costs,
        rule=rule,
        market=market,
        carry=instrument_carry(saved_carry, horizon_min, source, symbol),
        weight=weight,
    )
    # データの終わりで仮に閉じた取引は、まだ決済していないので数えない
    finished = [trade for trade in trades if trade.reason != "end"]
    days = open_days_of(features.ts_ms[rows], step_min, day_of, rule.open_day_min)
    # 進行中の取引日は、足がそろっていないので開いた日に数えない
    days = {day for day in days if day < day_of(now_ms)}
    summary = summarize_frozen(finished, day_of, days, judge_trades=judge_trades)
    return base | {"open_trades": len(trades) - len(finished)} | summary


# {
#   "責務": {"_day_of": "UTCのエポックミリ秒から、規則の取引日の整数を返す"},
#   "引数": {"ts_ms": "時刻", "rule": "取引日の規則"},
#   "戻り値": {"day": "取引日の番号"}
# }
def _day_of(ts_ms: int, rule: SessionRule) -> int:
    return int(rule.trading_day(ts_ms))
