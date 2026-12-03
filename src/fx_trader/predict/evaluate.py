# {
#   "責務": {"predict.evaluate": "時間の順の検証で版を学習し、残した期間で版を1回だけ確認する"},
#   "補足": [
#     "予測と模擬の売買だけを行います。注文は送りません",
#     "1回の学習で、指定した手法と全部の建てる判定の方式を同じ行で評価し、組ごとに版を作ります",
#     "版には、成績の計算に使った検証の期間の全部の行の合図も保存します",
#     "学習では、読み込んだ直後に最終確認の期間の足を切り離し、その後の計算に渡しません",
#     "最終確認は、成績を計算してから期間を使ったと記録し、その後で結果を記録して返します"
#   ]
# }
import math
import time
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, fields, replace
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np

from fx_trader.config import Config, quality_standard
from fx_trader.equities import (
    EQUITY_MIN_HORIZON_MIN,
    EQUITY_MIN_STEP_MIN,
    YAHOO_SOURCE,
    build_exchanges,
    exchange_name,
    trading_venue,
)
from fx_trader.macro import spec_to_dict
from fx_trader.market_hours import Exchange, is_open
from fx_trader.models import MINUTE_MS
from fx_trader.predict.backtest import Carry, Costs, EdgeWeight, InstrumentCarry, Trade, simulate
from fx_trader.predict.calibration import DEFAULT_KIND, ece, slope
from fx_trader.predict.config import GuardConfig, PredictConfig, guard_config, periods_for, rate_of
from fx_trader.predict.decision import (
    DECISIONS,
    decide,
    entry_cost,
    entry_weight,
    method_expected_value,
)
from fx_trader.predict.features import HISTORY_MS, Features, build_features, subset
from fx_trader.predict.guard import (
    apply_random,
    apply_shuffle,
    assess_guard,
    count_trials,
    guard_passes,
    merge_criteria,
    random_baseline,
    random_runs_for,
    shuffle_block_rows,
    shuffle_change,
    trial_key,
)
from fx_trader.predict.indicators import atr
from fx_trader.predict.labels import Labels, barrier_labels, make_labels
from fx_trader.predict.macro import LEAD_MS, describe_macro, load_macro
from fx_trader.predict.metrics import (
    accuracy,
    bootstrap_interval,
    brier,
    brier_skill,
    calibration_table,
    coverage,
    daily_performance,
    daily_totals,
    meets_criteria,
    pinball_loss,
    selective_accuracy,
    trade_summary,
    vote_signals,
)
from fx_trader.predict.models import (
    BASE_METHODS,
    METHODS,
    SEQUENCE_METHOD,
    DirectionModel,
    EnsembleDirection,
    EnsembleMove,
    ModelBundle,
    MoveModel,
    NotEnoughData,
    RangeModel,
    WithSymbol,
    combine,
    range_confidence,
)
from fx_trader.predict.registry import (
    load_meta,
    load_model,
    save_model,
    save_signals,
    version_macro,
)
from fx_trader.predict.sequence import (
    AUTO_DEVICE,
    RETRIED_PRECISION,
    SequenceInput,
    build_bars,
    fit_sequence,
    inputs_for,
    require_torch,
    resolve_device,
    training_device,
)
from fx_trader.predict.series import (
    Series,
    floor_spread,
    load_equity_series,
    load_series,
    resample,
    spread_from_table,
    spread_table,
    training_spread_table,
    venue_spread_table,
)
from fx_trader.predict.sessions import (
    FX_CRYPTO_RULE,
    SessionRule,
    hold_minutes,
    is_day_horizon,
    rule_of,
    venue_market,
)
from fx_trader.predict.splits import holdout_rows, walk_forward
from fx_trader.predict.timeweight import recency_report, split_weights
from fx_trader.predict.trials import holdout_start, use_holdout
from fx_trader.quality import assess
from fx_trader.reports import jst_text
from fx_trader.storage import Store

_DAY_MS = 86_400_000
_HOUR_MS = 3_600_000
# 日本時間がUTCより先の時間
_JST_HOURS = 9
# SQLiteの整数の上限。全期間の読み出しに使う
_ALL_END_MS = 2**63 - 1
# 取引日を市場が開いた日に数えるのに必要な、評価の行の予測の時刻の長さ(分)。6時間
_OPEN_DAY_MIN = 360
# 模擬の売買が対応する、予測の時刻から約定の足の開始までの分
_DELAY_MIN = 1
_ATR_BARS = 14
# 最終確認に必要な、買値と売値の足がそろう分の割合
_MIN_QUOTE_COVERAGE = 0.99
# 最終確認に必要な、データがある期間と採点する行がある期間の、最終確認の日数に対する割合
_MIN_PERIOD_SHARE = 0.9
# 最終確認に必要な、市場が開いている分のうち買値と売値の足がある分の割合
_MIN_OPEN_COVERAGE = 0.9
# 最終確認に必要な、市場が開いている予測の時刻のうち採点する行の割合
_MIN_SCORED_SHARE = 0.5
# 学習の取得元にできない取得元と、その理由
_UNUSABLE_SOURCES = {"histdata": "買値だけで、仮定のスプレッドの段差が正解に出るためです"}
# 過去データの取得元と、入力にする取引先
_FX_HISTORY_SOURCES = ("fxcm", "histdata")
_FX_VENUE = "gmo_fx"


# {
#   "責務": {
#     "FinalCheckRejected": "期間を使う前の確認か成績の計算で、最終確認を断ったことを表す"
#   },
#   "フィールド": {}
# }
class FinalCheckRejected(Exception):
    pass


# {
#   "責務": {"ResultNotSaved": "学習か最終確認の試行の内容を保存できなかったことを表す"},
#   "フィールド": {
#     "records": "保存できなかった試行の内容の一覧。失わないように呼び出し元が表示する"
#   }
# }
class ResultNotSaved(Exception):
    # {
    #   "責務": {"__init__": "保存できなかった内容を保持する"},
    #   "処理": ["理由の文と内容を保持する"],
    #   "引数": {"message": "理由の文", "records": "まだ保存していない試行の内容の一覧"},
    #   "戻り値": []
    # }
    def __init__(self, message: str, records: list[dict[str, Any]]) -> None:
        super().__init__(message)
        self.records = records


# {
#   "責務": {"_Peer": "銘柄をまとめて学ぶ時の、同じ組の他の銘柄の学習の材料"},
#   "フィールド": {
#     "ts_ms": "予測の時刻(昇順)", "matrix": "特徴(番号の列なし)", "change": "正解の変化",
#     "spread": "予測の時のスプレッド", "valid": "正解がある行", "symbol_id": "銘柄の番号"
#   }
# }
@dataclass(frozen=True, eq=False)
class _Peer:
    ts_ms: np.ndarray
    matrix: np.ndarray
    change: np.ndarray
    spread: np.ndarray
    valid: np.ndarray
    symbol_id: int


# {
#   "責務": {"_Predicted": "評価する行の予測を、同じ長さの配列で保持する"},
#   "フィールド": {
#     "rows": "特徴の行の番号", "prob_up": "上がる見込み", "direction": "予想の向き(1、-1、0)",
#     "confidence": "上がる見込みと下がる見込みの高い方", "low": "値幅の下側", "high": "値幅の上側",
#     "size": "変化の大きさの予測(0以上の価格差)", "expected_change": "変化の予測(符号付きの価格差)"
#   }
# }
@dataclass(frozen=True, eq=False)
class _Predicted:
    rows: np.ndarray
    prob_up: np.ndarray
    direction: np.ndarray
    confidence: np.ndarray
    low: np.ndarray
    high: np.ndarray
    size: np.ndarray
    expected_change: np.ndarray


# {
#   "責務": {"_Evaluation": "成績の計算に使う、1つの評価区間の足と行ごとの値を保持する"},
#   "フィールド": {
#     "segment": "評価区間の1分足", "stop": "区間の位置ごとの損切りの幅",
#     "positions": "行ごとの、予測で使う最後の足の区間内の位置", "ts_ms": "行ごとの予測の時刻",
#     "predicted": "行ごとの予測", "votes": "行ごとの多数決の向き",
#     "truth": "行ごとの正解の向き", "change": "行ごとの実際の変化",
#     "valid": "正解がある行はTrue", "costs": "費用の条件", "horizon_min": "予想の時間幅(分)",
#     "decision": "建てる判定の方式。DECISIONSのどれか",
#     "win_day_ratio": "採用に必要な、勝ちの日の割合の下限",
#     "min_traded_day_ratio": "取引した日の割合の下限。指定で勝ちの日を取引した日で数える",
#     "step_min": "予測の間隔(分)",
#     "market": "入力の取引先の市場の種類(fxかcrypto)。1日後の時刻の決まりに使う",
#     "carry": "模擬の売買で引く、銘柄の持ち越しの費用の条件。1日後以外と引かない版はNone",
#     "carry_verified": "引いた費用の値を確かめた印。引かない場合はNone"
#   }
# }
@dataclass(frozen=True, eq=False)
class _Evaluation:
    segment: Series
    stop: np.ndarray
    positions: np.ndarray
    ts_ms: np.ndarray
    predicted: _Predicted
    votes: np.ndarray
    truth: np.ndarray
    change: np.ndarray
    valid: np.ndarray
    costs: Costs
    horizon_min: int
    decision: str
    win_day_ratio: float
    step_min: int
    market: str | None = None
    rule: SessionRule = FX_CRYPTO_RULE
    carry: InstrumentCarry | None = None
    carry_verified: bool | None = None
    min_traded_day_ratio: float | None = None
    blackout: np.ndarray | None = None


# {
#   "責務": {"_beyond": "変化の符号を、スプレッドの倍数を超える動きだけ残して返す"},
#   "処理": ["倍数が0なら符号そのもの", "正なら、大きさが倍数×スプレッド以下の行を0にする"],
#   "引数": {
#     "change": "値の変化", "spread": "行ごとのスプレッド", "floor_spreads": "スプレッドの倍数"
#   },
#   "戻り値": {"direction": "1、-1、0の配列"}
# }
def _beyond(change: np.ndarray, spread: np.ndarray, floor_spreads: float) -> np.ndarray:
    sign = np.sign(change)
    if floor_spreads <= 0:
        return sign
    return np.where(np.abs(change) > floor_spreads * spread, sign, 0.0)


# {
#   "責務": {"other_symbols": "対象の銘柄と一緒に特徴に使う銘柄を返す"},
#   "処理": ["対象を含む組を探し、対象を除いた残りを返す"],
#   "引数": {"groups": "銘柄の組", "symbol": "対象の銘柄"},
#   "戻り値": {"others": "他の銘柄。対象を含む組がなければ空"}
# }
def other_symbols(groups: Iterable[Sequence[str]], symbol: str) -> tuple[str, ...]:
    for group in groups:
        if symbol in group:
            return tuple(name for name in group if name != symbol)
    return ()


# {
#   "責務": {"input_for": "学習の取得元と銘柄から、予測の入力にする取引先と銘柄を決める"},
#   "処理": [
#     "FXの過去データの取得元は、GMOコインのFXの同じ銘柄にする",
#     "それ以外の取得元は、GMOコインの暗号資産を含めて、学習の取得元と銘柄のままにする"
#   ],
#   "引数": {"source": "学習の取得元", "symbol": "対象の銘柄", "others": "特徴に使う他の銘柄"},
#   "戻り値": ["入力の取得元", "入力の対象の銘柄", "他の銘柄の名前と入力の銘柄の対応"]
# }
def input_for(source: str, symbol: str, others: Iterable[str]) -> tuple[str, str, dict[str, str]]:
    others = tuple(others)
    venue = _FX_VENUE if source in _FX_HISTORY_SOURCES else source
    return venue, symbol, {name: name for name in others}


# {
#   "責務": {"stop_widths": "足の位置ごとに、その時点で分かる損切りの幅を求める"},
#   "処理": [
#     "指定の分の足にまとめて、ATRに倍率を掛ける",
#     "各位置では、その足が終わる時刻までに終わった最後のまとまりの値を使う"
#   ],
#   "引数": {
#     "series": "1分足",
#     "basis_min": "ATRを求める足の分。時間幅からsessions.stop_basis_minで決める",
#     "multiple": "ATRに掛ける倍率"
#   },
#   "戻り値": {"widths": "seriesと同じ長さの価格差。ATRがまだない位置はnan"}
# }
def stop_widths(series: Series, basis_min: int, multiple: float) -> np.ndarray:
    bars = resample(series, basis_min)
    if not len(bars.ts_ms):
        return np.full(len(series.ts_ms), np.nan)
    widths = multiple * atr(bars.high, bars.low, bars.close, _ATR_BARS)
    finished = bars.ts_ms + basis_min * MINUTE_MS
    last = np.searchsorted(finished, series.ts_ms + MINUTE_MS, side="right") - 1
    return np.where(last >= 0, widths[np.maximum(last, 0)], np.nan)


# {
#   "責務": {
#     "train": "指定の手法と全部の方式の組ごとに版を学習して検証し、組ごとに試行を記録する"
#   },
#   "処理": [
#     "手法を調べ、学習と検証と保存を実行する",
#     "成功した場合は、手法と方式の組ごとに1件ずつ記録する",
#     "失敗した場合は、そこまでの内容と理由と手法の一覧を1件に記録する。中断は記録した後で伝える",
#     "途中で除いた手法は、手法と理由を持つ失敗の試行を、手法ごとに1件加えて記録する",
#     "記録できない場合は、まだ記録していない内容を全部例外に持たせて呼び出し元に渡す"
#   ],
#   "引数": {
#     "store": "価格と試行の保存先", "config": "予測の設定", "root": "模型の保存先",
#     "symbol": "対象の銘柄", "horizon_min": "予想の時間幅(分)", "source": "学習の取得元",
#     "methods": "METHODSのうち学習する手法の並び", "now_ms": "現在のUTCエポックミリ秒",
#     "progress": "進み具合の文を受け取る関数",
#     "feature_groups": "特徴に足す群。Noneなら設定の値",
#     "data_config": "データ側の設定。株式の取引所と、品質の基準と、外部市場の系列に使う。",
#     "data_config(続き)": "Noneなら品質を判定せず、群macroは使えない",
#     "shuffle_runs": "ラベルのシャッフル検定の回数。Noneなら設定の値。0は行わない",
#     "macro_store": "外部市場の日足の保存先。Noneは価格の保存先"
#   },
#   "戻り値": {
#     "records": "記録した試行の内容の一覧。成功は手法と方式の順、失敗は1件。除いた手法の失敗は末尾"
#   },
#   "副作用": {
#     "データベース": "試行と、最終確認の境目を保存する",
#     "ファイル": "成功した場合は、手法と方式の組ごとに版と合図を保存する"
#   },
#   "エラー": {
#     "KeyboardInterrupt": "中断した場合。試行は記録する",
#     "ResultNotSaved": "試行を保存できない。まだ保存していない内容と、保存した版の名前を持つ"
#   }
# }
def train(
    store: Store,
    config: PredictConfig,
    root: Path,
    *,
    symbol: str,
    horizon_min: int,
    source: str,
    methods: Sequence[str],
    now_ms: int,
    progress: Callable[[str], None] = print,
    feature_groups: Sequence[str] | None = None,
    data_config: Config | None = None,
    shuffle_runs: int | None = None,
    macro_store: Store | None = None,
) -> list[dict[str, Any]]:
    started = time.monotonic()
    methods = list(methods)
    # 取得元ごとに日数を置き換える設定がある場合は、試行の設定にも置き換えた値を残す
    config = periods_for(config, source)
    if feature_groups is not None:
        # 引数で群を指定した場合は、設定の値より優先する。試行の設定にも指定の値を残す
        config = replace(config, feature_groups=tuple(feature_groups))
    if shuffle_runs is not None:
        # 引数でシャッフル検定の回数を指定した場合は、設定の値より優先する。試行の設定にも残す
        config = replace(config, guard=replace(config.guard, shuffle_runs=shuffle_runs))
    shared: dict[str, Any] = {
        "kind": "train",
        "status": "ok",
        "reason": None,
        "symbol": symbol,
        "horizon_min": horizon_min,
        "source": source,
        "config": asdict(config),
    }
    # 保存した版の名前。失敗した場合も、どこまで保存したかを残す
    versions: list[str] = []
    # 途中で除いた手法と、その理由。後で全体が失敗しても残す
    dropped: dict[str, str] = {}
    failure = None
    try:
        _check_methods(methods)
        outcomes = _run_training(
            store,
            config,
            Path(root),
            shared,
            methods,
            now_ms,
            progress,
            versions,
            dropped,
            data_config,
            macro_store,
        )
    except BaseException as error:
        failure = error
    elapsed = time.monotonic() - started
    if failure is None:
        records = [_plain(shared | outcome | {"elapsed_seconds": elapsed}) for outcome in outcomes]
    else:
        failed = {"status": "failed", "reason": _reason(failure), "methods": methods}
        records = [_plain(shared | failed | {"versions": versions, "elapsed_seconds": elapsed})]
    records += [
        _plain(
            shared
            | {"status": "failed", "reason": reason, "method": method, "elapsed_seconds": elapsed}
        )
        for method, reason in dropped.items()
    ]
    # 記録はこの1か所だけで行う
    for number, record in enumerate(records):
        try:
            store.save_trial(record)
        except Exception as error:
            # 版は保存済みの場合があるので、版の名前と、まだ記録していない内容を渡す
            raise ResultNotSaved(
                f"学習の試行を保存できません(保存した版: {', '.join(versions) or 'なし'}):"
                f" {_reason(error)}",
                records[number:],
            ) from error
    progress(f"かかった時間: {elapsed:.1f}秒")
    if failure is not None and not isinstance(failure, Exception):
        raise failure
    return records


# {
#   "責務": {"score_period": "版を、指定の開始から今までの実際の買値と売値で採点する"},
#   "処理": ["最終確認と同じ調べと成績の計算をする。期間の使用は記録しない"],
#   "引数": {
#     "store": "価格と試行の保存先", "root": "模型の保存先", "version": "採点する版",
#     "period_start_ms": "採点を始める時刻", "now_ms": "現在のUTCエポックミリ秒",
#     "fx_holidays": "FXの休日(MM-DD)", "exchanges": "取引所の表。株式の版に必要",
#     "macro_store": "外部市場の日足の保存先。Noneは価格の保存先"
#   },
#   "戻り値": {"record": "resultsに成績を持つ内容。保存はしない"},
#   "エラー": {"ValueError": "足か版が足りず、採点できない"}
# }
def score_period(
    store: Store,
    root: Path,
    version: str,
    *,
    period_start_ms: int,
    now_ms: int,
    fx_holidays: Sequence[str],
    exchanges: Mapping[str, Exchange] | None = None,
    macro_store: Store | None = None,
) -> dict[str, Any]:
    record, evaluation = _prepare_check(
        store,
        Path(root),
        version,
        now_ms,
        fx_holidays,
        exchanges,
        macro_store,
        period_start_ms=period_start_ms,
    )
    return _plain(record | {"results": _score(evaluation)})


# {
#   "責務": {"final_check": "版を、残した期間の実際の買値と売値で1回だけ確認する"},
#   "処理": [
#     "版と入力の足を読み、期間の長さ、価格のそろい方、採点する行の数を調べて予測を作る",
#     "版の方式で合図を作り、成績と採用の基準を計算する",
#     "期間を使ったと記録する",
#     "成績を試行として記録して返す"
#   ],
#   "引数": {
#     "store": "価格と試行の保存先", "root": "模型の保存先", "version": "確認する版",
#     "now_ms": "現在のUTCエポックミリ秒", "fx_holidays": "FXの休日(MM-DD)",
#     "exchanges": "取引所の名前から取引所への表。株式の版に必要",
#     "macro_store": "外部市場の日足の保存先。Noneは価格の保存先。群macroの版に使う"
#   },
#   "戻り値": {"record": "記録した試行の内容"},
#   "副作用": {"データベース": "使った版と期間と、試行を1件保存する。版のファイルは変えない"},
#   "エラー": {
#     "FinalCheckRejected": "確認か成績の計算に失敗した。期間は使わず、何も記録しない",
#     "HoldoutUsed": "版か期間が使えない。成績を返さず、何も記録しない",
#     "ResultNotSaved": "期間を使った後に、結果を保存できない"
#   }
# }
def final_check(
    store: Store,
    root: Path,
    version: str,
    *,
    now_ms: int,
    fx_holidays: Sequence[str],
    exchanges: Mapping[str, Exchange] | None = None,
    macro_store: Store | None = None,
) -> dict[str, Any]:
    # 期間を使う前に失敗できることは、成績の計算と記録の形への変換まで、ここで全部実行する
    try:
        record, evaluation = _prepare_check(
            store, Path(root), version, now_ms, fx_holidays, exchanges, macro_store
        )
        results = _score(evaluation)
        meta = load_meta(Path(root), version)
        # 検証の期間の記録がない古い版は、全部の期間の試行を数える
        period = meta.get("test_period") or {"start_ms": 0, "end_ms": 2**62}
        _guarded(
            results,
            evaluation,
            guard_config((record["config"] or {}).get("guard", {})),
            count_trials(
                store.trials(),
                symbol=record["symbol"],
                horizon_min=record["horizon_min"],
                period=(int(period["start_ms"]), int(period["end_ms"])),
            ),
            float(record["config"]["atr_multiple"]),
        )
        record["results"] = results
        record["criteria"] = results["criteria"]
        record = _plain(record)
    except Exception as error:
        raise FinalCheckRejected(f"最終確認を実行できません: {_reason(error)}") from error
    # 失敗した場合は、成績を記録も表示もしない
    periods = record["periods"]
    use_holdout(
        store,
        version,
        record["symbol"],
        record["horizon_min"],
        periods["start_ms"],
        periods["end_ms"],
    )
    try:
        store.save_trial(record)
    except Exception as error:
        # 期間はもう使えないので、結果を呼び出し元に渡す
        raise ResultNotSaved(
            f"最終確認の結果を保存できません: {_reason(error)}", [record]
        ) from error
    return record


# {
#   "責務": {
#     "_run_training": "読み込み、分割ごとの検証、最終の学習、手法と方式の組ごとの版の保存を行う"
#   },
#   "処理": [
#     "取得元と設定を調べ、tcnがあればPyTorchを読み込めるか調べる",
#     "対象の足の期間から最終確認の境目を決める",
#     "対象の足を読む。仮定のスプレッドの表は、なるべく境目より前の気配で作る",
#     "境目より前の足だけを残し、他の銘柄の足と入力の条件を用意する",
#     "取引先が違う場合は、境目より前の取引先のスプレッドの表を作る",
#     "設定の群の列を含む特徴を作り、時間幅の窓の中の予測の時刻の行だけにする",
#     "正解を作る。tcnがあれば、足ごとの値の行列も1つ作る",
#     "分割ごとに全部の手法を学習して検証の行を予測する",
#     "どれかの手法が学習できない分割は、全部の手法で飛ばす",
#     "他の手法があって、tcnの学習か予測がデータ不足以外で失敗した場合は、tcnを除いて続ける。",
#     "失敗した分割でも、他の手法の結果は残す。tcnだけの場合は学習の失敗にする",
#     "検証の期間をつないで、手法と方式の組ごとに模型と多数決の模擬の売買の成績を計算する",
#     "模擬の売買の費用と合図の費用のスプレッドは、取引先の表の値以上にする",
#     "境目より前の末尾の期間で最終の模型を学習して、組ごとに版を保存する。除いた手法は保存しない",
#     "版の情報に検証の期間の最初と最後の時刻を書き、版のフォルダに検証の全部の行の合図を保存する",
#     "tcnの組には、最終の学習の装置と精度と、fp32でやり直した学習の数を書く"
#   ],
#   "引数": {
#     "store": "保存先", "config": "予測の設定", "root": "模型の保存先",
#     "record": "全部の組に共通の試行の内容。分かった順に書き足す",
#     "methods": "学習する手法(検査済み)", "now_ms": "現在の時刻",
#     "progress": "進み具合の文を受け取る関数", "versions": "保存した版の名前を書き足す一覧",
#     "dropped": "除いた手法と、失敗した段階と理由の対応を書き足す表"
#   },
#   "戻り値": {
#     "outcomes": "手法と方式の順の組ごとのmethod、decision、results、adopted、version",
#     "outcomesのtcnの項目": "device、precision、fp32_retries"
#   },
#   "副作用": {
#     "record": "内容を書き足す", "versions": "保存した版の名前を書き足す",
#     "dropped": "除いた手法を書き足す",
#     "データベース": "境目を保存する", "ファイル": "版と合図を保存する"
#   },
#   "エラー": {
#     "ValueError": "取得元が使えない、設定か足が足りない、検証できる分割がない",
#     "NotEnoughHistory": "開発の期間が足りない",
#     "StaleHistory": "境目が未保存で、取得元の最後の足が古い",
#     "NotEnoughData": "最終の学習か補正のデータが足りない",
#     "TorchMissing": "tcnを指定して、PyTorchがない"
#   }
# }
def _run_training(
    store: Store,
    config: PredictConfig,
    root: Path,
    record: dict[str, Any],
    methods: Sequence[str],
    now_ms: int,
    progress: Callable[[str], None],
    versions: list[str],
    dropped: dict[str, str],
    data_config: Config | None = None,
    macro_store: Store | None = None,
) -> list[dict[str, Any]]:
    symbol, source = record["symbol"], record["source"]
    exchanges = build_exchanges(data_config) if data_config is not None else {}
    horizon_min = record["horizon_min"]
    if source in _UNUSABLE_SOURCES:
        raise ValueError(f"{source}は学習の取得元にできません。{_UNUSABLE_SOURCES[source]}")
    if horizon_min not in config.step_minutes:
        raise ValueError(f"設定にない時間幅です: {horizon_min}")
    if config.delay_min != _DELAY_MIN:
        raise ValueError(f"模擬の売買は、約定の遅れが{_DELAY_MIN}分の場合だけに対応します")
    if SEQUENCE_METHOD in methods:
        # 時間のかかる読み込みと学習の前に失敗する
        require_torch()
    # 同じ組に他の銘柄があり、tcn(まとめて学べない)を含まない時だけ、銘柄をまとめて学ぶ
    pooled = (
        config.pool_symbols
        and SEQUENCE_METHOD not in methods
        and bool(other_symbols(config.groups, symbol))
    )
    step_min = config.step_minutes[horizon_min]
    if source == YAHOO_SOURCE and (
        horizon_min < EQUITY_MIN_HORIZON_MIN or step_min < EQUITY_MIN_STEP_MIN
    ):
        raise ValueError(
            f"株式は{EQUITY_MIN_HORIZON_MIN}分以上の時間幅、{EQUITY_MIN_STEP_MIN}分以上の間隔で扱います:"
            f" {horizon_min}分、間隔{step_min}分"
        )
    if source == YAHOO_SOURCE and is_day_horizon(horizon_min):
        raise ValueError(f"株式は1日後の時間幅({horizon_min}分)を扱いません")
    # 正解が次の区間に届かないように、建玉を持つ最長の分と約定の遅れの後まで空ける
    embargo_min = hold_minutes(horizon_min) + config.delay_min + 1
    embargo_ms = embargo_min * MINUTE_MS
    # 終わった足だけを読む。足の終わりが現在以前になるのは、開始が1分前以前の足
    end_ms = now_ms - MINUTE_MS + 1

    # 品質の基準に届かなくても学習は続け、参考の印を試行の記録に残す
    record["quality"] = _quality_mark(store, data_config, exchanges, source, symbol, now_ms)
    record["reference"] = None if record["quality"] is None else record["quality"].get("reference")
    progress(f"読み込み: {source} {symbol}")
    assumed = _assumed_price_type(store, source, symbol, end_ms)
    # 仮定のスプレッドの表は境目で変わるので、その場合は境目を決めてから足を読む
    if assumed is None:
        full = load_series(store, source, symbol, 0, end_ms)
        span = (int(full.ts_ms[0]), int(full.ts_ms[-1])) if len(full.ts_ms) else None
    else:
        span = store.bar_time_range(source, symbol, assumed, end_ms)
    if span is None:
        raise ValueError(f"学習の取得元に足がありません: {source} {symbol}")
    first_ms, last_ms = span
    holdout_ms = holdout_start(
        store,
        symbol,
        horizon_min,
        first_ts_ms=first_ms,
        last_ts_ms=last_ms,
        holdout_days=config.holdout_days,
        development_days=config.train_days + config.calibrate_days + config.test_days,
        now_ms=now_ms,
        # 境目を保存した場合だけ、試行に残す。後で失敗しても残る
        on_change=lambda previous, start: record.update(
            holdout_boundary={"previous_ms": previous, "start_ms": start}
        ),
    )
    record["periods"] = periods = {
        "data_first_ms": first_ms,
        "data_last_ms": last_ms,
        "holdout_start_ms": holdout_ms,
    }
    # 仮定のスプレッドの表を使ったか。使った場合は、最終確認の期間の気配を含み得るか
    record["spread_table_includes_holdout"] = None
    if assumed is not None:
        full = _load_assumed(
            store, record, source, symbol, assumed, end_ms, holdout_ms, config.assumed_spread_rates
        )
    # ここから先は、境目より前に始まる足だけを使う
    series = _slice(full, 0, int(np.searchsorted(full.ts_ms, holdout_ms)))
    del full

    others: dict[str, Series] = {}
    # まとめて学ぶ時の、他の銘柄の全部の列を持つ足
    peer_series: dict[str, Series] = {}
    excluded_others = []
    other_end_ms = min(holdout_ms, end_ms)
    for name in sorted(other_symbols(config.groups, symbol)):
        progress(f"読み込み: {source} {name}")
        assumed = _assumed_price_type(store, source, name, other_end_ms)
        if assumed is None:
            loaded = load_series(store, source, name, 0, other_end_ms)
        else:
            loaded = _load_assumed(
                store,
                record,
                source,
                name,
                assumed,
                other_end_ms,
                holdout_ms,
                config.assumed_spread_rates,
            )
        if not len(loaded.ts_ms):
            excluded_others.append(name)
            continue
        if pooled:
            # まとめて学ぶ時は、他の銘柄の特徴の列を使わず、その銘柄の行を学習に足す
            peer_series[name] = loaded
            continue
        # 他の銘柄の特徴は時刻と終値だけを使うので、他の列は終値にしてメモリを空ける
        others[name] = Series(loaded.ts_ms, *(loaded.close,) * 5)
        del loaded
    record["others"] = list(others)
    record["excluded_others"] = excluded_others
    record["pooled"] = list(peer_series)
    # 銘柄の番号は、まとめる銘柄の名前順
    ids = {name: number for number, name in enumerate(sorted([symbol, *peer_series]))}
    symbol_id = ids[symbol]

    venue, venue_symbol, venue_others = input_for(source, symbol, others)
    record["input"] = {"source": venue, "symbol": venue_symbol, "others": venue_others}
    # 費用と最小数量と取引日の規則は、取引先の名前(yahooは市場ごと)で決める
    cost_venue = trading_venue(venue, venue_symbol)
    if cost_venue not in config.fee_rates:
        raise ValueError(f"手数料の設定がありません: {cost_venue}")
    record["trading_venue"] = cost_venue
    rule = rule_of(venue, venue_symbol, exchanges, config.sessions)
    # 1日後の時刻の決まりは、FXと暗号資産の取引先だけが持つ
    market_name = venue_market(venue) if rule.exchange is None else None
    costs = Costs(
        rate_of(config.fee_rates, config.fx_conversion_rates, cost_venue),
        config.slippage_spreads,
        config.edge_margin,
        config.edge_weight,
    )
    # 費用の行がない銘柄は、学習の前に失敗にする
    carry = instrument_carry(
        record["config"]["portfolio"]["carry"], horizon_min, venue, venue_symbol
    )
    tables, record["input_missing_spread_hours"] = _input_tables(
        store, venue, (venue_symbol, *venue_others.values())
    )
    record["source_difference"] = None
    if venue != source:
        progress(f"読み込み: 取得元の差 {venue} {venue_symbol}")
        record["source_difference"] = _source_difference(
            store, series, venue, venue_symbol, holdout_ms
        )
    # 取引先が違う場合は、境目より前の取引先のスプレッドを、模擬の売買の費用の下限にする
    venue_table: dict[int, float] = {}
    record["venue_cost_missing_hours"] = None
    if venue != source:
        progress(f"読み込み: 取引先の費用 {venue} {venue_symbol}")
        venue_table = venue_spread_table(
            store, venue, venue_symbol, holdout_ms, config.spread_percentile
        )
        record["venue_cost_missing_hours"] = [hour for hour in range(24) if hour not in venue_table]

    macro = None
    record["macro"] = []
    if "macro" in config.feature_groups:
        specs = list(data_config.macro.values()) if data_config is not None else []
        if not specs:
            raise ValueError("特徴の群macroには、設定のmacroの外部市場の系列が必要です")
        progress("読み込み: 外部市場の日足")
        macro = load_macro(macro_store if macro_store is not None else store, specs, 0, end_ms)
        record["macro"] = describe_macro(macro)

    progress("特徴を作成")
    features = build_features(
        series,
        step_min=step_min,
        others=others,
        groups=config.feature_groups,
        rule=rule,
        macro=macro,
    )
    # 予想する時刻の行だけを、学習、検証、合図に使う。1日後の時刻の決まりは取引先で決める
    features = subset(features, rule.prediction_window(features.ts_ms, horizon_min, market_name))
    # 足ごとの値は1つだけ作り、全部の分割で使う
    bars = build_bars(series, others) if SEQUENCE_METHOD in methods else None
    del others
    record["features"] = list(features.names)
    record["feature_groups"] = list(config.feature_groups)
    if not len(features.ts_ms):
        raise ValueError("特徴を作れる予測の時刻がありません")
    labels = _labels(
        series,
        features.index,
        horizon_min,
        rule,
        market_name,
        config.atr_multiple,
        config.label_barrier,
    )
    record["excluded"] = _excluded(
        series, features, labels, step_min, horizon_min, holdout_ms - embargo_ms, rule, market_name
    )

    pool = _peers(peer_series, config, step_min, horizon_min, rule, market_name, macro, ids)
    del peer_series
    valid = np.flatnonzero(labels.valid)
    valid_ts = features.ts_ms[valid]
    folds = walk_forward(
        valid_ts,
        train_days=config.train_days,
        calibrate_days=config.calibrate_days,
        test_days=config.test_days,
        embargo_min=embargo_min,
        holdout_start_ms=holdout_ms,
    )
    record["folds"], record["folds_skipped"] = len(folds), 0
    if not folds:
        raise ValueError("検証に使える分割がありません。境目より前の期間が足りません")
    test_ms = config.test_days * _DAY_MS
    # 学習できて検証の予測を残した分割。シャッフル検定も同じ分割で行う
    used_folds = []
    parts: dict[str, list[_Predicted]] = {method: [] for method in methods}
    # 続けて学習する手法。tcnが失敗した場合は除く
    active = list(methods)
    # 他の手法がない場合は、除かずに学習の失敗にする
    droppable = len(methods) > 1
    # fp16が発散して、fp32でやり直したtcnの学習の数
    fp32_retries = 0

    # {
    #   "責務": {"drop": "失敗したtcnを、続けて学習する手法から除く"},
    #   "処理": [
    #     "失敗した段階と理由を残して表示する",
    #     "手法の一覧は作り直し、実行中の繰り返しを変えない。tcnの検証の予測を手放す"
    #   ],
    #   "引数": {"stage": "失敗した分割か、最終の学習", "error": "例外"},
    #   "戻り値": [],
    #   "副作用": {"dropped": "理由を書き足す"}
    # }
    def drop(stage: str, error: Exception) -> None:
        nonlocal active
        dropped[SEQUENCE_METHOD] = f"{stage}で失敗しました: {_reason(error)}"
        progress(f"{SEQUENCE_METHOD}を除いて続けます。{dropped[SEQUENCE_METHOD]}")
        active = [method for method in active if method != SEQUENCE_METHOD]
        parts.pop(SEQUENCE_METHOD, None)

    for number, fold in enumerate(folds, 1):
        stage = f"分割 {number}/{len(folds)}"
        progress(stage)
        # 検証の行は正解の有無で選ばない。将来の欠けを知って取引を避けないようにする
        end = _period_end(int(valid_ts[fold.test[0]]), holdout_ms, test_ms)
        bounds = (end - test_ms, min(end, holdout_ms - embargo_ms))
        test_rows = np.arange(*np.searchsorted(features.ts_ms, bounds))
        try:
            # 模型は分割ごとに作り直し、予測だけを残す
            bundles = _fit(
                features,
                labels,
                active,
                valid[fold.train],
                valid[fold.calibrate],
                bars,
                partial(drop, stage) if droppable else None,
                profile=config.model_profile,
                calibration=config.calibration,
                floor_spreads=config.direction_floor_spreads,
                pool=pool,
                symbol_id=symbol_id,
            )
            fp32_retries += _retried_in_fp32(bundles)
            # 全部の手法の予測がそろってから加え、手法ごとに違う行を比べないようにする
            fold_parts = {}
            for method, bundle in bundles.items():
                # 学習の中の予測は、模型を学習した装置で行う
                device = bundle.direction.model.device if method == SEQUENCE_METHOD else "cpu"
                try:
                    fold_parts[method] = _predict(
                        bundle, features, test_rows, config.threshold, bars, device
                    )
                except NotEnoughData:
                    raise
                except Exception as error:
                    if method != SEQUENCE_METHOD or not droppable:
                        raise
                    drop(stage, error)
        except NotEnoughData as error:
            record["folds_skipped"] += 1
            progress(f"{stage} を飛ばしました: {error}")
            continue
        used_folds.append(fold)
        # 次の分割の学習の前に、この分割の模型を手放す
        del bundles, bundle
        for method, part in fold_parts.items():
            parts[method].append(part)
        del fold_parts
    if not parts[active[0]]:
        raise ValueError(f"すべての分割を飛ばしました: {len(folds)}件")
    predictions = {
        method: _Predicted(
            *(
                np.concatenate([getattr(part, field.name) for part in method_parts])
                for field in fields(_Predicted)
            )
        )
        for method, method_parts in parts.items()
    }
    # 最終の学習で除く時もpartsを参照するので、名前は残して中身だけを手放す
    parts.clear()

    rows = predictions[active[0]].rows
    test_ts = features.ts_ms[rows]
    periods["test_first_ms"], periods["test_last_ms"] = int(test_ts[0]), int(test_ts[-1])
    # 最後の行が入る検証の期間の終わり
    test_end_ms = _period_end(int(test_ts[-1]), holdout_ms, test_ms)
    first = int(features.index[rows[0]])
    stop = int(np.searchsorted(series.ts_ms, min(test_end_ms, holdout_ms)))
    evaluation = _Evaluation(
        # 費用に使うスプレッドだけを置き換える。特徴、正解、損切りの幅は変えない
        segment=floor_spread(_slice(series, first, stop), venue_table),
        stop=stop_widths(series, rule.stop_basis_min(horizon_min), config.atr_multiple)[first:stop]
        * rule.stop_scale(horizon_min),
        positions=features.index[rows] - first,
        ts_ms=test_ts,
        predicted=predictions[active[0]],
        votes=vote_signals(features)[rows],
        truth=labels.direction[rows],
        change=labels.change[rows],
        valid=labels.valid[rows],
        costs=costs,
        horizon_min=horizon_min,
        decision=DECISIONS[0],
        win_day_ratio=config.adopt_win_day_ratio,
        min_traded_day_ratio=config.adopt_min_traded_day_ratio,
        step_min=step_min,
        rule=rule,
        market=market_name,
        carry=carry,
        carry_verified=None if carry is None else config.portfolio.carry.verified,
        blackout=event_blackout(
            test_ts, config.event_blackout_min, config.event_calendar, config.event_kinds
        ),
    )
    outcomes = []
    # 同じ市場と時間幅で、検証の期間が重なって試した設定の数。今回の組も数える
    shared_record = {"source": source, "config": _plain(record["config"])}
    trial_count = count_trials(
        store.trials(),
        symbol=symbol,
        horizon_min=horizon_min,
        period=(periods["test_first_ms"], periods["test_last_ms"]),
        extra=[
            trial_key(shared_record | {"method": method, "decision": decision})
            for method in active
            for decision in DECISIONS
        ],
    )
    # 版と一緒に保存する合図。市場の値は全部の組で共有する。試行の記録には入れない
    market = _market_signals(evaluation, config.atr_multiple)
    signals: dict[tuple[str, str], dict[str, np.ndarray]] = {}
    for method in active:
        for decision in DECISIONS:
            paired = replace(evaluation, predicted=predictions[method], decision=decision)
            results = _score(paired)
            _guarded(results, paired, config.guard, trial_count, config.atr_multiple)
            signals[method, decision] = market | _method_signals(paired)
            outcomes.append(
                {
                    "method": method,
                    "decision": decision,
                    "results": results,
                    "adopted": results["criteria"]["adopted"],
                }
            )
    if config.guard.shuffle_runs > 0:
        progress("ラベルのシャッフル検定")
        _shuffled(
            outcomes,
            evaluation,
            config,
            _ShuffleInputs(
                features,
                labels,
                used_folds,
                valid,
                valid_ts,
                bars,
                holdout_ms,
                embargo_ms,
                test_ms,
                pool,
                symbol_id,
            ),
            [method for method in active if method in predictions],
            step_min,
            rows,
        )
    del evaluation, paired, predictions

    progress("最終の模型を学習")
    # 正解の期間が境目に届かないように、末尾を空ける。補正の前も同じ分だけ空ける
    calibrate_end = holdout_ms - embargo_ms
    calibrate_start = calibrate_end - config.calibrate_days * _DAY_MS
    train_end = calibrate_start - embargo_ms
    train_start = train_end - config.train_days * _DAY_MS
    bounds = np.searchsorted(valid_ts, (train_start, train_end, calibrate_start, calibrate_end))
    train_rows = valid[bounds[0] : bounds[1]]
    calibrate_rows = valid[bounds[2] : bounds[3]]
    if not len(train_rows) or not len(calibrate_rows):
        raise NotEnoughData("最終の学習か補正の期間に行がありません")
    bundles = _fit(
        features,
        labels,
        active,
        train_rows,
        calibrate_rows,
        bars,
        partial(drop, "最終の学習") if droppable else None,
        profile=config.model_profile,
        calibration=config.calibration,
        floor_spreads=config.direction_floor_spreads,
        pool=pool,
        symbol_id=symbol_id,
    )
    fp32_retries += _retried_in_fp32(bundles)
    # 最終の学習で除いた手法は、検証の成績があっても版を保存しない
    outcomes = [outcome for outcome in outcomes if outcome["method"] in bundles]
    periods["train_start_ms"] = int(features.ts_ms[train_rows[0]])
    periods["train_end_ms"] = int(features.ts_ms[train_rows[-1]])
    periods["calibrate_start_ms"] = int(features.ts_ms[calibrate_rows[0]])
    periods["calibrate_end_ms"] = int(features.ts_ms[calibrate_rows[-1]])

    common = {
        "symbol": symbol,
        "horizon_min": horizon_min,
        "step_min": step_min,
        "source": source,
        "others": record["others"],
        "train_period": {
            "start_ms": periods["train_start_ms"],
            "end_ms": periods["calibrate_end_ms"],
        },
        "features": record["features"],
        "feature_groups": list(config.feature_groups),
        "macro": [spec_to_dict(item.spec) for item in (macro or {}).values()],
        "config": record["config"],
        "input": record["input"] | {"spread_tables": tables},
        "holdout_start": holdout_ms,
        "reference": record["reference"],
        "trading_venue": cost_venue,
        "signals": True,
        # 合図の最初と最後の予測の時刻
        "test_period": {"start_ms": periods["test_first_ms"], "end_ms": periods["test_last_ms"]},
    }
    for outcome in outcomes:
        meta = common | {
            "method": outcome["method"],
            "decision": outcome["decision"],
            "scores": outcome["results"],
            "adopted": outcome["adopted"],
        }
        version = save_model(root, bundles[outcome["method"]], _plain(meta), now_ms)
        versions.append(version)
        # 版の名前を残した後に保存し、失敗した場合も試行から版が分かるようにする
        save_signals(root, version, signals[outcome["method"], outcome["decision"]])
        outcome["version"] = version
        if outcome["method"] == SEQUENCE_METHOD:
            trained = bundles[SEQUENCE_METHOD].direction.model
            outcome["device"] = trained.device
            outcome["precision"] = trained.precision
            outcome["fp32_retries"] = fp32_retries
        progress(f"保存: {version}")
    return outcomes


# {
#   "責務": {"_quality_mark": "学習する系列の品質を、取得元の基準で判定し、参考の印を決める"},
#   "処理": [
#     "取得元の基準(設定のquality。なければ全体の基準)を求める",
#     "約定の足があればそれ、なければ買値と売値を、基準の日数の期間で判定する",
#     "全部が基準を満たさなければ、参考にする"
#   ],
#   "引数": {
#     "store": "保存先", "data_config": "データ側の設定。Noneなら判定しない",
#     "exchanges": "取引所の表", "source": "取得元", "symbol": "銘柄", "now_ms": "現在の時刻"
#   },
#   "戻り値": {
#     "mark": "基準、欠け、理由、参考かを持つ表。判定しない場合はNone。判定できない場合は参考もNone"
#   },
#   "補足": ["基準に届かなくても学習は続けます。印は試行と版の記録に残り、レポートに出ます"]
# }
def _quality_mark(
    store: Store,
    data_config: Config | None,
    exchanges: Mapping[str, Exchange],
    source: str,
    symbol: str,
    now_ms: int,
) -> dict[str, Any] | None:
    if data_config is None:
        return None
    standard = quality_standard(data_config, source)
    mark: dict[str, Any] = {
        "required_days": standard.required_days,
        "max_missing_ratio": standard.max_missing_ratio,
    }
    try:
        equity = source == YAHOO_SOURCE
        trade = _has_bars(store, source, symbol, "trade", _ALL_END_MS)
        types = ("trade",) if trade else ("bid", "ask")
        start_ms = now_ms - standard.required_days * _DAY_MS
        reports = []
        for price_type in types:
            span = store.bar_time_range(source, symbol, price_type, _ALL_END_MS)
            reports.append(
                assess(
                    store.iter_bars(source, symbol, price_type, start_ms, _ALL_END_MS),
                    source=source,
                    end_ms=now_ms,
                    required_days=standard.required_days,
                    max_missing_ratio=standard.max_missing_ratio,
                    jump_ratio=data_config.jump_ratio,
                    fx_holidays=data_config.fx_holidays,
                    exchange=exchanges[exchange_name(symbol)] if equity else None,
                    measure_from_first=equity,
                    known_first_ms=None if span is None else span[0],
                )
            )
    except Exception as error:
        return mark | {"error": _reason(error), "reference": None}
    eligible = all(report.eligible for report in reports)
    return mark | {
        "expected": sum(report.expected for report in reports),
        "present": sum(report.present for report in reports),
        "missing_ratio": max(report.missing_ratio for report in reports),
        "eligible": eligible,
        "reasons": [reason for report in reports for reason in report.reasons],
        "reference": not eligible,
    }


# {
#   "責務": {"instrument_carry": "版の模擬の売買に使う、持ち越しの費用の条件を返す"},
#   "処理": ["1日後の版で設定がある場合だけ、取引先と銘柄の条件にする"],
#   "引数": {
#     "saved": "持ち越しの費用の設定の表。記録していない版はNone",
#     "horizon_min": "予想の時間幅(分)", "venue": "取引先", "symbol": "取引先の銘柄"
#   },
#   "戻り値": {"carry": "銘柄の条件。引かない場合はNone"},
#   "エラー": {"ValueError": "使う行がない"}
# }
def instrument_carry(
    saved: Mapping[str, Any] | None, horizon_min: int, venue: str, symbol: str
) -> InstrumentCarry | None:
    if saved is None or not is_day_horizon(horizon_min):
        return None
    return Carry(**saved).instrument(venue, symbol)


# {
#   "責務": {"_prepare_check": "期間を使う前に、版と足を調べて予測と評価区間を用意する"},
#   "処理": [
#     "版を読み、版の入力の取得元の足を気配の足の優先で読んで、版の群の列で特徴を作る",
#     "時間幅の窓の中の行のうち、境目以後の行を選ぶ。件数と割合も窓の中の時刻で数える",
#     "買値と売値の足がそろう割合と、データがある期間の長さを調べる",
#     "市場が開いている分のうち、買値と売値の足がある分の割合を調べる",
#     "版の模型で予測し、採点する行の期間と数を調べる。tcnはGPUが使えればGPUで予測し、装置を書く",
#     "評価区間と損切りの幅を作る"
#   ],
#   "引数": {
#     "store": "保存先", "root": "模型の保存先", "version": "版", "now_ms": "現在の時刻",
#     "fx_holidays": "FXの休日(MM-DD)"
#   },
#   "戻り値": ["記録する試行の内容", "成績の計算に使う値"],
#   "エラー": {
#     "ValueError": "行がない、価格がそろわない、期間が短い、採点する行が少ない、版の情報が不正",
#     "FileNotFoundError": "版がない",
#     "ModelMismatch": "版が今のコードと合わない"
#   },
#   "補足": [
#     "特徴、正解、約定には、予測のコマンドと同じ読み方の足を使います",
#     "条件の値は、今の設定ではなく版に保存した値を使います",
#     "ここでは何も記録しません"
#   ]
# }
def _prepare_check(
    store: Store,
    root: Path,
    version: str,
    now_ms: int,
    fx_holidays: Sequence[str],
    exchanges: Mapping[str, Exchange] | None = None,
    macro_store: Store | None = None,
    period_start_ms: int | None = None,
) -> tuple[dict[str, Any], _Evaluation]:
    bundle, meta = load_model(root, version)
    config, inputs = meta["config"], meta["input"]
    # 最終確認は版の境目から、固定した版の確かめは固定した開始から調べる
    holdout_ms, horizon_min = int(meta["holdout_start"]), meta["horizon_min"]
    if period_start_ms is not None:
        holdout_ms = period_start_ms
    source, symbol = inputs["source"], inputs["symbol"]
    start_ms, end_ms = holdout_ms - HISTORY_MS, now_ms - MINUTE_MS + 1
    rule = rule_of(source, symbol, exchanges, config.get("sessions"))
    cost_venue = trading_venue(source, symbol)

    # {
    #   "責務": {"load": "版の入力の取得元の足を、気配の足の優先で履歴の期間から読み込む"},
    #   "処理": ["版に保存した表があれば仮定のスプレッドにする", "足を読み込む"],
    #   "引数": {"name": "入力の銘柄"},
    #   "戻り値": {"series": "中値の足"}
    # }
    def load(name: str) -> Series:
        if source == YAHOO_SOURCE:
            rate = config["assumed_spread_rates"][cost_venue]
            return load_equity_series(store, source, name, start_ms, end_ms, rate)
        table = inputs["spread_tables"].get(name)
        spread = spread_from_table(table, f"{source} {name}") if table else None
        return load_series(store, source, name, start_ms, end_ms, spread, prefer_quotes=True)

    series = load(symbol)
    others = {name: load(other) for name, other in inputs["others"].items()}
    macro = version_macro(
        meta,
        macro_store if macro_store is not None else store,
        start_ms - LEAD_MS,
        end_ms,
    )
    features = build_features(
        series,
        step_min=meta["step_min"],
        others=others,
        groups=meta.get("feature_groups", []),
        rule=rule,
        macro=macro,
    )
    market = venue_market(source) if rule.exchange is None else None
    features = subset(features, rule.prediction_window(features.ts_ms, horizon_min, market))
    sequential = bundle.direction.kind == SEQUENCE_METHOD
    bars = build_bars(series, others) if sequential else None
    # 足りない銘柄の説明に使うので、時刻だけを残す
    bar_times = {symbol: series.ts_ms}
    bar_times |= {inputs["others"][name]: other.ts_ms for name, other in others.items()}
    del others
    holdout_days = config["holdout_days"]
    required_ms = _MIN_PERIOD_SHARE * holdout_days * _DAY_MS

    # {
    #   "責務": {"lacking": "足が足りない入力の銘柄の説明を作る"},
    #   "処理": ["銘柄ごとの足の時刻から、説明の文を作る"],
    #   "引数": {},
    #   "戻り値": {"text": "説明の文"}
    # }
    def lacking() -> str:
        return _lacking(source, bar_times, holdout_ms, int(required_ms), fx_holidays, rule)

    rows = holdout_rows(features.ts_ms, holdout_ms)
    if not len(rows):
        raise ValueError(f"最終確認の期間に予測の行がありません。{lacking()}")

    # 価格のそろい方は、読み込み方によらず保存した足の時刻で調べる
    first_bar_ms = int(features.ts_ms[rows[0]]) - MINUTE_MS
    times = {
        side: _bar_times(store, source, symbol, side, first_bar_ms, end_ms)
        for side in ("trade", "bid", "ask")
    }
    quoted = np.intersect1d(times["bid"], times["ask"], assume_unique=True)
    present = np.union1d(np.union1d(times["trade"], times["bid"]), times["ask"])
    if source == YAHOO_SOURCE:
        # 買値と売値の記録がないので、約定の足を全部そろっているものとして扱う
        quoted = present = times["trade"]
    share = len(quoted) / len(present)
    if share < _MIN_QUOTE_COVERAGE:
        raise ValueError(
            f"買値と売値の足がそろう分が{_MIN_QUOTE_COVERAGE:.0%}未満です: {share:.2%}"
        )
    data_end_ms = int(quoted[-1]) + MINUTE_MS
    if data_end_ms - holdout_ms < required_ms:
        have = (data_end_ms - holdout_ms) / _DAY_MS
        raise ValueError(
            f"最終確認の期間のデータが短すぎます: {have:.1f}日"
            f"({holdout_days}日の{_MIN_PERIOD_SHARE:.0%}以上が必要)"
        )
    # 何も記録していない時間は上の割合に現れないので、市場が開いている分に対しても調べる
    minutes = _open_times(source, holdout_ms, data_end_ms, MINUTE_MS, 0, fx_holidays, rule)
    open_coverage = _share_found(minutes, quoted)
    if open_coverage < _MIN_OPEN_COVERAGE:
        raise ValueError(
            "市場が開いている分のうち、買値と売値の足がある分が"
            f"{_MIN_OPEN_COVERAGE:.0%}未満です: {open_coverage:.2%}。{lacking()}"
        )

    positions = features.index[rows]
    # 以前の版の設定にはないので、従来の正解になる
    labels = _labels(
        series,
        positions,
        horizon_min,
        rule,
        market,
        config["atr_multiple"],
        config.get("label_barrier", 0.0),
    )
    # 予測の前に装置を決めて、予測と記録で同じ値を使う
    device = resolve_device(AUTO_DEVICE) if sequential else "cpu"
    predicted = _predict(bundle, features, rows, config["threshold"], bars, device)
    # 他の銘柄の欠けでも行は減るので、実際に採点する行を調べる
    scored = features.ts_ms[rows][labels.valid]
    if not len(scored) or int(scored[-1]) - holdout_ms < required_ms:
        have = (int(scored[-1]) - holdout_ms) / _DAY_MS if len(scored) else 0.0
        raise ValueError(
            f"採点できる行の最後が、最終確認の開始から{have:.1f}日です"
            f"({holdout_days}日の{_MIN_PERIOD_SHARE:.0%}以上が必要)。{lacking()}"
        )
    step_ms = meta["step_min"] * MINUTE_MS
    # 予測の時刻は、直前の分に市場が開いていれば数える
    expected = _open_times(
        source, holdout_ms, data_end_ms + 1, step_ms, MINUTE_MS, fx_holidays, rule
    )
    # 予想しない時刻は、採点する行がなくて当然なので数えない
    expected = expected[rule.prediction_window(expected, horizon_min, market)]
    scored_share = _share_found(expected, scored)
    if scored_share < _MIN_SCORED_SHARE:
        raise ValueError(
            "採点できる行が、市場の開いている予測の時刻の"
            f"{_MIN_SCORED_SHARE:.0%}未満です: {scored_share:.2%}"
            f"({len(expected)}件の時刻)。{lacking()}"
        )

    first = int(positions[0])
    # 版に保存した設定を使う。持ち越しの費用がない以前の版は引かない
    saved_carry = config.get("portfolio", {}).get("carry")
    carry = instrument_carry(saved_carry, horizon_min, source, symbol)
    evaluation = _Evaluation(
        segment=_slice(series, first, len(series.ts_ms)),
        stop=stop_widths(series, rule.stop_basis_min(horizon_min), config["atr_multiple"])[first:]
        * rule.stop_scale(horizon_min),
        positions=positions - first,
        ts_ms=features.ts_ms[rows],
        predicted=predicted,
        votes=vote_signals(features)[rows],
        truth=labels.direction,
        change=labels.change,
        valid=labels.valid,
        costs=Costs(
            rate_of(config["fee_rates"], config.get("fx_conversion_rates"), cost_venue),
            config["slippage_spreads"],
            config.get("edge_margin", 1.0),
            EdgeWeight(**config.get("edge_weight", {})),
        ),
        horizon_min=horizon_min,
        decision=meta["decision"],
        win_day_ratio=config["adopt_win_day_ratio"],
        # 以前の版の設定にはないので、従来の数え方(開いた日)になる
        min_traded_day_ratio=config.get("adopt_min_traded_day_ratio"),
        step_min=meta["step_min"],
        rule=rule,
        market=market,
        carry=carry,
        carry_verified=None if carry is None else saved_carry["verified"],
        # 以前の版の設定にはないので、見送りなし
        blackout=event_blackout(
            features.ts_ms[rows],
            config.get("event_blackout_min", 0),
            config.get("event_calendar", "config/events/calendar.csv"),
            config.get("event_kinds", ("fomc", "boj", "ecb", "nfp")),
        ),
    )

    ends = series.ts_ms + MINUTE_MS
    times = ends[(ends >= holdout_ms) & (ends % step_ms == 0)]
    window = rule.prediction_window(times, horizon_min, market)
    prediction_times = int(np.count_nonzero(window))
    invalid = len(rows) - int(labels.valid.sum())
    record = {
        "kind": "final_check",
        "status": "ok",
        "reason": None,
        "version": version,
        "symbol": meta["symbol"],
        "horizon_min": horizon_min,
        "source": meta["source"],
        "method": bundle.direction.kind,
        "decision": meta["decision"],
        "input": {"source": source, "symbol": symbol, "others": inputs["others"]},
        "others": meta["others"],
        "config": config,
        "features": meta["features"],
        "feature_groups": meta.get("feature_groups", []),
        "periods": {
            "holdout_start_ms": holdout_ms,
            "start_ms": int(features.ts_ms[rows[0]]),
            "end_ms": int(features.ts_ms[rows[-1]]) + 1,
            "data_end_ms": data_end_ms,
            "last_scored_ms": int(scored[-1]),
        },
        "quote_coverage": share,
        "open_minute_coverage": open_coverage,
        "scored_share": scored_share,
        "excluded": _excluded_counts(prediction_times, len(rows), invalid),
    }
    if sequential:
        record["device"] = device
    return record, evaluation


# {
#   "責務": {"_open_times": "期間内の等間隔の時刻のうち、市場が開いている時刻を返す"},
#   "処理": [
#     "間隔の境目にそろえた時刻を並べる",
#     "指定の分だけ前の時刻に市場が開いている時刻を残す"
#   ],
#   "引数": {
#     "source": "取得元", "start_ms": "開始(含む)", "end_ms": "終了(含まない)",
#     "step_ms": "時刻の間隔", "back_ms": "開いているか調べる時刻の、各時刻からさかのぼる幅",
#     "fx_holidays": "FXの休日(MM-DD)"
#   },
#   "戻り値": {"times": "昇順の時刻(int64)"},
#   "エラー": {"ValueError": "知らない取得元"}
# }
def _open_times(
    source: str,
    start_ms: int,
    end_ms: int,
    step_ms: int,
    back_ms: int,
    fx_holidays: Sequence[str],
    rule: SessionRule = FX_CRYPTO_RULE,
) -> np.ndarray:
    first = -(-start_ms // step_ms) * step_ms
    times = np.arange(first, end_ms, step_ms, dtype=np.int64)
    # 休日の日付の判定は再利用されるので、90日分の分の数でも短い時間で終わる
    opened = (
        is_open(source, ts - back_ms, fx_holidays, exchange=rule.exchange) for ts in times.tolist()
    )
    return times[np.fromiter(opened, dtype=bool, count=len(times))]


# {
#   "責務": {"_share_found": "必要な時刻のうち、手元にある時刻の割合を返す"},
#   "処理": ["含まれる時刻の割合を求める"],
#   "引数": {"wanted": "必要な時刻(重複なし)", "found": "手元にある時刻(重複なし)"},
#   "戻り値": {"share": "0から1の割合。必要な時刻がなければ0"}
# }
def _share_found(wanted: np.ndarray, found: np.ndarray) -> float:
    if not len(wanted):
        return 0.0
    return float(np.isin(wanted, found, assume_unique=True).mean())


# {
#   "責務": {"_lacking": "足が足りない入力の銘柄を、説明の文にする"},
#   "処理": [
#     "最も新しい足の終わりと必要な期間の終わりの遅い方までの、市場が開いている分を求める",
#     "銘柄ごとに、その分のうち足がある割合を求める",
#     "下限に届かない銘柄を挙げる。どれも届く場合は、割合が最も低い銘柄を挙げる"
#   ],
#   "引数": {
#     "source": "入力の取得元", "bar_times": "入力の銘柄と、読み込んだ足の開始時刻の対応",
#     "holdout_ms": "最終確認の開始", "required_ms": "必要な期間の長さ",
#     "fx_holidays": "FXの休日(MM-DD)"
#   },
#   "戻り値": {"text": "銘柄、最後の足の終わり、割合を並べた文"}
# }
def _lacking(
    source: str,
    bar_times: Mapping[str, np.ndarray],
    holdout_ms: int,
    required_ms: int,
    fx_holidays: Sequence[str],
    rule: SessionRule = FX_CRYPTO_RULE,
) -> str:
    ends = {
        name: int(times[-1]) + MINUTE_MS if len(times) else None
        for name, times in bar_times.items()
    }
    end_ms = max([holdout_ms + required_ms, *(end for end in ends.values() if end is not None)])
    minutes = _open_times(source, holdout_ms, end_ms, MINUTE_MS, 0, fx_holidays, rule)
    shares = {name: _share_found(minutes, times) for name, times in bar_times.items()}
    short = [name for name, share in shares.items() if share < _MIN_OPEN_COVERAGE]
    label = "足が足りない入力の銘柄"
    if not short:
        short, label = [min(shares, key=shares.get)], "足がある割合が最も低い入力の銘柄"
    details = []
    for name in short:
        last = "足なし" if ends[name] is None else f"最後の足の終わり {jst_text(ends[name])}"
        details.append(
            f"{source} {name}({last}、開いている分のうち足がある割合 {shares[name]:.1%})"
        )
    return f"{label}: {'、'.join(details)}"


# {
#   "責務": {"_period_end": "指定の時刻が入る検証の期間の終わりを返す"},
#   "処理": ["境目から検証の長さずつさかのぼって区切った期間の終わりを求める"],
#   "引数": {
#     "ts_ms": "境目より前の予測の時刻", "holdout_ms": "最終確認の境目",
#     "test_ms": "検証の期間の長さ"
#   },
#   "戻り値": {"end_ms": "期間の終わり(含まない)"}
# }
def _period_end(ts_ms: int, holdout_ms: int, test_ms: int) -> int:
    return holdout_ms - (holdout_ms - 1 - ts_ms) // test_ms * test_ms


# {
#   "責務": {"_input_tables": "入力の銘柄ごとに、気配の記録から時間帯別の表を作る"},
#   "処理": [
#     "気配の記録がある銘柄は、足の種類によらず表を作る",
#     "表にない日本時間の時を銘柄ごとに集める"
#   ],
#   "引数": {"store": "保存先", "source": "入力の取得元", "symbols": "入力の銘柄"},
#   "戻り値": ["銘柄と表の対応。記録がある銘柄だけ", "銘柄と、表にない時の一覧の対応"]
# }
def _input_tables(
    store: Store, source: str, symbols: Iterable[str]
) -> tuple[dict[str, dict[int, float]], dict[str, list[int]]]:
    tables, missing = {}, {}
    for name in symbols:
        if next(store.iter_quotes(source, name, 0, _ALL_END_MS), None) is not None:
            tables[name] = spread_table(store, source, name)
        missing[name] = [hour for hour in range(24) if hour not in tables.get(name, {})]
    return tables, missing


# {
#   "責務": {"_load_assumed": "仮定のスプレッドが必要な足を、全期間の中値の足として読み込む"},
#   "処理": [
#     "約定の足なら同じ取得元、買値の足だけなら入力にする取引先の気配を使う",
#     "境目より前の気配を優先して、時間帯別の表を作る",
#     "表が最終確認の期間の気配を含み得るかを試行に書く",
#     "表を仮定のスプレッドにして足を読み込む"
#   ],
#   "引数": {
#     "store": "保存先", "record": "試行の内容", "source": "取得元", "symbol": "銘柄",
#     "assumed": "仮定を付ける足の種類", "end_ms": "終了(含まない)", "holdout_ms": "最終確認の境目",
#     "spread_rates": "取引先ごとの、仮定のスプレッドの割合。取得元yahooで使う"
#   },
#   "戻り値": {"series": "中値の足。足がなければ長さ0"},
#   "副作用": {"record": "spread_table_includes_holdoutを書く。一度Trueにした値は残る"},
#   "エラー": {"ValueError": "必要な気配の記録がない"}
# }
def _load_assumed(
    store: Store,
    record: dict[str, Any],
    source: str,
    symbol: str,
    assumed: str,
    end_ms: int,
    holdout_ms: int,
    spread_rates: Mapping[str, float] | None = None,
) -> Series:
    if source == YAHOO_SOURCE:
        # 買値と売値の記録がないので、取引先の仮定のスプレッドの割合を価格に掛ける
        venue = trading_venue(source, symbol)
        rate = (spread_rates or {}).get(venue)
        if rate is None:
            raise ValueError(f"仮定のスプレッドの割合の設定がありません: {venue}")
        return load_equity_series(store, source, symbol, 0, end_ms, rate)
    venue, name = source, symbol
    if assumed != "trade":
        venue, name, _ = input_for(source, symbol, ())
    table, included = training_spread_table(store, venue, name, holdout_ms)
    record["spread_table_includes_holdout"] = (
        bool(record["spread_table_includes_holdout"]) or included
    )
    spread = spread_from_table(table, f"{venue} {name}")
    return load_series(store, source, symbol, 0, end_ms, spread)


# {
#   "責務": {"_assumed_price_type": "仮定のスプレッドを付けて読む足の種類を調べる"},
#   "処理": ["約定の足があるか、買値の足だけがあるかを調べる"],
#   "引数": {"store": "保存先", "source": "取得元", "symbol": "銘柄", "end_ms": "終了(含まない)"},
#   "戻り値": {"price_type": "tradeかbid。仮定が不要な場合と足がない場合はNone"}
# }
def _assumed_price_type(store: Store, source: str, symbol: str, end_ms: int) -> str | None:
    if _has_bars(store, source, symbol, "trade", end_ms):
        return "trade"
    if _has_bars(store, source, symbol, "bid", end_ms) and not _has_bars(
        store, source, symbol, "ask", end_ms
    ):
        return "bid"
    return None


# {
#   "責務": {"_has_bars": "指定の種類の足が1本でもあるか調べる"},
#   "処理": ["最初の1本を読む"],
#   "引数": {
#     "store": "保存先", "source": "取得元", "symbol": "銘柄", "price_type": "価格の種類",
#     "end_ms": "終了(含まない)"
#   },
#   "戻り値": {"found": "あればTrue"}
# }
def _has_bars(store: Store, source: str, symbol: str, price_type: str, end_ms: int) -> bool:
    return next(store.iter_bars(source, symbol, price_type, 0, end_ms), None) is not None


# {
#   "責務": {"_bar_times": "指定の種類の足の開始時刻を配列にする"},
#   "処理": ["足を順に読んで、開始時刻だけを集める"],
#   "引数": {
#     "store": "保存先", "source": "取得元", "symbol": "銘柄", "price_type": "価格の種類",
#     "start_ms": "開始(含む)", "end_ms": "終了(含まない)"
#   },
#   "戻り値": {"times": "昇順の開始時刻(int64)"}
# }
def _bar_times(
    store: Store, source: str, symbol: str, price_type: str, start_ms: int, end_ms: int
) -> np.ndarray:
    bars = store.iter_bars(source, symbol, price_type, start_ms, end_ms)
    return np.fromiter((bar.start_ms for bar in bars), dtype=np.int64)


# {
#   "責務": {"_slice": "足の連続する位置の範囲を、複写せずに取り出す"},
#   "処理": ["全部の列を同じ範囲で切り出す"],
#   "引数": {"series": "1分足", "first": "最初の位置", "stop": "終わりの位置(含まない)"},
#   "戻り値": {"part": "範囲の足"}
# }
def _slice(series: Series, first: int, stop: int) -> Series:
    return Series(*(getattr(series, field.name)[first:stop] for field in fields(Series)))


# {
#   "責務": {"_source_difference": "学習の取得元と入力の取得元の、終値の中値の差を測る"},
#   "処理": [
#     "入力の足を、開発の期間だけ読み込む",
#     "両方にある分の、学習の終値に対する差の割合の大きさを平均する"
#   ],
#   "引数": {
#     "store": "保存先", "series": "学習の取得元の開発の期間の足", "source": "入力の取得元",
#     "symbol": "入力の銘柄", "end_ms": "最終確認の境目"
#   },
#   "戻り値": {"difference": "平均の差の割合(重なりがなければNone)と、重なる分の数"}
# }
def _source_difference(
    store: Store, series: Series, source: str, symbol: str, end_ms: int
) -> dict[str, Any]:
    start_ms = int(series.ts_ms[0]) if len(series.ts_ms) else end_ms
    # 使うのは終値の中値だけで、約定の足の終値は仮定のスプレッドで変わらないので、0を渡す
    other = load_series(store, source, symbol, start_ms, end_ms, lambda ts_ms: 0.0)
    _, mine, theirs = np.intersect1d(
        series.ts_ms, other.ts_ms, assume_unique=True, return_indices=True
    )
    ratio = None
    if len(mine):
        ratio = float(np.mean(np.abs(other.close[theirs] / series.close[mine] - 1)))
    return {"mean_abs_ratio": ratio, "overlap_minutes": len(mine)}


# {
#   "責務": {"_excluded": "開発の期間で、欠けのために使えなかった行を数える"},
#   "処理": [
#     "時間幅の窓の中の予測の時刻にあたる足の数と、特徴の行の数を数える",
#     "特徴の行のうち、正解がない行を数える"
#   ],
#   "引数": {
#     "series": "1分足", "features": "窓の中の行だけの特徴", "labels": "正解",
#     "step_min": "予測の間隔(分)", "horizon_min": "予想の時間幅(分)",
#     "limit_ms": "数える予測の時刻の終わり(含まない)",
#     "market": "市場の種類(fxかcrypto)"
#   },
#   "戻り値": {"excluded": "件数と割合"}
# }
def _excluded(
    series: Series,
    features: Features,
    labels: Labels,
    step_min: int,
    horizon_min: int,
    limit_ms: int,
    rule: SessionRule = FX_CRYPTO_RULE,
    market: str | None = None,
) -> dict[str, Any]:
    ends = series.ts_ms + MINUTE_MS
    times = ends[(ends < limit_ms) & (ends % (step_min * MINUTE_MS) == 0)]
    # 窓の外の時刻は予想しないので、欠けに数えない
    count = int(np.count_nonzero(rule.prediction_window(times, horizon_min, market)))
    rows = int(np.searchsorted(features.ts_ms, limit_ms))
    return _excluded_counts(count, rows, int(np.count_nonzero(~labels.valid[:rows])))


# {
#   "責務": {"_excluded_counts": "使えなかった行の件数と割合をまとめる"},
#   "処理": ["特徴が作れない数を差から求め、それぞれの割合を求める"],
#   "引数": {
#     "prediction_times": "予測の時刻にあたる足の数", "feature_rows": "特徴の行の数",
#     "invalid_labels": "正解がない特徴の行の数"
#   },
#   "戻り値": {"excluded": "件数と割合。分母が0の割合はNone"}
# }
def _excluded_counts(
    prediction_times: int, feature_rows: int, invalid_labels: int
) -> dict[str, Any]:
    missing = prediction_times - feature_rows
    return {
        "prediction_times": prediction_times,
        "no_features": missing,
        "no_features_ratio": missing / prediction_times if prediction_times else None,
        "feature_rows": feature_rows,
        "invalid_labels": invalid_labels,
        "invalid_labels_ratio": invalid_labels / feature_rows if feature_rows else None,
    }


# {
#   "責務": {"_check_methods": "学習する手法の並びを調べる"},
#   "処理": ["1つ以上あり、全部がMETHODSにあり、重複がないか調べる"],
#   "引数": {"methods": "手法の並び"},
#   "戻り値": [],
#   "エラー": {"ValueError": "空、知らない手法、重複"}
# }
def _check_methods(methods: Sequence[str]) -> None:
    if not methods:
        raise ValueError("学習する手法がありません")
    unknown = [method for method in methods if method not in METHODS]
    if unknown:
        raise ValueError(f"知らない手法です: {', '.join(map(str, unknown))}")
    if len(set(methods)) != len(methods):
        raise ValueError(f"手法が重複しています: {', '.join(methods)}")


# {
#   "責務": {"_with_symbol": "特徴の最後に、銘柄の番号の列を足す"},
#   "引数": {"matrix": "特徴(行×列)", "symbol_id": "銘柄の番号"},
#   "戻り値": {"wide": "列が1つ増えたfloat32の特徴"}
# }
def _with_symbol(matrix: np.ndarray, symbol_id: int) -> np.ndarray:
    column = np.full((len(matrix), 1), symbol_id, dtype=np.float32)
    return np.hstack([matrix, column])


# {
#   "責務": {"_pooled": "対象の銘柄の行に、同じ期間の他の銘柄の行を足す"},
#   "処理": [
#     "対象の行の時刻の最初から最後までに入る、正解のある他の銘柄の行を選ぶ",
#     "対象の行と他の銘柄の行を並べ、特徴の最後に銘柄の番号の列を足す"
#   ],
#   "引数": {
#     "pool": "他の銘柄の材料", "symbol_id": "対象の銘柄の番号", "x": "対象の特徴",
#     "change": "対象の正解の変化", "ts_ms": "対象の予測の時刻", "spread": "対象のスプレッド"
#   },
#   "戻り値": ["特徴(番号の列つき)", "正解の変化", "予測の時刻", "スプレッド"],
#   "補足": ["期間は対象の行で決めるので、学習の期間の外の他の銘柄の行は使いません"]
# }
def _pooled(
    pool: Sequence[_Peer],
    symbol_id: int,
    x: np.ndarray,
    change: np.ndarray,
    ts_ms: np.ndarray,
    spread: np.ndarray,
):
    xs, changes, stamps, spreads = [_with_symbol(x, symbol_id)], [change], [ts_ms], [spread]
    first, last = int(ts_ms[0]), int(ts_ms[-1])
    for peer in pool:
        low, high = np.searchsorted(peer.ts_ms, (first, last + 1))
        rows = low + np.flatnonzero(peer.valid[low:high])
        xs.append(_with_symbol(peer.matrix[rows], peer.symbol_id))
        changes.append(peer.change[rows])
        stamps.append(peer.ts_ms[rows])
        spreads.append(peer.spread[rows])
    return (np.vstack(xs), *(np.concatenate(part) for part in (changes, stamps, spreads)))


# {
#   "責務": {"_peers": "まとめて学ぶ他の銘柄の、特徴と正解を作る"},
#   "処理": [
#     "他の銘柄の特徴の列は使わず(others空)、対象と同じ群と規則で特徴を作る",
#     "予測する時刻の行だけを残し、対象と同じ方法で正解を作る"
#   ],
#   "引数": {
#     "series": "名前から1分足(全部の列)の表", "config": "設定", "step_min": "予測の間隔(分)",
#     "horizon_min": "時間幅(分)", "rule": "取引日の規則", "market": "1日後の時刻の決まりの市場名",
#     "macro": "外部市場の日足かNone", "ids": "名前から銘柄の番号の表"
#   },
#   "戻り値": {"peers": "行のある銘柄の材料の一覧"}
# }
def _peers(
    series: Mapping[str, Series],
    config: PredictConfig,
    step_min: int,
    horizon_min: int,
    rule: SessionRule,
    market: str | None,
    macro: Mapping[str, Any] | None,
    ids: Mapping[str, int],
) -> list[_Peer]:
    peers = []
    for name in sorted(series):
        built = build_features(
            series[name],
            step_min=step_min,
            others={},
            groups=config.feature_groups,
            rule=rule,
            macro=macro,
        )
        built = subset(built, rule.prediction_window(built.ts_ms, horizon_min, market))
        if not len(built.ts_ms):
            continue
        found = _labels(
            series[name], built.index, horizon_min, rule, market, config.atr_multiple,
            config.label_barrier,
        )  # fmt: skip
        peers.append(
            _Peer(built.ts_ms, built.matrix, found.change, found.spread, found.valid, ids[name])
        )
    return peers


# {
#   "責務": {
#     "_fit": "指定の行で手法ごとの模型を学習して版の形にまとめる。手法の学習の呼び分けの場所"
#   },
#   "処理": [
#     "必要な単体の手法を決める。ensembleがあれば単体の5手法を全部にする",
#     "単体の手法ごとに、変化の符号で向きの模型を学習して補正する。行が足りないと失敗するので先",
#     "単体の手法ごとに、大きさと変化の模型を学習する",
#     "値幅の模型を1回だけ学習し、補正の行の予想の中央を求める",
#     "手法ごとに模型を組み合わせる。ensembleは学習済みの単体の模型の平均にする",
#     "tcnは、足の値の窓と表の特徴で、向きと大きさと変化を1つの模型で学習する。GPUがあれば使う",
#     "tcnがデータ不足以外で失敗して、失敗を受け取る関数があれば、渡してtcnを除く"
#   ],
#   "引数": {
#     "features": "特徴", "labels": "正解", "methods": "学習する手法(検査済み)",
#     "train_rows": "学習の行の番号", "calibrate_rows": "補正の行の番号",
#     "bars": "足ごとの値の行列。tcnでは必要",
#     "failed": "tcnの学習の例外を受け取る関数。Noneは例外をそのまま伝える",
#     "pool": "まとめて学ぶ他の銘柄の材料。空は銘柄ごとに学ぶ", "symbol_id": "対象の銘柄の番号"
#   },
#   "戻り値": {
#     "bundles": "手法と、模型と補正の値の対応。値幅の模型は全部の手法で同じもの。除いた手法はない"
#   },
#   "エラー": {
#     "NotEnoughData": "学習か補正に上と下の両方がない",
#     "Exception": "失敗を受け取る関数がない場合の、tcnの学習の失敗"
#   },
#   "補足": [
#     "floor_spreadsが0なら、スプレッド以下の動きも向きの学習に含めます(変化0の行だけ除く)",
#     "正なら、大きさがスプレッドのその倍以下の行を向きの学習から除きます",
#     "poolがあれば、同じ期間の他の銘柄の行を足し、最後の列を銘柄の番号にして学びます。",
#     "模型はWithSymbolで包むので、予測の側は列を変えません。補正の値は対象の銘柄の行だけで持ちます"
#   ]
# }
def _fit(
    features: Features,
    labels: Labels,
    methods: Sequence[str],
    train_rows: np.ndarray,
    calibrate_rows: np.ndarray,
    bars: np.ndarray | None = None,
    failed: Callable[[Exception], None] | None = None,
    *,
    profile: str = "default",
    calibration: str = DEFAULT_KIND,
    floor_spreads: float = 0.0,
    pool: Sequence[_Peer] = (),
    symbol_id: int = 0,
) -> dict[str, ModelBundle]:
    x = features.matrix[train_rows]
    x_calibrate = features.matrix[calibrate_rows]
    change = labels.change[train_rows]
    change_calibrate = labels.change[calibrate_rows]
    train_ts, calibrate_ts = features.ts_ms[train_rows], features.ts_ms[calibrate_rows]
    train_spread = labels.spread[train_rows]
    calibrate_spread = labels.spread[calibrate_rows]
    # 補正の値(範囲の自信)は、まとめて学ぶ時も対象の銘柄の行だけで持つ
    own_calibrate, own_change_calibrate = x_calibrate, change_calibrate
    if pool:
        # 銘柄をまとめて学ぶ。同じ期間の他の銘柄の行を足し、最後の列を銘柄の番号にする
        own_calibrate = _with_symbol(x_calibrate, symbol_id)
        x, change, train_ts, train_spread = _pooled(
            pool, symbol_id, x, change, train_ts, train_spread
        )
        x_calibrate, change_calibrate, calibrate_ts, calibrate_spread = _pooled(
            pool, symbol_id, x_calibrate, change_calibrate, calibrate_ts, calibrate_spread
        )
    # 時間減衰の標本重み(timeweight)。既定は減衰なし(None)で従来と同じ。較正と共形化も直近を重くする
    w, w_calibrate = split_weights(train_ts, calibrate_ts)
    # 向きの学習の目標。費用に満たない動きは0にして、模型の側で除かせる
    up_down = _beyond(change, train_spread, floor_spreads)
    up_down_calibrate = _beyond(change_calibrate, calibrate_spread, floor_spreads)
    kinds = BASE_METHODS if "ensemble" in methods else [m for m in BASE_METHODS if m in methods]
    directions = {}
    for kind in kinds:
        direction = DirectionModel(kind, profile=profile, calibration=calibration)
        direction.fit(
            x,
            up_down,
            x_calibrate,
            up_down_calibrate,
            sample_weight=w,
            calibrate_weight=w_calibrate,
        )
        directions[kind] = direction
    moves = {}
    for kind in kinds:
        move = MoveModel(kind, profile=profile)
        move.fit(x, change, sample_weight=w)
        moves[kind] = move
    values = RangeModel()
    values.fit(x, change, sample_weight=w)
    # 補正の期間の実績で、範囲の被覆を名目(80%)にそろえる
    values.conformalize(x_calibrate, change_calibrate, sample_weight=w_calibrate)
    median = values.predict(own_calibrate)[1]
    if pool:
        # 予測の時は、特徴の列に銘柄の番号を足して渡す
        directions = {kind: WithSymbol(model, symbol_id) for kind, model in directions.items()}
        moves = {kind: WithSymbol(model, symbol_id) for kind, model in moves.items()}
        values = WithSymbol(values, symbol_id)
        change_calibrate = own_change_calibrate
    bundles = {}
    for method in methods:
        if method == "ensemble":
            direction = EnsembleDirection(directions[kind] for kind in BASE_METHODS)
            move = EnsembleMove(moves[kind] for kind in BASE_METHODS)
        elif method == SEQUENCE_METHOD:
            try:
                # GPUを使うのは学習の中だけなので、ここで装置を指定する
                device = training_device()
                direction, move = fit_sequence(
                    SequenceInput(bars, features.index[train_rows], x, device),
                    change,
                    SequenceInput(bars, features.index[calibrate_rows], x_calibrate, device),
                    change_calibrate,
                )
            except NotEnoughData:
                raise
            except Exception as error:
                if failed is None:
                    raise
                failed(error)
                continue
        else:
            direction, move = directions[method], moves[method]
        bundles[method] = ModelBundle(direction, values, change_calibrate, median, move)
    return bundles


# {
#   "責務": {"_retried_in_fp32": "学習した模型の組で、tcnがfp32でやり直した数を返す"},
#   "処理": ["tcnの模型があり、精度の記録がやり直しなら1にする"],
#   "引数": {"bundles": "手法と模型の組の対応"},
#   "戻り値": {"count": "0か1"}
# }
def _retried_in_fp32(bundles: dict[str, ModelBundle]) -> int:
    bundle = bundles.get(SEQUENCE_METHOD)
    return int(bundle is not None and bundle.direction.model.precision == RETRIED_PRECISION)


# {
#   "責務": {"_predict": "指定の行の予測を、配列にして返す。手法の予測の呼び分けの場所"},
#   "処理": [
#     "手法に合わせて、向きと大きさの模型の入力を作る。値幅は表の特徴で求める",
#     "確率と値幅と自信を求める",
#     "予測にまとめて、向きと自信を取り出す",
#     "変化の大きさと変化を予測する"
#   ],
#   "引数": {
#     "bundle": "模型と補正の値", "features": "特徴", "rows": "行の番号(1件以上)",
#     "threshold": "方向を出すのに必要な見込みの下限", "bars": "足ごとの値の行列。tcnでは必要",
#     "device": "tcnの予測に使う装置。指定がなければauto(GPUが使えればcuda、なければcpu)"
#   },
#   "戻り値": {"predicted": "行ごとの予測"},
#   "エラー": {"NotEnoughData": "補正の値がない"}
# }
def _predict(
    bundle: ModelBundle,
    features: Features,
    rows: np.ndarray,
    threshold: float,
    bars: np.ndarray | None = None,
    device: str = "auto",
) -> _Predicted:
    x = features.matrix[rows]
    inputs = inputs_for(bundle.direction.kind, x, features.index[rows], bars, device)
    prob_up = bundle.direction.probability_up(inputs)
    low, mid, high = bundle.range.predict(x)
    confidence = range_confidence(mid, bundle.change_calibrate, bundle.median_calibrate)
    # 向きの決め方は、予測のコマンドと同じ関数にそろえる
    combined = combine(features.ts_ms[rows], prob_up, low, mid, high, confidence, threshold)
    size, expected_change = bundle.move.predict(inputs)
    return _Predicted(
        rows,
        prob_up,
        np.fromiter((item.direction for item in combined), np.int8, len(combined)),
        np.fromiter((item.confidence for item in combined), np.float64, len(combined)),
        low,
        high,
        size,
        expected_change,
    )


# {
#   "責務": {"_ece": "上がる確率の較正の誤差(ECE)を返す。行がなければNone"},
#   "引数": {"prob_up": "上がる確率", "up": "上がったか(真偽)"},
#   "戻り値": {"ece": "0以上の値。小さいほど較正されている"}
# }
def _ece(prob_up: np.ndarray, up: np.ndarray) -> float | None:
    return ece(prob_up, up) if len(up) else None


# {
#   "責務": {"_slope": "予測の対数オッズに対する、実際の上げの傾きを返す(1が較正済み)"},
#   "引数": {"prob_up": "上がる確率", "up": "上がったか(真偽)"},
#   "戻り値": {"slope": "傾き。上と下の片方しかなければNone"}
# }
def _slope(prob_up: np.ndarray, up: np.ndarray) -> float | None:
    return slope(prob_up, up) if 0 < int(up.sum()) < len(up) else None


# {
#   "責務": {"_decisions": "評価区間の行ごとの価格と費用と、版の方式の合図の向きを求める"},
#   "処理": [
#     "行ごとに、合図の足の終値とスプレッドから費用を求める",
#     "版の方式で、建てる向きを決める"
#   ],
#   "引数": {"data": "評価区間の足と行ごとの値"},
#   "戻り値": ["行ごとの合図の足の終値", "行ごとの往復の費用", "行ごとの向き(int8の1、-1、0)"],
#   "補足": ["成績の計算と合図の保存で、同じ向きと費用を使います"]
# }
def _decisions(data: _Evaluation) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    predicted = data.predicted
    # 費用は予測の時刻に分かる値だけで求める。合図の足は予測で使う最後の足
    price = data.segment.close[data.positions]
    cost = entry_cost(price, data.segment.spread[data.positions], data.costs)
    sides = decide(
        data.decision,
        predicted.prob_up,
        predicted.size,
        predicted.expected_change,
        cost * data.costs.edge_margin,
    )
    # 指標の発表の前後の行は建てない(設定で使う場合だけ)
    # 比較などで、見送りを持たない形の値も渡されるので、ない場合は使わない
    blackout = getattr(data, "blackout", None)
    if blackout is not None:
        sides = np.where(blackout, 0, sides)
    return price, cost, sides


# {
#   "責務": {"_labels": "設定に合わせて、終値どうしか、上下の壁の正解を作る"},
#   "処理": ["barrierが0なら従来の正解", "正なら、損切りの幅のその倍の壁で作る"],
#   "引数": {
#     "series": "1分足", "index": "予測で使う最後の足の位置", "horizon_min": "時間幅",
#     "rule": "取引日の規則", "market": "fxかcrypto", "atr_multiple": "損切りのATRの倍率",
#     "barrier": "壁の、損切りの幅に対する倍数"
#   },
#   "戻り値": {"labels": "正解"}
# }
def _labels(
    series: Series,
    index: np.ndarray,
    horizon_min: int,
    rule: SessionRule,
    market: str | None,
    atr_multiple: float,
    barrier: float,
) -> Labels:
    if barrier <= 0:
        return make_labels(series, index, horizon_min, rule, market=market)
    stop = stop_widths(series, rule.stop_basis_min(horizon_min), atr_multiple)
    width = stop[index] * rule.stop_scale(horizon_min) * barrier
    return barrier_labels(series, index, horizon_min, width, rule, market=market)


# {
#   "責務": {"event_blackout": "行ごとに、重要な指標の発表の前後で建てない時刻かを返す"},
#   "処理": ["分が0なら使わない", "暦を読み、発表の前後の分の窓に入る時刻をTrueにする"],
#   "引数": {
#     "ts_ms": "予測の時刻", "minutes": "前後の分", "calendar": "暦のCSV", "kinds": "発表の種類"
#   },
#   "戻り値": {"mask": "建てない行はTrue。使わない場合はNone"},
#   "補足": ["時刻が決まっていない発表(日銀)は、日本時間のその日全体を窓にします"]
# }
def event_blackout(
    ts_ms: np.ndarray, minutes: int, calendar: str, kinds: Sequence[str]
) -> np.ndarray | None:
    if minutes <= 0:
        return None
    from fx_trader.events.calendar import event_mask, load_events

    events = load_events(calendar)
    return event_mask(ts_ms, events, minutes, minutes, kinds, unknown_full_day=True)


# {
#   "責務": {"_market_signals": "合図のうち、手法と方式によらない行ごとの値を作る"},
#   "処理": [
#     "予測の時刻と、その日本時間の時を求め、多数決の向きを取り出す",
#     "費用と、合図の足の位置の損切りの幅を取り出し、損切りの幅を倍率で割ってATRにする"
#   ],
#   "引数": {"data": "評価区間の足と行ごとの値", "atr_multiple": "損切りの幅のATRに対する倍率"},
#   "戻り値": {
#     "arrays": "ts_ms、cost、stop_width、atr、hour、voteの、行と同じ長さの配列。ATRがない行はnan"
#   }
# }
def _market_signals(data: _Evaluation, atr_multiple: float) -> dict[str, np.ndarray]:
    _, cost, _ = _decisions(data)
    stop_width = data.stop[data.positions]
    hour = (data.ts_ms // _HOUR_MS + _JST_HOURS) % 24
    return {
        "ts_ms": data.ts_ms,
        "cost": cost,
        "stop_width": stop_width,
        "atr": stop_width / atr_multiple,
        "hour": hour.astype(np.int8),
        "vote": data.votes,
    }


# {
#   "責務": {"_method_signals": "合図のうち、手法と方式で変わる行ごとの値を作る"},
#   "処理": ["版の方式で向きを決め、同じ方式の期待値と、建玉の重みを求める"],
#   "引数": {"data": "手法の予測と方式を入れた、評価区間の足と行ごとの値"},
#   "戻り値": {
#     "arrays": "direction(int8の1、-1、0)、ev(符号付きの価格差の期待値)、weight(建玉の重み)"
#   }
# }
def _method_signals(data: _Evaluation) -> dict[str, np.ndarray]:
    _, _, sides = _decisions(data)
    return {"direction": sides, "ev": _expected(data), "weight": _weights(data)}


# {
#   "責務": {"_expected": "版の方式の期待値を、行ごとに求める"},
#   "処理": ["方式で1つにした期待値を返す"],
#   "引数": {"data": "評価区間の足と行ごとの値"},
#   "戻り値": {"expected": "符号付きの価格差の期待値"}
# }
def _expected(data: _Evaluation) -> np.ndarray:
    predicted = data.predicted
    return method_expected_value(
        data.decision, predicted.prob_up, predicted.size, predicted.expected_change
    )


# {
#   "責務": {"_weights": "行ごとの建玉の重みを、建てる判定と同じ期待値と費用で求める"},
#   "処理": ["費用に余裕の倍率を掛けた値と、方式の期待値から、重みを求める"],
#   "引数": {"data": "評価区間の足と行ごとの値"},
#   "戻り値": {"weight": "行ごとの重み。重み付けを使わない設定では全部1"}
# }
def _weights(data: _Evaluation) -> np.ndarray:
    _, cost, _ = _decisions(data)
    return entry_weight(_expected(data), cost * data.costs.edge_margin, data.costs.edge_weight)


# {
#   "責務": {"_score": "1つの評価区間の、予測と模擬の売買の成績を計算する"},
#   "処理": [
#     "行ごとに、合図の足の終値とスプレッドから費用を求める",
#     "方式で決めた合図と、多数決の合図を、同じ条件で模擬の売買にする。重み付けを使う設定では、",
#     "方式の合図の損益に重みを掛け、重みを使わない場合の成績をunweightedに加える(多数決は重み1)",
#     "1日後は持ち越しの費用を引き、費用の確認の印を成績に加える",
#     "市場が開いた日の全部で日ごとの成績を求め、採用の基準を調べる",
#     "正解がある行で、的中率、Brier、自信の区分、値幅に入った割合を求める",
#     "合図のうち実績が変化なしだった割合と、その合図の取引の損益を求める",
#     "正解がない合図は、変化なしと分けて数える"
#   ],
#   "引数": {"data": "評価区間の足と行ごとの値"},
#   "戻り値": {"results": "記録する成績"}
# }
def _score(data: _Evaluation) -> dict[str, Any]:
    predicted, valid, truth = data.predicted, data.valid, data.truth

    # {
    #   "責務": {"trade": "指定の行の合図を模擬の売買にする"},
    #   "処理": ["向きがある行の合図を渡す"],
    #   "引数": {"mask": "合図にする行はTrue", "direction": "行ごとの向き"},
    #   "戻り値": {"trades": "取引の一覧"}
    # }
    def trade(
        mask: np.ndarray, direction: np.ndarray, weights: np.ndarray | None = None
    ) -> list[Trade]:
        signals = zip(data.positions[mask].tolist(), direction[mask].tolist(), strict=True)
        return simulate(
            data.segment,
            signals,
            horizon_min=data.horizon_min,
            stop=data.stop,
            costs=data.costs,
            rule=data.rule,
            market=data.market,
            carry=data.carry,
            weight=weights,
        )

    price, cost, sides = _decisions(data)
    signal = sides != 0
    weighted = data.costs.edge_weight.enabled
    model_trades = trade(signal, sides, _series_weights(data) if weighted else None)
    vote_trades = trade(data.votes != 0, data.votes)
    model = _trade_results(model_trades, data.rule)
    baseline = _trade_results(vote_trades, data.rule)
    daily = _daily_results(model_trades, data.ts_ms, data.step_min, data.rule)
    cost_rate = cost / price
    cost_rate = cost_rate[np.isfinite(cost_rate)]
    direction_count, share = accuracy(predicted.direction[valid], truth[valid])
    vote_count, vote_share = accuracy(data.votes[valid], truth[valid])
    moved = valid & (truth != 0)
    correct = (predicted.prob_up[moved] >= 0.5) == (truth[moved] > 0)

    # {
    #   "責務": {"pnl_of": "指定の行の合図で建てた取引の損益の割合を返す"},
    #   "処理": ["取引の予測の時刻が、指定の行の時刻にある取引を選ぶ"],
    #   "引数": {"mask": "対象の行はTrue"},
    #   "戻り値": {"pnl": "損益の割合の一覧"}
    # }
    def pnl_of(mask: np.ndarray) -> list[float]:
        times = set(data.ts_ms[mask].tolist())
        # 取引の予測の時刻は、約定の足の開始から遅れの分だけ前
        delay_ms = _DELAY_MIN * MINUTE_MS
        return [item.pnl_rate for item in model_trades if item.entry_ms - delay_ms in times]

    labelled = signal & valid
    unchanged = labelled & (truth == 0)
    unlabelled = signal & ~valid
    pnl, unlabelled_pnl = pnl_of(unchanged), pnl_of(unlabelled)
    signals, unchanged_count = int(labelled.sum()), int(unchanged.sum())
    # 他の時間幅は持ち越さないので、項目を足さない
    held = {"carry_verified": data.carry_verified} if is_day_horizon(data.horizon_min) else {}
    result = held | {
        "rows": len(valid),
        "labelled_rows": int(valid.sum()),
        "direction_count": direction_count,
        "accuracy": share,
        "brier": brier(predicted.prob_up[valid], truth[valid]),
        # 上げ率だけで答える基準より良いか(正なら良い)。基準の0.25との比較より厳しい
        "brier_skill": brier_skill(predicted.prob_up[valid], truth[valid]),
        "calibration": calibration_table(predicted.confidence[moved], correct),
        # 上がる確率の較正の誤差(ECE)と傾き(1が較正済み、1未満は自信過剰)
        "calibration_error": _ece(predicted.prob_up[moved], truth[moved] > 0),
        "calibration_slope": _slope(predicted.prob_up[moved], truth[moved] > 0),
        "selective_accuracy": selective_accuracy(predicted.confidence[moved], correct),
        # 値幅の下側10%と上側90%の予想の、ピンボール損失。範囲の外れ方を測る
        "pinball": {
            "low": pinball_loss(predicted.low[valid], data.change[valid], 0.1),
            "high": pinball_loss(predicted.high[valid], data.change[valid], 0.9),
        },
        "range_coverage": coverage(predicted.low[valid], predicted.high[valid], data.change[valid]),
        "trades": model,
        "baseline": {"direction_count": vote_count, "accuracy": vote_share} | baseline,
        "difference": model["total_pnl_rate"] - baseline["total_pnl_rate"],
        "signals_beyond_cost": int(signal.sum()),
        "mean_cost_rate": float(cost_rate.mean()) if len(cost_rate) else None,
        "daily": daily,
        "criteria": meets_criteria(
            daily,
            baseline["total_pnl_rate"],
            data.win_day_ratio,
            min_traded_day_ratio=data.min_traded_day_ratio,
        ),
        "no_change": {
            "signals": signals,
            "count": unchanged_count,
            "ratio": unchanged_count / signals if signals else None,
            "trades": len(pnl),
            "total_pnl_rate": float(sum(pnl)),
            "mean_pnl_rate": float(sum(pnl)) / len(pnl) if pnl else None,
            "unlabelled_signals": int(unlabelled.sum()),
            "unlabelled_trades": len(unlabelled_pnl),
            "unlabelled_total_pnl_rate": float(sum(unlabelled_pnl)),
        },
    }
    if weighted:
        # 重みを使わない場合は、向きがある合図を全部、重み1で建てる
        flat = trade(signal, sides)
        result["unweighted"] = {
            "trades": _trade_results(flat, data.rule),
            "daily": _daily_results(flat, data.ts_ms, data.step_min, data.rule),
        }
    return result


# {
#   "責務": {"_series_weights": "合図の足の位置ごとの建玉の重みを、区間の位置の配列にする"},
#   "処理": ["区間の全部の位置を1にして、行の合図の足の位置に、行の重みを置く"],
#   "引数": {"data": "評価区間の足と行ごとの値"},
#   "戻り値": {"weight": "区間の位置ごとの重み。simulateのweight"}
# }
def _series_weights(data: _Evaluation) -> np.ndarray:
    weight = np.ones(len(data.segment.ts_ms), dtype=np.float64)
    weight[data.positions] = _weights(data)
    return weight


# {
#   "責務": {"_ShuffleInputs": "シャッフル検定で学習と予測をやり直すための入力を保持する"},
#   "フィールド": {
#     "features": "特徴", "labels": "本物の正解", "folds": "学習できた分割",
#     "valid": "正解がある行の番号", "valid_ts": "その行の予測の時刻",
#     "bars": "足ごとの値の行列", "holdout_ms": "最終確認の境目",
#     "embargo_ms": "区間の間の空き", "test_ms": "検証の長さ"
#   }
# }
@dataclass(frozen=True, eq=False)
class _ShuffleInputs:
    features: Features
    labels: Labels
    folds: list
    valid: np.ndarray
    valid_ts: np.ndarray
    bars: np.ndarray | None
    holdout_ms: int
    embargo_ms: int
    test_ms: int
    pool: Sequence[_Peer] = ()
    symbol_id: int = 0


# {
#   "責務": {"_guarded": "成績に、過学習の関門の基準を足して、採用を決め直す"},
#   "処理": [
#     "日ごとの損益から、試行数の補正と安定性の基準を調べる",
#     "既存の基準と関門の基準を満たす場合だけ、取引数を合わせた乱数売買の分布で調べる",
#     "成績にguardを加え、基準を足して採用を決め直す"
#   ],
#   "引数": {
#     "results": "_scoreの結果。書き換える", "data": "評価区間", "guard": "関門の設定",
#     "trial_count": "試行数", "atr_multiple": "損切りの倍率"
#   },
#   "戻り値": [],
#   "副作用": {"results": "guardを加え、criteriaを置き換える"},
#   "補足": ["乱数売買の候補がない時は、乱数基準を満たさないとし、理由をvaluesに残します"]
# }
def _guarded(
    results: dict[str, Any],
    data: _Evaluation,
    guard: GuardConfig,
    trial_count: int,
    atr_multiple: float,
) -> None:
    daily = [pnl for _, pnl in results["daily"]["daily"]]
    outcome = assess_guard(daily, trial_count, guard)
    if results["criteria"]["adopted"] and guard_passes(outcome) and len(data.ts_ms):
        try:
            dist = random_baseline(
                data.segment,
                horizon_min=data.horizon_min,
                atr_multiple=atr_multiple,
                costs=data.costs,
                step_min=data.step_min,
                rule=data.rule,
                trade_count=results["trades"]["count"],
                window=(int(data.ts_ms[0]), int(data.ts_ms[-1])),
                runs=random_runs_for(trial_count, guard),
                seed=guard.random_seed,
            )
        except ValueError as error:
            outcome["values"]["random_error"] = str(error)
        else:
            apply_random(outcome, results["daily"]["mean"], dist)
    results["guard"] = outcome
    results["criteria"] = merge_criteria(results["criteria"], outcome)


# {
#   "責務": {"_shuffled": "他の基準を満たした手法の組に、ラベルのシャッフル検定の基準を足す"},
#   "処理": [
#     "採用の基準を満たす組がある手法だけ、シャッフルした正解で学習と検証をやり直す",
#     "本物の日の平均損益と比べ、基準を足して採用を決め直す"
#   ],
#   "引数": {
#     "outcomes": "手法と方式の組ごとの結果。書き換える", "evaluation": "本物の評価区間",
#     "config": "予測の設定", "inputs": "やり直しの入力", "methods": "対象の手法",
#     "step_min": "予測の間隔(分)", "rows": "評価の行の番号"
#   },
#   "戻り値": [],
#   "副作用": {"outcomes": "結果のcriteriaとguardとadoptedを置き換える"}
# }
def _shuffled(
    outcomes: list[dict[str, Any]],
    evaluation: _Evaluation,
    config: PredictConfig,
    inputs: _ShuffleInputs,
    methods: Sequence[str],
    step_min: int,
    rows: np.ndarray,
) -> None:
    guard = config.guard
    passed = {item["method"] for item in outcomes if item["results"]["criteria"]["adopted"]}
    chosen = [method for method in methods if method in passed]
    if not chosen:
        return
    block = shuffle_block_rows(evaluation.horizon_min, step_min, guard)
    null: dict[tuple[str, str], list[float]] = {
        (method, decision): [] for method in chosen for decision in DECISIONS
    }
    for run in range(guard.shuffle_runs):
        rng = np.random.default_rng([guard.shuffle_seed, run])
        labels = replace(
            inputs.labels,
            change=shuffle_change(inputs.labels.change, inputs.labels.valid, block, rng),
        )
        # まとめて学ぶ時は、他の銘柄の正解も同じようにシャッフルし、本物の関係を残さない
        mixed = replace(
            inputs,
            pool=[
                replace(peer, change=shuffle_change(peer.change, peer.valid, block, rng))
                for peer in inputs.pool
            ],
        )
        try:
            predicted = _shuffled_predictions(labels, config, mixed, chosen)
        except NotEnoughData:
            continue
        # 分割の行が本物と違う回は、同じ価格で採点できないので使わない
        if any(not np.array_equal(part.rows, rows) for part in predicted.values()):
            continue
        for method, part in predicted.items():
            for decision in DECISIONS:
                scored = _score(replace(evaluation, predicted=part, decision=decision))
                null[method, decision].append(scored["daily"]["mean"])
    for item in outcomes:
        results = item["results"]
        if item["method"] not in chosen or not results["criteria"]["adopted"]:
            continue
        apply_shuffle(
            results["guard"],
            results["daily"]["mean"],
            null[item["method"], item["decision"]],
            guard,
        )
        results["criteria"] = merge_criteria(results["criteria"], results["guard"])
        item["adopted"] = results["criteria"]["adopted"]


# {
#   "責務": {"_shuffled_predictions": "シャッフルした正解で学習し、検証の行の予測をつなぐ"},
#   "処理": [
#     "分割ごとに、学習の行の正解だけをシャッフルしたものにして学習する",
#     "本物と同じ検証の行を予測し、手法ごとにつなぐ"
#   ],
#   "引数": {
#     "labels": "シャッフルした正解", "config": "予測の設定", "inputs": "やり直しの入力",
#     "methods": "学習する手法"
#   },
#   "戻り値": {"predicted": "手法ごとの、つないだ予測"},
#   "エラー": {"NotEnoughData": "学習か補正に上と下の両方がない"}
# }
def _shuffled_predictions(
    labels: Labels, config: PredictConfig, inputs: _ShuffleInputs, methods: Sequence[str]
) -> dict[str, _Predicted]:
    features, parts = inputs.features, {method: [] for method in methods}
    for fold in inputs.folds:
        end = _period_end(int(inputs.valid_ts[fold.test[0]]), inputs.holdout_ms, inputs.test_ms)
        bounds = (end - inputs.test_ms, min(end, inputs.holdout_ms - inputs.embargo_ms))
        test_rows = np.arange(*np.searchsorted(features.ts_ms, bounds))
        bundles = _fit(
            features,
            labels,
            methods,
            inputs.valid[fold.train],
            inputs.valid[fold.calibrate],
            inputs.bars,
            profile=config.model_profile,
            calibration=config.calibration,
            floor_spreads=config.direction_floor_spreads,
            pool=inputs.pool,
            symbol_id=inputs.symbol_id,
        )
        for method, bundle in bundles.items():
            device = bundle.direction.model.device if method == SEQUENCE_METHOD else "cpu"
            parts[method].append(
                _predict(bundle, features, test_rows, config.threshold, inputs.bars, device)
            )
        del bundles
    return {
        method: _Predicted(
            *(
                np.concatenate([getattr(part, field.name) for part in method_parts])
                for field in fields(_Predicted)
            )
        )
        for method, method_parts in parts.items()
    }


# {
#   "責務": {"_daily_results": "市場が開いた日を決めて、日ごとの成績を求める"},
#   "処理": [
#     "評価の行を取引日ごとに数え、予測の時刻で必要な長さ以上ある日を開いた日にする",
#     "開いた日と取引の損益を入れる日を合わせて、日ごとの成績を求める",
#     "どちらにも入らない、行がある取引日の数を加える"
#   ],
#   "引数": {
#     "trades": "取引の一覧", "ts_ms": "評価の行の予測の時刻", "step_min": "予測の間隔(分)"
#   },
#   "戻り値": {"daily": "daily_performanceの結果に、数えなかった取引日の数thin_daysを加えた表"}
# }
def _daily_results(
    trades: Sequence[Trade], ts_ms: np.ndarray, step_min: int, rule: SessionRule = FX_CRYPTO_RULE
) -> dict[str, Any]:
    day_of = partial(_trading_day, rule=rule)
    rows = Counter(day_of(ts) for ts in ts_ms.tolist())
    minimum = _OPEN_DAY_MIN if rule.exchange is None else rule.open_day_min
    open_days = {day for day, count in rows.items() if count * step_min >= minimum}
    daily = daily_performance(trades, day_of, open_days)
    counted = {day for day, _ in daily["daily"]}
    return daily | {"thin_days": len(rows.keys() - counted)}


# {
#   "責務": {"_trade_results": "取引の成績に、合計と取引日ごとの区間を加える"},
#   "処理": [
#     "件数などの要約を作る",
#     "損益率の合計、取引があった日の数、日ごとの平均の90%の区間を求める"
#   ],
#   "引数": {"trades": "取引の一覧"},
#   "戻り値": {"results": "取引の成績。recencyに、直近の窓と減衰つきの指標、日勝率の変化点を含む"},
#   "補足": ["区間の日には、取引のない日を含みません"]
# }
def _trade_results(trades: Sequence[Trade], rule: SessionRule = FX_CRYPTO_RULE) -> dict[str, Any]:
    day_of = partial(_trading_day, rule=rule)
    daily = daily_totals(trades, day_of)
    return trade_summary(trades, day_of) | {
        "total_pnl_rate": float(sum(item.pnl_rate for item in trades)),
        "trading_days": len(daily),
        "daily_interval": bootstrap_interval(daily),
        # 全期間だけでなく、直近(90/180/365日)の窓と減衰つきの日勝率・日平均・日シャープ、変化点
        "recency": recency_report(
            [item.entry_ms for item in trades], [item.pnl_rate for item in trades]
        ),
    }


# {
#   "責務": {"_trading_day": "時刻を、日本時間の7時で区切る取引日の番号にする"},
#   "処理": ["sessionsの取引日の番号を求める"],
#   "引数": {"ts_ms": "UTCのエポックミリ秒", "rule": "取引日の規則。既定はFXと暗号資産"},
#   "戻り値": {"day": "順に並ぶ日の番号"}
# }
def _trading_day(ts_ms: int, rule: SessionRule = FX_CRYPTO_RULE) -> int:
    return int(rule.trading_day(ts_ms))


# {
#   "責務": {"_reason": "例外を、記録する理由の文にする"},
#   "処理": ["例外の種類と内容をつなぐ"],
#   "引数": {"error": "例外"},
#   "戻り値": {"reason": "理由の文"}
# }
def _reason(error: BaseException) -> str:
    return f"{type(error).__name__}: {error}"


# {
#   "責務": {"_plain": "値を、JSONで記録できるPythonの型にする"},
#   "処理": [
#     "表と一覧は中身を変換する",
#     "numpyの値はPythonの型にし、有限でない小数はNoneにする",
#     "知らない型は、記録を失わないように文字列にする"
#   ],
#   "引数": {"value": "変換する値"},
#   "戻り値": {"plain": "変換した値。表のキーは文字列"}
# }
def _plain(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_plain(item) for item in value]
    if isinstance(value, np.ndarray | np.generic):
        return _plain(value.tolist())
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if value is None or isinstance(value, bool | int | str):
        return value
    return str(value)
