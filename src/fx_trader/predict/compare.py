# {
#   "責務": {
#     "predict.compare": "版、決済の方式、建玉の数え方、予想の合算を、模擬の売買で比べる"
#   },
#   "補足": [
#     "注文は送りません",
#     "決済の方式と建玉の数え方は、選ぶ期間だけで選び、確かめる期間で1回だけ模擬します",
#     "版は情報と合図だけを読み、模型を読まないので、特徴の版が違っても比べられます",
#     "最終確認の境目より前に始まる足と、境目より前の気配だけを読みます。期間は使いません",
#     "仮定のスプレッドは、境目より前の気配がそろわなければ、版に保存した表を使います。",
#     "合算の比較は版の表を使わず、その銘柄を理由を残して外します",
#     "合算の比較は、保存した合図の費用と向きを、選ぶ期間の終わりより前の表で作り直します",
#     "合算の比較は、方式、閾値、倍率、予想役の組を選ぶ期間だけで選び、確かめる期間は",
#     "選んだ条件と基準を1回ずつ模擬します",
#     "追加の予想役の長い価格は、銘柄ごとに境目より前だけを読み、使い終えたら捨てます"
#   ]
# }
import json
import sqlite3
import time
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from contextlib import closing
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

from fx_trader.market_hours import Exchange
from fx_trader.models import MINUTE_MS
from fx_trader.predict import meta
from fx_trader.predict.backtest import Costs, InstrumentCarry, Trade, simulate
from fx_trader.predict.config import ADOPT_UNITS, POSITION_MODES, PredictConfig, rate_of
from fx_trader.predict.cot import CotRow, load_cot
from fx_trader.predict.decision import beyond_cost, entry_cost
from fx_trader.predict.evaluate import (
    _OPEN_DAY_MIN,
    ResultNotSaved,
    _assumed_price_type,
    _plain,
    _reason,
    input_for,
)
from fx_trader.predict.features import FEATURE_GROUPS, Features, build_features
from fx_trader.predict.guard import assess_guard, corrected_level, count_trials
from fx_trader.predict.metrics import (
    _REVERSAL_LIMIT,
    _REVERSAL_NAMES,
    booked_days,
    daily_performance,
)
from fx_trader.predict.orchestrate import (
    METHODS,
    ExpertPanel,
    ExtraData,
    _exact_rows,
    as_candidate,
    build_panel,
    combine,
    select_experts,
)
from fx_trader.predict.overfit import pbo
from fx_trader.predict.portfolio import (
    AccountResult,
    Candidate,
    Chosen,
    Options,
    _candidate,
    _chosen_memos,
    _chosen_row,
    _costs,
    _cut,
    _find_bars,
    _open_days,
    _price_problem,
    _split_spread,
    _variants,
    _venue_row,
    _window,
    choose_options,
    confirm_criteria,
    exit_variants,
    load_prices,
    objective,
    periods,
    price_key,
    select_tiers,
    simulate_account,
)
from fx_trader.predict.registry import load_meta, load_signals
from fx_trader.predict.sequence import TorchMissing, require_torch
from fx_trader.predict.series import (
    Series,
    _quote_rows,
    floor_spread,
    load_series,
    venue_spread_table,
)
from fx_trader.predict.sessions import (
    EOD_HORIZON,
    is_day_horizon,
    rule_of,
    trading_day,
    venue_market,
)
from fx_trader.storage import Store
from fx_trader.strategies.runs import (
    DEFAULT_LEVEL,
    RunSettings,
    beats_random,
    random_distribution,
)
from fx_trader.strategies.signals import StrategySettings

# 前と後で同じにする、版の情報の項目
_MATCH_KEYS = ("symbol", "horizon_min", "source", "method", "decision", "holdout_start")
# 版の情報に必要な項目
_META_KEYS = (*_MATCH_KEYS, "step_min", "input", "others", "config")
# 組の前と後で同じにする入力の項目。仮定のスプレッドの表は学習した時のデータなので比べない
_INPUT_MATCH_KEYS = ("source", "symbol", "others")
# 組の前と後で違ってよい設定の項目。比べる対象そのもの
_FREE_SETTING = "feature_groups"
# 学習の後で口座の設定に足した項目。比較の模擬は版の値を使わず、今の設定を使う
_ADDED_PORTFOLIO_KEYS = (
    "trail_start_atr",
    "trail_gap_atr",
    "carry",
    "position_mode",
    "promotion_min_days",
    "promotion_max_days",
)
# 群の採用を判定する時間幅
_GROUP_HORIZONS = (240, EOD_HORIZON)
# 群の採用の判定(ADOPT_UNITSの組)で、後が上回る必要がある組の数
_ADOPT_WINS = 6
# 合算の比較の基準。均等の重みの基準は、合算のequalの二段目なし
BASELINES = ("none", "rule_ma_cross", "rule_rsi", "rule_donchian", "single_model")
# 単独の指標の規則の基準と、名前から取り除くと特徴の列の名前になる接頭
_RULES = BASELINES[1:4]
_RULE_PREFIX = "rule_"
# 均等の重みの基準の条件の名前
_EQUAL_BASELINE = "equal_nometa"
# 段階の口座の条件の名前
_TIERED = "tiered"
# 予想役の組の名前と、合算の条件の名前の末尾。baseは指標まで、extは追加の予想役を含む
_SET_SUFFIXES = {"base": "", "ext": "_ext"}
# 長い価格が必要な追加の予想役
_LONG_PRICE_EXPERTS = ("analog", "cot")
# 長い価格と建玉のファイルの読み込みで、値なしにする誤り
_READ_ERRORS = (ValueError, OSError, sqlite3.Error)
# どの組にも追加の予想役の列がない場合の、組を指標までにした理由
_NO_EXTRA_GROUPS = "追加の予想役の列がある組がありません。追加を含む組の条件は比べません"
# 前と後の差を求める成績の項目
_DIFFERENCE_KEYS = ("mean", "win_day_ratio", "trades", "worst")
# 決済の方式の比較で、条件の中から記録する項目
_METHOD_KEYS = (
    "entry",
    "exit_rule",
    "take_profit_atr",
    "trail_start_atr",
    "trail_gap_atr",
    "day_entry",
)


# {
#   "責務": {"_Version": "比べる版の情報と合図を保持する"},
#   "フィールド": {
#     "name": "版の名前", "meta": "版の情報", "signals": "検証の期間の合図",
#     "groups": "版の追加の特徴の群。版2の版は空"
#   }
# }
@dataclass(frozen=True, eq=False)
class _Version:
    name: str
    meta: dict[str, Any]
    signals: dict[str, np.ndarray]
    groups: tuple[str, ...]

    # {
    #   "責務": {"key": "前と後で同じにする項目の値を返す"},
    #   "処理": ["版の情報から、_MATCH_KEYSの順に取り出す"],
    #   "引数": {},
    #   "戻り値": {"key": "値の組"}
    # }
    @property
    def key(self) -> tuple[Any, ...]:
        return tuple(self.meta[name] for name in _MATCH_KEYS)


# {
#   "責務": {"compare_versions": "前と後の版の組を、検証の期間の重なりで模擬して比べる"},
#   "処理": [
#     "版の情報と合図を読む。模型は読まない",
#     "前の版ごとに、同じ銘柄、時間幅、取得元、手法、方式、境目の後の版を組にする",
#     "組ごとに、両方の合図の最初の時刻の遅い方から、最後の時刻の早い方までを期間にする",
#     "境目より前に始まる足を読み、期間の中の合図を、今の設定の費用で模擬の売買にする",
#     "同じ市場が開いた日の全部で、日ごとの成績を求めて差を作る",
#     "1つの群だけを外した版との組から、群の採用を判定する"
#   ],
#   "引数": {
#     "store": "価格の保存先", "root": "模型の保存先", "config": "予測の設定。費用に使う",
#     "before": "前の版の名前の並び", "after": "後の版の名前の並び"
#   },
#   "戻り値": {
#     "result": {
#       "pairs": "前の版の順の比較の行",
#       "groups": "群ごとの採用の判定",
#       "tried_pairs": "比べた版の組の数",
#       "tried_units": "比べた取得元、銘柄、時間幅の組の数",
#       "tried_groups": "採用を調べた群の数"
#     }
#   },
#   "エラー": {
#     "ValueError": "指定が空、組の不一致か重複、版の内容が不正、期間の重なりか価格がない",
#     "FileNotFoundError": "版か合図がない"
#   },
#   "補足": [
#     "最終確認の期間を使ったとは記録しません",
#     "後の版は、群の違う複数の前の版と組にできます"
#   ]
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
    weight_before: bool = False,
    weight_after: bool = False,
) -> dict[str, Any]:
    if not before or not after:
        raise ValueError("前と後の版を、それぞれ1つ以上指定します")
    loaded: dict[str, _Version] = {}
    for name in (*before, *after):
        if name not in loaded:
            loaded[name] = _read_version(Path(root), name)
    matched = _match([loaded[name] for name in before], [loaded[name] for name in after])
    periods = [_period(old, new) for old, new in matched]
    for _, new in matched:
        venue = new.meta["input"]["source"]
        if venue not in config.fee_rates:
            raise ValueError(f"手数料の設定がありません: {venue}")

    # 同じ価格を使う組を続けて処理して、価格は1つだけ持つ
    keys = [_price_key(new) for _, new in matched]
    pairs: list[dict[str, Any]] = [{}] * len(matched)
    current, series = None, None
    for position in sorted(range(len(matched)), key=lambda item: keys[item]):
        old, new = matched[position]
        if keys[position] != current:
            current = keys[position]
            start_ms = min(
                period[0] for period, key in zip(periods, keys, strict=True) if key == current
            )
            series = _load_prices(store, new, start_ms)
        if not len(series.ts_ms):
            raise ValueError(f"比べる価格がありません: {new.meta['source']} {new.meta['symbol']}")
        pairs[position] = _compare_pair(
            series,
            config,
            old,
            new,
            periods[position],
            _Baseline(store, exchanges, random_runs, seed, (weight_before, weight_after)),
        )

    groups = _group_results(pairs)
    units = {(pair["source"], pair["symbol"], pair["horizon_min"]) for pair in pairs}
    return {
        "pairs": pairs,
        "groups": groups,
        "tried_pairs": len(pairs),
        "tried_units": len(units),
        "tried_groups": len(groups),
    }


# {
#   "責務": {"run_compare": "前と後の版を比べて、試行を1件記録する"},
#   "処理": [
#     "比べて、結果を試行の内容にする",
#     "失敗した場合は理由を内容にする。中断は記録した後で伝える",
#     "試行を保存する"
#   ],
#   "引数": {
#     "store": "価格と試行の保存先", "root": "模型の保存先", "config": "予測の設定",
#     "before": "前の版の名前の並び", "after": "後の版の名前の並び",
#     "now_ms": "現在のUTCエポックミリ秒"
#   },
#   "戻り値": {"record": "記録した試行の内容"},
#   "副作用": {"データベース": "kind=compareの試行を1件保存する"},
#   "エラー": {
#     "KeyboardInterrupt": "中断した場合。試行は記録する",
#     "ResultNotSaved": "試行を保存できない。保存していない内容を持つ"
#   }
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
    weight_before: bool = False,
    weight_after: bool = False,
    kind: str = "compare",
) -> dict[str, Any]:
    record: dict[str, Any] = {
        "kind": kind,
        "status": "ok",
        "reason": None,
        "before": list(before),
        "after": list(after),
        "now_ms": now_ms,
        "costs": {
            "fee_rates": config.fee_rates,
            "slippage_spreads": config.slippage_spreads,
        },
    }
    if random_runs > 0:
        record |= {"random_runs": random_runs, "weight_before": weight_before}
        record["weight_after"] = weight_after
    return _recorded(
        store,
        record,
        lambda: _with_count(
            compare_versions(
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
        ),
    )


# {
#   "責務": {"_with_count": "比べた結果に、組の数 pair_count を足す"},
#   "引数": {"result": "compare_versionsの結果"},
#   "戻り値": {"result": "pair_countを足した結果"}
# }
def _with_count(result: dict[str, Any]) -> dict[str, Any]:
    return result | {"pair_count": len(result["pairs"])}


# {
#   "責務": {"compare_exits": "版ごとに4つの決済の方式を比べて、1つを選んで判定する"},
#   "処理": [
#     "版の合図と、最終確認の境目より前の価格を読む",
#     "版ごとに、成行の持ち切り、利益確定、追いかける決済、予想し直しを、同じ選ぶ期間の",
#     "判定の口座で模擬する",
#     "組み合わせの目的の順で最も良い方式と幅を選ぶ。同じなら先の方式",
#     "選んだ方式だけを、確かめる期間で1回模擬する"
#   ],
#   "引数": {
#     "store": "価格の保存先", "root": "模型の保存先", "config": "予測の設定",
#     "versions": "比べる版の名前の並び"
#   },
#   "戻り値": {
#     "result": {
#       "periods": "開始、境目、終了の時刻",
#       "compared": "版ごとの、方式の成績の一覧、選んだ方式、確かめる期間の成績",
#       "tried_conditions": "試した版と方式と幅の組の数",
#       "carry_verified": "1日後の版がある場合の、持ち越しの費用の確認の印"
#     }
#   },
#   "エラー": {
#     "ValueError": "指定が空か重複、版の内容が不正、手数料の設定、合図、価格のどれかがない",
#     "FileNotFoundError": "版か合図がない"
#   },
#   "補足": ["最終確認の期間は読まず、使ったとも記録しません"]
# }
def compare_exits(
    store: Store, root: Path, config: PredictConfig, versions: Sequence[str]
) -> dict[str, Any]:
    found, (start_ms, split_ms, end_ms), prices = _method_data(store, root, config, versions)
    rows = []
    tried = 0
    for candidate in found:
        # 同じ版の方式の間だけ、取引の結果を使い回す
        cache: dict = {}
        measured = []
        best: tuple[tuple, int, Options] | None = None
        for options in exit_variants(config):
            chosen = [Chosen(candidate, options)]
            account = simulate_account(chosen, prices, start_ms, split_ms, config, cache=cache)
            key = objective(account.daily, config)
            if best is None or key > best[0]:
                best = (key, len(measured), options)
            measured.append(_method_row(options, account))
        _, number, options = best
        confirm = simulate_account([Chosen(candidate, options)], prices, split_ms, end_ms, config)
        tried += len(measured)
        rows.append(
            _venue_row(candidate)
            | {
                "variants": measured,
                "chosen": measured[number],
                "confirm": _method_row(options, confirm),
            }
        )
    return {
        "periods": {"start_ms": start_ms, "split_ms": split_ms, "end_ms": end_ms},
        "compared": rows,
        "tried_conditions": tried,
    } | _carry_mark(found, config)


# {
#   "責務": {"compare_positions": "2つの建玉の数え方を同じ版と条件で比べて、1つを選んで判定する"},
#   "処理": [
#     "版の合図と、最終確認の境目より前の価格を読む",
#     "版ごとの条件を、組み合わせと同じ決め方で、選ぶ期間で切った価格から決める",
#     "全部の版を1つの判定の口座に入れて、同じ選ぶ期間で2つの数え方を模擬する",
#     "組み合わせの目的の順で上回る数え方を選ぶ。同じならsymbol",
#     "選んだ数え方だけを、確かめる期間で1回模擬する"
#   ],
#   "引数": {
#     "store": "価格の保存先", "root": "模型の保存先", "config": "予測の設定",
#     "versions": "使う版の名前の並び"
#   },
#   "戻り値": {
#     "result": {
#       "periods": "開始、境目、終了の時刻", "compared": "版と決めた条件",
#       "modes": "数え方ごとの、選ぶ期間の成績と反対の向きの割合",
#       "chosen_mode": "選んだ数え方", "confirm": "選んだ数え方の、確かめる期間の成績",
#       "tried_conditions": "試した版の条件と数え方の数",
#       "carry_verified": "1日後の版がある場合の、持ち越しの費用の確認の印"
#     }
#   },
#   "エラー": {
#     "ValueError": "指定が空か重複、版の内容が不正、手数料の設定、合図、価格のどれかがない",
#     "FileNotFoundError": "版か合図がない"
#   },
#   "補足": ["設定ファイルは書き換えません"]
# }
def compare_positions(
    store: Store, root: Path, config: PredictConfig, versions: Sequence[str]
) -> dict[str, Any]:
    found, (start_ms, split_ms, end_ms), prices = _method_data(store, root, config, versions)
    # 条件を決める時は、円に直す値も境目より前に終わる足だけにする
    cut_prices = {key: _cut(series, split_ms) for key, series in prices.items()}
    chosen = []
    tried = len(POSITION_MODES)
    for candidate in found:
        series = cut_prices[price_key(candidate.venue, candidate.venue_symbol)]
        mask = _window(candidate, start_ms, split_ms)
        options = choose_options(candidate, series, mask, config, prices=cut_prices, cache={})
        chosen.append(Chosen(candidate, options))
        tried += len(_variants(candidate, config))
    modes: dict[str, dict[str, Any]] = {}
    best: tuple[tuple, str] | None = None
    for mode in POSITION_MODES:
        account = simulate_account(chosen, prices, start_ms, split_ms, config, position_mode=mode)
        modes[mode] = _mode_row(account)
        key = objective(account.daily, config)
        if best is None or key > best[0]:
            best = (key, mode)
    selected = best[1]
    confirm = simulate_account(chosen, prices, split_ms, end_ms, config, position_mode=selected)
    return {
        "periods": {"start_ms": start_ms, "split_ms": split_ms, "end_ms": end_ms},
        "compared": [_venue_row(item.candidate) | asdict(item.options) for item in chosen],
        "modes": modes,
        "chosen_mode": selected,
        "confirm": {"position_mode": selected} | _mode_row(confirm),
        "tried_conditions": tried,
    } | _carry_mark(found, config)


# {
#   "責務": {"run_compare_exits": "決済の方式を比べて、試行を1件記録する"},
#   "処理": ["compare_exitsを呼んで、結果か失敗の理由を試行にする"],
#   "引数": {
#     "store": "価格と試行の保存先", "root": "模型の保存先", "config": "予測の設定",
#     "versions": "版の名前の並び", "now_ms": "現在のUTCエポックミリ秒"
#   },
#   "戻り値": {"record": "記録した試行の内容"},
#   "副作用": {"データベース": "kind=compare_exitsの試行を1件保存する"},
#   "エラー": {
#     "KeyboardInterrupt": "中断した場合。試行は記録する",
#     "ResultNotSaved": "試行を保存できない。保存していない内容を持つ"
#   }
# }
def run_compare_exits(
    store: Store, root: Path, config: PredictConfig, versions: Sequence[str], now_ms: int
) -> dict[str, Any]:
    record = _method_record("compare_exits", config, versions, now_ms)
    return _recorded(store, record, lambda: compare_exits(store, root, config, versions))


# {
#   "責務": {"run_compare_positions": "建玉の数え方を比べて、試行を1件記録する"},
#   "処理": ["compare_positionsを呼んで、結果か失敗の理由を試行にする"],
#   "引数": {
#     "store": "価格と試行の保存先", "root": "模型の保存先", "config": "予測の設定",
#     "versions": "版の名前の並び", "now_ms": "現在のUTCエポックミリ秒"
#   },
#   "戻り値": {"record": "記録した試行の内容"},
#   "副作用": {"データベース": "kind=compare_positionsの試行を1件保存する"},
#   "エラー": {
#     "KeyboardInterrupt": "中断した場合。試行は記録する",
#     "ResultNotSaved": "試行を保存できない。保存していない内容を持つ"
#   }
# }
def run_compare_positions(
    store: Store, root: Path, config: PredictConfig, versions: Sequence[str], now_ms: int
) -> dict[str, Any]:
    record = _method_record("compare_positions", config, versions, now_ms)
    return _recorded(store, record, lambda: compare_positions(store, root, config, versions))


# {
#   "責務": {"_method_record": "方式の比較の試行の、始めの内容を作る"},
#   "処理": ["種類、版、時刻、使う費用と口座の設定を入れる"],
#   "引数": {
#     "kind": "試行の種類", "config": "予測の設定", "versions": "版の名前の並び",
#     "now_ms": "現在のUTCエポックミリ秒"
#   },
#   "戻り値": {"record": "試行の内容"}
# }
def _method_record(
    kind: str, config: PredictConfig, versions: Sequence[str], now_ms: int
) -> dict[str, Any]:
    return {
        "kind": kind,
        "status": "ok",
        "reason": None,
        "versions": list(versions),
        "now_ms": now_ms,
        "costs": {
            "fee_rates": config.fee_rates,
            "slippage_spreads": config.slippage_spreads,
        },
        "config": asdict(config.portfolio),
        "adopt_win_day_ratio": config.adopt_win_day_ratio,
    }


# {
#   "責務": {"_recorded": "比較を実行して、試行を1件記録する"},
#   "処理": [
#     "比較の結果を試行の内容に足す",
#     "失敗した場合は理由を内容にする。中断は記録した後で伝える",
#     "試行を保存する"
#   ],
#   "引数": {"store": "試行の保存先", "record": "始めの内容", "compute": "比較をする関数"},
#   "戻り値": {"record": "記録した試行の内容"},
#   "副作用": {"データベース": "試行を1件保存する"},
#   "エラー": {
#     "KeyboardInterrupt": "中断した場合。試行は記録する",
#     "ResultNotSaved": "試行を保存できない。保存していない内容を持つ"
#   }
# }
def _recorded(
    store: Store, record: dict[str, Any], compute: Callable[[], dict[str, Any]]
) -> dict[str, Any]:
    started = time.monotonic()
    failure = None
    try:
        record |= compute()
    except BaseException as error:
        failure = error
        record |= {"status": "failed", "reason": _reason(error)}
    record["elapsed_seconds"] = time.monotonic() - started
    record = _plain(record)
    try:
        store.save_trial(record)
    except Exception as error:
        raise ResultNotSaved(f"比較の試行を保存できません: {_reason(error)}", [record]) from error
    if failure is not None and not isinstance(failure, Exception):
        raise failure
    return record


# {
#   "責務": {"_method_data": "方式の比較に使う版、期間、価格を読む"},
#   "処理": [
#     "_method_versionsで、一番早い最終確認の境目より前の合図を持つ版を読む",
#     "全部の版の合図の期間を、組み合わせと同じ割合で選ぶ期間と確かめる期間に分ける",
#     "境目より前の価格を読む"
#   ],
#   "引数": {
#     "store": "価格の保存先", "root": "模型の保存先", "config": "予測の設定",
#     "versions": "版の名前の並び"
#   },
#   "戻り値": ["版", "(開始, 境目, 終了)の時刻", "価格の対応表"],
#   "エラー": {
#     "ValueError": "指定が空か重複、版の内容が不正、手数料の設定、合図、価格のどれかがない",
#     "FileNotFoundError": "版か合図がない"
#   }
# }
def _method_data(
    store: Store, root: Path, config: PredictConfig, versions: Sequence[str]
) -> tuple[list[Candidate], tuple[int, int, int], dict[str, Series]]:
    found = _method_versions(root, config, versions)
    split = periods(found, config.portfolio.select_share)
    prices = load_prices(store, found, config, split[1])
    for candidate in found:
        if not len(prices[price_key(candidate.venue, candidate.venue_symbol)].ts_ms):
            raise ValueError(f"比べる価格がありません: {candidate.version}")
    return found, split, prices


# {
#   "責務": {"_method_versions": "比べる版を読み、全部の版で一番早い境目より前の合図にする"},
#   "処理": [
#     "版の情報と合図を読む。模型は読まない",
#     "全部の版で一番早い最終確認の境目より前の合図だけにして、境目もその値にする",
#     "除く版の指定があれば、理由を残して外す。境目は外す版も含めて決める"
#   ],
#   "引数": {
#     "root": "模型の保存先", "config": "予測の設定", "versions": "版の名前の並び",
#     "excluded": "除く版の名前と理由の対応。Noneは除かない",
#     "dropped": "外した版と理由を足す一覧。除く版の指定と一緒に渡す"
#   },
#   "戻り値": {"found": "指定の順の、残した版"},
#   "副作用": {"dropped": "外した版を書き足す"},
#   "エラー": {
#     "ValueError": "指定が空か重複、版の内容が不正、手数料の設定か合図がない",
#     "FileNotFoundError": "版か合図がない"
#   }
# }
def _method_versions(
    root: Path,
    config: PredictConfig,
    versions: Sequence[str],
    *,
    excluded: Mapping[str, str] | None = None,
    dropped: list[dict[str, Any]] | None = None,
) -> list[Candidate]:
    if not versions or len(set(versions)) != len(versions):
        raise ValueError("版は、重複なしで1つ以上指定します")
    loaded = []
    for name in versions:
        meta = load_meta(Path(root), name)
        trial = {"version": name, "id": 0}
        trial |= {key: meta.get(key) for key in ("method", "decision")}
        loaded.append(_candidate(Path(root), trial))
    for candidate in loaded:
        if candidate.venue not in config.fee_rates:
            raise ValueError(f"手数料の設定がありません: {candidate.venue}")
    # 版ごとの境目が違っても、どの版の最終確認の期間も使わない
    holdout_ms = min(candidate.holdout_ms for candidate in loaded)
    found = []
    for candidate in loaded:
        if excluded and candidate.version in excluded:
            dropped.append(_venue_row(candidate) | {"reason": excluded[candidate.version]})
            continue
        before = candidate.signals["ts_ms"] < holdout_ms
        if not before.any():
            raise ValueError(f"最終確認の境目より前の合図がありません: {candidate.version}")
        signals = {key: values[before] for key, values in candidate.signals.items()}
        found.append(replace(candidate, signals=signals, holdout_ms=holdout_ms))
    return found


# {
#   "責務": {
#     "_holdout_spread_versions": "最終確認の期間の気配を含み得る表で学習した版を調べる"
#   },
#   "処理": [
#     "学習の試行から、spread_table_includes_holdoutがTrueのものを選ぶ",
#     "試行の版の名前を集める。版を保存した後に失敗した試行は、版の一覧を使う"
#   ],
#   "引数": {"store": "試行の保存先"},
#   "戻り値": {"excluded": "版の名前と、外す理由の対応"},
#   "補足": [
#     "合図の費用は合算の比較で作り直しますが、模型の特徴は学習の時の表を使うので、",
#     "後から表を直しても期待値は直りません",
#     "学習の試行がない版と、印がない版は対象にしません"
#   ]
# }
def _holdout_spread_versions(store: Store) -> dict[str, str]:
    reason = (
        "学習の仮定のスプレッドの表が、最終確認の期間の気配を含み得ます"
        "(spread_table_includes_holdout)。模型の特徴に使われています"
    )
    excluded = {}
    for trial in store.trials():
        if trial.get("kind") != "train" or not trial.get("spread_table_includes_holdout"):
            continue
        for name in (trial.get("version"), *(trial.get("versions") or ())):
            if name:
                excluded[name] = reason
    return excluded


# {
#   "責務": {"compare_orchestration": "予想の合算と基準を同じ口座で比べ、1つを選んで判定する"},
#   "処理": [
#     "追加の予想役があれば、重い処理の前に準備(PyTorch、建玉のファイル、長い価格)を確かめ、",
#     "不足があれば全部を挙げて失敗にする。allow_missing_extrasなら値なしにして続ける",
#     "版を読み、学習の表が最終確認の期間の気配を含み得る版、組の中で予測の間隔が違う版、",
#     "価格がそろわない版を理由を残して外す",
#     "残した版の費用と向きを、選ぶ期間の終わりより前の表で作り直す",
#     "追加の予想役があれば、建玉のファイルを1回読む",
#     "組(取引先、銘柄、時間幅)を1つずつ処理する。追加の予想役があれば、長い価格を",
#     "銘柄ごとに境目より前だけ読む(同じ銘柄が続く間は使い回し、変われば捨てる)。",
#     "表、特徴、規則と、予想役の組ごとの合算の候補を作り、",
#     "選ぶ期間の価格だけで条件を決め、版を1つだけ使う場合の一番良い版を選ぶ",
#     "全部の組を1つの判定の口座に入れて、基準と合算の条件を選ぶ期間で模擬する",
#     "合算の条件(両方の予想役の組)の中から目的の順で1つを選び、",
#     "選ぶ期間の成績の段階の表で段階の口座を模擬する",
#     "均等の基準は、選んだ条件の予想役の組の均等の二段目なしにする",
#     "どの組にも追加の予想役の列がなければ、追加を含む組の条件と試した数を除く",
#     "選ぶ期間の日ごとの損益から、偶然の確率を、全部の条件と合算の条件だけの2通りで求める",
#     "確かめる期間の使用の印を付けてから、選んだ条件、段階の口座、基準を、",
#     "確かめる期間で1回ずつ模擬して、採用を判定する",
#     "区切りごとに時間の上限を調べる"
#   ],
#   "引数": {
#     "store": "価格の保存先", "root": "模型の保存先", "config": "予測の設定",
#     "versions": "比べる版の名前の並び",
#     "partial": "失敗した場合も記録する、途中までの内容を書き足す表。Noneは使わない",
#     "allow_missing_extras": "追加の予想役の準備の不足を、失敗にせず値なしにして続ける印"
#   },
#   "戻り値": {
#     "result": {
#       "periods": "開始、境目、終了の時刻", "dropped": "外した版と理由",
#       "spread_fallbacks": "境目より前の気配が足りず、版の表を使う必要があった価格",
#       "spread_table_includes_confirm": "価格の読み込みに版の表は使わないので常にFalse",
#       "cost_source": "合図の費用の出所。選ぶ期間の表で作り直したsplit",
#       "direction_changed_rows": "作り直しで向きが変わった、残した版の合図の行の数",
#       "groups": "組と、版を1つだけ使う場合の版", "version_trials": "版ごとの試し",
#       "conditions": "条件ごとの選ぶ期間と確かめる期間の成績", "selected": "選んだ条件",
#       "chosen": "選んだ条件の版と条件", "tiers": "版ごとの段階の表",
#       "overfit": "_overfit_resultの結果", "differences": "選んだ条件と基準の1日の平均の差",
#       "confirm_started": "確かめる期間の模擬を始めた場合はTrue",
#       "criteria": "採用の条件ごとの判定", "adopted": "採用の印",
#       "condition_count": "比べた条件の数(基準4、版の数、合算×組の数、段階)",
#       "option_trials": "choose_optionsで試した条件の数の合計",
#       "tried_conditions": "2つの数の合計",
#       "expert_sets": "比べた予想役の組の名前", "selected_set": "選んだ条件の予想役の組",
#       "expert_sets_reason": "追加を含む組を除いた理由。除かなければ項目なし",
#       "allow_missing_extras": "準備の不足を許した印"
#     }
#   },
#   "副作用": {"partial": "途中までの内容を書き足す"},
#   "エラー": {
#     "ValueError": "版の指定の不備、使える版がない、表が上限超え、追加の予想役の準備の不足",
#     "TimeoutError": "time_limit_minutesを超えた",
#     "FileNotFoundError": "版か合図がない"
#   },
#   "補足": [
#     "最終確認の期間は読まず、使ったとも記録しません。設定ファイルは書き換えません",
#     "版の学習の仮定のスプレッドの表は、確かめる期間の気配を含み得ます。合図の費用と",
#     "向きは作り直しますが、模型の特徴、期待値、損切りの幅、ATRは学習の時のままです",
#     "時間の上限は区切りの間で調べるので、1つの処理の途中では止まりません"
#   ]
# }
def compare_orchestration(
    store: Store,
    root: Path,
    config: PredictConfig,
    versions: Sequence[str],
    *,
    partial: dict[str, Any] | None = None,
    allow_missing_extras: bool = False,
) -> dict[str, Any]:
    settings = config.orchestration
    check = _deadline(settings.time_limit_minutes)
    result: dict[str, Any] = {} if partial is None else partial
    result |= {"condition_count": 0, "option_trials": 0, "tried_conditions": 0}
    result["confirm_started"] = False
    result["allow_missing_extras"] = allow_missing_extras
    sets = ["base", "ext"] if settings.extra_experts else ["base"]
    result["expert_sets"] = sets
    if settings.extra_experts and not allow_missing_extras:
        problems = _preflight(store, root, config, versions)
        if problems:
            raise ValueError(
                "追加の予想役の準備がそろいません: "
                + " / ".join(problems)
                + "。--allow-missing-extras で値なしにして続けられます"
            )

    # {
    #   "責務": {"tried": "試した数を足す"},
    #   "処理": ["指定の項目と合計に足す"],
    #   "引数": {"key": "condition_countかoption_trials", "count": "足す数"},
    #   "戻り値": [],
    #   "副作用": {"result": "試した数を足す"}
    # }
    def tried(key: str, count: int) -> None:
        result[key] += count
        result["tried_conditions"] += count

    found, (start_ms, split_ms, end_ms), prices = _orchestration_data(
        store, root, config, versions, result, check=check
    )
    result["periods"] = {"start_ms": start_ms, "split_ms": split_ms, "end_ms": end_ms}
    result |= _carry_mark(found, config)
    check("価格の読み込み")
    # 条件を決める時は、円に直す値も境目より前に終わる足だけにする
    cut_prices = {key: _cut(series, split_ms) for key, series in prices.items()}
    mode = config.portfolio.position_mode
    combined_names = [
        name + _SET_SUFFIXES[kind]
        for kind in sets
        for method in METHODS
        for name, _ in _gates(method, config)
    ]
    cot_rows, cot_reason = _cot_data(settings) if "cot" in settings.extra_experts else (None, "")
    # 長い価格は1銘柄分だけ持ち、銘柄が変われば捨てる
    long_cache: dict[str, Any] = {}
    # 追加を含む組の候補で試した条件の数と、追加の予想役の列がある組の有無
    ext_trials = 0
    any_extra = False
    # 条件ごとの、組を順に足す版と条件
    items: dict[str, list[Chosen]] = {name: [] for name in (*BASELINES, *combined_names)}
    select_days: set[int] = set()
    confirm_days: set[int] = set()
    # 決めた条件の取引の結果。後の模擬で使い回す
    kept: dict = {}
    group_rows: list[dict[str, Any]] = []
    version_rows: list[dict[str, Any]] = []
    # 版ごとの試しは数が多いので、日ごとの成績だけを残す
    version_days: list[list] = []
    result |= {"groups": group_rows, "version_trials": version_rows}

    for key, members in _grouped(found).items():
        check(f"組の開始 {key}")
        price = price_key(*key[:2])
        series, cut = prices[price], cut_prices[price]
        extra = None
        if settings.extra_experts:
            extra = _extra_data(store, settings, members[0], cot_rows, cot_reason, long_cache)
            check(f"長い価格の読み込み {key}")
        rows, built, extra_row = _group_candidates(members, series, config, check, extra, split_ms)
        del extra
        any_extra = any_extra or bool(extra_row.get("extra", {}).get("experts"))
        window = _window(rows, start_ms, split_ms)
        group_days = _open_days(rows, window)
        select_days |= group_days
        confirm_days |= _open_days(rows, _window(rows, split_ms, end_ms))
        cache: dict = {}

        # {
        #   "責務": {"choose": "候補の条件を、選ぶ期間だけで決めて、試した数を足す"},
        #   "処理": ["時間の上限を調べ、choose_optionsで決める"],
        #   "引数": {
        #     "candidate": "版か合算の候補", "bars": "選ぶ期間で切った入力の足",
        #     "memo": "組の取引の結果の使い回しの表"
        #   },
        #   "戻り値": {"item": "版と条件"},
        #   "副作用": {"result": "試した条件の数を足す", "memo": "取引の結果を足す"}
        # }
        def choose(candidate: Candidate, bars: Series = cut, memo: dict = cache) -> Chosen:
            nonlocal ext_trials
            check(f"条件の決定 {candidate.version}")
            mask = _window(candidate, start_ms, split_ms)
            options = choose_options(candidate, bars, mask, config, prices=cut_prices, cache=memo)
            count = len(_variants(candidate, config))
            tried("option_trials", count)
            if candidate.method.endswith(_SET_SUFFIXES["ext"]):
                ext_trials += count
            return Chosen(candidate, options)

        here = []
        for name, candidate in built.items():
            here.append(choose(candidate))
            items[name].append(here[-1])
        best: tuple[tuple, Chosen] | None = None
        for candidate in members:
            item = choose(candidate)
            account = simulate_account(
                [item],
                prices,
                start_ms,
                split_ms,
                config,
                open_days=group_days,
                cache=cache,
                position_mode=mode,
            )
            tried("condition_count", 1)
            version_days.append(account.daily["daily"])
            version_rows.append(_chosen_row(item) | {"select": _condition_stats(account)})
            goal = objective(account.daily, config)
            if best is None or goal > best[0]:
                best = (goal, item)
        items["single_model"].append(best[1])
        here.append(best[1])
        group_rows.append(
            dict(zip(("venue", "venue_symbol", "horizon_min"), key, strict=True))
            | {
                "step_min": rows.step_min,
                "versions": [candidate.version for candidate in members],
                "single_version": best[1].candidate.version,
            }
            | extra_row
        )
        # 試しただけの条件の取引の結果は、組ごとに捨てる
        kept.update(_chosen_memos(cache, here, config))
        cache.clear()
    long_cache.clear()
    if "ext" in sets and not any_extra:
        # 追加を含む組が指標までの組と同じなので、条件、試した数、偶然の確率の列から除く
        ext_names = {name for name in combined_names if name.endswith(_SET_SUFFIXES["ext"])}
        combined_names = [name for name in combined_names if name not in ext_names]
        items = {name: chosen for name, chosen in items.items() if name not in ext_names}
        result["option_trials"] -= ext_trials
        result["tried_conditions"] -= ext_trials
        sets = ["base"]
        result["expert_sets"] = sets
        result["expert_sets_reason"] = _NO_EXTRA_GROUPS

    selected_accounts: dict[str, AccountResult] = {}
    for name, chosen in items.items():
        check(f"選ぶ期間の模擬 {name}")
        account = simulate_account(
            chosen,
            prices,
            start_ms,
            split_ms,
            config,
            open_days=select_days,
            cache=kept,
            position_mode=mode,
        )
        # 建玉の記録は成績に使わないので、持ち続けない
        selected_accounts[name] = replace(account, positions=[], versions=[])
        # 版を1つだけ使う基準は、版ごとの試しで数えた
        if name != "single_model":
            tried("condition_count", 1)
    # 同じなら先の条件(均等、二段目なし)にする
    selected = max(
        combined_names, key=lambda name: objective(selected_accounts[name].daily, config)
    )
    check("段階の表")
    tiered_items = [
        replace(
            item,
            tiers=select_tiers(
                item,
                prices[price_key(item.candidate.venue, item.candidate.venue_symbol)],
                start_ms,
                split_ms,
                config,
                cache=kept,
            ),
        )
        for item in items[selected]
    ]
    selected_accounts[_TIERED] = simulate_account(
        tiered_items,
        prices,
        start_ms,
        split_ms,
        config,
        open_days=select_days,
        cache=kept,
        position_mode=mode,
        tiered=True,
    )
    tried("condition_count", 1)
    result["selected"] = selected
    selected_set = "ext" if "ext" in sets and selected.endswith(_SET_SUFFIXES["ext"]) else "base"
    result["selected_set"] = selected_set
    result["chosen"] = [_chosen_row(item) for item in items[selected]]
    result["tiers"] = [_venue_row(item.candidate) | {"table": item.tiers} for item in tiered_items]
    # 均等の基準は、選んだ条件と同じ予想役の組で作った均等の合算
    baseline_names = (*BASELINES, _EQUAL_BASELINE + _SET_SUFFIXES[selected_set])

    # {
    #   "責務": {"condition_rows": "条件ごとの成績の行を作る"},
    #   "処理": ["選ぶ期間の成績と、確かめる期間を模擬した条件の成績を並べる"],
    #   "引数": {"confirmed": "条件ごとの確かめる期間の模擬の結果"},
    #   "戻り値": {"rows": "条件の順の行"}
    # }
    def condition_rows(confirmed: Mapping[str, AccountResult]) -> list[dict[str, Any]]:
        return [
            {
                "name": name,
                "baseline": name in baseline_names,
                "select": _condition_stats(selected_accounts[name]),
                "confirm": _condition_stats(confirmed[name]) if name in confirmed else None,
            }
            for name in (*items, _TIERED)
        ]

    result["conditions"] = condition_rows({})
    check("偶然の確率")
    daily = _daily_matrix(
        [account.daily["daily"] for account in selected_accounts.values()] + version_days
    )
    # 表の列は、口座の順の後に版ごとの試し
    accounts = list(selected_accounts)
    result["overfit"] = _overfit_result(
        daily, [accounts.index(name) for name in combined_names], config
    )
    kept.clear()

    confirmed: dict[str, AccountResult] = {}
    shared: dict = {}
    for name in dict.fromkeys((*baseline_names, selected, _TIERED)):
        check(f"確かめる期間の模擬 {name}")
        # 途中で失敗しても、確かめる期間を使ったことを記録に残す
        result["confirm_started"] = True
        confirmed[name] = simulate_account(
            tiered_items if name == _TIERED else items[name],
            prices,
            split_ms,
            end_ms,
            config,
            open_days=confirm_days,
            cache=shared,
            position_mode=mode,
            tiered=name == _TIERED,
        )
    check("確かめる期間の模擬の後")
    judged = _adoption(
        confirmed, selected, baseline_names, result["overfit"], config, int(daily.shape[1])
    )
    result["conditions"] = condition_rows(confirmed)
    result |= judged
    return result


# {
#   "責務": {"run_compare_orchestration": "予想の合算を比べて、試行を1件記録する"},
#   "処理": [
#     "compare_orchestrationを呼んで、結果か失敗の理由を試行にする",
#     "失敗した場合は、途中までの試した数と外した版を残し、不採用にする"
#   ],
#   "引数": {
#     "store": "価格と試行の保存先", "root": "模型の保存先", "config": "予測の設定",
#     "versions": "版の名前の並び", "now_ms": "現在のUTCエポックミリ秒",
#     "allow_missing_extras": "追加の予想役の準備の不足を、値なしにして続ける印"
#   },
#   "戻り値": {"record": "記録した試行"},
#   "副作用": {"データベース": "kind=compare_orchestrationの試行を1件保存する"},
#   "エラー": {
#     "KeyboardInterrupt": "中断した場合。試行は記録する",
#     "ResultNotSaved": "試行を保存できない。保存していない内容を持つ"
#   }
# }
def run_compare_orchestration(
    store: Store,
    root: Path,
    config: PredictConfig,
    versions: Sequence[str],
    now_ms: int,
    *,
    allow_missing_extras: bool = False,
) -> dict[str, Any]:
    record = _method_record("compare_orchestration", config, versions, now_ms)
    record |= {"orchestration": asdict(config.orchestration), "adopted": False}
    record["allow_missing_extras"] = allow_missing_extras

    # {
    #   "責務": {"compute": "合算を比べて、失敗した場合は途中までの内容を記録に入れる"},
    #   "処理": ["比べる。例外は内容を入れた後で伝える"],
    #   "引数": {},
    #   "戻り値": {"result": "比較の結果"}
    # }
    def compute() -> dict[str, Any]:
        partial: dict[str, Any] = {}
        try:
            return compare_orchestration(
                store,
                root,
                config,
                versions,
                partial=partial,
                allow_missing_extras=allow_missing_extras,
            )
        except BaseException:
            record.update(partial)
            raise

    return _recorded(store, record, compute)


# {
#   "責務": {"_deadline": "時間の上限を超えたら失敗にする関数を作る"},
#   "処理": ["今から上限の分だけ後の時刻を覚え、呼ばれた時に超えていれば例外にする"],
#   "引数": {"minutes": "時間の上限(分)"},
#   "戻り値": {"check": "処理の区切りの名前を受け取り、超えていれば例外にする関数"}
# }
def _deadline(minutes: int) -> Callable[[str], None]:
    end = time.monotonic() + minutes * 60

    # {
    #   "責務": {"check": "時間の上限を超えていないか調べる"},
    #   "処理": ["今の時刻を上限と比べる"],
    #   "引数": {"step": "処理の区切りの名前"},
    #   "戻り値": [],
    #   "エラー": {"TimeoutError": "超えた場合"}
    # }
    def check(step: str) -> None:
        if time.monotonic() > end:
            raise TimeoutError(f"time_limit_minutes({minutes}分)を超えました: {step}")

    return check


# {
#   "責務": {"_grouped": "版を、取引先、銘柄、時間幅の組に分ける"},
#   "処理": ["組のキーの順に、指定の順の版を並べる"],
#   "引数": {"found": "版"},
#   "戻り値": {"groups": "(取引先, 銘柄, 時間幅)と版の一覧の対応"}
# }
def _grouped(found: Sequence[Candidate]) -> dict[tuple[str, str, int], list[Candidate]]:
    groups: dict[tuple[str, str, int], list[Candidate]] = {}
    for item in found:
        groups.setdefault((item.venue, item.venue_symbol, item.horizon_min), []).append(item)
    return {key: groups[key] for key in sorted(groups)}


# {
#   "責務": {"_one_step_per_group": "組の中で予測の間隔が違う版を外す"},
#   "処理": [
#     "組ごとに、設定の時間幅の間隔の版があればその間隔、なければ版が一番多い間隔",
#     "(同じ数なら短い方)を残す",
#     "他の版は理由を残して外す"
#   ],
#   "引数": {"found": "版", "config": "予測の設定", "dropped": "外した版と理由を足す一覧"},
#   "戻り値": {"found": "指定の順の、残した版"},
#   "副作用": {"dropped": "外した版を書き足す"}
# }
def _one_step_per_group(
    found: Sequence[Candidate], config: PredictConfig, dropped: list[dict[str, Any]]
) -> list[Candidate]:
    steps = {}
    for key, members in _grouped(found).items():
        counts = Counter(item.step_min for item in members)
        wanted = config.step_minutes.get(key[2])
        if wanted not in counts:
            wanted = min(counts, key=lambda step: (-counts[step], step))
        steps[key] = wanted
    usable = []
    for item in found:
        step = steps[item.venue, item.venue_symbol, item.horizon_min]
        if item.step_min == step:
            usable.append(item)
        else:
            reason = f"組の予測の間隔が違います: {item.step_min}分(組は{step}分)"
            dropped.append(_venue_row(item) | {"reason": reason})
    return usable


# {
#   "責務": {"_orchestration_data": "合算の比較に使う版、期間、価格を読む"},
#   "処理": [
#     "一番早い境目より前の合図を持つ版を読み、学習の仮定のスプレッドの表が",
#     "最終確認の期間の気配を含み得る版と、組の中で間隔が違う版を外す",
#     "版の仮定のスプレッドの表は渡さず、境目より前の気配の表だけで価格を読む。",
#     "指標と場面に使う、前の日数の足も読む",
#     "価格がそろわない版を理由を残して外し、境目が変われば読み直す",
#     "境目が決まったら、取引先と銘柄ごとに境目より前の下限の表を1回作り、",
#     "残した版の全部の費用と向きを作り直して、向きが変わった行を数える。",
#     "下限の表と版の作り直しの前に、時間の上限を調べる"
#   ],
#   "引数": {
#     "store": "価格の保存先", "root": "模型の保存先", "config": "予測の設定",
#     "versions": "版の名前の並び", "result": "外した版と理由を書き足す結果の表",
#     "check": "時間の上限を調べる関数"
#   },
#   "戻り値": ["費用と向きを作り直した版", "(開始, 境目, 終了)の時刻", "価格の対応表"],
#   "副作用": {
#     "result": [
#       "dropped、spread_fallbacks、spread_table_includes_confirmを足す",
#       "版と価格がそろえば、cost_sourceとdirection_changed_rowsを足す"
#     ]
#   },
#   "エラー": {
#     "ValueError": "版の指定の不備か、使える版か価格がそろう版がない",
#     "FileNotFoundError": "版か合図がない",
#     "TimeoutError": "時間の上限を超えた"
#   },
#   "補足": [
#     "版の表は確かめる期間の気配を含み得るので、使いません",
#     "外した版があっても、最終確認の境目は指定の全部の版の一番早い値のままです"
#   ]
# }
def _orchestration_data(
    store: Store,
    root: Path,
    config: PredictConfig,
    versions: Sequence[str],
    result: dict[str, Any],
    *,
    check: Callable[[str], None],
) -> tuple[list[Candidate], tuple[int, int, int], dict[str, Series]]:
    dropped: list[dict[str, Any]] = []
    result |= {
        "dropped": dropped,
        "spread_fallbacks": [],
        "spread_table_includes_confirm": False,
    }
    found = _method_versions(
        root, config, versions, excluded=_holdout_spread_versions(store), dropped=dropped
    )
    if not found:
        raise ValueError("使える版がありません")
    found = _one_step_per_group(found, config, dropped)
    loaded_split = None
    prices: dict[str, Series] = {}
    while True:
        split = periods(found, config.portfolio.select_share)
        # 仮定のスプレッドの表は境目で決まるので、境目が変われば読み直す
        if split[1] == loaded_split:
            break
        prices = {}
        failures: dict[str, str] = {}
        fallbacks: set[str] = set()
        prices = load_prices(
            store,
            [replace(item, spread_table=None) for item in found],
            config,
            split[1],
            failures=failures,
            fallbacks=fallbacks,
            history_days=config.orchestration.history_days,
        )
        loaded_split = split[1]
        result["spread_fallbacks"] = sorted(fallbacks | set(result["spread_fallbacks"]))
        usable = []
        for item in found:
            key = price_key(item.venue, item.venue_symbol)
            reason = _price_problem(item, prices, failures)
            if reason is None and not len(prices[key].ts_ms):
                reason = f"比べる価格がありません: {key}"
            if reason is None:
                usable.append(item)
                continue
            if key in fallbacks:
                reason = (
                    "選ぶ期間の終わりより前の気配が24時間分そろいません。確かめる期間の気配を"
                    f"含み得る版の表は使いません: {reason}"
                )
            dropped.append(_venue_row(item) | {"reason": reason})
        found = usable
        if not found:
            raise ValueError("価格がそろう版がありません")
    # 下限の表は取引先と銘柄ごとに同じなので、版をまたいで1回だけ作る
    floors: dict[str, dict[int, float]] = {}
    rebuilt = []
    changed = 0
    for item in found:
        key = price_key(item.venue, item.venue_symbol)
        if key not in floors:
            check(f"下限の表 {key}")
            floors[key] = venue_spread_table(store, item.venue, item.venue_symbol, split[1])
        # 表の読み込みと版の作り直しは数が多いので、始める前に毎回調べる
        check(f"費用の作り直し {item.version}")
        candidate = with_split_cost(item, prices[key], floors[key], config)
        changed += int(
            np.count_nonzero(candidate.signals["direction"] != item.signals["direction"])
        )
        rebuilt.append(candidate)
    result |= {"cost_source": "split", "direction_changed_rows": changed}
    return rebuilt, split, prices


# {
#   "責務": {"with_split_cost": "版の合図の費用と向きを、指定の足と下限の表で作り直す"},
#   "処理": [
#     "行ごとに、予測の時刻の1分前に始まる足を探す",
#     "その足のスプレッドを下限の表の値以上にして、終値と今の設定の手数料とすべりから",
#     "往復の費用を求める",
#     "期待値の大きさが費用を超える行を、期待値の符号の向きにする",
#     "足がない行は、費用を値なし、向きを0にする"
#   ],
#   "引数": {
#     "candidate": "版", "series": "版の入力の取引先と銘柄の1分足",
#     "floor": "日本時間の時とスプレッドの下限の対応。ない時は足の値のまま",
#     "config": "予測の設定"
#   },
#   "戻り値": {"candidate": "費用と向きを置き換えた版。他の項目と元の版は変えない"},
#   "エラー": {"ValueError": "取引先の手数料の設定がない"},
#   "補足": [
#     "費用の式と向きの決め方は、学習の時の合図(evaluate)と同じです",
#     "学習の取得元と取引先が違う版は、終値とスプレッドが取引先の足の値になります"
#   ]
# }
def with_split_cost(
    candidate: Candidate, series: Series, floor: Mapping[int, float], config: PredictConfig
) -> Candidate:
    ts_ms = np.asarray(candidate.signals["ts_ms"], dtype=np.int64)
    position, inside = _find_bars(series, ts_ms - MINUTE_MS)
    rows = position[inside]
    # 長い足の全部ではなく、合図の足だけに下限を当てる
    bars = Series(*(getattr(series, name)[rows] for name in Series.__dataclass_fields__))
    bars = floor_spread(bars, floor)
    cost = np.full(len(ts_ms), np.nan)
    cost[inside] = entry_cost(bars.close, bars.spread, _costs(candidate, config))
    direction = beyond_cost(candidate.signals["ev"], cost)
    return replace(candidate, signals=candidate.signals | {"cost": cost, "direction": direction})


# {
#   "責務": {"_gates": "合算の方式の、二段目の条件の名前と閾値を返す"},
#   "処理": ["二段目なしを先に、閾値の候補の順に名前を作る"],
#   "引数": {"method": "合算の方式", "config": "予測の設定"},
#   "戻り値": {"gates": "(条件の名前, 閾値。なしはNone)の一覧"},
#   "補足": ["名前に閾値の全部の桁を入れるので、版の名前は条件ごとに違います"]
# }
def _gates(method: str, config: PredictConfig) -> list[tuple[str, float | None]]:
    thresholds = config.orchestration.meta_thresholds
    gated = [(f"{method}_meta{threshold!r}", threshold) for threshold in thresholds]
    return [(f"{method}_nometa", None), *gated]


# {
#   "責務": {"_group_candidates": "1つの組の、単独の規則と合算の候補を作る"},
#   "処理": [
#     "予想役の表(追加の予想役を含む)と、最終確認の境目までに終わる足の特徴を作る",
#     "単独の規則の候補を作る",
#     "予想役の組(指標までと、追加を含む)ごとに、表の列を選ぶ",
#     "組と方式ごとに合算し、絞る前の合算の取引の結果で二段目の見込みを作る",
#     "二段目なしと閾値ごとの合算の候補を作る。追加を含む組の名前は末尾に_extを足す"
#   ],
#   "引数": {
#     "members": "組の版", "series": "入力の1分足", "config": "予測の設定",
#     "check": "時間の上限を調べる関数", "extra": "追加の予想役の入力。Noneは足さない",
#     "split_ms": "選ぶ期間の終わり。追加の予想役の列の有無を、この前の行だけで決める"
#   },
#   "戻り値": [
#     "表の全部の行を持つ候補(市場が開いた日を求める)", "条件の名前と候補の対応",
#     "組の記録に足す、追加の予想役の記録(extra)。追加の予想役がなければ空"
#   ],
#   "エラー": {"ValueError": "予想役の表が上限超え", "TimeoutError": "時間の上限を超えた"},
#   "補足": [
#     "表と特徴は戻らないので、組ごとに捨てます",
#     "同じ値の合図の配列は、組の候補で1つを共有します"
#   ]
# }
def _group_candidates(
    members: Sequence[Candidate],
    series: Series,
    config: PredictConfig,
    check: Callable[[str], None],
    extra: ExtraData | None = None,
    split_ms: int | None = None,
) -> tuple[Candidate, dict[str, Candidate], dict[str, Any]]:
    settings = config.orchestration
    anchor = members[0]
    panel = build_panel(members, series, config, extra, check=check, decide_before_ms=split_ms)
    check("予想役の表")
    features = build_features(_cut(series, panel.holdout_ms), step_min=anchor.step_min, others={})
    built = _rule_candidates(anchor, panel, features)
    shared = {"ts_ms": panel.ts_ms} | panel.base
    base_names = tuple(name for name in panel.names if name not in panel.extra)
    panels = {"base": select_experts(panel, base_names)}
    if extra is not None:
        panels["ext"] = panel
    cache: dict = {}
    for kind, chosen in panels.items():
        for method in METHODS:
            check(f"合算 {method}{_SET_SUFFIXES[kind]}")
            combined = combine(chosen, method, settings)
            gates = [(name + _SET_SUFFIXES[kind], value) for name, value in _gates(method, config)]
            ungated = as_candidate(anchor, combined, gates[0][0])
            # 二段目の結果は、絞る前の合算の合図で建てた取引にする
            outcome, settle_ms = meta.meta_outcomes(ungated, series, config, cache=cache)
            x = meta.meta_features(combined, chosen, features)
            probability = meta.meta_probability(x, outcome, settle_ms, panel.ts_ms, settings)
            for name, threshold in gates:
                signals = combined
                if threshold is not None:
                    signals = meta.gate(combined, probability, threshold)
                candidate = as_candidate(anchor, signals, name)
                built[name] = replace(candidate, signals=candidate.signals | shared)
    rows = replace(anchor, signals=built[_RULES[0]].signals, holdout_ms=panel.holdout_ms)
    record: dict[str, Any] = {}
    if extra is not None:
        record["extra"] = {
            "experts": list(panel.extra),
            "unavailable": dict(panel.unavailable),
            "rows": dict(panel.extra_rows),
            "value_share": dict(panel.value_share),
        }
    return rows, built, record


# {
#   "責務": {"_cot_data": "建玉のファイルを読む。読めなければ理由を返す"},
#   "処理": ["設定の場所(相対は今のフォルダから)のファイルを読み、失敗は理由にする"],
#   "引数": {"settings": "合算の設定"},
#   "戻り値": ["建玉の行。読めなければNone", "読めない理由。読めれば空"],
#   "補足": ["建玉のファイルがなくても、比較の全体は失敗にしません"]
# }
def _cot_data(settings: Any) -> tuple[list[CotRow] | None, str]:
    path = Path(settings.cot_path)
    try:
        return load_cot(path), ""
    except FileNotFoundError:
        return None, f"建玉のファイルがありません: {path}。fetch-cotで取得します"
    except _READ_ERRORS as error:
        return None, f"建玉のファイルを読めません: {_reason(error)}"


# {
#   "責務": {"_extra_data": "組の追加の予想役に使う、長い価格と建玉の行をまとめる"},
#   "処理": [
#     "長い価格が必要な予想役があれば、analog_sourceの同じ銘柄の買値と売値の足を、",
#     "最終確認の境目より前だけ読む。同じ取得元、銘柄、境目なら前に読んだ値を使う",
#     "読めない、または足がない場合は、類似チャートと建玉の偏りの理由にする",
#     "建玉の行がない場合は、建玉の偏りの理由にする"
#   ],
#   "引数": {
#     "store": "価格の保存先", "settings": "合算の設定", "anchor": "組の最初の版",
#     "cot_rows": "建玉の行かNone", "cot_reason": "建玉が読めない理由",
#     "cache": "1銘柄分の長い価格を持つ表。銘柄が変われば中身を捨てる"
#   },
#   "戻り値": {"extra": "追加の予想役の入力"},
#   "副作用": {"cache": "読んだ長い価格を入れ、前の銘柄の価格を捨てる"},
#   "補足": [
#     "買値と売値の足がそろう分だけを使います。仮定のスプレッドは使いません",
#     "メモリを抑えるため、長い価格は同時に1銘柄分だけ持ちます"
#   ]
# }
def _extra_data(
    store: Store,
    settings: Any,
    anchor: Candidate,
    cot_rows: list[CotRow] | None,
    cot_reason: str,
    cache: dict[str, Any],
) -> ExtraData:
    reasons: dict[str, str] = {}
    long = None
    if any(name in settings.extra_experts for name in _LONG_PRICE_EXPERTS):
        key = (settings.analog_source, anchor.symbol, anchor.holdout_ms)
        if cache.get("key") != key:
            # 前の銘柄の長い価格を先に捨ててから読む
            cache.clear()
            cache["key"] = key
            cache["series"], cache["reason"] = _long_series(store, *key)
        long, reason = cache["series"], cache["reason"]
        if long is None:
            reasons = {name: reason for name in _LONG_PRICE_EXPERTS}
    if cot_rows is None and "cot" in settings.extra_experts:
        reasons["cot"] = "、".join(filter(None, (cot_reason, reasons.get("cot"))))
    return ExtraData(long, cot_rows, reasons)


# {
#   "責務": {"_preflight": "追加の予想役の準備を、重い処理の前に確かめる"},
#   "処理": [
#     "類似チャートを使うなら、PyTorchを読み込めるか確かめる",
#     "建玉の偏りを使うなら、建玉のファイルを読めるか確かめる",
#     "長い価格を使うなら、版の銘柄ごとに、境目より前の買値と売値の足が1本あるか確かめる"
#   ],
#   "引数": {
#     "store": "価格の保存先", "root": "模型の保存先", "config": "予測の設定",
#     "versions": "版の名前の並び"
#   },
#   "戻り値": {"problems": "不足の一覧。そろえば空"},
#   "補足": [
#     "足は1本だけ読むので軽い処理です。版の情報が読めない版は、後の版の読み込みで失敗します",
#     "境目は、読めた版の最終確認の境目の最小値です"
#   ]
# }
def _preflight(store: Store, root: Path, config: PredictConfig, versions: Sequence[str]) -> list:
    settings = config.orchestration
    names = settings.extra_experts
    problems = []
    if "analog" in names:
        try:
            require_torch()
        except TorchMissing as error:
            problems.append(f"analogにはPyTorchが必要です: {_reason(error)}")
    if "cot" in names:
        _, reason = _cot_data(settings)
        if reason:
            problems.append(reason)
    if not any(name in names for name in _LONG_PRICE_EXPERTS):
        return problems
    symbols: dict[str, None] = {}
    holdouts = []
    for name in versions:
        try:
            meta = load_meta(Path(root), name)
            holdouts.append(int(meta["holdout_start"]))
            symbols[str(meta["symbol"])] = None
        except OSError, ValueError, KeyError, TypeError:
            continue
    if not holdouts:
        return problems
    end_ms = min(holdouts)
    for symbol in symbols:
        source = settings.analog_source
        try:
            with closing(_quote_rows(store, source, symbol, 0, end_ms)) as rows:
                first = next(rows, None)
        except _READ_ERRORS as error:
            problems.append(f"長い価格を読めません: {source} {symbol}: {_reason(error)}")
            continue
        if first is None:
            problems.append(f"長い価格がありません: {source} {symbol}")
    return problems


# {
#   "責務": {"_long_series": "類似チャートと建玉の偏りに使う長い価格を読む"},
#   "処理": [
#     "取得元の銘柄の、境目より前に始まる買値と売値の足を全部読む",
#     "境目までに終わる足にする。足がないか読めなければ理由を返す"
#   ],
#   "引数": {
#     "store": "価格の保存先", "source": "取得元", "symbol": "銘柄",
#     "holdout_ms": "最終確認の境目"
#   },
#   "戻り値": ["長い価格かNone", "ない理由。あれば空"]
# }
def _long_series(store: Store, source: str, symbol: str, holdout_ms: int) -> tuple:
    try:
        series = load_series(store, source, symbol, 0, holdout_ms, quotes_only=True)
    except _READ_ERRORS as error:
        return None, f"長い価格を読めません: {source} {symbol}: {_reason(error)}"
    series = _cut(series, holdout_ms)
    if not len(series.ts_ms):
        return None, f"長い価格がありません: {source} {symbol}"
    return series, ""


# {
#   "責務": {"_rule_candidates": "単独の指標の規則の、向きだけの候補を作る"},
#   "処理": [
#     "表の行の特徴から、指標の値を取る",
#     "傾向の指標は符号の向き、行き過ぎの指標は中心から離れた時だけ逆向きにする",
#     "期待値は0にし、費用、損切りの幅、ATRは表の値にする"
#   ],
#   "引数": {"anchor": "組の版", "panel": "予想役の表", "features": "同じ銘柄の特徴"},
#   "戻り値": {"built": "規則の名前と候補の対応"},
#   "補足": [
#     "向きの決め方は、版の比較の基準の多数決(metrics.vote_signals)の1つの指標の票です",
#     "特徴の行がない時刻は向き0です"
#   ]
# }
def _rule_candidates(
    anchor: Candidate, panel: ExpertPanel, features: Features
) -> dict[str, Candidate]:
    row, found = _exact_rows(features.ts_ms, panel.ts_ms)
    built = {}
    for name in _RULES:
        column = name.removeprefix(_RULE_PREFIX)
        values = features.matrix[row[found], features.names.index(column)]
        side = np.zeros(len(panel.ts_ms), dtype=np.int8)
        if column in _REVERSAL_NAMES:
            low, high = values < -_REVERSAL_LIMIT, values > _REVERSAL_LIMIT
            side[found] = low.astype(np.int8) - high.astype(np.int8)
        else:
            side[found] = np.sign(values)
        signals = {"ts_ms": panel.ts_ms, "direction": side, "ev": np.zeros(len(side))}
        version = (
            f"rule:{name}:{anchor.venue}:{anchor.venue_symbol}_"
            f"{anchor.horizon_min}m_step{anchor.step_min}m"
        )
        built[name] = replace(
            anchor,
            version=version,
            method=name,
            signals=signals | panel.base | {"vote": side},
            holdout_ms=panel.holdout_ms,
        )
    return built


# {
#   "責務": {"_condition_stats": "口座の結果から、合算の条件を比べる成績を作る"},
#   "処理": [
#     "方式の比較の成績に、勝った日の平均、勝った日と負けた日の平均の比、90%の区間、",
#     "建てなかった理由を足す"
#   ],
#   "引数": {"account": "口座の模擬の結果"},
#   "戻り値": {"row": "成績(円)。比は、勝った日の平均÷負けた日の平均の大きさ"}
# }
def _condition_stats(account: AccountResult) -> dict[str, Any]:
    row = _account_row(account)
    wins = [value for _, value in account.daily["daily"] if value > 0]
    mean_win = float(np.mean(wins)) if wins else None
    mean_loss = row["mean_loss_day"]
    ratio = None
    if mean_win is not None and mean_loss is not None:
        ratio = mean_win / -mean_loss
    return row | {
        "mean_win_day": mean_win,
        "win_loss_ratio": ratio,
        "interval": account.daily["interval"],
        "skipped": dict(account.skipped),
    }


# {
#   "責務": {"_daily_matrix": "条件ごとの日ごとの損益を、日×条件の表にする"},
#   "処理": ["全部の条件の日の和を行にして、条件にない日は0にする"],
#   "引数": {"daily": "条件ごとの、(日, 損益)の一覧"},
#   "戻り値": {"matrix": "古い日の順の、日×条件の損益(円)"}
# }
def _daily_matrix(daily: Sequence[Sequence[Sequence[float]]]) -> np.ndarray:
    columns = [dict(values) for values in daily]
    days = sorted(set().union(*columns))
    matrix = np.zeros((len(days), len(columns)))
    for number, column in enumerate(columns):
        matrix[:, number] = [column.get(day, 0.0) for day in days]
    return matrix


# {
#   "責務": {"_overfit_result": "全部の条件と合算の条件だけの偶然の確率を求める"},
#   "処理": [
#     "表の全部の列と、合算の条件の列だけで、同じ指定でpboを求める",
#     "両方が判定できる場合だけ判定できるにして、大きい方を判定の確率にする"
#   ],
#   "引数": {
#     "daily": "日×全部の条件の損益(円)", "selectable": "選べる合算の条件の列の番号",
#     "config": "予測の設定"
#   },
#   "戻り値": {
#     "overfit": {
#       "probability": "大きい方の確率。片方でも判定できなければNone",
#       "determinable": "両方が判定できる印",
#       "all": "全部の列のpboの結果", "selectable": "合算の条件の列のpboの結果"
#     }
#   },
#   "補足": ["弱い条件が多いと全部の列の確率は薄まるので、選べる条件だけでも求めます"]
# }
def _overfit_result(
    daily: np.ndarray, selectable: Sequence[int], config: PredictConfig
) -> dict[str, Any]:
    settings = config.orchestration
    limit = config.portfolio.budget_yen * config.portfolio.daily_loss_share
    parts = {
        name: pbo(
            values,
            settings.pbo_blocks,
            min_days=settings.pbo_min_days,
            goal=(config.adopt_win_day_ratio, limit),
        )
        for name, values in (("all", daily), ("selectable", daily[:, list(selectable)]))
    }
    determinable = all(part["determinable"] for part in parts.values())
    probability = None
    if determinable:
        probability = max(part["probability"] for part in parts.values())
    return {"probability": probability, "determinable": determinable} | parts


# {
#   "責務": {"_adoption": "確かめる期間の成績と偶然の確率から、採用を判定する"},
#   "処理": [
#     "選んだ条件の1倍の口座と段階の口座が、全体の基準と確かめる期間の日数を満たすか調べる",
#     "両方の口座の1日の平均が、基準ごとの平均より大きいか調べる",
#     "偶然の確率が判定でき、上限より小さいか調べる",
#     "選んだ条件の確かめる期間を、試した条件の数で補正した下限と、利益の偏りの基準で調べる",
#     "全部を満たす場合だけ採用にする"
#   ],
#   "引数": {
#     "confirmed": "条件ごとの確かめる期間の模擬の結果", "selected": "選んだ条件",
#     "baselines": "基準の条件の名前", "overfit": "_overfit_resultの結果", "config": "予測の設定",
#     "trial_count": "試した条件の数。関門の試行数の補正に使う"
#   },
#   "戻り値": {"judged": "differences、criteria(guard_okを含む)、guard、adopted"},
#   "補足": [
#     "平均が同じ場合と、値がない場合は、上回っていないとします。",
#     "均等の二段目なしを選んだ場合は、均等の基準を上回れないので採用しません"
#   ]
# }
def _adoption(
    confirmed: Mapping[str, AccountResult],
    selected: str,
    baselines: Sequence[str],
    overfit: Mapping[str, Any],
    config: PredictConfig,
    trial_count: int = 1,
) -> dict[str, Any]:
    minimum = config.portfolio.confirm_min_days
    accounts = {"judge": confirmed[selected], "tiered": confirmed[_TIERED]}
    criteria: dict[str, Any] = {}
    for key, account in accounts.items():
        met = confirm_criteria(account.daily, config)
        enough = account.daily["days"] >= minimum
        criteria[key] = met | {"enough_days": enough, "adopted": met["adopted"] and enough}
    differences, beats = {}, {}
    for name in baselines:
        base = confirmed[name].daily["mean"]
        gaps = {}
        for key, account in accounts.items():
            mean = account.daily["mean"]
            gaps[key] = None if mean is None or base is None else mean - base
        differences[name] = gaps
        beats[name] = all(gap is not None and gap > 0 for gap in gaps.values())
    overfit_ok = bool(
        overfit["determinable"] and overfit["probability"] < config.orchestration.pbo_max
    )
    # 試した条件の数で補正した下限と、利益の偏りの基準。乱数基準は基準の条件との比較で足りる
    guard = assess_guard(
        [value for _, value in confirmed[selected].daily["daily"]], trial_count, config.guard
    )
    guard_ok = all(value for name, value in guard["criteria"].items() if name != "beats_random")
    adopted = (
        all(criteria[key]["adopted"] for key in accounts)
        and all(beats.values())
        and overfit_ok
        and guard_ok
    )
    return {
        "differences": differences,
        "criteria": criteria | {"beats": beats, "overfit_ok": overfit_ok, "guard_ok": guard_ok},
        "guard": guard,
        "adopted": bool(adopted),
    }


# {
#   "責務": {"_account_row": "口座の結果から、方式を比べる成績を作る"},
#   "処理": ["日の数、取引数、日の平均、勝ちの日の割合、合計、最悪の日、負けた日の平均を選ぶ"],
#   "引数": {"account": "口座の模擬の結果"},
#   "戻り値": {"row": "成績(円)"}
# }
def _account_row(account: AccountResult) -> dict[str, Any]:
    daily = account.daily
    losses = [value for _, value in daily["daily"] if value < 0]
    return {
        "days": daily["days"],
        "trades": len(account.trades),
        "mean": daily["mean"],
        "win_day_ratio": daily["win_day_ratio"],
        "total": daily["total"],
        "worst": daily["worst"],
        "mean_loss_day": float(np.mean(losses)) if losses else None,
    }


# {
#   "責務": {"_method_row": "決済の方式の条件と成績を、1行にする"},
#   "処理": ["条件の方式の項目に、成績を足す"],
#   "引数": {"options": "条件", "account": "口座の模擬の結果"},
#   "戻り値": {"row": "行"}
# }
def _method_row(options: Options, account: AccountResult) -> dict[str, Any]:
    return {key: getattr(options, key) for key in _METHOD_KEYS} | _account_row(account)


# {
#   "責務": {"_mode_row": "数え方の成績に、反対の向きの割合を足す"},
#   "処理": ["約定した建玉のうち、反対の向きの建玉があった割合を求める"],
#   "引数": {"account": "口座の模擬の結果"},
#   "戻り値": {"row": "成績と反対の向きの割合。取引がなければ割合はNone"}
# }
def _mode_row(account: AccountResult) -> dict[str, Any]:
    trades = len(account.trades)
    share = account.opposite / trades if trades else None
    return _account_row(account) | {"opposite_share": share}


# {
#   "責務": {"_carry_mark": "1日後の版がある比較に付ける、持ち越しの費用の確認の印を返す"},
#   "処理": ["1日後の版があれば、設定の確認の印にする"],
#   "引数": {"found": "版", "config": "予測の設定"},
#   "戻り値": {"mark": "印の項目。1日後の版がなければ空"}
# }
def _carry_mark(found: Sequence[Candidate], config: PredictConfig) -> dict[str, bool]:
    if not any(is_day_horizon(candidate.horizon_min) for candidate in found):
        return {}
    return {"carry_verified": config.portfolio.carry.verified}


# {
#   "責務": {"_read_version": "版の情報と合図を読み、比べられる内容か調べる"},
#   "処理": [
#     "情報を読み、必要な項目と入力の項目があり、設定が表か調べる",
#     "合図を読み、1件以上あり、全部が最終確認の境目より前か調べる"
#   ],
#   "引数": {"root": "模型の保存先", "name": "版の名前"},
#   "戻り値": {"version": "版の情報と合図"},
#   "エラー": {
#     "ValueError": "項目がない、設定か群の形が違う、合図がないか境目以後の合図がある",
#     "FileNotFoundError": "版か合図がない"
#   }
# }
def _read_version(root: Path, name: str) -> _Version:
    meta = load_meta(root, name)
    missing = [key for key in _META_KEYS if key not in meta]
    if missing:
        raise ValueError(f"版の情報の項目がありません: {name}: {', '.join(missing)}")
    inputs = meta["input"]
    if not isinstance(inputs, dict) or not set(_INPUT_MATCH_KEYS) <= inputs.keys():
        raise ValueError(f"版の情報の入力が不正です: {name}")
    if not isinstance(meta["config"], dict):
        raise ValueError(f"版の情報の設定が不正です: {name}")
    # 版2の版は群の項目を持たない
    groups = meta.get("feature_groups", [])
    if not isinstance(groups, list) or not all(isinstance(group, str) for group in groups):
        raise ValueError(f"版の特徴の群が不正です: {name}")
    signals = load_signals(root, name)
    if not len(signals["ts_ms"]):
        raise ValueError(f"版に合図がありません: {name}")
    if int(signals["ts_ms"].max()) >= int(meta["holdout_start"]):
        raise ValueError(f"最終確認の境目以後の合図があります: {name}")
    return _Version(name, meta, signals, tuple(groups))


# {
#   "責務": {"_match": "前の版ごとに、項目が同じ後の版を選んで組にする"},
#   "処理": [
#     "後の版は、同じ項目の組が1つだけか調べる",
#     "前の版は、同じ項目と群の版が1つだけか調べる",
#     "組の予測の間隔、入力の銘柄、特徴の群の他の設定が同じか調べる",
#     "全部の前の版に後の版があり、全部の後の版が使われるか調べる"
#   ],
#   "引数": {"before": "前の版", "after": "後の版"},
#   "戻り値": {"pairs": "前の版の順の、(前の版, 後の版)の一覧"},
#   "エラー": {"ValueError": "重複か、相手がない版があるか、組の条件が違う"},
#   "補足": [
#     "組にする項目は、銘柄、時間幅、取得元、手法、方式、最終確認の境目です",
#     "群の違い以外の差を特徴の効果と数えないために、他の条件の違いは誤りにします"
#   ]
# }
def _match(
    before: Sequence[_Version], after: Sequence[_Version]
) -> list[tuple[_Version, _Version]]:
    by_key: dict[tuple[Any, ...], _Version] = {}
    for version in after:
        if version.key in by_key:
            other = by_key[version.key].name
            raise ValueError(f"後の版に同じ組が2つあります: {other}, {version.name}")
        by_key[version.key] = version
    seen: set[tuple[Any, ...]] = set()
    pairs = []
    for version in before:
        identity = (version.key, version.groups)
        if identity in seen:
            raise ValueError(f"前の版に同じ組と群の版が2つあります: {version.name}")
        seen.add(identity)
        if version.key not in by_key:
            raise ValueError(
                f"後の版に同じ組がありません: {version.name}。"
                f"同じにする項目: {', '.join(_MATCH_KEYS)}"
            )
        other = by_key[version.key]
        different = _differences(version, other)
        if different:
            raise ValueError(
                f"前と後の版の条件が違います: {version.name}, {other.name}: {', '.join(different)}"
            )
        pairs.append((version, other))
    unused = {version.name for version in after} - {new.name for _, new in pairs}
    if unused:
        raise ValueError(f"前の版に同じ組がありません: {', '.join(sorted(unused))}")
    return pairs


# {
#   "責務": {"_differences": "組の2つの版で、同じにする条件のうち違う項目の名前を返す"},
#   "処理": [
#     "予測の間隔と、特徴に使う他の銘柄を比べる",
#     "入力の取得元、銘柄、他の銘柄の対応を比べる",
#     "設定は、特徴の群の他の項目を、片方にしかない項目も含めて比べる",
#     "時間幅の一覧と他の時間幅の予測の間隔、口座の設定のうち後から足して片方の版にしか",
#     "ない項目は比べない"
#   ],
#   "引数": {"old": "前の版", "new": "後の版"},
#   "戻り値": {"names": "違う項目の名前。全部同じなら空"}
# }
def _differences(old: _Version, new: _Version) -> list[str]:
    names = [key for key in ("step_min", "others") if old.meta[key] != new.meta[key]]
    names += [
        f"input.{key}"
        for key in _INPUT_MATCH_KEYS
        if old.meta["input"][key] != new.meta["input"][key]
    ]
    before, after = _comparable(old.meta["config"], new.meta["config"], old.meta["horizon_min"])
    names += [
        f"config.{key}"
        for key in sorted((before.keys() | after.keys()) - {_FREE_SETTING})
        if key not in before or key not in after or before[key] != after[key]
    ]
    return names


# {
#   "責務": {"_comparable": "2つの版の設定から、比較に使わない新しい項目を除く"},
#   "処理": [
#     "時間幅の一覧と合算の設定を除き、予測の間隔の表は比べる時間幅の値だけにする",
#     "両方に口座の設定の表がある場合は、後から足した項目のうち片方にしかないものを除く"
#   ],
#   "引数": {"old": "前の版の設定", "new": "後の版の設定", "horizon_min": "比べる時間幅(分)"},
#   "戻り値": ["比べる前の版の設定", "比べる後の版の設定"],
#   "補足": [
#     "後から時間幅を足すと、一覧と他の時間幅の間隔が変わります。比べる版の学習には",
#     "使わないので、違いとしません",
#     "合算の設定は学習に使わないので、違いとしません",
#     "他の両方にある項目の値の違いは、今までどおり違いとします"
#   ]
# }
def _comparable(
    old: dict[str, Any], new: dict[str, Any], horizon_min: int
) -> tuple[dict[str, Any], dict[str, Any]]:
    before, after = dict(old), dict(new)
    for config in (before, after):
        config.pop("horizons", None)
        config.pop("orchestration", None)
        steps = config.get("step_minutes")
        if isinstance(steps, dict):
            # 版の情報はJSONなので、時間幅のキーは文字列
            config["step_minutes"] = {
                key: value for key, value in steps.items() if str(key) == str(horizon_min)
            }
    first, second = before.get("portfolio"), after.get("portfolio")
    if isinstance(first, dict) and isinstance(second, dict):
        added = set(_ADDED_PORTFOLIO_KEYS) & (first.keys() ^ second.keys())
        for config in (before, after):
            config["portfolio"] = {
                key: value for key, value in config["portfolio"].items() if key not in added
            }
    return before, after


# {
#   "責務": {"_period": "2つの版の検証の期間の重なりを返す"},
#   "処理": ["合図の最初の時刻の遅い方と、最後の時刻の早い方を選ぶ"],
#   "引数": {"old": "前の版", "new": "後の版"},
#   "戻り値": ["期間の最初の予測の時刻(含む)", "期間の最後の予測の時刻(含む)"],
#   "エラー": {"ValueError": "重なりがない"}
# }
def _period(old: _Version, new: _Version) -> tuple[int, int]:
    times = (old.signals["ts_ms"], new.signals["ts_ms"])
    start_ms = max(int(values.min()) for values in times)
    end_ms = min(int(values.max()) for values in times)
    if start_ms > end_ms:
        raise ValueError(f"検証の期間の重なりがありません: {old.name}, {new.name}")
    return start_ms, end_ms


# {
#   "責務": {"_price_key": "版の模擬の売買に使う価格を区別する値を返す"},
#   "処理": ["学習と入力の取得元と銘柄、境目、版の仮定のスプレッドの表を並べる"],
#   "引数": {"version": "版"},
#   "戻り値": {"key": "文字の組。同じ値なら同じ価格を使える"}
# }
def _price_key(version: _Version) -> tuple[str, ...]:
    meta = version.meta
    inputs = meta["input"]
    table = (inputs.get("spread_tables") or {}).get(inputs["symbol"])
    values = (meta["source"], meta["symbol"], inputs["source"], inputs["symbol"])
    return (*map(str, values), str(meta["holdout_start"]), json.dumps(table, sort_keys=True))


# {
#   "責務": {"_load_prices": "版の検証と同じ作り方で、境目より前に始まる足を読み込む"},
#   "処理": [
#     "仮定のスプレッドが必要な足は、境目より前の気配の表で作る。そろわなければ版の表を使う",
#     "学習の取得元の足を、期間の最初の合図の足から境目の前まで読む",
#     "入力の取引先が違う場合は、境目より前の取引先のスプレッドを下限にする"
#   ],
#   "引数": {"store": "価格の保存先", "version": "版", "start_ms": "最初の予測の時刻"},
#   "戻り値": {"series": "模擬の売買に使う1分足"},
#   "エラー": {"ValueError": "仮定のスプレッドの表がない"}
# }
def _load_prices(store: Store, version: _Version, start_ms: int) -> Series:
    meta = version.meta
    source, symbol = meta["source"], meta["symbol"]
    inputs = meta["input"]
    venue, venue_symbol = inputs["source"], inputs["symbol"]
    holdout_ms = int(meta["holdout_start"])
    assumed = _assumed_price_type(store, source, symbol, holdout_ms)
    spread = None
    if assumed is not None:
        # 学習と同じく、約定の足は同じ取得元、買値の足だけなら入力の取引先の気配を使う
        place, name = source, symbol
        if assumed != "trade":
            place, name, _ = input_for(source, symbol, ())
        table = (inputs.get("spread_tables") or {}).get(venue_symbol)
        spread = _split_spread(store, place, name, holdout_ms, table, None)
    # 合図の足は、予測の時刻の1分前に始まる
    series = load_series(store, source, symbol, start_ms - MINUTE_MS, holdout_ms, spread)
    if venue != source:
        series = floor_spread(series, venue_spread_table(store, venue, venue_symbol, holdout_ms))
    return series


# {
#   "責務": {"_compare_pair": "1つの版の組を、同じ価格、費用、日で比べる"},
#   "処理": [
#     "それぞれの版の期間の中の合図を、模擬の売買にする。1日後は持ち越しの費用も引く",
#     "両方の合図の時刻から市場が開いた日を決め、両方の損益を入れる日も足す",
#     "同じ日の全部で日ごとの成績を求め、後から前を引いた差を作る"
#   ],
#   "引数": {
#     "series": "模擬の売買に使う1分足", "config": "予測の設定", "old": "前の版",
#     "new": "後の版", "period": "期間の最初と最後の予測の時刻"
#   },
#   "戻り値": {"pair": "比較の行"}
# }
def _compare_pair(
    series: Series,
    config: PredictConfig,
    old: _Version,
    new: _Version,
    period: tuple[int, int],
    baseline: _Baseline | None = None,
) -> dict[str, Any]:
    meta = new.meta
    # 費用は最終確認と同じ式(手数料に為替費用を足す)で求め、比較だけ安くならないようにする
    venue = meta["input"]["source"]
    costs = Costs(
        rate_of(config.fee_rates, config.fx_conversion_rates, venue), config.slippage_spreads
    )
    baseline = baseline or _Baseline()
    inputs = meta["input"]
    carry = None
    if is_day_horizon(meta["horizon_min"]):
        carry = config.portfolio.carry.instrument(inputs["source"], inputs["symbol"])
    sides = [
        _simulate_side(series, version, period, costs, carry, weighted)
        for version, weighted in zip((old, new), baseline.weighted, strict=True)
    ]
    # 合図の行がある時刻から、検証と同じ長さの条件で開いた日を決める
    times = np.union1d(sides[0][0], sides[1][0])
    days, counts = np.unique(trading_day(times), return_counts=True)
    open_days = set(days[counts * meta["step_min"] >= _OPEN_DAY_MIN].tolist())
    # 損益を入れる日も両方の版で共通にして、同じ日の数で平均する
    open_days |= {
        int(day)
        for _, trades, _ in sides
        for trade in trades
        for day, _ in booked_days(trade, trading_day)
    }
    before, after = (_summary(*side, open_days) for side in sides)
    difference = {
        key: None if before[key] is None or after[key] is None else after[key] - before[key]
        for key in _DIFFERENCE_KEYS
    }
    held = {}
    if is_day_horizon(meta["horizon_min"]):
        held = {"carry_verified": config.portfolio.carry.verified}
    guard = None
    if baseline.random_runs > 0:
        guard = _add_random(
            baseline, config, series, (old, new), (before, after), difference, period, costs
        )
    return (
        held
        | {
            "symbol": meta["symbol"],
            "horizon_min": meta["horizon_min"],
            "source": meta["source"],
            "method": meta["method"],
            "decision": meta["decision"],
            "holdout_start_ms": meta["holdout_start"],
            "before_version": old.name,
            "after_version": new.name,
            "before_groups": list(old.groups),
            "after_groups": list(new.groups),
            "period": {"start_ms": period[0], "end_ms": period[1]},
            "before": before,
            "after": after,
            "difference": difference,
        }
        | ({"guard": guard} if guard else {})
    )


# {
#   "責務": {"_Baseline": "前と後の比べに足す乱数基準と、合図の重みの設定を保持する"},
#   "フィールド": {
#     "store": "試行数を数える保存先", "exchanges": "取引所の表。株式の版に必要",
#     "random_runs": "乱数売買の回数。0なら乱数基準を使わない", "seed": "乱数の種",
#     "weighted": "前と後で、合図の重みを使うか"
#   }
# }
@dataclass(frozen=True)
class _Baseline:
    store: Store | None = None
    exchanges: Mapping[str, Exchange] | None = None
    random_runs: int = 0
    seed: int = 0
    weighted: tuple[bool, bool] = (False, False)


# {
#   "責務": {"_add_random": "前と後の成績に乱数売買の基準を足し、試行数の補正で差を判定する"},
#   "処理": [
#     "同じ市場と時間幅で、この期間に試した設定の数から、補正した水準を求める",
#     "前と後それぞれを、同じ費用と損切りの倍率の乱数売買と比べる",
#     "乱数の隣り合う2回の差の分布で、前後の差が乱数の差を超えたかを調べる"
#   ],
#   "引数": {
#     "baseline": "乱数の設定", "config": "予測の設定", "series": "1分足",
#     "versions": "前と後の版", "sides": "前と後の成績(randomを足す)",
#     "difference": "前後の差の表", "period": "期間の最初と最後の予測の時刻", "costs": "費用の条件"
#   },
#   "戻り値": {"guard": "試行数、水準、差の点、差が超えたか、後が補正した乱数を超えたか"},
#   "副作用": {"sides": "それぞれにrandom(上位5%の点、順位、超えたか、補正後の判定)を足す"},
#   "補足": ["乱数売買の取引数は、それぞれの版の取引数に合わせます"]
# }
def _add_random(
    baseline: _Baseline,
    config: PredictConfig,
    series: Series,
    versions: Sequence[_Version],
    sides: Sequence[dict[str, Any]],
    difference: Mapping[str, Any],
    period: tuple[int, int],
    costs: Costs,
) -> dict[str, Any]:
    meta = versions[1].meta
    inputs = meta["input"]
    trial_count = count_trials(
        baseline.store.trials() if baseline.store else [],
        symbol=meta["symbol"],
        horizon_min=int(meta["horizon_min"]),
        period=period,
    )
    level = corrected_level(trial_count, config.guard.alpha)
    rule = rule_of(inputs["source"], inputs["symbol"], baseline.exchanges, config.sessions)
    nulls = []
    for version, side in zip(versions, sides, strict=True):
        settings = RunSettings(
            int(version.meta["horizon_min"]),
            float(version.meta["config"]["atr_multiple"]),
            costs,
            StrategySettings(step_min=int(version.meta["step_min"])),
        )
        dist = random_distribution(
            series,
            settings,
            rule,
            runs=baseline.random_runs,
            seed=baseline.seed,
            trade_count=side["trades"],
            window=period,
        )
        mean = side["mean"]
        side["random"] = {
            "runs": baseline.random_runs,
            "p95": dist.quantile(DEFAULT_LEVEL),
            "rank": dist.rank(mean),
            "beats": beats_random(mean, dist),
            "level": level,
            "threshold": dist.quantile(level),
            "beats_corrected": beats_random(mean, dist, level),
        }
        nulls.append(np.sort(dist.mean - np.roll(dist.mean, 1)))
    threshold = float(np.quantile(nulls[1], level))
    gap = difference["mean"]
    return {
        "trial_count": trial_count,
        "level": level,
        "difference": gap,
        "difference_threshold": threshold,
        "difference_exceeds": gap is not None and bool(gap > threshold),
        "after_beats_random": sides[1]["random"]["beats_corrected"],
    }


# {
#   "責務": {"_simulate_side": "1つの版の、期間の中の合図を模擬の売買にする"},
#   "処理": [
#     "期間の中の合図を選び、合図の足の位置を探す",
#     "足がある合図の位置に、合図の損切りの幅を置く",
#     "向きがある合図を、版の時間幅で模擬の売買にする"
#   ],
#   "引数": {
#     "series": "1分足", "version": "版", "period": "期間の最初と最後の予測の時刻",
#     "costs": "費用の条件", "carry": "銘柄の持ち越しの費用の条件。引かない場合はNone",
#     "weighted": "合図の重みを使うか。Falseは重み1で、向きがある合図を全部建てる"
#   },
#   "戻り値": [
#     "期間の中の合図の予測の時刻",
#     "取引の一覧",
#     "向きがあるのに合図の足が価格になく、除いた合図の数"
#   ]
# }
def _simulate_side(
    series: Series,
    version: _Version,
    period: tuple[int, int],
    costs: Costs,
    carry: InstrumentCarry | None,
    weighted: bool = False,
) -> tuple[np.ndarray, list[Trade], int]:
    signals = version.signals
    start_ms, end_ms = period
    inside = (signals["ts_ms"] >= start_ms) & (signals["ts_ms"] <= end_ms)
    ts_ms = signals["ts_ms"][inside].astype(np.int64)
    direction = signals["direction"][inside]
    bar_ms = ts_ms - MINUTE_MS
    positions = np.searchsorted(series.ts_ms, bar_ms)
    found = positions < len(series.ts_ms)
    found[found] = series.ts_ms[positions[found]] == bar_ms[found]
    stop = np.full(len(series.ts_ms), np.nan)
    stop[positions[found]] = signals["stop_width"][inside][found]
    used = found & (direction != 0)
    weight = None
    if weighted:
        # 重み0の合図は建てない。重みが全部1なら、重みなしと同じなので渡さない
        saved = np.asarray(signals["weight"], dtype=np.float64)[inside]
        used &= saved > 0
        if not (saved[used] == 1.0).all():
            weight = np.ones(len(series.ts_ms))
            weight[positions[used]] = saved[used]
    trades = simulate(
        series,
        zip(positions[used].tolist(), direction[used].tolist(), strict=True),
        horizon_min=version.meta["horizon_min"],
        stop=stop,
        costs=costs,
        market=venue_market(version.meta["input"]["source"]),
        carry=carry,
        weight=weight,
    )
    return ts_ms, trades, int(np.count_nonzero(~found & (direction != 0)))


# {
#   "責務": {"_summary": "1つの版の、比べる成績をまとめる"},
#   "処理": ["指定の日の全部で日ごとの成績を求め、比べる項目を選ぶ"],
#   "引数": {
#     "ts_ms": "期間の中の合図の予測の時刻", "trades": "取引の一覧",
#     "missing": "合図の足がなく除いた数", "open_days": "市場が開いた取引日"
#   },
#   "戻り値": {"summary": "行の数、除いた合図の数、日の数、日ごとの成績、取引の数、損益の合計"}
# }
def _summary(
    ts_ms: np.ndarray, trades: list[Trade], missing: int, open_days: Iterable[int]
) -> dict[str, Any]:
    daily = daily_performance(trades, lambda value: int(trading_day(value)), open_days)
    return {
        "rows": len(ts_ms),
        "missing_prices": missing,
        "days": daily["days"],
        "mean": daily["mean"],
        "win_day_ratio": daily["win_day_ratio"],
        "trades": len(trades),
        "worst": daily["worst"],
        "total": daily["total"],
    }


# {
#   "責務": {"_group_results": "全部の群の版と1つの群を外した版の組から、群の採用を判定する"},
#   "処理": [
#     "時間幅が240か1440で、後の版が全部の群を持ち、前の版が1つの群だけを外した組を選ぶ",
#     "群と、取得元、銘柄、時間幅の組ごとに、前と後の1日の平均損益の中央値を求める",
#     "後の中央値が前を上回る組を数える",
#     "組が10組の場合だけ、6組以上で採用にする"
#   ],
#   "引数": {"pairs": "比較の行"},
#   "戻り値": {
#     "groups": "群の順の、group、tested、wins、adopted(判定しない場合はNone)、units"
#   },
#   "補足": ["中央値は、手法と方式の組の値で求めます。値がない場合は上回ったと数えません"]
# }
def _group_results(pairs: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    every = tuple(FEATURE_GROUPS)
    found: dict[str, dict[tuple[Any, ...], list[Mapping[str, Any]]]] = {}
    for pair in pairs:
        old, new = set(pair["before_groups"]), tuple(pair["after_groups"])
        removed = set(new) - old
        full = new == every and old < set(new) and len(removed) == 1
        if full and pair["horizon_min"] in _GROUP_HORIZONS:
            unit = (pair["source"], pair["symbol"], pair["horizon_min"])
            found.setdefault(removed.pop(), {}).setdefault(unit, []).append(pair)
    results = []
    for group in (name for name in every if name in found):
        units = []
        for (source, symbol, horizon_min), rows in found[group].items():
            before, after = (_median(rows, side) for side in ("before", "after"))
            units.append(
                {
                    "source": source,
                    "symbol": symbol,
                    "horizon_min": horizon_min,
                    "pairs": len(rows),
                    "before_median": before,
                    "after_median": after,
                    "won": before is not None and after is not None and after > before,
                }
            )
        wins = sum(unit["won"] for unit in units)
        adopted = wins >= _ADOPT_WINS if len(units) == ADOPT_UNITS else None
        results.append(
            {
                "group": group,
                "tested": len(units),
                "wins": wins,
                "adopted": adopted,
                "units": units,
            }
        )
    return results


# {
#   "責務": {"_median": "比較の行の、片方の版の1日の平均損益の中央値を返す"},
#   "処理": ["値がある行の中央値を求める"],
#   "引数": {"rows": "1つの組の比較の行", "side": "beforeかafter"},
#   "戻り値": {"median": "中央値。値がなければNone"}
# }
def _median(rows: Sequence[Mapping[str, Any]], side: str) -> float | None:
    values = [row[side]["mean"] for row in rows if row[side]["mean"] is not None]
    return float(np.median(values)) if values else None
