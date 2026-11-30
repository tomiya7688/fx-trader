# {
#   "責務": {"evaluate": "外部の予想役ごとの予測力を、無条件と場面別に測る"},
#   "補足": [
#     "測るのは、順位相関IC、年ごとのIC、費用を引いた損益、乱数売買との比較、試した数の補正です",
#     "合図の向きは手法本来の向き(正が上)で測ります。向きを学習で替えた結果ではありません",
#     "損益は backtest.simulate で、strategies.runs と同じ費用、損切り、全決済の規則で出します",
#     "乱数基準は guard.random_baseline(strategies.runsの乱数売買)、補正は assess_guard です",
#     "試した数は、同じ市場と時間幅で記録済みの外部の予想役の数に、今回の数を足します",
#     "読む足は呼ぶ側が渡します。最終確認の境目より後を渡さないでください"
#   ]
# }
import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict
from typing import Any

import numpy as np

from fx_trader.external.experts import external_inputs, external_names
from fx_trader.external.signals import SignalSettings
from fx_trader.models import MINUTE_MS
from fx_trader.predict.backtest import Costs, Trade, simulate
from fx_trader.predict.config import GuardConfig
from fx_trader.predict.evaluate import stop_widths
from fx_trader.predict.guard import (
    apply_random,
    assess_guard,
    guard_passes,
    random_baseline,
    random_runs_for,
)
from fx_trader.predict.labels import make_labels
from fx_trader.predict.series import Series
from fx_trader.predict.sessions import FX_CRYPTO_RULE, SessionRule
from fx_trader.predict.trials import market_key
from fx_trader.strategies.runs import _open_days
from fx_trader.strategies.tables import scenes_of

# 記録する試行の種類
TRIAL_KIND = "external"
# ICを出すのに必要な行の数
_MIN_IC_ROWS = 30
# 場面ごとのICを出すのに必要な行の数
DEFAULT_MIN_SCENE_ROWS = 200


# {
#   "責務": {"rank_ic": "合図と結果の順位相関(スピアマン)を返す"},
#   "処理": ["両方が有限な行だけを使う", "同じ値は平均の順位にして、順位のピアソン相関を求める"],
#   "引数": {"x": "合図", "y": "結果"},
#   "戻り値": {"ic": "-1から1。有効な行が30未満か、どちらかが一定ならNone"}
# }
def rank_ic(x: np.ndarray, y: np.ndarray) -> float | None:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    keep = np.isfinite(x) & np.isfinite(y)
    if keep.sum() < _MIN_IC_ROWS:
        return None
    rx, ry = _ranks(x[keep]), _ranks(y[keep])
    rx -= rx.mean()
    ry -= ry.mean()
    denominator = float(np.sqrt((rx * rx).sum() * (ry * ry).sum()))
    if denominator <= 0:
        return None
    return float((rx * ry).sum() / denominator)


# {
#   "責務": {"_ranks": "値の順位を返す。同じ値は平均の順位"},
#   "引数": {"x": "値"},
#   "戻り値": {"ranks": "1から数えた順位"}
# }
def _ranks(x: np.ndarray) -> np.ndarray:
    _, inverse, counts = np.unique(x, return_inverse=True, return_counts=True)
    last = np.cumsum(counts)
    return (last - (counts - 1) / 2.0)[inverse]


# {
#   "責務": {"ic_by_key": "行をキーごとに分けて、キーごとのICと行数を返す"},
#   "引数": {
#     "keys": "行ごとのキー(整数)", "x": "合図", "y": "結果", "min_rows": "出すのに必要な行数"
#   },
#   "戻り値": {"table": "キーの昇順の、{key: {n, ic}}。行数が足りないキーは含めない"}
# }
def ic_by_key(
    keys: np.ndarray, x: np.ndarray, y: np.ndarray, min_rows: int = _MIN_IC_ROWS
) -> dict[int, dict[str, Any]]:
    keys, x, y = np.asarray(keys), np.asarray(x, float), np.asarray(y, float)
    table: dict[int, dict[str, Any]] = {}
    for key in np.unique(keys):
        mask = (keys == key) & np.isfinite(x) & np.isfinite(y)
        count = int(mask.sum())
        if count < max(min_rows, _MIN_IC_ROWS):
            continue
        ic = rank_ic(x[mask], y[mask])
        if ic is not None:
            table[int(key)] = {"n": count, "ic": ic}
    return table


# {
#   "責務": {"utc_year": "UTCエポックミリ秒を、UTCの年にする"},
#   "引数": {"ts_ms": "ミリ秒の配列"},
#   "戻り値": {"years": "整数の年"}
# }
def utc_year(ts_ms: np.ndarray) -> np.ndarray:
    return np.asarray(ts_ms, dtype="datetime64[ms]").astype("datetime64[Y]").astype(int) + 1970


# {
#   "責務": {"daily_pnl": "取引から、取引日ごとの損益の合計の列を作る"},
#   "処理": ["取引を決済の日に合計する", "市場が開いた日で取引がない日は0にして、日の順に並べる"],
#   "引数": {"trades": "取引", "rule": "規則", "open_days": "開いた日の集合"},
#   "戻り値": {"daily": "日の順の損益(割合)"}
# }
def daily_pnl(trades: Iterable[Trade], rule: SessionRule, open_days: set[int]) -> list[float]:
    totals: dict[int, float] = {}
    for trade in trades:
        day = int(rule.trading_day(trade.exit_ms))
        totals[day] = totals.get(day, 0.0) + trade.pnl_rate
    return [totals.get(day, 0.0) for day in sorted(open_days | totals.keys())]


# {
#   "責務": {"trial_keys": "今回の評価で試した、予想役と条件の鍵の一覧を返す"},
#   "引数": {
#     "names": "予想役の名前", "horizon_min": "時間幅", "step_min": "予測の間隔",
#     "settings": "合図の設定"
#   },
#   "戻り値": {"keys": "鍵の一覧。名前と、条件の設定ごとに異なる"}
# }
def trial_keys(
    names: Sequence[str], horizon_min: int, step_min: int, settings: SignalSettings
) -> list[str]:
    condition = json.dumps(asdict(settings), sort_keys=True)
    return [f"{name}|{horizon_min}|{step_min}|{condition}" for name in names]


# {
#   "責務": {"count_external_trials": "記録済みの試行と今回の鍵から、試した数を返す"},
#   "処理": ["種類がexternalで成功した、同じ市場と時間幅の試行の鍵を集める", "今回の鍵を足す"],
#   "引数": {
#     "trials": "store.trials()の一覧", "symbol": "銘柄", "horizon_min": "時間幅",
#     "keys": "今回の鍵"
#   },
#   "戻り値": {"count": "試した数。1以上"}
# }
def count_external_trials(
    trials: Iterable[Mapping[str, Any]], *, symbol: str, horizon_min: int, keys: Iterable[str]
) -> int:
    found = set(keys)
    market = market_key(symbol)
    for record in trials:
        if record.get("kind") != TRIAL_KIND or record.get("status") != "ok":
            continue
        if record.get("horizon_min") != horizon_min:
            continue
        if market_key(str(record.get("symbol") or " ")) != market:
            continue
        found.update(str(key) for key in record.get("trial_keys") or [])
    return max(1, len(found))


# {
#   "責務": {"evaluate_externals": "外部の予想役ごとに、IC、損益、乱数基準、関門を求める"},
#   "処理": [
#     "予測の間隔の行(使う最後の1分足の位置)と、正解と、ATRと、場面を作る",
#     "予想役ごとに、無条件、年ごと、場面ごとのICを求める",
#     "合図の向きで建てた模擬の損益を求め、同じ取引数の乱数売買と比べ、補正した関門を判定する"
#   ],
#   "引数": {
#     "series": "1分足(開始より前の足を含めてよい)", "start_ms": "測る予測の時刻の開始",
#     "horizon_min": "時間幅(分)", "step_min": "予測の間隔(分)", "atr_multiple": "損切りの倍率",
#     "costs": "費用", "rule": "取引日の規則", "settings": "合図の設定",
#     "names": "予想役。なければ全部", "guard": "関門の設定",
#     "trial_count": "試した数(補正に使う)。なければ今回の予想役の数",
#     "random_runs": "乱数売買の回数。なければ関門の設定から試した数に合わせる",
#     "min_scene_rows": "場面ごとのICに必要な行数"
#   },
#   "戻り値": {
#     "result": "period、trial_count、experts(予想役ごとの結果)、trial_keys。"
#   },
#   "エラー": {"ValueError": "測れる行がない、乱数売買の候補がない"}
# }
def evaluate_externals(
    series: Series,
    *,
    start_ms: int,
    horizon_min: int,
    step_min: int,
    atr_multiple: float,
    costs: Costs,
    rule: SessionRule = FX_CRYPTO_RULE,
    settings: SignalSettings | None = None,
    names: Sequence[str] | None = None,
    guard: GuardConfig | None = None,
    trial_count: int | None = None,
    random_runs: int | None = None,
    min_scene_rows: int = DEFAULT_MIN_SCENE_ROWS,
) -> dict[str, Any]:
    settings = settings or SignalSettings(bar_min=step_min)
    guard = guard or GuardConfig()
    chosen = tuple(names) if names is not None else external_names()
    keys = trial_keys(chosen, horizon_min, step_min, settings)
    tried = trial_count if trial_count is not None else len(keys)
    ts = series.ts_ms
    predicted_all = ts + MINUTE_MS
    on_grid = predicted_all % (step_min * MINUTE_MS) == 0
    index = np.flatnonzero(on_grid & (predicted_all >= start_ms))
    predicted = predicted_all[index]
    index = index[np.asarray(rule.prediction_window(predicted, horizon_min))]
    if not len(index):
        raise ValueError("測れる予測の時刻がありません")
    predicted = predicted_all[index]
    labels = make_labels(series, index, horizon_min, rule)
    stop = stop_widths(series, rule.stop_basis_min(horizon_min), atr_multiple)
    atr = stop[index] / atr_multiple
    scene_ts, scene_codes = scenes_of(series, step_min, rule)
    at = np.searchsorted(scene_ts, predicted)
    hit = (at < len(scene_ts)) & (scene_ts[np.minimum(at, len(scene_ts) - 1)] == predicted)
    scene = np.where(hit, scene_codes[np.minimum(at, len(scene_codes) - 1)], -1).astype(int)
    inputs = external_inputs(series, index, settings, chosen)
    # 結果は、ATRを1とした変化にそろえて、行の間で比べやすくする
    outcome = np.where(labels.valid & (atr > 0), labels.change / np.where(atr > 0, atr, 1), np.nan)
    year = utc_year(predicted)
    window = (int(predicted[0]), int(predicted[-1]))
    open_days = _open_days(series, rule, window)
    results = []
    for name in chosen:
        results.append(
            _evaluate_one(
                name, inputs[name], outcome, year, scene, index, predicted,
                series, stop, costs, rule, horizon_min, atr_multiple, step_min, window,
                open_days, guard, tried, random_runs, min_scene_rows,
            )
        )  # fmt: skip
    return {
        "period": {"first_ms": window[0], "last_ms": window[1]},
        "rows": int(len(index)),
        "valid_rows": int(np.isfinite(outcome).sum()),
        "horizon_min": horizon_min,
        "step_min": step_min,
        "trial_count": int(tried),
        "trial_keys": keys,
        "experts": results,
    }


# {
#   "責務": {"_evaluate_one": "予想役1つの結果を作る"},
#   "処理": [
#     "無条件、年ごと、場面ごとのICを求める",
#     "合図の向きで模擬の取引を作り、日ごとの損益、場面ごとの損益を求める",
#     "同じ取引数の乱数売買の分布と、試した数の補正で関門を判定する"
#   ],
#   "引数": {"...": "evaluate_externalsが作った行の配列と設定"},
#   "戻り値": {"result": "予想役の結果の辞書"}
# }
def _evaluate_one(
    name: str,
    signal: np.ndarray,
    outcome: np.ndarray,
    year: np.ndarray,
    scene: np.ndarray,
    index: np.ndarray,
    predicted: np.ndarray,
    series: Series,
    stop: np.ndarray,
    costs: Costs,
    rule: SessionRule,
    horizon_min: int,
    atr_multiple: float,
    step_min: int,
    window: tuple[int, int],
    open_days: set[int],
    guard: GuardConfig,
    tried: int,
    random_runs: int | None,
    min_scene_rows: int,
) -> dict[str, Any]:
    by_year = ic_by_key(year, signal, outcome)
    yearly = {key: row["ic"] for key, row in by_year.items()}
    ic = rank_ic(signal, outcome)
    ics = list(yearly.values())
    # ICが正(合図の向きが当たった)の年の割合
    positive = float(np.mean([value > 0 for value in ics])) if ics else None
    direction = np.sign(np.where(np.isfinite(signal), signal, 0.0)).astype(int)
    take = np.flatnonzero(direction != 0)
    trades = simulate(
        series,
        zip(index[take].tolist(), direction[take].tolist(), strict=True),
        horizon_min=horizon_min,
        stop=stop,
        costs=costs,
        rule=rule,
    )
    daily = daily_pnl(trades, rule, open_days)
    mean = float(np.mean(daily)) if daily else None
    result: dict[str, Any] = {
        "name": name,
        "signal_rows": int(len(take)),
        "ic": ic,
        "ic_by_year": yearly,
        "positive_year_share": positive,
        "ic_by_scene": ic_by_key(scene, signal, outcome, min_scene_rows),
        "trades": len(trades),
        "mean_daily": mean,
        "total": float(sum(daily)),
        "scene_net": _scene_net(trades, predicted, scene),
        "guard": None,
        "passes": False,
        "note": None,
    }
    if not trades or not daily:
        result["note"] = "取引がない"
        return result
    verdict = assess_guard(daily, tried, guard)
    try:
        dist = random_baseline(
            series,
            horizon_min=horizon_min,
            atr_multiple=atr_multiple,
            costs=costs,
            step_min=step_min,
            rule=rule,
            trade_count=len(trades),
            window=window,
            runs=random_runs or random_runs_for(tried, guard),
            seed=guard.random_seed,
        )
    except ValueError as error:
        result["note"] = f"乱数基準を作れない: {error}"
        result["guard"] = verdict
        return result
    apply_random(verdict, mean, dist)
    result["guard"] = verdict
    result["passes"] = bool(guard_passes(verdict))
    result["random_rank"] = dist.rank(mean)
    return result


# {
#   "責務": {"_scene_net": "取引を、建てた時刻の場面ごとに、件数と損益の平均と勝率にまとめる"},
#   "処理": ["取引の建値の足の1分前を予測の時刻として、その行の場面を探す"],
#   "引数": {"trades": "取引", "predicted": "行の予測の時刻", "scene": "行の場面"},
#   "戻り値": {"table": "場面の昇順の、{scene: {count, mean_pnl_rate, win_rate}}"}
# }
def _scene_net(
    trades: Sequence[Trade], predicted: np.ndarray, scene: np.ndarray
) -> dict[int, dict[str, float]]:
    groups: dict[int, list[float]] = {}
    for trade in trades:
        at = int(np.searchsorted(predicted, trade.entry_ms - MINUTE_MS))
        if at < len(predicted) and predicted[at] == trade.entry_ms - MINUTE_MS and scene[at] >= 0:
            groups.setdefault(int(scene[at]), []).append(trade.pnl_rate)
    return {
        code: {
            "count": len(values),
            "mean_pnl_rate": float(np.mean(values)),
            "win_rate": float(np.mean(np.asarray(values) > 0)),
        }
        for code, values in sorted(groups.items())
    }


# {
#   "責務": {"render": "結果を、画面に出す文にする"},
#   "引数": {"result": "evaluate_externalsの結果"},
#   "戻り値": {"text": "複数行の文"}
# }
def render(result: Mapping[str, Any]) -> str:
    lines = [
        f"時間幅 {result['horizon_min']}分、予測の間隔 {result['step_min']}分、"
        f"行 {result['rows']}(正解あり {result['valid_rows']})、試した数 {result['trial_count']}"
    ]
    for item in result["experts"]:
        ic = item["ic"]
        lines.append(
            f"{item['name']}: IC {_fmt(ic)} 勝ち年 {_fmt(item['positive_year_share'])} "
            f"取引 {item['trades']} 1日平均 {_fmt(item['mean_daily'], 6)} "
            f"乱数順位 {_fmt(item.get('random_rank'))} "
            f"関門 {'通過' if item['passes'] else '未通過'}"
            + (f" ({item['note']})" if item["note"] else "")
        )
        if item["ic_by_year"]:
            lines.append(
                "  年ごとのIC: "
                + " ".join(f"{year}:{value:+.3f}" for year, value in item["ic_by_year"].items())
            )
        strong = sorted(item["ic_by_scene"].items(), key=lambda pair: -abs(pair[1]["ic"]))[:3]
        if strong:
            lines.append(
                "  場面別IC(上位): "
                + " ".join(f"{scene}:{row['ic']:+.3f}(n={row['n']})" for scene, row in strong)
            )
    return "\n".join(lines)


# {
#   "責務": {"_fmt": "値を、表示の文字にする"},
#   "引数": {"value": "値かNone", "digits": "小数の桁"},
#   "戻り値": {"text": "文字。Noneは-"}
# }
def _fmt(value: float | None, digits: int = 3) -> str:
    return "-" if value is None else f"{value:+.{digits}f}"
