# {
#   "責務": {
#     "guard": "版の採用に、試行数の補正、乱数基準、安定性、ラベルのシャッフル検定の関門を加える"
#   },
#   "補足": [
#     "既存の基準に足すだけで、緩めません。関門を外す設定はありません",
#     "価格は読みません。呼ぶ側が渡す成績と価格の系列だけを使います",
#     "設計は docs/features/overfitting-guard.md です"
#   ]
# }
import json
import math
from collections.abc import Iterable, Mapping, Sequence
from statistics import NormalDist
from typing import Any

import numpy as np

from fx_trader.predict.config import GuardConfig
from fx_trader.predict.trials import market_key

# 標準正規分布の最大値の期待値に使う、オイラーの定数
_EULER = 0.5772156649015329
_NORMAL = NormalDist()
# 診断コマンドの試行の種類。検定した鍵を試行数に数える
DIAGNOSE_KIND = "diagnose"


# {
#   "責務": {"expected_max_normal": "N個の標準正規分布の最大値の期待値を近似で返す"},
#   "処理": ["Bailey と López de Prado の近似式を使う。N=1は0"],
#   "引数": {"trials": "試行数N(1以上)"},
#   "戻り値": {"value": "偶然で出る最大のzの期待値"}
# }
def expected_max_normal(trials: int) -> float:
    if trials <= 1:
        return 0.0
    first = _NORMAL.inv_cdf(1 - 1 / trials)
    second = _NORMAL.inv_cdf(1 - 1 / (trials * math.e))
    return (1 - _EULER) * first + _EULER * second


# {
#   "責務": {"corrected_level": "試行数で補正した、片側の水準を返す"},
#   "処理": ["1からα/Nを引く"],
#   "引数": {"trials": "試行数N(1以上)", "alpha": "偶然に採用してよい確率"},
#   "戻り値": {"level": "0から1の水準"}
# }
def corrected_level(trials: int, alpha: float) -> float:
    return 1 - alpha / max(1, trials)


# {
#   "責務": {"required_z": "日の平均損益の下限の計算に必要な、標準偏差の倍数を返す"},
#   "処理": [
#     "bonferroniは、補正した水準の点にする",
#     "deflatedは、αの水準の点に、偶然の最大の期待値を足す"
#   ],
#   "引数": {"trials": "試行数N", "alpha": "偶然に採用してよい確率", "correction": "補正の方法"},
#   "戻り値": {"z": "Nが増えると大きくなる値。N=1は約1.645"},
#   "エラー": {"ValueError": "知らない補正の方法"}
# }
def required_z(trials: int, alpha: float, correction: str) -> float:
    if correction == "bonferroni":
        return _NORMAL.inv_cdf(corrected_level(trials, alpha))
    if correction == "deflated":
        return _NORMAL.inv_cdf(1 - alpha) + expected_max_normal(max(1, trials))
    raise ValueError(f"知らない補正の方法です: {correction}")


# {
#   "責務": {"corrected_lower": "日の平均損益の、補正した片側の下限を返す"},
#   "処理": ["平均から、z × 標準偏差 ÷ √日数を引く"],
#   "引数": {"daily": "日ごとの損益", "z": "標準偏差の倍数"},
#   "戻り値": {"lower": "下限。日が2日未満か、標準偏差が0ならNone"}
# }
def corrected_lower(daily: Sequence[float], z: float) -> float | None:
    values = np.asarray(daily, dtype=np.float64)
    if len(values) < 2:
        return None
    spread = float(values.std(ddof=1))
    if not spread > 0:
        return None
    return float(values.mean() - z * spread / math.sqrt(len(values)))


# {
#   "責務": {"trial_key": "試行の記録が表す、版と設定の組を返す"},
#   "処理": ["手法、方式、取得元、guard以外の設定をJSONにする"],
#   "引数": {"record": "学習の試行の記録"},
#   "戻り値": {"key": "同じ設定なら同じ文字列"}
# }
def trial_key(record: Mapping[str, Any]) -> str:
    config = {k: v for k, v in (record.get("config") or {}).items() if k != "guard"}
    parts = [record.get("method"), record.get("decision"), record.get("source"), config]
    return json.dumps(parts, sort_keys=True, default=str)


# {
#   "責務": {
#     "count_trials": "同じ市場と時間幅で、検証の期間が重なって試した、異なる設定の数を数える"
#   },
#   "処理": [
#     "成功した学習の試行から、市場、時間幅、検証の期間が合うものを選ぶ",
#     "設定の同一性で重複を除き、今回の組の鍵を加えて数える",
#     "成功した診断(種類diagnose)の試行は、期間が合えば、検定した鍵ごとに数える"
#   ],
#   "引数": {
#     "trials": "store.trials()の一覧", "symbol": "銘柄", "horizon_min": "時間幅(分)",
#     "period": "検証の最初と最後の予測の時刻(ミリ秒)", "extra": "今回の組のtrial_key"
#   },
#   "戻り値": {"count": "試行数N。1以上"}
# }
def count_trials(
    trials: Iterable[Mapping[str, Any]],
    *,
    symbol: str,
    horizon_min: int,
    period: tuple[int, int],
    extra: Iterable[str] = (),
) -> int:
    market, keys = market_key(symbol), set(extra)
    for record in trials:
        kind = record.get("kind")
        if kind not in ("train", DIAGNOSE_KIND) or record.get("status") != "ok":
            continue
        if kind == "train" and "results" not in record:
            continue
        if record.get("horizon_min") != horizon_min:
            continue
        if market_key(str(record.get("symbol") or " ")) != market:
            continue
        periods = record.get("periods") or {}
        first, last = periods.get("test_first_ms"), periods.get("test_last_ms")
        if first is None or last is None or first > period[1] or period[0] > last:
            continue
        if kind == DIAGNOSE_KIND:
            # 診断は、検定した対象ごとの鍵を持つ。同じ鍵は1つ
            keys.update(str(key) for key in record.get("trial_keys") or [])
        else:
            keys.add(trial_key(record))
    return max(1, len(keys))


# {
#   "責務": {
#     "count_family_trials": "市場と期間によらず、指定の種類の鍵を全部合わせた試した数を数える"
#   },
#   "処理": [
#     "成功した試行のうち、指定の種類のものだけを選ぶ",
#     "診断や先行遅行のように鍵の一覧(trial_keys)を持つ試行は、その鍵を数える",
#     "学習の試行は、設定の同一性(trial_key)を鍵にする",
#     "今回の鍵(extra)を加え、重複を除いて数える"
#   ],
#   "引数": {
#     "trials": "store.trials()の一覧", "kinds": "数える試行の種類",
#     "extra": "今回の組の鍵"
#   },
#   "戻り値": {"count": "全体の試した数N。1以上"},
#   "補足": [
#     "count_trialsは、同じ市場と時間幅で検証の期間が重なる学習と診断だけを数えます",
#     "手法×銘柄×設定を束ねる統合の採用は、どの市場の試行も効くので、こちらの数で補正します"
#   ]
# }
def count_family_trials(
    trials: Iterable[Mapping[str, Any]],
    *,
    kinds: Iterable[str],
    extra: Iterable[str] = (),
) -> int:
    wanted, keys = set(kinds), set(extra)
    for record in trials:
        if record.get("kind") not in wanted or record.get("status") != "ok":
            continue
        listed = record.get("trial_keys")
        if listed:
            keys.update(str(key) for key in listed)
        elif record.get("kind") == "train" and "results" in record:
            keys.add(trial_key(record))
    return max(1, len(keys))


# {
#   "責務": {"wilson_lower": "勝ちの日の割合の、片側の信頼下限(ウィルソンの区間)を返す"},
#   "処理": ["勝ちの日の数と日数から、標準正規分布のz倍の下限を求める"],
#   "引数": {"wins": "勝ちの日の数", "days": "日数", "z": "標準偏差の倍数(試した数で補正した値)"},
#   "戻り値": {"lower": "0から1の下限。日数が0ならNone"}
# }
def wilson_lower(wins: int, days: int, z: float) -> float | None:
    if days <= 0:
        return None
    ratio = wins / days
    square = z * z
    centre = ratio + square / (2 * days)
    margin = z * math.sqrt(ratio * (1 - ratio) / days + square / (4 * days * days))
    return float(max(0.0, (centre - margin) / (1 + square / days)))


# {
#   "責務": {"win_day_summary": "日の損益から、勝ちの日の割合とその下限、日のシャープを求める"},
#   "処理": [
#     "損益が正の日を勝ちとして数える。損益0の日(全部見送りの日)は勝ちにしない",
#     "勝ちの日の割合のウィルソン下限を、試した数で補正したzで求める",
#     "日の平均÷標準偏差(日のシャープ)と、目標の割合に必要な値(正規分布の目標の分位)を比べる"
#   ],
#   "引数": {
#     "daily": "日の順の損益。日は日本時間7時で区切った取引日で、開いた日は全部入れる",
#     "target": "目標の勝ちの日の割合(例: 0.8)", "z": "下限に使う標準偏差の倍数"
#   },
#   "戻り値": {
#     "summary": [
#       "days、wins、flat_days、ratio、ratio_traded(損益0の日を除いた割合)、wilson_lower、",
#       "sharpe、required_sharpe、sharpe_gap、meets_target(下限が目標以上)"
#     ]
#   },
#   "補足": [
#     "見送りの日を分母から外すと割合が上がって見えるので、判定は ratio と wilson_lower で行います",
#     "required_sharpe は、日の損益が正規分布の時の目安です(0.8で約0.84)。裾が重い時は足りません"
#   ]
# }
def win_day_summary(daily: Sequence[float], target: float, z: float) -> dict[str, Any]:
    if not 0 < target < 1:
        raise ValueError(f"目標の割合は0と1の間にします: {target}")
    values = np.asarray(daily, dtype=np.float64)
    values = values[np.isfinite(values)]
    days = int(len(values))
    wins = int((values > 0).sum())
    flat = int((values == 0).sum())
    traded = days - flat
    spread = float(values.std(ddof=1)) if days >= 2 else 0.0
    sharpe = float(values.mean() / spread) if spread > 0 else None
    required = _NORMAL.inv_cdf(target)
    lower = wilson_lower(wins, days, z)
    return {
        "days": days,
        "wins": wins,
        "flat_days": flat,
        "ratio": wins / days if days else None,
        "ratio_traded": wins / traded if traded else None,
        "wilson_lower": lower,
        "sharpe": sharpe,
        "required_sharpe": float(required),
        "sharpe_gap": None if sharpe is None else float(sharpe - required),
        "meets_target": lower is not None and lower >= target,
    }


# {
#   "責務": {"stability": "検証の日を等分して、区間と日の偏りの基準を調べる"},
#   "処理": [
#     "日を時間の順にsegments個へ等分し、区間ごとの損益の合計を求める",
#     "プラスの区間の割合、最悪の区間の損失、上位の日の合計の割合を求める"
#   ],
#   "引数": {"daily": "日の順の損益", "config": "関門の設定"},
#   "戻り値": {
#     "values": "positive_segment_share、segment_pnl、worst_segment、top_day_share、total",
#     "criteria": "positive_segments、segment_loss、no_concentration"
#   },
#   "補足": [
#     "日が区間の数に満たない時や合計が0以下の時は、利益の偏りを判定できず、満たさないとみなします"
#   ]
# }
def stability(daily: Sequence[float], config: GuardConfig) -> dict[str, Any]:
    values = np.asarray(daily, dtype=np.float64)
    enough = len(values) >= config.segments
    sums = [float(part.sum()) for part in np.array_split(values, config.segments)] if enough else []
    total = float(values.sum())
    share = float(np.mean(np.asarray(sums) > 0)) if sums else None
    worst = min(sums) if sums else None
    top = None
    if enough and total > 0:
        count = max(1, math.ceil(config.top_day_fraction * len(values)))
        top = float(np.sort(values)[::-1][:count].sum() / total)
    limit = config.max_segment_loss_ratio * total
    loss_ok = worst is not None and total > 0 and (worst >= 0 or -worst <= limit)
    return {
        "values": {
            "positive_segment_share": share,
            "segment_pnl": sums,
            "worst_segment": worst,
            "top_day_share": top,
            "total": total,
        },
        "criteria": {
            "positive_segments": share is not None and share > config.min_positive_segment_share,
            "segment_loss": bool(loss_ok),
            "no_concentration": top is not None and top <= config.max_top_day_share,
        },
    }


# {
#   "責務": {"assess_guard": "成績から、試行数の補正と安定性の基準を調べる"},
#   "処理": [
#     "試行数から、補正した水準とzを求める",
#     "日の平均損益の補正した下限と、安定性を調べる",
#     "乱数基準とシャッフル検定は、まだ調べていない印にする"
#   ],
#   "引数": {"daily": "日の順の損益", "trial_count": "試行数N", "config": "関門の設定"},
#   "戻り値": {
#     "guard": "trial_count、alpha、correction、level、z、criteria、values、evaluated"
#   }
# }
def assess_guard(daily: Sequence[float], trial_count: int, config: GuardConfig) -> dict[str, Any]:
    z = required_z(trial_count, config.alpha, config.correction)
    lower = corrected_lower(daily, z)
    steady = stability(daily, config)
    return {
        "trial_count": int(trial_count),
        "alpha": config.alpha,
        "correction": config.correction,
        "level": corrected_level(trial_count, config.alpha),
        "z": z,
        "criteria": {
            "interval_low_corrected": lower is not None and lower > 0,
            "beats_random": False,
            **steady["criteria"],
        },
        "values": {"corrected_lower": lower} | steady["values"],
        "evaluated": {"beats_random": False, "beats_shuffle": False},
    }


# {
#   "責務": {"random_runs_for": "試行数に合わせた、乱数売買の回数を返す"},
#   "処理": ["N/αを、設定の下限と上限の間にする"],
#   "引数": {"trial_count": "試行数N", "config": "関門の設定"},
#   "戻り値": {"runs": "回数"}
# }
def random_runs_for(trial_count: int, config: GuardConfig) -> int:
    wanted = math.ceil(trial_count / config.alpha)
    return min(config.random_runs_max, max(config.random_runs, wanted))


# {
#   "責務": {"random_baseline": "同じ費用と取引数の乱数売買の分布を作る"},
#   "処理": ["strategies.runsの乱数売買を呼ぶ。循環の読み込みを避けるため、中で読み込む"],
#   "引数": {
#     "series": "1分足", "horizon_min": "時間幅(分)", "atr_multiple": "損切りの倍率",
#     "costs": "費用", "step_min": "予測の間隔(分)", "rule": "取引日の規則",
#     "trade_count": "版の取引数", "window": "検証の最初と最後の予測の時刻",
#     "runs": "回数", "seed": "乱数の種"
#   },
#   "戻り値": {"dist": "RandomDistribution"},
#   "エラー": {"ValueError": "乱数売買の候補の時刻がない"}
# }
def random_baseline(
    series: Any,
    *,
    horizon_min: int,
    atr_multiple: float,
    costs: Any,
    step_min: int,
    rule: Any,
    trade_count: int,
    window: tuple[int, int],
    runs: int,
    seed: int,
) -> Any:
    from fx_trader.strategies.runs import RunSettings, random_distribution
    from fx_trader.strategies.signals import StrategySettings

    settings = RunSettings(horizon_min, atr_multiple, costs, StrategySettings(step_min=step_min))
    return random_distribution(
        series, settings, rule, runs=runs, seed=seed, trade_count=trade_count, window=window
    )


# {
#   "責務": {"apply_random": "乱数基準の結果を、補正した水準で判定して関門の結果に加える"},
#   "処理": [
#     "乱数の分布の、補正した水準の点を求める",
#     "版の日の平均損益が、その点を超えたか調べる。同じ値は超えていない"
#   ],
#   "引数": {
#     "guard": "assess_guardの結果。書き換える", "mean": "版の日の平均損益",
#     "dist": "乱数の分布"
#   },
#   "戻り値": {"guard": "同じ辞書"}
# }
def apply_random(guard: dict[str, Any], mean: float | None, dist: Any) -> dict[str, Any]:
    threshold = dist.quantile(guard["level"])
    runs = int(len(dist.mean))
    guard["criteria"]["beats_random"] = mean is not None and bool(mean > threshold)
    guard["evaluated"]["beats_random"] = True
    guard["values"] |= {
        "random_mean": mean,
        "random_threshold": threshold,
        "random_runs": runs,
        "random_rank": dist.rank(mean),
        # 回数が足りない時は、水準の点の代わりに分布の最大を使っている
        "random_resolvable": (1 - guard["level"]) * runs >= 1,
    }
    return guard


# {
#   "責務": {"shuffle_change": "検証できる行の正解を、時間のブロック単位で並べ替える"},
#   "処理": [
#     "正解がある行を順に並べ、block_rows行ずつのブロックにする",
#     "端数のブロックは動かさず、残りのブロックの順を乱数で入れ替える"
#   ],
#   "引数": {
#     "change": "行ごとの正解の変化", "valid": "正解がある行はTrue",
#     "block_rows": "ブロックの行数", "rng": "乱数"
#   },
#   "戻り値": {"shuffled": "changeと同じ長さの配列。正解がない行は元のまま"},
#   "補足": ["ブロックが2つ以上あれば、元の並びと違う並べ方にします(10回まで引き直す)"]
# }
def shuffle_change(
    change: np.ndarray, valid: np.ndarray, block_rows: int, rng: np.random.Generator
) -> np.ndarray:
    rows = np.flatnonzero(valid)
    blocks = len(rows) // block_rows
    order = np.arange(blocks)
    for _ in range(10):
        order = rng.permutation(blocks)
        if blocks < 2 or not np.array_equal(order, np.arange(blocks)):
            break
    shuffled = np.array(change, dtype=np.float64, copy=True)
    for place, source in enumerate(order):
        target = rows[place * block_rows : (place + 1) * block_rows]
        origin = rows[source * block_rows : (source + 1) * block_rows]
        shuffled[target] = change[origin]
    return shuffled


# {
#   "責務": {"shuffle_block_rows": "並べ替えるブロックの行数を返す"},
#   "処理": ["ブロックの分を、時間幅以上にして、予測の間隔の行数に切り上げる"],
#   "引数": {"horizon_min": "時間幅(分)", "step_min": "予測の間隔(分)", "config": "関門の設定"},
#   "戻り値": {"rows": "行数(1以上)"}
# }
def shuffle_block_rows(horizon_min: int, step_min: int, config: GuardConfig) -> int:
    return max(1, math.ceil(max(config.shuffle_block_min, horizon_min) / step_min))


# {
#   "責務": {"apply_shuffle": "シャッフル検定の結果を判定して関門の結果に加える"},
#   "処理": [
#     "使えた回数がshuffle_runsに満たなければ、満たさないとする",
#     "本物の日の平均損益が、シャッフルの分布のshuffle_levelの点を超えたか調べる"
#   ],
#   "引数": {
#     "guard": "assess_guardの結果。書き換える", "real": "本物の日の平均損益",
#     "null": "シャッフルした回ごとの日の平均損益", "config": "関門の設定"
#   },
#   "戻り値": {"guard": "同じ辞書"}
# }
def apply_shuffle(
    guard: dict[str, Any], real: float | None, null: Sequence[float], config: GuardConfig
) -> dict[str, Any]:
    values = np.asarray(null, dtype=np.float64)
    enough = len(values) >= config.shuffle_runs > 0
    threshold = float(np.quantile(values, config.shuffle_level)) if len(values) else None
    p_value = (1 + int((values >= real).sum())) / (len(values) + 1) if real is not None else None
    guard["criteria"]["beats_shuffle"] = bool(
        enough and real is not None and threshold is not None and real > threshold
    )
    guard["evaluated"]["beats_shuffle"] = True
    guard["values"] |= {
        "shuffle_real": real,
        "shuffle_threshold": threshold,
        "shuffle_runs": int(len(values)),
        "shuffle_p_value": p_value,
    }
    return guard


# {
#   "責務": {"guard_passes": "関門の、調べ済みの基準が全部真か返す"},
#   "処理": ["まだ調べていない乱数基準とシャッフル検定を除いて、全部真か調べる"],
#   "引数": {"guard": "関門の結果"},
#   "戻り値": {"passed": "全部真ならTrue"}
# }
def guard_passes(guard: Mapping[str, Any]) -> bool:
    return all(
        value for name, value in guard["criteria"].items() if guard["evaluated"].get(name, True)
    )


# {
#   "責務": {"merge_criteria": "既存の採用の基準に、関門の基準を足して採用を決め直す"},
#   "処理": [
#     "既存のadoptedを除いた基準に、関門の基準を足す",
#     "シャッフル検定を行わなかった場合は、beats_shuffleを足さない",
#     "調べなかった乱数基準は、満たさないとして足す",
#     "全部の積をadoptedにする"
#   ],
#   "引数": {"criteria": "meets_criteriaの結果", "guard": "関門の結果"},
#   "戻り値": {"criteria": "足した基準。adoptedは全部の積"}
# }
def merge_criteria(criteria: Mapping[str, bool], guard: Mapping[str, Any]) -> dict[str, bool]:
    merged = {key: value for key, value in criteria.items() if key != "adopted"}
    merged |= {
        name: bool(value)
        for name, value in guard["criteria"].items()
        if name != "beats_shuffle" or guard["evaluated"]["beats_shuffle"]
    }
    return merged | {"adopted": all(merged.values())}
