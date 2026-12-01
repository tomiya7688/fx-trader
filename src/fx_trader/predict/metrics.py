# {
#   "責務": {
#     "metrics": "予測と模擬の売買の成績、日ごとの採用の基準、比較用の指標の多数決を計算する"
#   },
#   "補足": [
#     "対象の行がない値はNoneにします",
#     "結果は記録できるように、Pythonの型で返します"
#   ]
# }
from collections.abc import Callable, Iterable, Mapping, Sequence
from statistics import NormalDist
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from fx_trader.predict.backtest import Trade
from fx_trader.predict.features import Features

# 符号の向きに投票する指標
_TREND_NAMES = ("ma_cross", "macd_hist", "donchian", "ret_15")
# 行き過ぎた時に逆向きに投票する指標。中心が0の値
_REVERSAL_NAMES = ("rsi", "stoch", "bollinger")
# 行き過ぎとみなす、中心からの大きさ
_REVERSAL_LIMIT = 0.2


# {
#   "責務": {"accuracy": "方向を出して値が動いた行の、的中の割合を求める"},
#   "処理": ["予想か正解が0の行を除く", "予想と正解が同じ行の割合を求める"],
#   "引数": {"pred": "予想の向き(1、-1、0)", "direction": "正解の向き(1、-1、0)"},
#   "戻り値": ["数えた行の件数", "的中の割合。件数が0ならNone"]
# }
def accuracy(pred: ArrayLike, direction: ArrayLike) -> tuple[int, float | None]:
    pred, direction = np.asarray(pred), np.asarray(direction)
    counted = (pred != 0) & (direction != 0)
    count = int(counted.sum())
    return count, _mean(pred[counted] == direction[counted])


# {
#   "責務": {"brier": "上がる見込みと結果の差の2乗の平均を求める"},
#   "処理": ["正解が変化なしの行を除く", "上を1、下を0として差の2乗の平均を求める"],
#   "引数": {"prob_up": "上がる見込み(0から1)", "direction": "正解の向き(1、-1、0)"},
#   "戻り値": {"score": "小さいほど良い値。対象の行がなければNone"}
# }
def brier(prob_up: ArrayLike, direction: ArrayLike) -> float | None:
    prob_up, direction = np.asarray(prob_up, dtype=np.float64), np.asarray(direction)
    counted = direction != 0
    return _mean((prob_up[counted] - (direction[counted] > 0)) ** 2)


# {
#   "責務": {"calibration_table": "自信の区間ごとに、件数、自信の平均、的中の割合をまとめる"},
#   "処理": [
#     "隣り合う境目を1つの区間にする",
#     "下端以上で上端未満の行を選ぶ。最後の区間は上端も含める"
#   ],
#   "引数": {
#     "confidence": "行ごとの自信", "correct": "行ごとの的中の有無。変化なしの行は入れない",
#     "edges": "区間の境目(昇順)"
#   },
#   "戻り値": {
#     "table": "区間の順の一覧。キーはlow、high、count、mean_confidence、accuracy"
#   },
#   "補足": [
#     "行がない区間のmean_confidenceとaccuracyはNoneです",
#     "区間の外の行は数えません"
#   ]
# }
def calibration_table(
    confidence: ArrayLike,
    correct: ArrayLike,
    edges: Sequence[float] = (0.55, 0.60, 0.65, 0.70, 0.75, 1.0),
) -> list[dict[str, Any]]:
    confidence = np.asarray(confidence, dtype=np.float64)
    correct = np.asarray(correct, dtype=bool)
    table = []
    for position, (low, high) in enumerate(zip(edges[:-1], edges[1:], strict=True)):
        last = position == len(edges) - 2
        below = confidence <= high if last else confidence < high
        inside = (confidence >= low) & below
        table.append(
            {
                "low": float(low),
                "high": float(high),
                "count": int(inside.sum()),
                "mean_confidence": _mean(confidence[inside]),
                "accuracy": _mean(correct[inside]),
            }
        )
    return table


# {
#   "責務": {"coverage": "実際の変化が、予想した値幅に入った割合を求める"},
#   "処理": ["下側以上で上側以下の行の割合を求める"],
#   "引数": {"low": "値幅の下側", "high": "値幅の上側", "change": "実際の変化"},
#   "戻り値": {"share": "入った割合。行がなければNone"},
#   "補足": ["正解がない行は、呼ぶ側で除きます"]
# }
def coverage(low: ArrayLike, high: ArrayLike, change: ArrayLike) -> float | None:
    change = np.asarray(change)
    return _mean((np.asarray(low) <= change) & (change <= np.asarray(high)))


# {
#   "責務": {"expected_calibration_error": "自信と的中の割合のずれを、件数の重みで平均する"},
#   "処理": [
#     "自信を等幅の区間に分ける(最後の区間は上端を含む)",
#     "区間ごとに、自信の平均と的中の割合の差の大きさを求める",
#     "区間の件数で重みを付けた平均にする"
#   ],
#   "引数": {
#     "confidence": "行ごとの自信(0.5から1)",
#     "correct": "行ごとの的中の有無。変化なしの行は入れない", "bins": "区間の数"
#   },
#   "戻り値": {"ece": "0以上の値。小さいほど較正されている。行がなければNone"},
#   "補足": ["0.5未満の自信は、区間の外として数えません"]
# }
def expected_calibration_error(
    confidence: ArrayLike, correct: ArrayLike, bins: int = 10
) -> float | None:
    confidence = np.asarray(confidence, dtype=np.float64)
    correct = np.asarray(correct, dtype=bool)
    edges = np.linspace(0.5, 1.0, bins + 1)
    # 区間の番号。1.0ちょうどは最後の区間に入れる
    position = np.clip(np.searchsorted(edges, confidence, side="right") - 1, 0, bins - 1)
    counted = confidence >= 0.5
    total = int(counted.sum())
    if not total:
        return None
    error = 0.0
    for number in range(bins):
        inside = counted & (position == number)
        if inside.any():
            gap = abs(float(confidence[inside].mean()) - float(correct[inside].mean()))
            error += gap * int(inside.sum()) / total
    return error


# {
#   "責務": {"brier_skill": "ブライアスコアが、上げ率だけで答える基準より良いかを返す"},
#   "処理": [
#     "変化なしの行を除く", "上げ率を一定の確率で答えた場合のブライアスコアを求める",
#     "1から(模型÷基準)を引いた値を返す"
#   ],
#   "引数": {"prob_up": "上がる見込み(0から1)", "direction": "正解の向き(1、-1、0)"},
#   "戻り値": {"skill": "正なら基準より良い。0以下は同等以下。基準が0かデータなしならNone"},
#   "補足": ["上げ率は同じ行から求めるため、基準に有利です。正になれば確かな改善です"]
# }
def brier_skill(prob_up: ArrayLike, direction: ArrayLike) -> float | None:
    prob_up, direction = np.asarray(prob_up, dtype=np.float64), np.asarray(direction)
    counted = direction != 0
    if not counted.any():
        return None
    up = (direction[counted] > 0).astype(np.float64)
    base = float(up.mean())
    reference = base * (1 - base)
    if not reference > 0:
        return None
    return 1.0 - float(((prob_up[counted] - up) ** 2).mean()) / reference


# {
#   "責務": {"selective_accuracy": "自信が高い順に上位の割合だけを採った時の、的中の割合を返す"},
#   "処理": ["自信の大きい順に並べる", "割合ごとに上位の件数を採り、的中の割合を求める"],
#   "引数": {
#     "confidence": "行ごとの自信", "correct": "行ごとの的中の有無。変化なしの行は入れない",
#     "shares": "採る割合(0から1)"
#   },
#   "戻り値": {"table": "割合ごとの{share, count, accuracy, min_confidence}の一覧。行がなければ空"},
#   "補足": ["自信が同じ行は元の順を保ちます。自信が当てになるなら、割合が小さいほど上がります"]
# }
def selective_accuracy(
    confidence: ArrayLike,
    correct: ArrayLike,
    shares: Sequence[float] = (1.0, 0.5, 0.2, 0.1, 0.05, 0.02),
) -> list[dict[str, Any]]:
    confidence = np.asarray(confidence, dtype=np.float64)
    correct = np.asarray(correct, dtype=bool)
    if not confidence.size:
        return []
    order = np.argsort(-confidence, kind="stable")
    table = []
    for share in shares:
        count = max(1, int(np.ceil(confidence.size * share)))
        chosen = order[:count]
        table.append(
            {
                "share": float(share),
                "count": count,
                "accuracy": float(correct[chosen].mean()),
                "min_confidence": float(confidence[chosen].min()),
            }
        )
    return table


# {
#   "責務": {"pinball_loss": "分位点の予想の誤差(ピンボール損失)の平均を返す"},
#   "処理": ["実績が予想より上なら分位点×差、下なら(1−分位点)×差で損失を求める", "平均を返す"],
#   "引数": {"predicted": "分位点の予想", "actual": "実際の値", "quantile": "分位点(0から1の間)"},
#   "戻り値": {"loss": "0以上の値。小さいほど良い。行がなければNone"},
#   "エラー": {"ValueError": "分位点が0から1の間にない"}
# }
def pinball_loss(predicted: ArrayLike, actual: ArrayLike, quantile: float) -> float | None:
    if not 0.0 < quantile < 1.0:
        raise ValueError("分位点は0から1の間にします")
    gap = np.asarray(actual, dtype=np.float64) - np.asarray(predicted, dtype=np.float64)
    return _mean(np.maximum(quantile * gap, (quantile - 1.0) * gap))


# {
#   "責務": {"conformal_margin": "値幅の範囲に入る割合を、狙った割合にそろえる広げ幅を求める(CQR)"},
#   "処理": [
#     "行ごとに、下側を下回った量と上側を上回った量の大きい方を求める(範囲の中なら負)",
#     "その分布の上側から、有限の件数に対する補正をした分位点を取る"
#   ],
#   "引数": {
#     "low": "補正の期間の下側の予想", "high": "補正の期間の上側の予想",
#     "change": "補正の期間の実際の変化", "target": "範囲に入れたい割合(例 0.8)"
#   },
#   "戻り値": {"margin": "下側から引き、上側に足す値。負なら範囲を狭める。行がなければNone"},
#   "補足": [
#     "補正の期間は学習に使っていない期間にします。交換可能なら、入る割合がtarget以上になります",
#     "範囲を広げても方向の予想や取引の判定は変わりません。値幅の範囲の信頼性の確認用です"
#   ]
# }
def conformal_margin(
    low: ArrayLike, high: ArrayLike, change: ArrayLike, target: float = 0.8
) -> float | None:
    low, high, change = (np.asarray(item, dtype=np.float64) for item in (low, high, change))
    if not change.size:
        return None
    score = np.maximum(low - change, change - high)
    level = min(1.0, np.ceil((score.size + 1) * target) / score.size)
    return float(np.quantile(score, level, method="higher"))


# {
#   "責務": {"wilson_interval": "勝ちの割合の信頼区間(ウィルソン)を求める"},
#   "処理": ["正規分布の近似の点zを求める", "ウィルソンの式で下側と上側を求める"],
#   "引数": {"wins": "勝った数", "total": "全体の数", "level": "区間に含める割合(両側)"},
#   "戻り値": {"interval": "(下側, 上側)。全体が0ならNone"},
#   "エラー": {"ValueError": "勝った数が0から全体の間にない"},
#   "補足": [
#     "勝ちの日の割合80%の判定は、点の推定ではなく下側でも見ます",
#     "市場が開いた日の数が少ないと、80%でも下側は大きく下がります",
#     "日ごとの結果は独立とみなしているため、実際よりも狭くなる場合があります"
#   ]
# }
def wilson_interval(wins: int, total: int, level: float = 0.9) -> tuple[float, float] | None:
    if total == 0:
        return None
    if not 0 <= wins <= total:
        raise ValueError("勝った数は0から全体の数の間にします")
    z = float(NormalDist().inv_cdf(0.5 + level / 2))
    share = wins / total
    centre = (share + z * z / (2 * total)) / (1 + z * z / total)
    half = (
        z * np.sqrt(share * (1 - share) / total + z * z / (4 * total * total)) / (1 + z * z / total)
    )
    return float(max(0.0, centre - half)), float(min(1.0, centre + half))


# {
#   "責務": {"booked_days": "取引の損益を入れる日と、日ごとの値を返す"},
#   "処理": ["日に分けた値があればその値、なければ決済した日に全部にする"],
#   "引数": {"trade": "取引", "day_of": "UTCのエポックミリ秒から、順に並ぶ日を返す関数"},
#   "戻り値": {"parts": "(日, 損益の割合)の一覧"},
#   "補足": ["日に分けた値の日は取引日の番号なので、day_ofも取引日の番号を返す関数にします"]
# }
def booked_days(trade: Trade, day_of: Callable[[int], Any]) -> Sequence[tuple[Any, float]]:
    return trade.day_parts or ((day_of(trade.exit_ms), trade.pnl_rate),)


# {
#   "責務": {"daily_totals": "取引の損益の割合を、日ごとに合計する"},
#   "処理": ["日ごとの合計を求めて、日の順に並べる"],
#   "引数": {"trades": "取引の一覧", "day_of": "UTCのエポックミリ秒から、順に並ぶ日を返す関数"},
#   "戻り値": {"daily": "損益を入れた日の合計を、古い順に並べた一覧"},
#   "補足": ["日をまたぐ取引は分けた日ごと、他の取引は決済した日に足します"]
# }
def daily_totals(trades: Sequence[Trade], day_of: Callable[[int], Any]) -> list[float]:
    totals = _day_totals(trades, day_of)
    return [float(totals[day]) for day in sorted(totals)]


# {
#   "責務": {"max_drawdown": "損益の累計が、それまでの最高から下がった幅の最大を求める"},
#   "処理": ["0を起点に累計を足し、最高との差の最大を残す"],
#   "引数": {"daily": "日の順の損益"},
#   "戻り値": {"drawdown": "0以上の下落の幅。下落がなければ0"}
# }
def max_drawdown(daily: Sequence[float]) -> float:
    total = peak = worst = 0.0
    for value in daily:
        total += value
        peak = max(peak, total)
        worst = max(worst, peak - total)
    return float(worst)


# {
#   "責務": {"trade_summary": "模擬の取引の成績をまとめる"},
#   "処理": [
#     "件数、勝った割合、損益の平均を求める",
#     "利益の合計を損失の合計の大きさで割る",
#     "日ごとの損益の累計から、最大の下落を求める"
#   ],
#   "引数": {"trades": "取引の一覧", "day_of": "UTCのエポックミリ秒から、順に並ぶ日を返す関数"},
#   "戻り値": {
#     "summary": "キーはcount、win_rate、profit_factor、mean_pnl_rate、max_drawdown"
#   },
#   "補足": [
#     "取引がなければmax_drawdownは0で、他の割合と平均はNoneです",
#     "損失の合計が0なら、profit_factorはNoneです"
#   ]
# }
def trade_summary(trades: Sequence[Trade], day_of: Callable[[int], Any]) -> dict[str, Any]:
    pnl = np.array([trade.pnl_rate for trade in trades], dtype=np.float64)
    loss = float(-pnl[pnl < 0].sum())
    return {
        "count": len(trades),
        "win_rate": _mean(pnl > 0),
        "profit_factor": float(pnl[pnl > 0].sum()) / loss if loss > 0 else None,
        "mean_pnl_rate": _mean(pnl),
        "max_drawdown": max_drawdown(daily_totals(trades, day_of)),
    }


# {
#   "責務": {"bootstrap_interval": "日ごとの損益の平均の区間を、再抽出で見積もる"},
#   "処理": [
#     "同じ日数を重複ありで選び直して、平均を繰り返し求める",
#     "平均の分布の両側から、同じ割合を除いた区間を返す"
#   ],
#   "引数": {
#     "daily_pnl": "日ごとの損益", "samples": "再抽出の回数", "level": "区間に含める割合",
#     "seed": "乱数の種。同じ値なら同じ結果",
#     "block": "連続して選ぶ日数。1なら日ごとに独立(従来どおり)。日の損益に相関がある時に大きくする"
#   },
#   "戻り値": {"interval": "(下側, 上側)。日がなければNone"},
#   "エラー": {"ValueError": "blockが1未満"}
# }
def bootstrap_interval(
    daily_pnl: Sequence[float],
    *,
    samples: int = 2000,
    level: float = 0.9,
    seed: int = 0,
    block: int = 1,
) -> tuple[float, float] | None:
    values = np.asarray(daily_pnl, dtype=np.float64)
    if not len(values):
        return None
    if block < 1:
        raise ValueError("ブロックの長さは1以上にします")
    size = len(values)
    block = min(block, size)
    generator = np.random.default_rng(seed)
    if block == 1:
        # 1回ずつ選び直して、回数と日数の積の大きさの配列を作らない
        means = np.fromiter(
            (values[generator.integers(size, size=size)].mean() for _ in range(samples)),
            dtype=np.float64,
            count=samples,
        )
    else:
        # 連続したblock日を、端で折り返さずに選び、日数に足りるまで並べる
        blocks = -(-size // block)
        offsets = np.arange(block)
        means = np.fromiter(
            (
                values[
                    (generator.integers(size - block + 1, size=blocks)[:, None] + offsets).ravel()[
                        :size
                    ]
                ].mean()
                for _ in range(samples)
            ),
            dtype=np.float64,
            count=samples,
        )
    tail = (1 - level) / 2
    low, high = np.quantile(means, (tail, 1 - tail))
    return float(low), float(high)


# {
#   "責務": {"daily_performance": "市場が開いた日の全部で、日ごとの損益の成績をまとめる"},
#   "処理": [
#     "渡された開いた日と、取引の損益を入れる日を合わせて、市場が開いた日にする",
#     "取引がない日の損益を0にして、日の順に並べる",
#     "勝ちの日の割合、平均とその90%の区間、最悪の日、損失の連続、最大の下落を求める",
#     "区間の指定がFalseなら、再抽出をせず、区間をNoneにする"
#   ],
#   "引数": {
#     "trades": "取引の一覧",
#     "day_of": "取引のexit_ms(UTCのエポックミリ秒)から、取引日の整数を返す関数",
#     "open_days": "市場が開いた取引日の整数。順は自由で、重複してよい",
#     "interval": "Falseなら平均の区間を求めない。他の値は変わらない"
#   },
#   "戻り値": {
#     "performance": {
#       "days": "市場が開いた日の数",
#       "win_day_ratio": "開いた日のうち、勝ちの日の割合",
#       "win_day_interval": "勝ちの日の割合の90%の区間(ウィルソン)。開いた日がなければNone",
#       "mean": "日の平均損益",
#       "interval": "日の平均損益の90%の区間(下側, 上側)。指定がFalseならNone",
#       "worst": "1日の損益の最小",
#       "longest_losing_streak": "損失の日の最長の連続",
#       "max_drawdown": "日の損益の累計の、最大の下落",
#       "traded_day_ratio": "開いた日のうち、取引を決済した日の割合",
#       "total": "取引の損益の合計",
#       "daily": "日の順の[日, 損益]の一覧"
#     }
#   },
#   "補足": [
#     "勝ちの日は損益が0より大きい日です。損益が0の日は損失の連続を切ります",
#     "開いた日がなければ、割合、平均、区間、最悪の日はNoneで、件数、下落、合計は0です"
#   ]
# }
def daily_performance(
    trades: Sequence[Trade],
    day_of: Callable[[int], int],
    open_days: Iterable[int],
    *,
    interval: bool = True,
) -> dict[str, Any]:
    totals = {int(day): float(value) for day, value in _day_totals(trades, day_of).items()}
    settled = {int(day_of(trade.exit_ms)) for trade in trades}
    days = sorted({int(day) for day in open_days} | totals.keys())
    pnl = [totals.get(day, 0.0) for day in days]
    values = np.array(pnl, dtype=np.float64)
    streak = longest = 0
    for value in pnl:
        streak = streak + 1 if value < 0 else 0
        longest = max(longest, streak)
    return {
        "days": len(days),
        "win_day_ratio": _mean(values > 0),
        "win_day_interval": wilson_interval(int((values > 0).sum()), len(days)),
        "mean": _mean(values),
        "interval": bootstrap_interval(pnl) if interval else None,
        "worst": min(pnl, default=None),
        "longest_losing_streak": longest,
        "max_drawdown": max_drawdown(pnl),
        "traded_day_ratio": len(settled) / len(days) if days else None,
        "total": float(sum(trade.pnl_rate for trade in trades)),
        "daily": [[day, value] for day, value in zip(days, pnl, strict=True)],
    }


# {
#   "責務": {"weight_comparison": "建玉の重み付けを使った成績と、使わない成績を並べる"},
#   "処理": [
#     "それぞれの取引を日ごとの成績にする",
#     "1日の平均損益と損益の合計の、使った場合から使わない場合を引いた差を求める"
#   ],
#   "引数": {
#     "weighted": "重みを掛けた取引", "unweighted": "同じ合図を重み1で建てた取引",
#     "day_of": "取引のexit_msから取引日の整数を返す関数", "open_days": "市場が開いた取引日"
#   },
#   "戻り値": {
#     "comparison": [
#       "weighted、unweighted(どちらもdaily_performance)",
#       "mean_differenceとtotal_difference(使った場合−使わない場合。求められない差はNone)"
#     ]
#   },
#   "補足": ["重みを使わない取引は、重みで割り戻さず、呼ぶ側で建て直した取引を渡します"]
# }
def weight_comparison(
    weighted: Sequence[Trade],
    unweighted: Sequence[Trade],
    day_of: Callable[[int], int],
    open_days: Iterable[int],
) -> dict[str, Any]:
    days = list(open_days)
    with_weight = daily_performance(weighted, day_of, days)
    without = daily_performance(unweighted, day_of, days)
    mean_difference = None
    if with_weight["mean"] is not None and without["mean"] is not None:
        mean_difference = with_weight["mean"] - without["mean"]
    return {
        "weighted": with_weight,
        "unweighted": without,
        "mean_difference": mean_difference,
        "total_difference": with_weight["total"] - without["total"],
    }


# {
#   "責務": {"meets_criteria": "日ごとの成績が、版の採用の基準を満たすか調べる"},
#   "処理": [
#     "日の平均損益の区間の下限が0より大きいか調べる",
#     "勝ちの日の割合が下限以上か調べる",
#     "損益の合計が多数決より大きいか調べる",
#     "全部を満たす場合に採用にする"
#   ],
#   "引数": {
#     "performance": "daily_performanceの結果。interval、win_day_ratio、totalを使う",
#     "baseline_total": "同じ費用の条件の多数決の、損益の合計",
#     "win_day_ratio": "必要な勝ちの日の割合の下限",
#     "random_p95": "同じ費用と損切りの乱数売買の、1日の平均損益の上位5%の点。なければ判定しない"
#   },
#   "戻り値": {
#     "criteria": "キーはinterval_low_positive、win_days、beats_baseline、adopted(いずれも真偽)。",
#     "random_p95を渡した時は、beats_randomも持ち、adoptedの条件に加える"
#   },
#   "補足": ["値がNoneの条件は、満たさないとみなします"]
# }
def meets_criteria(
    performance: Mapping[str, Any],
    baseline_total: float,
    win_day_ratio: float,
    random_p95: float | None = None,
) -> dict[str, bool]:
    interval, ratio = performance["interval"], performance["win_day_ratio"]
    criteria = {
        "interval_low_positive": interval is not None and bool(interval[0] > 0),
        "win_days": ratio is not None and bool(ratio >= win_day_ratio),
        "beats_baseline": bool(performance["total"] > baseline_total),
    }
    if random_p95 is not None:
        mean = performance["mean"]
        criteria["beats_random"] = mean is not None and bool(mean > random_p95)
    return criteria | {"adopted": all(criteria.values())}


# {
#   "責務": {"vote_signals": "比較の基準として、指標の単純な多数決で向きを決める"},
#   "処理": [
#     "傾向の指標は、符号の向きに投票する",
#     "行き過ぎの指標は、中心から0.2を超えた時だけ逆向きに投票する",
#     "票の合計の符号を返す"
#   ],
#   "引数": {"features": "特徴。投票する列は名前で探す"},
#   "戻り値": {"signals": "行ごとの向き(int8の1、-1、0)"},
#   "エラー": {"ValueError": "投票する列がない"}
# }
def vote_signals(features: Features) -> np.ndarray:
    total = np.zeros(len(features.matrix), dtype=np.int8)
    for name in _TREND_NAMES:
        total += np.sign(features.matrix[:, features.names.index(name)]).astype(np.int8)
    for name in _REVERSAL_NAMES:
        column = features.matrix[:, features.names.index(name)]
        # float32のまま比べるので、ちょうど0.2の値は超えたとみなさない
        total -= (column > _REVERSAL_LIMIT).astype(np.int8)
        total += (column < -_REVERSAL_LIMIT).astype(np.int8)
    return np.sign(total)


# {
#   "責務": {"_day_totals": "日ごとの損益の合計の表を作る"},
#   "処理": ["取引の順に、損益を入れる日へ足し合わせる"],
#   "引数": {"trades": "取引の一覧", "day_of": "UTCのエポックミリ秒から、順に並ぶ日を返す関数"},
#   "戻り値": {"totals": "日と合計の表"}
# }
def _day_totals(trades: Sequence[Trade], day_of: Callable[[int], Any]) -> dict[Any, float]:
    totals: dict[Any, float] = {}
    for trade in trades:
        for day, value in booked_days(trade, day_of):
            totals[day] = totals.get(day, 0.0) + value
    return totals


# {
#   "責務": {"_mean": "値の平均を返す"},
#   "処理": ["空ならNone、それ以外は平均をfloatにする"],
#   "引数": {"values": "数値か真偽の配列"},
#   "戻り値": {"mean": "平均かNone"}
# }
def _mean(values: np.ndarray) -> float | None:
    return float(values.mean()) if values.size else None
