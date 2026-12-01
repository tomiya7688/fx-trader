# {
#   "責務": {"ledger.analytics": "記録から、方向と値幅の正解率と、取引の損益の指標を計算する"},
#   "補足": [
#     "件数を必ず併記し、件数が0の割合はNoneにします。表示側は件数0と示します",
#     "取引日は日本時間7時から翌日7時です(運用モードの設計)",
#     "仮想口座と実際の口座は、合算しません。取引の指標は1つの口座の取引だけを受け付けます",
#     "口座の識別子で絞るには by_account を使い、絞った記録を各関数に渡します",
#     "指標の式は predict.metrics を使い、予測の検証と同じ定義にそろえます"
#   ]
# }
import math
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from datetime import date, timedelta
from typing import Any

import numpy as np

from fx_trader.ledger.records import ACCOUNT_MAIN, Decision, Outcome, Prediction, Trade
from fx_trader.predict.metrics import (
    accuracy,
    bootstrap_interval,
    brier,
    calibration_table,
    coverage,
    max_drawdown,
)
from fx_trader.predict.sessions import trading_day

type Pair = tuple[Prediction, Outcome]

# 自信の帯の境目。55%未満は「どちらとも言えない」なので、帯に含めない
BAND_EDGES = (0.55, 0.60, 0.65, 0.70, 0.75, 1.0)
_EPOCH = date(1970, 1, 1)
_HOUR_MS = 3_600_000
_JST_MS = 9 * _HOUR_MS
_GROUPS = ("symbol", "day", "hour", "band")


# {
#   "責務": {"trading_date": "時刻を、日本時間7時で区切る取引日の日付にする"},
#   "処理": ["取引日の番号を日付にする"],
#   "引数": {"ts_ms": "UTCのエポックミリ秒"},
#   "戻り値": {"day": "取引日"}
# }
def trading_date(ts_ms: int) -> date:
    return _EPOCH + timedelta(days=int(trading_day(ts_ms)))


# {
#   "責務": {"by_account": "記録か(予測, 結果)の組を、口座の識別子で絞る"},
#   "処理": ["識別子がNoneなら全部を返す", "組は、予測の識別子で絞る"],
#   "引数": {"items": "記録か組の一覧", "account_id": "口座の識別子。Noneは絞らない"},
#   "戻り値": {"items": "絞った一覧。順は変えない"}
# }
def by_account[T](items: Iterable[T], account_id: str | None) -> list[T]:
    if account_id is None:
        return list(items)
    return [item for item in items if _account_of(item) == account_id]


# {
#   "責務": {"_account_of": "記録か(予測, 結果)の組の口座の識別子を返す"},
#   "引数": {"item": "記録か組"},
#   "戻り値": {"account_id": "識別子"}
# }
def _account_of(item: object) -> str:
    made = item[0] if isinstance(item, tuple) else item
    return made.account_id  # type: ignore[attr-defined,no-any-return]


# {
#   "責務": {"account_ids": "記録に現れる口座の識別子を、重複なく並べる"},
#   "処理": ["識別子を集め、mainを先頭に、他は名前の順に並べる"],
#   "引数": {"items": "記録か組の一覧"},
#   "戻り値": {"ids": "識別子の一覧"}
# }
def account_ids(items: Iterable[object]) -> list[str]:
    found = {_account_of(item) for item in items}
    return sorted(found, key=lambda name: (name != ACCOUNT_MAIN, name))


# {
#   "責務": {"join_outcomes": "予測と結果を鍵で結び付ける"},
#   "処理": ["結果がある予測だけを、予測の順に組にする"],
#   "引数": {"predictions": "予測の一覧", "outcomes": "結果の一覧"},
#   "戻り値": {"pairs": "(予測, 結果)の一覧。結果がまだない予測は含まない"}
# }
def join_outcomes(predictions: Iterable[Prediction], outcomes: Iterable[Outcome]) -> list[Pair]:
    by_key = {outcome.prediction_key: outcome for outcome in outcomes}
    return [(made, by_key[made.key]) for made in predictions if made.key in by_key]


# {
#   "責務": {"confidence_of": "予測の方向の自信を返す"},
#   "処理": ["上がる見込みと下がる見込みの大きいほうを返す"],
#   "引数": {"made": "予測"},
#   "戻り値": {"confidence": "自信(0.5から1)"}
# }
def confidence_of(made: Prediction) -> float:
    return max(made.prob_up, 1 - made.prob_up)


# {
#   "責務": {"abstain_share": "取引の判定のうち、見送った割合と、理由別の件数を求める"},
#   "処理": ["建てた判定と見送った判定を数える", "見送りの理由ごとの件数を、多い順に並べる"],
#   "引数": {"decisions": "取引の判定の記録"},
#   "戻り値": {
#     "result": "total、entered、abstained、share(件数0はNone)、by_reason(理由と件数の組。多い順)"
#   }
# }
def abstain_share(decisions: Iterable[Decision]) -> dict[str, Any]:
    items = list(decisions)
    declined = [item for item in items if not item.entered]
    reasons: dict[str, int] = defaultdict(int)
    for item in declined:
        reasons[item.reason] += 1
    return {
        "total": len(items),
        "entered": len(items) - len(declined),
        "abstained": len(declined),
        "share": len(declined) / len(items) if items else None,
        "by_reason": sorted(reasons.items(), key=lambda pair: (-pair[1], pair[0])),
    }


# {
#   "責務": {"direction_metrics": "予測と結果の組から、方向と値幅の指標を求める"},
#   "処理": [
#     "方向を出して値が動いた行の、正解率と自信の対応表を求める",
#     "変化なしの件数と、方向を出さなかった件数を数える",
#     "値幅の平均誤差、範囲に入った割合、達成率、ブライアスコアを求める"
#   ],
#   "引数": {"pairs": "(予測, 結果)の一覧"},
#   "戻り値": {
#     "metrics": {
#       "count": "判定した予測の件数", "directional": "方向を出して値が動いた件数",
#       "accuracy": "方向の正解率", "no_change": "実際が変化なしの件数",
#       "abstained": "どちらとも言えないとした件数", "mae_price": "値幅の平均誤差(価格)",
#       "mae_rate": "値幅の平均誤差(中値に対する割合)", "coverage": "範囲に入った割合",
#       "achievement": "実際の値幅÷予想値幅の大きさの中央値", "brier": "ブライアスコア",
#       "calibration": "自信と正解率の対応表"
#     }
#   },
#   "補足": [
#     "対象の行がない値はNoneです",
#     "達成率は、予想値幅が0の行を除きます",
#     "ブライアスコアは、実際が変化なしの行を除き、方向を出さなかった行を含みます"
#   ]
# }
def direction_metrics(pairs: Sequence[Pair]) -> dict[str, Any]:
    predicted = np.array([made.direction for made, _ in pairs], dtype=np.int64)
    actual = np.array([result.direction for _, result in pairs], dtype=np.int64)
    expected = np.array([made.expected_change for made, _ in pairs], dtype=np.float64)
    change = np.array([result.change for _, result in pairs], dtype=np.float64)
    mid = np.array([made.mid for made, _ in pairs], dtype=np.float64)
    low = np.array([made.range_low for made, _ in pairs], dtype=np.float64)
    high = np.array([made.range_high for made, _ in pairs], dtype=np.float64)
    prob_up = np.array([made.prob_up for made, _ in pairs], dtype=np.float64)
    directional, rate = accuracy(predicted, actual)
    counted = (predicted != 0) & (actual != 0)
    confidence = np.array([confidence_of(made) for made, _ in pairs], dtype=np.float64)
    error = np.abs(expected - change)
    sized = expected != 0
    return {
        "count": len(pairs),
        "directional": directional,
        "accuracy": rate,
        "no_change": int((actual == 0).sum()),
        "abstained": int((predicted == 0).sum()),
        "mae_price": _mean(error),
        "mae_rate": _mean(error / mid) if len(pairs) else None,
        "coverage": coverage(low, high, change) if len(pairs) else None,
        "achievement": (
            float(np.median(np.abs(change[sized]) / np.abs(expected[sized])))
            if sized.any()
            else None
        ),
        "brier": brier(prob_up, actual) if len(pairs) else None,
        "calibration": calibration_table(
            confidence[counted], predicted[counted] == actual[counted], BAND_EDGES
        ),
    }


# {
#   "責務": {"_mean": "平均を返す。行がなければNone"},
#   "処理": ["行があれば平均を求める"],
#   "引数": {"values": "値"},
#   "戻り値": {"mean": "平均。行がなければNone"}
# }
def _mean(values: np.ndarray) -> float | None:
    return float(values.mean()) if len(values) else None


# {
#   "責務": {"_band": "自信の帯の名前を返す。方向を出さなかった予測と、帯の外はNone"},
#   "処理": ["方向を出した予測の自信が入る帯を探す"],
#   "引数": {"made": "予測"},
#   "戻り値": {"label": "帯の名前。例は60%-65%"}
# }
def _band(made: Prediction) -> str | None:
    if made.direction == 0:
        return None
    value = confidence_of(made)
    for position, (low, high) in enumerate(zip(BAND_EDGES[:-1], BAND_EDGES[1:], strict=True)):
        last = position == len(BAND_EDGES) - 2
        if low <= value and (value <= high if last else value < high):
            return f"{low:.0%}-{high:.0%}"
    return None


_GROUP_KEYS: dict[str, Callable[[Prediction], str | None]] = {
    "symbol": lambda made: made.symbol,
    "day": lambda made: trading_date(made.ts_ms).isoformat(),
    "hour": lambda made: f"{((made.ts_ms + _JST_MS) // _HOUR_MS) % 24:02d}",
    "band": _band,
}


# {
#   "責務": {"group_metrics": "予測と結果の組を分類ごとに分けて、指標を求める"},
#   "処理": ["分類の名前を決め、組ごとに分け、グループごとに指標を求めて名前の順に並べる"],
#   "引数": {"pairs": "(予測, 結果)の一覧", "by": "分類。symbol、day、hour、band"},
#   "戻り値": {"rows": "groupに分類の名前を加えた、direction_metricsの値の一覧"},
#   "エラー": {"ValueError": "分類が不正"},
#   "補足": ["dayは予測の時刻の取引日、hourは予測の時刻の日本時間の時"]
# }
def group_metrics(pairs: Sequence[Pair], by: str) -> list[dict[str, Any]]:
    if by not in _GROUPS:
        raise ValueError(f"分類が不正です: {by}")
    groups: dict[str, list[Pair]] = defaultdict(list)
    for pair in pairs:
        name = _GROUP_KEYS[by](pair[0])
        if name is not None:
            groups[name].append(pair)
    return [{"group": name, **direction_metrics(groups[name])} for name in sorted(groups)]


# {
#   "責務": {"trade_metrics": "1つの口座の取引から、損益の指標を求める"},
#   "処理": [
#     "口座が混ざっていないか調べる",
#     "勝率、利益合計÷損失合計、1回あたりの平均損益、損益の正解率を求める",
#     "決済の取引日ごとの損益から、最大の下落と平均損益の90%の区間を求める"
#   ],
#   "引数": {"trades": "1つの口座の取引の一覧"},
#   "戻り値": {
#     "metrics": {
#       "count": "件数", "win_rate": "費用を引いてプラスになった取引の割合",
#       "profit_factor": "利益合計÷損失合計。損失がなければNone",
#       "no_loss": "損失の合計が0で、利益合計÷損失合計を計算しなかった",
#       "mean_pnl": "1回あたりの平均損益", "total": "損益の合計",
#       "pnl_accuracy": "実際の損益の合計÷予想した利益の合計。予想がなければNone",
#       "days": "取引があった日数", "max_drawdown": "資産の最大の下落",
#       "interval": "日ごとの平均損益の90%の区間(下側, 上側)。件数が0ならNone"
#     }
#   },
#   "エラー": {"ValueError": "仮想と実際が混ざっている"},
#   "補足": [
#     "損益の正解率は、予想した利益がある取引だけで、予想の合計が0以下なら求めません",
#     "取引日単位の再抽出は predict.metrics の bootstrap_interval を使います"
#   ]
# }
def trade_metrics(trades: Sequence[Trade]) -> dict[str, Any]:
    if len({trade.account for trade in trades}) > 1:
        raise ValueError("仮想と実際の損益は合算しません")
    pnl = np.array([trade.pnl for trade in trades], dtype=np.float64)
    profit = float(pnl[pnl > 0].sum())
    loss = float(-pnl[pnl < 0].sum())
    expected = [trade for trade in trades if trade.expected_pnl is not None]
    expected_sum = sum(trade.expected_pnl for trade in expected)  # type: ignore[misc]
    daily: dict[date, float] = defaultdict(float)
    for trade in trades:
        daily[trading_date(trade.exit_ms)] += trade.pnl
    totals = [daily[day] for day in sorted(daily)]
    return {
        "count": len(trades),
        "win_rate": float((pnl > 0).mean()) if len(trades) else None,
        "profit_factor": profit / loss if loss > 0 else None,
        "no_loss": bool(len(trades)) and loss == 0,
        "mean_pnl": _mean(pnl),
        "total": float(pnl.sum()),
        "pnl_accuracy": (
            float(sum(trade.pnl for trade in expected) / expected_sum) if expected_sum > 0 else None
        ),
        "days": len(totals),
        "max_drawdown": max_drawdown(totals),
        "interval": bootstrap_interval(totals),
    }


# {
#   "責務": {"pnl_by_symbol_day": "口座、銘柄、決済の取引日ごとの損益を求める"},
#   "処理": ["決済の取引日で分け、口座と銘柄と日の順に並べる"],
#   "引数": {"trades": "取引の一覧(仮想と実際が混ざってよい)"},
#   "戻り値": {"rows": "account、symbol、day(ISO 8601)、count、pnlの一覧"},
#   "補足": ["仮想と実際は別の行にし、足し合わせません"]
# }
def pnl_by_symbol_day(trades: Iterable[Trade]) -> list[dict[str, Any]]:
    cells: dict[tuple[str, str, str], list[float]] = defaultdict(list)
    for trade in trades:
        day = trading_date(trade.exit_ms).isoformat()
        cells[(trade.account, trade.symbol, day)].append(trade.pnl)
    return [
        {"account": account, "symbol": symbol, "day": day, "count": len(values), "pnl": sum(values)}
        for (account, symbol, day), values in sorted(cells.items())
    ]


# {
#   "責務": {"period_pnl": "口座と銘柄の種類ごとの、月または年の損益を求める"},
#   "処理": ["決済の取引日の年月か年で分け、口座、種類、期間の順に並べる"],
#   "引数": {"trades": "取引の一覧", "period": "monthかyear"},
#   "戻り値": {"rows": "account、asset、period(2026-11か2026)、count、pnlの一覧"},
#   "エラー": {"ValueError": "期間が不正"},
#   "補足": [
#     "FXと暗号資産は、税の区分が異なるため分けます",
#     "期間は取引日で決めます。日本時間1月1日の7時前の決済は、前の年に入ります"
#   ]
# }
def period_pnl(trades: Iterable[Trade], period: str) -> list[dict[str, Any]]:
    if period not in ("month", "year"):
        raise ValueError(f"期間が不正です: {period}")
    cells: dict[tuple[str, str, str], list[float]] = defaultdict(list)
    for trade in trades:
        day = trading_date(trade.exit_ms)
        name = f"{day.year}-{day.month:02d}" if period == "month" else str(day.year)
        cells[(trade.account, trade.asset, name)].append(trade.pnl)
    return [
        {
            "account": account,
            "asset": asset,
            "period": name,
            "count": len(values),
            "pnl": sum(values),
        }
        for (account, asset, name), values in sorted(cells.items())
    ]


# {
#   "責務": {"traded_day_summary": "取引のあった日だけの損益から、日の勝敗と日の損失の上限の超過を集計する(表示用)"},
#   "処理": [
#     "損益が正の日を勝ち、負の日を負け、0の日を引き分けとして数える",
#     "勝率は、勝ち÷(勝ち＋負け)。引き分けと取引のない日は分母に入れない",
#     "全稼働日を渡した場合は、取引のなかった日も数え、稼働日に対する勝ちの割合も求める",
#     "日の損失の上限を渡した場合は、損失がその額以上の日を数える",
#     "最大の連続の負けの日数と、最悪の日の損益を求める",
#     "統合器の判定の正本(predict.guard.win_day_summary)と同じ定義の割合を win_rate_all_days に併記する"
#   ],
#   "引数": {
#     "day_pnls": "取引日(日本時間7時区切り)から、その日の損益(円)への対応。取引があった日だけ",
#     "open_days": "市場が開いた全部の取引日の数。Noneなら稼働日に対する割合を求めない",
#     "loss_limit_yen": "日の損失の上限(円、正の値)。Noneなら超過を数えない"
#   },
#   "戻り値": {
#     "summary": {
#       "days": "取引があった日の数", "win_days": "勝ちの日", "loss_days": "負けの日",
#       "flat_days": "損益が0の日",
#       "win_rate": "勝ち÷(勝ち＋負け)。分母が0ならNone",
#       "idle_days": "open_daysを渡した時の、取引のなかった日。渡さなければNone",
#       "win_rate_open": "勝ち÷open_days。渡さない、または0ならNone",
#       "win_rate_all_days": "勝ち÷取引のあった日(引き分けも分母に入れる)。guard.win_day_summaryのratioと同じ定義。日がなければNone",
#       "limit_breaches": "損失が上限以上の日。上限を渡さなければNone",
#       "worst_day": "最悪の日の損益。日がなければNone",
#       "max_loss_streak": "負けの日が続いた最大の日数(取引があった日だけを並べる)"
#     }
#   },
#   "エラー": {"ValueError": "損失の上限か稼働日が不正、損益が有限でない"},
#   "補足": [
#     "名前を変えた理由: 旧名day_win_summaryは、guard.win_day_summaryと分母が違うのに同名で混同したため。判定には使わず、win_rate_open(稼働日を渡す)かguardの関数を使います",
#     "「建てない日」を除くと勝率が上がって見えるため、取引のない日をidle_daysで必ず併記します",
#     "損益は呼び出し側が、手数料、スプレッド、持ち越しの評価と費用を含めた日の損益にします"
#   ]
# }
def traded_day_summary(
    day_pnls: Mapping[Any, float],
    open_days: int | None = None,
    loss_limit_yen: float | None = None,
) -> dict[str, Any]:
    if loss_limit_yen is not None and not (math.isfinite(loss_limit_yen) and loss_limit_yen > 0):
        raise ValueError(f"日の損失の上限は正の数にします: {loss_limit_yen}")
    if open_days is not None and open_days < len(day_pnls):
        raise ValueError("稼働日は、取引があった日の数以上にします")
    values = [float(day_pnls[key]) for key in sorted(day_pnls)]
    if not all(math.isfinite(value) for value in values):
        raise ValueError("日の損益が有限の数ではありません")
    wins = sum(value > 0 for value in values)
    losses = sum(value < 0 for value in values)
    streak = longest = 0
    for value in values:
        streak = streak + 1 if value < 0 else 0
        longest = max(longest, streak)
    return {
        "days": len(values),
        "win_days": wins,
        "loss_days": losses,
        "flat_days": len(values) - wins - losses,
        "win_rate": wins / (wins + losses) if wins + losses else None,
        "win_rate_all_days": wins / len(values) if values else None,
        "idle_days": None if open_days is None else open_days - len(values),
        "win_rate_open": wins / open_days if open_days else None,
        "limit_breaches": (
            None if loss_limit_yen is None else sum(-value >= loss_limit_yen for value in values)
        ),
        "worst_day": min(values) if values else None,
        "max_loss_streak": longest,
    }


# {
#   "責務": {"trade_day_pnls": "取引を、決済の取引日(日本時間7時区切り)ごとの損益に合計する"},
#   "処理": ["決済の時刻を取引日にし、同じ日の損益を足す"],
#   "引数": {"trades": "1つの口座の取引。仮想と実際が混ざっていれば拒否する"},
#   "戻り値": {"pnls": "取引日(date)から損益(円)への対応。取引があった日だけ"},
#   "エラー": {"ValueError": "仮想と実際が混ざっている"},
#   "補足": [
#     "持ち越した建玉の評価と費用は、取引では分からないため含みません。",
#     "数秒保有の取引は、7時をまたいでも決済の時刻の日に入ります"
#   ]
# }
def trade_day_pnls(trades: Iterable[Trade]) -> dict[date, float]:
    items = list(trades)
    if len({trade.account for trade in items}) > 1:
        raise ValueError("仮想と実際の損益は合算しません")
    totals: dict[date, float] = defaultdict(float)
    for trade in items:
        totals[trading_date(trade.exit_ms)] += trade.pnl
    return dict(totals)
