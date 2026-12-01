# {
#   "責務": {"paper.analysis": "仮想取引の記録を分析して、判断の材料のレポートを作る"},
#   "補足": [
#     "記録と価格は読むだけです。注文と設定は変えません",
#     "予測の結果はレポートの時に価格から計算し、記録には足しません",
#     "予測と足は取引日と銘柄ごとに読んで、順に集計します。達成率の中央値のために、",
#     "分け方ごとの比の値だけを8バイトずつ持ちます",
#     "約定していない日と使えない日は、状態と数と損益を表示します。件数0の割合は出しません",
#     "レポートの画面と表には、全部「仮想」と書きます"
#   ]
# }
from array import array
from bisect import bisect_right
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from decimal import Decimal
from html import escape
from itertools import groupby
from pathlib import Path
from typing import Any

import numpy as np

from fx_trader.models import MINUTE_MS
from fx_trader.paper.account import CANDIDATE, JUDGE, RESEARCH
from fx_trader.paper.signals import judge_portfolio
from fx_trader.paper.store import PaperStore, day_text
from fx_trader.predict.config import PredictConfig
from fx_trader.predict.metrics import bootstrap_interval, max_drawdown
from fx_trader.predict.portfolio import confirm_criteria
from fx_trader.predict.series import load_series
from fx_trader.predict.sessions import TRADING_DAY_SHIFT_MS, label_end_ms, venue_market
from fx_trader.reports import write_csv
from fx_trader.storage import Store

# 自信の帯の境目。最後の値以上は1つの帯にする
CONFIDENCE_EDGES = (0.5, 0.55, 0.6, 0.65, 0.7)
_BANDS = (
    "値なし",
    f"{CONFIDENCE_EDGES[0]:.2f}未満",
    *(
        f"{low:.2f}以上{high:.2f}未満"
        for low, high in zip(CONFIDENCE_EDGES[:-1], CONFIDENCE_EDGES[1:], strict=True)
    ),
    f"{CONFIDENCE_EDGES[-1]:.2f}以上",
)
_LABEL = "仮想"
_DAY_MS = 86_400_000
_HOUR_MS = 3_600_000
_ALL = "全部"
_MARKETS = {"fx": "FX", "crypto": "暗号資産"}
_TAIL = {True: "含む", False: "含まない"}
# 取引の分け方の順
_TRADE_SPLITS = ("account", "market", "quote_tail", "month", "year")
_MET, _UNMET, _SHORT = "満たす", "満たさない", "日数不足"
# 取引の平均損益の区間の、再標本化の回数と含める割合。判断の材料の日の区間と同じ値
_SAMPLES = 2000
_LEVEL = 0.9
_ACCURACY_COUNTS = (
    "predictions",
    "no_signal",
    "unresolved",
    "flat",
    "neutral",
    "scored",
    "correct",
)
_ACCURACY_VALUES = (
    "accuracy",
    "mean_confidence",
    "brier_count",
    "brier",
    "range_count",
    "mean_abs_error",
    "mean_abs_error_pct",
    "achievement_median",
)
_ACCURACY_KEYS = (
    "split",
    "source",
    "symbol",
    "horizon_min",
    "version",
    "trading_day",
    "jst_hour",
)
_ACCURACY_COLUMNS = (*_ACCURACY_KEYS, *_ACCURACY_COUNTS, *_ACCURACY_VALUES)
_CONFIDENCE_COLUMNS = ("confidence_band", *_ACCURACY_COUNTS, *_ACCURACY_VALUES)
_TRADE_KEYS = ("split", "account", "period", "market", "quote_tail")
_TRADE_VALUES = (
    "count",
    "wins",
    "win_rate",
    "gross_profit_yen",
    "gross_loss_yen",
    "profit_factor",
    "profit_factor_note",
    "total_yen",
    "mean_yen",
    "expected_count",
    "expected_yen",
    "hit_ratio",
    "max_drawdown_yen",
    "traded_days",
    "mean_interval_low",
    "mean_interval_high",
)
_TRADE_COLUMNS = (*_TRADE_KEYS, *_TRADE_VALUES)
_SYMBOL_KEYS = ("account", "trading_day", "source", "symbol", "market")
# 足し合わせられる値だけにする。銘柄ごとの合計でも同じ名前を使う
_SYMBOL_VALUES = (
    "count",
    "wins",
    "quote_tail_count",
    "gross_profit_yen",
    "gross_loss_yen",
    "total_yen",
)
_SYMBOL_COLUMNS = (*_SYMBOL_KEYS, *_SYMBOL_VALUES)
_EVIDENCE_COLUMNS = (
    "section",
    "scope",
    "trading_day",
    "item",
    "value",
    "required",
    "shortfall",
    "result",
    "caution",
    "status",
    "reason",
    "pnl_yen",
)
_PERIOD_ITEMS = (
    "first_day",
    "last_day",
    "days",
    "traded_days",
    "win_days",
    "win_day_ratio",
    "total_yen",
    "mean_yen",
    "interval_low",
    "interval_high",
    "worst_yen",
    "excluded_pnl_yen",
    "excluded_loss_days",
    "excluded_worst_yen",
    "excluded_over_limit",
)
_TRIAL_ITEMS = (
    "logged_at",
    "status",
    "adopted",
    "current",
    "days",
    "win_day_ratio",
    "mean_yen",
    "interval_low",
    "interval_high",
    "worst_yen",
    "note",
)


# {
#   "責務": {"prediction_outcomes": "期間の予測ごとに、実際の変化と当たり外れを返す"},
#   "処理": [
#     "取引日ごとに予測を読み、銘柄ごとにまとめる",
#     "予測の1分前に始まる足と、正解の終わりの1分前に始まる足の、気配の中値の差を求める",
#     "向きがない予測はno_signal、どちらかの足がなければunresolvedにする",
#     "差の大きさが最初の足のスプレッド以下ならflat、向きが0ならneutral、他はscoredにする"
#   ],
#   "引数": {
#     "paper": "仮想取引の記録", "market": "価格の保存先",
#     "first_day": "最初の取引日", "last_day": "最後の取引日"
#   },
#   "戻り値": {
#     "outcomes": "予測の行に、day、hour、result、change、start_mid、correctを足した表の反復子"
#   },
#   "補足": [
#     "正解の終わりが予測の時刻以前の予測は、unresolvedです",
#     "学習の正解と違い、途中の足の欠けは調べません"
#   ]
# }
def prediction_outcomes(
    paper: PaperStore, market: Store, first_day: int, last_day: int
) -> Iterator[dict]:
    for day in range(first_day, last_day + 1):
        start_ms = day * _DAY_MS - TRADING_DAY_SHIFT_MS
        rows = paper.predictions(start_ms, start_ms + _DAY_MS)
        for (source, symbol), group in groupby(
            rows, key=lambda row: (row["source"], row["symbol"])
        ):
            found = list(group)
            changes = _changes(market, source, symbol, found)
            for row, change in zip(found, changes, strict=True):
                yield _outcome(row, day, change)


# {
#   "責務": {"_changes": "1つの銘柄の予測ごとの、実際の中値の変化を調べる"},
#   "処理": [
#     "向きがある予測の、正解の終わりの時刻を時間幅ごとに求める",
#     "必要な期間の気配の足を1回読む",
#     "最初の足と終わりの足の両方がある予測の、終値の差とスプレッドを求める"
#   ],
#   "引数": {"market": "価格の保存先", "source": "取得元", "symbol": "銘柄", "rows": "予測の行"},
#   "戻り値": {"changes": "行と同じ順の(変化, 最初の中値, 最初のスプレッド)かNone"}
# }
def _changes(
    market: Store, source: str, symbol: str, rows: Sequence[Mapping]
) -> list[tuple[float, float, float] | None]:
    changes: list[tuple[float, float, float] | None] = [None] * len(rows)
    pred = np.array([row["pred_ms"] for row in rows], dtype=np.int64)
    horizons = np.array([row["horizon_min"] for row in rows], dtype=np.int64)
    signaled = np.array([row["direction"] is not None for row in rows])
    first = pred - MINUTE_MS
    last = first.copy()
    for horizon in np.unique(horizons[signaled]):
        chosen = signaled & (horizons == horizon)
        end = label_end_ms(pred[chosen], int(horizon), market=venue_market(source))
        last[chosen] = end - MINUTE_MS
    # 終わりが予測の時刻以前の予測は、持てる時間がないので調べない
    wanted = np.flatnonzero(signaled & (last > first))
    if not len(wanted):
        return changes
    series = load_series(
        market,
        source,
        symbol,
        int(first[wanted].min()),
        int(last[wanted].max()) + 1,
        quotes_only=True,
    )
    if not len(series.ts_ms):
        return changes
    top = len(series.ts_ms) - 1
    start = np.minimum(np.searchsorted(series.ts_ms, first[wanted]), top)
    stop = np.minimum(np.searchsorted(series.ts_ms, last[wanted]), top)
    both = (series.ts_ms[start] == first[wanted]) & (series.ts_ms[stop] == last[wanted])
    for position, i, j in zip(wanted[both], start[both], stop[both], strict=True):
        opening = float(series.close[i])
        changes[position] = (float(series.close[j]) - opening, opening, float(series.spread[i]))
    return changes


# {
#   "責務": {"_outcome": "1件の予測の結果の区分を決める"},
#   "処理": ["向き、足の有無、変化とスプレッドの順に調べて、区分と当たり外れを付ける"],
#   "引数": {"row": "予測の行", "day": "取引日", "found": "(変化, 最初の中値, スプレッド)かNone"},
#   "戻り値": {"outcome": "予測の行に結果を足した表"}
# }
def _outcome(row: Mapping, day: int, found: tuple[float, float, float] | None) -> dict:
    direction = row["direction"]
    change = opening = correct = None
    if direction is None:
        result = "no_signal"
    elif found is None:
        result = "unresolved"
    else:
        change, opening, spread = found
        # 学習の正解と同じく、丸め誤差でスプレッドと同じ大きさの変化を向きありにしない
        if not abs(change) > spread * (1 + 1e-9) + 1e-12:
            result = "flat"
        elif direction == 0:
            result = "neutral"
        else:
            result = "scored"
            correct = (change > 0) == (direction > 0)
    hour = (row["pred_ms"] // _HOUR_MS + 9) % 24
    added = {"day": day, "hour": hour, "result": result}
    return dict(row) | added | {"change": change, "start_mid": opening, "correct": correct}


# {
#   "責務": {"_Tally": "予測の1つの分け方の、件数と合計を集める"},
#   "フィールド": {
#     "counts": "区分ごとの件数と、全部の件数と、当たりの件数",
#     "brier_count": "向きありで自信がある件数", "confidence_sum": "その自信の合計",
#     "brier_sum": "(自信−正解)の2乗の合計", "error_sum": "値幅の誤差(価格)の大きさの合計",
#     "error_pct_sum": "最初の中値に対する誤差の割合(%)の合計",
#     "ratios": "実際の変化と期待値の大きさの比"
#   }
# }
@dataclass
class _Tally:
    counts: Counter = field(default_factory=Counter)
    brier_count: int = 0
    confidence_sum: float = 0.0
    brier_sum: float = 0.0
    error_sum: float = 0.0
    error_pct_sum: float = 0.0
    ratios: array = field(default_factory=lambda: array("d"))

    # {
    #   "責務": {"add": "1件の予測の結果を足す"},
    #   "処理": [
    #     "区分を数える", "向きありで自信がある予測は、ブライアスコアの値を足す",
    #     "変化が分かり、期待値が0でない予測は、値幅の誤差と比を足す"
    #   ],
    #   "引数": {"outcome": "prediction_outcomesの1件"},
    #   "戻り値": []
    # }
    def add(self, outcome: Mapping) -> None:
        self.counts.update(("predictions", outcome["result"]))
        confidence = outcome["confidence"]
        if outcome["correct"] is not None:
            self.counts["correct"] += int(outcome["correct"])
            if confidence is not None:
                self.brier_count += 1
                self.confidence_sum += confidence
                self.brier_sum += (confidence - outcome["correct"]) ** 2
        change, expected = outcome["change"], outcome["ev"]
        if change is None or expected is None or expected == 0:
            return
        error = abs(change - expected)
        self.error_sum += error
        self.error_pct_sum += 100 * error / outcome["start_mid"]
        self.ratios.append(abs(change) / abs(expected))

    # {
    #   "責務": {"values": "集めた件数と指標を返す"},
    #   "処理": ["件数が0の指標はNoneにする"],
    #   "引数": {"price": "価格の単位が同じ分け方ならTrue。他は価格の誤差を出さない"},
    #   "戻り値": {"values": "件数と指標"}
    # }
    def values(self, price: bool) -> dict:
        counts = {name: self.counts[name] for name in _ACCURACY_COUNTS}
        ranged = len(self.ratios)
        return counts | {
            "accuracy": _ratio(counts["correct"], counts["scored"]),
            "mean_confidence": _ratio(self.confidence_sum, self.brier_count),
            "brier_count": self.brier_count,
            "brier": _ratio(self.brier_sum, self.brier_count),
            "range_count": ranged,
            "mean_abs_error": _ratio(self.error_sum, ranged) if price else None,
            "mean_abs_error_pct": _ratio(self.error_pct_sum, ranged),
            "achievement_median": float(np.median(self.ratios)) if ranged else None,
        }


# {
#   "責務": {"_ratio": "件数が0なら値なしにして、割り算をする"},
#   "処理": ["割る数が0かNoneか調べる"],
#   "引数": {"total": "割られる数", "count": "割る数"},
#   "戻り値": {"ratio": "値かNone"}
# }
def _ratio(total: float, count: float) -> float | None:
    return float(total / count) if count else None


# {
#   "責務": {"accuracy_rows": "予測の結果を、分け方ごとの正解率の行にまとめる"},
#   "処理": [
#     "全体、銘柄と時間幅と版、取引日、日本時間の時、自信の帯に順に足す",
#     "全体と自信の帯は、件数が0でも行を作る",
#     "正解率とブライアスコアは、向きありの予測だけで求める",
#     "値幅の誤差と達成率は、変化が分かって期待値が0でない予測で求める"
#   ],
#   "引数": {"outcomes": "prediction_outcomesの反復子"},
#   "戻り値": {"rows": "splitと分け方の値と、件数と指標を持つ行"},
#   "補足": [
#     "銘柄と時間幅の行は、違う版の予測を合算しないように版ごとに分けます",
#     "価格の誤差は、銘柄と時間幅の行だけに出します。他の行は割合の誤差を使います"
#   ]
# }
def accuracy_rows(outcomes: Iterable[dict]) -> list[dict]:
    tallies: dict[tuple, _Tally] = {("all",): _Tally()}
    tallies |= {("confidence", number): _Tally() for number in range(len(_BANDS))}
    for item in outcomes:
        confidence = item["confidence"]
        band = 0 if confidence is None else 1 + bisect_right(CONFIDENCE_EDGES, confidence)
        for key in (
            ("all",),
            (
                "symbol_horizon",
                item["source"],
                item["symbol"],
                item["horizon_min"],
                item["version"],
            ),
            ("day", item["day"]),
            ("hour", item["hour"]),
            ("confidence", band),
        ):
            tally = tallies.get(key)
            if tally is None:
                tally = tallies[key] = _Tally()
            tally.add(item)
    order = ("all", "symbol_horizon", "day", "hour", "confidence")
    rows = []
    for key in sorted(tallies, key=lambda item: (order.index(item[0]), item[1:])):
        split, *parts = key
        row = dict.fromkeys((*_ACCURACY_KEYS, "confidence_band")) | {"split": split}
        if split == "symbol_horizon":
            row["source"], row["symbol"], row["horizon_min"], row["version"] = parts
        elif split == "day":
            row["trading_day"] = day_text(parts[0])
        elif split == "hour":
            row["jst_hour"] = parts[0]
        elif split == "confidence":
            row["confidence_band"] = _BANDS[parts[0]]
        rows.append(row | tallies[key].values(split == "symbol_horizon"))
    return rows


# {
#   "責務": {"_Ledger": "取引の1つの分け方の、件数と合計を集める"},
#   "フィールド": {
#     "count": "取引の数", "wins": "利益の取引の数", "profit": "利益の合計(円)",
#     "loss": "損失の合計の大きさ(円)", "expected_count": "予想の利益がある取引の数",
#     "expected": "予想の利益の合計(円)", "matched": "予想の利益がある取引の損益の合計(円)",
#     "days": "決済の取引日ごとの[損益の合計, 取引の数]"
#   }
# }
@dataclass
class _Ledger:
    count: int = 0
    wins: int = 0
    profit: Decimal = Decimal(0)
    loss: Decimal = Decimal(0)
    expected_count: int = 0
    expected: Decimal = Decimal(0)
    matched: Decimal = Decimal(0)
    days: dict[int, list] = field(default_factory=dict)

    # {
    #   "責務": {"add": "1件の取引を足す"},
    #   "処理": ["利益と損失に分けて足す", "予想の利益がある場合は足す", "決済の日の合計に足す"],
    #   "引数": {"pnl": "損益(円)", "day": "決済の取引日", "expected": "予想の利益(円)かNone"},
    #   "戻り値": []
    # }
    def add(self, pnl: Decimal, day: int, expected: Decimal | None) -> None:
        self.count += 1
        if pnl > 0:
            self.wins += 1
            self.profit += pnl
        else:
            self.loss -= pnl
        if expected is not None:
            self.expected_count += 1
            self.expected += expected
            self.matched += pnl
        total = self.days.setdefault(day, [Decimal(0), 0])
        total[0] += pnl
        total[1] += 1

    # {
    #   "責務": {"values": "集めた取引の指標を返す"},
    #   "処理": [
    #     "件数が0の指標はNoneにする。損失の合計が0なら、利益と損失の比は損失なしにする",
    #     "予想の利益の合計が0以下なら、損益の正解率はNoneにする",
    #     "最大の下落は、決済の取引日の順の損益の累計から求める",
    #     "取引日を選び直して、1回あたりの平均損益の90%の区間を求める"
    #   ],
    #   "引数": {},
    #   "戻り値": {"values": "件数と指標"}
    # }
    def values(self) -> dict:
        daily = [self.days[day] for day in sorted(self.days)]
        low, high = _trade_interval(daily)
        factor = _ratio(float(self.profit), float(self.loss))
        total = self.profit - self.loss
        return {
            "count": self.count,
            "wins": self.wins,
            "win_rate": _ratio(self.wins, self.count),
            "gross_profit_yen": self.profit,
            "gross_loss_yen": self.loss,
            "profit_factor": factor,
            "profit_factor_note": "損失なし" if self.count and not self.loss else "",
            "total_yen": total,
            "mean_yen": _ratio(float(total), self.count),
            "expected_count": self.expected_count,
            "expected_yen": self.expected if self.expected_count else None,
            "hit_ratio": (float(self.matched / self.expected) if self.expected > 0 else None),
            "max_drawdown_yen": (
                max_drawdown([float(value) for value, _ in daily]) if daily else None
            ),
            "traded_days": len(daily),
            "mean_interval_low": low,
            "mean_interval_high": high,
        }


# {
#   "責務": {"_trade_interval": "取引日の再標本化で、1回あたりの平均損益の90%の区間を見積もる"},
#   "処理": [
#     "取引がある日を、同じ日数だけ重複ありで選び直す",
#     "選んだ日の損益の合計を取引の数で割る。これを繰り返して、両側を同じ割合で除く"
#   ],
#   "引数": {"daily": "日ごとの(損益の合計, 取引の数)"},
#   "戻り値": ["下側。取引がある日が2日未満ならNone", "上側。同じ"],
#   "補足": ["1日だけでは区間の幅が0になり、確かに見えるので出しません。乱数の種は固定です"]
# }
def _trade_interval(daily: Sequence[Sequence]) -> tuple[float | None, float | None]:
    if len(daily) < 2:
        return None, None
    totals = np.array([float(total) for total, _ in daily])
    counts = np.array([count for _, count in daily])
    chosen = np.random.default_rng(0).integers(len(daily), size=(_SAMPLES, len(daily)))
    means = totals[chosen].sum(axis=1) / counts[chosen].sum(axis=1)
    tail = (1 - _LEVEL) / 2
    low, high = np.quantile(means, (tail, 1 - tail))
    return float(low), float(high)


# {
#   "責務": {"trade_rows": "期間に決済した仮想の取引を、口座ごとの分け方の行にまとめる"},
#   "処理": [
#     "判定と研究の口座と、日の記録がある口座は、取引がなくても行を作る",
#     "取引を1件ずつ読み、口座の全体、FXと暗号資産、気配の足を含むかどうかに足す",
#     "月と年は、FXと暗号資産を分け、その中を気配の足を含むかどうかにも分ける",
#     "予想の利益は(期待値の大きさ−費用)×数量×建てる判断の時の円の値にする"
#   ],
#   "引数": {"paper": "仮想取引の記録", "first_day": "最初の取引日", "last_day": "最後の取引日"},
#   "戻り値": {"rows": "splitと口座と分け方の値と、件数と指標を持つ行"},
#   "補足": [
#     "口座どうしは合算しません。月と年は、期間内に決済した取引だけの合計です",
#     "予測の行か円の値がない取引は、損益の正解率だけから除き、expected_countに数えません"
#   ]
# }
def trade_rows(paper: PaperStore, first_day: int, last_day: int) -> list[dict]:
    ledgers: dict[tuple[str, str, str, str, str], _Ledger] = {}

    # {
    #   "責務": {"ledger": "分け方の集計を返し、なければ作る"},
    #   "処理": ["キーで探す"],
    #   "引数": {"key": "(分け方, 口座, 期間, 市場, 気配の足)"},
    #   "戻り値": {"found": "集計"}
    # }
    def ledger(*key: str) -> _Ledger:
        found = ledgers.get(key)
        if found is None:
            found = ledgers[key] = _Ledger()
        return found

    # {
    #   "責務": {"seed": "口座の、期間で分けない行を用意する"},
    #   "処理": ["全体、市場、気配の足の有無の行を作る"],
    #   "引数": {"account": "口座"},
    #   "戻り値": []
    # }
    def seed(account: str) -> None:
        ledger("account", account, "", _ALL, _ALL)
        for market in _MARKETS.values():
            ledger("market", account, "", market, _ALL)
        for tail in _TAIL.values():
            ledger("quote_tail", account, "", _ALL, tail)

    for account in {JUDGE, RESEARCH, *paper.daily_accounts(first_day, last_day)}:
        seed(account)
    for row in paper.trade_details(first_day, last_day):
        account, day = row["account"], row["exit_day"]
        seed(account)
        market = _MARKETS[venue_market(row["source"])]
        tail = _TAIL[bool(row["quote_tail"])]
        text = day_text(day)
        keys = [
            ("account", account, "", _ALL, _ALL),
            ("market", account, "", market, _ALL),
            ("quote_tail", account, "", _ALL, tail),
        ]
        keys += [
            (split, account, period, market, part)
            for split, period in (("month", text[:7]), ("year", text[:4]))
            for part in (_ALL, tail)
        ]
        expected = _expected_yen(row)
        for key in keys:
            ledger(*key).add(row["pnl_yen"], day, expected)
    markets = (_ALL, *_MARKETS.values())
    tails = (_ALL, *_TAIL.values())
    ordered = sorted(
        ledgers,
        key=lambda key: (
            key[1],
            _TRADE_SPLITS.index(key[0]),
            key[2],
            markets.index(key[3]),
            tails.index(key[4]),
        ),
    )
    return [dict(zip(_TRADE_KEYS, key, strict=True)) | ledgers[key].values() for key in ordered]


# {
#   "責務": {"symbol_day_rows": "期間に決済した仮想の取引を、口座と銘柄と決済の取引日ごとに足す"},
#   "処理": [
#     "取引を1件ずつ読み、件数、利益の件数、気配の足を含む件数、利益と損失の大きさを足す",
#     "口座、取引日、取得元、銘柄の順に並べる"
#   ],
#   "引数": {"paper": "仮想取引の記録", "first_day": "最初の取引日", "last_day": "最後の取引日"},
#   "戻り値": {"rows": "_SYMBOL_COLUMNSの値を持つ行。取引がない銘柄と日の行は作らない"},
#   "補足": ["持ち越し中の建玉の評価は入りません。口座どうしは合算しません"]
# }
def symbol_day_rows(paper: PaperStore, first_day: int, last_day: int) -> list[dict]:
    found: dict[tuple[str, int, str, str], dict] = {}
    for row in paper.trade_details(first_day, last_day):
        key = (row["account"], row["exit_day"], row["source"], row["symbol"])
        entry = found.get(key)
        if entry is None:
            entry = found[key] = dict.fromkeys(_SYMBOL_VALUES, 0)
        pnl = row["pnl_yen"]
        entry["count"] += 1
        entry["wins"] += pnl > 0
        entry["quote_tail_count"] += bool(row["quote_tail"])
        entry["gross_profit_yen" if pnl > 0 else "gross_loss_yen"] += abs(pnl)
        entry["total_yen"] += pnl
    return [
        {
            "account": account,
            "trading_day": day_text(day),
            "source": source,
            "symbol": symbol,
            "market": _MARKETS[venue_market(source)],
        }
        | found[(account, day, source, symbol)]
        for account, day, source, symbol in sorted(found)
    ]


# {
#   "責務": {"_symbol_totals": "銘柄と日の行を、口座と銘柄ごとの期間の合計にする"},
#   "処理": ["同じ口座と銘柄の値を足し、決済があった日を数える"],
#   "引数": {"rows": "symbol_day_rowsの行"},
#   "戻り値": {"totals": "口座、取得元、銘柄の順の行。traded_daysは決済があった日の数"}
# }
def _symbol_totals(rows: Sequence[Mapping]) -> list[dict]:
    totals: dict[tuple[str, str, str], dict] = {}
    for row in rows:
        key = (row["account"], row["source"], row["symbol"])
        entry = totals.get(key)
        if entry is None:
            entry = totals[key] = {
                name: row[name] for name in ("account", "source", "symbol", "market")
            } | dict.fromkeys(("traded_days", *_SYMBOL_VALUES), 0)
        entry["traded_days"] += 1
        for name in _SYMBOL_VALUES:
            entry[name] += row[name]
    return [totals[key] for key in sorted(totals)]


# {
#   "責務": {"_expected_yen": "取引の、予想の利益の円を返す"},
#   "処理": ["(期待値の大きさ−費用)に、数量と円の値を掛ける"],
#   "引数": {"row": "trade_detailsの1件"},
#   "戻り値": {"yen": "円。値が1つでもなければNone"}
# }
def _expected_yen(row: Mapping) -> Decimal | None:
    if any(row[name] is None for name in ("ev", "cost", "quantity", "rate")):
        return None
    return Decimal(str(abs(row["ev"]) - row["cost"])) * row["quantity"] * row["rate"]


# {
#   "責務": {"judge_evidence": "判定の口座の日の損益が、全体の基準を満たすか調べる"},
#   "処理": [
#     "判定の口座の最初の日の記録から最後の取引日まで、全部の日を調べる",
#     "状態がokの日の損益を使い、取引のない日は0にする。他の日は状態、損益と一緒に除いた日にする",
#     "日の記録がない日は、状態をno_recordにして除いた日にする",
#     "全期間を主の結果にし、最後の取引日の組み合わせを使う期間も同じ基準で調べる",
#     "組み合わせは、判定と候補の口座の日の記録から、仮想取引と同じ選び直しで求める",
#     "選び直しには、日の損益と建玉ごとの内訳を渡す。基準に使う日の損益は口座全体の値にする",
#     "組み合わせの試行の、確かめる期間の成績を並べる"
#   ],
#   "引数": {
#     "paper": "仮想取引の記録", "trials": "予測の試行", "config": "予測の設定",
#     "last_day": "最後の取引日"
#   },
#   "戻り値": {
#     "evidence": "基準の値、全期間のmain、今の組み合わせの期間のcurrent(なければNone)、試行の一覧"
#   },
#   "補足": ["基準を満たしても、注文や設定は変えません"]
# }
def judge_evidence(
    paper: PaperStore, trials: Sequence[Mapping], config: PredictConfig, last_day: int
) -> dict:
    records = {row["day"]: row for row in paper.daily(JUDGE, 0, last_day)}
    first_day = min(records, default=None)
    days = range(0) if first_day is None else range(first_day, last_day + 1)
    counts = {} if first_day is None else paper.exit_counts(JUDGE, first_day, last_day)
    pnls = {} if first_day is None else paper.day_pnls(JUDGE, first_day, last_day)
    day_rows = [
        _day_row(day, records.get(day), counts.get(day, 0), pnls.get(day, Decimal(0)))
        for day in days
    ]
    parts = {} if first_day is None else paper.day_parts(JUDGE, first_day, last_day)
    history = [
        {
            "account": JUDGE,
            "day": day,
            "status": row["status"],
            "pnl_yen": pnls.get(day, Decimal(0)),
            "parts": parts.get(day, {}),
        }
        for day, row in records.items()
    ]
    candidates = paper.daily(CANDIDATE, 0, last_day)
    if candidates:
        found = paper.day_pnls(CANDIDATE, candidates[0]["day"], last_day)
        detail = paper.day_parts(CANDIDATE, candidates[0]["day"], last_day)
        history += [
            {
                "account": CANDIDATE,
                "day": row["day"],
                "status": row["status"],
                "pnl_yen": found.get(row["day"], Decimal(0)),
                "parts": detail.get(row["day"], {}),
            }
            for row in candidates
        ]
    current, current_days = _current_portfolio(trials, history, days, last_day, config)
    current_period = None
    if current is not None:
        chosen = [row for row in day_rows if row["trading_day"] in current_days]
        current_period = _period("current", chosen, config)
    settings = config.portfolio
    return {
        "account": JUDGE,
        "last_day": last_day,
        "criteria_values": {
            "min_days": settings.confirm_min_days,
            "win_day_ratio": config.adopt_win_day_ratio,
            "loss_limit_yen": settings.budget_yen * settings.daily_loss_share,
        },
        "main": _period("all", day_rows, config),
        "current": current_period,
        "current_trial": None if current is None else current["id"],
        "trials": [
            _trial_row(trial, current)
            for trial in sorted(trials, key=lambda item: item["id"])
            if trial.get("kind") == "portfolio"
        ],
    }


# {
#   "責務": {"_current_portfolio": "最後の取引日の組み合わせと、それを使う取引日を返す"},
#   "処理": ["取引日ごとの組み合わせを調べて、最後の取引日と同じ試行の日を集める"],
#   "引数": {
#     "trials": "試行", "history": "判定と候補の口座の日の記録と内訳(judge_portfolioのdaily)",
#     "days": "調べる取引日", "last_day": "最後の取引日", "config": "予測の設定"
#   },
#   "戻り値": ["今の組み合わせの試行。なければNone", "その組み合わせを使う取引日の集合"],
#   "補足": ["組み合わせの選び方を呼ぶのは、この分析ではここだけです"]
# }
def _current_portfolio(
    trials: Sequence[Mapping],
    history: Sequence[Mapping],
    days: Iterable[int],
    last_day: int,
    config: PredictConfig,
) -> tuple[Mapping | None, set[int]]:
    chosen = {
        day: judge_portfolio(trials, history, day, config).incumbent for day in (*days, last_day)
    }
    current = chosen[last_day]
    if current is None:
        return None, set()
    return current, {
        day for day, trial in chosen.items() if trial is not None and trial["id"] == current["id"]
    }


# {
#   "責務": {"_day_row": "判定の口座の1日分の材料を作る"},
#   "処理": ["日の記録の状態と理由、決済した取引の数、日に分けた損益をまとめる"],
#   "引数": {
#     "day": "取引日", "record": "日の記録かNone", "trades": "決済した取引の数",
#     "pnl": "日に分けた損益(円)"
#   },
#   "戻り値": {"row": "取引日、状態、理由、取引の数、損益、基準に使うか"}
# }
def _day_row(day: int, record: Mapping | None, trades: int, pnl: Decimal) -> dict:
    status = "no_record" if record is None else record["status"]
    return {
        "trading_day": day,
        "status": status,
        "reason": "日の記録がありません" if record is None else record["reason"],
        "trades": trades,
        "pnl_yen": pnl,
        "included": status == "ok",
    }


# {
#   "責務": {"_period": "期間の日の損益を、全体の基準で調べる"},
#   "処理": [
#     "状態がokの日の、勝ちの日の割合、平均とその90%の区間、最悪の日を求める",
#     "確かめる期間と同じ基準で調べ、値と足りない大きさを出す",
#     "日数が下限に足りなければ、全部の基準の結果を日数不足にする",
#     "除いた日を、状態ごとの数と日の一覧にする",
#     "除いた日に負けの日があれば、日の数と最悪の金額を注意にする。上限を超える場合は明記する",
#     "区間の下限がちょうど0の場合は、その基準に0より大きい値が必要という注意を付ける"
#   ],
#   "引数": {"scope": "allかcurrent", "day_rows": "_day_rowの一覧", "config": "予測の設定"},
#   "戻り値": {"period": "期間の成績、基準、結果、注意、除いた日、全部の日"},
#   "補足": ["注意は表示だけで、基準の値と結果は変えません"]
# }
def _period(scope: str, day_rows: Sequence[dict], config: PredictConfig) -> dict:
    used = [row for row in day_rows if row["included"]]
    excluded = [row for row in day_rows if not row["included"]]
    values = [row["pnl_yen"] for row in used]
    count = len(values)
    wins = sum(value > 0 for value in values)
    total = sum(values, Decimal(0))
    worst = min(values, default=None)
    ratio = _ratio(wins, count)
    interval = bootstrap_interval([float(value) for value in values])
    low = None if interval is None else interval[0]
    lowest = None if worst is None else float(worst)
    met = confirm_criteria({"win_day_ratio": ratio, "interval": interval, "worst": lowest}, config)
    settings = config.portfolio
    minimum = settings.confirm_min_days
    limit = -settings.budget_yen * settings.daily_loss_share
    enough = count >= minimum
    losses = [row["pnl_yen"] for row in excluded if row["pnl_yen"] < 0]
    excluded_worst = min(losses, default=None)
    over = excluded_worst is not None and float(excluded_worst) < limit
    caution = None
    if losses:
        caution = (
            f"注意: 除いた日に、{_LABEL}の負けの日が{len(losses)}日あります。"
            f"最悪は{excluded_worst:,.2f}円です"
        )
        if over:
            caution += f"。日の損失の上限{-limit:,.0f}円を超えています"
    # 基準ごとの注意。除いた日の負けは、勝ちの日の割合と最悪の日に入らない
    cautions = {"win_days": caution, "worst_within_limit": caution}
    if low == 0:
        cautions["interval_low_positive"] = "下限がちょうど0です。0より大きい値が必要です"
    # (名前, 値, 必要な値, 足りない大きさ, 満たすか)
    checks = (
        ("days", count, minimum, max(0, minimum - count), enough),
        (
            "win_days",
            ratio,
            config.adopt_win_day_ratio,
            None if ratio is None else max(0.0, config.adopt_win_day_ratio - ratio),
            met["win_days"],
        ),
        (
            "interval_low_positive",
            low,
            0,
            None if low is None else max(0.0, -low),
            met["interval_low_positive"],
        ),
        (
            "worst_within_limit",
            lowest,
            limit,
            None if lowest is None else max(0.0, limit - lowest),
            met["worst_within_limit"],
        ),
    )

    # {
    #   "責務": {"judged": "基準の結果の言葉を返す"},
    #   "処理": ["日数が足りなければ日数不足、他は満たすかで選ぶ"],
    #   "引数": {"passed": "基準を満たすならTrue"},
    #   "戻り値": {"result": "満たす、満たさない、日数不足"}
    # }
    def judged(passed: bool) -> str:
        if not enough:
            return _SHORT
        return _MET if passed else _UNMET

    return {
        "scope": scope,
        "first_day": day_rows[0]["trading_day"] if day_rows else None,
        "last_day": day_rows[-1]["trading_day"] if day_rows else None,
        "days": count,
        "traded_days": sum(row["trades"] > 0 for row in used),
        "win_days": wins,
        "win_day_ratio": ratio,
        "total_yen": total,
        "mean_yen": _ratio(float(total), count),
        "interval": interval,
        "interval_low": low,
        "interval_high": None if interval is None else interval[1],
        "worst_yen": worst,
        "criteria": [
            {
                "name": name,
                "value": value,
                "required": required,
                "shortfall": shortfall,
                "result": judged(passed),
                "caution": cautions.get(name),
            }
            for name, value, required, shortfall, passed in checks
        ],
        "result": judged(met["adopted"]),
        "caution": caution,
        "excluded_loss_days": len(losses),
        "excluded_worst_yen": excluded_worst,
        "excluded_over_limit": over,
        "excluded": excluded,
        "excluded_counts": dict(sorted(Counter(row["status"] for row in excluded).items())),
        "excluded_pnl_yen": sum((row["pnl_yen"] for row in excluded), Decimal(0)),
        "day_rows": list(day_rows),
    }


# {
#   "責務": {"_trial_row": "組み合わせの試行の、確かめる期間の成績を1行にする"},
#   "処理": ["記録した値を取り出す。記録がない値はNoneにする"],
#   "引数": {"trial": "組み合わせの試行", "current": "今の組み合わせの試行かNone"},
#   "戻り値": {"row": "番号、状態、採用、今の組み合わせか、成績、理由"}
# }
def _trial_row(trial: Mapping, current: Mapping | None) -> dict:
    confirm = trial.get("confirm") or {}
    interval = confirm.get("interval") or (None, None)
    return {
        "id": trial["id"],
        "logged_at": trial.get("logged_at"),
        "status": trial.get("status"),
        "adopted": trial.get("adopted"),
        "current": current is not None and trial["id"] == current["id"],
        "days": confirm.get("days"),
        "win_day_ratio": confirm.get("win_day_ratio"),
        "mean_yen": confirm.get("mean"),
        "interval_low": interval[0],
        "interval_high": interval[1],
        "worst_yen": confirm.get("worst"),
        "note": trial.get("reason") or (trial.get("unjudged") or {}).get("reason"),
    }


# {
#   "責務": {"build_report": "期間の記録を読んで、レポートの中身を作る"},
#   "処理": ["予測の結果、取引、判断の材料を集める"],
#   "引数": {
#     "paper": "仮想取引の記録", "market": "価格と試行の保存先", "config": "予測の設定",
#     "first_day": "最初の取引日", "last_day": "最後の取引日"
#   },
#   "戻り値": {
#     "report": "first_day、last_day、latest_closed_day、accuracy、trades、symbol_days、evidence"
#   },
#   "補足": ["判断の材料は、最初の取引日に関係なく、判定の口座の全期間です"]
# }
def build_report(
    paper: PaperStore, market: Store, config: PredictConfig, first_day: int, last_day: int
) -> dict:
    return {
        "first_day": first_day,
        "last_day": last_day,
        "latest_closed_day": paper.latest_daily_day(),
        "accuracy": accuracy_rows(prediction_outcomes(paper, market, first_day, last_day)),
        "trades": trade_rows(paper, first_day, last_day),
        "symbol_days": symbol_day_rows(paper, first_day, last_day),
        "evidence": judge_evidence(paper, market.trials(), config, last_day),
    }


# {
#   "責務": {"write_analysis": "レポートの中身を、CSVと1つのHTMLに書く"},
#   "処理": [
#     "予測の分け方と自信の帯を、accuracy.csvとconfidence.csvに書く",
#     "取引の分け方と、月と年の合計を、trades.csvとmonthly.csvに書く",
#     "口座と銘柄と取引日ごとの損益をsymbol_daily.csvに書く",
#     "判断の材料をevidence.csvに書き、全部の表をreport.htmlに書く",
#     "全部の表の最初の列に仮想と書く"
#   ],
#   "引数": {"report": "build_reportの形の表", "directory": "保存先のフォルダ"},
#   "戻り値": {
#     "paths": "書いたCSV(accuracy、confidence、trades、monthly、evidence、symbol_dailyの順)とHTML"
#   },
#   "副作用": {"ファイル": "作るか置き換える"}
# }
def write_analysis(report: Mapping, directory: Path) -> list[Path]:
    directory = Path(directory)
    accuracy, trades = report["accuracy"], report["trades"]
    tables = (
        (
            "accuracy.csv",
            _ACCURACY_COLUMNS,
            [row for row in accuracy if row["split"] != "confidence"],
        ),
        (
            "confidence.csv",
            _CONFIDENCE_COLUMNS,
            [row for row in accuracy if row["split"] == "confidence"],
        ),
        (
            "trades.csv",
            _TRADE_COLUMNS,
            [row for row in trades if row["split"] not in ("month", "year")],
        ),
        (
            "monthly.csv",
            _TRADE_COLUMNS,
            [row for row in trades if row["split"] in ("month", "year")],
        ),
        ("evidence.csv", _EVIDENCE_COLUMNS, _evidence_table(report["evidence"])),
        ("symbol_daily.csv", _SYMBOL_COLUMNS, report["symbol_days"]),
    )
    paths = []
    for name, columns, rows in tables:
        path = directory / name
        write_csv(
            path,
            [f"区分({_LABEL})", *columns],
            [[_LABEL, *(_csv_value(row.get(column)) for column in columns)] for row in rows],
        )
        paths.append(path)
    page = directory / "report.html"
    work = page.with_name(page.name + ".tmp")
    work.write_text(_page(report), encoding="utf-8")
    work.replace(page)
    return [*paths, page]


# {
#   "責務": {"_csv_value": "値をCSVに書く形にする"},
#   "処理": ["値なしは空にする"],
#   "引数": {"value": "値"},
#   "戻り値": {"cell": "書く値"}
# }
def _csv_value(value: Any) -> Any:
    return "" if value is None else value


# {
#   "責務": {"_evidence_table": "判断の材料を、縦に並べたCSVの行にする"},
#   "処理": [
#     "期間ごとに、成績、基準と全体の結果、除いた日の状態ごとの数を行にする",
#     "全期間の日を1日ずつ行にする。基準に使うかをresultに書く",
#     "組み合わせの試行の値を、項目ごとの行にする"
#   ],
#   "引数": {"evidence": "judge_evidenceの結果"},
#   "戻り値": {"rows": "sectionと値を持つ行"}
# }
def _evidence_table(evidence: Mapping) -> list[dict]:
    rows: list[dict] = []
    for period in (evidence["main"], evidence["current"]):
        if period is None:
            continue
        scope = period["scope"]
        for name in _PERIOD_ITEMS:
            value = period[name]
            if name in ("first_day", "last_day") and value is not None:
                value = day_text(value)
            rows.append({"section": "summary", "scope": scope, "item": name, "value": value})
        for item in period["criteria"]:
            shared = {key: value for key, value in item.items() if key != "name"}
            rows.append({"section": "criterion", "scope": scope, "item": item["name"]} | shared)
        overall = {"result": period["result"], "caution": period["caution"]}
        rows.append({"section": "criterion", "scope": scope, "item": "overall"} | overall)
        rows += [
            {"section": "excluded_count", "scope": scope, "item": status, "value": count}
            for status, count in period["excluded_counts"].items()
        ]
    rows += [
        {
            "section": "day",
            "scope": "all",
            "trading_day": day_text(row["trading_day"]),
            "item": "trades",
            "value": row["trades"],
            "result": "含む" if row["included"] else "除く",
            "status": row["status"],
            "reason": row["reason"],
            "pnl_yen": row["pnl_yen"],
        }
        for row in evidence["main"]["day_rows"]
    ]
    rows += [
        {"section": "trial", "scope": trial["id"], "item": name, "value": trial[name]}
        for trial in evidence["trials"]
        for name in _TRIAL_ITEMS
    ]
    return rows


# HTMLの表の列の、見出しと値の作り方
_Column = tuple[str, Callable[[Mapping], str]]


# {
#   "責務": {"_text": "値を表示の文字にする"},
#   "処理": ["値なしは横棒、真偽は日本語、小数と金額は桁をそろえる"],
#   "引数": {"value": "値"},
#   "戻り値": {"text": "文字"}
# }
def _text(value: Any) -> str:
    if value is None or value == "":
        return "-"
    if isinstance(value, bool):
        return "はい" if value else "いいえ"
    if isinstance(value, Decimal):
        return f"{value:,.2f}"
    if isinstance(value, float):
        return f"{value:,.4f}"
    return str(value)


# {
#   "責務": {"_plain": "値をそのまま表示する列を作る"},
#   "処理": ["見出しと、値を表示する関数を組にする"],
#   "引数": {"label": "見出し", "key": "行のキー"},
#   "戻り値": {"column": "列"}
# }
def _plain(label: str, key: str) -> _Column:
    return label, lambda row: _text(row[key])


# {
#   "責務": {"_percent": "割合を百分率で表示する列を作る"},
#   "処理": ["値なしは横棒にする"],
#   "引数": {"label": "見出し", "key": "行のキー"},
#   "戻り値": {"column": "列"}
# }
def _percent(label: str, key: str) -> _Column:
    return label, lambda row: "-" if row[key] is None else f"{row[key]:.1%}"


# {
#   "責務": {"_day_column": "取引日の番号を日付で表示する列を作る"},
#   "処理": ["日付の文字にする"],
#   "引数": {"label": "見出し", "key": "行のキー"},
#   "戻り値": {"column": "列"}
# }
def _day_column(label: str, key: str) -> _Column:
    return label, lambda row: "-" if row[key] is None else day_text(row[key])


# {
#   "責務": {"_table": "仮想と書いた見出しの表をHTMLにする"},
#   "処理": ["値をエスケープする", "行がなければ、記録がないことを1行で示す"],
#   "引数": {"caption": "表の名前", "columns": "列", "rows": "行"},
#   "戻り値": {"html": "表"}
# }
def _table(caption: str, columns: Sequence[_Column], rows: Sequence[Mapping]) -> str:
    head = "".join(f'<th scope="col">{escape(name)}</th>' for name, _ in columns)
    body = "".join(
        "<tr>" + "".join(f"<td>{escape(cell(row))}</td>" for _, cell in columns) + "</tr>\n"
        for row in rows
    )
    if not rows:
        body = f'<tr><td colspan="{len(columns)}">記録がありません</td></tr>\n'
    return (
        f'<div class="table"><table>\n<caption>{_LABEL}: {escape(caption)}</caption>\n'
        f"<thead><tr>{head}</tr></thead>\n<tbody>\n{body}</tbody>\n</table></div>"
    )


_CRITERION_NAMES = {
    "days": "市場が開いた日数(状態がokの日)",
    "win_days": "勝ちの日の割合",
    "interval_low_positive": "1日の平均損益の90%の区間の下限(0より大きい)",
    "worst_within_limit": "最悪の日の損益(円)",
}
_SCOPE_NAMES = {"all": "判定の口座の全期間(主の結果)", "current": "今の組み合わせの期間"}
_STATUS_NAMES = {
    "ok": "ok",
    "no_portfolio": "組み合わせなし",
    "no_model": "版なし",
    "market_closed": "市場の休み",
    "no_price": "価格なし",
    "unsupported_portfolio": "対応していない組み合わせ",
    "no_record": "日の記録なし",
}


# {
#   "責務": {"_period_html": "1つの期間の判断の材料をHTMLにする"},
#   "処理": [
#     "結果と、その横の注意を表示する",
#     "成績、基準、除いた日の状態ごとの数と一覧、理由があるokの日を表にする",
#     "区間の下限がちょうど0の不足は、0より大きい値が必要と表示する"
#   ],
#   "引数": {"period": "期間の成績"},
#   "戻り値": {"html": "見出しと表"}
# }
def _period_html(period: Mapping) -> str:
    name = _SCOPE_NAMES[period["scope"]]
    day_columns = (
        _day_column("取引日", "trading_day"),
        ("状態", lambda row: _STATUS_NAMES.get(row["status"], row["status"])),
        _plain("理由", "reason"),
        _plain("決済の数", "trades"),
        _plain("損益(円)", "pnl_yen"),
    )
    result = f"<strong>{_LABEL}の結果: {period['result']}</strong>"
    if period["caution"]:
        result += f" <strong>{escape(period['caution'])}</strong>"
    parts = [
        f"<h2>{_LABEL}の判断の材料: {name}</h2>",
        f"<p>{result}</p>",
        _table(
            f"{name}の成績",
            (
                _day_column("開始", "first_day"),
                _day_column("終了", "last_day"),
                _plain("対象の日", "days"),
                _plain("決済があった日", "traded_days"),
                _plain("勝ちの日", "win_days"),
                _percent("勝ちの日の割合", "win_day_ratio"),
                _plain("損益の合計(円)", "total_yen"),
                _plain("1日の平均(円)", "mean_yen"),
                _plain("区間の下限(円)", "interval_low"),
                _plain("区間の上限(円)", "interval_high"),
                _plain("最悪の日(円)", "worst_yen"),
                _plain("除いた日の損益(円)", "excluded_pnl_yen"),
                _plain("除いた負けの日", "excluded_loss_days"),
                _plain("除いた日の最悪(円)", "excluded_worst_yen"),
                _plain("除いた日が上限超え", "excluded_over_limit"),
            ),
            [period],
        ),
        _table(
            f"{name}の基準",
            (
                ("基準", lambda row: _CRITERION_NAMES[row["name"]]),
                _plain("値", "value"),
                _plain("必要な値", "required"),
                (
                    "不足",
                    lambda row: (
                        "0より大きい値が必要"
                        if row["name"] == "interval_low_positive" and row["value"] == 0
                        else _text(row["shortfall"])
                    ),
                ),
                _plain("結果", "result"),
                _plain("注意", "caution"),
            ),
            period["criteria"],
        ),
        _table(
            f"{name}の除いた日の数",
            (
                ("状態", lambda row: _STATUS_NAMES.get(row["status"], row["status"])),
                _plain("日数", "count"),
            ),
            [{"status": key, "count": value} for key, value in period["excluded_counts"].items()],
        ),
        _table(f"{name}の除いた日", day_columns, period["excluded"]),
        _table(
            f"{name}の、基準に使い、理由が残る日",
            day_columns,
            [row for row in period["day_rows"] if row["included"] and row["reason"]],
        ),
    ]
    return "\n".join(parts)


# {
#   "責務": {"_page": "レポートの全体のHTMLを作る"},
#   "処理": [
#     "注意、判断の材料、組み合わせの試行、予測の結果、自信の帯、取引、月と年の順に並べる"
#   ],
#   "引数": {"report": "build_reportの形の表"},
#   "戻り値": {"html": "レポートの全体"}
# }
def _page(report: Mapping) -> str:
    evidence = report["evidence"]
    first, last = day_text(report["first_day"]), day_text(report["last_day"])
    notes = [
        "この画面と表の値は、全部が仮想の取引です。実際の取引の成績ではありません。",
        "基準を満たしても、注文や設定は変えません。利益は約束できません。",
        "判断の材料は、期間の指定に関係なく、判定の口座の最初の日から終了の日までです。"
        "状態がokの日だけを使い、取引のないokの日は0円にします。",
        "予測の結果はレポートの時に価格から計算します。足が後で直ると値が変わります。",
        "取引と月と年の合計は、期間内に決済した取引です。持ち越し中の建玉の評価は入りません。",
        "80%の範囲に入った割合: 未記録(予想の範囲を記録していないためです)。",
    ]
    closed = report["latest_closed_day"]
    if closed is None or report["last_day"] > closed:
        notes.append("終了の日は、締めた取引日より後を含みます。その日は日の記録なしです。")
    parts = [
        f"<h1>{_LABEL}取引の分析</h1>",
        f"<p>取引日 {first} から {last}({_LABEL})</p>",
        "<ul>" + "".join(f"<li>{escape(note)}</li>" for note in notes) + "</ul>",
        _period_html(evidence["main"]),
    ]
    if evidence["current"] is None:
        parts.append(
            f"<h2>{_LABEL}の判断の材料: 今の組み合わせの期間</h2>"
            "<p>終了の日に使う、採用された組み合わせがありません。</p>"
        )
    else:
        parts.append(_period_html(evidence["current"]))
    parts += [
        f"<h2>組み合わせの試行の確かめる期間の成績({_LABEL}の過去データの模擬)</h2>",
        _table(
            "確かめる期間の成績",
            (
                _plain("試行", "id"),
                _plain("記録した日時(UTC)", "logged_at"),
                _plain("状態", "status"),
                _plain("採用", "adopted"),
                _plain("今の組み合わせ", "current"),
                _plain("日数", "days"),
                _percent("勝ちの日の割合", "win_day_ratio"),
                _plain("1日の平均(円)", "mean_yen"),
                _plain("区間の下限(円)", "interval_low"),
                _plain("区間の上限(円)", "interval_high"),
                _plain("最悪の日(円)", "worst_yen"),
                _plain("理由", "note"),
            ),
            evidence["trials"],
        ),
        f"<h2>{_LABEL}の予測の結果</h2>",
        "<p>正解率とブライアスコアは、向きがあり、変化がスプレッドより大きい予測で数えます。"
        "未確定(足がない)と変化なしは別の列です。値幅の誤差と達成率は、期待値が0の予測を除きます。"
        "件数は版ごとの予測の数です。遅れ(late)でも向きの値がある予測は含みます。"
        "80%の範囲に入った割合は未記録です。</p>",
    ]
    metrics = (
        _plain("予測", "predictions"),
        _plain("向きの値なし", "no_signal"),
        _plain("未確定", "unresolved"),
        _plain("変化なし", "flat"),
        _plain("方向なし", "neutral"),
        _plain("正解率の件数", "scored"),
        _plain("正解", "correct"),
        _percent("正解率", "accuracy"),
        _percent("自信の平均", "mean_confidence"),
        _plain("ブライアの件数", "brier_count"),
        _plain("ブライアスコア", "brier"),
        _plain("値幅の件数", "range_count"),
        _plain("値幅の平均誤差(%)", "mean_abs_error_pct"),
        _plain("達成率の中央値(倍)", "achievement_median"),
    )
    accuracy_tables = (
        ("all", "全体", ()),
        (
            "symbol_horizon",
            "銘柄と時間幅(版ごと)",
            (
                _plain("取得元", "source"),
                _plain("銘柄", "symbol"),
                _plain("時間幅(分)", "horizon_min"),
                _plain("版", "version"),
                _plain("値幅の平均誤差(価格)", "mean_abs_error"),
            ),
        ),
        ("day", "取引日", (_plain("取引日", "trading_day"),)),
        ("hour", "日本時間の時", (_plain("時", "jst_hour"),)),
        ("confidence", "自信の帯", (_plain("自信の帯", "confidence_band"),)),
    )
    for split, name, keys in accuracy_tables:
        rows = [row for row in report["accuracy"] if row["split"] == split]
        parts.append(_table(f"予測の結果: {name}", (*keys, *metrics), rows))
    parts.append(
        f"<h2>{_LABEL}の取引の損益</h2>"
        "<p>損益の正解率は、実際の損益の合計を、予想の利益の合計で割った値です。"
        "予想の利益は (|ev| − cost) × 数量 × 円の値です。"
        "予想の利益が負の取引も、分母にそのまま足します。"
        "予測か円の値がない取引は計算に入れず、分母の合計が0以下の場合は表示しません。</p>"
    )
    money = (
        _plain("口座", "account"),
        _plain("期間", "period"),
        _plain("市場", "market"),
        _plain("気配の足", "quote_tail"),
        _plain("件数", "count"),
        _percent("勝率", "win_rate"),
        (
            "利益合計÷損失合計",
            lambda row: row["profit_factor_note"] or _text(row["profit_factor"]),
        ),
        _plain("損益の合計(円)", "total_yen"),
        _plain("1回の平均(円)", "mean_yen"),
        _plain("予想がある件数", "expected_count"),
        _percent("損益の正解率", "hit_ratio"),
        _plain("最大の下落(円)", "max_drawdown_yen"),
        _plain("決済があった日", "traded_days"),
        _plain("平均の区間の下限(円)", "mean_interval_low"),
        _plain("平均の区間の上限(円)", "mean_interval_high"),
    )
    trade_tables = (
        ("account", "口座の全体"),
        ("market", "市場ごと"),
        ("quote_tail", "気配の足を含むかどうか"),
        ("month", "月の合計"),
        ("year", "年の合計"),
    )
    for split, name in trade_tables:
        rows = [row for row in report["trades"] if row["split"] == split]
        parts.append(_table(f"取引の損益: {name}", money, rows))
    parts += [
        "<p>銘柄と取引日ごとの値は symbol_daily.csv です。"
        "持ち越し中の建玉の評価は入らないため、日の損益と違う日があります。</p>",
        _table(
            "取引の損益: 銘柄ごとの合計",
            (
                _plain("口座", "account"),
                _plain("取得元", "source"),
                _plain("銘柄", "symbol"),
                _plain("市場", "market"),
                _plain("決済があった日", "traded_days"),
                _plain("件数", "count"),
                _plain("利益の件数", "wins"),
                _plain("気配の足を含む件数", "quote_tail_count"),
                _plain("利益合計(円)", "gross_profit_yen"),
                _plain("損失合計(円)", "gross_loss_yen"),
                _plain("損益の合計(円)", "total_yen"),
            ),
            _symbol_totals(report["symbol_days"]),
        ),
    ]
    return (
        '<!doctype html>\n<html lang="ja">\n<head>\n<meta charset="utf-8">\n'
        f"<title>{_LABEL}取引の分析 {last}</title>\n"
        "<style>body{font-family:sans-serif;margin:16px}.table{overflow-x:auto}"
        "table{border-collapse:collapse;margin-bottom:16px}"
        "th,td{border:1px solid #999;padding:4px 8px;text-align:right}"
        "caption{text-align:left;font-weight:bold}</style>\n</head>\n<body>\n"
        + "\n".join(parts)
        + "\n</body>\n</html>\n"
    )
