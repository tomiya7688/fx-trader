# {
#   "責務": {"quality": "足の欠け、期間の不足、異常な値動きを調べる"}
# }
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from decimal import Decimal

from fx_trader.market_hours import Exchange, is_open, load_numpy
from fx_trader.models import MINUTE_MS, Bar

_DAY_MS = 86_400_000
# 最も古い足が期間の開始よりこれ以上遅ければ、期間不足とする
_LEAD_ALLOWANCE_MS = 7 * _DAY_MS


# {
#   "責務": {"QualityReport": "1系列の品質の判定結果を表す"},
#   "フィールド": {
#     "expected": "開場中の分の数", "present": "足がある開場中の分の数",
#     "missing_ratio": "欠けの割合", "gaps": "欠けの(開始, 終了)の一覧",
#     "jumps": "大きく動いた足の開始時刻", "eligible": "予測と取引の対象にできるか",
#     "reasons": "対象外の理由"
#   }
# }
@dataclass(frozen=True)
class QualityReport:
    expected: int
    present: int
    missing_ratio: float
    gaps: list[tuple[int, int]]
    jumps: list[int]
    eligible: bool
    reasons: list[str]


# {
#   "責務": {"_Gaps": "開場中の分を順に受け取り、欠けの区間をまとめる"},
#   "フィールド": {
#     "expected": "開場中の分の数", "present": "足がある分の数",
#     "gaps": "確定した区間", "_start": "続いている欠けの開始", "_end": "続いている欠けの終了"
#   }
# }
class _Gaps:
    # {
    #   "責務": {"__init__": "空の状態を作る"},
    #   "処理": ["数と区間を初期化する"],
    #   "引数": {},
    #   "戻り値": []
    # }
    def __init__(self) -> None:
        self.expected = 0
        self.present = 0
        self.gaps: list[tuple[int, int]] = []
        self._start: int | None = None
        self._end = 0

    # {
    #   "責務": {"missing": "開場中の欠けた1分を記録する"},
    #   "処理": ["数を足し、区間を伸ばす"],
    #   "引数": {"start_ms": "分の開始"},
    #   "戻り値": []
    # }
    def missing(self, start_ms: int) -> None:
        self.expected += 1
        if self._start is None:
            self._start = start_ms
        self._end = start_ms + MINUTE_MS

    # {
    #   "責務": {"found": "開場中の足がある1分を記録する"},
    #   "処理": ["数を足し、区間を閉じる"],
    #   "引数": {},
    #   "戻り値": []
    # }
    def found(self) -> None:
        self.expected += 1
        self.present += 1
        self.close()

    # {
    #   "責務": {"close": "続いている欠けの区間を確定する"},
    #   "処理": ["区間があれば一覧に追加する"],
    #   "引数": {},
    #   "戻り値": []
    # }
    def close(self) -> None:
        if self._start is not None:
            self.gaps.append((self._start, self._end))
            self._start = None


# {
#   "責務": {"assess": "直近の期間について、1系列の足の品質を判定する"},
#   "処理": [
#     "期間内の開場中の分を順に調べて欠けをまとめる",
#     "前の足からの大きな値動きを列挙する",
#     "期間の不足と欠けの割合から対象かを決める"
#   ],
#   "引数": {
#     "bars": "開始の昇順の足", "source": "取得元", "end_ms": "期間の終了",
#     "required_days": "必要な日数", "max_missing_ratio": "許容する欠けの割合",
#     "jump_ratio": "異常とみなす値動きの割合", "fx_holidays": "FXの休日",
#     "exchange": "株式の取得元(yahoo)の取引所。時間外と休場は欠けに数えない",
#     "measure_from_first": "Trueなら、期間内の最初の足より前を欠けに数えない",
#     "known_first_ms": "系列の最初の足の開始。barsが途中からの足だけの場合の、期間不足の判定に使う"
#   },
#   "戻り値": {"report": "判定結果"}
# }
def assess(
    bars: Iterable[Bar],
    *,
    source: str,
    end_ms: int,
    required_days: int,
    max_missing_ratio: float,
    jump_ratio: float,
    fx_holidays: Sequence[str],
    exchange: Exchange | None = None,
    measure_from_first: bool = False,
    known_first_ms: int | None = None,
) -> QualityReport:
    end = end_ms - end_ms % MINUTE_MS
    window_start = end - required_days * _DAY_MS
    limit = Decimal(str(jump_ratio))
    tracker = _Gaps()
    jumps: list[int] = []
    first_ms: int | None = known_first_ms
    previous: Decimal | None = None
    cursor = window_start
    started = False

    # {
    #   "責務": {"skip_to": "指定の時刻の手前まで、開場中の分を欠けにする"},
    #   "処理": ["1分ずつ進める"],
    #   "引数": {"target": "次の足の開始", "current": "調べ始める時刻"},
    #   "戻り値": []
    # }
    def skip_to(target: int, current: int) -> None:
        if exchange is not None:
            # 株式は、1分ずつ呼ばず、まとめて開いている分を調べる(numpyはここで初めて読む)
            np = load_numpy()
            minutes = np.arange(current, target, MINUTE_MS, dtype=np.int64)
            for minute in minutes[exchange.is_open(minutes)].tolist():
                tracker.missing(minute)
            return
        for minute in range(current, target, MINUTE_MS):
            if is_open(source, minute, fx_holidays):
                tracker.missing(minute)

    for bar in bars:
        if bar.start_ms >= end:
            break
        if first_ms is None:
            first_ms = bar.start_ms
        if bar.start_ms < window_start:
            continue
        if measure_from_first and not started:
            cursor = bar.start_ms
        started = True
        skip_to(bar.start_ms, cursor)
        if is_open(source, bar.start_ms, fx_holidays, exchange=exchange):
            tracker.found()
        if previous is not None and abs(bar.close - previous) > previous * limit:
            jumps.append(bar.start_ms)
        previous = bar.close
        cursor = bar.start_ms + MINUTE_MS
    skip_to(end, cursor)
    tracker.close()

    expected, present = tracker.expected, tracker.present
    ratio = (expected - present) / expected if expected else 1.0
    reasons = []
    if first_ms is None or first_ms > window_start + _LEAD_ALLOWANCE_MS:
        reasons.append(f"期間が足りません(必要{required_days}日)")
    if ratio > max_missing_ratio:
        reasons.append(f"欠けが{ratio:.2%}で上限を超えます")
    return QualityReport(expected, present, ratio, tracker.gaps, jumps, not reasons, reasons)
