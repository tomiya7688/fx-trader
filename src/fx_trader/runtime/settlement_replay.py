# {
#   "責務": {
#     "runtime.settlement_replay": "過去の分足の始値から作った気配を、決済日の脚へ流して再生する"
#   },
#   "補足": [
#     "仮想口座と、呼び出し側が渡す一時の記録置き場だけを使います。本体の記録には書きません",
#     "秒の気配は過去の期間に無いため、分足の始値を使います。始値の複製を遅れの後にも置きます",
#     "未来を使わないため、高値と安値は分が終わる時刻にだけ流します(逆指値の感度の版だけ)"
#   ]
# }
import datetime as dt
import logging
import sqlite3
from collections.abc import Iterable, Sequence
from contextlib import closing
from dataclasses import dataclass, replace
from decimal import Decimal
from pathlib import Path

from fx_trader.flows import calendar, forward
from fx_trader.models import MINUTE_MS, Quote
from fx_trader.modes.config import ModesConfig
from fx_trader.predict.backtest import Costs
from fx_trader.runtime.settlement_sell import SettlementLeg, SettlementSettings
from fx_trader.storage import Store

_SOURCE = "gmo_fx"
# 配分器の固定値の history_before。これ以後の足は後の判定に取っておくので読まない
LAST_DAY = dt.date(2026, 8, 28)
# 判断の時刻の後、脚を進める秒。返しの時刻にも同じ秒だけ進める
_TICK_S = range(0, 6)
# 逆指値を事実上効かせない日の予算(建玉の総額の何倍か)
_NO_STOP = 1.0
_SKIP = "決済日の脚は建てません"
_REJECT = "決済日の脚の注文を送れません"

# 分足の始値・高値・安値・終値
Ohlc = tuple[float, float, float, float]
# (組, 分の開始ミリ秒) → (買値の足, 売値の足)
Bars = dict[tuple[str, int], tuple[Ohlc, Ohlc]]


# {
#   "責務": {"Variant": "再生の条件の1組を保持する"},
#   "フィールド": {
#     "name": "名前", "slippage_spreads": "片道の滑り(価格差の倍率)", "latency_ms": "約定の遅れ",
#     "stop": "偽なら逆指値が効かない幅にする", "holidays": "真ならFXの休日を除く",
#     "lot": "数量の単位", "fill_minutes": "約定の値を何分後の始値に置き換えるか",
#     "stop_extremes": "真なら分の終わりに高値の気配を流して逆指値を判定する"
#   }
# }
@dataclass(frozen=True)
class Variant:
    name: str
    slippage_spreads: float
    latency_ms: int
    stop: bool
    holidays: bool
    lot: int
    fill_minutes: int = 0
    stop_extremes: bool = False


# {
#   "責務": {"DayResult": "決済日1日の結果を保持する"},
#   "フィールド": {
#     "day": "現地の日付", "status": "entered、partial、skippedのどれか",
#     "reason": "建てていない組がある時の理由", "pairs": "建てた組の数",
#     "pnl": "その日に決済した損益(円、費用後)", "notional": "建て値の総額(円)",
#     "stops": "逆指値で返した数", "left_open": "その日の終わりに残った建玉の数",
#     "trades": "組ごとの(数量, 建て値, 返し値, 理由)"
#   }
# }
@dataclass(frozen=True)
class DayResult:
    day: dt.date
    status: str
    reason: str
    pairs: int
    pnl: float
    notional: float
    stops: int
    left_open: int
    trades: dict[str, tuple[float, float, float, str]]


# {
#   "責務": {"anchor_ms": "決済日の仲値の時刻をミリ秒にする"},
#   "処理": ["固定の決まりの時間帯の時刻を合わせる"],
#   "引数": {"settings": "脚の固定値", "day": "現地の日付"},
#   "戻り値": {"ms": "UTCのエポックミリ秒"}
# }
def anchor_ms(settings: SettlementSettings, day: dt.date) -> int:
    return int(calendar.local_ms([day], settings.spec.anchor, settings.spec.tz)[0])


# {
#   "責務": {"replay_days": "期間の中の、固定の暦の決済日を返す"},
#   "処理": [
#     "終わりの日が取っておく期間に入る時は止める",
#     "登録日を開始日の前日に置き換えて、固定の暦の対象の日を作る(再生のための変更)"
#   ],
#   "引数": {"settings": "脚の固定値", "start": "開始日(含む)", "until": "終了日(含む)"},
#   "戻り値": {"days": "対象の日の列"},
#   "エラー": {"ValueError": "終了日が2026-08-28より後"}
# }
def replay_days(settings: SettlementSettings, start: dt.date, until: dt.date) -> list[dt.date]:
    if until > LAST_DAY:
        raise ValueError(f"再生の終了日は{LAST_DAY}までです: {until}")
    spec = replace(settings.spec, registered=start - dt.timedelta(days=1))
    return forward.target_days(spec, until)


# {
#   "責務": {"load_day_bars": "対象の日の仲値から返しまでの1分足を、読み取り専用で読む"},
#   "処理": [
#     "日ごと組ごとに、仲値の分から返しの少し後までの買値と売値の足を引く",
#     "両方の側がそろう分だけを残す"
#   ],
#   "引数": {
#     "db": "価格の保存先", "settings": "脚の固定値", "days": "対象の日",
#     "extra_minutes": "返しの後に余分に読む分"
#   },
#   "戻り値": {"bars": "日→その日の足"},
#   "エラー": {"ValueError": "終了日が2026-08-28より後", "sqlite3.Error": "読めない"}
# }
def load_day_bars(
    db: Path, settings: SettlementSettings, days: Sequence[dt.date], extra_minutes: int = 2
) -> dict[dt.date, Bars]:
    if any(day > LAST_DAY for day in days):
        raise ValueError(f"再生の終了日は{LAST_DAY}までです")
    found: dict[dt.date, Bars] = {}
    with closing(
        sqlite3.connect(f"file:{Path(db).resolve().as_posix()}?mode=ro", uri=True)
    ) as link:
        for day in days:
            start = anchor_ms(settings, day)
            end = start + (settings.exit_s + 60 * extra_minutes) * 1000
            sides: dict[tuple[str, int], dict[str, Ohlc]] = {}
            for pair in settings.pairs:
                rows = link.execute(
                    "SELECT start_ms, price_type, CAST(open AS REAL), CAST(high AS REAL), "
                    "CAST(low AS REAL), CAST(close AS REAL) FROM bars WHERE source=? AND symbol=? "
                    "AND timeframe='1m' AND price_type IN ('bid','ask') "
                    "AND start_ms>=? AND start_ms<?",
                    (_SOURCE, pair, start, end),
                )
                for ts, side, *ohlc in rows:
                    sides.setdefault((pair, ts), {})[side] = tuple(ohlc)
            found[day] = {
                key: (both["bid"], both["ask"]) for key, both in sides.items() if len(both) == 2
            }
    return found


# {
#   "責務": {"_quote": "価格の組から気配を作る"},
#   "処理": ["小数の文字列を経て値を作る"],
#   "引数": {"pair": "組", "ts": "時刻", "bid": "買値", "ask": "売値"},
#   "戻り値": {"quote": "気配"}
# }
def _quote(pair: str, ts: int, bid: float, ask: float) -> Quote:
    return Quote(_SOURCE, pair, ts, Decimal(str(bid)), Decimal(str(ask)))


# {
#   "責務": {"day_quotes": "1日の足から、脚へ流す気配を作る"},
#   "処理": [
#     "仲値から返しの分まで、分の開始時刻に始値の気配を置く",
#     "仲値と返しの分は、遅れの後にも始値(感度の版では後の分の始値)の気配を置く",
#     "感度の版では、分の終わりの時刻に高値の気配を置く"
#   ],
#   "引数": {
#     "bars": "1日の足", "settings": "脚の固定値", "day": "日付", "variant": "再生の条件"
#   },
#   "戻り値": {"quotes": "時刻と組の順の気配"}
# }
def day_quotes(
    bars: Bars, settings: SettlementSettings, day: dt.date, variant: Variant
) -> list[Quote]:
    start = anchor_ms(settings, day)
    leave = start + settings.exit_s * 1000
    hold = max(variant.latency_ms, 1)
    quotes = []
    for (pair, ts), (bid, ask) in bars.items():
        if not start <= ts <= leave:
            continue
        quotes.append(_quote(pair, ts, bid[0], ask[0]))
        if variant.stop_extremes and ts < leave and bid[1] <= ask[1]:
            quotes.append(_quote(pair, ts + MINUTE_MS - 1, bid[1], ask[1]))
    for base in (start, leave):
        for pair in settings.pairs:
            now = bars.get((pair, base))
            later = bars.get((pair, base + variant.fill_minutes * MINUTE_MS))
            if now is not None and later is not None:
                quotes.append(_quote(pair, base + hold, later[0][0], later[1][0]))
    return sorted(quotes, key=lambda q: (q.ts_ms, q.symbol))


# {
#   "責務": {"_Feed": "再生中の日の気配を、脚の読み取り口として返す"},
#   "フィールド": {"rows": "組ごとの気配"}
# }
class _Feed:
    def __init__(self) -> None:
        self.rows: dict[str, list[Quote]] = {}

    # {
    #   "責務": {"fetch": "指定の半開の範囲の気配を返す"},
    #   "処理": ["組の気配を時刻の範囲で絞る"],
    #   "引数": {"source": "取得元", "symbol": "組", "start": "開始", "end": "終了(含まない)"},
    #   "戻り値": {"quotes": "時刻順の気配"}
    # }
    def fetch(self, source: str, symbol: str, start: int, end: int) -> list[Quote]:
        return [q for q in self.rows.get(symbol, []) if start <= q.ts_ms < end]


# {
#   "責務": {"_Reasons": "脚の警告から、建てなかった理由と送れなかった理由を集める"},
#   "フィールド": {"found": "理由の一覧"}
# }
class _Reasons(logging.Handler):
    def __init__(self) -> None:
        super().__init__(logging.WARNING)
        self.found: list[str] = []

    # {
    #   "責務": {"emit": "理由の文だけを控える"},
    #   "処理": ["建てない理由と、注文を送れない理由と、窓口の警告を分けて控える"],
    #   "引数": {"record": "ログの記録"},
    #   "戻り値": []
    # }
    def emit(self, record: logging.LogRecord) -> None:
        text = str(record.msg)
        if text.startswith(_SKIP):
            self.found.append(str(record.args[1]))
        elif text.startswith(_REJECT):
            self.found.append(f"注文を送れません: {record.args[0]}: {record.args[1]}")
        else:
            self.found.append(record.getMessage())


# {
#   "責務": {"_tuned": "再生の条件に合わせて固定値を置き換える"},
#   "処理": [
#     "遅れ、数量の単位、登録日を置き換える",
#     "逆指値なしの版は、日の予算を建玉の総額と同じにする"
#   ],
#   "引数": {"settings": "脚の固定値", "variant": "再生の条件", "start": "開始日"},
#   "戻り値": {"settings": "置き換えた固定値"}
# }
def _tuned(settings: SettlementSettings, variant: Variant, start: dt.date) -> SettlementSettings:
    budget = settings.day_budget_jpy
    if not variant.stop:
        budget = _NO_STOP * settings.cap * settings.capital_jpy
    spec = replace(settings.spec, registered=start - dt.timedelta(days=1))
    return replace(
        settings, spec=spec, latency_ms=variant.latency_ms, lot=variant.lot, day_budget_jpy=budget
    )


# {
#   "責務": {"run_replay": "決済日を順に脚へ流し、日ごとの結果を返す"},
#   "処理": [
#     "continuousが真なら1つの脚と記録で通し、偽なら日ごとに新しい脚と記録を作る",
#     "日ごとに気配を作り、気配の時刻と仲値・返しの直後の秒で脚を進める",
#     "決済した取引、残った建玉、建てない理由を日ごとにまとめる"
#   ],
#   "引数": {
#     "settings": "脚の固定値", "variant": "再生の条件", "bars": "日→足", "days": "対象の日",
#     "work": "一時の記録を置くフォルダ", "modes": "運用モードの設定", "fee_rate": "片道の手数料",
#     "fx_holidays": "FXの休日(MM-DD)", "continuous": "通しで回すか"
#   },
#   "戻り値": {"results": "日ごとの結果"},
#   "副作用": ["workに一時の記録のファイルを作ります"]
# }
def run_replay(
    settings: SettlementSettings,
    variant: Variant,
    bars: dict[dt.date, Bars],
    days: Sequence[dt.date],
    work: Path,
    modes: ModesConfig,
    fee_rate: float,
    fx_holidays: Sequence[str],
    continuous: bool,
) -> list[DayResult]:
    if not days:
        return []
    tuned = _tuned(settings, variant, days[0])
    holidays = tuple(fx_holidays) if variant.holidays else ()
    costs = Costs(fee_rate, variant.slippage_spreads)
    logger = logging.getLogger("fx_trader")
    reasons = _Reasons()
    before = logger.propagate
    logger.addHandler(reasons)
    logger.propagate = False
    feed = _Feed()
    results: list[DayResult] = []
    groups: Iterable[Sequence[dt.date]] = [days] if continuous else [[day] for day in days]
    try:
        for number, group in enumerate(groups):
            path = Path(work) / f"{variant.name}-{int(continuous)}-{number}.sqlite3"
            if path.exists():
                raise ValueError(f"一時の記録が残っています: {path.name}")
            with Store(path) as ledger:
                leg = SettlementLeg(ledger, tuned, feed.fetch, modes, costs, holidays)
                for day in group:
                    results.append(_run_day(leg, feed, reasons, variant, bars.get(day, {}), day))
    finally:
        logger.removeHandler(reasons)
        logger.propagate = before
    return results


# {
#   "責務": {"_run_day": "1日分の気配で脚を進めて、結果をまとめる"},
#   "処理": [
#     "気配の時刻と、仲値と返しの直後の秒の順に tick する",
#     "新しい決済の取引を足し、建てていない組があれば理由を付ける"
#   ],
#   "引数": {
#     "leg": "脚", "feed": "気配の読み取り口", "reasons": "理由の控え", "variant": "再生の条件",
#     "bars": "1日の足", "day": "日付"
#   },
#   "戻り値": {"result": "日の結果"}
# }
def _run_day(
    leg: SettlementLeg,
    feed: _Feed,
    reasons: _Reasons,
    variant: Variant,
    bars: Bars,
    day: dt.date,
) -> DayResult:
    settings = leg.settings
    quotes = day_quotes(bars, settings, day, variant)
    feed.rows = {pair: [q for q in quotes if q.symbol == pair] for pair in settings.pairs}
    start = anchor_ms(settings, day)
    leave = start + settings.exit_s * 1000
    ticks = {q.ts_ms for q in quotes}
    ticks.update(base + s * 1000 for base in (start, leave) for s in _TICK_S)
    done = len(leg.account.closed_trades())
    reasons.found = []
    for ts in sorted(ticks):
        leg.tick(ts)
    closed = leg.account.closed_trades()[done:]
    trades = {t.symbol: (t.units, t.entry_price, t.exit_price, t.reason) for t in closed}
    left = len(leg.account.list_positions())
    pairs = len(trades)
    reason = ""
    if pairs < len(settings.pairs):
        if day.strftime("%m-%d") in leg.holidays:
            reason = "FXの休日"
        elif reasons.found:
            reason = reasons.found[0]
        elif left:
            reason = "返せずに建玉が残りました"
        else:
            reason = "約定しませんでした"
    status = "entered" if pairs == len(settings.pairs) else ("partial" if pairs else "skipped")
    return DayResult(
        day=day,
        status=status,
        reason=reason,
        pairs=pairs,
        pnl=float(sum(t.pnl for t in closed)),
        notional=float(sum(t.units * t.entry_price for t in closed)),
        stops=sum(t.reason not in ("horizon", "unprotected") for t in closed),
        left_open=left,
        trades=trades,
    )


# {
#   "責務": {"summarize": "日ごとの結果から、回数、理由の内訳、円の成績を出す"},
#   "処理": [
#     "建てた日だけの平均と、決済日全部の平均を分けて出す",
#     "元手から積んだ残高の、山からの下げの最大を円と割合で出す"
#   ],
#   "引数": {"results": "日ごとの結果", "capital": "元手(円)"},
#   "戻り値": {"summary": "集計の辞書"}
# }
def summarize(results: Sequence[DayResult], capital: float) -> dict:
    entered = [r for r in results if r.pairs]
    reasons: dict[str, int] = {}
    for r in results:
        if r.status != "entered":
            reasons[r.reason] = reasons.get(r.reason, 0) + 1
    equity = peak = capital
    drawdown = ratio = 0.0
    for r in results:
        equity += r.pnl
        peak = max(peak, equity)
        drawdown = max(drawdown, peak - equity)
        ratio = max(ratio, (peak - equity) / peak)
    total = float(sum(r.pnl for r in results))
    worst = min(entered, key=lambda r: r.pnl, default=None)
    return {
        "settlement_days": len(results),
        "entered_days": len(entered),
        "partial_days": sum(r.status == "partial" for r in results),
        "trades": sum(r.pairs for r in results),
        "stops": sum(r.stops for r in results),
        "left_open": sum(r.left_open for r in results),
        "skip_reasons": reasons,
        "total_jpy": total,
        "mean_per_entered_day_jpy": total / len(entered) if entered else 0.0,
        "mean_per_settlement_day_jpy": total / len(results) if results else 0.0,
        "win_days": sum(r.pnl > 0 for r in entered),
        "worst_day": None if worst is None else worst.day.isoformat(),
        "worst_day_jpy": 0.0 if worst is None else worst.pnl,
        "max_drawdown_jpy": drawdown,
        "max_drawdown_ratio": ratio,
    }
