# {
#   "責務": {"runtime.entry": "予測から、建てるかどうかと注文の依頼を決める(注文は送らない)"},
#   "補足": [
#     "判定は trading.risk の関数を順に使います: decide_entry、allocate、size_order",
#     "建てる向きは、版の建てる判定の方式が決めた向き(entry)です。予測の方向と食い違えば建てません",
#     "配分の順位は、銘柄の信頼度が未実装のため、予測の方向の自信で決めます(最小の解釈)",
#     "レバレッジは1倍だけです。段階の決め方が未実装のためです",
#     "価格の通貨を円に直せない銘柄と、現物の売りは建てません",
#     "同じ銘柄の候補が同じ時刻に複数あれば、自信の高い1つだけ建てます",
#     "外部の戦略の候補は、自信と期待値の検査を省きます(他の条件は同じ)。",
#     "口座ごとのリスクの設定は、呼ぶ側が config に入れて渡します"
#   ]
# }
import logging
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from fx_trader.ledger import records as led
from fx_trader.models import Quote
from fx_trader.modes.emergency import stale_quote
from fx_trader.predict.backtest import Costs
from fx_trader.predict.models import Prediction
from fx_trader.predict.portfolio import _market_class, group_name, lot_for
from fx_trader.predict.registry import STALE_MS
from fx_trader.runtime.types import Providers, RuntimeConfig, Target
from fx_trader.trading.records import Balance, OrderRequest, Position
from fx_trader.trading.risk import (
    AllocationCandidate,
    EntryInput,
    SizeInput,
    allocate,
    daily_loss_reached,
    decide_entry,
    risk_base,
    size_order,
    stop_price,
    stop_width,
    usable_margin,
)

_logger = logging.getLogger("fx_trader")
# 建てるレバレッジ。段階の決め方が実装されるまで1倍だけ
_LEVERAGE = 1.0


# {
#   "責務": {"Candidate": "建てるか判定する予測1件を保持する"},
#   "フィールド": {
#     "target": "対象", "prediction": "版が作った予測", "made": "記録した予測",
#     "quote": "予測を処理した時の気配",
#     "external": "外部の戦略の向きか。Trueなら自信と期待値の検査を省く"
#   }
# }
@dataclass(frozen=True)
class Candidate:
    target: Target
    prediction: Prediction
    made: led.Prediction
    quote: Quote
    external: bool = False


# {
#   "責務": {"PendingEntry": "まだ約定していない建ての注文1件の、証拠金と損失の見込みを保持する"},
#   "フィールド": {
#     "symbol": "銘柄", "margin": "割り当てた証拠金(円)", "loss": "損切りの時の損失の見込み(円)"
#   }
# }
@dataclass(frozen=True)
class PendingEntry:
    symbol: str
    margin: float
    loss: float


# {
#   "責務": {"EntryContext": "判定の時点の口座の状態を保持する"},
#   "フィールド": {
#     "ts_ms": "判断の時刻", "balance": "仮想口座の残高", "realized_today": "当日の確定損益(円)",
#     "positions": "建玉の一覧", "stop_of": "建玉の番号ごとの損切りの価格",
#     "open_symbols": "建玉か、結果が確定していない建ての注文のある銘柄",
#     "others": "(銘柄, 時間幅)ごとの、同じ銘柄の他の時間幅の向きの一覧",
#     "stopped": "新規の注文を止める状態か(緊急停止、評価の停止、停止の途中)",
#     "pending": "約定を待つ建ての注文の証拠金と損失の見込み。残高にはまだ入っていない",
#     "pending_unknown": "約定を待つ建ての注文のうち、証拠金が分からないものがあるか"
#   }
# }
@dataclass(frozen=True)
class EntryContext:
    ts_ms: int
    balance: Balance
    realized_today: float
    positions: tuple[Position, ...]
    stop_of: Mapping[str, float]
    open_symbols: frozenset[str]
    others: Mapping[tuple[str, int], tuple[int, ...]]
    stopped: bool
    pending: tuple[PendingEntry, ...] = ()
    pending_unknown: bool = False


# {
#   "責務": {"Plan": "予測1件の判定の結果を保持する"},
#   "フィールド": {
#     "candidate": "予測", "reason": "okなら注文する。他は建てない理由",
#     "request": "注文の依頼。建てない場合はNone", "stop_price": "約定の後に置く逆指値の価格",
#     "expected_pnl": "建てた時に予想する利益(円)",
#     "loss": "損切りになった時の損失の見込み(円。同時の損失の合計に足す)",
#     "margin": "割り当てた証拠金(円。注文の間の使える額と銘柄・グループの上限に足す)"
#   }
# }
@dataclass(frozen=True)
class Plan:
    candidate: Candidate
    reason: str
    request: OrderRequest | None = None
    stop_price: float | None = None
    expected_pnl: float = 0.0
    loss: float = 0.0
    margin: float = 0.0


# {
#   "責務": {"_safe": "部品の呼び出しが失敗したらログに残して、分からない値(None)にする"},
#   "引数": {"name": "部品の名前", "call": "引数のない呼び出し"},
#   "戻り値": {"value": "部品の値。失敗したらNone"}
# }
def _safe(name: str, call):
    try:
        return call()
    except Exception:
        _logger.exception("部品を使えません: %s", name)
        return None


# {
#   "責務": {"prediction_stale": "予想の時刻が判断の時刻に対して古すぎて、建ててはいけないかを返す"},
#   "処理": ["判断の時刻から予想の時刻を引いた差が、予測の鮮度の許容(2分)を超えたら真にする"],
#   "引数": {"prediction_ts_ms": "予想の時刻", "now_ms": "判断の時刻"},
#   "戻り値": {"stale": "古ければTrue。予想の時刻が未来ならFalse"},
#   "補足": [
#     "許容は predict/registry の STALE_MS(2分)。予想の時刻は足の境界に揃えた値なので、step を足さず、再起動後の前の境界の予想も建てない",
#     "緊急停止にはしない。建てる候補を1件ずつ止めるだけ"
#   ]
# }
def prediction_stale(prediction_ts_ms: int, now_ms: int) -> bool:
    return now_ms - prediction_ts_ms > STALE_MS


# {
#   "責務": {"_check": "1件の候補が、建てる条件を満たすかを調べる"},
#   "処理": [
#     "向きの一致、気配と予想の鮮度、円の値、予想値幅と費用、スプレッド、時間帯、停止、重複、時間幅を調べる",
#     "現物の売りと、損切りの幅と価格を作れない場合を除く"
#   ],
#   "引数": {
#     "item": "候補", "context": "口座の状態", "config": "設定", "providers": "部品",
#     "costs": "費用の条件"
#   },
#   "戻り値": {"found": "(理由, 損切りの幅, 円の値)。建てない場合の幅と円の値はNone"}
# }
def _check(
    item: Candidate,
    context: EntryContext,
    config: RuntimeConfig,
    providers: Providers,
    costs: Costs,
) -> tuple[str, float | None, float | None]:
    prediction, target, quote = item.prediction, item.target, item.quote
    if prediction.entry == 0 or prediction.entry != prediction.direction:
        return "direction", None, None
    # 気配が古い合図では建てない(緊急停止の60秒とは別の、短い基準)
    if stale_quote(config.modes, quote.ts_ms, context.ts_ms):
        return "stale_quote", None, None
    # 予想の時刻が判断時刻から2分を超えて古い合図では建てない(外部の戦略は合成の時刻なので除く)
    if not item.external and prediction_stale(prediction.ts_ms, context.ts_ms):
        return "stale_prediction", None, None
    rate = _safe("rate", lambda: providers.rate(target.symbol, context.ts_ms))
    if rate is None or not rate > 0:
        return "no_rate", None, None
    mid = (float(quote.bid) + float(quote.ask)) / 2
    decision = decide_entry(
        EntryInput(
            symbol=target.symbol,
            venue=target.source,
            ts_ms=context.ts_ms,
            direction=prediction.entry,
            confidence=prediction.confidence,
            expected_move=prediction.expected,
            price=mid,
            spread=float(quote.ask - quote.bid),
            costs=costs,
            spread_limit=_safe(
                "spread_limit", lambda: providers.spread_limit(target, context.ts_ms)
            ),
            open_symbols=context.open_symbols,
            other_directions=context.others.get((target.symbol, target.horizon_min), ()),
            stopped=context.stopped,
            check_edge=not item.external,
        ),
        config.risk,
    )
    if not decision.allowed:
        return decision.reason, None, None
    if _market_class(target.source, target.symbol) == "crypto_spot" and prediction.entry < 0:
        return "spot_sell", None, None
    atr = _safe("atr", lambda: providers.atr(target, context.ts_ms))
    width = None if atr is None else stop_width(atr, config.risk)
    if width is None:
        return "no_atr", None, None
    return "ok", width, rate


# {
#   "責務": {"_rank_key": "候補の並びの鍵を返す(期待値÷費用の大きい順、次に自信の大きい順)"},
#   "処理": [
#     "予測の期待値(方向と大きさ、なければ変化の直接予測、なければ予想の変化の大きさ)を、費用で割る",
#     "期待値が有限の候補を先にする。費用がなければ、期待値の大きさの順"
#   ],
#   "引数": {"item": "候補"},
#   "戻り値": {"key": "(期待値が分からないか、-期待値÷費用)を並べ替えに使う2つの値。小さいほど先"}
# }
def _rank_key(item: Candidate) -> tuple[float, float]:
    prediction = item.prediction
    expected = next(
        (
            abs(value)
            for value in (prediction.ev_direction_size, prediction.ev_change, prediction.expected)
            if math.isfinite(value)
        ),
        None,
    )
    if expected is None:
        # 期待値が分からない候補は、期待値が分かる候補の後ろ(大きい値)で、自信の順
        return (math.inf, -prediction.confidence)
    cost = prediction.cost
    ratio = expected / cost if math.isfinite(cost) and cost > 0 else expected
    return (-ratio, -prediction.confidence)


# {
#   "責務": {"_trust": "配分の順位に使う信頼度を返す(期待値÷費用。分からない候補は自信で、ずっと低い値)"},
#   "引数": {"item": "候補"},
#   "戻り値": {"trust": "大きいほど順位が高い有限の値"}
# }
def _trust(item: Candidate) -> float:
    ratio, confidence = _rank_key(item)
    return item.prediction.confidence - 1e6 if math.isinf(ratio) else -ratio


# {
#   "責務": {"plan_entries": "同じ時刻の予測を、建てるかどうかと注文の依頼にする"},
#   "処理": [
#     "候補ごとに条件を調べる",
#     "通った候補を期待値÷費用の高い順に並べ(期待値が分からなければ自信の順)、同じ銘柄は1つだけにする",
#     "使える証拠金を配分し、数量を決めて、注文の依頼と逆指値の価格を作る",
#     "同時の損失の見込みは、今の建玉と、約定を待つ注文と、この時刻に作った注文の合計で数える",
#     "約定を待つ注文の証拠金は、使える額と銘柄・グループの上限から引く"
#   ],
#   "引数": {
#     "candidates": "予測", "context": "口座の状態", "config": "設定", "providers": "部品"
#   },
#   "戻り値": {"plans": "候補と同じ順の結果。注文する場合はreasonがokで依頼を持つ"}
# }
def plan_entries(
    candidates: Sequence[Candidate],
    context: EntryContext,
    config: RuntimeConfig,
    providers: Providers,
) -> list[Plan]:
    risk, predict = config.risk, config.predict
    results: dict[int, Plan] = {}
    passed: list[tuple[int, Candidate, float, float]] = []
    for number, item in enumerate(candidates):
        costs = Costs(predict.fee_rates[item.target.source], predict.slippage_spreads)
        reason, width, rate = _check(item, context, config, providers, costs)
        if width is None or rate is None:
            results[number] = Plan(item, reason)
        else:
            passed.append((number, item, width, rate))
    # 当日の確定損失が日の損失の上限に達していたら、新規は建てない(含み損は渡されないので数えない)
    if passed and daily_loss_reached(risk, context.realized_today):
        for number, item, _, _ in passed:
            results[number] = Plan(item, "daily_loss")
        passed = []
    # 約定を待つ注文の証拠金が分からないと、使える額を見積もれないので新規は建てない(迷う時は建てない側)
    if passed and context.pending_unknown:
        for number, item, _, _ in passed:
            results[number] = Plan(item, "pending_unknown")
        passed = []
    # 設計どおり、期待値÷費用の高い順(期待値が分からない候補は、その後ろで自信の順)
    passed.sort(key=lambda row: (*_rank_key(row[1]), row[0]))
    taken: set[str] = set()
    chosen = []
    for number, item, width, rate in passed:
        if item.target.symbol in taken:
            results[number] = Plan(item, "open_position")
        else:
            taken.add(item.target.symbol)
            chosen.append((number, item, width, rate))
    # 約定を待つ注文の証拠金は残高にまだ入っていないので、使える額と残高の余力の両方から引く
    waiting = sum(pending.margin for pending in context.pending)
    usable = usable_margin(
        risk,
        context.realized_today,
        context.balance.margin_used + waiting,
        context.balance.available - waiting,
    )
    groups = predict.portfolio.money_groups

    def group_of(item: Candidate) -> str:
        return group_name(item.target.source, (item.target.symbol,), groups)

    used_symbol: dict[str, float] = {}
    used_group: dict[str, float] = {}
    open_risk = 0.0
    # 1回の起動の取得元は1つだけなので、建玉のグループも同じ取得元で決める
    source = candidates[0].target.source if candidates else ""
    for position in context.positions:
        used_symbol[position.symbol] = used_symbol.get(position.symbol, 0.0) + position.margin
        key = group_name(source, (position.symbol,), groups)
        used_group[key] = used_group.get(key, 0.0) + position.margin
        stop = context.stop_of.get(position.position_id)
        if stop is not None:
            open_risk += max(0.0, -position.side * (stop - position.entry_price) * position.units)
    # 約定を待つ注文は建玉と同じく、銘柄とグループの使用額と同時の損失の見込みに数える
    for pending in context.pending:
        key = group_name(source, (pending.symbol,), groups)
        used_symbol[pending.symbol] = used_symbol.get(pending.symbol, 0.0) + pending.margin
        used_group[key] = used_group.get(key, 0.0) + pending.margin
        open_risk += pending.loss
    allocations = {
        allocation.symbol: allocation
        for allocation in allocate(
            [AllocationCandidate(i.target.symbol, group_of(i), _trust(i)) for _, i, _, _ in chosen],
            risk,
            usable,
            used_symbol,
            used_group,
        )
    }
    base = risk_base(risk, context.balance.equity)
    for number, item, width, rate in chosen:
        results[number] = _size(
            item,
            width,
            rate,
            allocations[item.target.symbol].margin,
            base,
            open_risk,
            context,
            config,
        )
        open_risk += results[number].loss
    return [results[number] for number in range(len(candidates))]


# {
#   "責務": {"_size": "配分された証拠金から数量を決め、注文の依頼を作る"},
#   "処理": [
#     "建値の見込みを、買いは売値、売りは買値にする",
#     "損切りの価格と数量を求める。作れなければ理由を付けて建てない"
#   ],
#   "引数": {
#     "item": "候補", "width": "損切りの幅", "rate": "円の値", "margin": "割り当てた証拠金",
#     "base": "損失の割合を掛ける元の額", "open_risk": "今の損失の見込みの合計",
#     "context": "口座の状態",
#     "config": "設定"
#   },
#   "戻り値": {"plan": "結果"}
# }
def _size(
    item: Candidate,
    width: float,
    rate: float,
    margin: float,
    base: float,
    open_risk: float,
    context: EntryContext,
    config: RuntimeConfig,
) -> Plan:
    target, prediction, quote = item.target, item.prediction, item.quote
    side = prediction.entry
    entry_price = float(quote.ask if side > 0 else quote.bid)
    stop = stop_price(entry_price, side, width)
    if stop is None:
        return Plan(item, "no_stop")
    if not margin > 0:
        return Plan(item, "no_margin")
    costs = Costs(config.predict.fee_rates[target.source], config.predict.slippage_spreads)
    spread = float(quote.ask - quote.bid)
    cost = spread * (1 + 2 * costs.slippage_spreads) + 2 * costs.fee_rate * entry_price
    sizing = size_order(
        SizeInput(
            venue=target.source,
            symbol=target.symbol,
            price=entry_price,
            stop_width=width,
            cost=cost,
            rate=rate,
            margin=margin,
            leverage=_LEVERAGE,
            lot=lot_for(config.predict, target.source, target.symbol),
            risk_base=base,
            open_risk_used=open_risk,
            weight=prediction.weight,
        ),
        config.risk,
    )
    if not sizing.units > 0:
        return Plan(item, sizing.reason)
    request = OrderRequest(
        f"e-{target.symbol}-{target.horizon_min}-{prediction.ts_ms}",
        target.symbol,
        side,
        sizing.units,
        _LEVERAGE,
        context.ts_ms,
    )
    expected = side * prediction.expected * sizing.units * rate
    return Plan(
        item,
        "ok",
        request,
        stop,
        expected if math.isfinite(expected) else 0.0,
        sizing.expected_loss,
        margin,
    )
