# {
#   "責務": {"backtest": "予測の合図から、費用を引いた模擬の売買を行う。注文は送らない"},
#   "補足": [
#     "価格は中値の足なので、約定の価格は中値を不利な側へ半スプレッドとすべりの分だけ動かします",
#     "方向は買いが1、売りが-1です。dを掛けると、買いと売りを同じ式で扱えます"
#   ]
# }
from collections.abc import Iterable
from dataclasses import dataclass, replace

import numpy as np

from fx_trader.models import MINUTE_MS
from fx_trader.predict.series import Series
from fx_trader.predict.sessions import FX_CRYPTO_RULE, SessionRule

# 予測の時刻から、約定する足の開始までの時間(1分後の始値)
_DELAY_MS = MINUTE_MS
# 指値を通り抜けたとみなす差の、指値に対する割合。同じ価格を計算の誤差で約定させない。
# 値刻みより十分に小さい
_PASS_TOLERANCE = 1e-9


# {
#   "責務": {"EdgeWeight": "純期待値に応じた、建玉の重み付けの条件を保持する"},
#   "フィールド": {
#     "enabled": "重み付けを使うか。Falseなら重みは全部1",
#     "scale_costs": "純期待値がこの費用の倍数で重みが1になる",
#     "w_max": "重みの上限", "w_min": "これ未満の重みは0にする(建てない)"
#   }
# }
@dataclass(frozen=True)
class EdgeWeight:
    enabled: bool = False
    scale_costs: float = 2.0
    w_max: float = 1.0
    w_min: float = 0.1


# {
#   "責務": {"Costs": "模擬の売買の費用の条件を保持する"},
#   "フィールド": {
#     "fee_rate": "1回の約定の手数料の、約定の価格に対する割合",
#     "slippage_spreads": "片道のすべりの、約定する足のスプレッドに対する倍率",
#     "edge_margin": "建てる判定で、期待値の大きさが超えるべき費用の倍率。模擬の費用は変えない",
#     "edge_weight": "建玉の重み付けの条件。既定は使わない"
#   }
# }
@dataclass(frozen=True)
class Costs:
    fee_rate: float
    slippage_spreads: float
    edge_margin: float = 1.0
    edge_weight: EdgeWeight = EdgeWeight()


# {
#   "責務": {"Trade": "建ててから決済するまでの、模擬の取引1件を保持する"},
#   "フィールド": {
#     "entry_ms": "約定した足の開始のUTCエポックミリ秒",
#     "exit_ms": "決済した足の開始。系列の最後の終値か利益確定の指値で決済した場合は、足の終わり",
#     "direction": "買いが1、売りが-1", "entry_price": "費用を含む建値",
#     "exit_price": "費用を含む決済の価格", "pnl_rate": "手数料を引いた損益の、建値に対する割合",
#     "reason": "決済の理由。stop、gap、close_all、horizon、end、take_profitのどれか",
#     "weight": "建玉の重み。pnl_rateには掛け済み。重み付けなしは1"
#   }
# }
@dataclass(frozen=True)
class Trade:
    entry_ms: int
    exit_ms: int
    direction: int
    entry_price: float
    exit_price: float
    pnl_rate: float
    reason: str
    weight: float = 1.0


# {
#   "責務": {"simulate": "合図を時刻の順に調べて、建玉を1つだけ持つ模擬の売買をする"},
#   "処理": [
#     "合図を足の位置の順に並べる",
#     "方向0、直前の決済より前、損切りの幅がない合図を除く",
#     "予測の時刻の1分後に始まる足がない合図と、建てない時間帯の合図を除く",
#     "残った合図で建てて、決済まで追う"
#   ],
#   "引数": {
#     "series": "1つの評価区間の1分足。区間の外の足は入れない",
#     "signals": "(合図の足の位置, 方向)の一覧。順は自由。方向は1、-1、0",
#     "horizon_min": "建玉を持つ最長の分",
#     "stop": "系列の位置ごとの損切りの幅(価格差)。合図の位置の値を使う",
#     "costs": "費用の条件",
#     "rule": "取引日と全決済の規則。既定はFXと暗号資産",
#     "weight": "系列の位置ごとの建玉の重み。合図の位置の値を使う。Noneは全部1"
#   },
#   "戻り値": {"trades": "建てた順の取引の一覧"},
#   "エラー": {
#     "ValueError": "stopかweightの長さが系列と違う",
#     "IndexError": "合図の位置が系列の外"
#   },
#   "補足": [
#     "予測の時刻は、合図の足が終わった時刻です",
#     "予測の時刻が直前の決済の時刻と同じ合図は建てます",
#     "損切りの幅がnanか0以下の合図は建てません",
#     "重みが0以下かnanの合図は建てません。重みは損益の割合に掛けます(建玉の大きさに比例するため)"
#   ]
# }
def simulate(
    series: Series,
    signals: Iterable[tuple[int, int]],
    *,
    horizon_min: int,
    stop: np.ndarray,
    costs: Costs,
    rule: SessionRule = FX_CRYPTO_RULE,
    weight: np.ndarray | None = None,
) -> list[Trade]:
    ts = series.ts_ms
    if len(stop) != len(ts):
        raise ValueError(f"stopの長さが系列と違います: {len(stop)} != {len(ts)}")
    if weight is not None and len(weight) != len(ts):
        raise ValueError(f"weightの長さが系列と違います: {len(weight)} != {len(ts)}")
    trades: list[Trade] = []
    # 直前の取引を決済した時刻。これより前の予測の時刻では建てない
    free_ms: int | None = None
    for position, direction in sorted(signals, key=lambda signal: signal[0]):
        # 負の位置は末尾から数えてしまうので、ここで失敗させる
        if not 0 <= position < len(ts):
            raise IndexError(f"合図の位置が系列の外です: {position}")
        predicted_ms = int(ts[position]) + MINUTE_MS
        if direction == 0 or (free_ms is not None and predicted_ms < free_ms):
            continue
        # nanは比較がFalseになるので、一緒に除ける
        width = float(stop[position])
        if not width > 0:
            continue
        # nanは比較がFalseになるので、一緒に除ける
        size = 1.0 if weight is None else float(weight[position])
        if not size > 0:
            continue
        entry = _entry_bar(ts, position, rule)
        if entry is None:
            continue
        trade = _trade(series, entry, int(direction), width, horizon_min, costs, rule=rule)
        if size != 1.0:
            trade = replace(trade, pnl_rate=trade.pnl_rate * size, weight=size)
        trades.append(trade)
        free_ms = trade.exit_ms
    return trades


# {
#   "責務": {"_entry_bar": "合図の後に、最初に建てられる足を返す"},
#   "処理": [
#     "予測の時刻の1分後に始まる足を探す",
#     "その足がないか、建てない時間帯なら、建てない"
#   ],
#   "引数": {"ts": "足の開始のUTCエポックミリ秒(昇順)", "position": "合図の足の位置"},
#   "戻り値": {"entry": "建てられる足の位置。建てない場合はNone"}
# }
def _entry_bar(ts: np.ndarray, position: int, rule: SessionRule = FX_CRYPTO_RULE) -> int | None:
    entry_ms = int(ts[position]) + MINUTE_MS + _DELAY_MS
    entry = int(np.searchsorted(ts, entry_ms))
    if entry == len(ts) or ts[entry] != entry_ms or _no_entry(entry_ms, rule):
        return None
    return entry


# {
#   "責務": {"_no_entry": "新しく建てない時間帯かを判定する"},
#   "処理": ["sessionsの建てない時間帯(日本時間の3時から7時の前)かを調べる"],
#   "引数": {"ts_ms": "足の開始のUTCエポックミリ秒"},
#   "戻り値": {"closed": "建てない時間帯ならTrue"}
# }
def _no_entry(ts_ms: int, rule: SessionRule = FX_CRYPTO_RULE) -> bool:
    return bool(rule.no_entry(ts_ms))


# {
#   "責務": {"_trade": "指定の足で建てて、決済の条件に当たるまで足を順に調べる"},
#   "処理": [
#     "建値、損切りの水準、利益確定の指値、3時30分と時間幅の期限を求める",
#     "足ごとに、前の足の損切り、欠け、3時30分、時間幅の順に始値での決済を調べる",
#     "決済しない足は、足の中で損切りの水準に届いたか調べる",
#     "損切りに届かない足は、利益確定の指値を通り抜けたか調べる",
#     "系列の最後まで残った建玉は、最後の終値で決済する",
#     "利益確定の指値がある建玉の、欠け、3時30分、時間幅、系列の最後の成行の決済は、",
#     "指値より有利な価格にしない"
#   ],
#   "引数": {
#     "series": "1分足", "entry": "約定する足の位置", "direction": "買いが1、売りが-1",
#     "width": "損切りの幅(正の価格差)", "horizon_min": "建玉を持つ最長の分", "costs": "費用の条件",
#     "limit_price": "指値で建てた場合の指値。Noneなら足の始値の成行",
#     "target_offset": "建値から利益確定の指値までの価格差。0なら利益確定なし"
#   },
#   "戻り値": {"trade": "決済まで終えた取引"},
#   "補足": [
#     "建てた足も損切りの対象です",
#     "指値で建てた足は、高値と安値の順が分からないので、利益確定の対象にしません",
#     "利益確定は約定が分かる足の終わりを決済の時刻にします"
#   ]
# }
def _trade(
    series: Series,
    entry: int,
    direction: int,
    width: float,
    horizon_min: int,
    costs: Costs,
    *,
    limit_price: float | None = None,
    target_offset: float = 0.0,
    rule: SessionRule = FX_CRYPTO_RULE,
) -> Trade:
    ts = series.ts_ms
    entry_ms = int(ts[entry])
    if limit_price is None:
        # 建てる時は、決済と逆の向きに不利になる
        entry_price = _fill(series.open[entry], series.spread[entry], direction, costs)
        target_from = entry
    else:
        # 指値はすべらない
        entry_price = limit_price
        target_from = entry + 1
    level = entry_price - direction * width
    target = float(entry_price + direction * target_offset) if target_offset > 0 else None
    close_all_ms = _next_close_all(entry_ms, rule)
    horizon_ms = entry_ms + horizon_min * MINUTE_MS

    # {
    #   "責務": {"close": "決済の価格と時刻から、取引の記録を作る"},
    #   "処理": ["両方の約定の手数料を引いた損益の割合を求める"],
    #   "引数": {"exit_ms": "決済の時刻", "exit_price": "決済の価格", "reason": "決済の理由"},
    #   "戻り値": {"trade": "取引の記録"}
    # }
    def close(exit_ms: int, exit_price: float, reason: str) -> Trade:
        fees = costs.fee_rate * (entry_price + exit_price)
        pnl_rate = (direction * (exit_price - entry_price) - fees) / entry_price
        return Trade(entry_ms, exit_ms, direction, entry_price, exit_price, pnl_rate, reason)

    # {
    #   "責務": {"market_exit": "損切り以外の成行の決済の価格を求める"},
    #   "処理": [
    #     "決済する側の成行の価格を見積もる",
    #     "利益確定の指値があれば、買いは指値との小さい方、売りは大きい方にする"
    #   ],
    #   "引数": {"mid": "中値。足の始値か、最後の足の終値", "bar": "約定する足の位置"},
    #   "戻り値": {"price": "決済の価格"}
    # }
    def market_exit(mid: float, bar: int) -> float:
        price = _fill(mid, series.spread[bar], -direction, costs)
        if target is None:
            return price
        # 指値を置いたままなので、指値より有利な価格の利益は数えない
        return min(price, target) if direction > 0 else max(price, target)

    # 直前に調べた足で、損切りの水準に届いたか
    touched = False
    for bar in range(entry, len(ts)):
        if bar > entry:
            now_ms = int(ts[bar])
            if touched:
                price = _stop_price(series, bar - 1, series.open[bar], bar, direction, level, costs)
                return close(now_ms, price, "stop")
            if now_ms - int(ts[bar - 1]) != MINUTE_MS:
                reason = "gap"
            elif now_ms >= close_all_ms:
                reason = "close_all"
            elif now_ms >= horizon_ms:
                reason = "horizon"
            else:
                reason = None
            if reason:
                return close(now_ms, market_exit(series.open[bar], bar), reason)
        # 買いは買値の安値、売りは売値の高値が水準を越えたか調べる
        extreme = series.low[bar] if direction > 0 else series.high[bar]
        quote = _quote(extreme, series.spread[bar], -direction)
        touched = direction * (quote - level) <= 0
        # 同じ足で両方に届く場合は、損切りを先にする
        if target is not None and not touched and bar >= target_from:
            if _passed(series, bar, -direction, target):
                return close(int(ts[bar]) + MINUTE_MS, target, "take_profit")

    # ここからは系列の中に次の足がないので、最後の終値を使う
    last = len(ts) - 1
    end_ms = int(ts[last]) + MINUTE_MS
    if touched:
        price = _stop_price(series, last, series.close[last], last, direction, level, costs)
        return close(end_ms, price, "stop")
    return close(end_ms, market_exit(series.close[last], last), "end")


# {
#   "責務": {"_stop_price": "損切りの約定の価格を、不利な側に見積もる"},
#   "処理": [
#     "水準、届いた足の始値の気配、次の価格の気配から、最も不利な値を選ぶ",
#     "約定する足のスプレッドから求めたすべりを加える"
#   ],
#   "引数": {
#     "series": "1分足", "touched_bar": "水準に届いた足の位置",
#     "next_mid": "次の約定の中値。次の足の始値か、最後の足の終値",
#     "filled": "約定する足の位置", "direction": "建玉の向き",
#     "level": "損切りの水準(決済する側の気配の価格)", "costs": "費用の条件"
#   },
#   "戻り値": {"price": "決済の価格"}
# }
def _stop_price(
    series: Series,
    touched_bar: int,
    next_mid: float,
    filled: int,
    direction: int,
    level: float,
    costs: Costs,
) -> float:
    quotes = (
        level,
        _quote(series.open[touched_bar], series.spread[touched_bar], -direction),
        _quote(next_mid, series.spread[filled], -direction),
    )
    # 買いの決済は最も低い値、売りの決済は最も高い値が不利
    worst = min(quotes) if direction > 0 else max(quotes)
    return float(worst - direction * costs.slippage_spreads * series.spread[filled])


# {
#   "責務": {"_quote": "中値から、指定の側の気配の価格を求める"},
#   "処理": ["半スプレッドを足すか引く"],
#   "引数": {"mid": "中値", "spread": "スプレッド", "side": "買う側(売値)が1、売る側(買値)が-1"},
#   "戻り値": {"quote": "気配の価格"}
# }
def _quote(mid: float, spread: float, side: int) -> float:
    return float(mid + side * spread / 2)


# {
#   "責務": {"_passed": "足の中で、価格が指値を通り抜けたかを判定する"},
#   "処理": [
#     "買う注文は売値の安値、売る注文は買値の高値を求める",
#     "指値より有利な側へ、計算の誤差を超えて越えたかを調べる"
#   ],
#   "引数": {
#     "series": "1分足", "bar": "調べる足の位置", "side": "買う注文が1、売る注文が-1",
#     "price": "指値"
#   },
#   "戻り値": {"passed": "通り抜けた場合はTrue。指値と同じ価格はFalse"}
# }
def _passed(series: Series, bar: int, side: int, price: float) -> bool:
    extreme = series.low[bar] if side > 0 else series.high[bar]
    quote = _quote(extreme, series.spread[bar], side)
    return side * (price - quote) > abs(price) * _PASS_TOLERANCE


# {
#   "責務": {"_fill": "中値で出した成行の注文の、約定の価格を見積もる"},
#   "処理": ["気配の価格から、さらにすべりの分だけ不利にする"],
#   "引数": {
#     "mid": "中値", "spread": "約定する足のスプレッド", "side": "買う注文が1、売る注文が-1",
#     "costs": "費用の条件"
#   },
#   "戻り値": {"price": "約定の価格"}
# }
def _fill(mid: float, spread: float, side: int, costs: Costs) -> float:
    return float(_quote(mid, spread, side) + side * costs.slippage_spreads * spread)


# {
#   "責務": {"_next_close_all": "指定の時刻より後の、最初の日本時間3時30分を返す"},
#   "処理": ["sessionsの全決済の時刻を求める"],
#   "引数": {"ts_ms": "UTCのエポックミリ秒"},
#   "戻り値": {"close_ms": "決済する時刻のUTCエポックミリ秒"}
# }
def _next_close_all(ts_ms: int, rule: SessionRule = FX_CRYPTO_RULE) -> int:
    return int(rule.next_close_all(ts_ms))
