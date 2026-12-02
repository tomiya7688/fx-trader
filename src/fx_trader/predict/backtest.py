# {
#   "責務": {"backtest": "予測の合図から、費用を引いた模擬の売買を行う。注文は送らない"},
#   "補足": [
#     "価格は中値の足なので、約定の価格は中値を不利な側へ半スプレッドとすべりの分だけ動かします",
#     "方向は買いが1、売りが-1です。dを掛けると、買いと売りを同じ式で扱えます",
#     "日をまたぐ1日後の取引は、損益を取引日ごとに分け、持ち越しの費用を引きます"
#   ]
# }
from bisect import bisect_right
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path

import numpy as np

from fx_trader.models import MINUTE_MS
from fx_trader.predict.series import Series
from fx_trader.predict.sessions import (
    FX_CRYPTO_RULE,
    SessionRule,
    day_boundaries,
    forced_exit_ms,
    is_day_horizon,
    trading_day,
    venue_class,
    weekday,
)

# 予測の時刻から、約定する足の開始までの時間(1分後の始値)
_DELAY_MS = MINUTE_MS
# 指値を通り抜けたとみなす差の、指値に対する割合。同じ価格を計算の誤差で約定させない。
# 値刻みより十分に小さい
_PASS_TOLERANCE = 1e-9
# 3日分を付ける曜日の区切りで数える回数
_TRIPLE_COUNT = 3
# 持ち越しの費用の表で、表にないFXの銘柄に使うキー
_ANY_SYMBOL = "*"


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
#   "責務": {"InstrumentCarry": "1つの銘柄の、持ち越しの費用の条件を保持する"},
#   "フィールド": {
#     "buy": "買いの建玉の1日の費用の、建値に対する割合",
#     "sell": "売りの建玉の1日の費用の、建値に対する割合",
#     "triple_weekday": "3日分を付ける区切りの曜日(月曜が0)。ない場合はNone",
#     "table": "金利差の(使い始める日, 買いの1日の費用, 売りの1日の費用)の古い順。空なら固定",
#   },
#   "補足": [
#     "tableの費用は負にもなります(受け取りの側のスワップ)",
#     "tableの最初の日より前の日は、固定の値(buyとsell)を使います"
#   ]
# }
@dataclass(frozen=True)
class InstrumentCarry:
    buy: float
    sell: float
    triple_weekday: int | None
    table: tuple[tuple[int, float, float], ...] = ()

    # {
    #   "責務": {"rate": "建玉の向きの、固定の1日の費用の割合を返す"},
    #   "処理": ["買いはbuy、売りはsellにする"],
    #   "引数": {"direction": "買いが1、売りが-1"},
    #   "戻り値": {"rate": "建値に対する割合"}
    # }
    def rate(self, direction: int) -> float:
        return self.buy if direction > 0 else self.sell

    # {
    #   "責務": {"rate_on": "建玉の向きの、指定の取引日の1日の費用の割合を返す"},
    #   "処理": ["表があれば、その日より前に始まった最後の行を使う。なければ固定の値"],
    #   "引数": {"direction": "買いが1、売りが-1", "day": "取引日の番号(1970-01-01からの日数)"},
    #   "戻り値": {"rate": "建値に対する割合。負は受け取り"}
    # }
    def rate_on(self, direction: int, day: int) -> float:
        if not self.table:
            return self.rate(direction)
        position = bisect_right([row[0] for row in self.table], day) - 1
        if position < 0:
            return self.rate(direction)
        row = self.table[position]
        return row[1] if direction > 0 else row[2]

    # {
    #   "責務": {"total": "区切りの一覧の、持ち越しの費用の合計の割合を返す"},
    #   "処理": ["区切りごとに、その日の1日の費用に回数を掛けて足す"],
    #   "引数": {"direction": "買いが1、売りが-1", "days": "carry_daysの(取引日, 回数)の一覧"},
    #   "戻り値": {"total": "建値に対する割合"}
    # }
    def total(self, direction: int, days: Sequence[tuple[int, int]]) -> float:
        return sum(self.rate_on(direction, day) * count for day, count in days)


# {
#   "責務": {"Carry": "持ち越しの費用の設定を保持する"},
#   "フィールド": {
#     "pay_rate": "FXの銘柄か暗号資産の区分ごとの、向き(buyとsell)の1日の費用の割合",
#     "triple_weekday": "FXで3日分を付ける区切りの曜日(月曜が0)。ない場合はNone",
#     "verified": "値を公式の資料で確かめた場合はTrue",
#     "rates_path": "通貨の短期金利の外部データ(SQLite)。あればFXは金利差から月ごとの費用にする",
#     "markup": "金利差から引く業者の取り分(年率の割合)。買いと売りの両方から引く"
#   },
#   "補足": [
#     "キー*は、表にないFXの銘柄に使います",
#     "試行と版にJSONで残すので、組のキーは使いません",
#     "金利差の費用は、前の月の平均の金利を使います(先の値を使わない)。受け取りの側は負の費用です"
#   ]
# }
@dataclass(frozen=True)
class Carry:
    pay_rate: dict[str, dict[str, float]]
    triple_weekday: int | None
    verified: bool
    rates_path: str | None = None
    markup: float = 0.005

    # {
    #   "責務": {"instrument": "取引先と銘柄の、持ち越しの費用の条件を返す"},
    #   "処理": [
    #     "FXは銘柄の行、なければ*の行を使い、3日分の曜日を付ける",
    #     "暗号資産は区分(証拠金か現物)の行を使い、3日分の曜日を付けない"
    #   ],
    #   "引数": {"venue": "取引先", "symbol": "取引先の銘柄"},
    #   "戻り値": {"carry": "銘柄の条件"},
    #   "エラー": {"ValueError": "使う行がない"}
    # }
    def instrument(self, venue: str, symbol: str) -> InstrumentCarry:
        market = venue_class(venue, symbol)
        table: tuple[tuple[int, float, float], ...] = ()
        if market == "fx":
            rates = self.pay_rate.get(symbol, self.pay_rate.get(_ANY_SYMBOL))
            triple = self.triple_weekday
            if self.rates_path is not None:
                table = rate_carry_table(self.rates_path, symbol, self.markup)
        else:
            rates, triple = self.pay_rate.get(market), None
        if rates is None:
            raise ValueError(f"持ち越しの費用の設定がありません: {venue} {symbol}")
        return InstrumentCarry(rates["buy"], rates["sell"], triple, table)


# {
#   "責務": {"_load_rates_cached": "外部データの金利を読み、同じ保存先は再利用する"},
#   "引数": {"path": "外部データのSQLite"},
#   "戻り値": {"rates": "通貨ごとの(月の始めの日, 年率)"}
# }
@lru_cache(maxsize=4)
def _load_rates_cached(path: str) -> dict:
    from fx_trader.predict.carry_command import load_rates

    return load_rates(Path(path))


# {
#   "責務": {"rate_carry_table": "通貨の短期金利から、銘柄の月ごとの1日の持ち越しの費用の表を作る"},
#   "処理": [
#     "外部データから通貨ごとの月の金利を読む(結果は再利用する)",
#     "2つの通貨の月の始めの日を合わせ、各日に前の月までに分かる値の差を求める",
#     "買いの費用は(取り分−差)/365、売りの費用は(取り分＋差)/365にする"
#   ],
#   "引数": {"path": "外部データのSQLite", "symbol": "銘柄(A_B)", "markup": "取り分(年率)"},
#   "戻り値": {"table": "(使い始める日, 買いの費用, 売りの費用)の古い順。通貨の金利がなければ空"},
#   "補足": ["差は、Aの金利−Bの金利です。買いはAを持ちBを借りるので、差が正なら受け取りです"]
# }
@lru_cache(maxsize=64)
def rate_carry_table(path: str, symbol: str, markup: float) -> tuple[tuple[int, float, float], ...]:
    # 循環の読み込みを避けるため、ここで読み込む
    from fx_trader.predict.carry import rate_swaps

    rates = _load_rates_cached(path)
    if "_" not in symbol:
        return ()
    base, quote = symbol.split("_", 1)
    if base not in rates or quote not in rates:
        return ()
    starts = sorted(
        {int(day) for currency in (base, quote) for day in np.asarray(rates[currency][0])[1:]}
    )
    first = max(int(np.asarray(rates[currency][0])[1]) for currency in (base, quote))
    days = np.array([day for day in starts if day >= first], dtype=np.int64)
    if days.size == 0:
        return ()
    buy, sell = rate_swaps(days, {c: rates[c] for c in (base, quote)}, [symbol], markup)[symbol]
    return tuple(
        (int(day), float(-b / 365.0), float(-s / 365.0))
        for day, b, s in zip(days, buy, sell, strict=True)
    )


# {
#   "責務": {"Trade": "建ててから決済するまでの、模擬の取引1件を保持する"},
#   "フィールド": {
#     "entry_ms": "約定した足の開始のUTCエポックミリ秒",
#     "exit_ms": "決済した足の開始。系列の最後の終値か利益確定の指値で決済した場合は、足の終わり",
#     "direction": "買いが1、売りが-1", "entry_price": "費用を含む建値",
#     "exit_price": "費用を含む決済の価格",
#     "pnl_rate": "手数料と持ち越しの費用を引いた損益の、建値に対する割合",
#     "reason": "決済の理由。stop、gap、close_all、horizon、end、take_profit、trail、repredict",
#     "day_parts": "(取引日の番号, 損益の割合)の古い順。空なら決済した日に全部を入れる",
#     "weight": "建玉の重み。pnl_rateとday_partsには掛け済み。重み付けなしは1"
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
    day_parts: tuple[tuple[int, float], ...] = ()
    weight: float = 1.0


# {
#   "責務": {"carry_days": "持ち越しの費用を付ける取引日と、回数を返す"},
#   "処理": [
#     "建玉が越えた日本時間7時の区切りごとに、区切りの前の取引日にする",
#     "3日分の曜日の区切りは3回、他は1回にする"
#   ],
#   "引数": {
#     "entry_ms": "約定した足の開始", "exit_ms": "決済の時刻",
#     "triple_weekday": "3日分を付ける区切りの曜日(月曜が0)。ない場合はNone"
#   },
#   "戻り値": {"days": "(取引日の番号, 回数)の古い順の一覧"}
# }
def carry_days(entry_ms: int, exit_ms: int, triple_weekday: int | None) -> list[tuple[int, int]]:
    return [
        (
            int(trading_day(boundary)) - 1,
            _TRIPLE_COUNT if weekday(boundary) == triple_weekday else 1,
        )
        for boundary in day_boundaries(entry_ms, exit_ms)
    ]


# {
#   "責務": {"day_parts": "取引の損益を、日本時間7時の区切りで取引日ごとに分ける"},
#   "処理": [
#     "区切りの値を、区切り以前に始まり決済より前に始まる最後の足の終値(中値)にする",
#     "建てた日は区切りの値と建値の差、間の日は区切りの値どうしの差にする",
#     "決済した日は、決済の価格と前の区切りの値の差にする",
#     "手数料は、建値と決済の価格の比で、建てた日と決済した日に分ける",
#     "持ち越しの費用は、区切りの前の日から引く"
#   ],
#   "引数": {
#     "trade": "取引。pnl_rateは手数料と持ち越しの費用を引いた値",
#     "series": "取引の間の1分足",
#     "carry_cost": "越えた区切りごとの持ち越しの費用の、建値に対する割合(古い順)"
#   },
#   "戻り値": {"parts": "(取引日の番号, 損益の割合)の古い順。区切りを越えない取引は空"},
#   "エラー": {"ValueError": "費用の数が区切りの数と違う、区切りの前に建玉の間の足がない"},
#   "補足": ["合計は、丸めの誤差を除いてpnl_rateと同じです"]
# }
def day_parts(
    trade: Trade, series: Series, carry_cost: Sequence[float]
) -> tuple[tuple[int, float], ...]:
    boundaries = day_boundaries(trade.entry_ms, trade.exit_ms)
    if len(carry_cost) != len(boundaries):
        raise ValueError(
            f"持ち越しの費用の数が区切りの数と違います: {len(carry_cost)} != {len(boundaries)}"
        )
    if not boundaries:
        return ()
    direction, entry_price = trade.direction, trade.entry_price
    gross = direction * (trade.exit_price - entry_price) / entry_price
    # 損益から逆に求めた手数料の合計。手数料は約定の価格に比例する
    fees = gross - sum(carry_cost) - trade.pnl_rate
    entry_fee = fees * entry_price / (entry_price + trade.exit_price)
    parts = []
    previous = entry_price
    for boundary, cost in zip(boundaries, carry_cost, strict=True):
        # 区切りちょうどの決済では、決済より後に終わる足を使わない
        until = min(boundary, trade.exit_ms - 1)
        bar = int(np.searchsorted(series.ts_ms, until, "right")) - 1
        if bar < 0 or series.ts_ms[bar] < trade.entry_ms:
            raise ValueError(f"区切りの前に建玉の間の足がありません: {boundary}")
        mark = float(series.close[bar])
        value = direction * (mark - previous) / entry_price - cost
        parts.append((int(trading_day(boundary)) - 1, value))
        previous = mark
    parts[0] = (parts[0][0], parts[0][1] - entry_fee)
    last = direction * (trade.exit_price - previous) / entry_price - (fees - entry_fee)
    parts.append((int(trading_day(trade.exit_ms)), last))
    return tuple((day, float(value)) for day, value in parts)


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
#     "market": "fxかcrypto。1日後の場合は必ず指定する",
#     "carry": "銘柄の持ち越しの費用の条件。1日後の取引だけに使う。Noneは費用なし",
#     "weight": "系列の位置ごとの建玉の重み。合図の位置の値を使う。Noneは全部1"
#   },
#   "戻り値": {"trades": "建てた順の取引の一覧"},
#   "エラー": {
#     "ValueError": "stopかweightの長さが系列と違う。1日後で建てる合図があり、市場の指定がない",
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
    market: str | None = None,
    carry: InstrumentCarry | None = None,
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
        trade = _trade(
            series,
            entry,
            int(direction),
            width,
            horizon_min,
            costs,
            rule=rule,
            market=market,
            carry=carry,
        )
        if size != 1.0:
            trade = replace(
                trade,
                pnl_rate=trade.pnl_rate * size,
                weight=size,
                day_parts=tuple((day, value * size) for day, value in trade.day_parts),
            )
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
    entry_ms = entry_start_ms(int(ts[position]) + MINUTE_MS)
    entry = int(np.searchsorted(ts, entry_ms))
    if entry == len(ts) or ts[entry] != entry_ms or _no_entry(entry_ms, rule):
        return None
    return entry


# {
#   "責務": {"entry_start_ms": "予測の時刻から、約定する最初の足の開始を返す"},
#   "処理": ["予測の時刻に1分を足す"],
#   "引数": {"predicted_ms": "予測の時刻(使う最後の足が終わった時刻)"},
#   "戻り値": {"start_ms": "足の開始のUTCエポックミリ秒"}
# }
def entry_start_ms(predicted_ms: int) -> int:
    return predicted_ms + _DELAY_MS


# {
#   "責務": {"open_exit_reason": "足の始値で決済する理由を返す"},
#   "処理": ["直前の足との間の欠け、3時30分、時間幅の順に調べる"],
#   "引数": {
#     "now_ms": "調べる足の開始", "previous_ms": "直前の足の開始",
#     "close_all_ms": "全決済の時刻。全決済で閉じない建玉はNone", "horizon_ms": "時間幅の期限"
#   },
#   "戻り値": {"reason": "gap、close_all、horizonのどれか。決済しなければNone"}
# }
def open_exit_reason(
    now_ms: int, previous_ms: int, close_all_ms: int | None, horizon_ms: int
) -> str | None:
    if now_ms - previous_ms != MINUTE_MS:
        return "gap"
    if close_all_ms is not None and now_ms >= close_all_ms:
        return "close_all"
    if now_ms >= horizon_ms:
        return "horizon"
    return None


# {
#   "責務": {"stop_touched": "足の中で、決済する側の気配が損切りの水準に届いたかを判定する"},
#   "処理": ["買いは買値の安値、売りは売値の高値を水準と比べる"],
#   "引数": {
#     "series": "1分足", "bar": "調べる足の位置", "direction": "建玉の向き",
#     "level": "損切りの水準"
#   },
#   "戻り値": {"touched": "届いた場合はTrue。同じ価格も届いたとする"}
# }
def stop_touched(series: Series, bar: int, direction: int, level: float) -> bool:
    # 買いは買値の安値、売りは売値の高値が水準を越えたか調べる
    extreme = series.low[bar] if direction > 0 else series.high[bar]
    quote = _quote(extreme, series.spread[bar], -direction)
    return bool(direction * (quote - level) <= 0)


# {
#   "責務": {"market_exit_price": "損切り以外の成行の決済の価格を求める"},
#   "処理": [
#     "決済する側の成行の価格を見積もる",
#     "利益確定の指値があれば、買いは指値との小さい方、売りは大きい方にする"
#   ],
#   "引数": {
#     "mid": "中値。足の始値か終値", "spread": "約定する足のスプレッド",
#     "direction": "建玉の向き", "target": "利益確定の指値。なければNone", "costs": "費用の条件"
#   },
#   "戻り値": {"price": "決済の価格"}
# }
def market_exit_price(
    mid: float, spread: float, direction: int, target: float | None, costs: Costs
) -> float:
    price = _fill(mid, spread, -direction, costs)
    if target is None:
        return price
    # 指値を置いたままなので、指値より有利な価格の利益は数えない
    return min(price, target) if direction > 0 else max(price, target)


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
#     "1日後の建玉は3時30分では閉じず、1日後の決済の時刻を期限にする",
#     "足ごとに、前の足の損切り、追いかける水準、欠け、3時30分、時間幅、早めの決済の順に",
#     "始値での決済を調べる",
#     "決済しない足は、足の中で損切りの水準に届いたか調べる",
#     "追いかける決済は、前の足までの水準に届いたか調べて、次の足の水準を進める",
#     "損切りにも追いかける水準にも届かない足は、利益確定の指値を通り抜けたか調べる",
#     "系列の最後まで残った建玉は、最後の終値で決済する",
#     "1日後の取引は、越えた区切りの持ち越しの費用を引いて、損益を取引日ごとに分ける",
#     "利益確定の指値がある建玉の、欠け、3時30分、時間幅、系列の最後の成行の決済は、",
#     "指値より有利な価格にしない"
#   ],
#   "引数": {
#     "series": "1分足", "entry": "約定する足の位置", "direction": "買いが1、売りが-1",
#     "width": "損切りの幅(正の価格差)", "horizon_min": "建玉を持つ最長の分", "costs": "費用の条件",
#     "limit_price": "指値で建てた場合の指値。Noneなら足の始値の成行",
#     "target_offset": "建値から利益確定の指値までの価格差。0なら利益確定なし",
#     "rule": "取引日と全決済の規則。既定はFXと暗号資産",
#     "market": "fxかcrypto。1日後の場合は必ず指定する",
#     "carry": "銘柄の持ち越しの費用の条件。1日後だけに使う。Noneは費用なし",
#     "trail": "(足の位置, 建値)から、その足が届いた追いかける水準かNoneを返す関数",
#     "early": "(足の位置, 建値)から、その足の始値で早めに決済するかを返す関数"
#   },
#   "戻り値": {"trade": "決済まで終えた取引"},
#   "エラー": {"ValueError": "1日後で、市場の種類の指定がない"},
#   "補足": [
#     "建てた足も損切りの対象です",
#     "指値で建てた足は、高値と安値の順が分からないので、利益確定と追いかける水準の",
#     "対象にしません",
#     "追いかける水準は損切りと同じ扱いで約定します。同じ足で両方に届く場合は損切りにします",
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
    market: str | None = None,
    carry: InstrumentCarry | None = None,
    trail: Callable[[int, float], float | None] | None = None,
    early: Callable[[int, float], bool] | None = None,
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
    if is_day_horizon(horizon_min):
        close_all_ms = None
        horizon_ms = forced_exit_ms(entry_ms, horizon_min, market)
    else:
        close_all_ms = _next_close_all(entry_ms, rule)
        horizon_ms = entry_ms + horizon_min * MINUTE_MS

    # {
    #   "責務": {"close": "決済の価格と時刻から、取引の記録を作る"},
    #   "処理": [
    #     "両方の約定の手数料を引いた損益の割合を求める",
    #     "1日後は、持ち越しの費用も引いて、取引日ごとに分けた損益を付ける"
    #   ],
    #   "引数": {"exit_ms": "決済の時刻", "exit_price": "決済の価格", "reason": "決済の理由"},
    #   "戻り値": {"trade": "取引の記録"}
    # }
    def close(exit_ms: int, exit_price: float, reason: str) -> Trade:
        fees = costs.fee_rate * (entry_price + exit_price)
        pnl_rate = (direction * (exit_price - entry_price) - fees) / entry_price
        trade = Trade(entry_ms, exit_ms, direction, entry_price, exit_price, pnl_rate, reason)
        # 他の時間幅は持ち越さない決まりなので、結果を変えない
        if not is_day_horizon(horizon_min):
            return trade
        if carry is None:
            cost = [0.0] * len(day_boundaries(entry_ms, exit_ms))
        else:
            days = carry_days(entry_ms, exit_ms, carry.triple_weekday)
            cost = [carry.rate_on(direction, day) * count for day, count in days]
        trade = replace(trade, pnl_rate=pnl_rate - sum(cost))
        return replace(trade, day_parts=day_parts(trade, series, cost))

    # {
    #   "責務": {"market_exit": "指定の足の中値で、損切り以外の決済の価格を求める"},
    #   "処理": ["market_exit_priceを呼ぶ"],
    #   "引数": {"mid": "中値。足の始値か、最後の足の終値", "bar": "約定する足の位置"},
    #   "戻り値": {"price": "決済の価格"}
    # }
    def market_exit(mid: float, bar: int) -> float:
        return market_exit_price(mid, series.spread[bar], direction, target, costs)

    # 直前に調べた足で、損切りの水準に届いたか
    touched = False
    # 直前に調べた足が届いた、追いかける水準
    trailed: float | None = None
    for bar in range(entry, len(ts)):
        if bar > entry:
            now_ms = int(ts[bar])
            if touched:
                price = _stop_price(series, bar - 1, series.open[bar], bar, direction, level, costs)
                return close(now_ms, price, "stop")
            if trailed is not None:
                price = _stop_price(
                    series, bar - 1, series.open[bar], bar, direction, trailed, costs
                )
                return close(now_ms, price, "trail")
            reason = open_exit_reason(now_ms, int(ts[bar - 1]), close_all_ms, horizon_ms)
            if reason:
                return close(now_ms, market_exit(series.open[bar], bar), reason)
            if early is not None and early(bar, entry_price):
                return close(now_ms, market_exit(series.open[bar], bar), "repredict")
        touched = stop_touched(series, bar, direction, level)
        if trail is not None and bar >= target_from:
            trailed = trail(bar, entry_price)
        # 同じ足で両方に届く場合は、損切りと追いかける水準を先にする
        if target is not None and not touched and trailed is None and bar >= target_from:
            if _passed(series, bar, -direction, target):
                return close(int(ts[bar]) + MINUTE_MS, target, "take_profit")

    # ここからは系列の中に次の足がないので、最後の終値を使う
    last = len(ts) - 1
    end_ms = int(ts[last]) + MINUTE_MS
    if touched:
        price = _stop_price(series, last, series.close[last], last, direction, level, costs)
        return close(end_ms, price, "stop")
    if trailed is not None:
        price = _stop_price(series, last, series.close[last], last, direction, trailed, costs)
        return close(end_ms, price, "trail")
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
