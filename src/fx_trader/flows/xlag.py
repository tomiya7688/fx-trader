"""先に動く取引所を追う形を、約定の側の価格で測ります。発注はしません。"""

from dataclasses import dataclass

import numpy as np

from fx_trader.analysis.new_methods_c import (
    cross_events,
    dense_from_sparse,
    ffill,
    next_valid,
    rolling_mean,
    sided_trades,
)


# {
#   "責務": {"Book": "追随側の約定を、秒の格子にしたもの"},
#   "フィールド": {
#     "buy_first": "その秒の最初の買い手主導の価格(無ければNaN)",
#     "sell_first": "その秒の最初の売り手主導の価格",
#     "mid": "最後の買いと売りの平均を先へ引き継いだ値",
#     "next_buy": "各秒以後で最初の買いの(位置, 価格)", "next_sell": "同じく売り"
#   }
# }
@dataclass(frozen=True)
class Book:
    buy_first: np.ndarray
    sell_first: np.ndarray
    mid: np.ndarray
    next_buy: tuple[np.ndarray, np.ndarray]
    next_sell: tuple[np.ndarray, np.ndarray]


# {
#   "責務": {"book": "約定の列から、秒の格子を作る"},
#   "処理": [
#     "向きごとに、秒の中の最初と最後の価格を取る",
#     "最後の買いと売りの平均を中値にする"
#   ],
#   "引数": {
#     "t_ms": "約定の時刻(昇順)", "price": "価格", "side": "+1買い手主導、-1売り手主導",
#     "start_s": "格子の最初の秒", "count": "格子の秒数"
#   },
#   "戻り値": {"found": "Book"}
# }
def book(t_ms: np.ndarray, price: np.ndarray, side: np.ndarray, start_s: int, count: int) -> Book:
    first, last = {}, {}
    seconds = t_ms // 1000
    for sign in (1, -1):
        pick = side == sign
        when, value = seconds[pick], price[pick]
        unique, head = np.unique(when, return_index=True)
        tail = np.append(head[1:], when.size) - 1 if unique.size else head
        first[sign] = dense_from_sparse(unique, value[head], start_s, count)
        last[sign] = dense_from_sparse(unique, value[tail], start_s, count)
    buy, sell = last[1], last[-1]
    both = np.where(
        np.isfinite(buy) & np.isfinite(sell),
        (buy + sell) / 2,
        np.where(np.isfinite(buy), buy, sell),
    )
    return Book(first[1], first[-1], ffill(both), next_valid(first[1]), next_valid(first[-1]))


# {
#   "責務": {"deviation": "先行側と追随側の差の、直前の平均からの偏差(bp)を秒ごとに返す"},
#   "引数": {"lead_yen": "先行側の円の価格(秒)", "follow_mid": "追随側の中値(秒)", "lookback": "平均の秒数"},
#   "戻り値": ["秒ごとの偏差(bp)。その秒までの値だけを使う"]
# }
def deviation(lead_yen: np.ndarray, follow_mid: np.ndarray, lookback: int) -> np.ndarray:
    ok = np.isfinite(lead_yen) & np.isfinite(follow_mid)
    gap = np.where(ok, np.log(lead_yen) - np.log(follow_mid), np.nan)
    filled = ffill(gap) if ok.any() else gap
    filled = np.where(np.isfinite(filled), filled, 0.0)
    dev = (filled - rolling_mean(filled, lookback)) * 1e4
    dev[:lookback] = 0.0
    return np.where(ok, dev, 0.0)


# {
#   "責務": {"signals": "先行側と追随側の差が、直前の平均から大きく離れた秒と向きを返す"},
#   "処理": [
#     "差の偏差を、その秒までの値で作る",
#     "閾値を超えた最初の秒を、向きつきで時刻順に並べる"
#   ],
#   "引数": {
#     "lead_yen": "先行側の円の価格(秒)", "follow_mid": "追随側の中値(秒)",
#     "lookback": "平均の秒数", "threshold": "偏差の閾値(bp)"
#   },
#   "戻り値": ["合図の秒の番号", "向き(+1は買い)"]
# }
def signals(
    lead_yen: np.ndarray, follow_mid: np.ndarray, lookback: int, threshold: float
) -> tuple[np.ndarray, np.ndarray]:
    dev = deviation(lead_yen, follow_mid, lookback)
    up, down = cross_events(dev > threshold), cross_events(dev < -threshold)
    index = np.concatenate([up, down])
    side = np.concatenate([np.ones(up.size), -np.ones(down.size)])
    order = np.argsort(index, kind="stable")
    return index[order].astype(np.int64), side[order]


# {
#   "責務": {"relative_signals": "直近の動きの差が大きい秒と向きを返す(別の資産でも使える)"},
#   "処理": [
#     "それぞれの対数価格を前の値で埋め、lookback秒の変化を出す",
#     "先行側の変化から追随側の変化を引いた差が、閾値を超えた最初の秒を、向きつきで並べる"
#   ],
#   "引数": {
#     "lead_yen": "先行側の価格(秒)", "follow_mid": "追随側の中値(秒)",
#     "lookback": "動きを測る秒数", "threshold": "差の閾値(bp)"
#   },
#   "戻り値": ["合図の秒の番号", "向き(+1は追随側を買う)"],
#   "補足": ["その秒までの値だけを使います。水準の差は見ません"]
# }
def relative_signals(
    lead_yen: np.ndarray, follow_mid: np.ndarray, lookback: int, threshold: float
) -> tuple[np.ndarray, np.ndarray]:
    ok = np.isfinite(lead_yen) & np.isfinite(follow_mid)
    moves = []
    for series in (lead_yen, follow_mid):
        filled = ffill(np.log(np.where(series > 0, series, np.nan)))
        filled = np.where(np.isfinite(filled), filled, 0.0)
        change = np.zeros_like(filled)
        change[lookback:] = filled[lookback:] - filled[:-lookback]
        moves.append(change)
    dev = (moves[0] - moves[1]) * 1e4
    dev[:lookback] = 0.0
    dev = np.where(ok, dev, 0.0)
    up, down = cross_events(dev > threshold), cross_events(dev < -threshold)
    index = np.concatenate([up, down])
    side = np.concatenate([np.ones(up.size), -np.ones(down.size)])
    order = np.argsort(index, kind="stable")
    return index[order].astype(np.int64), side[order]


# {
#   "責務": {"quiet_lead_features": "条件規則2に使う、1時間の変動(bp/秒の二乗平均の平方根)と先行側の直近60秒の動き(bp)を秒ごとに返す"},
#   "処理": [
#     "追随側の中値の対数の1秒差(bp)を、欠けは0にして、3600秒の二乗平均の平方根にする",
#     "先行側の対数価格の60秒前との差(bp)。先頭の60秒は無し(NaN)"
#   ],
#   "引数": {"lead_yen": "先行側の円の価格(秒)", "follow_mid": "追随側の中値(秒)"},
#   "戻り値": ["vol1h(その秒までの値)", "lead_move60(その秒までの値。向きは掛けていない)"],
#   "補足": ["研究の取引表(xlag_trades_run.features)と同じ定義です。テストで一致を確かめます"]
# }
def quiet_lead_features(
    lead_yen: np.ndarray, follow_mid: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    logm = np.log(np.where(follow_mid > 0, follow_mid, np.nan))
    r = np.diff(logm, prepend=np.nan) * 1e4
    r = np.where(np.isfinite(r), r, 0.0)
    vol1h = np.sqrt(rolling_mean(r * r, 3600))
    loglead = np.log(np.where(lead_yen > 0, lead_yen, np.nan))
    move = np.full(loglead.size, np.nan)
    move[60:] = (loglead[60:] - loglead[:-60]) * 1e4
    return vol1h, move


# {
#   "責務": {"rule2_keep": "合図のうち、静かで、先行側の直近60秒が合図の向きに大きいものだけを通す"},
#   "処理": ["合図の秒のvol1hが上限以下", "向きを掛けたlead_move60が下限以上(NaNは通さない)"],
#   "引数": {"lead_yen": "先行側の円の価格", "follow_mid": "追随側の中値", "index": "合図の秒の番号", "side": "向き(+1買い)", "vol1h_max": "上限", "lead_move60_min": "下限(bp)"},
#   "戻り値": ["通すかの真偽の配列(合図と同じ長さ)"],
#   "補足": ["閾値は検証開始より前の取引だけで決めた固定値(scripts/research/xlag_rule2_thresholds.py)を渡します"]
# }
def rule2_keep(
    lead_yen: np.ndarray,
    follow_mid: np.ndarray,
    index: np.ndarray,
    side: np.ndarray,
    vol1h_max: float,
    lead_move60_min: float,
) -> np.ndarray:
    vol1h, move = quiet_lead_features(lead_yen, follow_mid)
    idx = np.asarray(index, dtype=int)
    with np.errstate(invalid="ignore"):
        return (vol1h[idx] <= vol1h_max) & (move[idx] * np.asarray(side) >= lead_move60_min)


# {
#   "責務": {"run": "偏差が閾値を超えた最初の秒を合図にして、重ならない取引を作る"},
#   "処理": [
#     "先行側と追随側の対数の差から、直前の指定の秒の平均を引いて偏差にする(その秒までの値だけ)",
#     "偏差が閾値を超えた最初の秒を合図にし、(keepがあれば通ったものだけ残し)遅れの後の最初の約定で入り、保有の後の反対側で出る"
#   ],
#   "引数": {
#     "lead_yen": "先行側の円の価格(秒の格子)", "follow": "Book", "lookback": "平均の秒数",
#     "threshold": "偏差の閾値(bp)", "hold": "保有の秒", "delay": "合図から約定までの秒",
#     "max_wait": "約定を待つ上限の秒", "keep": "(合図の秒の番号, 向き)から通すかの真偽の配列を返す関数。無ければ全部通す"
#   },
#   "戻り値": ["入りの秒の位置", "費用(手数料と滑り)の前の損益(bp)"]
# }
def run(
    lead_yen: np.ndarray,
    follow: Book,
    lookback: int,
    threshold: float,
    hold: int,
    delay: int,
    max_wait: int,
    keep=None,
) -> tuple[np.ndarray, np.ndarray]:
    index, side = signals(lead_yen, follow.mid, lookback, threshold)
    if keep is not None:
        ok = np.asarray(keep(index, side), dtype=bool)
        index, side = index[ok], side[ok]
    return sided_trades(
        index,
        side,
        *follow.next_buy,
        *follow.next_sell,
        hold,
        delay,
        max_wait,
    )


# {
#   "責務": {"ExitTrades": "返しの待ち方を指定して作った取引の列と、返せなかった件数"},
#   "フィールド": {
#     "entry": "建てた秒の番号", "exit": "返した秒の番号", "pnl": "費用の前の損益(bp)", "way": "向き(+1買い)",
#     "late": "建ての待ちの上限より遅く返した取引の数",
#     "dropped": "返しの上限を超えたため捨てた合図の数(上限がある時だけ)",
#     "unresolved": "格子の終わりまで返せない建玉の数(上限が無い時だけ)"
#   }
# }
@dataclass(frozen=True)
class ExitTrades:
    entry: np.ndarray
    exit: np.ndarray
    pnl: np.ndarray
    way: np.ndarray
    late: int
    dropped: int
    unresolved: int


# {
#   "責務": {"trades_exit_wait": "合図の列を建て、返しの待ち方を指定して返し、捨てた件数も返す"},
#   "処理": [
#     "合図の秒に遅れを足した後、max_wait秒以内の最初の約定できる秒で建てる。無ければ取引しない",
#     "建てた秒から保有の後の、最初の約定できる秒で返す",
#     "exit_waitがあれば、それより遅い返しは取引ごと捨てて数える(sided_tradesと同じ結果)",
#     "exit_waitが無ければ上限なしで待ち、待つ間の合図は取らない。返せないままなら未決と数えて終える"
#   ],
#   "引数": {
#     "index": "合図の秒の番号(昇順)", "side": "向き(+1買い)", "entry_book": "建てに使うBook",
#     "exit_book": "返しに使うBook", "hold": "保有の秒", "delay": "合図から建てまでの秒",
#     "max_wait": "建てを待つ上限の秒", "exit_wait": "返しを待つ上限の秒。Noneは上限なし"
#   },
#   "戻り値": ["ExitTrades"],
#   "補足": ["返しの上限を置くと、建てる時には分からない条件で取引を選ぶことになります。上限は元の形との比較にだけ使います"]
# }
def trades_exit_wait(
    index: np.ndarray,
    side: np.ndarray,
    entry_book: Book,
    exit_book: Book,
    hold: int,
    delay: int,
    max_wait: int,
    exit_wait: int | None = None,
) -> ExitTrades:
    count = entry_book.mid.size
    entries, exits, results, ways = [], [], [], []
    late = dropped = unresolved = 0
    free = -1
    for second, way in zip(index.tolist(), side.tolist(), strict=True):
        if second < free:
            continue
        target = second + delay
        if target >= count:
            break
        buying = way > 0
        at, price = entry_book.next_buy if buying else entry_book.next_sell
        opened = int(at[target])
        if opened >= count or opened - target > max_wait or not price[target] > 0:
            continue
        leave = opened + hold
        if leave >= count:
            break
        at, back = exit_book.next_sell if buying else exit_book.next_buy
        closed = int(at[leave])
        found = closed < count and back[leave] > 0
        if exit_wait is not None and (not found or closed - leave > exit_wait):
            dropped += 1
            continue
        if not found:
            unresolved += 1
            break
        late += closed - leave > max_wait
        entries.append(opened)
        exits.append(closed)
        results.append(way * (back[leave] / price[target] - 1.0) * 1e4)
        ways.append(way)
        free = closed
    return ExitTrades(
        entry=np.array(entries, dtype=np.int64),
        exit=np.array(exits, dtype=np.int64),
        pnl=np.array(results, dtype=np.float64),
        way=np.array(ways, dtype=np.float64),
        late=int(late),
        dropped=dropped,
        unresolved=unresolved,
    )


# {
#   "責務": {"by_side": "約定を、格子の範囲に絞って向きごとの(時刻, 価格)に分ける"},
#   "引数": {"trades": "(時刻ミリ秒の昇順, 価格, 向き)", "start_s": "最初の秒", "count": "秒数"},
#   "戻り値": {"found": "向きから(時刻, 価格)への対応"}
# }
def by_side(
    trades: tuple[np.ndarray, np.ndarray, np.ndarray], start_s: int, count: int
) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    t_ms, price, side = trades
    inside = (t_ms >= start_s * 1000) & (t_ms < (start_s + count) * 1000)
    found = {}
    for sign in (1, -1):
        pick = inside & (side == sign)
        found[sign] = (t_ms[pick], price[pick])
    return found


# {
#   "責務": {"fills_ms": "合図の列を、遅れの後の最初の約定で建てて返す"},
#   "処理": [
#     "合図の秒の終わりを、合図が分かる時刻とする",
#     "その時刻に遅れを足した後の、最初の同じ向きの約定で建てる",
#     "建てた秒から保有秒の後に、同じ遅れを足して、反対の向きの約定で返す",
#     "建てるか返す約定が上限の秒を超えて無い合図は捨てる。建玉がある間の合図も捨てる"
#   ],
#   "引数": {
#     "index": "合図の秒の番号", "direction": "向き", "sides": "by_side の結果",
#     "start_s": "最初の秒", "count": "秒数", "hold": "保有の秒数",
#     "latency_ms": "遅れ(ミリ秒)", "max_wait": "約定を待つ上限の秒数"
#   },
#   "戻り値": ["建てた秒の番号", "損益(bp)"]
# }
def fills_ms_detail(
    index: np.ndarray,
    direction: np.ndarray,
    sides: dict[int, tuple[np.ndarray, np.ndarray]],
    start_s: int,
    count: int,
    hold: int,
    latency_ms: int,
    max_wait: int,
    exclusive: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    # 目標の時刻の後の最初の約定。上限より後か、無ければNone
    def fill(sign: int, target: int) -> tuple[int, float] | None:
        times, values = sides[sign]
        at = int(np.searchsorted(times, target))
        if at == times.size:
            return None
        second = int(times[at]) // 1000 - start_s
        if second - (target // 1000 - start_s) > max_wait or not values[at] > 0:
            return None
        return second, float(values[at])

    entries, results, signals_at = [], [], []
    free = -1
    for second, way in zip(index.tolist(), direction.tolist(), strict=True):
        if exclusive and second < free:
            continue
        if second + 1 >= count:
            break
        way = int(way)
        opened = fill(way, (start_s + second + 1) * 1000 + latency_ms)
        if opened is None:
            continue
        leave = opened[0] + hold
        if leave >= count:
            break
        closed = fill(-way, (start_s + leave) * 1000 + latency_ms)
        if closed is None:
            continue
        entries.append(opened[0])
        signals_at.append(second)
        results.append(way * (closed[1] / opened[1] - 1.0) * 1e4)
        free = closed[0]
    return (
        np.array(entries, dtype=np.int64),
        np.array(results, dtype=np.float64),
        np.array(signals_at, dtype=np.int64),
    )


# {
#   "責務": {"fills_ms": "fills_ms_detail の、建てた秒と損益だけを返す形"},
#   "引数": {"*args": "fills_ms_detail と同じ"},
#   "戻り値": ["建てた秒の番号", "損益(bp)"]
# }
def fills_ms(*args, **kwargs) -> tuple[np.ndarray, np.ndarray]:
    entries, results, _ = fills_ms_detail(*args, **kwargs)
    return entries, results


# {
#   "責務": {"run_ms": "1つの条件の合図を作り、ミリ秒の遅れで建てて返す"},
#   "引数": {
#     "lead_yen": "先行側の円の価格(秒)", "follow": "追随側のBook(中値に使う)",
#     "trades": "追随側の約定(時刻ミリ秒の昇順、価格、向き)", "start_s": "格子の最初の秒",
#     "lookback": "平均の秒数", "threshold": "偏差の閾値(bp)", "hold": "保有の秒数",
#     "latency_ms": "遅れ(ミリ秒)", "max_wait": "約定を待つ上限の秒数"
#   },
#   "戻り値": ["建てた秒の番号", "損益(bp)"],
#   "補足": ["遅れ0は、run の遅れ1と同じ結果になります"]
# }
def run_ms(
    lead_yen: np.ndarray,
    follow: Book,
    trades: tuple[np.ndarray, np.ndarray, np.ndarray],
    start_s: int,
    lookback: int,
    threshold: float,
    hold: int,
    latency_ms: int,
    max_wait: int,
) -> tuple[np.ndarray, np.ndarray]:
    count = follow.mid.size
    index, direction = signals(lead_yen, follow.mid, lookback, threshold)
    sides = by_side(trades, start_s, count)
    return fills_ms(index, direction, sides, start_s, count, hold, latency_ms, max_wait)


# {
#   "責務": {"usdjpy_by_second": "1分足の終値を、足が閉じた次の分から使う秒の格子にする"},
#   "引数": {
#     "minute_ms": "足の始まりの時刻(昇順)", "close": "終値", "start_s": "格子の最初の秒",
#     "count": "格子の秒数"
#   },
#   "戻り値": {"found": "秒ごとの米ドル円。使える足が無ければNaN"}
# }
def usdjpy_by_second(
    minute_ms: np.ndarray, close: np.ndarray, start_s: int, count: int
) -> np.ndarray:
    seconds = start_s + np.arange(count, dtype=np.int64)
    usable = minute_ms // 1000 + 60
    at = np.searchsorted(usable, seconds, side="right") - 1
    return np.where(at >= 0, close[np.maximum(at, 0)], np.nan)


# {
#   "責務": {"one_at_a_time": "建玉がある間に始まる取引を除く"},
#   "引数": {"entry": "入りの時刻", "leave": "出の時刻"},
#   "戻り値": {"keep": "残す取引の真偽(元の並び)"}
# }
def one_at_a_time(entry: np.ndarray, leave: np.ndarray) -> np.ndarray:
    keep = np.zeros(entry.size, dtype=bool)
    free = -np.inf
    for i in np.argsort(entry, kind="stable"):
        if entry[i] >= free:
            keep[i] = True
            free = leave[i]
    return keep


# {
#   "責務": {"standing_book": "受け取った最良の気配の記録から、秒ごとに約定できる価格の格子を作る"},
#   "処理": [
#     "各秒の始まりまでに受けた最後の気配を、その秒に送る注文の約定の価格にする",
#     "指定より古い気配と、最良の数量が建玉の金額に足りない側は使わない",
#     "合図の中値は、各秒の終わりまでに受けた最後の気配から作る"
#   ],
#   "引数": {
#     "recv_ms": "受け取った時刻(昇順)", "bid": "買値", "bid_size": "買値の数量",
#     "ask": "売値", "ask_size": "売値の数量", "start_s": "格子の最初の秒", "count": "秒数",
#     "max_age_s": "使ってよい古さ(秒)", "notional": "建玉の金額(価格と同じ通貨)"
#   },
#   "戻り値": {"found": "Book"}
# }
def standing_book(
    recv_ms: np.ndarray,
    bid: np.ndarray,
    bid_size: np.ndarray,
    ask: np.ndarray,
    ask_size: np.ndarray,
    start_s: int,
    count: int,
    max_age_s: int,
    notional: float,
) -> Book:
    opens = (start_s + np.arange(count, dtype=np.int64)) * 1000

    # 指定の時刻までに受けた最後の気配の位置。古すぎれば-1
    def latest(times: np.ndarray) -> np.ndarray:
        at = np.searchsorted(recv_ms, times, side="right") - 1
        fresh = (at >= 0) & (times - recv_ms[np.maximum(at, 0)] <= max_age_s * 1000)
        return np.where(fresh, at, -1)

    sent, closed = latest(opens), latest(opens + 999)
    pick = np.maximum(sent, 0)
    buy = np.where((sent >= 0) & (ask[pick] * ask_size[pick] >= notional), ask[pick], np.nan)
    sell = np.where((sent >= 0) & (bid[pick] * bid_size[pick] >= notional), bid[pick], np.nan)
    end = np.maximum(closed, 0)
    mid = np.where(closed >= 0, (bid[end] + ask[end]) / 2, np.nan)
    return Book(buy, sell, mid, next_valid(buy), next_valid(sell))
