"""株・ETFの日足で、流れの取引（費用の門、版1）を1口座で模擬する部品。

確かめること:
- 判断は日tの引けまでの情報だけで行い、t より後の足を書き換えても、t までに建てた取引は変わらない
- 1口座（市場ごと）では同時に建てるのは1銘柄まで。元手の全額を超えて建てない（レバレッジなし）
- 単元（最小数量）の代金が元手に届かない時は建てず、件数を数える
- 帰無（同じ銘柄・向き・保有のまま日をずらした取引）は向きと保有を保ち、買えない取引は落として数える
- 買って持つだけは、開始日の寄りで買い、最後の日の引けで売る（費用は往復で1回）

設計: docs/features/trend-duration.md（株・ETFの日足の節）。条件: config/trend_duration.toml の [trade_equity_daily]。
この部品は価格と為替の列だけを読みます。設定（費用・単元）と読み込みは呼び出し側（scripts/research/trend_equity_daily_run.py）が行います。
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace

import numpy as np

from fx_trader.predict.trend_duration import TrendConfig, direction_and_age
from fx_trader.predict.trend_trade import (
    MS_PER_DAY,
    completed_pool,
    expected_bp_table,
    holds_for_symbol,
)


# {
#   "責務": {"SymbolBars": "1銘柄の日足（日の番号、寄値、終値）を持つ。日の番号は UTC の日（1970-01-01 からの日数）"},
#   "フィールド": {
#     "days": "日の番号(int64、昇順)", "opens": "寄値", "closes": "終値（days と同じ長さ）"
#   }
# }
@dataclass(frozen=True)
class SymbolBars:
    days: np.ndarray
    opens: np.ndarray
    closes: np.ndarray


# {
#   "責務": {"Panel": "同じ市場の銘柄を、日の和集合の軸に揃えた判断の表を持つ。無い日は NaN（向きは 0）"},
#   "フィールド": {
#     "symbols": "銘柄の並び（設定の順。余白が同じ時の選び方に使う）",
#     "days": "日の番号の和集合（昇順）", "opens": "銘柄 → 寄値", "closes": "銘柄 → 終値",
#     "direction": "銘柄 → 日ごとの向き（1 買い、-1 売り、0 なし）",
#     "hold": "銘柄 → 日ごとの保有の本数（基準が無い時は NaN）",
#     "margin": "銘柄 → 日ごとの余白(bp)＝期待の値幅−往復の費用（見積もり無しは NaN）"
#   }
# }
@dataclass(frozen=True)
class Panel:
    symbols: tuple[str, ...]
    days: np.ndarray
    opens: dict[str, np.ndarray]
    closes: dict[str, np.ndarray]
    direction: dict[str, np.ndarray]
    hold: dict[str, np.ndarray]
    margin: dict[str, np.ndarray]


# {
#   "責務": {"EquityTrade": "1件の取引（建てと決済、株数、円の粗い損益・費用・費用の後の円）を持つ"},
#   "フィールド": {
#     "symbol": "銘柄", "entry": "建てた日の番号（和集合の軸の位置）", "exit": "決済した日の位置",
#     "hold": "保有の本数", "shares": "株数（単元の整数倍）", "notional_jpy": "建玉の代金（円）",
#     "gross_jpy": "粗い損益（円）", "cost_jpy": "費用（円）", "net_jpy": "費用の後の円"
#   }
# }
@dataclass(frozen=True)
class EquityTrade:
    symbol: str
    entry: int
    exit: int
    hold: int
    shares: float
    notional_jpy: float
    gross_jpy: float
    cost_jpy: float
    net_jpy: float


# {
#   "責務": {"_to_union": "1銘柄の値（自分の日の軸）を、和集合の軸へ写す。その日が無い時は fill"},
#   "処理": ["自分の軸に同じ日があるかを二分探索で調べ、あれば値を写す"],
#   "引数": {"own_days": "銘柄の日の軸(昇順)", "values": "銘柄の値", "union_days": "和集合の軸", "fill": "無い日の値"},
#   "戻り値": {"out": "和集合の軸の値"}
# }
def _to_union(
    own_days: np.ndarray, values: np.ndarray, union_days: np.ndarray, fill: float
) -> np.ndarray:
    out = np.full(len(union_days), fill, dtype=float)
    if len(own_days) == 0:
        return out
    idx = np.searchsorted(own_days, union_days)
    idx_c = np.minimum(idx, len(own_days) - 1)
    ok = (idx < len(own_days)) & (own_days[idx_c] == union_days)
    out[ok] = np.asarray(values, dtype=float)[idx_c[ok]]
    return out


# {
#   "責務": {"build_panel": "同じ市場の銘柄の日足から、判断の表（向き・保有・余白）を作る。判断は日tまでの情報だけ"},
#   "処理": [
#     "銘柄ごとに、向き・経過・保有（判断日より前に終わった流れの残りの中央値）を出す",
#     "期待の値幅は expected_bp_table で、終わりの次の日が判断日以前に確定した流れだけから出す",
#     "余白 = 期待の値幅 − 往復の費用(bp)。見積もり無しは NaN のまま残す",
#     "各銘柄の結果を、日の和集合の軸へ写す"
#   ],
#   "引数": {
#     "bars": "銘柄 → SymbolBars（設定の順）", "cfg": "流れの固定値（日足の形）",
#     "min_ref": "期待の値幅の最小の参照数", "cost_bp": "往復の費用(bp)"
#   },
#   "戻り値": {"panel": "Panel"},
#   "エラー": ["銘柄が1つも無い時は ValueError"]
# }
def build_panel(
    bars: dict[str, SymbolBars], cfg: TrendConfig, min_ref: int, cost_bp: float
) -> Panel:
    if not bars:
        raise ValueError("銘柄が1つもありません")
    syms = tuple(bars)
    t_ms = {s: b.days.astype(np.int64) * MS_PER_DAY for s, b in bars.items()}
    closes = {s: np.asarray(b.closes, dtype=float) for s, b in bars.items()}
    opens = {s: np.asarray(b.opens, dtype=float) for s, b in bars.items()}
    pool = completed_pool(closes, t_ms, cfg)
    dirs: dict[str, np.ndarray] = {}
    ages: dict[str, np.ndarray] = {}
    holds: dict[str, np.ndarray] = {}
    for s in syms:
        d, a = direction_and_age(closes[s], cfg)
        dirs[s], ages[s] = d, a
        holds[s] = holds_for_symbol(d, a, t_ms[s], pool, "age", 0)
    cfg_ref = replace(cfg, min_ref=min_ref)
    expected = expected_bp_table(closes, opens, t_ms, dirs, ages, cfg_ref)
    union = np.unique(np.concatenate([b.days.astype(np.int64) for b in bars.values()]))
    out_open, out_close, out_dir, out_hold, out_margin = {}, {}, {}, {}, {}
    for s in syms:
        own = bars[s].days.astype(np.int64)
        out_open[s] = _to_union(own, opens[s], union, np.nan)
        out_close[s] = _to_union(own, closes[s], union, np.nan)
        out_dir[s] = _to_union(own, dirs[s], union, 0.0)
        out_hold[s] = _to_union(own, holds[s], union, np.nan)
        out_margin[s] = _to_union(own, expected[s] - cost_bp, union, np.nan)
    return Panel(syms, union, out_open, out_close, out_dir, out_hold, out_margin)


# {
#   "責務": {"_count": "件数の辞書に1つ足す（辞書が無ければ何もしない）"},
#   "引数": {"stats": "件数の辞書またはNone", "key": "数える項目"},
#   "戻り値": []
# }
def _count(stats: dict | None, key: str) -> None:
    if stats is not None:
        stats[key] = stats.get(key, 0) + 1


# {
#   "責務": {"_lots": "元手と円建ての1株の価格から、買える単元の数を出す（買えなければ0）"},
#   "処理": ["元手 ÷ (1株の円建ての価格 × 単元の株数) を切り下げる"],
#   "引数": {"pot": "元手（円）", "price_jpy": "1株の円建ての価格", "lot": "単元の株数"},
#   "戻り値": {"lots": "買える単元の数（0以上の整数）"}
# }
def _lots(pot: float, price_jpy: float, lot: float) -> int:
    if not np.isfinite(price_jpy) or price_jpy <= 0:
        return 0
    return int(np.floor(pot / (price_jpy * lot)))


# {
#   "責務": {"_unit_at": "銘柄の、建てる日の最小数量（調整後の株数）を返す"},
#   "処理": [
#     "単位が銘柄ごとの辞書なら銘柄の値を取り、そうでなければ全銘柄共通の値とする",
#     "日ごとの配列なら、その日の値を返す。スカラーなら全日同じ値"
#   ],
#   "引数": {
#     "unit": "スカラー、または銘柄 → 数値か日ごとの配列の辞書",
#     "symbol": "銘柄(スカラーの時は使わない)",
#     "index": "建てる日の位置"
#   },
#   "戻り値": {"value": "その日の最小数量（株）"},
#   "補足": ["分割の前は、調整後の株数で比の分だけ多い（equity_units.min_unit_by_day）"]
# }
def _unit_at(unit: object, symbol: str | None, index: int) -> float:
    value = unit[symbol] if isinstance(unit, Mapping) else unit
    if isinstance(value, np.ndarray):
        return float(value[index])
    return float(value)


# {
#   "責務": {"simulate_book": "1市場の口座で、日の順に判断し、買いのみ・同時1銘柄・レバレッジなしで取引を作る"},
#   "処理": [
#     "判断日 t で、向きが 1（買い）・保有が有限・余白が 0 より大きい銘柄の中から、余白が最大の1銘柄を選ぶ（同じ余白は設定の順）",
#     "保有の本数を四捨五入して1以上にする。建ては t+1 の寄り、決済は t+1+保有 の寄り",
#     "建値の円建ては判断日 t の為替、決済の円建ては決済の前日の為替（寄りより前に分かる値）",
#     "単元が元手に届かない時は建てず、件数を数える。建玉は元手を超えない",
#     "決済の日から判断を続ける（決済の後に次の候補を見る）"
#   ],
#   "引数": {
#     "panel": "判断の表", "lot": "銘柄 → 単元の株数（日ごとの配列も可。分割の前の日は分割の比を反映した値）", "pot": "口座の元手（円）",
#     "fx": "日ごとの円/通貨（円建ては 1.0）", "rt_cost": "往復の費用の割合（価格に対する）",
#     "start": "判断を始める日の位置", "stats": "件数の辞書（None なら数えない）"
#   },
#   "戻り値": {"trades": "EquityTrade の列（費用の後の円まで作る）"}
# }
def simulate_book(
    panel: Panel,
    lot: dict[str, float | np.ndarray],
    pot: float,
    fx: np.ndarray,
    rt_cost: float,
    start: int,
    stats: dict | None = None,
) -> list[EquityTrade]:
    n = len(panel.days)
    trades: list[EquityTrade] = []
    t = start
    while t < n - 1:
        best: str | None = None
        best_margin = -np.inf
        for s in panel.symbols:
            m = panel.margin[s][t]
            if panel.direction[s][t] != 1 or not np.isfinite(panel.hold[s][t]):
                continue
            if not (np.isfinite(m) and m > 0):
                continue
            if m > best_margin:
                best, best_margin = s, float(m)
        if best is None:
            t += 1
            continue
        _count(stats, "候補の日")
        bars = max(1, int(np.floor(panel.hold[best][t] + 0.5)))
        e, x = t + 1, t + 1 + bars
        if x >= n:
            _count(stats, "決済が読めない")
            break
        op_e, op_x = panel.opens[best][e], panel.opens[best][x]
        if not (np.isfinite(op_e) and np.isfinite(op_x)):
            _count(stats, "寄値が無い")
            t += 1
            continue
        price_jpy = float(op_e * fx[t])
        unit_e = _unit_at(lot, best, e)
        lots = _lots(pot, price_jpy, unit_e)
        if lots < 1:
            _count(stats, "単元が買えない")
            t += 1
            continue
        shares = lots * unit_e
        notional = shares * price_jpy
        gross = shares * float(op_x) * float(fx[x - 1]) - notional
        cost = notional * rt_cost
        trades.append(
            EquityTrade(
                symbol=best,
                entry=e,
                exit=x,
                hold=bars,
                shares=shares,
                notional_jpy=notional,
                gross_jpy=gross,
                cost_jpy=cost,
                net_jpy=gross - cost,
            )
        )
        _count(stats, "取引")
        t = x
    return trades


# {
#   "責務": {"shifted_book": "取引を同じ銘柄・保有のまま shift 日後ろへずらし、帰無の取引を作る（費用は同じ式で作り直す）"},
#   "処理": [
#     "建てる日と決済の日を shift 日ずらす。決済が表の外、または寄値が無い時は落とす",
#     "単元が元手に届かない時は落とす（ずらした先の為替で判定）",
#     "株数・代金・費用は、ずらした先で simulate_book と同じ式で作る"
#   ],
#   "引数": {
#     "trades": "元の取引", "panel": "判断の表", "lot": "銘柄 → 単元の株数（日ごとの配列も可。分割の前の日は分割の比を反映した値）", "pot": "元手（円）",
#     "fx": "日ごとの円/通貨", "rt_cost": "往復の費用の割合", "shift": "ずらす日数（正）"
#   },
#   "戻り値": {"moved": "ずらした取引の列", "dropped": "落とした件数"}
# }
def shifted_book(
    trades: list[EquityTrade],
    panel: Panel,
    lot: dict[str, float | np.ndarray],
    pot: float,
    fx: np.ndarray,
    rt_cost: float,
    shift: int,
) -> tuple[list[EquityTrade], int]:
    n = len(panel.days)
    moved: list[EquityTrade] = []
    dropped = 0
    for tr in trades:
        e, x = tr.entry + shift, tr.exit + shift
        if x >= n:
            dropped += 1
            continue
        op_e, op_x = panel.opens[tr.symbol][e], panel.opens[tr.symbol][x]
        if not (np.isfinite(op_e) and np.isfinite(op_x)):
            dropped += 1
            continue
        price_jpy = float(op_e * fx[e - 1])
        unit_e = _unit_at(lot, tr.symbol, e)
        lots = _lots(pot, price_jpy, unit_e)
        if lots < 1:
            dropped += 1
            continue
        shares = lots * unit_e
        notional = shares * price_jpy
        gross = shares * float(op_x) * float(fx[x - 1]) - notional
        cost = notional * rt_cost
        moved.append(
            EquityTrade(
                symbol=tr.symbol,
                entry=e,
                exit=x,
                hold=tr.hold,
                shares=shares,
                notional_jpy=notional,
                gross_jpy=gross,
                cost_jpy=cost,
                net_jpy=gross - cost,
            )
        )
    return moved, dropped


# {
#   "責務": {"daily_book": "取引の費用の後の円を、決済の日ごとの列にする（取引の無い日は0）"},
#   "処理": ["決済の位置を、start からの日の番号にして足す。範囲の外は無視する"],
#   "引数": {"trades": "取引の列", "start": "列の最初の日の位置", "n_days": "列の長さ"},
#   "戻り値": {"daily": "日ごとの費用の後の円の列"}
# }
def daily_book(trades: list[EquityTrade], start: int, n_days: int) -> np.ndarray:
    out = np.zeros(n_days)
    for tr in trades:
        i = tr.exit - start
        if 0 <= i < n_days:
            out[i] += tr.net_jpy
    return out


# {
#   "責務": {"_ffill": "NaN を直前の有限な値で埋める（先頭の NaN は残す）"},
#   "引数": {"values": "値の列"},
#   "戻り値": {"out": "埋めた列"}
# }
def _ffill(values: np.ndarray) -> np.ndarray:
    idx = np.where(np.isfinite(values), np.arange(len(values)), 0)
    idx = np.maximum.accumulate(idx)
    out = values[idx].astype(float)
    out[~np.isfinite(values) & (np.arange(len(values)) < np.argmax(np.isfinite(values)))] = np.nan
    return out


# {
#   "責務": {"buy_and_hold_daily": "同じ期間に、開始日の寄りで単元が買える銘柄を元手で均等に割って買い、最後の日の引けで売る場合の日ごとの損益を作る"},
#   "処理": [
#     "開始日に寄値がある銘柄から、元手を銘柄数で均等に割っても1単元が買えない銘柄を外す（残りが無くなるまで繰り返す）",
#     "残った銘柄は元手を均等に割り、単元で切り下げて株数を決める。往復の費用は建ての代金に対して1回かける",
#     "日ごとの損益は時価（終値×為替×株数）の変化。開始日は建ての代金と費用を引く"
#   ],
#   "引数": {
#     "panel": "判断の表", "lot": "銘柄 → 単元の株数（日ごとの配列も可。分割の前の日は分割の比を反映した値）", "pot": "元手（円）",
#     "fx": "日ごとの円/通貨", "rt_cost": "往復の費用の割合", "start": "開始日の位置"
#   },
#   "戻り値": {"daily": "開始日から最後の日までの日ごとの損益の列（円）"}
# }
def buy_and_hold_daily(
    panel: Panel,
    lot: dict[str, float | np.ndarray],
    pot: float,
    fx: np.ndarray,
    rt_cost: float,
    start: int,
) -> np.ndarray:
    n_days = len(panel.days) - start
    out = np.zeros(n_days)
    cand = [s for s in panel.symbols if np.isfinite(panel.opens[s][start])]
    while cand:
        alloc = pot / len(cand)
        ok = [
            s
            for s in cand
            if _lots(alloc, float(panel.opens[s][start] * fx[start]), _unit_at(lot, s, start)) >= 1
        ]
        if len(ok) == len(cand):
            break
        cand = ok
    if not cand:
        return out
    alloc = pot / len(cand)
    for s in cand:
        price_jpy = float(panel.opens[s][start] * fx[start])
        unit_e = _unit_at(lot, s, start)
        shares = _lots(alloc, price_jpy, unit_e) * unit_e
        notional = shares * price_jpy
        value = shares * _ffill(panel.closes[s][start:]) * fx[start:]
        pnl = np.empty(n_days)
        pnl[0] = value[0] - notional - notional * rt_cost
        pnl[1:] = np.diff(value)
        out += np.nan_to_num(pnl)
    return out


# {
#   "責務": {"simulate_book_slots": "1市場の口座を、固定の枠（元手÷枠数）に分けて、空いている枠へ余白の大きい順に建てる（版2）"},
#   "処理": [
#     "判断日 t ごとに、いま持っている取引（決済が t より後のもの）の数を数え、空き枠を求める",
#     "向きが 1・保有が有限・余白が 0 より大きい銘柄を、余白の大きい順に並べる（同じ余白は設定の順）",
#     "同じ銘柄を既に持つ候補は飛ばす。空き枠の数だけ、寄値で1株単位の株数が1以上買える候補から建てる",
#     "建ては t+1 の寄り、決済は保有の本数だけ後の寄り。建玉は1枠の代金以下",
#     "決済は建てた足から保有の本数だけ後。決済が表の外の候補は飛ばす（件数を数える）"
#   ],
#   "引数": {
#     "panel": "判断の表", "pot": "市場の元手（円）", "slots": "固定の枠数", "fx": "日ごとの円/通貨",
#     "rt_cost": "往復の費用の割合", "start": "判断を始める位置", "unit": "株数の刻み（数値、または銘柄 → 日ごとの配列）",
#     "stats": "件数の辞書（None なら数えない）"
#   },
#   "戻り値": {"trades": "EquityTrade の列（費用の後の円まで作る）"}
# }
def simulate_book_slots(
    panel: Panel,
    pot: float,
    slots: int,
    fx: np.ndarray,
    rt_cost: float,
    start: int,
    unit: float | Mapping[str, float | np.ndarray],
    stats: dict | None = None,
) -> list[EquityTrade]:
    n = len(panel.days)
    slot_pot = pot / slots
    trades: list[EquityTrade] = []
    for t in range(start, n - 1):
        live = [tr for tr in trades if tr.exit > t]
        free = slots - len(live)
        if free <= 0:
            continue
        held = {tr.symbol for tr in live}
        cands: list[tuple[float, str]] = []
        for s in panel.symbols:
            m = panel.margin[s][t]
            if s in held or panel.direction[s][t] != 1 or not np.isfinite(panel.hold[s][t]):
                continue
            if np.isfinite(m) and m > 0:
                cands.append((float(m), s))
        # 余白の大きい順。同じ余白は並びの順（sorted は安定）
        cands.sort(key=lambda c: -c[0])
        for _, s in cands:
            if free <= 0:
                break
            bars = max(1, int(np.floor(panel.hold[s][t] + 0.5)))
            e, x = t + 1, t + 1 + bars
            if x >= n:
                _count(stats, "決済が読めない")
                continue
            op_e, op_x = panel.opens[s][e], panel.opens[s][x]
            if not (np.isfinite(op_e) and np.isfinite(op_x)):
                _count(stats, "寄値が無い")
                continue
            price_jpy = float(op_e * fx[t])
            if not np.isfinite(price_jpy) or price_jpy <= 0:
                _count(stats, "寄値が無い")
                continue
            unit_e = _unit_at(unit, s, e)
            lots = int(np.floor(slot_pot / (price_jpy * unit_e)))
            if lots < 1:
                _count(stats, "単元が買えない")
                continue
            shares = lots * unit_e
            notional = shares * price_jpy
            gross = shares * float(op_x) * float(fx[x - 1]) - notional
            cost = notional * rt_cost
            trades.append(
                EquityTrade(
                    symbol=s,
                    entry=e,
                    exit=x,
                    hold=bars,
                    shares=shares,
                    notional_jpy=notional,
                    gross_jpy=gross,
                    cost_jpy=cost,
                    net_jpy=gross - cost,
                )
            )
            _count(stats, "取引")
            free -= 1
    return trades


# {
#   "責務": {"buy_and_hold_equal_daily": "全銘柄を元手の等配分で1株単位に買い、最後の日の引けで売る場合の日ごとの損益を作る（版2）"},
#   "処理": [
#     "元手を銘柄数で均等に割り、寄値（開始日）と為替で、1株単位の株数を切り下げて求める",
#     "1株も買えない銘柄は0株（残りの現金は遊ばせる）",
#     "往復の費用は建ての代金に対して1回かける。日ごとの損益は時価（終値×為替×株数）の変化"
#   ],
#   "引数": {
#     "panel": "判断の表", "pot": "元手（円）", "fx": "日ごとの円/通貨", "rt_cost": "往復の費用の割合",
#     "start": "開始日の位置", "unit": "株数の刻み（数値、または銘柄 → 日ごとの配列）"
#   },
#   "戻り値": {"daily": "開始日から最後の日までの日ごとの損益の列（円）"}
# }
def buy_and_hold_equal_daily(
    panel: Panel,
    pot: float,
    fx: np.ndarray,
    rt_cost: float,
    start: int,
    unit: float | Mapping[str, float | np.ndarray],
) -> np.ndarray:
    n_days = len(panel.days) - start
    out = np.zeros(n_days)
    alloc = pot / len(panel.symbols)
    for s in panel.symbols:
        if not np.isfinite(panel.opens[s][start]):
            continue
        price_jpy = float(panel.opens[s][start] * fx[start])
        unit_e = _unit_at(unit, s, start)
        lots = int(np.floor(alloc / (price_jpy * unit_e))) if price_jpy > 0 else 0
        if lots < 1:
            continue
        shares = lots * unit_e
        notional = shares * price_jpy
        value = shares * _ffill(panel.closes[s][start:]) * fx[start:]
        pnl = np.empty(n_days)
        pnl[0] = value[0] - notional - notional * rt_cost
        pnl[1:] = np.diff(value)
        out += np.nan_to_num(pnl)
    return out
