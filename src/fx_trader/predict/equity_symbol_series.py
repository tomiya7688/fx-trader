# ruff: noqa: E501  (JSON風コメントは日本語の長い文を含むため、行の長さの検査を外す)
"""株・ETFの銘柄ごとの日次の円の列を、登録済みの版(trade_equity_daily)の規則のまま作ります。

規則は predict/trend_equity_trade.py の simulate_book と、scripts/research/trend_equity_daily_run.py の
run_market と同じです。違うのは、候補を1銘柄だけにして、その銘柄の取引の損益を日ごとに並べる点です。
  - 予想の型・手法・パラメーターは config/trend_duration.toml の版の値をそのまま使う（数値は変えない）。
  - 単元は分割の比で直す（predict/equity_units.py）。買えない銘柄は空の列にせず、理由つきで判定できないにする。
  - 読むのは保留期間の始め(CUTOFF_DAY)より前だけ。終わりがそれより後なら拒否する。
  - 日の番号は UTC の日（1970-01-01 からの日数）。列の日付は暦の日付（YYYY-MM-DD）で書く。
設計: docs/features/symbol-promotion.md
"""

from __future__ import annotations

import csv
import datetime as dt
import math
import sqlite3
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from fx_trader.predict.equity_units import lot_units_by_day
from fx_trader.predict.trend_duration import TrendConfig
from fx_trader.predict.trend_equity_trade import (
    Panel,
    SymbolBars,
    build_panel,
    daily_book,
    simulate_book,
)

# 保留期間の始め。これより後(この日を含む)は読まない（設計書の保留期間と同じ）
CUTOFF_DAY = "2026-08-29"
EPOCH_ORDINAL = dt.date(1970, 1, 1).toordinal()
STATUS_OK = "ok"
STATUS_UNJUDGED = "判定できない"


# {
#   "責務": {"SymbolSeries": "1銘柄の日次の円の列か、判定できない理由を持つ"},
#   "フィールド": {
#     "symbol": "銘柄",
#     "status": "ok（列がある）か 判定できない",
#     "reason": "判定できない時の理由。ok の時は空の文字",
#     "days": "列の日付（YYYY-MM-DD）。判定できない時は空",
#     "yen": "日ごとの費用の後の円。days と同じ長さ",
#     "trades": "決済した取引の件数"
#   }
# }
@dataclass(frozen=True)
class SymbolSeries:
    symbol: str
    status: str
    reason: str
    days: tuple[str, ...]
    yen: np.ndarray
    trades: int


# {
#   "責務": {"to_day_number": "ISO の日付を、UTC の日の番号（1970-01-01 からの日数）にする"},
#   "引数": {"day": "YYYY-MM-DD"},
#   "戻り値": {"n": "日の番号"}
# }
def to_day_number(day: str) -> int:
    return dt.date.fromisoformat(day).toordinal() - EPOCH_ORDINAL


# {
#   "責務": {"day_to_iso": "UTC の日の番号を、ISO の日付の文字にする"},
#   "引数": {"n": "日の番号"},
#   "戻り値": {"day": "YYYY-MM-DD"}
# }
def day_to_iso(n: int) -> str:
    return dt.date.fromordinal(int(n) + EPOCH_ORDINAL).isoformat()


# {
#   "責務": {"round_trip_cost": "市場の設定から往復の費用の割合を求める"},
#   "処理": ["片道の手数料×2と、片道の為替×2と、スプレッド(往復で1回分)を足す（equity_daily_run と同じ式）"],
#   "引数": {"market": "[equity_daily.markets.<市場>] の設定"},
#   "戻り値": {"cost": "往復の費用（価格に対する割合）"}
# }
def round_trip_cost(market: Mapping) -> float:
    return 2 * market["fee_per_side"] + 2 * market["fx_per_side"] + market["spread_rate"]


# {
#   "責務": {"load_bars": "yahoo_aux.sqlite3 から、1銘柄の日足を読み取り専用で読む（保留期間より前だけ）"},
#   "処理": [
#     "終わりが保留期間の始めより後なら、読まずに ValueError にする",
#     "source が yahoo_1d の1分足の日足を、始めから終わりの前まで読む",
#     "日の番号にして SymbolBars で返す"
#   ],
#   "引数": {"db": "yahoo_aux.sqlite3 のパス", "symbol": "銘柄", "start": "読み始め(YYYY-MM-DD)", "end": "読む最後の日の次の日(YYYY-MM-DD)"},
#   "戻り値": {"bars": "銘柄の日足"},
#   "エラー": {"ValueError": "終わりが保留期間の始めより後"}
# }
def load_bars(db: Path, symbol: str, start: str, end: str) -> SymbolBars:
    if end > CUTOFF_DAY:
        raise ValueError(f"保留期間({CUTOFF_DAY}以降)は読みません: end={end}")
    con = sqlite3.connect(f"file:{Path(db).as_posix()}?mode=ro", uri=True)
    try:
        rows = con.execute(
            "SELECT start_ms, open, close FROM bars WHERE source='yahoo_1d' AND symbol=? "
            "AND timeframe='1m' AND price_type='trade' AND start_ms>=? AND start_ms<? ORDER BY start_ms",
            (symbol, _ms(start), _ms(end)),
        ).fetchall()
    finally:
        con.close()
    days = np.array(
        [
            dt.datetime.fromtimestamp(row[0] / 1000, dt.UTC).toordinal() - EPOCH_ORDINAL
            for row in rows
        ],
        dtype=np.int64,
    )
    opens = np.array([float(row[1]) for row in rows], dtype=float)
    closes = np.array([float(row[2]) for row in rows], dtype=float)
    return SymbolBars(days=days, opens=opens, closes=closes)


# {
#   "責務": {"_ms": "日付文字列をUTCの0時のミリ秒にする"},
#   "引数": {"day": "YYYY-MM-DD"},
#   "戻り値": {"ms": "UTCのミリ秒"}
# }
def _ms(day: str) -> int:
    parsed = dt.datetime.strptime(day, "%Y-%m-%d").replace(tzinfo=dt.UTC)
    return int(parsed.timestamp() * 1000)


# {
#   "責務": {"load_usdjpy": "external.sqlite3 の FRED の円/ドルを読み取り専用で読み、end より前だけ返す"},
#   "処理": ["DEXJPUS を日付順に読み、end より前の値だけ返す"],
#   "引数": {"db": "external.sqlite3 のパス", "end": "読む最後の日の次の日"},
#   "戻り値": {"fx": "(日付の一覧, 円/ドルの配列)"}
# }
def load_usdjpy(db: Path, end: str) -> tuple[list[str], np.ndarray]:
    con = sqlite3.connect(f"file:{Path(db).as_posix()}?mode=ro", uri=True)
    try:
        rows = con.execute(
            "SELECT date, value FROM series WHERE source='fred' AND series_id='DEXJPUS' AND date<? ORDER BY date",
            (end,),
        ).fetchall()
    finally:
        con.close()
    return [row[0] for row in rows], np.array([float(row[1]) for row in rows], dtype=float)


# {
#   "責務": {"fx_on_days": "為替の日付と値から、指定の日の番号ごとに、その日以前で最後の値を返す"},
#   "処理": ["為替の日付を日の番号にし、指定の日の番号で二分探索して直前の値を取る"],
#   "引数": {"fx_days": "為替の日付のリスト", "fx_vals": "為替の値", "days": "求める日の番号の配列"},
#   "戻り値": {"fx": "日ごとの円/ドル（前の値がない日は NaN）"}
# }
def fx_on_days(fx_days: Sequence[str], fx_vals: np.ndarray, days: np.ndarray) -> np.ndarray:
    fd = np.array([to_day_number(d) for d in fx_days], dtype=np.int64)
    idx = np.searchsorted(fd, days, side="right") - 1
    out = np.full(len(days), np.nan)
    ok = idx >= 0
    out[ok] = fx_vals[idx[ok]]
    return out


# {
#   "責務": {"_first_valid": "寄値が有限な最初の位置を返す"},
#   "引数": {"values": "寄値の列（和集合の軸）"},
#   "戻り値": {"i": "最初の位置（無い時は長さ）"}
# }
def _first_valid(values: np.ndarray) -> int:
    ok = np.flatnonzero(np.isfinite(values))
    return int(ok[0]) if ok.size else len(values)


# {
#   "責務": {"_unbuyable_reason": "1単元の代金が、どの日も元手を超えるか、寄値が無い時に理由を返す"},
#   "処理": [
#     "寄値×為替×単元を日ごとに出し、有限な値を集める",
#     "有限な値が無ければ寄値が無い理由、全部が元手を超えるなら単元が買えない理由を返す"
#   ],
#   "引数": {"unit_yen": "日ごとの1単元の代金（円）", "pot": "元手(円)"},
#   "戻り値": {"reason": "理由の文。買える時は空の文字"}
# }
def _unbuyable_reason(unit_yen: np.ndarray, pot: float) -> str:
    finite = unit_yen[np.isfinite(unit_yen) & (unit_yen > 0)]
    if finite.size == 0:
        return "寄値が無い（1単元の代金を出せる日がない）"
    if bool(np.all(finite > pot)):
        return f"単元が買えない（1単元の代金が元手{pot:.0f}円を超える日しかない）"
    return ""


# {
#   "責務": {"symbol_series": "市場の銘柄ごとに、版の規則で候補を1銘柄だけにして、日ごとの費用の後の円の列を作る"},
#   "処理": [
#     "版2（枠の版）は未対応として断る",
#     "市場の全銘柄で判断の表を作る（版の信号は市場の全銘柄から作るため、列を変えない）",
#     "銘柄ごとに、単位が未確認なら判定できないにし、1単元が買えないなら理由を付ける",
#     "買える銘柄は、判断の表をその銘柄だけにして simulate_book を元手で回し、決済の日ごとに費用の後の円を並べる"
#   ],
#   "引数": {
#     "market": "市場の設定（lot、通貨、手数料など）", "bars": "銘柄 → SymbolBars",
#     "fx_by_day": "和集合の軸の日の番号 → 円/通貨", "tcfg": "流れの固定値",
#     "tv": "[trade_equity_daily] の版の設定", "pot": "元手(円)",
#     "split_events": "銘柄 → (分割の日の番号, 比) の列。無ければ None",
#     "split_unresolved": "単位が未確認の銘柄。無ければ None",
#     "unit_factors": "銘柄 → 調整の倍率（保存価格が調整された銘柄の、実際の1単位の株数）。無ければ None",
#     "lot_overrides": "銘柄 → 単元の上書き（口数。倍率を掛ける前）。無ければ None（市場の単元のまま）"
#   },
#   "戻り値": {"out": "銘柄 → SymbolSeries（設定の順）"},
#   "副作用": [],
#   "エラー": {"ValueError": "版2（slots）の設定、または銘柄が無い"}
# }
def symbol_series(
    market: Mapping,
    bars: Mapping[str, SymbolBars],
    fx_by_day: Callable[[np.ndarray], np.ndarray],
    tcfg: TrendConfig,
    tv: Mapping,
    pot: float,
    split_events: Mapping[str, Sequence[tuple[int, float]]] | None = None,
    split_unresolved: Sequence[str] | None = None,
    unit_factors: Mapping[str, float] | None = None,
    lot_overrides: Mapping[str, float] | None = None,
) -> dict[str, SymbolSeries]:
    if "slots" in tv:
        raise ValueError("版2（枠の版）の銘柄別の列は未対応です")
    if not bars:
        raise ValueError("銘柄が1つもありません")
    rt = round_trip_cost(market)
    panel: Panel = build_panel(dict(bars), tcfg, tv["min_ref"], rt * 1e4)
    fx = np.asarray(fx_by_day(panel.days), dtype=float)
    start = max(_first_valid(panel.opens[s]) for s in bars)
    n_days = len(panel.days) - start
    days_iso = tuple(day_to_iso(int(d)) for d in panel.days[start:])
    events = split_events or {}
    unresolved = set(split_unresolved or [])
    factors = unit_factors or {}
    overrides = {k: float(v) for k, v in (lot_overrides or {}).items()}
    base = float(market["lot"])
    out: dict[str, SymbolSeries] = {}
    for s in bars:
        if s in unresolved:
            out[s] = SymbolSeries(
                s,
                STATUS_UNJUDGED,
                "分割の比が未確認（保留期間に分割があり、単位が確定しない）",
                (),
                np.zeros(0),
                0,
            )
            continue
        lot = lot_units_by_day(
            panel.days, base, s, overrides, events.get(s, []), factors.get(s, 1.0)
        )
        unit_yen = panel.opens[s][start:] * fx[start:] * lot[start:]
        reason = _unbuyable_reason(unit_yen, pot)
        if reason:
            out[s] = SymbolSeries(s, STATUS_UNJUDGED, reason, (), np.zeros(0), 0)
            continue
        # 版の判断の表は市場の全銘柄から作る。候補を s だけにして、その銘柄の取引だけを数える
        solo = replace(panel, symbols=(s,))
        trades = simulate_book(solo, {s: lot}, pot, fx, rt, start=start, stats=None)
        yen = daily_book(trades, start, n_days)
        out[s] = SymbolSeries(s, STATUS_OK, "", days_iso, yen, len(trades))
    return out


# {
#   "責務": {"write_rows_csv": "日付と円の列を、為替の列と同じ形式(date,yen)のCSVに新規作成で書く"},
#   "処理": ["見出し date,yen を書き、日付(YYYY-MM-DD)と円を1行ずつ書く。既存ファイルは上書きしない"],
#   "引数": {"path": "書き先のCSV", "days": "日付(YYYY-MM-DD)の列", "yen": "円の列"},
#   "戻り値": [],
#   "副作用": ["ファイルを新規に作る"],
#   "エラー": {"FileExistsError": "書き先が既にある時"}
# }
def write_rows_csv(path: Path, days: Sequence[str], yen: Sequence[float]) -> None:
    if len(days) != len(yen):
        raise ValueError("日付と円の数が違います")
    with Path(path).open("x", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["date", "yen"])
        for day, value in zip(days, yen, strict=True):
            if not math.isfinite(float(value)):
                raise ValueError(f"円が有限ではありません: {day}")
            writer.writerow([day, repr(float(value))])
