# {
#   "責務": {"carry_forward": "ペソ円のキャリー(見送りつき)を前向きに毎日台帳へ記録し集計する"},
#   "補足": [
#     "決まりは config/fx_em_carry.toml と同じです(VIXの80%点、金利差年3%、建玉1倍の買い)",
#     "判断はその日の初めに一度だけ行い、同じ日の行は後から変えません",
#     "損益は前の日に持っていた時だけ、価格の変化と実際のスワップ(付与日数込み)で円にします",
#     "注文は送りません。台帳は仮想の記録です",
#     "設計: docs/features/fx-swaps.md の「前向きの確認の仕組み」"
#   ]
# }
import argparse
import csv
import datetime as dt
import math
import sqlite3
from collections.abc import Callable, Sequence
from contextlib import closing
from dataclasses import asdict, dataclass, fields
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np

from fx_trader.sources.gmo_swaps import SwapRow, fetch_history

SYMBOL = "MXN_JPY"
PRICE_SOURCE = "gmo_fx"
VIX_SOURCE = "yahoo_1d"
VIX_SYMBOL = "^VIX"
# OECDの3か月の金利(FRED)。値は年率の%
RATE_SERIES = {"MXN": "IR3TIB01MXM156N", "JPY": "IR3TIB01JPM156N"}
# 往復の費用(GMOの価格差の実測、ペソ)。持ち替えのたびに半分を引く
ROUND_TRIP_BP = 4.0
DEFAULT_LEDGER = Path("data/carry_forward/mxn_jpy.csv")
_JST = dt.timezone(dt.timedelta(hours=9))
# 今の価格として読む直近の範囲。立会中だけ記録するので、これより古い足は記録の止まりとみなす
_PRICE_LOOKBACK_MS = 3_600_000
_SWAP_UNITS = 10_000
# VIXの最後の確定した日が今日からこの日数より前なら、古いとみなす(連休は4日まで)
VIX_STALE_DAYS = 5
# 月の金利の最後の月初がこの日数より前なら、古いとみなす(公表の遅れは1〜3か月を観測)
RATE_STALE_DAYS = 183
# 前の日のスワップの付与(日本時間の朝6〜7時)が済んだとみなす時刻(時)。これより前は記録しない
_ROLLOVER_DONE_HOUR = 8
# 米国の取引日の足が確定する時刻(UTC)。冬時間の引け16:15に合わせ、夏時間は1時間遅い側
_VIX_CLOSE_UTC = dt.time(21, 15, tzinfo=dt.UTC)


# {
#   "責務": {"decide": "その日の初めに、持つか持たないかを決める"},
#   "処理": [
#     "その日より前のVIXだけを残す",
#     "直前の終値と、その前の window 個の終値の quantile 点を比べる",
#     "金利差が min_diff 未満、欠け、VIXの履歴不足なら持たない"
#   ],
#   "引数": {
#     "day": "判断する日", "vix_dates": "VIXの日付(昇順)", "vix_values": "VIXの終値",
#     "rate_diff": "金利差(年率の割合、前の月の値)。Noneかnanは不明",
#     "window": "比べる営業日の数", "quantile": "見送りの分位点", "min_diff": "持つのに要る金利差"
#   },
#   "戻り値": ["持つならTrue", "理由の短い文"],
#   "補足": [
#     "先の値を使わないため、日付が day 以後のVIXは読みません",
#     "履歴は window の半分超を要します"
#   ]
# }
def decide(
    day: dt.date,
    vix_dates: Sequence[dt.date],
    vix_values: Sequence[float],
    rate_diff: float | None,
    window: int = 252,
    quantile: float = 0.8,
    min_diff: float = 0.03,
) -> tuple[bool, str]:
    prior = np.array(
        [float(v) for d, v in zip(vix_dates, vix_values, strict=True) if d < day], dtype=np.float64
    )
    prior = prior[np.isfinite(prior)]
    if prior.size < 2:
        return False, "VIXがない"
    last = float(prior[-1])
    history = prior[-window - 1 : -1]
    if history.size <= window // 2:
        return False, f"VIXの履歴不足({history.size}日)"
    line = float(np.quantile(history, quantile))
    if last >= line:
        return False, f"VIX高 {last:.2f}>={line:.2f}"
    if rate_diff is None or not math.isfinite(rate_diff):
        return False, "金利差が不明"
    if rate_diff < min_diff:
        return False, f"金利差不足 {rate_diff:.2%}<{min_diff:.0%}"
    return True, f"保有 VIX{last:.2f}<{line:.2f} 金利差{rate_diff:.2%}"


# {
#   "責務": {"confirmed_vix": "取引が終わっていない日のVIXの足を除く"},
#   "処理": ["足の日の21:15 UTCが今以前の行だけを残す"],
#   "引数": {"vix": "(日付の列, 終値の列)", "now_ms": "今の時刻(UTCエポックミリ秒)"},
#   "戻り値": ["日付の列", "終値の列"]
# }
def confirmed_vix(
    vix: tuple[Sequence[dt.date], Sequence[float]], now_ms: int
) -> tuple[list[dt.date], list[float]]:
    now = dt.datetime.fromtimestamp(now_ms / 1000, dt.UTC)
    kept = [
        (d, v)
        for d, v in zip(vix[0], vix[1], strict=True)
        if dt.datetime.combine(d, _VIX_CLOSE_UTC) <= now
    ]
    return [d for d, _ in kept], [v for _, v in kept]


# {
#   "責務": {"input_problem": "判断の材料が欠けているか古い時に、その理由を返す"},
#   "処理": [
#     "確定したVIXのうち今日より前の行が、分位の計算に足りるかを見る",
#     "最後のVIXの日が VIX_STALE_DAYS より前なら古いとする",
#     "金利差が出ること、各通貨の最後の月が RATE_STALE_DAYS 以内であることを見る(rate_ages)"
#   ],
#   "引数": {
#     "day": "判断する日", "now_ms": "今の時刻", "vix": "(日付の列, 終値の列)",
#     "rates": "通貨→(月の日付, 値%)", "window": "VIXの比べる営業日の数"
#   },
#   "戻り値": {"problem": "理由の短い文。問題が無ければNone"},
#   "補足": ["台帳の行は後から変えないため、欠けた材料で『持たない』と記録しないための検査です"]
# }
def input_problem(
    day: dt.date,
    now_ms: int,
    vix: tuple[Sequence[dt.date], Sequence[float]],
    rates: dict[str, tuple[list[dt.date], np.ndarray]],
    window: int = 252,
) -> str | None:
    dates, values = confirmed_vix(vix, now_ms)
    prior = [d for d, v in zip(dates, values, strict=True) if d < day and math.isfinite(v)]
    if len(prior) < 2:
        return "VIXがない"
    if min(len(prior) - 1, window) <= window // 2:
        return f"VIXの履歴不足({len(prior) - 1}日)"
    if (day - prior[-1]).days > VIX_STALE_DAYS:
        return f"VIXが古い(最後 {prior[-1]})"
    if rate_diff_on(rates, day) is None:
        return "金利差が不明"
    ages = rate_ages(rates, day)
    for currency in ("MXN", "JPY"):
        if currency not in ages:
            return "金利差が不明"
        last, age = ages[currency]
        if age > RATE_STALE_DAYS:
            return (
                f"{currency}の古い金利(最後の月 {last:%Y-%m}、{age}日前、上限{RATE_STALE_DAYS}日)"
            )
    return None


# {
#   "責務": {"_months": "開始の日の月から終了の日の月までを並べる"},
#   "処理": ["1か月ずつ進めて(年, 月)を集める"],
#   "引数": {"start": "開始の日", "end": "終了の日"},
#   "戻り値": {"months": "(年, 月)の昇順の列"}
# }
def _months(start: dt.date, end: dt.date) -> list[tuple[int, int]]:
    first = start.year * 12 + start.month - 1
    last = end.year * 12 + end.month - 1
    return [(n // 12, n % 12 + 1) for n in range(first, last + 1)]


# {
#   "責務": {"LedgerRow": "台帳の1日分を保持する"},
#   "フィールド": {
#     "day": "日", "hold": "その日の初めに決めた保有", "reason": "判断の理由",
#     "price_jpy": "その日の記録の時のペソ円の中値",
#     "swap_jpy_per_10k": "前の日から持った分のスワップ(1万通貨あたりの円)",
#     "swap_days": "そのスワップの付与日数", "pnl_rate": "元手に対する損益の割合",
#     "pnl_yen": "損益の円"
#   }
# }
@dataclass(frozen=True)
class LedgerRow:
    day: dt.date
    hold: bool
    reason: str
    price_jpy: float
    swap_jpy_per_10k: float
    swap_days: int
    pnl_rate: float
    pnl_yen: float


_COLUMNS = [f.name for f in fields(LedgerRow)]


# {
#   "責務": {"Ledger": "前向きの記録の台帳(CSV)を読み書きする"},
#   "フィールド": {"path": "CSVのパス", "rows": "日の昇順の行"},
#   "補足": ["同じ日の行は上書きしません。判断はその日の初めに一度だけです"]
# }
class Ledger:
    # {
    #   "責務": {"__init__": "台帳を開く。ファイルがあれば読む"},
    #   "処理": ["CSVがあれば行を読み、日の昇順に並べる"],
    #   "引数": {"path": "CSVのパス"},
    #   "戻り値": [],
    #   "エラー": {"ValueError": "列が違う、値が読めない"}
    # }
    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.rows: list[LedgerRow] = []
        if self.path.exists():
            with self.path.open(encoding="utf-8", newline="") as handle:
                reader = csv.DictReader(handle)
                if reader.fieldnames != _COLUMNS:
                    raise ValueError(f"台帳の列が違います: {reader.fieldnames}")
                self.rows = sorted((_parse_row(r) for r in reader), key=lambda r: r.day)

    # {
    #   "責務": {"get": "指定の日の行を返す"},
    #   "処理": ["日が一致する行を探す"],
    #   "引数": {"day": "日"},
    #   "戻り値": {"row": "行。無ければNone"}
    # }
    def get(self, day: dt.date) -> LedgerRow | None:
        return next((r for r in self.rows if r.day == day), None)

    # {
    #   "責務": {"before": "指定の日より前の最後の行を返す"},
    #   "処理": ["日がより前の行のうち最後を返す"],
    #   "引数": {"day": "日"},
    #   "戻り値": {"row": "行。無ければNone"}
    # }
    def before(self, day: dt.date) -> LedgerRow | None:
        earlier = [r for r in self.rows if r.day < day]
        return earlier[-1] if earlier else None

    # {
    #   "責務": {"add": "行を加える。同じ日が既にあれば加えない"},
    #   "処理": ["同じ日の有無を確かめる", "無ければ加えて日の順に並べる"],
    #   "引数": {"row": "加える行"},
    #   "戻り値": {"added": "加えたらTrue"}
    # }
    def add(self, row: LedgerRow) -> bool:
        if self.get(row.day) is not None:
            return False
        self.rows.append(row)
        self.rows.sort(key=lambda r: r.day)
        return True

    # {
    #   "責務": {"save": "台帳をCSVに書く"},
    #   "処理": ["一時ファイルに書いてから置き換える"],
    #   "引数": {},
    #   "戻り値": [],
    #   "副作用": {"ファイル": "CSVを書く"}
    # }
    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temp = self.path.with_name(self.path.name + ".tmp")
        with temp.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=_COLUMNS)
            writer.writeheader()
            for row in self.rows:
                item = asdict(row)
                item["day"] = row.day.isoformat()
                item["hold"] = int(row.hold)
                writer.writerow(item)
        temp.replace(self.path)


# {
#   "責務": {"_parse_row": "CSVの1行を LedgerRow にする"},
#   "処理": ["列ごとに型を直す"],
#   "引数": {"raw": "CSVの1行の辞書"},
#   "戻り値": {"row": "LedgerRow"},
#   "エラー": {"ValueError": "値が読めない"}
# }
def _parse_row(raw: dict[str, str]) -> LedgerRow:
    return LedgerRow(
        dt.date.fromisoformat(raw["day"]),
        raw["hold"] in ("1", "True", "true"),
        raw["reason"],
        float(raw["price_jpy"]),
        float(raw["swap_jpy_per_10k"]),
        int(raw["swap_days"]),
        float(raw["pnl_rate"]),
        float(raw["pnl_yen"]),
    )


# {
#   "責務": {"update": "その日の判断と、前の日から持った分の損益を台帳に1行加える"},
#   "処理": [
#     "同じ日の行があれば何もせず、その行を返す",
#     "前の日の行の保有を読む(行が無ければ持っていない)",
#     "前の日に持っていたら、建玉の数 = 元手×倍率÷前の価格 で、価格の変化とスワップを円にする",
#     "保有が変わったら、建玉の額に往復の費用の半分を掛けて引く",
#     "書く4つの値が有限か確かめ、有限でなければ書かずに止める",
#     "行を加えて保存する"
#   ],
#   "引数": {
#     "ledger_path": "台帳のCSV", "day": "日", "decision": "decide の(保有, 理由)",
#     "price_today": "今の中値", "price_prev": "前の日の中値。Noneは台帳の前の行の値",
#     "swap_row": "前の日から持った分のスワップ(買い、1万通貨あたりの円、付与日数込み)。Noneは0",
#     "capital_yen": "元手の円", "leverage": "建玉の倍率"
#   },
#   "戻り値": ["台帳の行", "加えたらTrue、同じ日が既にあればFalse"],
#   "副作用": {"ファイル": "台帳のCSVを書く(加えた時だけ)"},
#   "エラー": {
#     "ValueError": "前の価格が無い、価格が正でない、有限でない結果(台帳は変えない)"
#   }
# }
def update(
    ledger_path: Path,
    day: dt.date,
    decision: tuple[bool, str],
    price_today: float,
    price_prev: float | None,
    swap_row: SwapRow | None,
    capital_yen: float = 100_000,
    leverage: float = 1.0,
) -> tuple[LedgerRow, bool]:
    ledger = Ledger(ledger_path)
    existing = ledger.get(day)
    if existing is not None:
        return existing, False
    if not price_today > 0:
        raise ValueError(f"今の価格が正ではありません: {price_today}")
    hold, reason = decision
    previous = ledger.before(day)
    held = previous is not None and previous.hold
    if price_prev is None and previous is not None:
        price_prev = previous.price_jpy
    notional = capital_yen * leverage
    pnl_yen = 0.0
    swap_yen_10k, swap_days = 0.0, 0
    if held:
        if price_prev is None or not price_prev > 0:
            raise ValueError("前の日に持っていたのに、前の価格がありません")
        units = notional / price_prev
        if swap_row is not None:
            swap_yen_10k, swap_days = float(swap_row.buy), int(swap_row.days)
        pnl_yen = units * (price_today - price_prev) + swap_yen_10k * units / _SWAP_UNITS
    if hold != held:
        # 持ち替えの日は、往復の費用の半分を建玉の額に掛けて引く
        pnl_yen -= notional * ROUND_TRIP_BP / 2 / 1e4
    row = LedgerRow(
        day,
        hold,
        reason,
        float(price_today),
        swap_yen_10k,
        swap_days,
        pnl_yen / capital_yen,
        pnl_yen,
    )
    # 有限でない値を台帳に書くと、後の読み込みと集計がその値で汚れるため、書く前に止める
    written = (row.price_jpy, row.swap_jpy_per_10k, row.pnl_rate, row.pnl_yen)
    if not all(math.isfinite(v) for v in written):
        raise ValueError(
            f"台帳へ書けない非有限の値です(価格、スワップ、損益の割合、損益の円): {written}"
        )
    ledger.add(row)
    ledger.save()
    return row, True


# {
#   "責務": {"summarize": "台帳の成績を集計する"},
#   "処理": [
#     "日数と保有した日を数える",
#     "損益のある日(前の日に持っていた日と持ち替えの日)で、日の勝率と最悪の日を出す",
#     "元手+累積の円の、山からの最大の落ち込みを出す"
#   ],
#   "引数": {"ledger": "台帳", "capital_yen": "元手の円(落ち込みの割合に使う)"},
#   "戻り値": {"summary": "日数、保有日、損益の日、合計の円、日の平均、日勝率、最悪の日、落ち込み"},
#   "補足": ["損益の無い日(持たない日が続く日)は勝率と平均に入れません"]
# }
def summarize(ledger: Ledger, capital_yen: float = 100_000) -> dict[str, Any]:
    rows = ledger.rows
    active = [r for i, r in enumerate(rows) if r.pnl_yen != 0 or (i > 0 and rows[i - 1].hold)]
    rates = np.array([r.pnl_rate for r in active], dtype=np.float64)
    equity = capital_yen + np.cumsum([r.pnl_yen for r in rows])
    peak = np.maximum.accumulate(np.concatenate([[capital_yen], equity]))[1:]
    drop_yen = peak - equity if len(rows) else np.zeros(0)
    return {
        "days": len(rows),
        "held_days": sum(r.hold for r in rows),
        "pnl_days": len(active),
        "total_yen": float(sum(r.pnl_yen for r in rows)),
        "mean_rate": float(rates.mean()) if rates.size else None,
        "day_win": float((rates > 0).mean()) if rates.size else None,
        "worst_day": float(rates.min()) if rates.size else None,
        "max_drawdown_yen": float(drop_yen.max()) if drop_yen.size else 0.0,
        "max_drawdown": float((drop_yen / peak).max()) if drop_yen.size else 0.0,
    }


# {
#   "責務": {"swap_between": "前の行の日から今日の前までに付いた、買いのスワップを1つにまとめる"},
#   "処理": ["start以上end未満の日の行の、買いの円と付与日数を足す"],
#   "引数": {"rows": "MXN_JPYのスワップの行", "start": "前の行の日", "end": "今日"},
#   "戻り値": {"row": "まとめた行。該当が無ければNone"},
#   "補足": ["毎日動かせば、前の日の1行(週末の分は付与日数3など)になります"]
# }
def swap_between(rows: Sequence[SwapRow], start: dt.date, end: dt.date) -> SwapRow | None:
    picked = [r for r in rows if r.symbol == SYMBOL and start <= r.day < end]
    if not picked:
        return None
    return SwapRow(
        SYMBOL,
        start,
        sum(r.buy for r in picked),
        sum(r.sell for r in picked),
        sum(r.days for r in picked),
    )


# {
#   "責務": {"load_vix": "保存先からVIXの日足の日付と終値を読む"},
#   "処理": ["取得元 yahoo_1d、銘柄 ^VIX の足を時刻の順に読む(足の長さの列は見ない)"],
#   "引数": {"db": "補助の日足の保存先"},
#   "戻り値": ["日付(UTC)", "終値"],
#   "エラー": {"ValueError": "保存先が無い"},
#   "補足": ["yahoo_1d の足は、足の長さの列が1mで保存されています"]
# }
def load_vix(db: Path) -> tuple[list[dt.date], list[float]]:
    if not Path(db).exists():
        raise ValueError(f"VIXの保存先がありません: {db}")
    with closing(sqlite3.connect(f"file:{Path(db).as_posix()}?mode=ro", uri=True)) as link:
        rows = link.execute(
            "SELECT start_ms, CAST(close AS REAL) FROM bars WHERE source=? AND symbol=? "
            "ORDER BY start_ms",  # rules: yahoo_1d
            (VIX_SOURCE, VIX_SYMBOL),
        ).fetchall()
    return [dt.datetime.fromtimestamp(ms / 1000, dt.UTC).date() for ms, _ in rows], [
        float(v) for _, v in rows
    ]


# {
#   "責務": {"rate_diff_on": "その日に使える金利差(メキシコ−日本、前の月の値)を返す"},
#   "処理": ["通貨ごとに、その日以前に使える最後の月の値を選び、差をとる"],
#   "引数": {"rates": "通貨→(月の日付, 値%)", "day": "日"},
#   "戻り値": {"diff": "年率の割合。不明はNone"}
# }
def rate_diff_on(rates: dict[str, tuple[list[dt.date], np.ndarray]], day: dt.date) -> float | None:
    from fx_trader.predict.fx_factors import monthly_usable

    values = []
    for currency in ("MXN", "JPY"):
        if currency not in rates:
            return None
        value = float(monthly_usable(*rates[currency], [day])[0])
        if not math.isfinite(value):
            return None
        values.append(value)
    return values[0] - values[1]


# {
#   "責務": {"rate_ages": "判断の日に使う各通貨の金利の、最後の月の日付と経過日数を返す"},
#   "処理": [
#     "判断の月より前の月だけを残す(monthly_usable と同じ規則。今日より後の値は使わない)",
#     "通貨ごとに最大の日付と、判断の日からの日数を出す"
#   ],
#   "引数": {"rates": "通貨→(月の日付, 値%)", "day": "判断する日"},
#   "戻り値": {"ages": "通貨→(最後の月の日付, 経過日数)。使える値が無い通貨は含めない"}
# }
def rate_ages(
    rates: dict[str, tuple[list[dt.date], np.ndarray]], day: dt.date
) -> dict[str, tuple[dt.date, int]]:
    ages: dict[str, tuple[dt.date, int]] = {}
    for currency in ("MXN", "JPY"):
        if currency not in rates:
            continue
        usable = [d for d in rates[currency][0] if d < day.replace(day=1)]
        if usable:
            last = max(usable)
            ages[currency] = (last, (day - last).days)
    return ages


# {
#   "責務": {"_rate_text": "使った金利の最後の月と経過日数を、記録の表示の1行にする"},
#   "処理": ["通貨ごとに『最後の月(経過日数日前)』を並べ、上限の日数を添える"],
#   "引数": {"ages": "rate_ages の戻り値"},
#   "戻り値": {"text": "表示の文字"}
# }
def _rate_text(ages: dict[str, tuple[dt.date, int]]) -> str:
    parts = [f"{c} {ages[c][0]:%Y-%m-%d}({ages[c][1]}日前)" for c in ("MXN", "JPY") if c in ages]
    return f"金利 {' '.join(parts)} 上限{RATE_STALE_DAYS}日"


# {
#   "責務": {"load_rates": "メキシコと日本の3か月の金利を、保存先かFREDのCSVから読む"},
#   "処理": ["rates_db があれば series 表から、無ければ fred_dir のCSVから読む"],
#   "引数": {"rates_db": "外部データの保存先かNone", "fred_dir": "FREDのCSVのフォルダかNone"},
#   "戻り値": {"rates": "通貨→(月の日付, 値%)"},
#   "エラー": {"ValueError": "どちらも無い、保存先が無い"}
# }
def load_rates(
    rates_db: Path | None, fred_dir: Path | None
) -> dict[str, tuple[list[dt.date], np.ndarray]]:
    from fx_trader.predict.fx_factors import read_fred_csv

    out: dict[str, tuple[list[dt.date], np.ndarray]] = {}
    if rates_db is not None:
        if not Path(rates_db).exists():
            raise ValueError(f"外部データの保存先がありません: {rates_db}")
        with closing(sqlite3.connect(f"file:{Path(rates_db).as_posix()}?mode=ro", uri=True)) as c:
            for currency, series_id in RATE_SERIES.items():
                rows = c.execute(
                    "SELECT date, value FROM series WHERE source='fred' AND series_id=? "
                    "ORDER BY date",
                    (series_id,),
                ).fetchall()
                if rows:
                    out[currency] = (
                        [dt.date.fromisoformat(d) for d, _ in rows],
                        np.array([float(v) for _, v in rows]),
                    )
        return out
    if fred_dir is None:
        raise ValueError("--rates-db か --fred-dir が必要です")
    for currency, series_id in RATE_SERIES.items():
        path = Path(fred_dir) / f"{series_id}.csv"
        if path.exists():
            out[currency] = read_fred_csv(path)
    return out


# {
#   "責務": {"latest_price": "保存先のGMOのFXの1分足から、今の直前のペソ円の中値を読む"},
#   "処理": ["直近1時間の買値と売値の足から中値を作り、最後の終値を返す"],
#   "引数": {"db_path": "価格の保存先", "now_ms": "今の時刻(UTCエポックミリ秒)"},
#   "戻り値": {"price": "中値。足が無ければNone"}
# }
def latest_price(db_path: Path, now_ms: int) -> float | None:
    from fx_trader.predict.series import load_series
    from fx_trader.storage import Store

    if not Path(db_path).exists():
        return None
    with Store(db_path) as store:
        series = load_series(
            store, PRICE_SOURCE, SYMBOL, now_ms - _PRICE_LOOKBACK_MS, now_ms, quotes_only=True
        )
    if not len(series.close):
        return None
    price = float(series.close[-1])
    return price if math.isfinite(price) and price > 0 else None


# {
#   "責務": {"run_forward": "1日分の判断と損益を求め、台帳に記録する(取得は差し替えられる)"},
#   "処理": [
#     "今日(日本時間)の行が既にあれば、それを示して終える",
#     "FXが休場なら、取引できる値がないので記録せず成功で終える",
#     "日本時間の8時より前は、前の日のスワップの付与が済んでいないので記録せず成功で終える",
#     "今の価格を読み、無ければ失敗にして記録しない",
#     "VIXか金利が欠けているか古ければ、失敗にして記録しない",
#     "確定したVIXと金利差で判断する",
#     "前の行で持っていたら、前の行の月から当月までのスワップを取得して合わせる",
#     "前の行の日から昨日までの行がそろわなければ、失敗にして記録しない",
#     "台帳に加える(--dry-run は書かない)"
#   ],
#   "引数": {
#     "ledger_path": "台帳", "now_ms": "今の時刻", "price": "今の中値かNone",
#     "vix": "(日付, 終値)", "rates": "通貨→(月の日付, 値%)", "get": "URLから本文を返す関数",
#     "capital_yen": "元手", "dry_run": "Trueなら書かない", "echo": "表示の関数",
#     "market_open": "今FXが立会中か"
#   },
#   "戻り値": {"code": "0は成功、1は失敗"}
# }
def run_forward(
    ledger_path: Path,
    now_ms: int,
    price: float | None,
    vix: tuple[Sequence[dt.date], Sequence[float]],
    rates: dict[str, tuple[list[dt.date], np.ndarray]],
    get: Callable[[str], bytes],
    capital_yen: float = 100_000,
    dry_run: bool = False,
    echo: Callable[[str], None] = print,
    market_open: bool = True,
) -> int:
    now = dt.datetime.fromtimestamp(now_ms / 1000, _JST)
    day = now.date()
    ledger = Ledger(ledger_path)
    existing = ledger.get(day)
    if existing is not None:
        echo(f"{day} は記録済みです(保有={existing.hold} {existing.reason})。変えません")
        return 0
    if not market_open:
        # 週末に直前の終値で建てると、その時刻には取引できず、引けの後のVIXも使うことになる
        echo(f"{day} はFXが休場です。記録しません")
        return 0
    if now.hour < _ROLLOVER_DONE_HOUR:
        echo(f"{day} は前の日のスワップの付与の前です({_ROLLOVER_DONE_HOUR}時以降に記録します)")
        return 0
    if price is None:
        echo(f"失敗: {PRICE_SOURCE} {SYMBOL} の直近の価格がありません。記録しません")
        return 1
    problem = input_problem(day, now_ms, vix, rates)
    if problem is not None:
        echo(f"失敗: {problem}。記録しません")
        return 1
    decision = decide(day, *confirmed_vix(vix, now_ms), rate_diff_on(rates, day))
    previous = ledger.before(day)
    swap = None
    if previous is not None and previous.hold:
        try:
            # 使う日(前の日の行から今日の前まで)の外の非有限な行は、記録に影響させない。
            # 台帳は買いと付与日数だけを使うので、使わない売りの非有限では止めない
            rows = fetch_history(
                [SYMBOL],
                _months(previous.day, day),
                get,
                wanted=lambda d: previous.day <= d < day,
                sell_needed=False,
            )
        except Exception as error:  # noqa: BLE001 取得の失敗は記録しない理由として表示する
            echo(f"失敗: スワップを取得できません: {error}。記録しません")
            return 1
        # 表は付与の無い日も先の日も0の行を持つ。この検査は行そのものの欠けだけを見つけ、
        # 値が確定していることは付与の後(8時以降)に過去の日だけを足すことで守る
        covered = {r.day for r in rows if r.symbol == SYMBOL and previous.day <= r.day < day}
        if len(covered) < (day - previous.day).days:
            echo(f"失敗: スワップの表に{previous.day}以降の行がそろっていません。記録しません")
            return 1
        swap = swap_between(rows, previous.day, day)
    if dry_run:
        echo(f"{day} 判断: 保有={decision[0]} {decision[1]} 価格{price:.3f}(書きません)")
        return 0
    row, _ = update(ledger_path, day, decision, price, None, swap, capital_yen)
    echo(
        f"{day} 保有={row.hold} {row.reason} 価格{row.price_jpy:.3f} "
        f"スワップ{row.swap_jpy_per_10k:+.0f}円/1万({row.swap_days}日) 損益{row.pnl_yen:+,.0f}円"
    )
    # 使った金利の古さを、末尾3行の記録に残す(台帳の列は増やさない)
    echo(_rate_text(rate_ages(rates, day)))
    total = summarize(Ledger(ledger_path), capital_yen)
    echo(
        f"累計: {total['days']}日 保有{total['held_days']}日 合計{total['total_yen']:+,.0f}円 "
        f"日勝{_pct(total['day_win'])} 最悪{_pct(total['worst_day'])} "
        f"落ち込み{total['max_drawdown_yen']:,.0f}円({total['max_drawdown']:.1%})"
    )
    return 0


# {
#   "責務": {"_pct": "割合を百分率の文字にする。Noneは-"},
#   "処理": ["Noneなら-、それ以外は小数1桁の百分率"],
#   "引数": {"value": "割合かNone"},
#   "戻り値": {"text": "文字"}
# }
def _pct(value: float | None) -> str:
    return "-" if value is None else f"{value:.1%}"


# {
#   "責務": {"add_parser": "carry-forward のコマンドと引数を登録する"},
#   "処理": ["引数を定義して実行の関数を結びつける"],
#   "引数": {"subparsers": "argparseのサブコマンドの登録先"},
#   "戻り値": {"parser": "登録したコマンドの引数の定義"}
# }
def add_parser(subparsers: Any) -> argparse.ArgumentParser:
    parser = subparsers.add_parser(
        "carry-forward", help="ペソ円のキャリー(見送りつき)を前向きに毎日台帳へ記録する"
    )
    parser.add_argument("--ledger", type=Path, default=DEFAULT_LEDGER, help="台帳のCSV")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--rates-db", type=Path, default=None, help="外部データの保存先")
    group.add_argument("--fred-dir", type=Path, default=None, help="FREDのCSVのフォルダ")
    parser.add_argument("--capital-yen", type=float, default=100_000, help="元手の円")
    parser.add_argument("--dry-run", action="store_true", help="判断を表示するだけで書かない")
    parser.set_defaults(run=_carry_forward)
    return parser


# {
#   "責務": {"_carry_forward": "コマンドの実行。保存先と取得関数を用意して run_forward を呼ぶ"},
#   "処理": ["今の価格、VIX、金利を読む", "GMOの取得関数を作る", "run_forward を呼ぶ"],
#   "引数": {"context": "CLIの文脈(設定と現在時刻)", "args": "引数"},
#   "戻り値": {"code": "終了の番号"}
# }
def _carry_forward(context: Any, args: argparse.Namespace) -> int:
    from fx_trader.http import RateLimiter, get_bytes
    from fx_trader.market_hours import is_open

    now_ms = context.now_ms()
    try:
        vix = load_vix(context.config.yahoo_aux_db_path)
        rates = load_rates(args.rates_db, args.fred_dir)
    except ValueError as error:
        print(f"失敗: {error}")
        return 1
    return run_forward(
        args.ledger,
        now_ms,
        latest_price(context.config.db_path, now_ms),
        vix,
        rates,
        partial(get_bytes, limiter=RateLimiter(1.0)),
        args.capital_yen,
        args.dry_run,
        market_open=is_open(PRICE_SOURCE, now_ms, context.config.fx_holidays),
    )
