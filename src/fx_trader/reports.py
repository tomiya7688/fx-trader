# {
#   "責務": {"reports": "品質の判定結果をCSVに出力する"}
# }
import csv
import os
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from fx_trader.config import Config
from fx_trader.equities import all_symbols, build_exchanges, exchange_name
from fx_trader.market_hours import Exchange
from fx_trader.quality import QualityReport, assess
from fx_trader.sources import bitflyer, gmo, yahoo
from fx_trader.stats import hourly_stats
from fx_trader.storage import Store

JST = timezone(timedelta(hours=9))
# bitFlyerは過去の期間が短いため、参考としてこの日数で調べる
_REFERENCE_DAYS = 30
_END_MS = 10**15
# 統計に使う直近の日数
_STATS_DAYS = 90
# 取得元ごとの、品質を判定する価格の種類。FXは買値と売値、暗号資産と株式は約定の足
_PRICE_TYPES = {
    gmo.FX_SOURCE: ("bid", "ask"),
    gmo.CRYPTO_SOURCE: ("trade",),
    bitflyer.SOURCE: ("trade",),
    yahoo.SOURCE: ("trade",),
}


# {
#   "責務": {"jst_text": "時刻を日本時間の文字列にする"},
#   "処理": ["日本時間に変換する"],
#   "引数": {"ts_ms": "UTCのエポックミリ秒"},
#   "戻り値": {"text": "年月日と時分"}
# }
def jst_text(ts_ms: int) -> str:
    return datetime.fromtimestamp(ts_ms // 1000, JST).strftime("%Y-%m-%d %H:%M")


# {
#   "責務": {"open_csv": "行を少しずつ書き足せる、Excelでも読めるCSVを開く"},
#   "処理": [
#     "フォルダを作る", "出力先と同じフォルダの作業用ファイルに見出しを書く",
#     "呼び出し側が最後まで書けたら出力先に置き換え、失敗したら作業用ファイルを消す"
#   ],
#   "引数": {"path": "出力先", "header": "見出し"},
#   "戻り値": {"writer": "with文で使うcsvの書き込み先"},
#   "副作用": {"ファイル": "成功した時だけ出力先を上書きする"},
#   "補足": [
#     "途中で失敗しても、前のレポートを書きかけの内容にしません",
#     "照合と手動のコマンドが同時に書いても混ざらないように、作業用の名前に処理番号を付けます"
#   ]
# }
@contextmanager
def open_csv(path: Path, header: list[str]) -> Iterator[Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    work = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    try:
        with work.open("w", encoding="utf-8-sig", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(header)
            yield writer
        work.replace(path)
    finally:
        work.unlink(missing_ok=True)


# {
#   "責務": {"write_csv": "表をExcelでも読めるCSVに書く"},
#   "処理": ["CSVを開いて行を書く"],
#   "引数": {"path": "出力先", "header": "見出し", "rows": "行"},
#   "戻り値": [],
#   "副作用": {"ファイル": "上書きする"}
# }
def write_csv(path: Path, header: list[str], rows: list[list]) -> None:
    with open_csv(path, header) as writer:
        writer.writerows(rows)


# {
#   "責務": {"quality_series": "設定の銘柄を、取得元との組の一覧にする"},
#   "処理": ["FX、GMOコインの暗号資産、bitFlyer、株式の順に並べる"],
#   "引数": {"config": "設定"},
#   "戻り値": {"series": "(取得元, 銘柄)の一覧"}
# }
def quality_series(config: Config) -> list[tuple[str, str]]:
    return [
        *((gmo.FX_SOURCE, symbol) for symbol in config.gmo_fx_symbols),
        *((gmo.CRYPTO_SOURCE, symbol) for symbol in config.gmo_crypto_symbols),
        *((bitflyer.SOURCE, symbol) for symbol in config.bitflyer_products),
        *((yahoo.SOURCE, symbol) for symbol in all_symbols(config)),
    ]


# {
#   "責務": {"_rule": "取得元の品質の判定で調べる価格の種類と日数を返す"},
#   "処理": ["bitFlyerは参考の日数、他は設定の必要な日数にする"],
#   "引数": {"config": "設定", "source": "取得元"},
#   "戻り値": ["価格の種類の一覧", "必要な日数"],
#   "エラー": {"ValueError": "品質を判定できない取得元"}
# }
def _rule(config: Config, source: str) -> tuple[tuple[str, ...], int]:
    if source not in _PRICE_TYPES:
        raise ValueError(f"品質を判定できない取得元です: {source}")
    days = _REFERENCE_DAYS if source == bitflyer.SOURCE else config.required_days
    return _PRICE_TYPES[source], days


# {
#   "責務": {"_series": "判定する系列を、取得元と銘柄ごとに返す"},
#   "処理": ["設定の銘柄ごとに、取得元の価格の種類と日数を付ける"],
#   "引数": {"config": "設定"},
#   "戻り値": {"series": "(取得元, 銘柄, 価格の種類の一覧, 必要な日数)"}
# }
def _series(config: Config) -> Iterator[tuple[str, str, tuple[str, ...], int]]:
    for source, symbol in quality_series(config):
        yield source, symbol, *_rule(config, source)


# {
#   "責務": {"_assess_symbol": "1つの銘柄の系列を、価格の種類ごとに順に判定する"},
#   "処理": ["価格の種類ごとに全部の足を読んで判定し、1系列ずつ返す"],
#   "引数": {
#     "store": "保存先", "config": "設定", "source": "取得元", "symbol": "銘柄",
#     "price_types": "価格の種類", "days": "必要な日数", "now_ms": "現在の時刻",
#     "exchanges": "取引所の表。株式だけ使う。省略すると設定から作る"
#   },
#   "戻り値": {"judged": "(価格の種類, 判定)を順に返す"}
# }
def _assess_symbol(
    store: Store,
    config: Config,
    source: str,
    symbol: str,
    price_types: tuple[str, ...],
    days: int,
    now_ms: int,
    exchanges: Mapping[str, Exchange] | None = None,
) -> Iterator[tuple[str, QualityReport]]:
    # 株式は、時間外と休場を欠けに数えず、記録を始めた足から数える
    is_equity = source == yahoo.SOURCE
    exchange = (exchanges or build_exchanges(config))[exchange_name(symbol)] if is_equity else None
    for price_type in price_types:
        yield (
            price_type,
            assess(
                store.iter_bars(source, symbol, price_type, 0, _END_MS),
                source=source,
                end_ms=now_ms,
                required_days=days,
                max_missing_ratio=config.max_missing_ratio,
                jump_ratio=config.jump_ratio,
                fx_holidays=config.fx_holidays,
                exchange=exchange,
                measure_from_first=is_equity,
            ),
        )


# {
#   "責務": {"_verdict": "銘柄の全系列の判定から、銘柄の判定を決める"},
#   "処理": ["bitFlyerは参考にする。他は全系列が合格ならyes、そうでなければno"],
#   "引数": {"source": "取得元", "reports": "系列の判定"},
#   "戻り値": {"verdict": "yes、no、referenceのどれか"}
# }
def _verdict(source: str, reports: list[QualityReport]) -> str:
    if source == bitflyer.SOURCE:
        return "reference"
    return "yes" if all(report.eligible for report in reports) else "no"


# {
#   "責務": {"symbol_quality": "1つの銘柄の品質を、品質のレポートと同じ基準で判定する"},
#   "処理": [
#     "取得元の価格の種類と日数で、系列を判定する",
#     "銘柄の判定と、系列ごとの足の数、欠けの割合、理由をまとめる"
#   ],
#   "引数": {
#     "store": "保存先", "config": "設定", "source": "取得元", "symbol": "銘柄",
#     "now_ms": "現在の時刻"
#   },
#   "戻り値": {"quality": "source、symbol、verdict、series"},
#   "エラー": {"ValueError": "品質を判定できない取得元"}
# }
def symbol_quality(
    store: Store, config: Config, source: str, symbol: str, now_ms: int
) -> dict[str, Any]:
    price_types, days = _rule(config, source)
    judged, rows = [], []
    for price_type, report in _assess_symbol(
        store, config, source, symbol, price_types, days, now_ms
    ):
        # 欠けと値動きの一覧は使わないので、手放す
        judged.append(replace(report, gaps=[], jumps=[]))
        rows.append(
            {
                "price_type": price_type,
                "days": days,
                "expected": report.expected,
                "present": report.present,
                "missing_ratio": report.missing_ratio,
                "reasons": report.reasons,
            }
        )
    verdict = _verdict(source, judged)
    return {"source": source, "symbol": symbol, "verdict": verdict, "series": rows}


# {
#   "責務": {"read_quality": "最新の品質のレポート(CSV)を、銘柄ごとの判定にして読む"},
#   "処理": [
#     "名前の日付が最も新しいCSVを選ぶ",
#     "系列の行を、取得元と銘柄ごとにまとめる",
#     "読めないか形が違う場合は、記録がないことにする"
#   ],
#   "引数": {"directory": "レポートのフォルダ"},
#   "戻り値": [
#     "読んだファイルの名前。記録がなければNone",
#     "symbol_qualityと同じ形の一覧"
#   ]
# }
def read_quality(directory: Path) -> tuple[str | None, list[dict[str, Any]]]:
    paths = sorted(Path(directory).glob("quality-????????.csv"))
    if not paths:
        return None, []
    path = paths[-1]
    found: dict[tuple[str, str], dict[str, Any]] = {}
    try:
        with path.open(encoding="utf-8-sig", newline="") as file:
            for row in csv.DictReader(file):
                source, symbol = row["source"], row["symbol"]
                entry = found.setdefault(
                    (source, symbol),
                    {
                        "source": source,
                        "symbol": symbol,
                        "verdict": row["symbol_eligible"],
                        "series": [],
                    },
                )
                entry["series"].append(
                    {
                        "price_type": row["price_type"],
                        "days": int(row["days"]),
                        "expected": int(row["expected"]),
                        "present": int(row["present"]),
                        "missing_ratio": float(row["missing_ratio"]),
                        "reasons": [text for text in row["reasons"].split(" / ") if text],
                    }
                )
    except OSError, csv.Error, KeyError, TypeError, ValueError, AttributeError:
        return None, []
    return (path.name, list(found.values())) if found else (None, [])


# {
#   "責務": {"_crossed": "売値の終値が買値の終値を下回る分を返す"},
#   "処理": ["買値の終値を時刻で引き、売値と比べる"],
#   "引数": {"store": "保存先", "source": "取得元", "symbol": "銘柄", "start_ms": "開始"},
#   "戻り値": {"starts": "該当する足の開始時刻"}
# }
def _crossed(store: Store, source: str, symbol: str, start_ms: int) -> list[int]:
    bids = {
        bar.start_ms: bar.close for bar in store.iter_bars(source, symbol, "bid", start_ms, _END_MS)
    }
    return [
        bar.start_ms
        for bar in store.iter_bars(source, symbol, "ask", start_ms, _END_MS)
        if bar.start_ms in bids and bar.close < bids[bar.start_ms]
    ]


# {
#   "責務": {"write_quality": "全系列の品質を判定し、3つのCSVに出力する"},
#   "処理": [
#     "系列ごとに判定し、欠けと大きな値動きをすぐにCSVへ書いて手放す",
#     "売値のある銘柄は、売値が買値を下回る分を異常のCSVへ書く",
#     "銘柄の全系列が合格なら対象にする",
#     "全部の系列を書けたら欠けと異常のCSVを置き換え、判定の結果を書く"
#   ],
#   "引数": {"store": "保存先", "config": "設定", "directory": "出力先", "now_ms": "現在の時刻"},
#   "戻り値": {"lines": "銘柄ごとの要約の文字列"},
#   "副作用": {"ファイル": "品質、欠け、異常のCSVを上書きする"},
#   "補足": ["メモリを抑えるため、欠けと異常の一覧は全系列分をまとめて持ちません"]
# }
def write_quality(store: Store, config: Config, directory: Path, now_ms: int) -> list[str]:
    summary, results = [], []
    stamp = datetime.fromtimestamp(now_ms // 1000, JST).strftime("%Y%m%d")
    exchanges = build_exchanges(config)
    gaps_csv = open_csv(
        directory / f"gaps-{stamp}.csv",
        ["source", "symbol", "price_type", "start_jst", "end_jst", "minutes"],
    )
    anomalies_csv = open_csv(
        directory / f"anomalies-{stamp}.csv",
        ["source", "symbol", "price_type", "start_jst", "kind"],
    )
    with gaps_csv as gaps, anomalies_csv as anomalies:
        for source, symbol, price_types, days in _series(config):
            start = now_ms - days * 86_400_000
            judged: list[tuple[str, QualityReport]] = []
            for price_type, report in _assess_symbol(
                store, config, source, symbol, price_types, days, now_ms, exchanges
            ):
                gaps.writerows(
                    [source, symbol, price_type, jst_text(a), jst_text(b), (b - a) // 60_000]
                    for a, b in report.gaps
                )
                anomalies.writerows(
                    [source, symbol, price_type, jst_text(at), "大きな値動き"]
                    for at in report.jumps
                )
                # 書き終えた一覧は手放し、件数と判定だけを残す
                report = replace(report, gaps=[], jumps=[])
                judged.append((price_type, report))
            verdict = _verdict(source, [report for _, report in judged])
            for price_type, report in judged:
                results.append(
                    [
                        source,
                        symbol,
                        price_type,
                        days,
                        report.expected,
                        report.present,
                        f"{report.missing_ratio:.4f}",
                        verdict,
                        " / ".join(report.reasons),
                    ]
                )
            if "ask" in price_types:
                anomalies.writerows(
                    [source, symbol, "ask", jst_text(at), "売値が買値を下回る"]
                    for at in _crossed(store, source, symbol, start)
                )
            ratios = ", ".join(f"{p} 欠け{r.missing_ratio:.2%}" for p, r in judged)
            summary.append(f"{source} {symbol}: 対象={verdict} ({ratios})")
    write_csv(
        directory / f"quality-{stamp}.csv",
        [
            "source",
            "symbol",
            "price_type",
            "days",
            "expected",
            "present",
            "missing_ratio",
            "symbol_eligible",
            "reasons",
        ],
        results,
    )
    return summary


# {
#   "責務": {"write_stats": "直近の足から時間帯ごとの統計をCSVに出力する"},
#   "処理": ["系列ごとに統計を計算する", "1つのCSVに書く"],
#   "引数": {"store": "保存先", "config": "設定", "directory": "出力先", "now_ms": "現在の時刻"},
#   "戻り値": {"path": "出力したファイル"}
# }
def write_stats(store: Store, config: Config, directory: Path, now_ms: int) -> Path:
    start = now_ms - _STATS_DAYS * 86_400_000
    rows = []
    for source, symbol, price_types, _ in _series(config):
        base = store.iter_bars(source, symbol, price_types[0], start, _END_MS)
        ask = store.iter_bars(source, symbol, "ask", start, _END_MS) if "ask" in price_types else []
        rows += [
            [
                source,
                symbol,
                s.hour_jst,
                s.count,
                s.mean_abs_change,
                s.spread_median,
                s.spread_p90,
            ]
            for s in hourly_stats(base, ask)
        ]
    stamp = datetime.fromtimestamp(now_ms // 1000, JST).strftime("%Y%m%d")
    path = directory / f"stats-{stamp}.csv"
    write_csv(
        path,
        [
            "source",
            "symbol",
            "hour_jst",
            "count",
            "mean_abs_change",
            "spread_median",
            "spread_p90",
        ],
        rows,
    )
    return path
