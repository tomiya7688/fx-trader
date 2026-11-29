# {
#   "責務": {"reports": "品質の判定結果をCSVに出力する"}
# }
import csv
import os
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from fx_trader.config import Config
from fx_trader.equities import all_symbols, build_exchanges, exchange_name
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
#   "責務": {"_series": "判定する系列を、取得元と銘柄ごとに返す"},
#   "処理": ["FXは買値と売値、暗号資産と株式は約定の足を対象にする"],
#   "引数": {"config": "設定"},
#   "戻り値": {"series": "(取得元, 銘柄, 価格の種類の一覧, 必要な日数)"}
# }
def _series(config: Config) -> Iterator[tuple[str, str, tuple[str, ...], int]]:
    for symbol in config.gmo_fx_symbols:
        yield gmo.FX_SOURCE, symbol, ("bid", "ask"), config.required_days
    for symbol in config.gmo_crypto_symbols:
        yield gmo.CRYPTO_SOURCE, symbol, ("trade",), config.required_days
    for symbol in config.bitflyer_products:
        yield bitflyer.SOURCE, symbol, ("trade",), _REFERENCE_DAYS
    for symbol in all_symbols(config):
        yield yahoo.SOURCE, symbol, ("trade",), config.required_days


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
            for price_type in price_types:
                report = assess(
                    store.iter_bars(source, symbol, price_type, 0, _END_MS),
                    source=source,
                    end_ms=now_ms,
                    required_days=days,
                    max_missing_ratio=config.max_missing_ratio,
                    jump_ratio=config.jump_ratio,
                    fx_holidays=config.fx_holidays,
                    # 株式は、時間外と休場を欠けに数えず、記録を始めた足から数える
                    exchange=exchanges[exchange_name(symbol)] if source == yahoo.SOURCE else None,
                    measure_from_first=source == yahoo.SOURCE,
                )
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
            if source == bitflyer.SOURCE:
                verdict = "reference"
            else:
                verdict = "yes" if all(report.eligible for _, report in judged) else "no"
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
