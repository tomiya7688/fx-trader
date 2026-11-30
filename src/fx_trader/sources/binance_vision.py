# {
#   "責務": {"binance_vision": "Binance公開データ(data.binance.vision)のzip+csvを順番に取得し、注文の流れ・建玉・資金調達率・板の厚みをSQLiteへ保存する"},
#   "補足": [
#     "個人利用の調査用。再配布しない。保存先は data/binance.sqlite3 (gitignore済み)",
#     "リクエストは1件ずつ、間隔を0.2秒以上あける。User-Agentは fx-trader-research",
#     "取得の記録 fetch_log を見て、完了済みの日・月を飛ばして続きから再開する",
#     "コマンド: python -m fx_trader.sources.binance_vision --help"
#   ]
# }
import argparse
import array
import calendar
import csv
import io
import sqlite3
import sys
import time
import urllib.error
import urllib.request
import zipfile
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

from fx_trader.locks import AlreadyRunning, single_instance

BASE_URL = "https://data.binance.vision/data/"
USER_AGENT = "fx-trader-research"
SYMBOLS = ("BTCUSDT", "ETHUSDT", "XRPUSDT", "SOLUSDT", "DOGEUSDT", "LTCUSDT")
DEFAULT_FROM = date(2020, 1, 1)
DEFAULT_DB = Path("data/binance.sqlite3")
MIN_DELAY_S = 0.2
_TIMEOUT_S = 60
_RETRIES = 3
# 直近の404は「まだ公開されていない」可能性があるため、この日数以内は記録しない
_FRESH_DAYS = 3
AGG_FROM = date(2024, 1, 1)
AGG_SYMBOLS = ("BTCUSDT",)

type Row = tuple


# {
#   "責務": {"Dataset": "取得元1種類の取得先・保存先・読み取り方を束ねる"},
#   "フィールド": {
#     "name": "--dataset で指定する名前",
#     "table": "保存先テーブル名",
#     "monthly": "Trueなら月ごとのファイル、Falseなら日ごと",
#     "path": "(銘柄, 期間キー)から取得先のパス(BASE_URL以降、拡張子なし)を作る関数",
#     "parse": "(銘柄, zip内csvの行の反復)から保存行のリストを作る関数",
#     "ddl": "テーブル作成SQL",
#     "columns": "INSERT先の列名(symbol, ts_msを含む)"
#   }
# }
@dataclass(frozen=True)
class Dataset:
    name: str
    table: str
    monthly: bool
    path: Callable[[str, str], str]
    parse: Callable[[str, Iterator[list[str]]], list[Row]]
    ddl: str
    columns: tuple[str, ...]


# {
#   "責務": {"_to_ms": "ミリ秒またはマイクロ秒の時刻をUTCミリ秒にそろえる"},
#   "処理": ["1e14以上ならマイクロ秒とみなして1000で割る"],
#   "引数": {"text": "整数の文字列"},
#   "戻り値": {"ms": "UTCミリ秒"}
# }
def _to_ms(text: str) -> int:
    v = int(text)
    return v // 1000 if v >= 10**14 else v


# {
#   "責務": {"_str_ms": "'YYYY-MM-DD HH:MM:SS' (UTC)をUTCミリ秒に変える"},
#   "処理": ["固定形式の文字列を分解し、UTCの秒へ変換して1000倍する"],
#   "引数": {"text": "UTCの日時文字列"},
#   "戻り値": {"ms": "UTCミリ秒"}
# }
def _str_ms(text: str) -> int:
    d = datetime.strptime(text.strip(), "%Y-%m-%d %H:%M:%S")
    return calendar.timegm(d.timetuple()) * 1000


# {
#   "責務": {"_num": "文字列を実数にし、空なら欠けとして None を返す"},
#   "処理": ["空文字ならNone、他は float 変換"],
#   "引数": {"text": "数値の文字列"},
#   "戻り値": {"value": "実数またはNone"}
# }
def _num(text: str) -> float | None:
    t = text.strip()
    return float(t) if t else None


# {
#   "責務": {"_data_rows": "csvの見出し行(先頭が数字でない行)と空行を飛ばす"},
#   "処理": ["各行の先頭項目が数字または日時で始まる行だけ返す"],
#   "引数": {"rows": "csv行の反復"},
#   "戻り値": {"rows": "データ行の反復"}
# }
def _data_rows(rows: Iterator[list[str]]) -> Iterator[list[str]]:
    for r in rows:
        if r and r[0][:1].isdigit():
            yield r


# {
#   "責務": {"parse_klines": "1分足(spot/先物共通)の行を保存行にする。注文の流れの材料のtaker買い量を含む"},
#   "処理": ["open_timeをms化", "始値〜taker_buy_quote_volumeを実数化"],
#   "引数": {"symbol": "銘柄", "rows": "csv行の反復"},
#   "戻り値": {"rows": "(symbol, ts_ms, open, high, low, close, volume, quote_volume, trades, taker_buy_base, taker_buy_quote)のリスト"}
# }
def parse_klines(symbol: str, rows: Iterator[list[str]]) -> list[Row]:
    out = []
    for r in _data_rows(rows):
        out.append(
            (
                symbol,
                _to_ms(r[0]),
                float(r[1]),
                float(r[2]),
                float(r[3]),
                float(r[4]),
                float(r[5]),
                float(r[7]),
                int(r[8]),
                float(r[9]),
                float(r[10]),
            )
        )
    return out


# {
#   "責務": {"parse_metrics": "5分ごとの建玉・トップトレーダー比率・taker買い売り比率の行を保存行にする"},
#   "処理": ["create_time(UTC文字列)をms化", "各値を実数化(空はNone)"],
#   "引数": {"symbol": "銘柄", "rows": "csv行の反復"},
#   "戻り値": {"rows": "(symbol, ts_ms, open_interest, open_interest_value, top_count_ls_ratio, top_pos_ls_ratio, global_ls_ratio, taker_ls_vol_ratio)のリスト"}
# }
def parse_metrics(symbol: str, rows: Iterator[list[str]]) -> list[Row]:
    out = []
    for r in _data_rows(rows):
        out.append(
            (
                symbol,
                _str_ms(r[0]),
                _num(r[2]),
                _num(r[3]),
                _num(r[4]),
                _num(r[5]),
                _num(r[6]),
                _num(r[7]),
            )
        )
    return out


# {
#   "責務": {"parse_funding": "資金調達率の行を保存行にする"},
#   "処理": ["calc_timeをms化", "間隔(時間)と率を取り出す"],
#   "引数": {"symbol": "銘柄", "rows": "csv行の反復"},
#   "戻り値": {"rows": "(symbol, ts_ms, interval_hours, rate)のリスト"}
# }
def parse_funding(symbol: str, rows: Iterator[list[str]]) -> list[Row]:
    out = []
    for r in _data_rows(rows):
        out.append((symbol, _to_ms(r[0]), int(r[1]) if r[1] else None, float(r[2])))
    return out


# {
#   "責務": {"parse_premium": "プレミアム指数の1分足を保存行にする"},
#   "処理": ["open_timeをms化", "始値・高値・安値・終値だけ保存する(出来高は常に0)"],
#   "引数": {"symbol": "銘柄", "rows": "csv行の反復"},
#   "戻り値": {"rows": "(symbol, ts_ms, open, high, low, close)のリスト"}
# }
def parse_premium(symbol: str, rows: Iterator[list[str]]) -> list[Row]:
    out = []
    for r in _data_rows(rows):
        out.append((symbol, _to_ms(r[0]), float(r[1]), float(r[2]), float(r[3]), float(r[4])))
    return out


# {
#   "責務": {"parse_bookdepth": "約30秒ごとの板の深さを、5分ごとの要約(各段の買い/売りの量と偏り)にする"},
#   "処理": [
#     "行を5分の区間と段(±1〜5%)ごとに集める",
#     "段ごとに区間内の平均の累積量を出す(percentageが負=買い板、正=売り板)",
#     "偏り=(買い-売り)/(買い+売り)を段ごとに出す",
#     "段がそろわない区間も、ある分だけ保存し、無い段はNone"
#   ],
#   "引数": {"symbol": "銘柄", "rows": "csv行の反復(timestamp,percentage,depth,notional)"},
#   "戻り値": {"rows": "(symbol, ts_ms, samples, bid_d1..d5, ask_d1..d5, imb1..imb5)のリスト。ts_msは区間の始まり"}
# }
def parse_bookdepth(symbol: str, rows: Iterator[list[str]]) -> list[Row]:
    # 区間 -> 段キー(-5..-1,1..5) -> [合計, 件数]、時刻の種類数
    acc: dict[int, dict[int, list[float]]] = {}
    stamps: dict[int, set[int]] = {}
    for r in _data_rows(rows):
        ts = _str_ms(r[0])
        bucket = ts - ts % 300_000
        pct = int(float(r[1]))
        if pct == 0 or abs(pct) > 5:
            continue
        cell = acc.setdefault(bucket, {}).setdefault(pct, [0.0, 0])
        cell[0] += float(r[2])
        cell[1] += 1
        stamps.setdefault(bucket, set()).add(ts)
    out = []
    for bucket in sorted(acc):
        levels = acc[bucket]
        bid = [levels[-k][0] / levels[-k][1] if -k in levels else None for k in range(1, 6)]
        ask = [levels[k][0] / levels[k][1] if k in levels else None for k in range(1, 6)]
        imb = [
            (b - a) / (b + a) if b is not None and a is not None and (b + a) > 0 else None
            for b, a in zip(bid, ask, strict=True)
        ]
        out.append((symbol, bucket, len(stamps[bucket]), *bid, *ask, *imb))
    return out


# {
#   "責務": {"parse_aggtrades": "現物の約定1件ごとの行を、1分ごとの集計(買い主導/売り主導の量、約定数、大口の量)にする"},
#   "処理": [
#     "時刻・数量・買い手がmakerかを配列に読み込む",
#     "大口のしきい値=その日の数量の上位1%の下限(99パーセンタイル)を求める",
#     "1分ごとに、買い主導(is_buyer_maker=False)と売り主導の量・件数、しきい値以上の量を足す"
#   ],
#   "引数": {"symbol": "銘柄", "rows": "csv行の反復(agg_id,price,qty,first,last,time,is_buyer_maker,best_match)"},
#   "戻り値": {"rows": "(symbol, ts_ms, buy_vol, sell_vol, buy_count, sell_count, big_buy_vol, big_sell_vol, big_threshold)のリスト"},
#   "補足": ["約定数は集約約定(aggTrade)の件数。2025年以降はマイクロ秒の時刻をmsにそろえる"]
# }
def parse_aggtrades(symbol: str, rows: Iterator[list[str]]) -> list[Row]:
    ts_arr = array.array("q")
    qty_arr = array.array("d")
    sell_arr = array.array("b")
    for r in _data_rows(rows):
        ts_arr.append(_to_ms(r[5]))
        qty_arr.append(float(r[2]))
        sell_arr.append(1 if r[6].strip().lower() == "true" else 0)
    n = len(qty_arr)
    if n == 0:
        return []
    ordered = sorted(qty_arr)
    thr = ordered[min(n - 1, int(n * 0.99))]
    # 分 -> [買い量, 売り量, 買い件数, 売り件数, 大口買い量, 大口売り量]
    mins: dict[int, list[float]] = {}
    for ts, q, sell in zip(ts_arr, qty_arr, sell_arr, strict=True):
        m = mins.setdefault(ts - ts % 60_000, [0.0] * 6)
        i = 1 if sell else 0
        m[i] += q
        m[2 + i] += 1
        if q >= thr:
            m[4 + i] += q
    return [
        (symbol, k, v[0], v[1], int(v[2]), int(v[3]), v[4], v[5], thr)
        for k, v in sorted(mins.items())
    ]


_KLINE_COLS = (
    "symbol",
    "ts_ms",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "quote_volume",
    "trades",
    "taker_buy_base",
    "taker_buy_quote",
)
_KLINE_DDL = """CREATE TABLE IF NOT EXISTS {t} (
 symbol TEXT NOT NULL, ts_ms INTEGER NOT NULL, open REAL, high REAL, low REAL, close REAL,
 volume REAL, quote_volume REAL, trades INTEGER, taker_buy_base REAL, taker_buy_quote REAL,
 PRIMARY KEY (symbol, ts_ms)) WITHOUT ROWID"""
_BD_COLS = (
    "symbol",
    "ts_ms",
    "samples",
    *(f"bid_d{k}" for k in range(1, 6)),
    *(f"ask_d{k}" for k in range(1, 6)),
    *(f"imb{k}" for k in range(1, 6)),
)

# 取得元の定義。順番は取得の優先順(aggTradesとbookDepthは後)
DATASETS: dict[str, Dataset] = {
    d.name: d
    for d in (
        Dataset(
            "spot_klines",
            "spot_klines_1m",
            False,
            lambda s, k: f"spot/daily/klines/{s}/1m/{s}-1m-{k}",
            parse_klines,
            _KLINE_DDL.format(t="spot_klines_1m"),
            _KLINE_COLS,
        ),
        Dataset(
            "um_klines",
            "um_klines_1m",
            False,
            lambda s, k: f"futures/um/daily/klines/{s}/1m/{s}-1m-{k}",
            parse_klines,
            _KLINE_DDL.format(t="um_klines_1m"),
            _KLINE_COLS,
        ),
        Dataset(
            "metrics",
            "um_metrics_5m",
            False,
            lambda s, k: f"futures/um/daily/metrics/{s}/{s}-metrics-{k}",
            parse_metrics,
            """CREATE TABLE IF NOT EXISTS um_metrics_5m (
 symbol TEXT NOT NULL, ts_ms INTEGER NOT NULL, open_interest REAL, open_interest_value REAL,
 top_count_ls_ratio REAL, top_pos_ls_ratio REAL, global_ls_ratio REAL, taker_ls_vol_ratio REAL,
 PRIMARY KEY (symbol, ts_ms)) WITHOUT ROWID""",
            (
                "symbol",
                "ts_ms",
                "open_interest",
                "open_interest_value",
                "top_count_ls_ratio",
                "top_pos_ls_ratio",
                "global_ls_ratio",
                "taker_ls_vol_ratio",
            ),
        ),
        Dataset(
            "funding",
            "um_funding_rate",
            True,
            lambda s, k: f"futures/um/monthly/fundingRate/{s}/{s}-fundingRate-{k}",
            parse_funding,
            """CREATE TABLE IF NOT EXISTS um_funding_rate (
 symbol TEXT NOT NULL, ts_ms INTEGER NOT NULL, interval_hours INTEGER, rate REAL,
 PRIMARY KEY (symbol, ts_ms)) WITHOUT ROWID""",
            ("symbol", "ts_ms", "interval_hours", "rate"),
        ),
        Dataset(
            "premium",
            "um_premium_1m",
            True,
            lambda s, k: f"futures/um/monthly/premiumIndexKlines/{s}/1m/{s}-1m-{k}",
            parse_premium,
            """CREATE TABLE IF NOT EXISTS um_premium_1m (
 symbol TEXT NOT NULL, ts_ms INTEGER NOT NULL, open REAL, high REAL, low REAL, close REAL,
 PRIMARY KEY (symbol, ts_ms)) WITHOUT ROWID""",
            ("symbol", "ts_ms", "open", "high", "low", "close"),
        ),
        Dataset(
            "bookdepth",
            "um_bookdepth_5m",
            False,
            lambda s, k: f"futures/um/daily/bookDepth/{s}/{s}-bookDepth-{k}",
            parse_bookdepth,
            """CREATE TABLE IF NOT EXISTS um_bookdepth_5m (
 symbol TEXT NOT NULL, ts_ms INTEGER NOT NULL, samples INTEGER,
 bid_d1 REAL, bid_d2 REAL, bid_d3 REAL, bid_d4 REAL, bid_d5 REAL,
 ask_d1 REAL, ask_d2 REAL, ask_d3 REAL, ask_d4 REAL, ask_d5 REAL,
 imb1 REAL, imb2 REAL, imb3 REAL, imb4 REAL, imb5 REAL,
 PRIMARY KEY (symbol, ts_ms)) WITHOUT ROWID""",
            _BD_COLS,
        ),
        Dataset(
            "aggtrades",
            "spot_aggtrades_1m",
            False,
            lambda s, k: f"spot/daily/aggTrades/{s}/{s}-aggTrades-{k}",
            parse_aggtrades,
            """CREATE TABLE IF NOT EXISTS spot_aggtrades_1m (
 symbol TEXT NOT NULL, ts_ms INTEGER NOT NULL, buy_vol REAL, sell_vol REAL,
 buy_count INTEGER, sell_count INTEGER, big_buy_vol REAL, big_sell_vol REAL, big_threshold REAL,
 PRIMARY KEY (symbol, ts_ms)) WITHOUT ROWID""",
            (
                "symbol",
                "ts_ms",
                "buy_vol",
                "sell_vol",
                "buy_count",
                "sell_count",
                "big_buy_vol",
                "big_sell_vol",
                "big_threshold",
            ),
        ),
    )
}
_CORE = ("spot_klines", "um_klines", "metrics", "funding", "premium")

_LOG_DDL = """CREATE TABLE IF NOT EXISTS fetch_log (
 dataset TEXT NOT NULL, symbol TEXT NOT NULL, key TEXT NOT NULL, status TEXT NOT NULL,
 rows INTEGER, fetched_at TEXT, detail TEXT, PRIMARY KEY (dataset, symbol, key))"""


# {
#   "責務": {"open_db": "SQLiteを開き、全テーブルと取得記録を作る"},
#   "処理": ["親ディレクトリを作る", "WALで開く", "取得記録と各テーブルを作る"],
#   "引数": {"path": "SQLiteファイルのパス"},
#   "戻り値": {"conn": "接続"},
#   "副作用": {"ファイル": "無ければ作成する"}
# }
def open_db(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, timeout=60)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute(_LOG_DDL)
    for ds in DATASETS.values():
        conn.execute(ds.ddl)
    conn.commit()
    return conn


# {
#   "責務": {"periods": "取得する日(または月)のキー文字列を古い順に作る"},
#   "処理": ["日ごとなら from〜to のYYYY-MM-DD", "月ごとなら、月末が to 以前の月だけYYYY-MM"],
#   "引数": {"start": "開始日", "end": "終了日(含む)", "monthly": "月ごとか"},
#   "戻り値": {"keys": "(キー, 期間の最終日)のリスト"}
# }
def periods(start: date, end: date, monthly: bool) -> list[tuple[str, date]]:
    out: list[tuple[str, date]] = []
    if not monthly:
        d = start
        while d <= end:
            out.append((d.isoformat(), d))
            d += timedelta(days=1)
        return out
    y, m = start.year, start.month
    while True:
        last = date(y, m, calendar.monthrange(y, m)[1])
        if last > end:
            break
        out.append((f"{y:04d}-{m:02d}", last))
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return out


# {
#   "責務": {"Fetcher": "1件ずつ、最小間隔を守ってzipを取得する"},
#   "フィールド": {"delay": "リクエストの最小間隔(秒)", "_last": "直前のリクエスト時刻"}
# }
class Fetcher:
    # {
    #   "責務": {"__init__": "間隔を0.2秒未満にならないよう保持する"},
    #   "処理": ["delayを下限で切り上げる"],
    #   "引数": {"delay": "最小間隔(秒)"},
    #   "戻り値": []
    # }
    def __init__(self, delay: float = 0.25) -> None:
        self.delay = max(delay, MIN_DELAY_S)
        self._last = 0.0

    # {
    #   "責務": {"get": "URLのzip本体を取得する。404はNone、一時的な失敗は再試行する"},
    #   "処理": ["前回から間隔が足りなければ待つ", "取得する", "404ならNone", "5xx・通信失敗は待って最大3回試す"],
    #   "引数": {"url": "取得先"},
    #   "戻り値": {"body": "バイト列。404ならNone"},
    #   "エラー": {"RuntimeError": "再試行しても失敗した"}
    # }
    def get(self, url: str) -> bytes | None:
        err = ""
        for attempt in range(_RETRIES):
            wait = self.delay - (time.monotonic() - self._last)
            if wait > 0:
                time.sleep(wait)
            self._last = time.monotonic()
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            try:
                with urllib.request.urlopen(req, timeout=_TIMEOUT_S) as res:
                    body = res.read()
                self._last = time.monotonic()
                return body
            except urllib.error.HTTPError as e:
                if e.code == 404:
                    return None
                err = f"HTTP {e.code}"
            except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as e:
                err = f"{type(e).__name__}: {e}"
            time.sleep(2 * (attempt + 1))
        raise RuntimeError(err)


# {
#   "責務": {"parse_zip": "zipのバイト列から先頭のcsvを読み、取得元に応じて保存行にする"},
#   "処理": ["zipを開く", "先頭ファイルをテキストとして行ごとに読む", "取得元のparseに渡す"],
#   "引数": {"ds": "取得元の定義", "symbol": "銘柄", "body": "zipのバイト列"},
#   "戻り値": {"rows": "保存行のリスト"},
#   "エラー": {"zipfile.BadZipFile": "zipが壊れている"}
# }
def parse_zip(ds: Dataset, symbol: str, body: bytes) -> list[Row]:
    with zipfile.ZipFile(io.BytesIO(body)) as zf:
        name = zf.namelist()[0]
        with zf.open(name) as raw:
            text = io.TextIOWrapper(raw, encoding="utf-8", newline="")
            return ds.parse(symbol, csv.reader(text))


# {
#   "責務": {"run": "指定の取得元・銘柄・期間を順番に取得して保存する(続きから再開)"},
#   "処理": [
#     "取得元を優先順に、銘柄ごとに、古い期間から処理する",
#     "fetch_logで完了(ok/404)済みなら飛ばす",
#     "取得して解析し、行の保存と記録を1回のコミットで行う",
#     "404は記録して飛ばす(直近は未公開の可能性があるので記録しない)",
#     "その他の失敗はerrorとして記録して先へ進む(次回の実行で再試行)"
#   ],
#   "引数": {"conn": "接続", "datasets": "取得元名の列", "symbols": "銘柄の列", "start": "開始日", "end": "終了日(含む)", "fetcher": "取得器", "log": "進み具合を書く関数"},
#   "戻り値": {"stats": "取得元ごとの {ok, not_found, error, skipped, rows}"},
#   "副作用": {"SQLite": "各テーブルとfetch_logへ書く"}
# }
def run(
    conn: sqlite3.Connection,
    datasets: list[str],
    symbols: list[str],
    start: date,
    end: date,
    fetcher: Fetcher,
    log: Callable[[str], None] = print,
) -> dict[str, dict[str, int]]:
    today = datetime.now(UTC).date()
    stats: dict[str, dict[str, int]] = {}
    for dname in datasets:
        ds = DATASETS[dname]
        st = stats.setdefault(
            dname, dict.fromkeys(("ok", "not_found", "error", "skipped", "rows"), 0)
        )
        d_start = start
        syms = symbols
        if dname == "aggtrades":
            d_start = max(start, AGG_FROM)
            syms = [s for s in symbols if s in AGG_SYMBOLS]
        for sym in syms:
            done = {
                k
                for (k,) in conn.execute(
                    "SELECT key FROM fetch_log WHERE dataset=? AND symbol=? AND status IN ('ok','404')",
                    (dname, sym),
                )
            }
            for key, last in periods(d_start, end, ds.monthly):
                if key in done:
                    st["skipped"] += 1
                    continue
                url = BASE_URL + ds.path(sym, key) + ".zip"
                now = datetime.now(UTC).isoformat(timespec="seconds")
                try:
                    body = fetcher.get(url)
                    if body is None:
                        # 直近の404は未公開かもしれないので記録しない
                        if (today - last).days > _FRESH_DAYS:
                            conn.execute(
                                "INSERT OR REPLACE INTO fetch_log VALUES (?,?,?,?,?,?,?)",
                                (dname, sym, key, "404", 0, now, None),
                            )
                            conn.commit()
                        st["not_found"] += 1
                        continue
                    rows = parse_zip(ds, sym, body)
                    ph = ",".join("?" * len(ds.columns))
                    conn.executemany(
                        f"INSERT OR REPLACE INTO {ds.table} ({','.join(ds.columns)}) VALUES ({ph})",
                        rows,
                    )
                    conn.execute(
                        "INSERT OR REPLACE INTO fetch_log VALUES (?,?,?,?,?,?,?)",
                        (dname, sym, key, "ok", len(rows), now, None),
                    )
                    conn.commit()
                    st["ok"] += 1
                    st["rows"] += len(rows)
                except Exception as e:  # noqa: BLE001 失敗は記録して先へ進む
                    conn.rollback()
                    conn.execute(
                        "INSERT OR REPLACE INTO fetch_log VALUES (?,?,?,?,?,?,?)",
                        (dname, sym, key, "error", 0, now, f"{type(e).__name__}: {e}"[:300]),
                    )
                    conn.commit()
                    st["error"] += 1
                    log(f"error {dname} {sym} {key}: {e}")
                total = st["ok"] + st["not_found"] + st["error"]
                if total % 100 == 0:
                    log(f"{dname} {sym} {key} {st}")
            log(f"done {dname} {sym} {st}")
    return stats


# {
#   "責務": {"main": "コマンドの引数を読み、二重起動を防いで取得を実行する"},
#   "処理": ["引数を解釈する", "ロックを取る(取れなければ終了コード2)", "DBを開いて run を呼ぶ", "失敗があれば終了コード1"],
#   "引数": {"argv": "引数の列(省略時はコマンドライン)"},
#   "戻り値": {"code": "終了コード(0成功、1失敗あり、2二重起動)"},
#   "副作用": {"ファイル": "DBと同じ場所に .lock を作る"}
# }
def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="python -m fx_trader.sources.binance_vision",
        description="Binance公開データ(data.binance.vision)を取得してSQLiteへ保存する。再実行で続きから。",
    )
    p.add_argument(
        "--dataset",
        default="all",
        help=f"カンマ区切り。{', '.join(DATASETS)} / core(先頭5つ) / all(既定。bookdepth, aggtradesは最後)",
    )
    p.add_argument("--symbols", default=",".join(SYMBOLS), help="カンマ区切りの銘柄")
    p.add_argument(
        "--from", dest="start", default=DEFAULT_FROM.isoformat(), help="開始日 YYYY-MM-DD"
    )
    p.add_argument("--to", dest="end", default=None, help="終了日 YYYY-MM-DD(既定は昨日のUTC)")
    p.add_argument("--db", default=str(DEFAULT_DB), help="保存先SQLite")
    p.add_argument(
        "--delay", type=float, default=0.25, help="リクエスト間隔(秒)。0.2未満にはならない"
    )
    a = p.parse_args(argv)
    if a.dataset == "all":
        names = list(DATASETS)
    elif a.dataset == "core":
        names = list(_CORE)
    else:
        names = [n.strip() for n in a.dataset.split(",") if n.strip()]
    bad = [n for n in names if n not in DATASETS]
    if bad:
        p.error(f"未知の取得元: {bad}")
    start = date.fromisoformat(a.start)
    end = date.fromisoformat(a.end) if a.end else datetime.now(UTC).date() - timedelta(days=1)
    db = Path(a.db)
    db.parent.mkdir(parents=True, exist_ok=True)
    try:
        with single_instance(db.with_suffix(".lock")):
            stats = run(
                open_db(db),
                names,
                [s.strip() for s in a.symbols.split(",") if s.strip()],
                start,
                end,
                Fetcher(a.delay),
                lambda m: print(m, flush=True),
            )
    except AlreadyRunning:
        print("別の取得が実行中です", file=sys.stderr)
        return 2
    print("summary", stats, flush=True)
    return 1 if any(s["error"] for s in stats.values()) else 0


if __name__ == "__main__":
    sys.exit(main())
