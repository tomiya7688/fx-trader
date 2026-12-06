# {
#   "責務": {"dukascopy": "Dukascopyの公開データから1分足の買値と売値を取り、月ごとに保存する"},
#   "補足": [
#     "取得先は datafeed.dukascopy.com の {銘柄}/{年}/{月-1}/{日}/{BID|ASK}_candles_min_1.bi5 です",
#     "中身はLZMAで圧縮した24バイトの行の並びです(日の始めからの秒、始値、終値、安値、高値、数量)",
#     "価格は整数で、円の組は1000、他の組は100000で割ります",
#     "保存は SQLite ではなく、銘柄と月ごとの npz です(量が多いため)。flows の Quotes で読めます",
#     "取得先は間隔が短いと429を返すので、呼び出しの間隔を空けます。規約は利用者が確認します"
#   ]
# }
import datetime as dt
import lzma
import os
import uuid
import zipfile
import zlib
from collections.abc import Callable, Iterable
from pathlib import Path

import numpy as np

from fx_trader.http import HttpStatusError, RateLimiter, get_bytes

BASE_URL = "https://datafeed.dukascopy.com/datafeed"
_ROW = np.dtype(
    [
        ("sec", ">u4"),
        ("open", ">u4"),
        ("close", ">u4"),
        ("low", ">u4"),
        ("high", ">u4"),
        ("volume", ">f4"),
    ]
)
_DAY_MS = 86_400_000
_FIELDS = ("open", "high", "low", "close")
# 月の控えに入る配列の名前(時刻と、買値・売値の4価格)
_EXPECTED_KEYS = frozenset(
    {"ts"} | {f"{side}_{name}" for side in ("bid", "ask") for name in _FIELDS}
)


# {
#   "責務": {"price_scale": "銘柄の整数の価格を割る値を返す"},
#   "引数": {"pair": "6文字の銘柄(例 USDJPY)"},
#   "戻り値": {"scale": "円の組は1000、他は100000"}
# }
def price_scale(pair: str) -> float:
    return 1e3 if pair.endswith("JPY") else 1e5


# {
#   "責務": {"candle_url": "1日分の1分足のファイルのURLを返す"},
#   "処理": ["月は0から数える"],
#   "引数": {"pair": "銘柄", "day": "UTCの日付", "side": "BIDかASK"},
#   "戻り値": {"url": "URL"}
# }
def candle_url(pair: str, day: dt.date, side: str) -> str:
    folder = f"{BASE_URL}/{pair}/{day.year:04d}/{day.month - 1:02d}/{day.day:02d}"
    return f"{folder}/{side}_candles_min_1.bi5"


# {
#   "責務": {"parse_candles": "1日分の圧縮した1分足を、時刻と価格の配列にする"},
#   "処理": [
#     "空なら0行を返す",
#     "LZMAを展開し、24バイトの行として読む",
#     "時刻は日の始めのUTCミリ秒に秒を足す。価格は割る値で割る",
#     "数量が0の足(取引の無い分の埋め)は除く"
#   ],
#   "引数": {"body": "圧縮した本文", "day": "UTCの日付", "scale": "価格を割る値"},
#   "戻り値": {"candles": "ts、open、high、low、close の配列の辞書"},
#   "エラー": {"ValueError": "行の長さが24の倍数でない"}
# }
def parse_candles(body: bytes, day: dt.date, scale: float) -> dict[str, np.ndarray]:
    empty = {"ts": np.zeros(0, dtype=np.int64)} | {k: np.zeros(0) for k in _FIELDS}
    if not body:
        return empty
    raw = lzma.decompress(body)
    if len(raw) % _ROW.itemsize:
        raise ValueError(f"行の長さが違います: {len(raw)}")
    rows = np.frombuffer(raw, dtype=_ROW)
    rows = rows[rows["volume"] > 0]
    start = (day - dt.date(1970, 1, 1)).days * _DAY_MS
    out = {"ts": start + rows["sec"].astype(np.int64) * 1000}
    for name in _FIELDS:
        out[name] = rows[name].astype(np.float64) / scale
    return out


# {
#   "責務": {"fetch_day": "1日分の買値と売値の1分足を取得し、両方がそろう分だけ返す"},
#   "処理": [
#     "買値と売値のファイルを取得する。404は取引の無い日として空にする",
#     "両方にある分の、始値・高値・安値・終値を並べる"
#   ],
#   "引数": {"pair": "銘柄", "day": "UTCの日付", "get": "URLから本文を返す関数"},
#   "戻り値": {"candles": "ts と bid_open..ask_close の配列の辞書"}
# }
def fetch_day(pair: str, day: dt.date, get: Callable[[str], bytes]) -> dict[str, np.ndarray]:
    scale = price_scale(pair)
    sides = {}
    for side in ("BID", "ASK"):
        try:
            body = get(candle_url(pair, day, side))
        except HttpStatusError as error:
            if error.status == 404:
                body = b""
            else:
                raise
        sides[side] = parse_candles(body, day, scale)
    ts, left, right = np.intersect1d(
        sides["BID"]["ts"], sides["ASK"]["ts"], assume_unique=True, return_indices=True
    )
    out = {"ts": ts}
    for name in _FIELDS:
        out[f"bid_{name}"] = sides["BID"][name][left]
        out[f"ask_{name}"] = sides["ASK"][name][right]
    return out


# {
#   "責務": {"month_path": "銘柄と月の控えのパスを返す"},
#   "引数": {"root": "控えのフォルダ", "pair": "銘柄", "year": "年", "month": "月"},
#   "戻り値": {"path": "npzのパス"}
# }
def month_path(root: Path, pair: str, year: int, month: int) -> Path:
    return Path(root) / pair / f"{year:04d}-{month:02d}.npz"


# {
#   "責務": {"download_month": "1か月分を日ごとに取得して、控えに保存する"},
#   "処理": [
#     "控えがあり、上書きしない場合は何もしない",
#     "月の平日と日曜(週の始まり)の各日を取得してつなげる",
#     "今日以後の日は取得しない(作りかけの日を控えにしない)"
#   ],
#   "引数": {
#     "root": "控えのフォルダ", "pair": "銘柄", "year": "年", "month": "月",
#     "get": "URLから本文を返す関数", "today": "今日(UTC)", "overwrite": "上書きするか"
#   },
#   "戻り値": {"rows": "保存した分の数。何もしなければ-1"},
#   "副作用": {"ファイル": "npzを書く"}
# }
def download_month(
    root: Path,
    pair: str,
    year: int,
    month: int,
    get: Callable[[str], bytes],
    today: dt.date,
    overwrite: bool = False,
) -> int:
    path = month_path(root, pair, year, month)
    if path.exists() and not overwrite:
        if _readable(path):
            return -1
        # 途中で切れた控えは捨てて、下で取り直す（捨てないと毎回同じ失敗になる）
        # 並行の呼出しが先に消していても、再取得へ進む
        path.unlink(missing_ok=True)
    first = dt.date(year, month, 1)
    following = dt.date(year + month // 12, month % 12 + 1, 1)
    if first >= today:
        return -1
    parts = []
    day = first
    while day < following and day < today:
        # 土曜は取引がない
        if day.weekday() != 5:
            parts.append(fetch_day(pair, day, get))
        day += dt.timedelta(days=1)
    merged = {key: np.concatenate([p[key] for p in parts]) for key in parts[0]} if parts else {}
    # 作りかけの月(今日を含む月)は保存しない
    if following > today:
        return -1
    path.parent.mkdir(parents=True, exist_ok=True)
    # 書き手ごとに一意な一時ファイルに書いてから置き換え、並行や中断でも完全な控えだけを残す
    temporary = path.with_name(f"{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with open(temporary, "wb") as handle:
            np.savez_compressed(handle, **merged)
        os.replace(temporary, path)
    except BaseException:
        # 失敗した一時ファイルは残さない
        temporary.unlink(missing_ok=True)
        raise
    return int(merged["ts"].size) if merged else 0


# {
#   "責務": {"_readable": "控えのnpzが読めて、時刻の配列があるかを返す"},
#   "処理": ["開いて時刻の配列を読む。読めなければ偽"],
#   "引数": {"path": "控えのパス"},
#   "戻り値": {"readable": "読めて時刻があれば真"}
# }
def _readable(path: Path) -> bool:
    try:
        with np.load(path) as saved:
            # 保存するキーがすべてあり、どれも1次元で読めるかを確かめる(一部の欠けた控えを通さない)
            if not _EXPECTED_KEYS <= set(saved.files):
                return False
            return all(saved[key].ndim == 1 for key in _EXPECTED_KEYS)
    except OSError, ValueError, EOFError, zipfile.BadZipFile, zlib.error:
        return False


# {
#   "責務": {"downloader": "間隔を守って取得する関数を返す"},
#   "引数": {"min_interval_s": "呼び出しの最小の間隔(秒)"},
#   "戻り値": {"get": "URLから本文を返す関数"}
# }
def downloader(min_interval_s: float = 0.5) -> Callable[[str], bytes]:
    limiter = RateLimiter(min_interval_s)

    def get(url: str) -> bytes:
        return get_bytes(url, limiter=limiter, retries=5)

    return get


# {
#   "責務": {"load_minutes": "控えから、期間の1分足の買値と売値を読む"},
#   "処理": ["期間にかかる月の控えを読み、つなげて期間で切る。控えの無い月は飛ばす"],
#   "引数": {"root": "控えのフォルダ", "pair": "銘柄", "start_ms": "始め", "end_ms": "終わり"},
#   "戻り値": {"candles": "ts と bid_open..ask_close の配列の辞書"}
# }
def load_minutes(root: Path, pair: str, start_ms: int, end_ms: int) -> dict[str, np.ndarray]:
    start = dt.datetime.fromtimestamp(start_ms / 1000, dt.UTC).date().replace(day=1)
    end = dt.datetime.fromtimestamp((end_ms - 1) / 1000, dt.UTC).date()
    parts = []
    month = start
    while month <= end:
        path = month_path(root, pair, month.year, month.month)
        if path.exists():
            with np.load(path) as saved:
                if "ts" in saved.files:
                    parts.append({key: saved[key] for key in saved.files})
        month = dt.date(month.year + month.month // 12, month.month % 12 + 1, 1)
    if not parts:
        return {"ts": np.zeros(0, dtype=np.int64)}
    merged = {key: np.concatenate([p[key] for p in parts]) for key in parts[0]}
    keep = (merged["ts"] >= start_ms) & (merged["ts"] < end_ms)
    return {key: value[keep] for key, value in merged.items()}


# {
#   "責務": {"months": "期間の(年, 月)を古い順に返す"},
#   "引数": {"start": "最初の月の日", "end": "最後の月の日(含む)"},
#   "戻り値": {"months": "(年, 月)の列"}
# }
def months(start: dt.date, end: dt.date) -> Iterable[tuple[int, int]]:
    month = start.replace(day=1)
    while month <= end:
        yield month.year, month.month
        month = dt.date(month.year + month.month // 12, month.month % 12 + 1, 1)
