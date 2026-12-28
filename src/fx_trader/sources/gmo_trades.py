# {
#   "責務": {"gmo_trades": "GMOコインの公開約定ファイル(日ごとのcsv.gz)を取得し、約定の配列にする"},
#   "補足": [
#     "個人利用の調査用。URLは https://api.coin.z.com/data/trades/{SYM}/YYYY/MM/YYYYMMDD_SYM.csv.gz",
#     "リクエストは1件ずつ、間隔を0.3秒以上あける。User-Agentは fx-trader-research",
#     "取得した日は保存先に置き、あれば再取得しません(取引所に負担をかけない)",
#     "列は 銘柄、売買の向き(side)、数量、価格、時刻(UTC)。取引所(現物)の約定です",
#     "設計は docs/features/capitulation-leadlag.md です"
#   ]
# }
import csv
import gzip
import io
import os
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path

import numpy as np

from fx_trader.http import FetchError, HttpStatusError, RateLimiter, get_bytes
from fx_trader.sources import SourceError, finite_float

BASE_URL = "https://api.coin.z.com/data/trades"
USER_AGENT = "fx-trader-research"
MIN_DELAY_S = 0.3


# {
#   "責務": {"Trades": "1日分の約定を、時刻の昇順の配列で保持する"},
#   "フィールド": {
#     "t_s": "約定の時刻(UTCエポック秒、小数はミリ秒)", "price": "価格", "size": "数量",
#     "buy": "買い手が主導した約定ならTrue(side=BUY)"
#   }
# }
@dataclass(frozen=True, eq=False)
class Trades:
    t_s: np.ndarray
    price: np.ndarray
    size: np.ndarray
    buy: np.ndarray


# {
#   "責務": {"trades_url": "銘柄と日から、約定ファイルのURLを作る"},
#   "引数": {"symbol": "銘柄(BTCなど)", "day": "日(UTC)"},
#   "戻り値": {"url": "URL"}
# }
def trades_url(symbol: str, day: date) -> str:
    return f"{BASE_URL}/{symbol}/{day:%Y/%m}/{day:%Y%m%d}_{symbol}.csv.gz"


# {
#   "責務": {"parse_trades": "csv.gzの本文を、約定の配列にする"},
#   "処理": [
#     "列の名前で読む(timestamp、side、size、price)",
#     "価格と数量は有限の数値だけ受け付ける", "時刻順に並べる"
#   ],
#   "引数": {"body": "gzipしたcsvのバイト列"},
#   "戻り値": {"trades": "約定。行がなければ長さ0"},
#   "エラー": {
#     "FetchError": "必要な列がない、壊れたファイル",
#     "SourceError": "価格または数量がNaNや無限大"
#   }
# }
def parse_trades(body: bytes) -> Trades:
    try:
        text = gzip.decompress(body).decode("utf-8")
        rows = list(csv.DictReader(io.StringIO(text)))
        times = [_epoch_s(row["timestamp"]) for row in rows]
        price = [finite_float(row["price"]) for row in rows]
        size = [finite_float(row["size"]) for row in rows]
        buy = [row["side"].upper() == "BUY" for row in rows]
    except (OSError, EOFError, KeyError, ValueError, UnicodeDecodeError) as error:
        raise FetchError(f"約定ファイルを読めません: {error}") from error
    order = np.argsort(np.asarray(times, dtype=float), kind="stable")
    return Trades(
        np.asarray(times, dtype=float)[order],
        np.asarray(price, dtype=float)[order],
        np.asarray(size, dtype=float)[order],
        np.asarray(buy, dtype=bool)[order],
    )


# {
#   "責務": {"_epoch_s": "約定の時刻の文字列を、UTCエポック秒にする"},
#   "引数": {"text": "2025-06-01 00:00:00.123 や ISO形式(時刻帯がなければUTC)"},
#   "戻り値": {"seconds": "秒(小数あり)"}
# }
def _epoch_s(text: str) -> float:
    moment = datetime.fromisoformat(text.strip().replace("Z", "+00:00"))
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=UTC)
    return moment.timestamp()


# {
#   "責務": {"fetch_day": "1日分の約定を取得する。保存先にあれば読み、なければ取得して置く"},
#   "処理": [
#     "保存先に日のファイルがあれば読む。切れた控えは捨て、非有限の値を含む控えは残す",
#     "なければ間隔を守って取得し、保存してから読む(控えの置換は完成したものだけ)"
#   ],
#   "引数": {
#     "symbol": "銘柄", "day": "日", "limiter": "呼び出し間隔(RateLimiter(MIN_DELAY_S)以上)",
#     "cache_dir": "保存先。Noneなら保存しない", "opener": "urlopen互換の関数(テスト用)"
#   },
#   "戻り値": {"trades": "約定。ファイルがない日(404)はNone"},
#   "副作用": {"ファイル": "cache_dirに日のcsv.gzを書く", "通信": "GMOの公開ファイルを1件取得する"},
#   "エラー": {
#     "FetchError": "再試行を使い切った、壊れたファイル",
#     "SourceError": "非有限の値を含む控えが残り、取り直しが404だった(その日を欠けにしない)"
#   }
# }
def fetch_day(
    symbol: str,
    day: date,
    limiter: RateLimiter,
    *,
    cache_dir: Path | None = None,
    opener: Callable | None = None,
) -> Trades | None:
    path = None if cache_dir is None else cache_dir / f"{day:%Y%m%d}_{symbol}.csv.gz"
    # 非有限の控えを読めなかった時の失敗。取り直しが404のときに伝える
    cached_failure: SourceError | None = None
    if path is not None and path.exists():
        try:
            return parse_trades(path.read_bytes())
        except FetchError:
            # 途中で切れた控えは捨てて、下で取り直す（捨てないと毎回同じ失敗になる）
            path.unlink(missing_ok=True)
        except SourceError as cached_error:
            # NaNを含む控えは消さずに残し、下で取り直す。取り直しが失敗しても、
            # 共有の控えは非有限のまま残り、読み手は拒否できる（消すと欠けとして誤読される）
            cached_failure = cached_error
    options = {} if opener is None else {"opener": opener}
    try:
        body = get_bytes(trades_url(symbol, day), limiter=limiter, user_agent=USER_AGENT, **options)
    except HttpStatusError as error:
        if error.status == 404:
            if cached_failure is not None:
                # 非有限の控えが残ったまま取り直しが無いと、その日が黙って欠けになるため失敗にする
                raise cached_failure from error
            return None
        raise
    trades = parse_trades(body)
    if path is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        # 書き手ごとに一意な一時ファイルに書いてから置き換え、並行や中断でも完全な控えだけを残す
        temporary = path.with_name(f"{path.name}.{uuid.uuid4().hex}.tmp")
        try:
            temporary.write_bytes(body)
            os.replace(temporary, path)
        except BaseException:
            # 失敗した一時ファイルは残さない
            temporary.unlink(missing_ok=True)
            raise
    return trades


# {
#   "責務": {"fetch_days": "続く複数日の約定を取得して、時刻順に1つにつなぐ"},
#   "引数": {
#     "symbol": "銘柄", "first": "最初の日", "days": "日数", "cache_dir": "保存先",
#     "min_delay_s": "呼び出しの最小の間隔(秒)。0.3未満にはできない", "opener": "テスト用"
#   },
#   "戻り値": {"trades": "つないだ約定。1日もなければ長さ0"},
#   "エラー": {"ValueError": "間隔が0.3秒未満", "FetchError": "取得の失敗"}
# }
def fetch_days(
    symbol: str,
    first: date,
    days: int,
    *,
    cache_dir: Path | None = None,
    min_delay_s: float = MIN_DELAY_S,
    opener: Callable | None = None,
) -> Trades:
    if min_delay_s < MIN_DELAY_S:
        raise ValueError(f"間隔は{MIN_DELAY_S}秒以上にします")
    limiter = RateLimiter(min_delay_s)
    parts = []
    for offset in range(days):
        day = date.fromordinal(first.toordinal() + offset)
        found = fetch_day(symbol, day, limiter, cache_dir=cache_dir, opener=opener)
        if found is not None and len(found.t_s):
            parts.append(found)
    if not parts:
        empty = np.empty(0)
        return Trades(empty, empty, empty, empty.astype(bool))
    return Trades(
        *(np.concatenate([getattr(p, f) for p in parts]) for f in ("t_s", "price", "size", "buy"))
    )
