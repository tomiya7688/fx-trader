# {
#   "責務": {"test_gmo_trades": "GMOの公開約定ファイルの取得部品を、偽の取得関数で検査する"},
#   "補足": ["ネットワークは使いません"]
# }
import gzip
from datetime import date
from urllib.error import HTTPError

import numpy as np
import pytest

from fx_trader.http import FetchError, RateLimiter
from fx_trader.sources import SourceError
from fx_trader.sources.gmo_trades import (
    USER_AGENT,
    fetch_day,
    fetch_days,
    parse_trades,
    trades_url,
)

CSV = (
    "symbol,side,size,price,timestamp\n"
    "BTC,SELL,0.01,100.5,2025-06-01 00:00:01.500\n"
    "BTC,BUY,0.02,100.6,2025-06-01 00:00:00.250\n"
)


# {"責務": {"_Response": "urlopenの応答の代わり"}}
class _Response:
    def __init__(self, body: bytes) -> None:
        self.body = body

    def __enter__(self):
        return self

    def __exit__(self, *args) -> None:
        return None

    def read(self) -> bytes:
        return self.body


# {"責務": {"test_url_and_parse": "URLの形と、列の読み取り(時刻順、向き)"}}
def test_url_and_parse():
    assert trades_url("BTC", date(2025, 6, 1)) == (
        "https://api.coin.z.com/data/trades/BTC/2025/06/20250601_BTC.csv.gz"
    )
    trades = parse_trades(gzip.compress(CSV.encode()))
    assert list(trades.buy) == [True, False] and trades.t_s[1] - trades.t_s[0] == 1.25
    assert trades.price[0] == 100.6


# {"責務": {"test_headers_and_cache": "名乗る名前を付け、保存した日は再取得しない。404は日なし"}}
def test_user_agent_cache_and_404(tmp_path):
    seen = []

    def opener(request, timeout):
        seen.append(request.get_header("User-agent"))
        if request.full_url.endswith("20250602_BTC.csv.gz"):
            raise HTTPError(request.full_url, 404, "x", None, None)
        return _Response(gzip.compress(CSV.encode()))

    limiter = RateLimiter(0.0)
    assert (
        fetch_day("BTC", date(2025, 6, 1), limiter, cache_dir=tmp_path, opener=opener) is not None
    )
    fetch_day("BTC", date(2025, 6, 1), limiter, cache_dir=tmp_path, opener=opener)
    assert fetch_day("BTC", date(2025, 6, 2), limiter, cache_dir=tmp_path, opener=opener) is None
    assert seen == [USER_AGENT, USER_AGENT] and USER_AGENT == "fx-trader-research"


# {"責務": {"test_min_delay": "0.3秒未満の間隔は拒否し、複数日はつなぐ"}}
def test_min_delay_and_join(tmp_path):
    with pytest.raises(ValueError):
        fetch_days("BTC", date(2025, 6, 1), 2, min_delay_s=0.1)
    joined = fetch_days(
        "BTC", date(2025, 6, 1), 2, opener=lambda r, timeout: _Response(gzip.compress(CSV.encode()))
    )
    assert len(joined.t_s) == 4


# {"責務": {"test_truncated_cache_is_refetched": "切れた控えは捨てて取り直す"}}
def test_truncated_cache_is_refetched(tmp_path):
    calls = []

    def opener(request, timeout):
        calls.append(request.full_url)
        return _Response(gzip.compress(CSV.encode()))

    limiter = RateLimiter(0.0)
    path = tmp_path / "20250601_BTC.csv.gz"
    fetch_day("BTC", date(2025, 6, 1), limiter, cache_dir=tmp_path, opener=opener)
    # 書込み中に止まった状態を再現: 控えを先頭半分だけにする
    whole = path.read_bytes()
    path.write_bytes(whole[: len(whole) // 2])
    trades = fetch_day("BTC", date(2025, 6, 1), limiter, cache_dir=tmp_path, opener=opener)
    assert trades is not None and len(trades.t_s) == 2
    assert len(calls) == 2
    assert parse_trades(path.read_bytes()) is not None
    # 途中の一時ファイルを残さない
    assert sorted(p.name for p in tmp_path.iterdir()) == ["20250601_BTC.csv.gz"]


# {"責務": {"test_refetch_failure_is_reported": "壊れた約定はFetchErrorにし控えを作らない"}}
def test_bad_download_is_not_cached(tmp_path):
    def opener(request, timeout):
        return _Response(b"not gzip")

    limiter = RateLimiter(0.0)
    with pytest.raises(FetchError):
        fetch_day("BTC", date(2025, 6, 1), limiter, cache_dir=tmp_path, opener=opener)
    assert not (tmp_path / "20250601_BTC.csv.gz").exists()


# {
#   "責務": {
#     "test_non_finite_price_or_size_is_rejected": "NaNと無限大の価格・数量をSourceErrorで拒否する"
#   },
#   "処理": ["価格または数量を非有限にしたcsv.gzを読み、SourceErrorになることを確かめる"],
#   "引数": {"column": "非有限にする列", "value": "NaN等の文字列"},
#   "戻り値": []
# }
@pytest.mark.parametrize(
    ("column", "value"),
    [
        ("price", "nan"),
        ("price", "inf"),
        ("price", "-Infinity"),
        ("size", "nan"),
        ("size", "1e400"),
    ],
)
def test_non_finite_price_or_size_is_rejected(column, value):
    rows = CSV.splitlines()
    fields = rows[1].split(",")
    fields[{"size": 2, "price": 3}[column]] = value
    rows[1] = ",".join(fields)
    with pytest.raises(SourceError):
        parse_trades(gzip.compress("\n".join(rows).encode()))


# {"責務": {"test_cached_non_finite_is_refetched": "NaNを含む控えは捨てて取り直す"}}
def test_cached_non_finite_is_refetched(tmp_path):
    calls = []

    def opener(request, timeout):
        calls.append(request.full_url)
        return _Response(gzip.compress(CSV.encode()))

    limiter = RateLimiter(0.0)
    path = tmp_path / "20250601_BTC.csv.gz"
    path.write_bytes(gzip.compress(CSV.replace("100.6", "nan").encode()))
    trades = fetch_day("BTC", date(2025, 6, 1), limiter, cache_dir=tmp_path, opener=opener)
    assert trades is not None and len(calls) == 1
    assert bool(np.isfinite(trades.price).all())


# {
#   "責務": {
#     "test_cached_non_finite_survives_failed_refetch":
#       "NaNの控えは取り直しに失敗しても消さず、他の読み手が拒否できるようにする"
#   },
#   "処理": ["NaNの控えを置き、取り直しを壊れた本文にして失敗させ、控えが残ることを確かめる"],
#   "引数": {"tmp_path": "一時の保存先"},
#   "戻り値": []
# }
def test_cached_non_finite_survives_failed_refetch(tmp_path):
    def opener(request, timeout):
        return _Response(b"not gzip")

    limiter = RateLimiter(0.0)
    path = tmp_path / "20250601_BTC.csv.gz"
    path.write_bytes(gzip.compress(CSV.replace("100.6", "nan").encode()))
    with pytest.raises(FetchError):
        fetch_day("BTC", date(2025, 6, 1), limiter, cache_dir=tmp_path, opener=opener)
    assert path.exists()
    with pytest.raises(SourceError):
        parse_trades(path.read_bytes())


# {
#   "責務": {
#     "test_cached_non_finite_with_404_refetch_is_source_error":
#       "NaNの控えが残り取り直しが404のときは、その日を欠けにせずSourceErrorにする"
#   },
#   "処理": ["NaNの控えを置き、取り直しを404にして、SourceErrorになり控えが残ることを確かめる"],
#   "引数": {"tmp_path": "一時の保存先"},
#   "戻り値": []
# }
def test_cached_non_finite_with_404_refetch_is_source_error(tmp_path):
    def opener(request, timeout):
        raise HTTPError(request.full_url, 404, "x", None, None)

    limiter = RateLimiter(0.0)
    path = tmp_path / "20250601_BTC.csv.gz"
    path.write_bytes(gzip.compress(CSV.replace("100.6", "nan").encode()))
    with pytest.raises(SourceError):
        fetch_day("BTC", date(2025, 6, 1), limiter, cache_dir=tmp_path, opener=opener)
    assert path.exists()
