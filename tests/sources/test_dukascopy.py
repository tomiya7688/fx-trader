import datetime as dt
import lzma
import struct
import zipfile

import numpy as np
import pytest

from fx_trader.http import HttpStatusError
from fx_trader.sources.dukascopy import (
    _ROW,
    candle_url,
    download_month,
    fetch_day,
    load_minutes,
    parse_candles,
)


def _body(rows):
    data = np.array(rows, dtype=_ROW)
    return lzma.compress(data.tobytes(), format=lzma.FORMAT_ALONE)


def test_url_uses_zero_based_month():
    url = candle_url("USDJPY", dt.date(2025, 1, 2), "BID")
    assert url.endswith("/USDJPY/2025/00/02/BID_candles_min_1.bi5")


def test_parse_scales_and_drops_empty_minutes():
    day = dt.date(2025, 1, 2)
    body = _body(
        [(0, 150123, 150130, 150100, 150140, 1.5), (60, 150130, 150130, 150130, 150130, 0.0)]
    )
    out = parse_candles(body, day, 1e3)
    assert out["ts"].tolist() == [int(dt.datetime(2025, 1, 2, tzinfo=dt.UTC).timestamp() * 1000)]
    assert out["open"][0] == pytest.approx(150.123)
    assert out["high"][0] == pytest.approx(150.140) and out["low"][0] == pytest.approx(150.100)
    assert parse_candles(b"", day, 1e3)["ts"].size == 0


def test_fetch_day_joins_sides_and_treats_404_as_empty():
    day = dt.date(2025, 1, 2)
    bid = _body([(0, 100000, 100010, 99990, 100020, 1.0), (60, 1, 1, 1, 1, 1.0)])
    ask = _body([(0, 100005, 100015, 99995, 100025, 1.0)])

    def get(url):
        return bid if "BID" in url else ask

    out = fetch_day("EURUSD", day, get)
    assert out["ts"].size == 1
    assert out["ask_open"][0] - out["bid_open"][0] == pytest.approx(0.00005)

    def missing(url):
        raise HttpStatusError(404, url)

    assert fetch_day("EURUSD", day, missing)["ts"].size == 0


def test_download_month_saves_and_loads(tmp_path):
    calls = []

    def get(url):
        calls.append(url)
        return _body([(3600, 100000, 100000, 100000, 100000, 1.0)])

    rows = download_month(tmp_path, "EURUSD", 2024, 2, get, today=dt.date(2024, 4, 1))
    # 2024年2月は29日。土曜(4日)を除く
    assert rows == 25 and len(calls) == 50
    # 2回目は控えがあるので取得しない
    assert download_month(tmp_path, "EURUSD", 2024, 2, get, today=dt.date(2024, 4, 1)) == -1
    # 作りかけの月は保存しない
    assert download_month(tmp_path, "EURUSD", 2024, 3, get, today=dt.date(2024, 3, 10)) == -1
    start = int(dt.datetime(2024, 2, 1, tzinfo=dt.UTC).timestamp() * 1000)
    out = load_minutes(tmp_path, "EURUSD", start, start + 2 * 86_400_000)
    assert out["ts"].size == 2 and out["bid_close"][0] == pytest.approx(1.0)


def test_truncated_month_file_is_downloaded_again(tmp_path):
    calls = []

    def get(url):
        calls.append(url)
        return _body([(3600, 100000, 100000, 100000, 100000, 1.0)])

    today = dt.date(2024, 4, 1)
    assert download_month(tmp_path, "EURUSD", 2024, 2, get, today=today) == 25
    # 書込み中に止まった状態を再現: 控えを先頭半分だけにする
    path = tmp_path / "EURUSD" / "2024-02.npz"
    whole = path.read_bytes()
    path.write_bytes(whole[: len(whole) // 2])
    calls.clear()
    # 切れた控えは捨てて取り直す(-1で止まらない)
    assert download_month(tmp_path, "EURUSD", 2024, 2, get, today=today) == 25
    assert len(calls) == 50
    start = int(dt.datetime(2024, 2, 1, tzinfo=dt.UTC).timestamp() * 1000)
    assert load_minutes(tmp_path, "EURUSD", start, start + 2 * 86_400_000)["ts"].size == 2
    # 途中の一時ファイルを残さない
    assert sorted(p.name for p in path.parent.iterdir()) == ["2024-02.npz"]


def test_month_file_missing_a_price_array_is_downloaded_again(tmp_path):
    calls = []

    def get(url):
        calls.append(url)
        return _body([(3600, 100000, 100000, 100000, 100000, 1.0)])

    today = dt.date(2024, 4, 1)
    # 時刻だけあって価格の配列が欠けた控えは、読めても使えないので取り直す
    path = tmp_path / "EURUSD" / "2024-02.npz"
    path.parent.mkdir(parents=True)
    np.savez_compressed(path, ts=np.zeros(3, dtype=np.int64))
    assert download_month(tmp_path, "EURUSD", 2024, 2, get, today=today) == 25
    assert len(calls) == 50


def test_corrupt_price_data_is_downloaded_again(tmp_path):
    # 目次は読めるが、データの圧縮部分が壊れた控え(zlib.errorやBadZipFileになる)は取り直す
    calls = []

    def get(url):
        calls.append(url)
        return _body([(3600, 100000, 100000, 100000, 100000, 1.0)])

    today = dt.date(2024, 4, 1)
    assert download_month(tmp_path, "EURUSD", 2024, 2, get, today=today) == 25
    path = tmp_path / "EURUSD" / "2024-02.npz"
    with zipfile.ZipFile(path) as archive:
        info = archive.getinfo("ts.npy")
    raw = bytearray(path.read_bytes())
    # ローカルのヘッダの長さ(名前と追加欄)を読み、圧縮データの範囲を壊す
    name_len, extra_len = struct.unpack_from("<HH", raw, info.header_offset + 26)
    start = info.header_offset + 30 + name_len + extra_len
    for index in range(start, start + info.compress_size):
        raw[index] ^= 0xFF
    path.write_bytes(bytes(raw))
    calls.clear()
    assert download_month(tmp_path, "EURUSD", 2024, 2, get, today=today) == 25
    assert len(calls) == 50
