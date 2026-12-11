"""記録が止まっていないかを、保存先の最後の時刻で確かめる部品を調べます。"""

import sqlite3
from contextlib import closing

from fx_trader import freshness
from fx_trader.leadlag.feeds import DEFAULT_PAIRS


# {
#   "責務": {"_database": "気配の表と先行遅行の表を、指定の時刻で作る"},
#   "引数": {"directory": "保存先", "price_ms": "価格の最後の時刻", "lead_ms": "先行の最後の時刻"},
#   "戻り値": []
# }
def _database(directory, price_ms: int, lead_ms: int) -> None:
    with sqlite3.connect(directory / "fx_trader.sqlite3") as db:
        db.execute(
            "CREATE TABLE quotes (source TEXT, symbol TEXT, ts_ms INTEGER, "
            "PRIMARY KEY (source, symbol, ts_ms)) WITHOUT ROWID"
        )
        rows = [("a", "X", price_ms - 900_000), ("a", "Y", price_ms), ("b", "X", price_ms - 5)]
        db.executemany("INSERT INTO quotes VALUES (?,?,?)", rows)
    db.close()
    with sqlite3.connect(directory / "leadlag.sqlite3") as db:
        for table in ("ticks", "tops"):
            db.execute(f"CREATE TABLE {table} (symbol TEXT, recv_ms INTEGER)")
            db.execute(f"INSERT INTO {table} VALUES ('Z', ?)", (lead_ms,))
    db.close()


# {
#   "責務": {"test_status_marks_only_stopped_records": "最後の時刻が古い記録だけを止まりとする"},
#   "引数": {"tmp_path": "作業フォルダ"},
#   "戻り値": []
# }
def test_status_marks_only_stopped_records(tmp_path):
    now = 10_000_000
    _database(tmp_path, price_ms=now - 10_000, lead_ms=now - 900_000)
    found = {row.name: row for row in freshness.check(tmp_path, now_ms=now, max_age_s=300)}
    # 組のうち最も新しい時刻で判断します
    assert found["price"].age_s == 10 and not found["price"].stopped
    assert found["price"].groups == {("a",): 10, ("b",): 10}
    assert found["leadlag-lead"].age_s == 900 and found["leadlag-lead"].stopped
    assert found["leadlag-follow"].stopped
    # 保存先がない記録は、読めないとして止まりにします
    assert found["book"].stopped and found["book"].age_s is None


# {
#   "責務": {"test_missing_expected_symbol_stops_the_record":
#     "期待する銘柄の行がないか古ければ欠けとして示し、記録全体の止まりにはしない"},
#   "引数": {"tmp_path": "作業フォルダ"},
#   "戻り値": []
# }
def test_missing_expected_symbol_stops_the_record(tmp_path):
    now = 10_000_000
    _database(tmp_path, price_ms=now, lead_ms=now)
    with sqlite3.connect(tmp_path / "leadlag.sqlite3") as db:
        db.execute("INSERT INTO ticks VALUES ('OLD', ?)", (now - 900_000,))
    db.close()
    expected = {"leadlag-lead": ("Z", "OLD", "NONE"), "leadlag-follow": ("Z",)}
    rows = freshness.check(tmp_path, now_ms=now, max_age_s=300, expected=expected)
    found = {row.name: row for row in rows}
    # 見張りは止まりの記録を60秒ごとに起動し直すため、銘柄の欠けは止まりに含めません
    assert not found["leadlag-lead"].stopped
    assert found["leadlag-lead"].missing == ("NONE", "OLD")
    assert "NONE" in found["leadlag-lead"].error
    assert not found["leadlag-follow"].stopped and found["leadlag-follow"].missing == ()


# {
#   "責務": {"test_default_expectation_is_the_recorder_pairs": "既定の期待は記録の既定の組"},
#   "引数": {},
#   "戻り値": []
# }
def test_default_expectation_is_the_recorder_pairs():
    assert set(freshness.EXPECTED["leadlag-lead"]) == set(DEFAULT_PAIRS.values())
    assert set(freshness.EXPECTED["leadlag-follow"]) == set(DEFAULT_PAIRS)


# {
#   "責務": {"_book": "板の保存先を、取引所ごとの最後の時刻で作る"},
#   "引数": {"directory": "保存先", "times": "取引所から最後の時刻への対応"},
#   "戻り値": []
# }
def _book(directory, times: dict[str, int]) -> None:
    with closing(sqlite3.connect(directory / "book.sqlite3")) as db:
        db.execute(
            "CREATE TABLE book_rows (source TEXT, symbol TEXT, ts_ms INTEGER, "
            "PRIMARY KEY (source, symbol, ts_ms)) WITHOUT ROWID"
        )
        db.executemany(
            "INSERT INTO book_rows VALUES (?,?,?)",
            [(source, "BTC_JPY", ts) for source, ts in times.items()],
        )
        db.commit()


# {
#   "責務": {"test_one_stale_venue_stops_the_book_record":
#     "板は、どれか1つの取引所が古ければ止まりとする"},
#   "引数": {"tmp_path": "作業フォルダ"},
#   "戻り値": []
# }
def test_one_stale_venue_stops_the_book_record(tmp_path):
    now = 10_000_000
    # 片方の取引所は新しく、もう片方は20分止まっている(2026-12-08の実例と同じ形)
    _book(tmp_path, {"bitflyer": now - 5_000, "gmo_crypto": now - 1_200_000})
    found = {row.name: row for row in freshness.check(tmp_path, now_ms=now, max_age_s=300)}
    assert found["book"].stopped
    assert found["book"].stale == ("gmo_crypto",)
    assert "gmo_crypto" in found["book"].error
    # 新しい取引所の値は、止まりの判断に使わないことも確かめます
    assert found["book"].groups == {("bitflyer",): 5, ("gmo_crypto",): 1200}


# {
#   "責務": {"test_fx_price_is_not_stopped_by_a_quiet_weekend_venue":
#     "週末に止まるFXの価格は、1つの取引所が古くても止まりにしない"},
#   "引数": {"tmp_path": "作業フォルダ"},
#   "戻り値": []
# }
def test_fx_price_is_not_stopped_by_a_quiet_weekend_venue(tmp_path):
    now = 10_000_000
    _database(tmp_path, price_ms=now, lead_ms=now)
    with sqlite3.connect(tmp_path / "fx_trader.sqlite3") as db:
        db.execute("INSERT INTO quotes VALUES ('quiet', 'USD_JPY', ?)", (now - 3_600_000,))
    db.close()
    found = {row.name: row for row in freshness.check(tmp_path, now_ms=now, max_age_s=300)}
    assert not found["price"].stopped
    assert found["price"].stale == ()
