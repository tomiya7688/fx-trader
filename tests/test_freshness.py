"""記録が止まっていないかを、保存先の最後の時刻で確かめる部品を調べます。"""

import sqlite3

from fx_trader import freshness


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
