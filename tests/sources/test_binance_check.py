# {
#   "責務": {"test_binance_check": "Binanceの保存先の欠け、時刻の単位、失敗の数の検査を確かめる"}
# }
import sqlite3

import pytest

from fx_trader.sources.binance_check import check_database, check_series

START = 1_700_000_040_000  # 60000で割り切れる時刻


def make_db(path, times, table="spot_klines_1m"):
    conn = sqlite3.connect(path)
    conn.execute(f"CREATE TABLE {table} (symbol TEXT, ts_ms INTEGER, PRIMARY KEY (symbol, ts_ms))")
    conn.execute("CREATE TABLE fetch_log (status TEXT)")
    conn.executemany("INSERT INTO fetch_log VALUES (?)", [("ok",), ("error",), ("404",)])
    conn.executemany(f"INSERT INTO {table} VALUES ('BTCUSDT', ?)", [(t,) for t in times])
    conn.commit()
    return conn


# {
#   "責務": {"test_gaps_are_counted": "欠けた分を数え、長い欠けを先に並べること"},
#   "引数": {"tmp_path": "作業フォルダ"}, "戻り値": []
# }
def test_gaps_are_counted(tmp_path):
    minutes = [0, 1, 2, 5, 6, 8]
    conn = make_db(tmp_path / "b.sqlite3", [START + m * 60_000 for m in minutes])
    check = check_series(conn, "spot_klines_1m", "BTCUSDT")
    assert (check.rows, check.missing, check.bad_ts) == (6, 3, 0)
    assert check.gaps == ((START + 3 * 60_000, 2), (START + 7 * 60_000, 1))
    assert check.missing_ratio() == pytest.approx(3 / 9)
    with pytest.raises(ValueError):
        check_series(conn, "x", "BTCUSDT")


# {
#   "責務": {"test_unit_mix_is_detected": "秒やマイクロ秒と、間隔に合わない時刻を見つけること"},
#   "引数": {"tmp_path": "作業フォルダ"}, "戻り値": []
# }
def test_unit_mix_is_detected(tmp_path):
    conn = make_db(
        tmp_path / "b.sqlite3", [START, START + 60_000, START * 1000, 1_700_000_000, START + 7]
    )
    check = check_series(conn, "spot_klines_1m", "BTCUSDT")
    assert check.bad_ts == 3


# {
#   "責務": {"test_database_check": "読み取り専用で全表を調べ、取り込みの失敗の数を返すこと"},
#   "引数": {"tmp_path": "作業フォルダ"}, "戻り値": []
# }
def test_database_check(tmp_path):
    conn = make_db(tmp_path / "b.sqlite3", [START, START + 60_000])
    conn.close()
    results, errors = check_database(tmp_path / "b.sqlite3")
    assert errors == 1 and [r.missing for r in results] == [0]
