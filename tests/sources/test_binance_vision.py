# 実際のzipの形の見本を作り、解析と保存と再開を確認する(ネットワークは使わない)
import io
import zipfile
from datetime import date

from fx_trader.locks import single_instance
from fx_trader.sources import binance_vision as bv


# {
#   "責務": {"_zip": "csv本文1つを含むzipのバイト列を作る"},
#   "処理": ["メモリ上でzipを作る"],
#   "引数": {"name": "zip内のファイル名", "text": "csv本文"},
#   "戻り値": {"body": "zipのバイト列"}
# }
def _zip(name: str, text: str) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr(name, text)
    return buf.getvalue()


# {
#   "責務": {"test_klines_header_and_micro": "見出し無し/有りと、マイクロ秒の時刻を同じように読める"},
#   "処理": ["見出し付きとマイクロ秒の行を解析する", "ms化とtaker買い量を確認する"],
#   "引数": {},
#   "戻り値": []
# }
def test_klines_header_and_micro() -> None:
    head = "open_time,open,high,low,close,volume,close_time,quote_volume,count,taker_buy_volume,taker_buy_quote_volume,ignore\n"
    body = _zip(
        "x.csv",
        head + "1704067200000,1,2,0.5,1.5,10,1704067259999,15,7,4,6,0\n"
        "1735689600000000,1,2,0.5,1.5,10,1735689659999999,15,7,4,6,0\n",
    )
    rows = bv.parse_zip(bv.DATASETS["spot_klines"], "BTCUSDT", body)
    assert rows[0] == ("BTCUSDT", 1704067200000, 1.0, 2.0, 0.5, 1.5, 10.0, 15.0, 7, 4.0, 6.0)
    assert rows[1][1] == 1735689600000


# {
#   "責務": {"test_metrics_funding_premium": "建玉・資金調達率・プレミアム指数の形を読める"},
#   "処理": ["各見本を解析して値を確認する"],
#   "引数": {},
#   "戻り値": []
# }
def test_metrics_funding_premium() -> None:
    m = (
        "create_time,symbol,sum_open_interest,sum_open_interest_value,count_toptrader_long_short_ratio,"
        "sum_toptrader_long_short_ratio,count_long_short_ratio,sum_taker_long_short_vol_ratio\n"
        "2024-01-01 00:05:00,BTCUSDT,74006.2,3131493738.8,1.36,1.25,1.50,\n"
    )
    r = bv.parse_zip(bv.DATASETS["metrics"], "BTCUSDT", _zip("m.csv", m))
    assert r == [("BTCUSDT", 1704067500000, 74006.2, 3131493738.8, 1.36, 1.25, 1.5, None)]
    f = "calc_time,funding_interval_hours,last_funding_rate\n1704067200000,8,0.00037409\n"
    assert bv.parse_zip(bv.DATASETS["funding"], "BTCUSDT", _zip("f.csv", f)) == [
        ("BTCUSDT", 1704067200000, 8, 0.00037409)
    ]
    p = "open_time,open,high,low,close,volume,close_time,quote_volume,count,a,b,c\n1704067200000,0.1,0.3,0.0,0.2,0,1,0,12,0,0,0\n"
    assert bv.parse_zip(bv.DATASETS["premium"], "BTCUSDT", _zip("p.csv", p)) == [
        ("BTCUSDT", 1704067200000, 0.1, 0.3, 0.0, 0.2)
    ]


# {
#   "責務": {"test_bookdepth_summary": "30秒ごとの板を5分ごとの要約にし、買い/売りの偏りを出す"},
#   "処理": ["2時刻×±1%と、売り側の無い段を含む見本を解析する", "平均・偏り・欠けを確認する"],
#   "引数": {},
#   "戻り値": []
# }
def test_bookdepth_summary() -> None:
    lines = ["timestamp,percentage,depth,notional"]
    for ts, b, a in (("2024-01-01 00:00:10", 30, 10), ("2024-01-01 00:00:40", 10, 10)):
        lines.append(f"{ts},-1,{b},1")
        lines.append(f"{ts},1,{a},1")
    lines.append("2024-01-01 00:00:10,-2,5,1")
    r = bv.parse_zip(bv.DATASETS["bookdepth"], "BTCUSDT", _zip("b.csv", "\n".join(lines) + "\n"))
    assert len(r) == 1
    row = r[0]
    assert row[1] == 1704067200000 and row[2] == 2
    assert row[3] == 20.0 and row[8] == 10.0  # bid_d1, ask_d1
    assert row[13] == (20 - 10) / 30  # imb1
    assert row[4] == 5.0 and row[14] is None  # bid_d2のみ。偏りは欠け


# {
#   "責務": {"test_aggtrades_minute": "約定を1分ごとに、買い主導/売り主導と大口の量へ集計する"},
#   "処理": ["100件の小口と1件の大口を作り解析する", "量・件数・大口を確認する"],
#   "引数": {},
#   "戻り値": []
# }
def test_aggtrades_minute() -> None:
    lines = [
        f"{i},100,1.0,{i},{i},{1704067200000 + i},{'True' if i % 2 else 'False'},True"
        for i in range(99)
    ]
    lines.append("99,100,50.0,99,99,1704067200099,False,True")
    r = bv.parse_zip(bv.DATASETS["aggtrades"], "BTCUSDT", _zip("a.csv", "\n".join(lines) + "\n"))
    assert len(r) == 1
    _, ts, buy, sell, bc, sc, bbuy, bsell, thr = r[0]
    assert ts == 1704067200000
    assert sell == 49.0 and buy == 50.0 + 50.0 and bc == 51 and sc == 49
    assert thr == 50.0 and bbuy == 50.0 and bsell == 0.0


# {
#   "責務": {"test_periods": "日ごと・月ごとの期間キーを作る(月は月末が終了日以前のものだけ)"},
#   "処理": ["日と月の列を確認する"],
#   "引数": {},
#   "戻り値": []
# }
def test_periods() -> None:
    assert [k for k, _ in bv.periods(date(2024, 1, 30), date(2024, 2, 1), False)] == [
        "2024-01-30",
        "2024-01-31",
        "2024-02-01",
    ]
    assert [k for k, _ in bv.periods(date(2023, 11, 1), date(2024, 1, 30), True)] == [
        "2023-11",
        "2023-12",
    ]


# {
#   "責務": {"test_run_resume": "保存・404の記録・再実行で飛ばすことを、偽の取得器で確認する"},
#   "処理": ["2日分(1日は404)を取得", "保存件数と記録を確認", "再実行で取得が呼ばれないことを確認"],
#   "引数": {"tmp_path": "一時ディレクトリ"},
#   "戻り値": []
# }
def test_run_resume(tmp_path) -> None:
    sample = _zip("k.csv", "1704067200000,1,2,0.5,1.5,10,1704067259999,15,7,4,6,0\n")
    calls: list[str] = []

    class Fake:
        def get(self, url: str) -> bytes | None:
            calls.append(url)
            return sample if "2024-01-01" in url else None

    conn = bv.open_db(tmp_path / "b.sqlite3")
    st = bv.run(
        conn,
        ["spot_klines"],
        ["BTCUSDT"],
        date(2024, 1, 1),
        date(2024, 1, 2),
        Fake(),
        lambda m: None,
    )  # type: ignore[arg-type]
    assert st["spot_klines"]["ok"] == 1 and st["spot_klines"]["not_found"] == 1
    assert conn.execute("SELECT COUNT(*) FROM spot_klines_1m").fetchone() == (1,)
    assert conn.execute("SELECT status FROM fetch_log WHERE key='2024-01-02'").fetchone() == (
        "404",
    )
    n = len(calls)
    bv.run(
        conn,
        ["spot_klines"],
        ["BTCUSDT"],
        date(2024, 1, 1),
        date(2024, 1, 2),
        Fake(),
        lambda m: None,
    )  # type: ignore[arg-type]
    assert len(calls) == n


# {
#   "責務": {"test_second_run_is_refused": "取得の実行中は、2つ目の起動を断り、取得しない"},
#   "処理": ["鍵を持ったまま起動して断られることと、外した後は実行できることを確かめる"],
#   "引数": {"tmp_path": "一時フォルダ", "capsys": "出力の取得", "monkeypatch": "差し替え"},
#   "戻り値": []
# }
def test_second_run_is_refused(tmp_path, capsys, monkeypatch) -> None:
    calls = []
    monkeypatch.setattr(bv, "run", lambda *args: calls.append(args) or {})
    db = tmp_path / "b.sqlite3"
    with single_instance(db.with_suffix(".lock")):
        assert bv.main(["--db", str(db)]) == 2
    assert "別の取得が実行中です" in capsys.readouterr().err
    assert calls == []
    assert bv.main(["--db", str(db)]) == 0
    assert len(calls) == 1
