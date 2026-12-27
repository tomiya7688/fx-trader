import json
from datetime import UTC, date, datetime
from datetime import time as dtime

import pytest

from fx_trader.sources import external_data as ed


# {
#   "責務": {"test_fred_csv": "FREDのCSVの欠測と見出しを正しく扱う"},
#   "引数": {}, "戻り値": []
# }
def test_fred_csv():
    text = "observation_date,DGS10\n2024-01-02,3.95\n2024-01-03,.\n2024-01-04,4.01\n"
    assert ed.parse_fred_csv(text) == [("2024-01-02", 3.95), ("2024-01-04", 4.01)]


# {
#   "責務": {"test_ecb_fx_drops_broken_rows": "ECBのCSVで壊れた行を除き、通貨ごとに取り出す"},
#   "引数": {}, "戻り値": []
# }
def test_ecb_fx_drops_broken_rows():
    text = "Date,USD,JPY,GBP\n2010-02-14,2,1,2\n2024-01-05,1.0946,158.1,N/A\n"
    rows = ed.parse_ecb_fx_csv(text, ("USD", "JPY", "GBP"))
    assert rows == [("EURUSD", "2024-01-05", 1.0946), ("EURJPY", "2024-01-05", 158.1)]


# {
#   "責務": {"test_ecb_api_csv": "ECBデータAPIのCSVの月次日付を月初にする"},
#   "引数": {}, "戻り値": []
# }
def test_ecb_api_csv():
    text = "KEY,TIME_PERIOD,OBS_VALUE\nA,2024-01-02,4.5\nA,2024-02,4.0\nA,2024-03-01,\n"
    assert ed.parse_ecb_api_csv(text) == [("2024-01-02", 4.5), ("2024-02-01", 4.0)]


# {
#   "責務": {"test_cot_rows": "CFTCの行を対象コードだけ残し、主体別の列を数値にする"},
#   "引数": {}, "戻り値": []
# }
def test_cot_rows():
    records = [
        {
            "cftc_contract_market_code": "097741",
            "report_date_as_yyyy_mm_dd": "2026-11-17T00:00:00.000",
            "open_interest_all": "250000",
            "lev_money_positions_long": "30000",
            "lev_money_positions_short": "90000",
        },
        {
            "cftc_contract_market_code": "999999",
            "report_date_as_yyyy_mm_dd": "2026-11-17T00:00:00.000",
        },
    ]
    rows = ed.parse_cot_rows(records)
    assert len(rows) == 1
    row = dict(zip(("code", "name", "date", *ed.COT_COLUMNS), rows[0], strict=True))
    assert (row["name"], row["date"], row["oi"]) == ("JPY", "2026-11-17", 250000.0)
    assert (row["lev_long"], row["lev_short"], row["dealer_long"]) == (30000.0, 90000.0, None)


# {
#   "責務": {"test_fng_and_candles": "恐怖と強欲指数・Coinbase日足・DefiLlamaの解析"},
#   "引数": {}, "戻り値": []
# }
def test_fng_and_candles():
    payload = {
        "data": [{"value": "19", "timestamp": "1795996800"}, {"value": "x", "timestamp": "1"}]
    }
    assert ed.parse_fng(payload) == [("2026-11-30", 19.0)]
    candles = [[1795996800, 1.0, 3.0, 2.0, 2.5, 10.0]]
    assert ed.parse_coinbase_candles(candles, "BTC-USD") == [
        ("BTC-USD_close", "2026-11-30", 2.5),
        ("BTC-USD_volume", "2026-11-30", 10.0),
    ]
    llama = [{"date": "1795996800", "totalCirculatingUSD": {"peggedUSD": 3.0e11}}]
    assert ed.parse_llama_stablecoins(llama) == [("2026-11-30", 3.0e11)]


# {
#   "責務": {"test_events": "予定表の時刻・件数・保存の重複なしを確認する"},
#   "引数": {}, "戻り値": []
# }
def test_events(tmp_path):
    rows = ed.build_events(today=date(2026, 11, 30))
    by = {(kind, ts): (label, source) for kind, ts, label, source in rows}
    # 2024-01-05の雇用統計は8:30 EST=13:30 UTC
    assert ("nfp", 1704461400000) in by
    # 2024-03-20のFOMC 14:00 EDT=18:00 UTC
    assert ("fomc", 1710957600000) in by
    assert len({(kind, ts) for kind, ts, *_ in rows}) == len(rows)
    assert all(source for *_, source in rows)
    assert any("(予定)" in source for *_, source in rows)
    conn = ed.open_db(tmp_path / "e.sqlite3")
    ed.ingest_events(conn, log=lambda _: None)
    ed.ingest_events(conn, log=lambda _: None)
    assert conn.execute("select count(*) from events").fetchone()[0] == len(rows)
    assert json.dumps(ed.SOURCES)


# {
#   "責務": {"test_local_time_follows_summer_time": "夏時間の切り替えの前後で、UTCの時刻が正しい"},
#   "処理": ["時差のデータがない環境でも、同じ結果になることを確かめる"],
#   "引数": {"zone": "時刻の基準の名前", "day": "現地の日付", "at": "現地の時刻", "utc": "UTCの時と分"},
#   "戻り値": []
# }
@pytest.mark.parametrize(
    ("zone", "day", "at", "utc"),
    [
        ("_NY", date(2026, 3, 6), (8, 30), (13, 30)),
        ("_NY", date(2026, 3, 9), (8, 30), (12, 30)),
        ("_NY", date(2026, 10, 30), (8, 30), (12, 30)),
        ("_NY", date(2026, 11, 2), (8, 30), (13, 30)),
        ("_FRANKFURT", date(2026, 3, 27), (14, 15), (13, 15)),
        ("_FRANKFURT", date(2026, 3, 30), (14, 15), (12, 15)),
        ("_FRANKFURT", date(2026, 10, 23), (14, 15), (12, 15)),
        ("_FRANKFURT", date(2026, 10, 26), (14, 15), (13, 15)),
        ("_LONDON", date(2026, 3, 27), (12, 0), (12, 0)),
        ("_LONDON", date(2026, 3, 30), (12, 0), (11, 0)),
        ("_TOKYO", date(2026, 7, 1), (12, 0), (3, 0)),
    ],
)
def test_local_time_follows_summer_time(zone, day, at, utc):
    expected = datetime.combine(day, dtime(*utc), tzinfo=UTC)
    actual = ed._ts_ms(day, dtime(*at), getattr(ed, zone))
    assert actual == int(expected.timestamp() * 1000)


# {
#   "責務": {"test_fetch_text_retries_timeout_then_raises": "時間切れを上限回数だけ再試行し、最後に例外にすることを確かめる(通信は偽物)"},
#   "処理": ["urlopenを時間切れで失敗させる", "sleepを記録する", "回数と待ち時間の上限を検査する"],
#   "引数": {"monkeypatch": "差し替え用"},
#   "戻り値": []
# }
def test_fetch_text_retries_timeout_then_raises(monkeypatch):
    calls = []
    sleeps = []

    def fake_urlopen(request, timeout):
        calls.append(timeout)
        raise TimeoutError("timed out")

    monkeypatch.setattr(ed.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(ed.time, "sleep", lambda s: sleeps.append(s))
    with pytest.raises(RuntimeError, match="時間切れ"):
        ed.fetch_text("https://example.invalid/x", {"id": "T"})
    assert len(calls) == ed._RETRIES == 3
    assert all(t == ed._TIMEOUT_S for t in calls)
    # 再試行の待ち(1秒以上)は最後の回の後を除く2回だけで、上限を超えない。0.5秒の間隔は別
    backoff = [s for s in sleeps if s >= 1.0]
    assert backoff == [2.0, 4.0]
    assert all(s <= ed._RETRY_WAIT_MAX_S for s in backoff)


# {
#   "責務": {"test_fred_failure_uses_previous_value_and_says_so": "取得に失敗した系列は保存済みの値を使い、その最終日を記録に出すことを確かめる"},
#   "処理": ["保存済みの最終日がある系列を用意する", "取得を失敗させる", "ログに前回の値の表示が出ることと、既存の値が消えないことを検査する"],
#   "引数": {"tmp_path": "一時フォルダ", "monkeypatch": "差し替え用"},
#   "戻り値": []
# }
def test_fred_failure_uses_previous_value_and_says_so(tmp_path, monkeypatch):
    conn = ed.open_db(tmp_path / "external.sqlite3")
    ed._save_series(conn, "fred", "IR3TIB01JPM156N", [("2026-09-01", 0.5)])

    def failing_fetch(url, params=None):
        raise RuntimeError("取得できません: 時間切れ")

    monkeypatch.setattr(ed, "fetch_text", failing_fetch)
    logs = []
    failed = ed.ingest_fred(conn, ["IR3TIB01JPM156N"], log=logs.append)
    assert failed == ["IR3TIB01JPM156N"]
    assert any("前回の値を使います" in line and "最終日 2026-09-01" in line for line in logs)
    row = conn.execute(
        "SELECT value FROM series WHERE series_id='IR3TIB01JPM156N' AND date='2026-09-01'"
    ).fetchone()
    assert row == (0.5,)
    conn.close()


# {
#   "責務": {"test_fred_success_saves_rows_without_stale_note": "取得に成功した系列は行を保存し、前回の値の表示を出さないことを確かめる"},
#   "処理": ["偽の本文を返す取得に差し替える", "保存行数と表示を検査する"],
#   "引数": {"tmp_path": "一時フォルダ", "monkeypatch": "差し替え用"},
#   "戻り値": []
# }
def test_fred_success_saves_rows_without_stale_note(tmp_path, monkeypatch):
    conn = ed.open_db(tmp_path / "external.sqlite3")
    monkeypatch.setattr(
        ed, "fetch_text", lambda url, params=None: "observation_date,V\n2026-10-01,0.25\n"
    )
    logs = []
    assert ed.ingest_fred(conn, ["IR3TIB01MXM156N"], log=logs.append) == []
    assert logs == ["fred IR3TIB01MXM156N: 1行"]
    conn.close()


# {
#   "責務": {"_FakeBody": "偽の応答。読む時に指定の例外か本文を返し、通信をしない"},
#   "フィールド": {"error": "read()で出す例外(Noneなら本文を返す)", "text": "成功時の本文"}
# }
class _FakeBody:
    # {
    #   "責務": {"__init__": "読む時に出す例外か本文を保持する"},
    #   "処理": ["例外と本文を保持する"],
    #   "引数": {"error": "read()で出す例外(Noneなら本文を返す)", "text": "成功時の本文"},
    #   "戻り値": []
    # }
    def __init__(self, error=None, text=b""):
        self.error = error
        self.text = text

    # {
    #   "責務": {"__enter__": "with文で自分を返す"},
    #   "処理": ["自分を返す"],
    #   "引数": {},
    #   "戻り値": {"self": "自分"}
    # }
    def __enter__(self):
        return self

    # {
    #   "責務": {"__exit__": "with文の終わりで何もしない"},
    #   "処理": ["例外を握りつぶさず False を返す"],
    #   "引数": {"exc": "例外", "tb": "追跡情報"},
    #   "戻り値": {"suppress": "常にFalse"}
    # }
    def __exit__(self, *exc):
        return False

    # {
    #   "責務": {"read": "保持した例外を出すか、本文を返す"},
    #   "処理": ["例外があれば送出し、無ければ本文を返す"],
    #   "引数": {},
    #   "戻り値": {"body": "本文のバイト列"}
    # }
    def read(self):
        if self.error is not None:
            raise self.error
        return self.text


# {
#   "責務": {"test_fetch_text_read_failure_becomes_runtime_error": "本文の読取中の途中切れと壊れた文字を、再試行の上で RuntimeError にすることを確かめる(通信は偽物)"},
#   "処理": ["読取で途中切れを起こす偽の応答を返す", "待ちを記録して差し替える", "RuntimeErrorと再試行の回数を検査する"],
#   "引数": {"monkeypatch": "差し替え用"},
#   "戻り値": []
# }
def test_fetch_text_read_failure_becomes_runtime_error(monkeypatch):
    import http.client

    calls = []

    def fake_urlopen(request, timeout):
        calls.append(timeout)
        return _FakeBody(http.client.IncompleteRead(b"2026-"))

    monkeypatch.setattr(ed.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(ed.time, "sleep", lambda s: None)
    with pytest.raises(RuntimeError, match="取得できません"):
        ed.fetch_text("https://example.invalid/x", {"id": "T"})
    assert len(calls) == ed._RETRIES


# {
#   "責務": {"test_fetch_text_bad_bytes_becomes_runtime_error": "本文が UTF-8 として読めない時も RuntimeError にすることを確かめる(通信は偽物)"},
#   "処理": ["UTF-8として壊れた本文を返す偽の応答を返す", "待ちを差し替える", "RuntimeErrorを検査する"],
#   "引数": {"monkeypatch": "差し替え用"},
#   "戻り値": []
# }
def test_fetch_text_bad_bytes_becomes_runtime_error(monkeypatch):
    def fake_urlopen(request, timeout):
        return _FakeBody(text=b"\xff\xfeobs")  # UTF-8として読めないバイト列

    monkeypatch.setattr(ed.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(ed.time, "sleep", lambda s: None)
    with pytest.raises(RuntimeError, match="取得できません"):
        ed.fetch_text("https://example.invalid/x", {"id": "T"})


# {
#   "責務": {"test_fred_read_failure_keeps_other_series": "1つの系列の本文の読取が途中で失敗しても、失敗として記録し他の系列を続けて取り込むことを確かめる(通信は偽物)"},
#   "処理": ["1つ目の系列だけ途中切れを起こす偽の応答にする", "2つ目の系列の行が保存されることと失敗の一覧を検査する"],
#   "引数": {"tmp_path": "一時フォルダ", "monkeypatch": "差し替え用"},
#   "戻り値": []
# }
def test_fred_read_failure_keeps_other_series(tmp_path, monkeypatch):
    import http.client

    conn = ed.open_db(tmp_path / "external.sqlite3")

    def fake_urlopen(request, timeout):
        if "id=IR3TIB01JPM156N" in request.full_url:
            return _FakeBody(http.client.IncompleteRead(b"obs"))
        return _FakeBody(text=b"observation_date,V\n2026-10-01,0.25\n")

    monkeypatch.setattr(ed.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(ed.time, "sleep", lambda s: None)
    monkeypatch.setattr(ed, "MIN_INTERVAL_S", 0.0)
    logs = []
    failed = ed.ingest_fred(conn, ["IR3TIB01JPM156N", "IR3TIB01MXM156N"], log=logs.append)
    assert failed == ["IR3TIB01JPM156N"]
    row = conn.execute("SELECT value FROM series WHERE series_id='IR3TIB01MXM156N'").fetchone()
    assert row == (0.25,)
    conn.close()


# {
#   "責務": {"test_fred_gets_the_user_agent_it_answers": "FREDへはFREDが応答するUser-Agentで要求し、他の取得先は従来のUser-Agentのままにすることを確かめる(通信は偽物)"},
#   "処理": ["urlopenの要求を記録する", "FREDと他の取得先へ1回ずつ要求する", "送ったUser-Agentを比べる"],
#   "引数": {"monkeypatch": "差し替え用"},
#   "戻り値": []
# }
def test_fred_gets_the_user_agent_it_answers(monkeypatch):
    sent = {}

    class FakeResponse:
        def read(self):
            return b"DATE,VALUE\n2026-01-01,1.0\n"

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    def fake_urlopen(request, timeout):
        sent[request.host] = request.get_header("User-agent")
        return FakeResponse()

    monkeypatch.setattr(ed.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(ed.time, "sleep", lambda s: None)
    ed.fetch_text("https://fred.stlouisfed.org/graph/fredgraph.csv", {"id": "DFF"})
    ed.fetch_text("https://query1.finance.yahoo.com/v8/finance/chart/SPY", None)
    assert sent["fred.stlouisfed.org"] == ed.FRED_USER_AGENT
    assert sent["query1.finance.yahoo.com"] == ed.USER_AGENT
    assert ed.FRED_USER_AGENT != ed.USER_AGENT
