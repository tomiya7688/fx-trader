import json
import sqlite3
from datetime import UTC, datetime
from pathlib import Path

import pytest

from fx_trader import cli
from fx_trader.cli import main
from fx_trader.config import ConfigError, UnrecoverableError, load_config
from fx_trader.locks import AlreadyRunning, single_instance
from fx_trader.models import to_ms
from fx_trader.probe import run_probe
from fx_trader.recorder import stale_keys

DEFAULT = Path(__file__).parent.parent / "config" / "default.toml"
NOW = to_ms(datetime(2026, 11, 30, 3, 0, tzinfo=UTC))  # 月曜の日本時間12時
STAMP = "2026-11-30T02:59:50.000Z"


def fake_get(missing=(), seen=None):
    def get(url, params):
        if seen is not None:
            seen.append((url, params))
        if "bitflyer" in url and url.endswith("ticker"):
            return {
                "product_code": params["product_code"],
                "state": "RUNNING",
                "timestamp": STAMP,
                "best_bid": 100,
                "best_ask": 101,
            }
        if url.endswith("executions"):
            if "before" in params:
                return []
            return [{"id": 5, "price": 100, "size": 1, "exec_date": STAMP}]
        if url.endswith("ticker"):
            config = load_config(DEFAULT)
            symbols = config.gmo_fx_symbols if "forex" in url else config.gmo_crypto_symbols
            data = [
                {"symbol": s, "bid": "100", "ask": "101", "timestamp": STAMP, "status": "OPEN"}
                for s in symbols
                if s not in missing
            ]
            return {"status": 0, "data": data}
        bar = {"openTime": "1618588800000", "open": "1", "high": "1", "low": "1", "close": "1"}
        return {"status": 0, "data": [bar]}

    return get


@pytest.fixture
def config_path(tmp_path):
    text = DEFAULT.read_text(encoding="utf-8")
    db = (tmp_path / "data" / "fx.sqlite3").as_posix()
    path = tmp_path / "config.toml"
    path.write_text(text.replace('"data/fx_trader.sqlite3"', json.dumps(db)), encoding="utf-8")
    return path


def test_probe_all_ok(config_path, capsys):
    seen = []
    code = main(
        ["--config", str(config_path), "probe", "--json"], get=fake_get(seen=seen), now_ms=NOW
    )
    results = json.loads(capsys.readouterr().out)
    assert code == 0
    assert all(item["ok"] for item in results)
    # 月曜の前の営業日は、FXが金曜、暗号資産が日曜
    dates = {(("forex" in url), p["date"]) for url, p in seen if url.endswith("klines")}
    assert dates == {(True, "20261127"), (False, "20261129")}
    samples = config_path.parent / "data" / "samples"
    assert list(samples.glob("*.json"))


def test_probe_reports_missing_symbol(config_path, capsys):
    code = main(
        ["--config", str(config_path), "probe", "--json"],
        get=fake_get(missing=("GBP_JPY",)),
        now_ms=NOW,
    )
    failed = [item for item in json.loads(capsys.readouterr().out) if not item["ok"]]
    assert code == 1
    assert [item["name"] for item in failed] == ["gmo_fx ticker GBP_JPY"]


def test_probe_reports_errors_and_time_basis():
    config = load_config(DEFAULT)

    def broken(url, params):
        raise OSError("切断")

    assert not any(result.ok for result in run_probe(config, broken, NOW))
    late = run_probe(config, fake_get(), NOW + 3_600_000)
    failed = {result.name for result in late if not result.ok}
    assert "bitflyer executions BTC_JPY" in failed


def test_single_instance(tmp_path):
    path = tmp_path / "a.lock"
    with single_instance(path):
        with pytest.raises(AlreadyRunning):
            with single_instance(path):
                pass
    with single_instance(path):
        pass


@pytest.mark.parametrize(
    ("command", "lock"),
    [("record", "recorder.lock"), ("backfill-bitflyer", "backfill.lock")],
)
def test_second_process_exits_with_2(config_path, command, lock):
    with single_instance(config_path.parent / "data" / lock):
        code = main(["--config", str(config_path), command], get=fake_get(), now_ms=NOW)
    assert code == 2


def test_backfill_bitflyer_command(config_path, capsys):
    code = main(["--config", str(config_path), "backfill-bitflyer"], get=fake_get(), now_ms=NOW)
    assert code == 0
    assert "BTC_JPY" in capsys.readouterr().out


@pytest.mark.parametrize(("offset_ms", "expected"), [(-3_600_000, 0), (3_600_000, 1)])
def test_backfill_bitflyer_time_check(config_path, capsys, offset_ms, expected):
    # 1時間古いだけの銘柄は取り込み、1時間未来の時刻は失敗にする
    get = fake_get()

    def shifted(url, params):
        payload = get(url, params)
        if not url.endswith("executions"):
            return payload
        stamp = datetime.fromtimestamp((NOW + offset_ms) / 1000, UTC).isoformat()
        return [{**item, "exec_date": stamp} for item in payload]

    code = main(["--config", str(config_path), "backfill-bitflyer"], get=shifted, now_ms=NOW)
    output = capsys.readouterr()
    assert code == expected
    if expected == 0:
        assert "60分前" in output.out
        assert "追加" in output.out
    else:
        assert "失敗" in output.err


def test_bad_config_exits_with_1(tmp_path, capsys):
    assert main(["--config", str(tmp_path / "none.toml"), "probe"]) == 1
    assert "設定" in capsys.readouterr().err


def test_record_restarts_after_failure(config_path, monkeypatch, caplog):
    outcomes = [sqlite3.OperationalError("database is locked"), OSError("disk"), None]
    waits = []

    async def fake_run(context):
        outcome = outcomes.pop(0)
        if outcome is not None:
            raise outcome
        raise KeyboardInterrupt

    monkeypatch.setattr(cli, "_run_recorder", fake_run)
    monkeypatch.setattr(cli, "_setup_log", lambda path: None)
    monkeypatch.setattr(cli.time, "sleep", waits.append)
    assert main(["--config", str(config_path), "record"]) == 0
    assert outcomes == []
    assert waits == [1, 2]
    errors = [r for r in caplog.records if r.levelname == "ERROR"]
    assert len(errors) == 2 and errors[0].exc_info


# {
#   "責務": {"test_record_stops_only_for_unrecoverable": "直せない失敗だけで終えることを確かめる"},
#   "処理": ["普通の設定の失敗の後は再開し、直せない失敗で終了することを確かめる"],
#   "引数": {"config_path": "設定ファイル", "monkeypatch": "差し替え"},
#   "戻り値": []
# }
def test_record_stops_only_for_unrecoverable(config_path, monkeypatch):
    outcomes = [ConfigError("temporary"), UnrecoverableError("broken file")]
    waits = []

    async def fake_run(context):
        raise outcomes.pop(0)

    monkeypatch.setattr(cli, "_run_recorder", fake_run)
    monkeypatch.setattr(cli, "_setup_log", lambda path: None)
    monkeypatch.setattr(cli.time, "sleep", waits.append)
    assert main(["--config", str(config_path), "record"]) == 1
    assert outcomes == []
    assert waits == [1]


def test_stale_keys():
    expected = [("gmo_fx", "USD_JPY"), ("bitflyer", "BTC_JPY"), ("gmo_crypto", "BTC")]
    received = {("gmo_fx", "USD_JPY"): 100.0, ("bitflyer", "BTC_JPY"): 30.0}
    assert stale_keys(received, expected, started=0.0, now=120.0) == [
        ("bitflyer", "BTC_JPY"),
        ("gmo_crypto", "BTC"),
    ]
    assert stale_keys({}, expected, started=100.0, now=120.0) == []


# {
#   "責務": {"test_backfill_days_limits_requests": "--daysは直近の日だけを問い合わせる"},
#   "引数": {"config_path": "一時の設定"},
#   "戻り値": []
# }
def test_backfill_days_limits_requests(config_path):
    seen = []
    code = main(
        ["--config", str(config_path), "backfill", "--days", "2"],
        get=fake_get(seen=seen),
        now_ms=NOW,
    )
    dates = {p["date"] for url, p in seen if url.endswith("klines")}
    assert code == 0
    assert dates == {"20261128", "20261129", "20261130"}
