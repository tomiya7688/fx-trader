from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import pytest

from fx_trader.config import ConfigError, load_config
from fx_trader.equities import all_symbols, build_exchanges, exchange_name, venue_of
from fx_trader.market_hours import is_open
from fx_trader.models import MINUTE_MS, to_ms

DEFAULT = Path(__file__).parent.parent / "config" / "default.toml"
CONFIG = load_config(DEFAULT)
EXCHANGES = build_exchanges(CONFIG)
JP, US = EXCHANGES["jpx"], EXCHANGES["us"]


def utc(month, day, hour, minute=0, year=2026):
    return to_ms(datetime(year, month, day, hour, minute, tzinfo=UTC))


def test_symbols_and_names():
    assert all_symbols(CONFIG)[:2] == ["1321.T", "1306.T"]
    assert "SPY" in all_symbols(CONFIG) and len(all_symbols(CONFIG)) == 12
    assert (exchange_name("7203.T"), exchange_name("SPY")) == ("jpx", "us")
    assert (venue_of("7203.T"), venue_of("NVDA")) == ("yahoo_jp", "yahoo_us")


def test_japan_session_and_lunch_break():
    # 2026-11-24は火曜。日本時間9時はUTCの0時
    assert not JP.is_open(utc(11, 23, 23, 59))  # 日本時間の8時59分(11-24)
    assert JP.is_open(utc(11, 24, 0, 0))
    assert JP.is_open(utc(11, 24, 2, 29))
    assert not JP.is_open(utc(11, 24, 2, 30))
    assert not JP.is_open(utc(11, 24, 3, 29))
    assert JP.is_open(utc(11, 24, 3, 30))
    assert JP.is_open(utc(11, 24, 6, 24))
    # 引けの板寄せ(15時25分から)は連続の取引がなく、足がない
    assert not JP.is_open(utc(11, 24, 6, 25))
    assert not JP.is_open(utc(11, 24, 6, 30))


def test_japan_weekend_and_holidays():
    assert not JP.is_open(utc(11, 28, 1))  # 土曜
    assert not JP.is_open(utc(11, 29, 1))  # 日曜
    assert not JP.is_open(utc(11, 23, 1))  # 勤労感謝の日
    assert not JP.is_open(utc(12, 31, 1))  # 年末の休み
    assert JP.is_open(utc(11, 30, 1))  # 月曜


def test_us_session_in_winter_and_summer():
    assert not US.is_open(utc(11, 24, 14, 29))
    assert US.is_open(utc(11, 24, 14, 30))  # 東部標準時の9時30分
    assert US.is_open(utc(11, 24, 20, 59))
    assert not US.is_open(utc(11, 24, 21, 0))
    assert not US.is_open(utc(7, 1, 13, 29))
    assert US.is_open(utc(7, 1, 13, 30))  # 夏時間の9時30分
    assert US.is_open(utc(7, 1, 19, 59))
    assert not US.is_open(utc(7, 1, 20, 0))


def test_us_daylight_saving_switch_days():
    # 夏時間は2026-03-08(第2日曜)から2026-11-01(第1日曜)まで
    assert US.is_open(utc(3, 6, 14, 30)) and not US.is_open(utc(3, 6, 13, 30))
    assert US.is_open(utc(3, 9, 13, 30)) and not US.is_open(utc(3, 9, 13, 29))
    assert US.is_open(utc(10, 30, 13, 30)) and not US.is_open(utc(10, 30, 12, 30))
    assert US.is_open(utc(11, 2, 14, 30)) and not US.is_open(utc(11, 2, 13, 30))
    assert US.offset_ms(utc(3, 8, 6, 59)) == -5 * 3_600_000
    assert US.offset_ms(utc(3, 8, 7, 0)) == -4 * 3_600_000
    assert US.offset_ms(utc(11, 1, 5, 59)) == -4 * 3_600_000
    assert US.offset_ms(utc(11, 1, 6, 0)) == -5 * 3_600_000


def test_us_holiday_and_early_close():
    assert not US.is_open(utc(11, 26, 15))  # 感謝祭
    assert not US.is_open(utc(11, 28, 15))  # 土曜
    assert US.is_open(utc(11, 27, 17, 59))  # 半日の立会。東部時間の12時59分
    assert not US.is_open(utc(11, 27, 18, 0))
    assert US.close_ms(utc(11, 27, 15)) == utc(11, 27, 18, 0)
    assert US.close_ms(utc(11, 24, 15)) == utc(11, 24, 21, 0)


def test_opened_between():
    assert JP.opened_between(utc(11, 24, 0, 0), utc(11, 24, 0, 1))
    assert not JP.opened_between(utc(11, 24, 2, 30), utc(11, 24, 3, 29))  # 昼休み
    assert not JP.opened_between(utc(11, 28, 0), utc(11, 29, 23))  # 週末
    assert JP.opened_between(utc(11, 27, 0), utc(11, 30, 0, 1))


def test_is_open_source_yahoo_needs_exchange():
    assert is_open("yahoo", utc(11, 24, 0), (), exchange=JP)
    assert not is_open("yahoo", utc(11, 24, 6, 30), (), exchange=JP)
    with pytest.raises(ValueError):
        is_open("yahoo", utc(11, 24, 0), ())
    # 既存の取得元は変わらない
    assert is_open("gmo_crypto", utc(11, 24, 0), ())


def test_config_validation(tmp_path):
    text = DEFAULT.read_text(encoding="utf-8")

    def load(old, new):
        path = tmp_path / "c.toml"
        path.write_text(text.replace(old, new), encoding="utf-8")
        return load_config(path)

    assert (
        load(
            'yahoo_us_symbols = ["SPY", "QQQ", "IWM", "AAPL", "MSFT", "NVDA"]',
            "yahoo_us_symbols = []",
        ).yahoo_us_symbols
        == ()
    )
    for old, new in [
        ('"7203.T"', '"7203"'),
        ('"SPY"', '"7203.T"'),
        ("yahoo_poll_s = 600.0", "yahoo_poll_s = 10.0"),
        ("yahoo_symbol_gap_s = 3.0", "yahoo_symbol_gap_s = 1.0"),
        ('"2026-11-23"', '"2026-13-23"'),
        ('"2026-11-27", "2026-12-24"', '"11-27", "2026-12-24"'),
    ]:
        with pytest.raises(ConfigError):
            load(old, new)
    assert CONFIG.yahoo_aux_db_path == Path("data/yahoo_aux.sqlite3")
    assert replace(CONFIG, yahoo_jp_symbols=()).yahoo_jp_symbols == ()
    assert MINUTE_MS == 60_000
