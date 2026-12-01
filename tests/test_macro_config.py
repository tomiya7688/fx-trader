from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pytest

from fx_trader.config import ConfigError, load_config
from fx_trader.macro import (
    MacroSpec,
    confirm_ms,
    macro_store,
    parse_macro,
    spec_from_dict,
    spec_to_dict,
)
from fx_trader.models import to_ms

DEFAULT = Path(__file__).parent.parent / "config" / "default.toml"


def ms(*args):
    return to_ms(datetime(*args, tzinfo=UTC))


def spec(**changes):
    values = {
        "symbol": "^GSPC",
        "name": "gspc",
        "zone": "us",
        "close_time": "16:00",
        "lag_days": 0,
        "features": ("1d", "5d"),
    }
    return MacroSpec(**(values | changes))


def entry(**changes):
    values = {
        "name": "x",
        "zone": "us",
        "close_time": "16:00",
        "lag_days": 0,
        "features": ["1d"],
    }
    return values | changes


def test_default_config_has_the_eight_series():
    config = load_config(DEFAULT)
    assert list(config.macro) == [
        "^GSPC",
        "^IXIC",
        "^N225",
        "^VIX",
        "^TNX",
        "DX-Y.NYB",
        "GC=F",
        "CL=F",
    ]
    assert config.macro["^TNX"].features == ("d1", "z20")
    assert config.macro["GC=F"].lag_days == 1


def test_config_without_macro_table_is_empty(tmp_path):
    text = DEFAULT.read_text(encoding="utf-8")
    path = tmp_path / "no_macro.toml"
    path.write_text(text[: text.index("[macro.")], encoding="utf-8")
    assert load_config(path).macro == {}


@pytest.mark.parametrize(
    "table",
    [
        {"^X": entry(zone="mars")},
        {"^X": entry(close_time="25:00")},
        {"^X": entry(close_time="1600")},
        {"^X": entry(lag_days=-1)},
        {"^X": entry(lag_days=1.5)},
        {"^X": entry(features=["9d"])},
        {"^X": entry(features=[])},
        {"^X": entry(features=["1d", "1d"])},
        {"^X": entry(name="X Y")},
        {"^X": {"name": "x", "zone": "us", "close_time": "16:00", "lag_days": 0}},
        {"^X": entry(), "^Y": entry()},
        [],
    ],
)
def test_parse_macro_rejects_bad_tables(table):
    with pytest.raises(ValueError):
        parse_macro(table)


def test_features_are_kept_in_the_canonical_order():
    table = {"^X": entry(zone="jp", features=["z20", "1d"])}
    assert parse_macro(table)["^X"].features == ("1d", "z20")


def test_spec_round_trips_through_a_dict():
    assert spec_from_dict(spec_to_dict(spec())) == spec()
    with pytest.raises(ValueError):
        spec_from_dict({"symbol": "^X"})


def test_confirm_time_us_close_in_winter_and_summer():
    # 米国東部の16:00。冬は21:00 UTC、夏は20:00 UTC
    winter = ms(2026, 1, 13, 14, 30)
    summer = ms(2026, 7, 14, 13, 30)
    got = confirm_ms(spec(), np.array([winter, summer], dtype=np.int64))
    assert got.tolist() == [ms(2026, 1, 13, 21), ms(2026, 7, 14, 20)]


def test_confirm_time_japan_close():
    # 日本時間の15:30は06:30 UTC。足の開始は日本時間の9:00(00:00 UTC)
    got = confirm_ms(
        spec(zone="jp", close_time="15:30"), np.array([ms(2026, 1, 13, 0)], dtype=np.int64)
    )
    assert got.tolist() == [ms(2026, 1, 13, 6, 30)]


def test_confirm_time_futures_is_the_next_day_start():
    # 取引日の翌日の米国東部0:00。冬は05:00 UTC
    start = np.array([ms(2026, 1, 13, 5)], dtype=np.int64)
    got = confirm_ms(spec(close_time="00:00", lag_days=1), start)
    assert got.tolist() == [ms(2026, 1, 14, 5)]


def test_macro_store_is_none_when_the_file_is_missing(tmp_path):
    with macro_store(tmp_path / "none.sqlite3") as store:
        assert store is None
    assert not (tmp_path / "none.sqlite3").exists()


def test_macro_store_opens_an_existing_file(tmp_path):
    from fx_trader.storage import Store

    path = tmp_path / "macro_aux.sqlite3"
    with Store(path):
        pass
    with macro_store(path) as store:
        assert isinstance(store, Store)


def test_config_error_for_bad_macro_in_file(tmp_path):
    text = DEFAULT.read_text(encoding="utf-8").replace('zone = "jp"', 'zone = "xx"', 1)
    path = tmp_path / "bad.toml"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ConfigError, match="macro"):
        load_config(path)
