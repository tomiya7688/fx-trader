from datetime import UTC, date, datetime
from pathlib import Path

import numpy as np
import pytest

from fx_trader.config import load_config
from fx_trader.equities import build_exchanges
from fx_trader.models import MINUTE_MS, to_ms
from fx_trader.predict.config import load_predict_config
from fx_trader.predict.sessions import (
    EOD_HORIZON,
    FX_CRYPTO_RULE,
    SessionRule,
    label_end_ms,
    next_close_all,
    no_entry,
    prediction_window,
    rule_for,
    trading_day,
)

ROOT = Path(__file__).parent.parent.parent
EXCHANGES = build_exchanges(load_config(ROOT / "config" / "default.toml"))
JP = SessionRule(EXCHANGES["jpx"], 5, 10, 60)
US = SessionRule(EXCHANGES["us"], 5, 10, 60)


def utc(month, day, hour, minute=0):
    return to_ms(datetime(2026, month, day, hour, minute, tzinfo=UTC))


def day_number(year, month, day):
    return (date(year, month, day) - date(1970, 1, 1)).days


def test_trading_day_is_the_local_date():
    assert int(JP.trading_day(utc(11, 24, 0))) == day_number(2026, 11, 24)
    # 日本時間の8時59分は、その日の日付
    assert int(JP.trading_day(utc(11, 23, 23, 59))) == day_number(2026, 11, 24)
    assert int(US.trading_day(utc(11, 24, 14, 30))) == day_number(2026, 11, 24)
    # 米国の夜(東部時間の23時59分)も、その日のまま
    assert int(US.trading_day(utc(11, 25, 4, 59))) == day_number(2026, 11, 24)
    days = JP.trading_day(np.array([utc(11, 24, 0), utc(11, 25, 0)], dtype=np.int64))
    assert days.tolist() == [day_number(2026, 11, 24), day_number(2026, 11, 25)]


def test_close_all_is_ten_minutes_before_the_close():
    assert int(JP.next_close_all(utc(11, 24, 0))) == utc(11, 24, 6, 20)
    assert int(US.next_close_all(utc(11, 24, 14, 30))) == utc(11, 24, 20, 50)
    # 夏時間
    assert int(US.next_close_all(utc(7, 1, 13, 30))) == utc(7, 1, 19, 50)
    # 半日の立会は、閉じる13時の10分前
    assert int(US.next_close_all(utc(11, 27, 14, 30))) == utc(11, 27, 17, 50)


def test_close_all_moves_to_the_next_trading_day():
    # 全決済の時刻ちょうどは、次の立会の日にする
    assert int(JP.next_close_all(utc(11, 24, 6, 20))) == utc(11, 25, 6, 20)
    # 金曜の後は月曜
    assert int(JP.next_close_all(utc(11, 27, 7))) == utc(11, 30, 6, 20)
    # 勤労感謝の日(月曜)の休場をまたぐ
    assert int(JP.next_close_all(utc(11, 20, 7))) == utc(11, 24, 6, 20)
    values = np.array([utc(11, 24, 0), utc(11, 24, 7)], dtype=np.int64)
    assert JP.next_close_all(values).tolist() == [utc(11, 24, 6, 20), utc(11, 25, 6, 20)]


def test_no_entry_for_opening_minutes_lunch_and_after_close_all():
    assert bool(JP.no_entry(utc(11, 24, 0, 0)))
    assert bool(JP.no_entry(utc(11, 24, 0, 4)))
    assert not bool(JP.no_entry(utc(11, 24, 0, 5)))
    assert not bool(JP.no_entry(utc(11, 24, 2, 29)))
    assert bool(JP.no_entry(utc(11, 24, 2, 30)))  # 昼休み
    assert not bool(JP.no_entry(utc(11, 24, 3, 30)))
    assert not bool(JP.no_entry(utc(11, 24, 6, 19)))
    assert bool(JP.no_entry(utc(11, 24, 6, 20)))  # 全決済の後
    assert bool(JP.no_entry(utc(11, 28, 1)))  # 土曜
    assert bool(JP.no_entry(utc(11, 23, 1)))  # 休場
    assert bool(US.no_entry(utc(11, 24, 14, 34)))
    assert not bool(US.no_entry(utc(11, 24, 14, 35)))
    assert bool(US.no_entry(utc(11, 24, 20, 50)))
    flags = JP.no_entry(np.array([utc(11, 24, 0, 4), utc(11, 24, 0, 5)], dtype=np.int64))
    assert flags.tolist() == [True, False]


def test_prediction_window_needs_time_before_the_close_all():
    # 全決済(6時20分)の15分前までは15分の予想ができる
    assert bool(JP.prediction_window(utc(11, 24, 6, 5), 15))
    assert not bool(JP.prediction_window(utc(11, 24, 6, 6), 15))
    assert not bool(JP.prediction_window(utc(11, 24, 0, 1), 15))  # 場の始め
    # 当日の終わりまでは、全決済まで60分以上
    assert bool(JP.prediction_window(utc(11, 24, 5, 20), EOD_HORIZON))
    assert not bool(JP.prediction_window(utc(11, 24, 5, 21), EOD_HORIZON))


def test_label_end_for_equities():
    assert int(JP.label_end_ms(utc(11, 24, 1), EOD_HORIZON)) == utc(11, 24, 6, 20)
    assert int(JP.label_end_ms(utc(11, 24, 1), 15)) == utc(11, 24, 1, 15)


def test_default_rule_keeps_fx_and_crypto_behavior():
    ts = np.arange(utc(11, 24, 0), utc(11, 25, 0), 17 * MINUTE_MS, dtype=np.int64)
    assert FX_CRYPTO_RULE.trading_day(ts).tolist() == trading_day(ts).tolist()
    assert FX_CRYPTO_RULE.next_close_all(ts).tolist() == next_close_all(ts).tolist()
    assert FX_CRYPTO_RULE.no_entry(ts).tolist() == no_entry(ts).tolist()
    for horizon in (15, 60, 240, EOD_HORIZON):
        assert (
            FX_CRYPTO_RULE.prediction_window(ts, horizon).tolist()
            == prediction_window(ts, horizon).tolist()
        )
        assert (
            FX_CRYPTO_RULE.label_end_ms(ts, horizon).tolist() == label_end_ms(ts, horizon).tolist()
        )


def test_rule_for_uses_the_config():
    config = load_predict_config(ROOT / "config" / "predict.toml")
    jp = rule_for("yahoo_jp", EXCHANGES, config.sessions)
    assert (jp.exchange.name, jp.no_entry_open_min, jp.close_all_before_close_min) == ("jpx", 5, 10)
    assert rule_for("yahoo_us", EXCHANGES, config.sessions).exchange.name == "us"
    assert rule_for("gmo_fx", EXCHANGES, config.sessions) is FX_CRYPTO_RULE
    with pytest.raises(ValueError):
        rule_for("yahoo_jp", EXCHANGES, {})
