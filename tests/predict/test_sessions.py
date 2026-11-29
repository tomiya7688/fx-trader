from datetime import datetime, timedelta, timezone

import numpy as np
import pytest
from pipeline_data import REAL_CONFIG

from fx_trader.config import load_config
from fx_trader.market_hours import is_open
from fx_trader.models import MINUTE_MS, to_ms
from fx_trader.predict import backtest, evaluate
from fx_trader.predict.backtest import Costs, simulate
from fx_trader.predict.config import load_predict_config
from fx_trader.predict.evaluate import stop_widths
from fx_trader.predict.features import build_features
from fx_trader.predict.labels import make_labels
from fx_trader.predict.series import Series
from fx_trader.predict.sessions import (
    DAY_HOLD_MIN,
    DAY_HORIZON,
    DAY_MIN_REMAINING_MIN,
    DAY_START_JST_MIN,
    EOD_HORIZON,
    EOD_MIN_REMAINING_MIN,
    FX_HOLIDAYS,
    TRADING_DAY_SHIFT_MS,
    day_exit_ms,
    day_start,
    forced_exit_ms,
    hold_minutes,
    is_day_horizon,
    label_end_ms,
    market_kind,
    next_close_all,
    no_entry,
    prediction_window,
    stop_basis_min,
    stop_scale,
    trading_day,
    venue_market,
)

JST = timezone(timedelta(hours=9))


def jst_ms(hour, minute=0, day=10):
    return to_ms(datetime(2024, 1, day, hour, minute, tzinfo=JST))


def times(*clocks):
    return np.array([jst_ms(hour, minute) for hour, minute in clocks], dtype=np.int64)


# 日本時間の0時から1日の全部の分
def one_day():
    return jst_ms(0) + np.arange(1440, dtype=np.int64) * MINUTE_MS


def test_constants():
    assert (EOD_HORIZON, EOD_MIN_REMAINING_MIN, TRADING_DAY_SHIFT_MS) == (1440, 120, 7_200_000)


def test_next_close_all_matches_backtest():
    ts = one_day()
    result = next_close_all(ts)
    assert result.dtype == np.int64
    assert result.tolist() == [backtest._next_close_all(value) for value in ts.tolist()]
    # 3時30分より前は同じ日、3時30分ちょうどから後は次の日
    before = ts < jst_ms(3, 30)
    assert (result[before] == jst_ms(3, 30)).all()
    assert (result[~before] == jst_ms(3, 30, day=11)).all()


def test_no_entry_matches_backtest():
    ts = one_day()
    result = no_entry(ts)
    assert result.dtype == np.bool_
    assert result.tolist() == [backtest._no_entry(value) for value in ts.tolist()]
    assert np.array_equal(result, (ts >= jst_ms(3)) & (ts < jst_ms(7)))


def test_trading_day_matches_evaluate():
    ts = one_day()
    result = trading_day(ts)
    assert result.dtype == np.int64
    assert result.tolist() == [evaluate._trading_day(value) for value in ts.tolist()]
    # 日本時間7時で番号が1つ進む
    assert np.flatnonzero(np.diff(result)).tolist() == [7 * 60 - 1]


@pytest.mark.parametrize("horizon_min", [1, 15, 60])
def test_short_horizons_predict_at_every_time(horizon_min):
    window = prediction_window(one_day(), horizon_min)
    assert window.dtype == np.bool_
    assert window.all()


def test_window_240():
    assert prediction_window(times((7, 0), (23, 30)), 240).tolist() == [True, True]
    outside = times((23, 45), (23, 31), (0, 0), (3, 0), (3, 30), (5, 0), (6, 59))
    assert not prediction_window(outside, 240).any()
    ts = one_day()
    expected = (ts >= jst_ms(7)) & (ts <= jst_ms(23, 30))
    assert np.array_equal(prediction_window(ts, 240), expected)


def test_window_eod():
    assert prediction_window(times((1, 0), (1, 30), (7, 0), (23, 59)), 1440).tolist() == [True] * 4
    outside = times((1, 31), (2, 0), (3, 0), (3, 30), (5, 0), (6, 59))
    assert not prediction_window(outside, 1440).any()
    ts = one_day()
    expected = (ts <= jst_ms(1, 30)) | (ts >= jst_ms(7))
    assert np.array_equal(prediction_window(ts, 1440), expected)


# 計画にない長い時間幅も、全決済の時刻をまたぐ時刻は予想しない
def test_other_long_horizons_do_not_cross_close_all():
    ts = one_day()
    window = prediction_window(ts, 480)
    assert window.any()
    assert (label_end_ms(ts, 480)[window] <= next_close_all(ts)[window]).all()
    assert not no_entry(ts[window]).any()


def test_label_end():
    ts = times((7, 0), (1, 30))
    assert np.array_equal(label_end_ms(ts, 240), ts + 240 * MINUTE_MS)
    assert label_end_ms(ts, 1440).tolist() == [jst_ms(3, 30, day=11), jst_ms(3, 30)]


def test_stop_basis():
    assert [stop_basis_min(value) for value in (15, 60, 240, 1440)] == [15, 60, 240, 240]


# 1440の窓、正解の終わり、正解、損切りの幅、取引が、1日後を足す前と同じ値になる。
# 値は、変更前のコードで同じ作り物の価格から求めたもの
def test_eod_1440_unchanged():
    # 2024-01-10の日本時間7時からの6日
    start = jst_ms(7)
    count = 6 * 1440
    minutes = np.arange(count)
    close = 150 + np.round(np.sin(minutes / 97.0) * 64) / 128 + (minutes % 13) / 256
    series = Series(
        start + minutes.astype(np.int64) * MINUTE_MS,
        close.copy(),
        close + 1 / 64,
        close - 1 / 64,
        close.copy(),
        np.full(count, 1 / 128),
    )
    index = np.arange(59, count, 60)
    ts = series.ts_ms[index] + MINUTE_MS

    window = prediction_window(ts, 1440)
    assert window.sum() == 114
    # 毎日2時から6時の5件が窓の外
    outside = [day * 1440 + hour * 60 for day in range(6) for hour in range(19, 24)]
    assert ((ts[~window] - start) // MINUTE_MS).tolist() == outside
    ends = (label_end_ms(ts, 1440)[:30] - start) // MINUTE_MS
    assert ends.tolist() == [1230] * 20 + [2670] * 10

    labels = make_labels(series, index, 1440)
    assert (labels.valid.sum(), labels.direction.sum()) == (140, -17)
    assert np.count_nonzero(labels.direction == 0) == 7
    assert np.nansum(labels.change) == -3.82421875

    assert stop_basis_min(1440) == 240
    widths = stop_widths(series, stop_basis_min(1440), 2.0)
    expected = [1.4944196428571428, 1.4805997175655976, 1.5222166946396443, 1.487297356125804]
    assert widths[[3500, 4000, 6000, 8000]].tolist() == pytest.approx(expected, rel=1e-12)

    signals = [(int(i), 1 if k % 3 else -1) for k, i in enumerate(index[window])]
    trades = simulate(series, signals, horizon_min=1440, stop=widths, costs=Costs(0.00002, 0.5))
    found = [
        (
            (trade.entry_ms - start) // MINUTE_MS,
            (trade.exit_ms - start) // MINUTE_MS,
            trade.direction,
            trade.reason,
        )
        for trade in trades
    ]
    assert found == [
        (3481, 4110, 1, "close_all"),
        (4321, 5550, 1, "close_all"),
        (5761, 6990, -1, "close_all"),
        (7201, 8430, 1, "close_all"),
    ]
    assert [trade.pnl_rate for trade in trades] == pytest.approx(
        [
            -0.00045787714166318426,
            0.0003498557504873294,
            3.804932618762682e-05,
            -0.00014444746187591395,
        ],
        rel=1e-12,
    )


def test_day_constants():
    assert (DAY_HORIZON, DAY_HOLD_MIN, DAY_MIN_REMAINING_MIN) == (11440, 1440, 120)
    assert DAY_START_JST_MIN == {"fx": 540, "crypto": 420}


def test_day_horizon_helpers():
    assert [is_day_horizon(value) for value in (15, 1440, 11440)] == [False, False, True]
    assert [hold_minutes(value) for value in (15, 1440, 11440)] == [15, 1440, 1440]
    assert [stop_scale(value) for value in (15, 240, 1440)] == [1.0] * 3
    assert stop_scale(11440) == pytest.approx(6**0.5)
    assert stop_basis_min(11440) == 240


def test_market_kind():
    names = ("fx", "crypto_margin", "crypto_spot")
    assert [market_kind(name) for name in names] == ["fx", "crypto", "crypto"]
    with pytest.raises(ValueError):
        market_kind("stock")
    venues = ("gmo_fx", "gmo_crypto", "bitflyer")
    assert [venue_market(venue) for venue in venues] == ["fx", "crypto", "crypto"]


# 2024-01-08が月曜。月曜から木曜の9時は翌日の9時。暗号資産は金曜と土曜も24時間後
def test_day_exit_regular():
    weekdays = np.array([jst_ms(9, day=day) for day in (8, 9, 10, 11)], dtype=np.int64)
    result = day_exit_ms(weekdays, "fx")
    assert result.dtype == np.int64
    assert np.array_equal(result, weekdays + 1440 * MINUTE_MS)
    every = np.array([jst_ms(7, day=day) for day in range(8, 15)], dtype=np.int64)
    assert np.array_equal(day_exit_ms(every, "crypto"), every + 1440 * MINUTE_MS)
    assert day_exit_ms(jst_ms(9), "fx") == jst_ms(9, day=11)


# 2024-01-12が金曜。24時間後が土曜3時30分より後になる予想は、土曜3時30分に決済する
def test_day_exit_friday():
    saturday_close = jst_ms(3, 30, day=13)
    ts = np.array([jst_ms(9, day=12), jst_ms(23, day=12), jst_ms(1, day=13)], dtype=np.int64)
    assert day_exit_ms(ts, "fx").tolist() == [saturday_close] * 3
    assert day_exit_ms(jst_ms(9, day=12), "fx") == saturday_close
    # 金曜の3時30分より前の予想は、金曜の全決済ではなく、市場が開いている24時間後に決済する
    early = np.array([jst_ms(0, day=12), jst_ms(1, day=12)], dtype=np.int64)
    assert np.array_equal(day_exit_ms(early, "fx"), early + 1440 * MINUTE_MS)
    # 金曜の4時の予想は、24時間後の土曜4時ではなく、土曜3時30分
    assert day_exit_ms(jst_ms(4, day=12), "fx") == saturday_close


def test_fx_holidays_match_the_app_config():
    default = REAL_CONFIG.parent / "default.toml"
    assert FX_HOLIDAYS == load_config(default).fx_holidays


def year_ms(year, month, day, hour, minute=0):
    return to_ms(datetime(year, month, day, hour, minute, tzinfo=JST))


# 24時間後がFXの休日(日本時間の日付)になる予想は、休日の前の最後の全決済に決済する。
# 予測より後に全決済がなければ、予測の時刻にして、持てない予想にする
@pytest.mark.parametrize(
    ("predicted", "expected"),
    [
        # 2024-12-25は水曜
        (year_ms(2024, 12, 23, 23), year_ms(2024, 12, 24, 23)),
        (year_ms(2024, 12, 24, 0), year_ms(2024, 12, 24, 3, 30)),
        (year_ms(2024, 12, 24, 1), year_ms(2024, 12, 24, 3, 30)),
        (year_ms(2024, 12, 24, 9), year_ms(2024, 12, 24, 9)),
        # 2025-01-01は水曜
        (year_ms(2024, 12, 31, 1), year_ms(2024, 12, 31, 3, 30)),
        (year_ms(2024, 12, 31, 9), year_ms(2024, 12, 31, 9)),
        # 2027-12-25は土曜。週末の全決済が休日なので、金曜の全決済にする
        (year_ms(2027, 12, 24, 1), year_ms(2027, 12, 24, 3, 30)),
        (year_ms(2027, 12, 24, 9), year_ms(2027, 12, 24, 9)),
        # 2026-12-25は金曜
        (year_ms(2026, 12, 24, 9), year_ms(2026, 12, 24, 9)),
        # 2024-01-01は月曜。前の全決済は土曜で、日曜の予測より前
        (year_ms(2023, 12, 31, 1), year_ms(2023, 12, 31, 1)),
    ],
)
def test_day_exit_holiday(predicted, expected):
    assert day_exit_ms(predicted, "fx") == expected
    assert day_exit_ms(predicted, "crypto") == predicted + 1440 * MINUTE_MS
    assert day_exit_ms(np.array([predicted]), "fx").tolist() == [expected]
    window = expected - predicted >= DAY_MIN_REMAINING_MIN * MINUTE_MS
    assert bool(prediction_window(np.int64(predicted), 11440, market="fx")) == window


# 市場が開いている予想する時刻の決済は、閉じた時間にならない
def test_day_exit_never_in_closed_time():
    first, end = year_ms(2023, 12, 1, 0), year_ms(2028, 2, 1, 0)
    ts = np.arange(first, end, 30 * MINUTE_MS, dtype=np.int64)
    ts = ts[prediction_window(ts, 11440, market="fx")]
    opened = [value for value in ts.tolist() if is_open("gmo_fx", value, FX_HOLIDAYS)]
    exits = day_exit_ms(np.array(opened, dtype=np.int64), "fx").tolist()
    assert len(opened) > 40000
    assert all(is_open("gmo_fx", value, FX_HOLIDAYS) for value in exits)


def test_day_window():
    ts = jst_ms(0, day=10) + np.arange(1440, dtype=np.int64) * MINUTE_MS
    # 水曜は、建てない時間帯だけが窓の外
    expected = (ts < jst_ms(3)) | (ts >= jst_ms(7))
    assert np.array_equal(prediction_window(ts, 11440, market="fx"), expected)
    assert np.array_equal(prediction_window(ts, 11440, market="crypto"), expected)
    # 土曜は、3時30分まで120分以上ある1時30分までだけを予想する
    saturday = np.array(
        [jst_ms(1, 30, day=13), jst_ms(1, 31, day=13), jst_ms(2, 59, day=13)], dtype=np.int64
    )
    assert prediction_window(saturday, 11440, market="fx").tolist() == [True, False, False]
    assert prediction_window(saturday, 11440, market="crypto").all()


def test_day_label_requires_market():
    ts = times((9, 0))
    with pytest.raises(ValueError):
        prediction_window(ts, 11440)
    with pytest.raises(ValueError):
        label_end_ms(ts, 11440)
    with pytest.raises(ValueError):
        forced_exit_ms(jst_ms(9, 1), 11440, None)
    with pytest.raises(ValueError):
        day_exit_ms(ts, "stock")
    series = Series(ts - MINUTE_MS, *(np.ones(1) for _ in range(5)))
    with pytest.raises(ValueError):
        make_labels(series, np.array([0]), 11440)
    assert np.array_equal(label_end_ms(ts, 11440, market="fx"), ts + 1440 * MINUTE_MS)


def test_forced_exit():
    entry = jst_ms(9, 1)
    assert forced_exit_ms(entry, 15, "fx") == entry + 15 * MINUTE_MS
    assert forced_exit_ms(jst_ms(3, 20), 15, "fx") == jst_ms(3, 30)
    assert forced_exit_ms(entry, 1440, "fx") == jst_ms(3, 30, day=11)
    assert forced_exit_ms(entry, 11440, "fx") == jst_ms(9, day=11)
    assert forced_exit_ms(jst_ms(9, 1, day=12), 11440, "fx") == jst_ms(3, 30, day=13)
    assert forced_exit_ms(jst_ms(7, 1, day=12), 11440, "crypto") == jst_ms(7, day=13)
    assert type(forced_exit_ms(entry, 11440, "fx")) is int


def test_day_start():
    ts = times((7, 0), (9, 0), (9, 1))
    assert day_start(ts, "fx").tolist() == [False, True, False]
    assert day_start(ts, "crypto").tolist() == [True, False, False]


# 1時間ごとの行は日本時間の正時になり、日の初めの行がある
def test_day_start_rows():
    start = jst_ms(0)
    count = 4 * 1440
    close = 150 + np.random.default_rng(1).normal(0.0, 0.01, count).cumsum()
    series = Series(
        start + np.arange(count, dtype=np.int64) * MINUTE_MS,
        *(close for _ in range(4)),
        np.full(count, 0.02),
    )
    step_min = load_predict_config(REAL_CONFIG).step_minutes[11440]
    assert step_min == 60
    features = build_features(series, step_min=step_min, others={}, groups=())
    assert (features.ts_ms % (60 * MINUTE_MS) == 0).all()
    for market, hour in (("fx", 9), ("crypto", 7)):
        found = features.ts_ms[day_start(features.ts_ms, market)]
        assert len(found) >= 2
        assert ((found + 9 * 3_600_000) % 86_400_000 == hour * 3_600_000).all()
        assert prediction_window(found, 11440, market=market).all()
