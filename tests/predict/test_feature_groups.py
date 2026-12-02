from dataclasses import fields, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest
from features_v2_fixture import PARAMETERS, fixture_inputs

from fx_trader.models import MINUTE_MS, to_ms
from fx_trader.predict.features import (
    FEATURE_GROUPS,
    build_features,
    feature_names,
)
from fx_trader.predict.indicators import atr
from fx_trader.predict.series import Series, resample
from fx_trader.predict.sessions import trading_day

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "features_v2.npz"
# 日本時間の月曜日7時(取引日の始まり)
DAY_START_MS = to_ms(datetime(2026, 3, 1, 22, tzinfo=UTC))
DAY_MS = 86_400_000
ALL_GROUPS = tuple(group for group in FEATURE_GROUPS if group not in ("macro", "daily"))


def make_series(close, start_ms=DAY_START_MS, noise=0.0):
    close = np.asarray(close, dtype=np.float64)
    ts = start_ms + np.arange(len(close), dtype=np.int64) * MINUTE_MS
    open_ = np.concatenate((close[:1], close[:-1]))
    return Series(
        ts,
        open_,
        np.maximum(open_, close) + noise,
        np.minimum(open_, close) - noise,
        close,
        np.full(len(close), 0.02),
    )


def walk(count, seed=1, level=150.0, scale=0.02, start_ms=DAY_START_MS):
    steps = np.random.default_rng(seed).normal(0.0, scale, count)
    return make_series(level + np.cumsum(steps), start_ms, noise=scale / 4)


def take(series, keep):
    return Series(*(getattr(series, field.name)[keep] for field in fields(Series)))


def column(features, name):
    return features.matrix[:, features.names.index(name)]


def hourly_atr(series, ts_ms):
    # 予測の時刻までに終わった最後の60分の足のATR
    bars = resample(series, 60)
    values = atr(bars.high, bars.low, bars.close, 14)
    last = np.searchsorted(bars.ts_ms, ts_ms - 60 * MINUTE_MS, side="right") - 1
    return values[last]


def row_at(features, position):
    return features.index.tolist().index(position)


def test_v2_columns_unchanged():
    saved = np.load(FIXTURE)
    series, step_min, others = fixture_inputs(PARAMETERS)
    features = build_features(series, step_min=step_min, others=others)
    assert features.names == tuple(saved["names"])
    assert np.array_equal(features.ts_ms, saved["ts_ms"])
    assert np.array_equal(features.index, saved["index"])
    assert np.array_equal(features.matrix, saved["matrix"])


def test_group_names_follow_the_definition_order():
    names = feature_names(["b", "a"], ["events", "trend"])
    assert names[-4:] == ("ret_240", "ret_1440", "vol_ratio", "nfp_day")
    features = build_features(walk(3000), step_min=15, others={}, groups=["events", "trend"])
    assert features.names == feature_names([], ["trend", "events"])
    # 全部の群の名前の順と、列を作る順が同じ
    every = tuple(group for group in FEATURE_GROUPS if group != "macro")
    assert feature_names([], every)[-len(sum(FEATURE_GROUPS.values(), ())) :] == sum(
        FEATURE_GROUPS.values(), ()
    )


def test_unknown_group_is_rejected():
    with pytest.raises(ValueError, match="知らない特徴の群"):
        feature_names([], ["trend", "nope"])
    with pytest.raises(ValueError, match="知らない特徴の群"):
        build_features(walk(300), step_min=5, others={}, groups=["nope"])


def test_new_features_ignore_future_bars():
    # 30日分。前の取引日と28800本の長い期間がそろう
    count = 30 * 1440
    series = walk(count, level=150.0)
    full = build_features(series, step_min=60, others={}, groups=ALL_GROUPS)
    cut = 29 * 1440 + 300
    changed = replace(
        series,
        **{
            name: np.where(
                np.arange(count) >= cut, getattr(series, name) * 1.5, getattr(series, name)
            )
            for name in ("open", "high", "low", "close", "spread")
        },
    )
    after = build_features(changed, step_min=60, others={}, groups=ALL_GROUPS)
    before = full.index < cut
    assert before.sum() > 10
    assert np.array_equal(full.index[before], after.index[after.index < cut])
    assert np.array_equal(full.matrix[before], after.matrix[after.index < cut])


def test_previous_day_is_finished():
    series = walk(5 * 1440)
    features = build_features(series, step_min=15, others={}, groups=["levels"])
    day = trading_day(series.ts_ms)
    # 3日目の途中の行は、2日目の全体を前の日にする
    rows = np.flatnonzero(day[features.index] == day[0] + 2)
    assert len(rows) > 50
    previous = day == day[0] + 1
    ts = features.ts_ms[rows]
    scale = hourly_atr(series, ts)
    close = series.close[features.index[rows]]
    for name, level in (
        ("prev_high", series.high[previous].max()),
        ("prev_low", series.low[previous].min()),
        ("prev_close", series.close[previous][-1]),
    ):
        expected = (close - level) / scale
        assert np.allclose(column(features, name)[rows], expected, rtol=1e-4, atol=1e-4)
    # 1日目の行は前の取引日がなく、除かれる
    assert not (day[features.index] == day[0]).any()


def test_previous_day_skips_weekend_and_short_day():
    series = walk(6 * 1440)
    day = trading_day(series.ts_ms)
    offset = day - day[0]
    # 2日目を全部除き、3日目は100本だけ残す。4日目の前の取引日は1日目
    first_of_third = np.flatnonzero(offset == 2)[:100]
    keep = (offset != 1) & ((offset != 2) | np.isin(np.arange(len(day)), first_of_third))
    gapped = take(series, keep)
    features = build_features(gapped, step_min=15, others={}, groups=["levels"])
    day = trading_day(gapped.ts_ms)
    rows = np.flatnonzero(day[features.index] == day[0] + 3)
    assert len(rows) > 50
    first = day == day[0]
    high = gapped.high[first].max()
    scale = hourly_atr(gapped, features.ts_ms[rows])
    close = gapped.close[features.index[rows]]
    assert np.allclose(column(features, "prev_high")[rows], (close - high) / scale, atol=1e-4)
    # 3日目は2日目がなく、足が少ない1日前なので、前の取引日は1日目になる
    short_rows = np.flatnonzero(day[features.index] == day[0] + 2)
    assert (len(short_rows) == 0) or np.allclose(
        column(features, "prev_high")[short_rows],
        (gapped.close[features.index[short_rows]] - high)
        / hourly_atr(gapped, features.ts_ms[short_rows]),
        atol=1e-4,
    )


def test_day_levels_are_cumulative():
    series = walk(4 * 1440)
    features = build_features(series, step_min=15, others={}, groups=["levels"])
    day = trading_day(series.ts_ms)
    rows = np.flatnonzero(day[features.index] == day[0] + 2)
    start = np.flatnonzero(day == day[0] + 2)[0]
    for row in rows[::37]:
        position = features.index[row]
        scale = hourly_atr(series, features.ts_ms[row : row + 1])[0]
        close = series.close[position]
        today = slice(start, position + 1)
        assert column(features, "day_open")[row] == pytest.approx(
            (close - series.open[start]) / scale, abs=1e-4
        )
        assert column(features, "day_high")[row] == pytest.approx(
            (close - series.high[today].max()) / scale, abs=1e-4
        )
        assert column(features, "day_low")[row] == pytest.approx(
            (close - series.low[today].min()) / scale, abs=1e-4
        )


def test_seven_oclock_row():
    series = walk(4 * 1440)
    features = build_features(series, step_min=60, others={}, groups=["levels"])
    day = trading_day(series.ts_ms)
    boundary = DAY_START_MS + 2 * DAY_MS
    # 7時ちょうどの行は、6時59分の足の取引日(2日目)を当日とする
    row = int(np.flatnonzero(features.ts_ms == boundary)[0])
    position = features.index[row]
    assert series.ts_ms[position] == boundary - MINUTE_MS
    start = np.flatnonzero(day == day[position])[0]
    scale = hourly_atr(series, features.ts_ms[row : row + 1])[0]
    close = series.close[position]
    expected_high = (close - series.high[start : position + 1].max()) / scale
    assert column(features, "day_high")[row] == pytest.approx(expected_high, abs=1e-4)
    # 前の取引日は1日目
    first = day == day[0]
    expected_prev = (close - series.high[first].max()) / scale
    assert column(features, "prev_high")[row] == pytest.approx(expected_prev, abs=1e-4)


@pytest.mark.parametrize(
    ("level", "step", "scale"),
    [(150.2, 0.5, 0.02), (1.083, 0.005, 0.0002), (15_300_000.0, 50_000.0, 2000.0)],
)
def test_round_step(level, step, scale):
    series = walk(3000, level=level, scale=scale)
    features = build_features(series, step_min=15, others={}, groups=["round"])
    close = series.close[features.index].astype(np.float64)
    expected = (close - step * np.round(close / step)) / hourly_atr(series, features.ts_ms)
    assert np.allclose(column(features, "round_gap"), expected, rtol=1e-3, atol=1e-3)


def feature_row(end_jst, groups, minutes=1500):
    # 日本時間のend_jstに予測の時刻が来る行を作り、その行の列を返す
    end_ms = to_ms((end_jst - timedelta(hours=9)).replace(tzinfo=UTC))
    series = walk(minutes, start_ms=end_ms - minutes * MINUTE_MS)
    features = build_features(series, step_min=1, others={}, groups=groups)
    assert features.ts_ms[-1] == end_ms
    return {name: float(column(features, name)[-1]) for name in features.names}


@pytest.mark.parametrize(
    ("hour", "minute", "tokyo", "europe", "us"),
    [(10, 0, 1, 0, 0), (17, 30, 0, 1, 0), (23, 0, 0, 1, 1), (0, 30, 0, 1, 1), (3, 0, 0, 0, 1)],
)
def test_session_flags(hour, minute, tokyo, europe, us):
    row = feature_row(datetime(2026, 3, 11, hour, minute), ["session"])
    assert (row["sess_tokyo"], row["sess_europe"], row["sess_us"]) == (tokyo, europe, us)


@pytest.mark.parametrize(
    ("when", "london", "ny"),
    [
        # 夏(英米とも夏時間): ロンドンは日本時間15時から24時、ニューヨークは21時から5時
        (datetime(2026, 7, 1, 15, 30), 1, 0),
        (datetime(2026, 7, 1, 21, 30), 1, 1),
        (datetime(2026, 7, 2, 0, 30), 0, 1),
        (datetime(2026, 7, 2, 5, 30), 0, 0),
        # 冬: ロンドンは16時から1時、ニューヨークは22時から6時
        (datetime(2026, 1, 7, 15, 30), 0, 0),
        (datetime(2026, 1, 7, 0, 30), 1, 1),
        (datetime(2026, 1, 7, 5, 30), 0, 1),
    ],
)
def test_fixings_sessions_follow_summer_time(when, london, ny):
    row = feature_row(when, ["fixings"])
    assert (row["sess_london"], row["sess_ny"]) == (london, ny)


def test_fixings_times_use_local_time():
    # 夏のロンドン16時は日本時間0時。冬は1時
    assert feature_row(datetime(2026, 7, 2, 0, 0), ["fixings"])["to_london_fix"] == 0
    assert feature_row(datetime(2026, 1, 7, 1, 0), ["fixings"])["to_london_fix"] == 0
    # 冬のニューヨーク17時は日本時間7時。1時間前は1日の1/24
    row = feature_row(datetime(2026, 1, 7, 6, 0), ["fixings"])
    assert row["to_ny_close"] == pytest.approx(60 / 1440)


def test_event_clock_counts_to_next_release():
    # 2024-03-08(金)22:30 日本時間は雇用統計(米東部8:30、冬時間)の発表
    row = feature_row(datetime(2024, 3, 8, 21, 30), ["event_clock"])
    assert row["to_event"] == pytest.approx(60 / 1440)
    after = feature_row(datetime(2024, 3, 8, 23, 0), ["event_clock"])
    assert after["since_event"] == pytest.approx(30 / 1440)
    assert 0 <= after["to_event"] <= 1


def test_to_fixing_is_fraction_of_day():
    assert feature_row(datetime(2026, 3, 11, 9, 55), ["session"])["to_fixing"] == 0
    row = feature_row(datetime(2026, 3, 11, 10, 0), ["session"])
    assert row["to_fixing"] == pytest.approx(1435 / 1440, rel=1e-6)


@pytest.mark.parametrize(
    ("day", "gotobi", "month_end", "nfp"),
    [
        # 5の付く日
        (datetime(2026, 3, 5), 1, 0, 0),
        # 最初の金曜日だが、5と10の付く日ではない
        (datetime(2026, 3, 6), 0, 0, 1),
        (datetime(2026, 3, 10), 1, 0, 0),
        # 15日は日曜日なので、直前の金曜日の13日を1にする
        (datetime(2026, 3, 13), 1, 0, 0),
        (datetime(2026, 3, 30), 1, 0, 0),
        (datetime(2026, 3, 31), 0, 1, 0),
        # 28日は土曜日。2月は30日未満なので28日が対象になり、直前の金曜日の27日を1にする
        (datetime(2026, 2, 27), 1, 1, 0),
        (datetime(2026, 2, 6), 0, 0, 1),
    ],
)
def test_calendar_flags(day, gotobi, month_end, nfp):
    row = feature_row(day.replace(hour=12), ["session", "events"], minutes=1000)
    assert (row["gotobi"], row["month_end"], row["nfp_day"]) == (gotobi, month_end, nfp)


def test_vol_ratio_needs_history():
    short = build_features(walk(28_000), step_min=60, others={}, groups=["trend"])
    assert len(short.ts_ms) == 0
    count = 29_500
    series = walk(count)
    features = build_features(series, step_min=1, others={}, groups=["trend"])
    assert features.index.min() >= 28_800
    steps = np.diff(np.log(series.close))
    expected = np.sqrt(np.mean(steps[-60:] ** 2)) / np.sqrt(np.mean(steps[-28_800:] ** 2))
    assert column(features, "vol_ratio")[-1] == pytest.approx(expected, rel=1e-3)
    last = features.index[-1]
    assert column(features, "ret_240")[-1] == pytest.approx(
        series.close[last] / series.close[last - 240] - 1, rel=1e-4
    )
    assert column(features, "ret_1440")[-1] == pytest.approx(
        series.close[last] / series.close[last - 1440] - 1, rel=1e-4
    )


def test_vol_ratio_is_zero_when_prices_never_move():
    series = make_series(np.full(29_500, 150.0))
    features = build_features(series, step_min=60, others={}, groups=["trend"])
    assert len(features.ts_ms) == 0 or (column(features, "vol_ratio") == 0).all()


# {
#   "責務": {"test_daily_group_uses_only_finished_days": "日足の群が、完了した前の日と今の終値だけを使うことを確かめる"},
#   "処理": [
#     "30日分の1分足で、日足の群の列を作る",
#     "ある時刻より後の足を変えても、その時刻までの行の値が変わらない",
#     "d_ret_1が、今の終値と前の日の最後の終値から求めた値と同じ"
#   ],
#   "引数": {},
#   "戻り値": []
# }
def test_daily_group_uses_only_finished_days() -> None:
    count = 30 * 1440
    series = walk(count, seed=5)
    full = build_features(series, step_min=60, others={}, groups=("daily",))
    assert len(full.ts_ms) > 50
    names = list(full.names)
    cut_ms = DAY_START_MS + 27 * DAY_MS + 5 * 3_600_000
    later = series.ts_ms >= cut_ms
    changed = replace(
        series,
        **{
            name: np.where(later, getattr(series, name) * 1.3, getattr(series, name))
            for name in ("open", "high", "low", "close")
        },
    )
    after = build_features(changed, step_min=60, others={}, groups=("daily",))
    keep = full.ts_ms <= cut_ms
    assert keep.sum() > 10
    np.testing.assert_array_equal(full.matrix[keep], after.matrix[: keep.sum()])
    # 前の日の最後の終値との変化率
    row = len(full.ts_ms) - 1
    index = full.index[row]
    days = trading_day(series.ts_ms)
    previous_close = series.close[np.flatnonzero(days < days[index])[-1]]
    expected = series.close[index] / previous_close - 1
    assert full.matrix[row, names.index("d_ret_1")] == pytest.approx(expected, rel=1e-5)
    # 今の値は過去20日の幅の外に出ることがある(抜けた時)ので、範囲は決めず有限であることだけ見る
    assert np.isfinite(full.matrix).all()
    # 他の群と一緒に作っても、列の名前と値の組が同じ
    both = build_features(series, step_min=60, others={}, groups=("session", "events", "daily"))
    events = build_features(series, step_min=60, others={}, groups=("session", "events"))
    rows = np.isin(events.ts_ms, both.ts_ms)
    for name in ("nfp_day", "gotobi", "to_fixing"):
        np.testing.assert_array_equal(
            both.matrix[:, both.names.index(name)], events.matrix[rows, events.names.index(name)]
        )
    np.testing.assert_array_equal(
        both.matrix[:, both.names.index("d_ret_5")],
        full.matrix[np.isin(full.ts_ms, both.ts_ms), names.index("d_ret_5")],
    )
