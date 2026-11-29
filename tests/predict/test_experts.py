from datetime import UTC, datetime

import numpy as np
import pytest

from fx_trader.models import to_ms
from fx_trader.predict.experts import (
    INDICATOR_EXPERTS,
    expert_inputs,
    fit_indicator_experts,
    fit_map,
    forecast_indicators,
)
from fx_trader.predict.features import Features, feature_names

HOUR_MS = 3_600_000
DAY_MS = 86_400_000
# 2026-03-04(水)の日本時間0時
JST_MIDNIGHT = to_ms(datetime(2026, 3, 3, 15, tzinfo=UTC))
NAMES = feature_names(())


# {
#   "責務": {"make_features": "指定の列の値と時刻から、特徴を作る"},
#   "処理": ["指定がない列は0で埋める"],
#   "引数": {"ts_ms": "予測の時刻", "columns": "列の名前と値の対応"},
#   "戻り値": {"features": "特徴"}
# }
def make_features(ts_ms, **columns):
    matrix = np.zeros((len(ts_ms), len(NAMES)), dtype=np.float32)
    for name, values in columns.items():
        matrix[:, NAMES.index(name)] = values
    index = np.arange(len(ts_ms), dtype=np.int64)
    return Features(np.asarray(ts_ms, dtype=np.int64), matrix, NAMES, index)


def test_every_expert_has_one_group_and_a_kind():
    names = [spec.name for spec in INDICATOR_EXPERTS]
    assert len(set(names)) == len(names)
    assert {spec.group for spec in INDICATOR_EXPERTS} == {
        "trend",
        "reversal",
        "breakout",
        "calendar",
    }
    assert {spec.kind for spec in INDICATOR_EXPERTS} <= {"binned", "category"}


def test_inputs_come_from_feature_columns_and_the_adx_follows_the_cross_direction():
    ts = [JST_MIDNIGHT + step for step in range(3)]
    features = make_features(
        ts,
        ma_cross=[1.0, -1.0, 0.0],
        adx=[0.3, 0.3, 0.3],
        rsi=[0.1, 0.2, 0.3],
        donchian=[-0.4, 0.0, 0.4],
    )
    inputs = expert_inputs(features)
    assert set(inputs) == {spec.name for spec in INDICATOR_EXPERTS}
    assert inputs["ma_cross"].tolist() == [1.0, -1.0, 0.0]
    assert inputs["adx"].tolist() == pytest.approx([0.3, -0.3, 0.0])
    assert inputs["rsi"].tolist() == pytest.approx([0.1, 0.2, 0.3])
    assert inputs["donchian"].tolist() == pytest.approx([-0.4, 0.0, 0.4])


def test_calendar_inputs_use_japan_time():
    # 日本時間 2026-03-04(水) 9:30 と 10:00、2026-03-05(木) 23:00
    ts = [
        JST_MIDNIGHT + 9 * HOUR_MS + 30 * 60_000,
        JST_MIDNIGHT + 10 * HOUR_MS,
        JST_MIDNIGHT + DAY_MS + 23 * HOUR_MS,
    ]
    inputs = expert_inputs(make_features(ts))
    assert inputs["calendar_hour"].tolist() == [9, 10, 23]
    assert inputs["calendar_weekday"].tolist() == [2, 2, 3]
    # 仲値(9時55分)の前の9時台は1、他は0
    assert inputs["calendar_fixing"].tolist() == [1, 0, 0]


def test_binned_map_recovers_the_mean_by_bin_and_clips_outside_values():
    rng = np.random.default_rng(0)
    x = rng.uniform(-1, 1, 5000)
    y = np.where(x > 0, 0.5, -0.5) + rng.normal(0, 0.05, 5000)
    mapping = fit_map("binned", x, y, bins=10)
    predicted = mapping.predict(np.array([-0.9, 0.9, -5.0, 5.0, np.nan]))
    assert predicted[:4] == pytest.approx([-0.5, 0.5, -0.5, 0.5], abs=0.05)
    assert np.isnan(predicted[4])


def test_category_map_gives_zero_for_an_unseen_category():
    mapping = fit_map("category", np.array([1, 1, 2, 2, 2]), np.array([1.0, 3.0, -1.0, -1.0, -1.0]))
    assert mapping.predict(np.array([1, 2, 9])).tolist() == [2.0, -1.0, 0.0]


def test_map_ignores_rows_without_finite_values():
    x = np.array([np.nan, 0.0, 1.0, 2.0, 3.0])
    y = np.array([9.0, 1.0, 1.0, np.nan, 1.0])
    mapping = fit_map("binned", x, y, bins=2)
    assert mapping.predict(np.array([0.5]))[0] == pytest.approx(1.0)


def test_forecasts_scale_by_the_atr_and_use_only_the_fitted_rows():
    ts = JST_MIDNIGHT + np.arange(400, dtype=np.int64) * 60_000
    rng = np.random.default_rng(1)
    # 0付近に値がないので、中央の区切りが符号の境目になる
    ma = np.where(np.arange(400) % 2 == 0, 1.0, -1.0) * rng.uniform(0.2, 1.0, 400)
    inputs = expert_inputs(make_features(ts, ma_cross=ma))
    target = np.where(ma > 0, 1.0, -1.0)
    maps = fit_indicator_experts(inputs, np.arange(200), target, bins=4)
    atr = np.full(400, 2.0)
    forecast = forecast_indicators(maps, inputs, np.arange(200, 400), atr)
    names = [spec.name for spec in INDICATOR_EXPERTS]
    column = forecast[:, names.index("ma_cross")]
    assert forecast.shape == (200, len(names))
    assert np.sign(column).tolist() == np.sign(ma[200:]).tolist()
    assert np.abs(column).max() == pytest.approx(2.0, abs=0.2)
    # 学習に使っていない行の目標を変えても、予想は同じ
    changed = np.r_[target[:200], -target[200:]]
    again = fit_indicator_experts(inputs, np.arange(200), changed, bins=4)
    assert np.array_equal(
        forecast_indicators(again, inputs, np.arange(200, 400), atr), forecast, equal_nan=True
    )


def test_forecast_is_nan_without_an_atr():
    ts = [JST_MIDNIGHT, JST_MIDNIGHT + 60_000]
    inputs = expert_inputs(make_features(ts, ma_cross=[0.5, 0.5]))
    maps = fit_indicator_experts(inputs, np.arange(2), np.array([1.0, 1.0]), bins=2)
    forecast = forecast_indicators(maps, inputs, np.arange(2), np.array([np.nan, 1.0]))
    assert np.isnan(forecast[0]).all()
    assert np.isfinite(forecast[1]).all()
