import numpy as np
import pytest
from external_data import cut, walk, without

from fx_trader.external.experts import (
    EXTERNAL_EXPERTS,
    external_inputs,
    external_names,
    fit_external_experts,
    forecast_external,
)
from fx_trader.external.signals import SignalSettings
from fx_trader.predict.experts import GROUP_LABELS
from fx_trader.predict.series import Series

SETTINGS = SignalSettings(
    bar_min=5,
    atr_bars=5,
    slope_bars=10,
    st_period=5,
    ibs_bars=2,
    candle_avg=5,
    candle_context=3,
    tsmom_lookbacks=(3, 12, 48),
    tsmom_vol_bars=60,
    vr_window=60,
    vr_q=4,
    ac_window=40,
)


def rows_of(series, step=5, first=400):
    # 5分ごとの、まとめた足の最後の1分足の位置
    return np.arange(first + step - 1, len(series.ts_ms), step, dtype=np.int64)


def test_every_expert_has_a_unique_name_group_kind_and_source():
    names = external_names()
    assert len(set(names)) == len(names) == len(EXTERNAL_EXPERTS)
    assert 5 <= len(names) <= 8
    for spec in EXTERNAL_EXPERTS:
        assert spec.kind in ("binned", "category")
        assert spec.source and spec.license and spec.version and spec.method
    known = set(GROUP_LABELS) | {"pattern", "regime"}
    assert {spec.group for spec in EXTERNAL_EXPERTS} <= known


def test_inputs_have_one_value_per_row_and_are_mostly_finite_after_warmup():
    series = walk(days=8, seed=3)
    index = rows_of(series)
    inputs = external_inputs(series, index, SETTINGS)
    assert tuple(inputs) == external_names()
    for name, values in inputs.items():
        assert len(values) == len(index), name
    for name in set(inputs) - {"range_breakout"}:
        assert np.isfinite(inputs[name]).mean() > 0.9, name


def test_unknown_expert_name_is_rejected():
    series = walk(days=2)
    with pytest.raises(ValueError):
        external_inputs(series, np.array([100]), SETTINGS, names=["nope"])


def test_names_select_only_those_experts():
    series = walk(days=2)
    inputs = external_inputs(series, np.array([500, 600]), SETTINGS, names=["tsmom"])
    assert tuple(inputs) == ("tsmom",)


def test_a_row_value_does_not_change_when_the_future_is_cut():
    series = walk(days=8, seed=4)
    index = rows_of(series)
    full = external_inputs(series, index, SETTINGS)
    for position in (3000, 6000, 9000):
        short = cut(series, position + 1)
        row = int(np.flatnonzero(index == position)[0]) if position in index else None
        if row is None:
            row = int(np.searchsorted(index, position)) - 1
        at = index[row]
        part = external_inputs(short, np.array([at]), SETTINGS)
        for name in full:
            assert np.array_equal(part[name], full[name][[row]], equal_nan=True), name


def test_a_row_value_does_not_change_when_the_future_is_rewritten():
    series = walk(days=8, seed=5)
    index = rows_of(series)
    at = int(index[len(index) // 2])
    base = external_inputs(series, np.array([at]), SETTINGS)
    rng = np.random.default_rng(0)
    after = slice(at + 1, None)
    wild = Series(
        series.ts_ms,
        series.open.copy(),
        series.high.copy(),
        series.low.copy(),
        series.close.copy(),
        series.spread,
    )
    for column in (wild.open, wild.high, wild.low, wild.close):
        column[after] = 100 + rng.normal(0, 50, len(column[after]))
    changed = external_inputs(wild, np.array([at]), SETTINGS)
    for name in base:
        assert np.array_equal(base[name], changed[name], equal_nan=True), name


def test_a_row_inside_an_unfinished_bar_uses_the_last_finished_bar():
    series = walk(days=8, seed=6)
    index = np.array([5000 // 5 * 5 - 1, 5000 // 5 * 5 + 2], dtype=np.int64)
    inputs = external_inputs(series, index, SETTINGS)
    # 同じまとめた足の中の2行は、最後に終わった足が同じなので、値が同じ
    assert index[1] - index[0] == 3
    for name in inputs:
        left, right = inputs[name]
        assert (np.isnan(left) and np.isnan(right)) or left == right


def test_a_row_after_a_missing_bar_is_nan():
    series = walk(days=8, seed=7)
    # 5000付近の1つのまとめた足の1分足を1本落とすと、その足が作れない
    gap = without(series, [5003])
    at = int(np.searchsorted(gap.ts_ms, series.ts_ms[5007]))
    inputs = external_inputs(gap, np.array([at]), SETTINGS)
    for name in inputs:
        assert np.isnan(inputs[name]).all(), name


def test_empty_series_gives_nan_rows():
    series = walk(days=1)
    short = cut(series, 3)
    inputs = external_inputs(short, np.array([2]), SETTINGS)
    assert all(np.isnan(values).all() for values in inputs.values())


def test_fit_uses_only_the_given_rows_and_forecast_scales_by_atr():
    series = walk(days=8, seed=8)
    index = rows_of(series)
    inputs = external_inputs(series, index, SETTINGS)
    rng = np.random.default_rng(1)
    target = rng.normal(0, 1, len(index))
    train = np.arange(0, 300)
    maps = fit_external_experts(inputs, train, target)
    assert tuple(maps) == external_names()
    # 学習の外の行の結果を変えても、対応は変わらない
    other = target.copy()
    other[300:] = 99.0
    same = fit_external_experts(inputs, train, other)
    for name in maps:
        assert np.array_equal(maps[name].values, same[name].values)
    atr = np.full(len(index), 0.5)
    atr[10] = np.nan
    rows = np.arange(300, 320)
    forecasts = forecast_external(maps, inputs, rows, atr)
    assert forecasts.shape == (20, len(maps))
    nonzero = forecasts[np.isfinite(forecasts)]
    assert len(nonzero)
    half = forecast_external(maps, inputs, rows, np.full(len(index), 1.0))
    assert np.allclose(half[np.isfinite(half)] * 0.5, forecasts[np.isfinite(forecasts)])
    # ATRがない行はnan
    assert np.isnan(forecast_external(maps, inputs, np.array([10]), atr)).all()


def test_fit_learns_the_reverse_direction_when_the_signal_is_inverted():
    series = walk(days=8, seed=9)
    index = rows_of(series)
    inputs = external_inputs(series, index, SETTINGS, names=["ibs_reversion"])
    target = -np.nan_to_num(inputs["ibs_reversion"])
    maps = fit_external_experts(inputs, np.arange(len(index)), target)
    forecast = forecast_external(maps, inputs, np.arange(len(index)), np.full(len(index), 1.0))
    ok = np.isfinite(forecast[:, 0]) & np.isfinite(inputs["ibs_reversion"])
    assert np.corrcoef(forecast[ok, 0], inputs["ibs_reversion"][ok])[0, 1] < -0.9
