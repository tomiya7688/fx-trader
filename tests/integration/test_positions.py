"""持ち高の段階の統合のテスト。"""

import numpy as np
import pytest

from fx_trader.integration.positions import (
    blend_targets,
    follow_band,
    follow_partial,
    position_returns,
)


def test_blend_nets_opposite_targets():
    targets = np.array([[1.0, 1.0, 0.0], [-1.0, 1.0, np.nan]])
    assert np.allclose(blend_targets(targets), [0.0, 1.0, 0.0])


def test_blend_uses_weights_and_ignores_missing():
    targets = np.array([[1.0, 1.0], [-1.0, np.nan]])
    out = blend_targets(targets, weights=np.array([3.0, 1.0]))
    assert np.allclose(out, [0.5, 1.0])


def test_blend_rejects_negative_weight():
    with pytest.raises(ValueError):
        blend_targets(np.zeros((2, 3)), weights=np.array([1.0, -1.0]))


def test_band_moves_only_to_the_edge():
    aim = np.array([0.1, 0.5, 0.45, -0.5, 0.0])
    held = follow_band(aim, 0.2)
    assert np.allclose(held, [0.0, 0.3, 0.3, -0.3, -0.2])


def test_zero_band_follows_the_aim():
    aim = np.array([0.1, -0.7, 0.0])
    assert np.allclose(follow_band(aim, 0.0), aim)


def test_band_accepts_a_width_per_row():
    held = follow_band(np.array([1.0, 1.0]), np.array([0.5, 0.0]))
    assert np.allclose(held, [0.5, 1.0])


def test_partial_moves_a_fraction_each_row():
    held = follow_partial(np.array([1.0, 1.0, -1.0]), 0.5)
    assert np.allclose(held, [0.5, 0.75, -0.125])


@pytest.mark.parametrize("rate", [0.0, 1.5, -0.1])
def test_partial_rejects_rate_out_of_range(rate):
    with pytest.raises(ValueError):
        follow_partial(np.zeros(3), rate)


def test_returns_charge_only_the_change():
    position = np.array([1.0, 1.0, -1.0])
    move = np.array([0.01, -0.02, -0.01])
    gross, cost = position_returns(position, move, change_cost=0.001)
    assert np.allclose(gross, [0.01, -0.02, 0.01])
    assert np.allclose(cost, [0.001, 0.0, 0.002])


def test_returns_charge_carry_on_the_held_side():
    position = np.array([0.5, -0.5])
    gross, cost = position_returns(
        position,
        np.zeros(2),
        change_cost=0.0,
        nights=np.array([1, 3]),
        carry_long=0.0002,
        carry_short=0.0004,
    )
    assert np.allclose(cost, [0.0001, 0.0006])


def test_band_does_not_use_later_rows():
    rng = np.random.default_rng(0)
    aim = rng.uniform(-1, 1, 200)
    changed = aim.copy()
    changed[120:] = rng.uniform(-1, 1, 80)
    for follow, value in ((follow_band, 0.2), (follow_partial, 0.3)):
        assert np.allclose(follow(aim, value)[:120], follow(changed, value)[:120])


@pytest.mark.parametrize("weights", [[np.nan, 1.0], [np.inf, 1.0]])
def test_blend_rejects_non_finite_weight(weights):
    with pytest.raises(ValueError):
        blend_targets(np.zeros((2, 3)), weights=np.array(weights))


@pytest.mark.parametrize("follow, value", [(follow_band, 0.0), (follow_partial, 1.0)])
def test_follow_keeps_the_position_when_the_aim_is_missing(follow, value):
    held = follow(np.array([np.nan, 0.5, np.nan, -0.5]), value)
    assert np.allclose(held, [0.0, 0.5, 0.5, -0.5])


@pytest.mark.parametrize("follow, value", [(follow_band, 0.1), (follow_partial, 0.5)])
def test_follow_rejects_infinite_aim(follow, value):
    with pytest.raises(ValueError):
        follow(np.array([0.0, np.inf]), value)


def test_band_rejects_nan_width():
    with pytest.raises(ValueError):
        follow_band(np.zeros(2), np.array([0.1, np.nan]))


@pytest.mark.parametrize(
    "position, move, change_cost, extra",
    [
        ([1.0, 1.0], [0.01], 0.0, {}),
        ([1.0, 1.0], [0.01, np.nan], 0.0, {}),
        ([np.nan, 1.0], [0.01, 0.0], 0.0, {}),
        ([1.0, 1.0], [0.01, 0.0], -0.001, {}),
        ([1.0, 1.0], [0.01, 0.0], [0.001, 0.001, 0.001], {}),
        ([1.0, 1.0], [0.01, 0.0], 0.0, {"nights": [1, -1]}),
        ([1.0, 1.0], [0.01, 0.0], 0.0, {"nights": [1]}),
        ([1.0, 1.0], [0.01, 0.0], 0.0, {"nights": [1, 0], "carry_long": np.nan}),
    ],
)
def test_returns_reject_inputs_that_do_not_line_up(position, move, change_cost, extra):
    extra = {key: np.array(v) if key == "nights" else v for key, v in extra.items()}
    with pytest.raises(ValueError):
        position_returns(np.array(position), np.array(move), np.array(change_cost), **extra)


def test_returns_add_change_cost_and_received_carry():
    gross, cost = position_returns(
        np.array([1.0, 0.0]),
        np.array([0.01, 0.0]),
        change_cost=np.array([0.001, 0.002]),
        nights=np.array([2, 0]),
        carry_long=-0.0001,
    )
    assert np.allclose(gross, [0.01, 0.0])
    assert np.allclose(cost, [0.0008, 0.002])


def test_returns_of_earlier_rows_do_not_change_with_later_rows():
    rng = np.random.default_rng(1)
    position, move = rng.uniform(-1, 1, 50), rng.normal(0, 0.01, 50)
    later_position, later_move = position.copy(), move.copy()
    later_position[30:], later_move[30:] = 0.0, 0.0
    first = position_returns(position, move, 0.001)
    second = position_returns(later_position, later_move, 0.001)
    for a, b in zip(first, second, strict=True):
        assert np.allclose(a[:30], b[:30])
