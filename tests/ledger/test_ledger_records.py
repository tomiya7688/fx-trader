import dataclasses
from dataclasses import replace

import pytest
from ledger_data import SPREAD, T0, fill, mode_change, order, prediction, trade

from fx_trader.ledger.records import (
    Decision,
    from_dict,
    judge_outcome,
    key_of,
    kind_of,
    prediction_key,
    to_dict,
)


def test_prediction_key_is_stable_and_distinguishes_versions():
    one = prediction()
    assert one.key == prediction_key(T0, "USD_JPY", 15, "v1")
    assert one.key != prediction(version="v2").key
    assert one.key != prediction(horizon_min=60).key


def test_outcome_inside_spread_is_no_change():
    # 大きさがスプレッド以下の値動きは、変化なし
    assert judge_outcome(prediction(), 150.0 + SPREAD, T0 + 1).direction == 0
    assert judge_outcome(prediction(), 150.0 - SPREAD, T0 + 1).direction == 0
    assert judge_outcome(prediction(), 150.0 + 0.125, T0 + 1).direction == 1
    outcome = judge_outcome(prediction(), 149.5, T0 + 1)
    assert (outcome.direction, outcome.change, outcome.prediction_key) == (
        -1,
        -0.5,
        prediction().key,
    )


def test_every_record_round_trips_through_dict():
    decision = Decision(prediction().key, "virtual", T0, True, "期待値が基準以上")
    for record in (prediction(), decision, trade(), order(), fill(), mode_change()):
        assert from_dict(type(record), to_dict(record)) == record
        assert kind_of(record) in {"prediction", "decision", "trade", "order", "fill", "mode"}


def test_keys():
    assert key_of(trade()) == "t1"
    assert key_of(fill()) == "f1"
    assert key_of(prediction()) == prediction().key
    assert key_of(order()) == "o1"
    assert key_of(mode_change()) == ""


@pytest.mark.parametrize(
    "bad",
    [
        lambda: prediction(direction=2),
        lambda: prediction(prob_up=1.5),
        lambda: prediction(range_low=1.0, range_high=0.0),
        lambda: prediction(symbol=""),
        lambda: prediction(spread=-1.0),
        lambda: prediction(mid=float("nan")),
        lambda: trade(account="paper"),
        lambda: trade(asset="stock"),
        lambda: trade(qty=0.0),
        lambda: trade(exit_ms=T0 - 1),
        lambda: order(state="done"),
        lambda: order(kind="other"),
        lambda: fill(qty=-1.0),
        lambda: mode_change(mode="live"),
        lambda: mode_change(reason=""),
    ],
)
def test_invalid_records_are_rejected(bad):
    with pytest.raises(ValueError):
        bad()


def test_records_cannot_be_changed_in_place():
    with pytest.raises(dataclasses.FrozenInstanceError):
        prediction().direction = -1  # type: ignore[misc]
    assert replace(trade(), pnl=1.0).pnl == 1.0
