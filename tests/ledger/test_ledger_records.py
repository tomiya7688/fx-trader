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


def test_account_id_defaults_to_main_on_every_account_record():
    for record in (prediction(), trade(), order(), fill(), mode_change()):
        assert record.account_id == "main"
    assert Decision(prediction().key, "virtual", T0, True, "ok").account_id == "main"


@pytest.mark.parametrize("bad", ["", "Main", "a b", "-x", "x" * 33, "a/b", "日本"])
def test_a_malformed_account_id_cannot_make_a_record(bad):
    for make in (prediction, trade, order, fill, mode_change):
        with pytest.raises(ValueError):
            make(account_id=bad)
    with pytest.raises(ValueError):
        Decision(prediction().key, "virtual", T0, True, "ok", bad)


def test_a_row_without_account_id_reads_as_main():
    # 識別子を足す前に保存した行は、識別子の欄がない
    for record in (prediction(), trade(), order(), fill(), mode_change()):
        body = to_dict(record)
        del body["account_id"]
        assert from_dict(type(record), body) == record


def test_account_id_round_trips_and_is_kept_in_the_body():
    for record in (prediction(account_id="trend-01"), trade(account_id="random_01")):
        body = to_dict(record)
        assert body["account_id"] == record.account_id
        assert from_dict(type(record), body) == record


def test_keys_of_main_do_not_change_and_other_accounts_have_their_own_keys():
    assert key_of(trade(account_id="trend-01")) == "trend-01:t1"
    assert key_of(fill(account_id="trend-01")) == "trend-01:f1"
    assert key_of(trade(account_id="trend-01")) != key_of(trade(account_id="random-01"))
    other = prediction(account_id="trend-01")
    assert other.key == prediction_key(T0, "USD_JPY", 15, "v1", "trend-01")
    assert other.key != prediction().key
    assert prediction_key(T0, "USD_JPY", 15, "v1") == prediction().key
    first = Decision(prediction().key, "virtual", T0, True, "ok", "main")
    second = Decision(other.key, "virtual", T0, True, "ok", "trend-01")
    assert key_of(first) != key_of(second)
    # 注文とモード変更は、訂正を持たない履歴のまま
    assert key_of(order(account_id="trend-01")) == "o1"
    assert key_of(mode_change(account_id="trend-01")) == ""
