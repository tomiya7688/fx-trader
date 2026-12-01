# 注文の並び(期待値÷費用)と、気配の遅れで合図を出さない条件のテスト
from types import SimpleNamespace

from fx_trader.modes.config import ModesConfig
from fx_trader.modes.emergency import stale_quote
from fx_trader.runtime.entry import _rank_key, _trust


def _item(confidence, ev=float("nan"), cost=float("nan"), expected=float("nan")):
    prediction = SimpleNamespace(
        confidence=confidence,
        ev_direction_size=ev,
        ev_change=float("nan"),
        expected=expected,
        cost=cost,
    )
    return SimpleNamespace(prediction=prediction)


def test_order_follows_expected_value_over_cost_not_confidence():
    high_confidence = _item(0.9, ev=1.0, cost=1.0)
    high_ratio = _item(0.6, ev=3.0, cost=1.0)
    items = sorted([high_confidence, high_ratio], key=_rank_key)
    assert items[0] is high_ratio
    assert _trust(high_ratio) > _trust(high_confidence)


def test_unknown_expected_value_goes_after_known_ones_in_confidence_order():
    known = _item(0.5, ev=0.1, cost=1.0)
    a = _item(0.7)
    b = _item(0.9)
    ordered = sorted([a, known, b], key=_rank_key)
    assert ordered == [known, b, a]
    assert _trust(known) > _trust(b) > _trust(a)


def test_stale_quote_is_shorter_than_the_emergency_gap():
    config = ModesConfig()
    assert config.signal_stale_s == 5 and config.price_gap_s == 60
    assert not stale_quote(config, 1_000_000, 1_005_000)
    assert stale_quote(config, 1_000_000, 1_005_001)
