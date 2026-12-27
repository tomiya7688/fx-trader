"""予想の時刻が古い時は建てないことの単体テスト(runtime/entry.py の _check と prediction_stale)"""

from types import SimpleNamespace

from fx_trader.models import MINUTE_MS
from fx_trader.modes.config import ModesConfig
from fx_trader.predict.registry import STALE_MS
from fx_trader.runtime.entry import _check, prediction_stale

NOW = 600 * MINUTE_MS


def _item(prediction_ts: int, quote_ts: int = NOW):
    prediction = SimpleNamespace(
        ts_ms=prediction_ts, entry=1, direction=1, confidence=0.7, expected=0.1
    )
    target = SimpleNamespace(symbol="USD_JPY", source="gmo", horizon_min=15, step_min=15)
    quote = SimpleNamespace(ts_ms=quote_ts, bid=150.0, ask=150.01)
    return SimpleNamespace(prediction=prediction, target=target, quote=quote, external=False)


def _context():
    return SimpleNamespace(ts_ms=NOW)


def _config():
    return SimpleNamespace(modes=ModesConfig())


def _providers():
    # 金利を返さない部品。鮮度の検査を通った候補は no_rate になる
    return SimpleNamespace(rate=lambda symbol, ts_ms: None)


def test_the_limit_is_the_two_minute_freshness_of_the_registry():
    assert STALE_MS == 2 * MINUTE_MS


def test_a_prediction_exactly_at_the_limit_is_fresh_and_one_millisecond_more_is_stale():
    assert not prediction_stale(NOW - STALE_MS, NOW)
    assert prediction_stale(NOW - STALE_MS - 1, NOW)


def test_a_prediction_from_the_future_is_not_stale():
    assert not prediction_stale(NOW + MINUTE_MS, NOW)


def test_check_refuses_a_stale_prediction_even_when_the_quote_is_fresh():
    reason = _check(_item(NOW - 3 * MINUTE_MS), _context(), _config(), _providers(), None)
    assert reason == ("stale_prediction", None, None)


def test_check_lets_a_fresh_prediction_pass_the_staleness_test():
    reason = _check(_item(NOW - MINUTE_MS), _context(), _config(), _providers(), None)
    assert reason == ("no_rate", None, None)


def test_an_external_strategy_is_not_judged_by_the_model_prediction_time():
    # 外部の戦略の時刻は合成の時刻なので、鮮度の検査の対象にしない
    item = _item(NOW - 3 * MINUTE_MS)
    item.external = True
    reason = _check(item, _context(), _config(), _providers(), None)
    assert reason == ("no_rate", None, None)
