from datetime import UTC, datetime

from modes_data import cfg

from fx_trader.ledger.records import Order
from fx_trader.market_hours import is_open
from fx_trader.models import to_ms
from fx_trader.modes.emergency import consecutive_failures, order_failures_exceeded, price_gap

SECOND = 1000


def jst(year, month, day, hour, minute, second=0):
    # 日本時間の時刻をUTCのミリ秒にする
    return to_ms(datetime(year, month, day, hour, minute, second, tzinfo=UTC)) - 9 * 3_600_000


def always_open(ts_ms):
    return True


def test_price_gap_starts_at_exactly_sixty_seconds_during_trading_hours():
    now = jst(2026, 12, 1, 10, 0)
    config = cfg()
    assert price_gap(config, "gmo_fx", now - 59_999, now, always_open) is False
    assert price_gap(config, "gmo_fx", now - 60_000, now, always_open) is True
    assert price_gap(config, "gmo_fx", now - 600_000, now, always_open) is True


def test_price_gap_respects_the_configured_seconds():
    now = jst(2026, 12, 1, 10, 0)
    config = cfg(price_gap_s=120)
    assert price_gap(config, "gmo_fx", now - 119_000, now, always_open) is False
    assert price_gap(config, "gmo_fx", now - 120_000, now, always_open) is True


def test_no_alarm_during_bitflyer_maintenance_or_while_the_market_is_closed():
    # bitFlyerは毎日日本時間4時から4時10分がメンテナンス
    last = jst(2026, 12, 1, 3, 59)
    inside = jst(2026, 12, 1, 4, 5)
    assert price_gap(cfg(), "bitflyer", last, inside, always_open) is False
    # メンテナンスが終わった直後は、価格が戻るまで待つ
    after = jst(2026, 12, 1, 4, 10, 30)
    assert price_gap(cfg(), "bitflyer", last, after, always_open) is False
    # 終わって60秒たっても価格が届かなければ緊急停止にする
    later = jst(2026, 12, 1, 4, 11, 1)
    assert price_gap(cfg(), "bitflyer", last, later, always_open) is True


def test_no_alarm_during_the_gmo_saturday_maintenance_and_the_fx_weekend():
    # GMOコインは日本時間の土曜9時から11時がメンテナンス(2026-12-05は土曜)
    last = jst(2026, 12, 5, 8, 59)
    assert price_gap(cfg(), "gmo_crypto", last, jst(2026, 12, 5, 10, 0), always_open) is False

    # FXの週末は市場が閉じている(日本時間の土曜5時から月曜7時)
    def fx_open(ts_ms):
        return is_open("gmo_fx", ts_ms, ())

    weekend = jst(2026, 12, 5, 12, 0)
    assert price_gap(cfg(), "gmo_fx", jst(2026, 12, 5, 4, 0), weekend, fx_open) is False
    monday = jst(2026, 12, 7, 7, 0, 30)
    assert price_gap(cfg(), "gmo_fx", jst(2026, 12, 5, 4, 0), monday, fx_open) is False
    assert price_gap(cfg(), "gmo_fx", jst(2026, 12, 5, 4, 0), jst(2026, 12, 7, 7, 2), fx_open)


def order(order_id, state, ts, account="real"):
    return Order(
        order_id, account, "USD_JPY", "fx", "buy", 1000.0, 1.0, "entry", state, ts, None, None
    )


def test_consecutive_failures_count_trailing_rejected_orders_of_the_real_account():
    orders = [
        order("a", "filled", 1),
        order("b", "rejected", 2),
        order("c", "rejected", 3),
        order("d", "rejected", 4),
    ]
    assert consecutive_failures(orders) == 3
    assert order_failures_exceeded(cfg(), orders) is True
    assert order_failures_exceeded(cfg(order_failure_limit=4), orders) is False


def test_a_success_in_between_resets_the_streak_and_virtual_orders_are_ignored():
    orders = [
        order("a", "rejected", 1),
        order("b", "rejected", 2),
        order("c", "filled", 3),
        order("d", "rejected", 4),
        order("e", "rejected", 5, account="virtual"),
    ]
    assert consecutive_failures(orders) == 1
    assert order_failures_exceeded(cfg(), orders) is False


def test_only_the_latest_state_of_an_order_counts():
    orders = [
        order("a", "unsent", 1),
        order("a", "rejected", 2),
        order("b", "sending", 3),
        order("b", "rejected", 4),
        order("c", "unsent", 5),
        order("c", "sending", 6),
        order("c", "rejected", 7),
    ]
    assert consecutive_failures(orders) == 3
    assert consecutive_failures([]) == 0
