import pytest
from alloc_data import D0, at, cfg

from fx_trader.allocation.review import decide_review, is_due
from fx_trader.allocation.scoring import Score

T0 = at(D0 + 30, 0)
WEEK = 5 * 86_400_000
# 上限と平滑化を使わない設定。順位の重みだけの割合になる
PURE = {"symbol_share": 1.0, "default_kind_cap": 1.0, "smoothing": 1.0}


def sc(symbol, trust, count=20):
    return Score(symbol, count, float(count), trust, 0.0, trust)


def shares(review):
    return {e.symbol: e.share for e in review.entries}


def review(scores, previous=None, config=None, ts=T0):
    return decide_review(ts, scores, previous, config or cfg())


def test_higher_trust_gets_larger_share_in_rank_order():
    result = review([sc("USD_JPY", 0.1), sc("BTC", 0.5), sc("ETH", 0.3)], config=cfg(**PURE))
    ranked = sorted(result.entries, key=lambda e: e.rank)
    assert [e.symbol for e in ranked] == ["BTC", "ETH", "USD_JPY"]
    assert [e.share for e in ranked] == pytest.approx([3 / 6, 2 / 6, 1 / 6])
    assert [e.rank for e in ranked] == [1, 2, 3]


def test_symbol_cap_cuts_and_leaves_the_rest_unused():
    config = cfg(**(PURE | {"symbol_share": 0.4}))
    result = review([sc("USD_JPY", 0.5), sc("EUR_JPY", 0.1)], config=config)
    # 重みは2/3と1/3。1位は40%で切り、切った分は2位へ回さない
    assert shares(result) == pytest.approx({"USD_JPY": 0.4, "EUR_JPY": 1 / 3})
    assert sum(shares(result).values()) < 1.0


def test_kind_cap_scales_a_kind_down_keeping_order():
    config = cfg(**(PURE | {"kind_caps": {"fx": 0.3}}))
    scores = [sc("USD_JPY", 0.5), sc("EUR_JPY", 0.4), sc("GBP_JPY", 0.3), sc("BTC", 0.1)]
    got = shares(review(scores, config=config))
    assert got["USD_JPY"] + got["EUR_JPY"] + got["GBP_JPY"] == pytest.approx(0.3)
    assert got["USD_JPY"] > got["EUR_JPY"] > got["GBP_JPY"]
    assert got["BTC"] == pytest.approx(0.1)


def test_unlisted_symbol_uses_default_kind_and_its_cap():
    config = cfg(**(PURE | {"default_kind": "stock", "kind_caps": {"stock": 0.3}}))
    got = shares(review([sc("7203", 0.5), sc("9984", 0.4)], config=config))
    assert got["7203"] + got["9984"] == pytest.approx(0.3)
    assert got["7203"] == pytest.approx(0.2)


def test_rank_change_changes_shares_over_reviews():
    config = cfg(**(PURE | {"smoothing": 0.5}))
    first = review([sc("BTC", 0.6), sc("ETH", 0.2)], config=config)
    swapped = [sc("BTC", 0.1), sc("ETH", 0.7)]
    second = review(swapped, first, config, T0 + WEEK)
    assert shares(first)["BTC"] > shares(first)["ETH"]
    assert shares(second)["ETH"] > shares(first)["ETH"]
    assert shares(second)["BTC"] < shares(first)["BTC"]
    third = review(swapped, second, config, T0 + 2 * WEEK)
    assert shares(third)["ETH"] > shares(third)["BTC"]
    assert {e.symbol: e.rank for e in third.entries} == {"ETH": 1, "BTC": 2}


def test_smoothing_limits_the_move_per_review():
    start = review([sc("BTC", 0.6), sc("ETH", 0.2)], config=cfg(**PURE))
    flipped = [sc("BTC", 0.1), sc("ETH", 0.7)]
    goal = shares(review(flipped, None, cfg(**PURE)))
    moved = shares(review(flipped, start, cfg(**(PURE | {"smoothing": 0.5})), T0 + WEEK))
    for symbol in ("BTC", "ETH"):
        before = shares(start)[symbol]
        assert moved[symbol] == pytest.approx(before + 0.5 * (goal[symbol] - before))
    # 順位が入れ替わっても、1回では中間までしか動かない
    assert moved["BTC"] == pytest.approx(0.5) and moved["ETH"] == pytest.approx(0.5)


def test_instrument_with_few_trades_is_on_probation_with_small_fixed_share():
    config = cfg(**(PURE | {"min_count": 10, "probation_share": 0.02, "probation_total": 0.1}))
    result = review([sc("BTC", 0.5, 20), sc("ETH", 0.9, 3)], config=config)
    entries = {e.symbol: e for e in result.entries}
    assert entries["ETH"].status == "probation"
    assert entries["ETH"].share == pytest.approx(0.02)
    assert entries["BTC"].status == "ranked"
    assert entries["BTC"].share == pytest.approx(0.98)


def test_probation_total_is_limited():
    config = cfg(**(PURE | {"probation_share": 0.04, "probation_total": 0.1}))
    result = review(
        [sc(s, 0.0, 0) for s in ("USD_JPY", "EUR_JPY", "GBP_JPY", "BTC")], config=config
    )
    assert sum(shares(result).values()) == pytest.approx(0.1)
    assert {e.status for e in result.entries} == {"probation"}


def test_new_instrument_starts_at_initial_share_then_moves_by_smoothing():
    first = review([sc("BTC", 0.5, 20)], config=cfg(**PURE))
    config = cfg(**(PURE | {"smoothing": 0.5, "initial_share": 0.02}))
    later = review([sc("BTC", 0.5, 20), sc("ETH", 0.5, 20)], first, config, T0 + WEEK)
    # 目標はBTCが2/3、ETHが1/3。ETHは前の割合を0.02として半分動き、BTCは1.0から半分動く
    # 合計が1を超えた分は、比例して下げる
    eth, btc = 0.02 + 0.5 * (1 / 3 - 0.02), 1.0 + 0.5 * (2 / 3 - 1.0)
    assert shares(later)["ETH"] == pytest.approx(eth / (eth + btc))
    assert shares(later)["BTC"] == pytest.approx(btc / (eth + btc))
    assert sum(shares(later).values()) <= 1.0 + 1e-9


def test_negative_trust_is_excluded_immediately():
    first = review([sc("BTC", 0.5), sc("ETH", 0.4)], config=cfg(**PURE))
    config = cfg(**(PURE | {"smoothing": 0.5}))
    later = review([sc("BTC", 0.5), sc("ETH", -0.2)], first, config, T0 + WEEK)
    entries = {e.symbol: e for e in later.entries}
    assert entries["ETH"].status == "excluded"
    assert entries["ETH"].share == 0.0
    assert entries["ETH"].rank is None
    assert entries["BTC"].share > 0


def test_everything_negative_leaves_the_budget_unused():
    result = review([sc("BTC", -0.1), sc("ETH", -0.3)], config=cfg(**PURE))
    assert sum(shares(result).values()) == 0.0


def test_zero_trust_with_enough_trades_is_not_excluded():
    result = review([sc("BTC", 0.0), sc("ETH", 0.2)], config=cfg(**PURE))
    assert {e.symbol: e.status for e in result.entries} == {"BTC": "ranked", "ETH": "ranked"}


def test_ties_break_by_symbol_name():
    result = review([sc("ETH", 0.3), sc("BTC", 0.3)], config=cfg(**PURE))
    assert {e.symbol: e.rank for e in result.entries} == {"BTC": 1, "ETH": 2}


def test_shares_never_exceed_the_total():
    scores = [sc(s, 0.1 * n) for n, s in enumerate(("USD_JPY", "EUR_JPY", "GBP_JPY", "BTC", "ETH"))]
    result = review(scores)
    assert sum(shares(result).values()) <= 1.0 + 1e-9


def test_review_cadence():
    config = cfg(review_days=5)
    first = review([sc("BTC", 0.5)])
    assert is_due(None, T0, config) is True
    assert is_due(first, T0 + 4 * 86_400_000, config) is False
    assert is_due(first, T0 + WEEK, config) is True
    # 同じ取引日の中は、時刻が進んでも見直さない
    assert is_due(first, T0 + 3_600_000, config) is False


def test_symbol_that_left_the_universe_is_dropped():
    first = review([sc("BTC", 0.5), sc("ETH", 0.4)], config=cfg(**PURE))
    later = review([sc("BTC", 0.5)], first, cfg(**(PURE | {"smoothing": 0.5})), T0 + WEEK)
    assert [e.symbol for e in later.entries] == ["BTC"]
