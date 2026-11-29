import pytest
from alloc_data import D0, at, cfg

from fx_trader.allocation.review import decide_review
from fx_trader.allocation.scoring import Score
from fx_trader.allocation.state import AllocationState
from fx_trader.allocation.wiring import allocate_by_state
from fx_trader.trading.risk import AllocationCandidate, RiskConfig, allocate

RISK = RiskConfig()
PURE = {"symbol_share": 1.0, "default_kind_cap": 1.0, "smoothing": 1.0}


def state_of(*pairs):
    scores = [Score(s, 20, 20.0, t, 0.0, t) for s, t in pairs]
    state = AllocationState()
    state.reviews.append(decide_review(at(D0 + 30, 0), scores, None, cfg(**PURE)))
    return state


def test_allocate_without_shares_is_unchanged():
    candidates = [AllocationCandidate("A", "g", 0.3), AllocationCandidate("B", "h", 0.1)]
    plain = allocate(candidates, RISK, 90_000.0)
    assert [(a.symbol, round(a.margin)) for a in plain] == [("A", 40_000), ("B", 30_000)]
    assert allocate(candidates, RISK, 90_000.0, shares=None) == plain


def test_allocate_with_shares_uses_share_of_usable_and_caps():
    candidates = [AllocationCandidate("A", "g", 0.3), AllocationCandidate("B", "h", 0.1)]
    got = allocate(candidates, RISK, 100_000.0, shares={"A": 0.5, "B": 0.1})
    # Aは割合50%だが、基準予算の40%の上限で切る。Bは10%
    assert [(a.symbol, a.rank, round(a.margin)) for a in got] == [
        ("A", 1, 40_000),
        ("B", 2, 10_000),
    ]
    missing = allocate(candidates, RISK, 100_000.0, shares={"A": 0.2})
    assert missing[1].margin == 0.0


def test_allocate_by_state_follows_the_review_rank():
    state = state_of(("BTC", 0.5), ("ETH", 0.2), ("USD_JPY", 0.1))
    got = allocate_by_state(
        state,
        cfg(**PURE),
        RISK,
        ["USD_JPY", "ETH", "BTC"],
        100_000.0,
        group_of=lambda name: "crypto" if name in ("BTC", "ETH") else name,
    )
    assert [a.symbol for a in got] == ["BTC", "ETH", "USD_JPY"]
    margins = [a.margin for a in got]
    # 1位は基準予算の40%で切る。同じグループ(暗号資産)は60%まで
    assert margins[0] == pytest.approx(40_000)
    assert margins[0] + margins[1] <= 60_000 + 1e-6
    assert margins[2] == pytest.approx(100_000 / 6)


def test_symbol_without_review_gets_initial_share():
    state = state_of(("BTC", 0.5))
    got = allocate_by_state(state, cfg(**PURE), RISK, ["BTC", "NEW"], 100_000.0)
    assert {a.symbol: round(a.margin) for a in got}["NEW"] == round(
        cfg(**PURE).initial_share * 100_000
    )


def test_no_review_yet_uses_initial_share_for_all():
    got = allocate_by_state(AllocationState(), cfg(**PURE), RISK, ["A", "B"], 100_000.0)
    assert [round(a.margin) for a in got] == [2_000, 2_000]
