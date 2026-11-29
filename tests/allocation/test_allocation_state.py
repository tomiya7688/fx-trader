import pytest
from alloc_data import D0, at, cfg, pair, trades

from fx_trader.allocation.state import (
    AllocationState,
    load_reviews,
    restore,
    review_if_due,
    save_review,
)
from fx_trader.allocation.status import describe
from fx_trader.storage import Store

NOW = at(D0 + 30, 0)
LAST = D0 + 29
WEEK = 5 * 86_400_000
SYMBOLS = ["BTC", "ETH", "USD_JPY"]


def history():
    return (
        trades("BTC", 100, 20, LAST) + trades("ETH", -50, 20, LAST) + trades("USD_JPY", 20, 3, LAST)
    )


def test_first_review_ranks_by_performance_and_saves(tmp_path):
    with Store(tmp_path / "a.sqlite3") as store:
        state = restore(load_reviews(store))
        assert state.latest is None
        made = review_if_due(store, state, NOW, SYMBOLS, history(), [], cfg())
        assert made is not None
        by_name = {e.symbol: e for e in made.entries}
        assert by_name["BTC"].rank == 1
        assert by_name["ETH"].status == "excluded"
        assert by_name["USD_JPY"].status == "probation"
        assert state.latest == made


def test_not_due_returns_none_and_saves_nothing(tmp_path):
    with Store(tmp_path / "a.sqlite3") as store:
        state = AllocationState()
        review_if_due(store, state, NOW, SYMBOLS, history(), [], cfg())
        assert review_if_due(store, state, NOW + 3_600_000, SYMBOLS, history(), [], cfg()) is None
        assert len(load_reviews(store)) == 1
        again = review_if_due(store, state, NOW + WEEK, SYMBOLS, history(), [], cfg())
        assert again is not None
        assert len(load_reviews(store)) == 2


def test_restart_restores_the_latest_state(tmp_path):
    path = tmp_path / "a.sqlite3"
    config = cfg(smoothing=0.5)
    with Store(path) as store:
        state = AllocationState()
        review_if_due(store, state, NOW, SYMBOLS, history(), [], config)
        second = review_if_due(store, state, NOW + WEEK, SYMBOLS, history(), [], config)
    with Store(path) as store:
        restored = restore(load_reviews(store))
    assert restored.latest == second
    assert len(restored.reviews) == 2
    assert restored.shares() == state.shares()
    # 復元した状態で続けると、前の割合から平滑化が続く
    with Store(path) as store:
        nxt = review_if_due(store, restored, NOW + 2 * WEEK, SYMBOLS, history(), [], config)
    assert nxt is not None
    assert nxt.entries[0].share != 0


def test_unreadable_rows_are_skipped(tmp_path):
    with Store(tmp_path / "a.sqlite3") as store:
        state = AllocationState()
        made = review_if_due(store, state, NOW, SYMBOLS, history(), [], cfg())
        store.append_ledger([("allocation_review", "bad", {"ts_ms": "x"})])
        store.append_ledger([("allocation_review", "bad2", {})])
        assert restore(load_reviews(store)).latest == made


def test_save_review_round_trip(tmp_path):
    with Store(tmp_path / "a.sqlite3") as store:
        state = AllocationState()
        made = review_if_due(store, state, NOW, SYMBOLS, history(), [], cfg())
        assert made is not None
        save_review(store, made)
        assert load_reviews(store) == [made, made]


def test_universe_includes_new_symbols_from_the_caller(tmp_path):
    with Store(tmp_path / "a.sqlite3") as store:
        state = AllocationState()
        made = review_if_due(store, state, NOW, [*SYMBOLS, "7203"], history(), [], cfg())
        assert made is not None
        entry = {e.symbol: e for e in made.entries}["7203"]
        assert entry.status == "probation"
        assert entry.kind == "other"
        assert entry.share == pytest.approx(0.02)


def test_prediction_results_after_the_review_are_not_used(tmp_path):
    with Store(tmp_path / "a.sqlite3") as store:
        late = [pair("BTC", D0 + 31, False, seq=n) for n in range(40)]
        state = AllocationState()
        made = review_if_due(store, state, NOW, SYMBOLS, history(), late, cfg())
        assert made is not None
        base_state = AllocationState()
        base = review_if_due(store, base_state, NOW, SYMBOLS, history(), [], cfg())
        assert made.entries == base.entries


def test_describe_lists_rank_share_and_status():
    with_state = AllocationState()
    assert describe(with_state, cfg()) == [
        "見直しの記録がありません。allocation --review で作ります"
    ]
    from alloc_data import cfg as make

    config = make()
    from fx_trader.allocation.review import decide_review
    from fx_trader.allocation.scoring import Score

    scores = [Score("BTC", 20, 20.0, 0.5, 0.0, 0.5), Score("ETH", 20, 20.0, -0.2, 0.0, -0.2)]
    with_state.reviews.append(decide_review(NOW, scores, None, config))
    lines = describe(with_state, config)
    assert "見直し" in lines[0]
    assert any("BTC" in line and "1" in line and "%" in line for line in lines)
    assert any("ETH" in line and "除外" in line for line in lines)
