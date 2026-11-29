from alloc_data import cfg

from fx_trader.allocation.review import decide_review
from fx_trader.allocation.scoring import Score
from fx_trader.allocation.state import AllocationState, load_reviews, restore, review_if_due
from fx_trader.allocation.status import describe
from fx_trader.predict.eligibility import BUDGET, exclusion_text
from fx_trader.storage import Store


def scores():
    return [
        Score(name, 20, 5.0, 0.2, 0.2, trust)
        for name, trust in (("A", 0.4), ("B", 0.3), ("C", 0.2))
    ]


def test_review_excludes_ineligible_symbols_with_the_reason():
    config = cfg()
    made = decide_review(1_000, scores(), None, config, {"B": exclusion_text(BUDGET)})
    by_name = {entry.symbol: entry for entry in made.entries}
    assert by_name["B"].status == "excluded" and by_name["B"].share == 0.0
    assert by_name["B"].rank is None and by_name["B"].reason == "除外(理由: 予算)"
    assert by_name["A"].status == "ranked" and by_name["A"].reason == ""
    plain = decide_review(1_000, scores(), None, config)
    assert {e.symbol: e.status for e in plain.entries}["B"] == "ranked"


def test_review_reevaluates_eligibility_every_cycle(tmp_path):
    config = cfg()
    calls = []
    answers = [{"B": exclusion_text(BUDGET)}, {}]

    def ineligible_of():
        calls.append(1)
        return answers[len(calls) - 1]

    with Store(tmp_path / "ledger.sqlite3") as store:
        state = restore([])
        first = review_if_due(
            store, state, 1_000_000_000, ["A", "B"], [], [], config, ineligible_of
        )
        # 周期がたつまでは呼ばない
        assert (
            review_if_due(
                store, state, 1_000_000_000 + 1000, ["A", "B"], [], [], config, ineligible_of
            )
            is None
        )
        later = 1_000_000_000 + (config.review_days + 1) * 86_400_000
        second = review_if_due(store, state, later, ["A", "B"], [], [], config, ineligible_of)
    assert len(calls) == 2
    assert {e.symbol: e.status for e in first.entries}["B"] == "excluded"
    # 価格が下がって適格に戻れば、除外ではなくなる(成績がなければ仮組み入れ)
    assert {e.symbol: e.status for e in second.entries}["B"] != "excluded"
    # 保存した除外の理由は、読み直しても残る
    with Store(tmp_path / "ledger.sqlite3") as store:
        loaded = load_reviews(store)
    assert any(e.reason == "除外(理由: 予算)" for e in loaded[0].entries)
    assert "除外" in "\n".join(describe(AllocationState([first], 0), config))
    assert any("理由: 予算" in line for line in describe(AllocationState([first], 0), config))
