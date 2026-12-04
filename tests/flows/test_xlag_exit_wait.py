import importlib.util
from pathlib import Path

import numpy as np
import pytest

from fx_trader.costs import load_cost_model
from fx_trader.flows import xlag

NAN = np.nan


def book(buy, sell):
    buy, sell = np.asarray(buy, float), np.asarray(sell, float)
    mid = (buy + sell) / 2
    return xlag.Book(buy, sell, mid, xlag.next_valid(buy), xlag.next_valid(sell))


def random_book(seed, n=600):
    rng = np.random.default_rng(seed)
    mid = 100 * np.exp(np.cumsum(rng.normal(0, 1e-4, n)))
    buy = np.where(rng.random(n) < 0.3, NAN, mid * 1.0001)
    sell = np.where(rng.random(n) < 0.3, NAN, mid * 0.9999)
    # 長い欠けを入れて、返しの上限を超える場面を作ります
    sell[200:240] = NAN
    buy[400:440] = NAN
    index = np.sort(rng.choice(n - 50, 40, replace=False)).astype(np.int64)
    side = rng.choice([-1.0, 1.0], 40)
    return book(buy, sell), index, side


@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
def test_limited_exit_wait_matches_original_run(seed):
    follow, index, side = random_book(seed)
    old_entry, old_pnl = xlag.sided_trades(
        index, side, *follow.next_buy, *follow.next_sell, 20, 2, 5
    )
    got = xlag.trades_exit_wait(index, side, follow, follow, 20, 2, 5, exit_wait=5)
    np.testing.assert_array_equal(got.entry, old_entry)
    np.testing.assert_allclose(got.pnl, old_pnl)
    assert got.unresolved == 0


def test_unlimited_wait_keeps_late_exit_and_blocks_next_signal():
    buy = np.full(40, 101.0)
    sell = np.full(40, 100.0)
    sell[10:20] = NAN
    sell[20:] = 90.0
    follow = book(buy, sell)
    index = np.array([2, 15, 25], dtype=np.int64)
    side = np.ones(3)
    old = xlag.trades_exit_wait(index, side, follow, follow, 8, 1, 3, exit_wait=3)
    new = xlag.trades_exit_wait(index, side, follow, follow, 8, 1, 3)
    # 元の形は、下がった後の返しになる1本目を捨てます
    assert 3 not in old.entry and old.dropped >= 1
    assert new.entry.tolist() == [3, 26]
    assert new.exit.tolist() == [20, 34]
    assert new.pnl[0] == pytest.approx((90.0 / 101.0 - 1) * 1e4)
    assert new.late == 1 and new.dropped == 0


def test_never_found_exit_is_counted_not_hidden():
    buy = np.full(30, 101.0)
    sell = np.full(30, 100.0)
    sell[8:] = NAN
    got = xlag.trades_exit_wait(
        np.array([2, 20], dtype=np.int64), np.ones(2), book(buy, sell), book(buy, sell), 8, 1, 3
    )
    assert got.entry.size == 0
    assert got.unresolved == 1


def test_exit_book_can_differ_from_entry_book():
    buy = np.full(30, 101.0)
    thin = np.full(30, NAN)
    full = np.full(30, 100.0)
    got = xlag.trades_exit_wait(
        np.array([2], dtype=np.int64), np.ones(1), book(buy, thin), book(buy, full), 8, 1, 3
    )
    assert got.exit.tolist() == [11]


def load_script():
    path = Path(__file__).parents[2] / "scripts/research/flow_xlag_forward_run.py"
    spec = importlib.util.spec_from_file_location("forward", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_costs_take_fee_from_canonical_table():
    forward = load_script()
    model = load_cost_model()
    got = xlag.ExitTrades(
        entry=np.array([10]),
        exit=np.array([70]),
        pnl=np.array([20.0]),
        way=np.ones(1),
        late=0,
        dropped=0,
        unresolved=0,
    )
    addendum = {"cost": {"venue": "gmo_leverage", "quantile": "median"}}
    net, with_slip = forward._net(model, got, "SOL_JPY", 1_760_000_000, 100000, addendum)
    fee = 2 * model.fee_oneway_bp["SOL"]
    assert net[0] <= 20.0 - fee + 1e-9
    assert with_slip[0] < net[0]


def test_judge_does_not_pass_with_unresolved_position():
    forward = load_script()
    rows = [
        {
            "day": str(k),
            "group": "g",
            "delay": 2,
            "mean_bp": 5.0 + (k % 3),
            "unresolved": int(k == 0),
            "legacy_mean_bp": 1.0,
            "top_mean_bp": 1.0,
            "slip_mean_bp": 1.0,
        }
        for k in range(10)
    ]
    judge = {"group": "g", "delay_s": 2, "stop_days": 5, "pass_days": 8, "min_t": 1.5}
    status = forward._status(rows, judge)
    assert status["days"] == 10 and status["unresolved"] == 1
    assert status["pass"] is False and status["stop"] is False
    rows[0]["unresolved"] = 0
    assert forward._status(rows, judge)["pass"] is True
