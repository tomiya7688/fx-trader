"""リスク予算の配分器(Issue #67)の上限・最小数量・日の止め・先読みを確かめます。"""

import numpy as np
import pytest

from fx_trader.allocation import budget as bg

HOUR = 3_600_000
GRID = np.array([1000.0, 10000.0, 100000.0])


# {
#   "責務": {"make": "検査用の取引の列を作る。費用は格子の建玉ごとの列"},
#   "引数": {
#     "n": "件数", "edge": "縮めた費用の前の値幅bp", "cost": "格子ごとの費用bp",
#     "gross": "実現の費用の前bp", "gap": "取引の間隔(ms)", "hold": "保有(ms)", "price": "価格",
#     "unit": "最小の数量", "adverse": "不利な動き(割合)", "conc": "見込みの同時件数"
#   },
#   "戻り値": ["配分器の入力"]
# }
def make(
    n,
    edge=20.0,
    cost=(2.0, 3.0, 5.0),
    gross=20.0,
    gap=HOUR,
    hold=HOUR // 2,
    price=100.0,
    unit=1.0,
    adverse=0.05,
    conc=1.0,
):
    ts = np.arange(n, dtype=np.int64) * gap
    return bg.Trades(
        ts=ts,
        exit=ts + hold,
        edge_gross_bp=np.full(n, edge),
        cost_bp=np.tile(np.array(cost), (n, 1)),
        gross_bp=np.full(n, gross),
        adverse=np.full(n, adverse),
        expected_concurrency=np.full(n, conc),
        price=np.full(n, price),
        min_unit=np.full(n, unit),
    )


LIMITS = bg.Limits(capital_jpy=100_000, leverage=2.0, day_budget_jpy=5000, grid_jpy=GRID)


# {
#   "責務": {"test_floor_quantity_floors_and_skips":
#     "数量は刻みへ切り下げ、最小に届かないか価格がなければ0"},
#   "引数": {},
#   "戻り値": []
# }
def test_floor_quantity_floors_and_skips():
    assert bg.floor_quantity(999.0, price=100.0, min_unit=1.0) == pytest.approx(900.0)
    assert bg.floor_quantity(99.0, price=100.0, min_unit=1.0) == 0.0
    assert bg.floor_quantity(15_000.0, price=10_000_000.0, min_unit=0.001) == pytest.approx(
        10_000.0
    )
    assert bg.floor_quantity(1000.0, price=float("nan"), min_unit=1.0) == 0.0


# {
#   "責務": {"test_capacity_takes_best_total_not_best_edge":
#     "容量の最適点は、建玉×費用後の値幅が最大の格子で、正がなければ配らない"},
#   "引数": {},
#   "戻り値": []
# }
def test_capacity_takes_best_total_not_best_edge():
    # 値幅12bp: 1000円は10bp(1円)、1万円は9bp(9円)、10万円は7bp(70円)。合計が最大の10万円
    n, value = bg.capacity_notional(GRID, 12.0, np.array([2.0, 3.0, 5.0]))
    assert n == 100_000 and value == pytest.approx(70.0)
    n, value = bg.capacity_notional(GRID, 4.0, np.array([2.0, 3.0, 5.0]))
    assert n == 10_000 and value == pytest.approx(1.0)
    assert bg.capacity_notional(GRID, 2.0, np.array([2.0, 3.0, 5.0])) == (0.0, 0.0)


# {
#   "責務": {"test_never_exceeds_margin_or_stress_budget":
#     "どの時点でも、証拠金の上限と日の予算のストレス損失を超えない"},
#   "引数": {},
#   "戻り値": []
# }
def test_never_exceeds_margin_or_stress_budget():
    # 保有を長くして、全件を同時に開く
    t = make(50, gap=1000, hold=10 * HOUR)
    r = bg.run(t, LIMITS)
    for i in range(50):
        live = (t.ts <= t.ts[i]) & (t.exit > t.ts[i])
        assert r.notional[live].sum() <= 200_000 + 1e-6
        assert (r.notional[live] * t.adverse[live]).sum() <= 5000 + 1e-6
    assert r.notional.sum() > 0
    assert r.reasons["日の予算"] > 0


# {
#   "責務": {"test_expected_concurrency_splits_budget":
#     "見込みの同時件数が多いほど、1件の建玉を小さくする"},
#   "引数": {},
#   "戻り値": []
# }
def test_expected_concurrency_splits_budget():
    alone = bg.run(make(1, conc=1.0, adverse=0.5), LIMITS)
    split = bg.run(make(1, conc=4.0, adverse=0.5), LIMITS)
    assert alone.notional[0] == pytest.approx(10_000)
    assert split.notional[0] == pytest.approx(2_500)


# {
#   "責務": {"test_no_allocation_when_edge_not_above_cost":
#     "縮めた値幅が費用以下の流れには配らない"},
#   "引数": {},
#   "戻り値": []
# }
def test_no_allocation_when_edge_not_above_cost():
    r = bg.run(make(5, edge=2.0), LIMITS)
    assert r.notional.sum() == 0 and r.reasons["値幅が費用以下"] == 5


# {
#   "責務": {"test_day_stop_blocks_new_entries_after_loss":
#     "日の損失が予算に達したら、その取引日は新しく建てない"},
#   "引数": {},
#   "戻り値": []
# }
def test_day_stop_blocks_new_entries_after_loss():
    # 各取引は10万円で-600bp(-6000円超)。1件目の決済の後は、同じ取引日は建てない
    t = make(6, gross=-600.0, adverse=0.01, gap=HOUR, hold=HOUR // 2)
    r = bg.run(t, LIMITS)
    assert r.notional[0] > 0
    assert r.notional[1:].sum() == 0
    assert r.reasons["日の止め"] == 5
    # 翌日は再び建てる
    far = make(3, gross=-600.0, adverse=0.01, gap=48 * HOUR, hold=HOUR // 2)
    assert (bg.run(far, LIMITS).notional > 0).all()


# {
#   "責務": {"test_below_minimum_quantity_is_skipped_not_rounded_up":
#     "最小の数量に届かなければ、切り上げずに見送る"},
#   "引数": {},
#   "戻り値": []
# }
def test_below_minimum_quantity_is_skipped_not_rounded_up():
    r = bg.run(make(3, price=10_000_000.0, unit=0.1), LIMITS)
    assert r.notional.sum() == 0 and r.reasons["最小の数量"] == 3


# {
#   "責務": {"test_future_rows_do_not_change_past_decisions":
#     "未来の入力と未決済の結果を変えても、過去の判断は同じ"},
#   "引数": {},
#   "戻り値": []
# }
def test_future_rows_do_not_change_past_decisions():
    rng = np.random.default_rng(5)
    t = make(200, gap=HOUR // 4, hold=HOUR, adverse=0.2)
    t.gross_bp = rng.normal(0, 400, 200)
    base = bg.run(t, LIMITS)
    for cut in (50, 120):
        other = make(200, gap=HOUR // 4, hold=HOUR, adverse=0.2)
        other.gross_bp = t.gross_bp.copy()
        # cut より後の判断の入力と、cut の時点で未決済の取引の結果を書き換える
        open_or_future = other.exit > other.ts[cut]
        other.gross_bp[open_or_future] = -5000.0
        other.edge_gross_bp[cut + 1 :] = 500.0
        again = bg.run(other, LIMITS)
        assert again.notional[: cut + 1] == pytest.approx(base.notional[: cut + 1])


# {
#   "責務": {"test_pnl_uses_realized_gross_and_cost_at_notional":
#     "損益は、実現の値幅からその建玉の費用を引いた値"},
#   "引数": {},
#   "戻り値": []
# }
def test_pnl_uses_realized_gross_and_cost_at_notional():
    r = bg.run(make(1, adverse=0.05), LIMITS)
    # 予算 5000/0.05 = 10万円。費用は10万円の5bp
    assert r.notional[0] == pytest.approx(100_000)
    assert r.pnl[0] == pytest.approx(100_000 * (20.0 - 5.0) / 1e4)


# {
#   "責務": {"test_fixed_baseline_respects_minimum_quantity":
#     "固定の建て方は、指定した時だけ最小の数量を守る"},
#   "引数": {},
#   "戻り値": []
# }
def test_fixed_baseline_respects_minimum_quantity():
    t = make(3, price=100.0, unit=100.0)
    kept = bg.fixed(t, 4167.0, LIMITS, min_quantity=False)
    floored = bg.fixed(t, 4167.0, LIMITS, min_quantity=True)
    assert (kept.notional == 4167.0).all()
    assert floored.notional.sum() == 0


# {
#   "責務": {"test_reprice_keeps_sizes_and_changes_cost":
#     "建玉を変えずに、別の費用で損益を出し直す"},
#   "引数": {},
#   "戻り値": []
# }
def test_reprice_keeps_sizes_and_changes_cost():
    t = make(2)
    r = bg.run(t, LIMITS)
    dear = bg.reprice(t, r.notional, GRID, t.cost_bp + 10.0)
    assert dear == pytest.approx(r.pnl - r.notional * 10.0 / 1e4)


# {
#   "責務": {"test_past_adverse_uses_only_earlier_rows":
#     "不利な動きは前の行だけから出し、行が足りない間はNaN"},
#   "引数": {},
#   "戻り値": []
# }
def test_past_adverse_uses_only_earlier_rows():
    x = np.array([-0.01] * 10 + [-0.5] + [0.0] * 3)
    got = bg.past_adverse(x, quantile=0.99, min_rows=5, floor=0.001)
    assert np.isnan(got[:5]).all()
    assert got[5:11] == pytest.approx(0.01)
    assert got[11] > 0.1


# {
#   "責務": {"test_verdict_is_undecided_when_it_barely_trades":
#     "ほとんど取引しない版は合格にしない。3条件がそろえば合格"},
#   "引数": {},
#   "戻り値": []
# }
def test_verdict_is_undecided_when_it_barely_trades():
    rules = {
        "min_trades_second_half": 100,
        "min_turnover_share": 0.01,
        "max_half_probability": 0.01,
        "worst_day_floor_jpy": -5000,
    }
    good = {"年の円": 100.0, "最悪日の円": -100.0, "半分を割る確率": 0.0}
    assert bg.verdict(good, 10.0, trades=50, turnover=1.0, rules=rules) == "判定不能"
    assert bg.verdict(good, 10.0, trades=500, turnover=0.001, rules=rules) == "判定不能"
    assert bg.verdict(good, 10.0, trades=500, turnover=1.0, rules=rules) == "合格"
    assert bg.verdict(good, 200.0, trades=500, turnover=1.0, rules=rules) == "不合格"
    worst = good | {"最悪日の円": -6000.0}
    assert bg.verdict(worst, 10.0, trades=500, turnover=1.0, rules=rules) == "不合格"
    ruin = good | {"半分を割る確率": 0.02}
    assert bg.verdict(ruin, 10.0, trades=500, turnover=1.0, rules=rules) == "不合格"


def test_floor_quantity_returns_zero_for_non_finite_unit_or_notional():
    assert bg.floor_quantity(1000.0, 100.0, float("inf")) == 0.0
    assert bg.floor_quantity(float("inf"), 100.0, 1.0) == 0.0


def test_open_notional_counts_new_trade_and_releases_exits_at_entry():
    t = make(3, gap=HOUR, hold=HOUR)  # 前の取引は、次の建てる時刻にちょうど決済する
    held = make(3, gap=HOUR, hold=3 * HOUR)
    sizes = np.array([100.0, 200.0, 400.0])
    assert bg.open_notional(t, sizes).tolist() == [100.0, 200.0, 400.0]
    assert bg.open_notional(held, sizes).tolist() == [100.0, 300.0, 700.0]


def test_open_notional_handles_exits_out_of_entry_order():
    t = make(3, gap=HOUR, hold=HOUR)
    # 1件目が最後まで残り、2件目が3件目の建てる時刻より前に決済する
    t.exit = np.array([t.ts[0] + 10 * HOUR, t.ts[1] + HOUR // 2, t.ts[2] + HOUR])
    assert bg.open_notional(t, np.array([100.0, 200.0, 400.0])).tolist() == [100.0, 300.0, 500.0]


def test_past_adverse_with_zero_min_rows_leaves_first_row_nan_and_does_not_fail():
    # 前の行が1つもない行は NaN のままにする(空の分位を求めて落ちない)
    out = bg.past_adverse(np.array([0.1, -0.2, 0.3]), 0.99, 0, 0.0)
    assert np.isnan(out[0])
    assert np.isfinite(out[1:]).all()


# {
#   "責務": {"test_missing_or_zero_adverse_is_skipped_and_budget_still_binds":
#     "不利な動きが非有限(NaN)か0の取引は建てず、有限の取引は日の予算÷不利な動きを超えない"},
#   "処理": ["NaNと0を含む3件を配分し、NaNと0の件は0、有限の件は予算の上限以下を確かめる"],
#   "引数": {},
#   "戻り値": []
# }
def test_missing_or_zero_adverse_is_skipped_and_budget_still_binds():
    t = make(3)
    t.adverse[:] = [np.nan, 0.2, 0.0]
    result = bg.run(t, LIMITS)
    assert result.notional[0] == 0.0
    assert result.notional[2] == 0.0
    assert 0.0 < result.notional[1] <= LIMITS.day_budget_jpy / 0.2
    assert result.reasons["日の予算"] == 2
