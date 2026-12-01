# {
#   "責務": {"test_adaptive": "適応的な重み付け(縮め、内側の検証、見送り、持ち越し費用)を確かめる"},
#   "補足": ["data/とネットワークは使いません。乱数の種を固定します"]
# }
from dataclasses import replace
from datetime import UTC, datetime

import numpy as np
import pytest

from fx_trader.predict.adaptive import (
    STATE_BELOW_BAR,
    STATE_NO_DATA,
    STATE_NO_SIGNAL,
    STATE_TRADE,
    AdaptiveSettings,
    Panel,
    abstain_summary,
    adaptive_blend,
    effective_count,
    margin_carry_bp,
    run_adaptive,
    shrink_levels,
    state_text,
)

STEP_MS = 30 * 60_000
HORIZON_MS = 240 * 60_000
START = 1_609_459_200_000  # 2021-01-01 00:00 UTC
# 行が少ない合成データ用の設定
FAST = AdaptiveSettings(
    hl_days=(20.0, 60.0), z=(0.0, 1.0), n0=(30.0, 100.0), warmup_days=30, min_weight=5.0
)


# {
#   "責務": {"make_panel": "手法ごとの費用後の損益の平均を指定して、合成の1銘柄の行を作る"},
#   "引数": {
#     "means": "手法×行の平均(bp)の配列、または手法ごとの平均の一覧", "rows": "行数",
#     "seed": "乱数の種", "symbol": "銘柄", "sd": "標準偏差(bp)", "scenes": "場面の数"
#   },
#   "戻り値": {"panel": "全部の行に合図がある行"}
# }
def make_panel(means, rows=8000, seed=0, symbol="A", sd=10.0, scenes=1):
    rng = np.random.default_rng(seed)
    means = np.asarray(means, dtype=float)
    if means.ndim == 1:
        means = np.repeat(means[:, None], rows, axis=1)
    net = means + rng.standard_normal(means.shape) * sd
    ts = START + np.arange(rows, dtype=np.int64) * STEP_MS
    return Panel(
        symbol=symbol, ts_ms=ts, avail_ms=ts + HORIZON_MS,
        scene=(np.arange(rows) % scenes).astype(int),
        active=np.ones(means.shape, dtype=bool), net=net,
        ret_bp=rng.standard_normal(rows) * sd,
    )  # fmt: skip


# {
#   "責務": {"test_shrink_levels": "縮めは、件数が少ないほど上の段へ、無ければ0へ近づく"}
# }
def test_shrink_levels_fall_back_to_the_upper_level():
    m1, m2, m3 = shrink_levels(1000.0, 2.0, 0.0, 0.0, 0.0, 0.0, n0=100.0)
    assert m1 == pytest.approx(2.0 * 1000 / 1100)
    assert m2 == pytest.approx(m1) and m3 == pytest.approx(m2)
    assert shrink_levels(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, n0=100.0) == (0.0, 0.0, 0.0)
    # 件数が多い組は、自分の平均に近い
    _, _, big = shrink_levels(1000.0, 1.0, 1000.0, 1.0, 100000.0, 5.0, n0=100.0)
    assert big == pytest.approx(5.0, abs=0.05)
    # 件数が少ない組は、上の段に近い
    _, upper, small = shrink_levels(1000.0, 1.0, 1000.0, 1.0, 2.0, 50.0, n0=100.0)
    assert abs(small - upper) < 1.5


# {
#   "責務": {"test_effective_count": "相関の高い銘柄は、独立と数えない"}
# }
def test_effective_count_discounts_correlated_symbols():
    weights = np.array([100.0, 100.0])
    assert effective_count(weights, np.eye(2)) == pytest.approx(200.0)
    full = np.array([[1.0, 1.0], [1.0, 1.0]])
    assert effective_count(weights, full) == pytest.approx(100.0)
    half = np.array([[1.0, 0.5], [0.5, 1.0]])
    assert 100.0 < effective_count(weights, half) < 200.0
    assert effective_count(np.zeros(2), full) == 0.0


# {
#   "責務": {"test_margin_carry": "日本時間6時をまたぐ建玉にだけ、またいだ回数×1日の費用を足す"}
# }
def test_margin_carry_counts_jst_six_oclock_crossings():
    def ms(day, hour_jst):
        return (
            int(datetime(2021, 1, day, tzinfo=UTC).timestamp() * 1000) + (hour_jst - 9) * 3_600_000
        )

    entry = np.array([ms(5, 10), ms(5, 3), ms(5, 5), ms(5, 6)])
    exit_ = np.array([ms(5, 22), ms(5, 7), ms(6, 17), ms(5, 12)])
    cost = margin_carry_bp(entry, exit_, rate=0.0004, hour_jst=6)
    # 6時をまたがない、1回、2回(翌日と翌々日)、ちょうど6時に建てた建玉は同日の6時をまたがない
    assert cost.tolist() == pytest.approx([0.0, 4.0, 8.0, 0.0])
    assert margin_carry_bp(entry, exit_, rate=0.0, hour_jst=6).tolist() == [0.0] * 4


# {
#   "責務": {"test_no_false_positive": "信号のない乱数では、ほとんど建てない"}
# }
def test_random_noise_is_mostly_abstained():
    panel = make_panel([0.0, 0.0, 0.0], rows=20000, seed=3, scenes=4)
    result = run_adaptive([panel], FAST)
    summary = abstain_summary(result)
    assert summary["candidates"] > 5000
    assert summary["share"] > 0.9
    assert (result.state[0] == STATE_TRADE).sum() < 0.1 * summary["candidates"]


# {
#   "責務": {"test_no_data_and_reasons": "確定した成績がないうちは、理由つきで見送る"}
# }
def test_abstain_reasons_are_reported():
    panel = make_panel([0.0, 0.0], rows=3000, seed=5)
    result = run_adaptive([panel], replace(FAST, warmup_days=0))
    state = result.state[0]
    assert state[0] == STATE_NO_DATA
    assert set(np.unique(state)) <= {
        STATE_NO_SIGNAL,
        STATE_TRADE,
        STATE_NO_DATA,
        STATE_BELOW_BAR,
        4,
    }
    assert "データ" in state_text(STATE_NO_DATA) and "基準" in state_text(STATE_BELOW_BAR)
    inactive = replace(panel, active=np.zeros_like(panel.active))
    none = run_adaptive([inactive], FAST)
    assert set(np.unique(none.state[0])) == {STATE_NO_SIGNAL}
    assert abstain_summary(none)["candidates"] == 0


# {
#   "責務": {"test_detects_edge": "一貫して強い手法がある時は、それを選んで建てる"}
# }
def test_a_consistent_edge_is_traded():
    panel = make_panel([-1.0, 5.0], rows=12000, seed=11)
    result = run_adaptive([panel], FAST)
    traded = result.state[0] == STATE_TRADE
    assert traded.sum() > 3000
    assert (result.choice[0][traded] == 1).mean() > 0.95


# {
#   "責務": {"test_switch": "強い手法が入れ替わる系列で、半減期を選ぶ側が固定より速く追随する"}
# }
def test_selected_half_life_follows_a_regime_switch_faster_than_a_fixed_one():
    rows, half = 40000, 20000
    means = np.zeros((2, rows))
    means[0, :half], means[1, :half] = 4.0, -4.0
    means[0, half:], means[1, half:] = -4.0, 4.0
    panel = make_panel(means, rows=rows, seed=21, sd=8.0)
    fixed = replace(FAST, hl_days=(240.0,), z=(0.0,), n0=(100.0,))
    adaptive = replace(FAST, hl_days=(10.0, 240.0), z=(0.0,), n0=(100.0,))

    def late_net(settings):
        result = run_adaptive([panel], settings)
        choice = result.choice[0]
        window = np.arange(half, half + 8000)
        taken = window[choice[window] >= 0]
        return panel.net[choice[taken], taken].sum()

    assert late_net(adaptive) > late_net(fixed) + 500.0


# {
#   "責務": {"test_no_future": "後の価格や結果を変えても、前の行の判断は変わらない"}
# }
def test_decisions_do_not_depend_on_later_rows():
    rows, cut = 12000, 7000
    panel = make_panel([1.0, 2.0, -1.0], rows=rows, seed=31, scenes=3)
    other = replace(panel)
    net = panel.net.copy()
    net[:, cut:] = -net[:, cut:] * 3 + 50.0
    active = panel.active.copy()
    active[:, cut:] = ~active[:, cut:]
    ret = panel.ret_bp.copy()
    ret[cut:] += 99.0
    other = replace(panel, net=net, active=active, ret_bp=ret)
    a = run_adaptive([panel], FAST)
    b = run_adaptive([other], FAST)
    assert np.array_equal(a.choice[0][:cut], b.choice[0][:cut])
    assert np.array_equal(a.state[0][:cut], b.state[0][:cut])
    assert np.array_equal(a.combo[0][:cut], b.combo[0][:cut])


# {
#   "責務": {"test_pooling": "銘柄をまたぐ合算で、1銘柄だけでは件数の足りない場面の手法を使える"}
# }
def test_pooling_across_symbols_helps_a_sparse_symbol():
    rows = 16000
    rich = make_panel([5.0, -1.0], rows=rows, seed=41, symbol="BTC", scenes=2)
    sparse = make_panel([5.0, -1.0], rows=rows, seed=42, symbol="ETH", scenes=2)
    # ETHは前半に合図がない(件数がない)
    mask = np.arange(rows) >= rows // 2
    sparse = replace(sparse, active=sparse.active & mask[None, :])
    pooled = run_adaptive([rich, sparse], FAST)
    alone = run_adaptive([sparse], FAST)
    late = np.arange(rows // 2, rows // 2 + 1500)
    assert (pooled.state[1][late] == STATE_TRADE).sum() >= (
        alone.state[0][late] == STATE_TRADE
    ).sum()


# {
#   "責務": {"test_candidates_counted": "選ぶ候補の数が試行数として分かる"}
# }
def test_settings_count_candidates():
    assert FAST.trial_count() == 8
    assert len(FAST.combos()) == 8
    assert AdaptiveSettings().trial_count() == 27


# {
#   "責務": {"test_adaptive_blend": "重みは費用後の平均の下限で決め、的中率だけ高い手法は軽い"}
# }
def test_adaptive_blend_weights_by_lower_bound_not_hit_rate():
    rng = np.random.default_rng(7)
    rows = 6000
    ts = START + np.arange(rows, dtype=np.int64) * STEP_MS
    outcome = rng.standard_normal(rows) * 10
    good = outcome * 0.4 + rng.standard_normal(rows) * 2  # 向きが合う
    # 的中率は高いが、当たった時の幅が小さく外れた時の損が大きい手法(平均は費用後に負)
    flip = np.where(np.abs(outcome) < 11.5, np.sign(outcome), -np.sign(outcome))
    forecasts = np.column_stack([good, flip])
    cost = np.full(rows, 1.0)
    blended = adaptive_blend(
        ts_ms=ts, forecasts=forecasts, cost=cost, outcome=outcome,
        known_ms=ts + HORIZON_MS, scene=np.zeros(rows, dtype=int),
        half_life_days=60.0, shrink_count=100.0, z=1.0,
    )  # fmt: skip
    late = blended.weights[-1000:]
    assert late[:, 0].mean() > 0.9 and late[:, 1].mean() < 0.1
    assert np.allclose(late.sum(axis=1)[late.sum(axis=1) > 0], 1.0)


# {
#   "責務": {"test_adaptive_blend_rejects_overflowing_spans": "長すぎる期間は断る"}
# }
def test_adaptive_blend_rejects_overflowing_spans():
    rows = 4
    ts = START + np.arange(rows, dtype=np.int64) * 2_000 * 86_400_000
    kwargs = dict(
        ts_ms=ts, forecasts=np.ones((rows, 1)), cost=np.zeros(rows), outcome=np.ones(rows),
        known_ms=ts + 1, scene=np.zeros(rows, dtype=int),
    )  # fmt: skip
    with pytest.raises(ValueError, match="長すぎ"):
        adaptive_blend(half_life_days=1.0, **kwargs)
    with pytest.raises(ValueError, match="半減期"):
        adaptive_blend(half_life_days=0.5, **kwargs)
    assert adaptive_blend(half_life_days=60.0, **kwargs).weights.shape == (rows, 1)
