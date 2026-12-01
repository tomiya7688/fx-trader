import numpy as np
import pytest

from fx_trader.models import MINUTE_MS
from fx_trader.predict.blend import (
    NEVER_KNOWN_MS,
    SCENE_COUNT,
    BlendSettings,
    equal_blend,
    expert_net,
    learned_blend,
    performance_blend,
    scene_codes,
    trailing_mean,
)

DAY_MS = 86_400_000
HOUR_MS = 3_600_000
# 2026-03-04(水)の日本時間7時
T0 = 1_772_575_200_000
STEP_MS = 15 * MINUTE_MS
HORIZON_MS = 60 * MINUTE_MS
# 時間の重みの差が出ないように、半減期を十分に長くする
FLAT = BlendSettings(half_life_days=1e9)


# {
#   "責務": {"make_case": "2つの予想役と結果を持つ、15分ごとの行を作る"},
#   "処理": [
#     "予想役0は結果の向きに当たり、予想役1は逆に外れる値にする",
#     "結果は60分後に確定する"
#   ],
#   "引数": {"rows": "行の数", "seed": "乱数の種", "scene": "全行の場面の番号"},
#   "戻り値": {"case": "ts_ms、forecasts、cost、outcome、known_ms、sceneの対応"}
# }
def make_case(rows=400, seed=0, scene=0):
    rng = np.random.default_rng(seed)
    ts = T0 + np.arange(rows, dtype=np.int64) * STEP_MS
    outcome = rng.normal(0.0, 1.0, rows)
    good = outcome + rng.normal(0.0, 0.3, rows)
    bad = -outcome + rng.normal(0.0, 0.3, rows)
    return {
        "ts_ms": ts,
        "forecasts": np.column_stack([good, bad]),
        "cost": np.full(rows, 0.1),
        "outcome": outcome,
        "known_ms": ts + HORIZON_MS,
        "scene": np.full(rows, scene, dtype=np.int8),
    }


# {
#   "責務": {"_floored_score": "blendの成績の式(下限と上限つき)を、テスト側で手計算する"},
#   "引数": {"values": "損益の並び"},
#   "戻り値": {"score": "成績"}
# }
def _floored_score(values):
    spread = max(values.std(), 0.25 * np.sqrt((values * values).mean()))
    return min(values.mean() / spread, 1.0)


def test_equal_blend_averages_available_experts():
    forecasts = np.array([[1.0, 3.0], [np.nan, 2.0], [np.nan, np.nan]])
    blended = equal_blend(forecasts)
    assert blended.ev[:2].tolist() == [2.0, 2.0]
    assert np.isnan(blended.ev[2])
    assert blended.weights.tolist() == [[0.5, 0.5], [0.0, 1.0], [0.0, 0.0]]


def test_expert_net_subtracts_cost_in_the_experts_direction():
    forecasts = np.array([[2.0, -2.0, 0.0, np.nan, 1.0]]).T
    outcome = np.array([1.0, 1.0, 1.0, 1.0, np.nan])
    net = expert_net(forecasts, np.full(5, 0.25), outcome)
    assert net[:, 0].tolist()[:2] == [0.75, -1.25]
    # 向きがない、予想がない、結果がない行は成績に入らない
    assert np.isnan(net[2:, 0]).all()


@pytest.mark.parametrize(
    ("jst_hour", "band"),
    [(3, 0), (8, 0), (9, 1), (15, 1), (16, 2), (21, 2), (22, 3), (0, 3), (2, 3)],
)
def test_scene_session_bands(jst_hour, band):
    ts = np.array([T0 + (jst_hour - 7) * HOUR_MS])
    code = scene_codes(ts, np.array([False]), np.array([False]))
    assert code[0] == band * 4


def test_scene_codes_combine_the_three_axes_without_collision():
    ts = np.full(4, T0 + 3 * HOUR_MS)
    high = np.array([False, False, True, True])
    strong = np.array([False, True, False, True])
    codes = scene_codes(ts, high, strong)
    assert len(set(codes.tolist())) == 4
    assert codes.max() < SCENE_COUNT
    assert codes.tolist() == [4, 5, 6, 7]


def test_trailing_mean_uses_only_the_past_and_the_window():
    ts = np.arange(10, dtype=np.int64) * 1000
    values = np.arange(10, dtype=np.float64)
    mean = trailing_mean(ts, values, 3000)
    # 時刻tでは、(t-3000, t]の値の平均
    assert mean[0] == 0.0
    assert mean[1] == 0.5
    assert mean[5] == pytest.approx((3 + 4 + 5) / 3)
    changed = values.copy()
    changed[7:] = 1000.0
    assert trailing_mean(ts, changed, 3000)[:7].tolist() == mean[:7].tolist()


def test_weights_are_proportional_to_positive_scores():
    case = make_case()
    blended = performance_blend(**case, settings=FLAT)
    last = blended.weights[-1]
    net = expert_net(case["forecasts"], case["cost"], case["outcome"])
    # 最後の行で確定している結果だけを使った、平均÷ばらつき
    known = case["known_ms"] <= case["ts_ms"][-1]
    scores = [
        net[known, k][np.isfinite(net[known, k])].mean()
        / net[known, k][np.isfinite(net[known, k])].std()
        for k in range(2)
    ]
    assert scores[0] > 0 > scores[1]
    # 外れる予想役の重みは0、当たる予想役が全部を持つ
    assert last.tolist() == [1.0, 0.0]


# {
#   "責務": {"positive_case": "どちらも当たるが、当たり方が違う2つの予想役の行を作る"},
#   "処理": ["予想役0は小さな雑音、予想役1は大きな雑音を結果に足す"],
#   "引数": {"rows": "行の数", "seed": "乱数の種"},
#   "戻り値": {"case": "ts_ms、forecasts、cost、outcome、known_ms、sceneの対応"}
# }
def positive_case(rows=600, seed=3):
    rng = np.random.default_rng(seed)
    ts = T0 + np.arange(rows, dtype=np.int64) * STEP_MS
    outcome = rng.normal(0.0, 1.0, rows)
    strong = outcome + rng.normal(0.0, 0.2, rows)
    weak = outcome + rng.normal(0.0, 2.0, rows)
    return {
        "ts_ms": ts,
        "forecasts": np.column_stack([strong, weak]),
        "cost": np.zeros(rows),
        "outcome": outcome,
        "known_ms": ts + HORIZON_MS,
        "scene": np.zeros(rows, dtype=np.int8),
    }


def test_two_positive_experts_split_by_score():
    case = positive_case()
    ts, outcome = case["ts_ms"], case["outcome"]
    blended = performance_blend(**case, settings=FLAT)
    net = expert_net(case["forecasts"], case["cost"], outcome)
    known = case["known_ms"] <= ts[-1]
    # 成績は 平均÷ばらつき。ばらつきは二乗平均の平方根の25%を下限にし、成績は1を上限にする
    scores = np.array([_floored_score(net[known, k]) for k in range(2)])
    assert (scores > 0).all()
    assert blended.weights[-1] == pytest.approx(scores / scores.sum())


def test_weights_do_not_use_outcomes_before_they_are_known():
    case = positive_case(rows=300, seed=5)
    base = performance_blend(**case, settings=FLAT)
    cut = 150
    later = case["known_ms"] > case["ts_ms"][cut]
    changed = dict(case)
    changed["outcome"] = np.where(later, -case["outcome"] * 5, case["outcome"])
    again = performance_blend(**changed, settings=FLAT)
    # 切り目より後に確定する結果を変えても、切り目までの行の重みと期待値は同じ
    assert again.weights[: cut + 1].tolist() == base.weights[: cut + 1].tolist()
    assert np.array_equal(again.ev[: cut + 1], base.ev[: cut + 1], equal_nan=True)
    # 後ろの行は変わる(テストが何も確かめていないことを防ぐ)
    assert not np.array_equal(again.weights, base.weights)


def test_a_result_known_exactly_at_the_decision_time_is_used():
    case = positive_case(rows=120, seed=1)
    # 結果が次の行の時刻ちょうどに確定する
    case["known_ms"] = case["ts_ms"] + STEP_MS
    blended = performance_blend(**case, settings=FLAT)
    changed = dict(case)
    changed["outcome"] = case["outcome"].copy()
    changed["outcome"][60] = 100.0
    again = performance_blend(**changed, settings=FLAT)
    # 行60の結果は行61の時刻に確定するので、行60の重みは同じで、行61から変わる
    assert again.weights[60].tolist() == blended.weights[60].tolist()
    assert again.weights[61].tolist() != blended.weights[61].tolist()


def test_no_trade_before_any_result_is_known():
    case = make_case(rows=100)
    blended = performance_blend(**case, settings=FLAT)
    # 60分後に確定するので、最初の4行(15分間隔)では成績がない
    assert np.isnan(blended.ev[:4]).all()
    assert (blended.weights[:4] == 0).all()


def test_no_trade_when_no_expert_has_a_positive_score():
    case = make_case()
    # 全部の予想役が外れる向きにする
    case["forecasts"] = -case["outcome"][:, None] * np.ones((1, 2))
    blended = performance_blend(**case, settings=FLAT)
    assert np.isnan(blended.ev).all()
    assert (blended.weights == 0).all()


def test_expert_without_a_record_gets_no_weight():
    case = make_case()
    # 予想役1は、最初の200行は予想がない
    case["forecasts"] = np.column_stack([case["forecasts"][:, 0], case["forecasts"][:, 0]])
    case["forecasts"][:200, 1] = np.nan
    blended = performance_blend(**case, settings=FLAT)
    assert (blended.weights[:200, 1] == 0).all()
    assert (blended.weights[:200, 0] > 0).any()


def test_unknown_outcomes_never_count():
    case = make_case(rows=200)
    case["known_ms"] = np.full(200, NEVER_KNOWN_MS, dtype=np.int64)
    blended = performance_blend(**case, settings=FLAT)
    assert np.isnan(blended.ev).all()


def test_small_scene_is_pulled_toward_the_all_scene_score():
    rng = np.random.default_rng(8)
    rows = 500
    ts = T0 + np.arange(rows, dtype=np.int64) * STEP_MS
    scene = np.zeros(rows, dtype=np.int8)
    # 場面1は少ない件数で、全場面と逆の成績にする
    scene[-139::3] = 1
    outcome = rng.normal(0.0, 1.0, rows)
    good = np.where(scene == 1, -outcome, outcome) + rng.normal(0.0, 0.3, rows)
    other = outcome + rng.normal(0.0, 0.5, rows)
    case = {
        "ts_ms": ts,
        "forecasts": np.column_stack([good, other]),
        "cost": np.zeros(rows),
        "outcome": outcome,
        "known_ms": ts + HORIZON_MS,
        "scene": scene,
    }
    blended = performance_blend(**case, settings=FLAT)
    net = expert_net(case["forecasts"], case["cost"], outcome)
    last = rows - 1
    known = case["known_ms"] <= ts[last]
    in_scene = known & (scene == 1)
    count = int(in_scene.sum())
    # 場面の件数が最小(30)以上で、全場面へ縮める件数(100)より少ない
    assert 30 <= count < 100
    scores = []
    for k in range(2):
        every = net[known, k][np.isfinite(net[known, k])]
        score_all = _floored_score(every)
        values = net[in_scene, k]
        score_scene = _floored_score(values) if count >= 30 else 0.0
        share = count / (count + 100) if count >= 30 else 0.0
        scores.append(max(share * score_scene + (1 - share) * score_all, 0.0))
    # 行lastは場面1で、場面の成績は件数が少ないので全場面に近い
    assert scene[last] == 1
    assert blended.weights[last] == pytest.approx(np.array(scores) / sum(scores))


def test_recent_results_weigh_more_with_a_short_half_life():
    rng = np.random.default_rng(2)
    rows = 600
    ts = T0 + np.arange(rows, dtype=np.int64) * STEP_MS
    outcome = rng.normal(0.0, 1.0, rows)
    # 予想役0は前半だけ当たり、予想役1は後半だけ当たる。ほかは雑音
    noise = rng.normal(0.0, 1.0, (2, rows))
    first = np.where(np.arange(rows) < 300, outcome, noise[0])
    second = np.where(np.arange(rows) >= 300, outcome, noise[1])
    case = {
        "ts_ms": ts,
        "forecasts": np.column_stack([first, second]),
        "cost": np.zeros(rows),
        "outcome": outcome,
        "known_ms": ts + HORIZON_MS,
        "scene": np.zeros(rows, dtype=np.int8),
    }
    slow = performance_blend(**case, settings=FLAT).weights[-1]
    fast = performance_blend(**case, settings=BlendSettings(half_life_days=0.2)).weights[-1]
    assert fast[1] > slow[1]
    assert fast[1] > fast[0]


def test_learned_blend_uses_only_known_outcomes():
    case = make_case(rows=400, seed=11)
    case.pop("cost")
    case["atr"] = np.full(400, 1.0)
    settings = BlendSettings(min_fit_rows=50, refit_days=1)
    base = learned_blend(**case, settings=settings)
    cut = 250
    later = case["known_ms"] > case["ts_ms"][cut]
    changed = dict(case)
    changed["outcome"] = np.where(later, -case["outcome"] * 9, case["outcome"])
    again = learned_blend(**changed, settings=settings)
    assert np.array_equal(again[: cut + 1], base[: cut + 1], equal_nan=True)
    assert not np.array_equal(again, base, equal_nan=True)


def test_learned_blend_waits_for_enough_rows_and_then_follows_the_good_expert():
    case = make_case(rows=500, seed=4)
    case.pop("cost")
    case["atr"] = np.full(500, 1.0)
    settings = BlendSettings(min_fit_rows=100, refit_days=1)
    ev = learned_blend(**case, settings=settings)
    # 最初の期間は、確定した結果が足りないので出さない
    assert np.isnan(ev[:20]).all()
    late = np.isfinite(ev)
    assert late.sum() > 100
    # 後ろの行では、当たる予想役に従い、結果の向きと相関する
    corr = np.corrcoef(ev[late], case["outcome"][late])[0, 1]
    assert corr > 0.5


def test_learned_blend_without_atr_gives_no_output():
    case = make_case(rows=300)
    case.pop("cost")
    case["atr"] = np.full(300, np.nan)
    ev = learned_blend(**case, settings=BlendSettings(min_fit_rows=50, refit_days=1))
    assert np.isnan(ev).all()
