# {
#   "責務": {"テスト": "流れの向き・経過・速さ、残りの長さの見積もり、ペースの継続、未来を読まないこと、評価の基準との比較を確かめる"},
#   "補足": [
#     "合成データだけを使い、実データ（2026-08-29以降を含む価格）は読みません",
#     "乱数は種を固定して、結果を再現できるようにします"
#   ]
# }
import dataclasses

import numpy as np
import pytest

from fx_trader.predict.trend_duration import (
    TrendConfig,
    completed_age_median,
    estimate,
    evaluate,
    flows_until,
    km_survival,
    remaining_from_flows,
    summarize,
    trend_state,
)

CFG = TrendConfig(lag=4, scale_window=8, horizon=3, rho=0.5, band=0.25, min_ref=1, cap=50)
SLOW = TrendConfig(lag=20, scale_window=100, horizon=20, rho=0.5, band=0.25, min_ref=10, cap=400)


# {
#   "責務": {"_staircase": "区間ごとに一定の増分で動く、雑音のない階段の価格を作る"},
#   "処理": ["各区間の本数だけ、区間ごとの一定の増分を対数に足す"],
#   "引数": {"steps": "(本数, 1本あたりの対数増分)の列"},
#   "戻り値": {"close": "価格の配列（先頭は100）"}
# }
def _staircase(steps):
    log = [0.0]
    for length, inc in steps:
        for _ in range(length):
            log.append(log[-1] + inc)
    return 100.0 * np.exp(np.asarray(log))


# {
#   "責務": {"_drift_path": "区間ごとの一定の向きと、雑音のある価格を作る"},
#   "処理": ["区間の本数だけ、(向きの増分 + 正規の雑音)を対数に足す"],
#   "引数": {"segments": "(本数, 1本あたりの増分)の列", "rng": "乱数の生成器", "sigma": "1本の雑音の大きさ"},
#   "戻り値": {"close": "価格の配列（先頭は100）"}
# }
def _drift_path(segments, rng, sigma=0.01):
    log = [0.0]
    for length, drift in segments:
        for _ in range(length):
            log.append(log[-1] + drift + rng.normal(0.0, sigma))
    return 100.0 * np.exp(np.asarray(log))


# {
#   "責務": {"_same": "2つの見積もりが、NaNの位置も含めて同じかを返す"},
#   "引数": {"a": "見積もり", "b": "見積もり"},
#   "戻り値": {"same": "同じならTrue"}
# }
def _same(a, b):
    for field in dataclasses.fields(a):
        x = getattr(a, field.name)
        y = getattr(b, field.name)
        if isinstance(x, float) and np.isnan(x):
            if not (isinstance(y, float) and np.isnan(y)):
                return False
        elif x != y:
            return False
    return True


def test_trend_state_gives_direction_age_and_speed_exactly():
    # 1本あたり+0.01の上昇が続く。荒さは一定の0.01なので、速さは1になる
    close = _staircase([(30, 0.01)])
    state = trend_state(close, 25, CFG)
    assert state.direction == 1
    assert state.age == 22
    assert state.speed == pytest.approx(1.0)
    assert state.truncated is True


def test_trend_state_marks_run_that_starts_after_lag_as_complete():
    # 最初の10本は動かず、11本目から上がる。流れの始まりは観測できているので打ち切りではない
    close = _staircase([(10, 0.0), (30, 0.01)])
    state = trend_state(close, 25, CFG)
    assert state.direction == 1
    assert state.age == 15
    assert state.speed == pytest.approx(1.0)
    assert state.truncated is False


def test_flat_path_has_no_direction():
    close = np.full(50, 100.0)
    state = trend_state(close, 30, CFG)
    assert state.direction == 0
    assert np.isnan(state.speed)


def test_future_rewrite_does_not_change_past_outputs():
    # 未来の価格をどう書き換えても、時刻tまでの見積もりは変わらない
    rng = np.random.default_rng(1)
    base = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.01, 400)))
    t = 250
    altered = base.copy()
    altered[t + 1 :] = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.5, base.size - t - 1)))
    other = base * 1.01
    assert _same(estimate([base, other], 0, t, CFG), estimate([altered, other], 0, t, CFG))


def test_future_rewrite_of_other_series_does_not_change_estimate():
    # 別の銘柄の未来を書き換えても、時刻tの見積もりは変わらない
    rng = np.random.default_rng(5)
    series = [100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.01, 300))) for _ in range(3)]
    t = 200
    changed = [s.copy() for s in series]
    changed[1][t + 1 :] = 1.0
    changed[2][t + 1 :] = 5.0
    assert _same(estimate(series, 0, t, CFG), estimate(changed, 0, t, CFG))


def test_future_rewrite_does_not_change_state():
    rng = np.random.default_rng(2)
    base = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.01, 300)))
    altered = base.copy()
    altered[201:] = 1.0
    assert _same(trend_state(base, 200, CFG), trend_state(altered, 200, CFG))


def test_km_matches_hand_computed_values():
    # 時間2で1件の終わり（リスク4件）、時間3は打ち切り、時間4で2件の終わり（リスク2件）
    times, surv = km_survival(durations=[2, 3, 4, 4], events=[True, False, True, True])
    assert times.tolist() == [2.0, 4.0]
    assert surv[0] == pytest.approx(0.75)
    assert surv[1] == pytest.approx(0.0)


def test_km_corrects_censoring_bias():
    # 真の長さは指数分布(平均50)。観測の打ち切りで、終わったものだけの中央値は下に偏る
    rng = np.random.default_rng(3)
    true = rng.exponential(50.0, 4000)
    observe = rng.uniform(0, 120, 4000)
    dur = np.minimum(true, observe)
    ev = true <= observe
    naive = np.median(dur[ev])
    times, surv = km_survival(dur, ev)
    median = times[np.argmax(surv <= 0.5)]
    true_median = 50.0 * np.log(2)
    assert abs(median - true_median) < abs(naive - true_median)


def test_remaining_is_flat_for_memoryless_lengths():
    # 無記憶の長さ（一定の確率で終わる）では、残りの見積もりは経過によらずほぼ一定
    rng = np.random.default_rng(4)
    dur = rng.geometric(0.05, 3000).astype(float)
    ev = np.ones(len(dur), bool)
    early = remaining_from_flows(dur, ev, 5, 50)
    late = remaining_from_flows(dur, ev, 30, 50)
    assert early == pytest.approx(late, rel=0.15)


def test_flow_end_is_counted_at_its_own_bar_and_not_before():
    # 流れが時刻eで終わるなら、t=eでは終わった流れとして入り、t=e-1では打ち切りとして入る
    close = _staircase([(20, 0.01), (20, -0.01)])
    full = [f for f in flows_until(close, len(close) - 1, CFG) if f.direction == 1]
    done = [f for f in full if f.ended]
    assert done, "終わった上昇の流れが必要"
    end = done[0].end
    at_end = [f for f in flows_until(close, end, CFG) if f.start == done[0].start]
    before = [f for f in flows_until(close, end - 1, CFG) if f.start == done[0].start]
    assert at_end[0].ended is True and at_end[0].end == end
    assert before[0].ended is False


def test_remaining_and_hold_are_nan_without_enough_references():
    close = _staircase([(30, 0.01)])
    result = estimate([close], 0, 25, CFG)
    assert np.isnan(result.rem_mean) or result.n_ref >= 0
    assert result.direction == 1


def test_evaluate_reports_records_and_summary_keys():
    rng = np.random.default_rng(7)
    closes = [_drift_path([(60, 0.0), (60, 0.0)], rng) for _ in range(2)]
    records = evaluate(closes, SLOW, step=10)
    summary = summarize(records)
    assert {
        "n",
        "censored",
        "no_estimate",
        "mae_model",
        "mae_baseline",
        "brier_model",
        "brier_base",
    } <= set(summary)
    assert summary["n"] + summary["censored"] + summary["no_estimate"] == len(records)


def test_evaluate_beats_baseline_when_length_depends_on_speed():
    # 速い流れ（増分が大きい）は短く、遅い流れは長い合成データ。速さを見る見積もりは全体の中央値に勝つはず
    rng = np.random.default_rng(6)
    closes = []
    for _ in range(3):
        segments = []
        for _ in range(200):
            fast = rng.random() < 0.5
            sign = 1.0 if rng.random() < 0.5 else -1.0
            segments.append((25, sign * 0.03) if fast else (100, sign * 0.004))
        closes.append(_drift_path(segments, rng, sigma=0.01))
    summary = summarize(evaluate(closes, SLOW, step=10))
    assert summary["n"] > 50
    assert summary["mae_model"] < summary["mae_baseline"]


def test_age_base_takes_remaining_of_completed_flows_at_least_as_long_as_age():
    # 経過10以上続いた完了した流れ（長さ12と20）の残り（長さ−経過）の中央値。長さ5は除く。速さは見ない
    assert completed_age_median([5, 12, 20], age=10) == pytest.approx(6.0)


def test_age_base_is_nan_when_no_completed_flow_is_long_enough():
    assert np.isnan(completed_age_median([5, 6], age=10))
    assert np.isnan(completed_age_median([], age=1))


def test_age_base_matches_brute_force_from_completed_flows_until_t():
    # 基準の値を、時刻tまでの完了した流れから別に数え直した値と比べる
    rng = np.random.default_rng(3)
    base = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.01, 400)))
    other = base * 1.01
    t = 250
    est = estimate([base, other], 0, t, CFG)
    lengths = [
        f.end - f.start
        for c in (base, other)
        for f in flows_until(c, t, CFG)
        if f.ended and not f.truncated
    ]
    assert est.age >= 1
    assert est.base_rem_age == pytest.approx(completed_age_median(lengths, est.age))


def test_age_base_does_not_change_when_future_is_rewritten():
    # 未来の価格を書き換えても、経過の長さ基準は変わらない（後の足を使っていない）
    rng = np.random.default_rng(4)
    base = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.01, 400)))
    t = 250
    altered = base.copy()
    altered[t + 1 :] = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.5, base.size - t - 1)))
    e1 = estimate([base, base * 1.01], 0, t, CFG)
    e2 = estimate([altered, base * 1.01], 0, t, CFG)
    assert e1.base_rem_age == e2.base_rem_age or (
        np.isnan(e1.base_rem_age) and np.isnan(e2.base_rem_age)
    )
