from dataclasses import replace

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from test_orchestrate import (
    D0,
    DAY_MS,
    FAR_MS,
    HOUR_MS,
    NO_TRADE_MS,
    ROW_KEYS,
    made_features,
    make_candidate,
    make_config,
    perturbed,
    signal_arrays,
    two_versions,
    walk_series,
)

from fx_trader.models import MINUTE_MS
from fx_trader.predict import portfolio
from fx_trader.predict.config import OrchestrationConfig
from fx_trader.predict.features import build_features
from fx_trader.predict.meta import (
    META_COLUMNS,
    gate,
    meta_features,
    meta_outcomes,
    meta_probability,
)
from fx_trader.predict.orchestrate import ExpertPanel, as_candidate, build_panel, combine
from fx_trader.predict.registry import _check_signals

WEEK_MS = 7 * DAY_MS
# 作り直しの時刻は、1970年1月1日(木)から7日ごと。D0は火曜なので、2日後が最初の境目
FIRST_REFIT_MS = D0 + 2 * DAY_MS


# {
#   "責務": {"meta_data": "1番目の特徴で結果がだいたい決まる、二段目の模型の入力を作る"},
#   "処理": [
#     "1時間ごとの行にして、結果は行の後の乱数の時刻に確定させる",
#     "一部の行は、取引の結果がないことにする"
#   ],
#   "引数": {"days": "日数", "seed": "乱数の種"},
#   "戻り値": {"data": "x、outcome、settle_ms、ts_msの対応"}
# }
def meta_data(days=40, seed=41):
    rng = np.random.default_rng(seed)
    rows = days * 24
    ts = D0 + np.arange(rows, dtype=np.int64) * HOUR_MS
    x = rng.normal(0.0, 1.0, (rows, len(META_COLUMNS)))
    outcome = (x[:, 0] + rng.normal(0.0, 1.0, rows) > 0).astype(np.float64)
    # 確定は最大100時間後。作り直しの時刻より前の行にも、まだ確定していない結果がある
    settle = ts + rng.integers(1, 100, rows) * HOUR_MS
    missing = rng.random(rows) < 0.1
    outcome[missing] = np.nan
    settle[missing] = NO_TRADE_MS
    return {"x": x, "outcome": outcome, "settle_ms": settle, "ts_ms": ts}


def meta_config(**changes):
    return OrchestrationConfig(**({"meta_min_rows": 50} | changes))


def probability(data, config):
    return meta_probability(data["x"], data["outcome"], data["settle_ms"], data["ts_ms"], config)


# {
#   "責務": {"combined_rows": "指定の向きを持つ、合算の結果の形の値を作る"},
#   "処理": ["1時間ごとの行にして、期待値は向きと同じ符号にする"],
#   "引数": {"direction": "行ごとの向き"},
#   "戻り値": {"combined": "combineと同じ項目の合算の結果"}
# }
def combined_rows(direction):
    direction = np.asarray(direction, dtype=np.int8)
    ts = D0 + np.arange(len(direction), dtype=np.int64) * HOUR_MS
    arrays = signal_arrays(ts, direction * 0.02)
    weights = np.full((len(ts), 2), 0.5)
    return arrays | {"weights": weights, "holdout_ms": FAR_MS}


def test_meta_settled_only():
    data = meta_data()
    config = meta_config()
    full = probability(data, config)
    rng = np.random.default_rng(8)
    ts, settle = data["ts_ms"], data["settle_ms"]
    for refit_ms in (FIRST_REFIT_MS + WEEK_MS * number for number in (1, 2, 3)):
        assert refit_ms % WEEK_MS == 0
        later = settle > refit_ms
        # 時刻で切ると使ってしまう行と、次の作り直しの前に確定する行の、両方がある
        assert ((ts <= refit_ms) & later & np.isfinite(data["outcome"])).any()
        assert (later & (settle < refit_ms + WEEK_MS - DAY_MS)).any()
        # 作り直しの時刻より後に確定する結果を全部変える。結果がない行にも入れる
        outcome = np.where(later, rng.integers(0, 2, len(ts)), data["outcome"])
        outcome = np.where(later & np.isfinite(data["outcome"]), 1.0 - data["outcome"], outcome)
        moved = np.where(later, refit_ms + rng.integers(1, 500, len(ts)) * MINUTE_MS, settle)
        # 次の作り直し以後の行の入力も変える
        x = np.where((ts >= refit_ms + WEEK_MS)[:, None], data["x"] + 5.0, data["x"])
        other = {"x": x, "outcome": outcome, "settle_ms": moved, "ts_ms": ts}
        changed = probability(other, config)
        before = ts < refit_ms + WEEK_MS
        assert np.isfinite(full[before]).any()
        np.testing.assert_array_equal(changed[before], full[before])
        # 変えた結果は、後の作り直しの確率には届く
        assert not np.array_equal(changed[~before], full[~before])
        # 判断の時刻より後の行がなくても、同じ値
        count = int((ts <= refit_ms + DAY_MS).sum())
        cut = {key: values[:count] for key, values in data.items()}
        np.testing.assert_array_equal(probability(cut, config), full[:count])


def test_meta_boundary_at_refit_time():
    data = meta_data()
    config = meta_config()
    refit_ms = FIRST_REFIT_MS + 2 * WEEK_MS
    ts = data["ts_ms"]
    period = (ts >= refit_ms) & (ts < refit_ms + WEEK_MS)
    row = int(np.flatnonzero((ts < refit_ms) & (data["outcome"] == 1.0))[-1])
    for offset, used in ((0, True), (1, False)):
        settle = data["settle_ms"].copy()
        settle[row] = refit_ms + offset
        outcome = data["outcome"].copy()
        outcome[row] = 0.0
        base = probability(data | {"settle_ms": settle}, config)
        flipped = probability(data | {"settle_ms": settle, "outcome": outcome}, config)
        assert np.array_equal(base[period], flipped[period]) != used
        np.testing.assert_array_equal(base[ts < refit_ms], flipped[ts < refit_ms])


def test_meta_matches_pipeline_on_settled_rows():
    data = meta_data()
    # 結果がない行と、入力がない行は、学習に使わない
    data["x"][30, 2] = np.nan
    data["x"][500, 4] = np.nan
    found = probability(data, meta_config())
    x, outcome, ts = data["x"], data["outcome"], data["ts_ms"]
    refit_ms = FIRST_REFIT_MS + 2 * WEEK_MS
    complete = np.isfinite(x).all(axis=1)
    known = (data["settle_ms"] <= refit_ms) & np.isfinite(outcome) & complete
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=0))
    model.fit(x[known], outcome[known])
    within = (ts >= refit_ms) & (ts < refit_ms + WEEK_MS)
    assert within[500]
    period = within & complete
    expected = model.predict_proba(x[period])[:, 1]
    np.testing.assert_allclose(found[period], expected, rtol=1e-9)
    assert np.isnan(found[500])
    # 結果が1になる見込みを返す
    assert np.corrcoef(found[period], x[period, 0])[0, 1] > 0.9


def test_meta_needs_rows():
    data = meta_data()
    ts = data["ts_ms"]
    refit_ms = FIRST_REFIT_MS + 3 * WEEK_MS
    count = int(((data["settle_ms"] <= refit_ms) & np.isfinite(data["outcome"])).sum())
    assert count > 300
    for needed, ready in ((count, True), (count + 1, False)):
        found = probability(data, meta_config(meta_min_rows=needed))
        assert np.isnan(found[ts < refit_ms]).all()
        period = (ts >= refit_ms) & (ts < refit_ms + WEEK_MS)
        assert np.isfinite(found[period]).all() == ready
        assert np.isnan(found[period]).all() != ready
        assert np.isfinite(found[ts >= refit_ms + WEEK_MS]).all()
    # 初期値の300件。足りない間の行は、閾値が高くても残る
    config = OrchestrationConfig()
    found = probability(data, config)
    short = np.array(
        [
            ((data["settle_ms"] <= t // WEEK_MS * WEEK_MS) & np.isfinite(data["outcome"])).sum()
            < 300
            for t in ts
        ]
    )
    assert short.any() and (~short).any()
    np.testing.assert_array_equal(np.isnan(found), short)
    combined = combined_rows(np.where(np.arange(len(ts)) % 2, 1, -1))
    kept = gate(combined, found, 0.999)
    np.testing.assert_array_equal(kept["direction"][short], combined["direction"][short])
    np.testing.assert_array_equal(kept["ev"][short], combined["ev"][short])
    assert not kept["direction"][~short].all()


@pytest.mark.parametrize("only", [0.0, 1.0])
def test_meta_single_class(only):
    data = meta_data()
    ts = data["ts_ms"]
    config = meta_config()
    outcome = np.where(np.isfinite(data["outcome"]), only, np.nan)
    assert np.isnan(probability(data | {"outcome": outcome}, config)).all()
    # もう一方の結果が1件確定すると、次の作り直しから値が出る
    refit_ms = FIRST_REFIT_MS + 2 * WEEK_MS
    row = int(np.flatnonzero((ts < refit_ms) & (outcome == only))[-1])
    outcome[row] = 1.0 - only
    settle = data["settle_ms"].copy()
    settle[row] = refit_ms + 1
    found = probability(data | {"outcome": outcome, "settle_ms": settle}, config)
    following = ts >= refit_ms + WEEK_MS
    assert np.isnan(found[~following]).all()
    assert np.isfinite(found[following]).all()


def test_meta_probability_empty_and_lengths():
    data = meta_data(days=2)
    empty = {key: values[:0] for key, values in data.items()}
    assert probability(empty, meta_config()).shape == (0,)
    for name in ("outcome", "settle_ms", "ts_ms"):
        with pytest.raises(ValueError, match="長さ"):
            probability(data | {name: data[name][1:]}, meta_config())


def test_gate_threshold():
    combined = combined_rows([1, -1, 1, -1, 0, 1])
    before = {key: np.copy(value) for key, value in combined.items()}
    chance = np.array([0.549, 0.55, 0.2, np.nan, 0.9, 0.8])
    found = gate(combined, chance, 0.55)
    assert found["direction"].tolist() == [0, -1, 0, -1, 0, 1]
    # 期待値は残す。予想し直す決済の判定が、二段目の有無で変わらないようにする
    np.testing.assert_array_equal(found["ev"], combined["ev"])
    np.testing.assert_array_equal(found["vote"], found["direction"])
    assert found["direction"].dtype == found["vote"].dtype == np.int8
    for key in (*ROW_KEYS, "holdout_ms"):
        np.testing.assert_array_equal(combined[key], before[key])
        if key not in ("direction", "vote"):
            np.testing.assert_array_equal(found[key], before[key])
    candidate = as_candidate(make_candidate("a", signal_arrays([D0], 0.1)), found, "equal+0.55")
    _check_signals(candidate.signals)
    with pytest.raises(ValueError, match="長さ"):
        gate(combined, chance[:-1], 0.55)


# {
#   "責務": {"repredict_tables": "予想し直して決済する条件で、絞る前と後の取引の結果を作る"},
#   "処理": [
#     "乱数の期待値の合図と、乱数の見込みを作る",
#     "絞る前と、閾値0.5で絞った後の候補を、同じ価格と条件で模擬する"
#   ],
#   "引数": {},
#   "戻り値": ["絞る前の取引の結果", "絞った後の取引の結果", "残す行の予測の時刻"]
# }
def repredict_tables():
    rng = np.random.default_rng(12)
    ts = np.arange(D0, D0 + 5 * DAY_MS, 15 * MINUTE_MS, dtype=np.int64)
    ev = rng.normal(0.0, 0.2, len(ts))
    combined = signal_arrays(ts, ev) | {"weights": np.ones((len(ts), 1)), "holdout_ms": FAR_MS}
    anchor = make_candidate("a", signal_arrays(ts, ev), horizon=60)
    chance = rng.random(len(ts))
    options = portfolio.Options("market", 0.0, exit_rule="repredict", day_entry="any")
    every = np.ones(len(ts), dtype=bool)
    series = walk_series()
    config = make_config()
    found = [
        portfolio._table_for(
            as_candidate(anchor, signals, "equal"), options, series, every, config, None
        )
        for signals in (combined, gate(combined, chance, 0.5))
    ]
    return found[0], found[1], ts[chance >= 0.5]


def test_gate_keeps_repredict_exits():
    full, gated, kept_ms = repredict_tables()
    kept = np.isin(full.pred_ms, kept_ms)
    # 予想し直した決済と、時間幅まで持つ決済の両方が、残す取引にある
    assert {"repredict", "horizon"} <= set(full.reason[kept].tolist())
    np.testing.assert_array_equal(gated.pred_ms, full.pred_ms[kept])
    for name in ("reason", "exit_ms", "exit_price", "pnl_unit"):
        np.testing.assert_array_equal(getattr(gated, name), getattr(full, name)[kept])


@pytest.mark.parametrize(
    ("market_class", "gated_sell"),
    [("crypto_spot", False), ("crypto_margin", True), ("fx", True)],
)
def test_meta_features_leave_out_spot_sells(market_class, gated_sell):
    panel = small_panel([[0.03], [-0.03]], market_class=market_class)
    combined = panel.base | {
        "ts_ms": panel.ts_ms,
        "direction": np.array([1, -1], dtype=np.int8),
        "ev": np.array([0.03, -0.03]),
        "weights": np.ones((2, 1)),
    }
    features = made_features(panel.ts_ms, {"atr_rate": [0.5, 0.5], "adx": [0.2, 0.2]})
    found = meta_features(combined, panel, features)
    assert np.isfinite(found[0]).all()
    if gated_sell:
        assert np.isfinite(found[1]).all()
    else:
        assert np.isnan(found[1]).all()


# {
#   "責務": {"test_spot_sells_are_never_gated": "暗号資産の現物の売りが絞られないことを確認する"},
#   "処理": [
#     "現物の版で、表、合算、二段目の判定を通す",
#     "売りの行は見込みがなく、一番高い閾値でも向きが残ることを調べる"
#   ],
#   "引数": {},
#   "戻り値": []
# }
def test_spot_sells_are_never_gated():
    config = make_config(meta_min_rows=10)
    versions = [
        replace(version, source="gmo_crypto", venue="gmo_crypto", symbol="BTC", venue_symbol="BTC")
        for version in two_versions()
    ]
    series = walk_series()
    panel = build_panel(versions, series, config)
    assert panel.market_class == "crypto_spot"
    combined = combine(panel, "equal", config.orchestration)
    candidate = as_candidate(versions[0], combined, "equal")
    outcome, settle = meta_outcomes(candidate, series, config)
    features = build_features(series, step_min=candidate.step_min, others={})
    x = meta_features(combined, panel, features)
    chance = meta_probability(x, outcome, settle, panel.ts_ms, config.orchestration)
    sells = combined["direction"] < 0
    buys = combined["direction"] > 0
    assert sells.any() and np.isfinite(chance[buys]).any()
    assert np.isnan(chance[sells]).all()
    gated = gate(combined, chance, 0.999)
    np.testing.assert_array_equal(gated["direction"][sells], combined["direction"][sells])
    assert (gated["direction"][buys] == 0).any()


# {
#   "責務": {"small_panel": "指定の予想役の期待値だけを持つ表を作る"},
#   "処理": ["1時間ごとの行にして、取引の結果はないことにする"],
#   "引数": {"ev": "行×予想役の期待値", "market_class": "表の版の区分"},
#   "戻り値": {"panel": "予想役の表"}
# }
def small_panel(ev, market_class="fx"):
    ev = np.asarray(ev, dtype=np.float64)
    rows, experts = ev.shape
    ts = D0 + np.arange(rows, dtype=np.int64) * HOUR_MS
    return ExpertPanel(
        ts_ms=ts,
        names=tuple(f"e{number}" for number in range(experts)),
        ev=ev,
        pnl=np.full(ev.shape, np.nan),
        settle_ms=np.full(ev.shape, NO_TRADE_MS, dtype=np.int64),
        change=np.zeros(rows),
        label_ms=ts + HOUR_MS,
        context=np.zeros(rows, dtype=np.int8),
        base={
            "cost": np.full(rows, 0.005),
            "stop_width": np.full(rows, 0.3),
            "atr": np.full(rows, 0.15),
            "hour": np.array([0, 6, 12, 18], dtype=np.int8)[:rows],
        },
        holdout_ms=FAR_MS,
        market_class=market_class,
    )


def test_meta_features_values():
    panel = small_panel(
        [
            # 3番目は費用以下で向きがなく、4番目は重みがない
            [0.03, -0.03, 0.004, 0.05],
            [-0.02, -0.006, 0.0, np.nan],
            [0.03, 0.03, 0.03, 0.03],
            [-0.03, 0.03, 0.03, 0.03],
        ]
    )
    weights = np.array(
        [[0.5, 0.3, 0.2, 0.0], [0.1, 0.9, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0], [0.4, 0.35, 0.25, 0]]
    )
    combined = panel.base | {
        "ts_ms": panel.ts_ms,
        "direction": np.array([1, -1, 0, 1], dtype=np.int8),
        "ev": np.array([0.02, -0.01, 0.001, 0.015]),
        "weights": weights,
    }
    ts = panel.ts_ms
    # 行の前後の時刻の特徴は使わない。4行目の時刻の特徴はない
    stamps = [ts[0] - MINUTE_MS, ts[0], ts[1], ts[2], ts[3] + MINUTE_MS]
    features = made_features(
        stamps,
        {"atr_rate": [9.0, 0.5, 0.25, 0.75, 9.0], "adx": [9.0, 0.125, 0.375, 0.625, 9.0]},
    )
    found = meta_features(combined, panel, features)
    assert META_COLUMNS == (
        "rank",
        "top_weight",
        "agreement",
        "atr_rate",
        "adx",
        "hour_sin",
        "hour_cos",
    )
    assert found.shape == (4, len(META_COLUMNS)) and found.dtype == np.float64
    expected = np.array(
        [
            [4.0, 0.5, 0.5, 0.5, 0.125, 0.0, 1.0],
            [2.0, 0.9, 1.0, 0.25, 0.375, 1.0, 0.0],
            [np.nan] * 7,
            [3.0, 0.4, 0.6, np.nan, np.nan, -1.0, 0.0],
        ]
    )
    np.testing.assert_allclose(found, expected, atol=1e-12)
    shifted = combined | {"ts_ms": ts + MINUTE_MS}
    with pytest.raises(ValueError, match="行"):
        meta_features(shifted, panel, features)


def test_meta_outcomes_from_combined_trades():
    holdout = D0 + 5 * DAY_MS
    versions = [replace(version, holdout_ms=holdout) for version in two_versions()]
    config = make_config()
    series = walk_series()
    panel = build_panel(versions, series, config)
    candidate = as_candidate(versions[0], combine(panel, "equal", config.orchestration), "equal")
    outcome, settle = meta_outcomes(candidate, series, config)
    cut = portfolio._cut(series, holdout)
    table = portfolio._table_for(
        candidate,
        portfolio.Options("market", 0.0, day_entry="any"),
        cut,
        np.ones(len(panel.ts_ms), dtype=bool),
        config,
        None,
    )
    done = table.filled & (table.reason != "end")
    # 価格が切れて決済していない取引は、結果にしない
    assert (table.filled & (table.reason == "end")).any()
    rows = np.searchsorted(panel.ts_ms, table.pred_ms[done])
    expected = np.full(len(panel.ts_ms), np.nan)
    expected[rows] = table.pnl_unit[done] > 0
    expected_settle = np.full(len(panel.ts_ms), NO_TRADE_MS, dtype=np.int64)
    expected_settle[rows] = table.exit_ms[done] + MINUTE_MS
    np.testing.assert_array_equal(outcome, expected)
    np.testing.assert_array_equal(settle, expected_settle)
    assert {0.0, 1.0} <= set(outcome[np.isfinite(outcome)].tolist())
    # 向きのない行は、結果がない
    still = candidate.signals["direction"] == 0
    assert still.any() and np.isnan(outcome[still]).all()
    # 境目より後の価格は使わない
    other = meta_outcomes(candidate, perturbed(series, holdout), config)
    np.testing.assert_array_equal(other[0], outcome)
    np.testing.assert_array_equal(other[1], settle)


# {
#   "責務": {"second_stage": "価格から、予想役の表、合算、二段目の判定までを通す"},
#   "処理": [
#     "表を作り、指定の方式で合算する",
#     "合算の合図の取引の結果と、二段目の入力を作る",
#     "確率を求めて、閾値で絞る"
#   ],
#   "引数": {"series": "1分足", "method": "合算の方式", "config": "予測の設定"},
#   "戻り値": ["予測の時刻", "確率", "絞った合算の結果", "渡した版の最初"]
# }
def second_stage(series, method, config):
    versions = two_versions()
    panel = build_panel(versions, series, config)
    combined = combine(panel, method, config.orchestration)
    candidate = as_candidate(versions[0], combined, method)
    outcome, settle = meta_outcomes(candidate, series, config)
    features = build_features(
        portfolio._cut(series, candidate.holdout_ms), step_min=candidate.step_min, others={}
    )
    x = meta_features(combined, panel, features)
    chance = meta_probability(x, outcome, settle, combined["ts_ms"], config.orchestration)
    return combined["ts_ms"], chance, gate(combined, chance, 0.5), versions[0]


@pytest.mark.parametrize("method", ["equal", "performance"])
def test_meta_pipeline_ignores_later_prices(method):
    config = make_config(min_expert_rows=5, meta_min_rows=10)
    series = walk_series()
    ts, chance, gated, anchor = second_stage(series, method, config)
    _check_signals(as_candidate(anchor, gated, f"{method}+0.5").signals)
    for now_ms in (D0 + 4 * DAY_MS + 7 * HOUR_MS, D0 + 5 * DAY_MS):
        rows = ts <= now_ms
        assert np.isfinite(chance[rows]).any()
        _, other_chance, other, _ = second_stage(perturbed(series, now_ms), method, config)
        np.testing.assert_array_equal(other_chance[rows], chance[rows])
        for key in ROW_KEYS:
            np.testing.assert_array_equal(other[key][rows], gated[key][rows])
        # 変えた価格は、後の行の確率には届く
        assert not np.array_equal(other_chance[~rows], chance[~rows], equal_nan=True)
