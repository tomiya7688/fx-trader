"""予想の物差し(predict/scoreboard.py)のテスト。docs/features/prediction-scoreboard.md。"""

import numpy as np
import pytest

from fx_trader.predict import scoreboard as sb
from fx_trader.predict.series import Series

MINUTE_MS = 60_000


def _series(minutes: int, level: float = 100.0, seed: int = 0, level_after: float | None = None):
    rng = np.random.default_rng(seed)
    # 荒さは区間ごとに変わる
    sigma = np.repeat(rng.choice([0.0001, 0.0003, 0.0009], minutes // 2880 + 1), 2880)[:minutes]
    close = level * np.exp(np.cumsum(rng.normal(0, 1, minutes) * sigma))
    if level_after is not None:
        close[minutes // 2 :] *= level_after / level
    ts = 1_600_000_000_000 // MINUTE_MS * MINUTE_MS + np.arange(minutes, dtype=np.int64) * MINUTE_MS
    spread = close * 0.00002
    return Series(ts, close.copy(), close * 1.0001, close * 0.9999, close, spread)


def _changed_after(series: Series, at: int) -> Series:
    close = series.close.copy()
    close[at + 1 :] *= 3.0
    return Series(series.ts_ms, close, close, close, close, series.spread)


def test_recent_scale_and_volatility_columns_use_only_past_bars():
    series = _series(30_000)
    index = np.arange(11_000, 29_000, 60)
    at = 20_000
    other = _changed_after(series, at)
    keep = index <= at

    scale = sb.recent_scale(series, index, 240)
    columns, names = sb.volatility_columns(series, index, 240)

    assert np.all(scale > 0)
    assert columns.shape == (len(index), len(names))
    np.testing.assert_array_equal(scale[keep], sb.recent_scale(other, index, 240)[keep])
    np.testing.assert_array_equal(columns[keep], sb.volatility_columns(other, index, 240)[0][keep])
    assert not np.array_equal(scale, sb.recent_scale(other, index, 240))


def test_scaled_target_beats_raw_price_target_when_price_level_shifts():
    # 前半は価格100、後半は価格300。比率の荒さは同じ
    series = _series(200_000, level_after=300.0)
    index = np.arange(11_000, 199_000, 60)
    scale = sb.recent_scale(series, index, 240)
    close = series.close[index]
    change = series.close[index + 240] - close
    x = np.column_stack([np.log(scale / close), np.arange(len(index)) % 24]).astype(np.float32)
    train = index < 100_000
    test = index > 102_000
    learner = sb.Learner(device="cpu")

    # 大きさには当てられないぶれが多いので、予想の水準(実際の平均との比)と誤差で比べる
    def level(size):
        return np.mean(size / close[test]) / np.mean(np.abs(change[test]) / close[test])

    def error(size):
        return np.mean(np.abs(size / close[test] - np.abs(change[test]) / close[test]))

    raw = sb.fit_size(learner, x[train], change[train], None)(x[test], None)
    scaled = sb.fit_size(learner, x[train], change[train], scale[train])(x[test], scale[test])

    assert level(raw) < 0.6
    assert 0.8 < level(scaled) < 1.25
    assert error(scaled) < error(raw)


def test_paired_block_interval_detects_a_real_difference_and_not_noise():
    rng = np.random.default_rng(1)
    noise = rng.normal(0, 1, 600)

    mean, low, high = sb.paired_block_interval(noise - noise.mean(), block=20, draws=500)
    assert mean == pytest.approx(0.0, abs=1e-12)
    assert low < 0 < high

    mean, low, high = sb.paired_block_interval(noise + 1.0, block=20, draws=500)
    assert low > 0


def _comparison(size=(1.0, 0.5, 1.5), brier=(0.0, -0.1, 0.1), recent=1.0):
    keys = ("mean", "low", "high")
    table = {
        "size_err": dict(zip(keys, size, strict=True), recent=recent),
        "pinball": dict(zip(keys, (0.0, -0.1, 0.1), strict=True), recent=0.0),
        "brier": dict(zip(keys, brier, strict=True), recent=0.0),
        "money": dict(zip(keys, (0.0, -1.0, 1.0), strict=True), recent=0.0),
    }
    return table


def test_decide_adopts_only_when_every_market_improves_and_nothing_gets_worse():
    targets = ("size_err", "pinball")
    good = {"fx": _comparison(), "crypto": _comparison()}
    assert sb.decide(good, targets)[0]

    one_market_flat = {"fx": _comparison(), "crypto": _comparison(size=(0.1, -0.5, 0.7))}
    assert not sb.decide(one_market_flat, targets)[0]

    other_worse = {"fx": _comparison(), "crypto": _comparison(brier=(-1.0, -1.5, -0.5))}
    adopted, reasons = sb.decide(other_worse, targets)
    assert not adopted
    assert any("brier" in reason for reason in reasons)

    old_only = {"fx": _comparison(recent=-1.0), "crypto": _comparison()}
    assert not sb.decide(old_only, targets)[0]


def test_trade_pnl_requires_edge_over_cost_and_splits_overlapping_positions():
    p_up = np.array([0.9, 0.1, 0.51, 0.9])
    size = np.array([0.001, 0.001, 0.001, 0.001])  # 値の比
    cost = np.full(4, 0.0001)
    ret = np.array([0.002, 0.002, 0.002, -0.002])

    pnl, traded = sb.trade_pnl_bp(p_up, size, ret, cost, overlap=4)

    np.testing.assert_array_equal(traded, [True, True, False, True])
    np.testing.assert_allclose(pnl, [(20 - 1) / 4, (-20 - 1) / 4, 0.0, (-20 - 1) / 4])


def test_run_market_gives_every_variant_the_same_test_rows():
    rows = [
        sb.make_rows(_series(160_000, seed=seed), 240, 60, (), "crypto", symbol)
        for symbol, seed in enumerate((3, 4))
    ]
    folds = sb.FoldConfig(train_days=40, calibrate_days=15, test_days=15)
    end_ms = int(max(part.ts_ms[-1] for part in rows)) + MINUTE_MS
    learner = sb.Learner(device="cpu", trees=20)
    cost = sb.CostConfig(fee_per_side=0.0, slippage_spreads=0.25, holding_per_day=0.0)

    base = sb.run_market(rows, sb.Variant("v0"), folds, end_ms, cost, learner)
    pooled = sb.run_market(
        rows,
        sb.Variant("v3", scale=True, vol_features=True, pooled=True),
        folds,
        end_ms,
        cost,
        learner,
    )

    assert len(base.ts_ms) > 0
    np.testing.assert_array_equal(base.ts_ms, pooled.ts_ms)
    np.testing.assert_array_equal(base.symbol, pooled.symbol)
    assert np.all((base.p_up >= 0) & (base.p_up <= 1))
    assert np.all(base.low <= base.high)
    daily = sb.daily_metrics(base)
    assert set(daily) >= {"day", "size_err", "pinball", "brier", "money"}
    summary = sb.summarize(base)
    assert 0 <= summary["coverage"] <= 1
    assert summary["rows"] == len(base.ts_ms)


# {
#   "責務": {"test_empty_symbol_changes_nothing": "行が0本の銘柄を足しても予想が変わらない"},
#   "処理": ["足が短く行ができない銘柄を足して、版ごとに同じ予想になるかを比べる"],
#   "引数": {},
#   "戻り値": []
# }
def test_empty_symbol_changes_nothing():
    full = sb.make_rows(_series(160_000, seed=3), 240, 60, (), "crypto", 0)
    empty = sb.make_rows(_series(600, seed=4), 240, 60, (), "crypto", 1)
    folds = sb.FoldConfig(train_days=40, calibrate_days=15, test_days=15)
    end_ms = int(full.ts_ms[-1]) + MINUTE_MS
    learner = sb.Learner(device="cpu", trees=20)
    cost = sb.CostConfig(fee_per_side=0.0, slippage_spreads=0.25, holding_per_day=0.0)
    assert len(empty.ts_ms) == 0

    for variant in (sb.Variant("v0"), sb.Variant("v3", scale=True, vol_features=True, pooled=True)):
        alone = sb.run_market([full], variant, folds, end_ms, cost, learner)
        mixed = sb.run_market([full, empty], variant, folds, end_ms, cost, learner)

        np.testing.assert_array_equal(alone.ts_ms, mixed.ts_ms)
        np.testing.assert_array_equal(alone.p_up, mixed.p_up)
        np.testing.assert_array_equal(alone.size, mixed.size)


def test_confidence_calibration_matches_a_calibrated_and_an_overconfident_forecast():
    rng = np.random.default_rng(1)
    p = rng.uniform(0.3, 0.7, 20_000)
    calibrated = rng.uniform(size=p.size) < p
    over = rng.uniform(size=p.size) < 0.5 + (p - 0.5) * 0.2

    good = sb.confidence_calibration(p, calibrated)
    bad = sb.confidence_calibration(p, over)

    assert len(good["bins"]) == 10
    assert sum(b["n"] for b in good["bins"]) == p.size
    assert good["ece"] < 0.02
    assert bad["ece"] > 2 * good["ece"]
    assert sb.confidence_calibration(p[:5], calibrated[:5])["bins"] == []


def test_yen_windows_scale_with_capital_and_multiple_and_cut_recent_windows():
    days = np.arange(1000, 1400)
    daily = {"day": days, "money": np.where(days % 2 == 0, 3.0, -1.0)}

    found = sb.yen_windows(daily, 100_000, 20.0)

    # 1日の建玉200万円。1bpは200円
    assert found["all"]["total_jpy"] == pytest.approx(200 * (3.0 * 200 - 1.0 * 200))
    assert found["all"]["worst_day_jpy"] == pytest.approx(-200.0)
    assert found["90"]["days"] == 90
    assert found["365"]["days"] == 365
    assert sb.yen_windows(daily, 100_000, 2.0)["all"]["total_jpy"] == pytest.approx(
        found["all"]["total_jpy"] / 10
    )
    with pytest.raises(ValueError):
        sb.yen_windows(daily, 100_000, 30.0)


def test_decompose_splits_traded_rows_and_ignores_rows_below_cost():
    n = 600
    ts = 1_600_000_000_000 + np.arange(n, dtype=np.int64) * 3_600_000
    close = np.full(n, 100.0)
    change = np.where(np.arange(n) % 3 == 0, 0.05, -0.02)
    p = sb.Predictions(
        ts_ms=ts, symbol=np.arange(n) % 2, change=change, close=close,
        spread=np.full(n, 0.002), p_up=np.where(np.arange(n) % 5 == 0, 0.5, 0.9),
        size=np.full(n, 0.1), low=change - 0.1, high=change + 0.1, base_size=np.full(n, 0.1),
        cost=np.full(n, 0.0002), overlap=4,
    )  # fmt: skip

    found = sb.decompose(p)

    traded = int((np.arange(n) % 5 != 0).sum())
    assert found["total"]["n"] == traded
    assert sum(g["n"] for g in found["symbol"].values()) == traded
    assert sum(g["n"] for g in found["hour"].values()) == traded
    assert found["total"]["net_bp"] == pytest.approx(
        found["total"]["gross_bp"] - found["total"]["cost_bp"]
    )
    assert found["by_cost"]["2.0"] < found["by_cost"]["1.0"]
    assert sb.decompose(sb.Predictions(**{**p.__dict__, "p_up": np.full(n, 0.5)}))["total"] == {
        "n": 0
    }
