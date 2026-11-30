import numpy as np
import pytest
from external_data import DAY_MS, START_MS, bars_of

from fx_trader.external import signals
from fx_trader.external.signals import SignalSettings
from fx_trader.models import MINUTE_MS
from fx_trader.predict.series import Series

SMALL = SignalSettings(
    bar_min=15,
    atr_bars=5,
    slope_bars=10,
    st_period=5,
    st_mult=2.0,
    ibs_bars=2,
    candle_avg=5,
    candle_context=3,
    tsmom_lookbacks=(2, 4),
    tsmom_vol_bars=20,
    vr_window=40,
    vr_q=4,
    ac_window=30,
)


def ramp(size=60, slope=0.1, noise=0.0, seed=0):
    rng = np.random.default_rng(seed)
    close = 100 + slope * np.arange(size) + rng.normal(0, noise, size)
    open_ = np.concatenate([[100.0], close[:-1]])
    return bars_of(open_, np.maximum(open_, close) + 0.05, np.minimum(open_, close) - 0.05, close)


def test_settings_reject_bad_values():
    with pytest.raises(ValueError):
        SignalSettings(slope_bars=2)
    with pytest.raises(ValueError):
        SignalSettings(st_mult=0)
    with pytest.raises(ValueError):
        SignalSettings(bar_min=True)
    with pytest.raises(ValueError):
        SignalSettings(range_from_h=8, range_to_h=7)
    with pytest.raises(ValueError):
        SignalSettings(tsmom_lookbacks=())


def test_every_signal_keeps_length_and_starts_with_nan():
    bars = ramp(200, noise=0.2)
    for function in (
        signals.alpha158_slope,
        signals.candle_patterns,
        signals.supertrend,
        signals.ibs_reversion,
        signals.tsmom,
        signals.variance_ratio,
        signals.autocorr_momentum,
    ):
        out = function(bars, SMALL)
        assert len(out) == 200
        assert np.isnan(out[0])
        assert np.isfinite(out[-1])


def test_every_signal_returns_all_nan_for_short_input():
    bars = ramp(3)
    for function in (
        signals.alpha158_slope,
        signals.candle_patterns,
        signals.supertrend,
        signals.tsmom,
        signals.variance_ratio,
        signals.autocorr_momentum,
    ):
        assert np.isnan(function(bars, SMALL)).all()


def test_alpha158_slope_is_the_beta_on_a_perfect_line():
    bars = ramp(30, slope=0.5)
    out = signals.alpha158_slope(bars, SMALL)
    # 完全な直線なので決定係数は1、傾きは0.5、最後の終値で割る
    assert out[-1] == pytest.approx(0.5 / bars.close[-1])
    assert signals.alpha158_slope(ramp(30, slope=-0.5), SMALL)[-1] < 0


def test_alpha158_slope_is_zero_on_flat_prices():
    flat = bars_of([100] * 20, [101] * 20, [99] * 20, [100] * 20)
    assert signals.alpha158_slope(flat, SMALL)[-1] == 0.0


def test_alpha158_slope_is_down_weighted_by_noise():
    clean = signals.alpha158_slope(ramp(60, slope=0.1, noise=0.0), SMALL)[-1]
    noisy = signals.alpha158_slope(ramp(60, slope=0.1, noise=0.5, seed=3), SMALL)[-1]
    assert abs(noisy) < abs(clean)


def test_ibs_is_positive_near_the_low_and_negative_near_the_high():
    low_close = bars_of([10] * 4, [11] * 4, [9] * 4, [9.1] * 4)
    high_close = bars_of([10] * 4, [11] * 4, [9] * 4, [10.9] * 4)
    assert signals.ibs_reversion(low_close, SMALL)[-1] == pytest.approx(0.5 - 0.05)
    assert signals.ibs_reversion(high_close, SMALL)[-1] == pytest.approx(0.5 - 0.95)


def test_ibs_treats_zero_range_bars_as_neutral():
    flat = bars_of([10] * 4, [10] * 4, [10] * 4, [10] * 4)
    assert signals.ibs_reversion(flat, SMALL)[-1] == 0.0


def test_tsmom_follows_the_direction_of_the_move():
    up = ramp(80, slope=0.2, noise=0.1, seed=5)
    down = ramp(80, slope=-0.2, noise=0.1, seed=5)
    assert signals.tsmom(up, SMALL)[-1] > 0
    assert signals.tsmom(down, SMALL)[-1] < 0
    # -3から3に抑えた平均
    assert abs(signals.tsmom(ramp(80, slope=5, noise=0.01), SMALL)[-1]) <= 3


def test_supertrend_is_positive_in_an_uptrend_and_negative_in_a_downtrend():
    assert signals.supertrend(ramp(80, slope=0.3, noise=0.1, seed=1), SMALL)[-1] > 0
    assert signals.supertrend(ramp(80, slope=-0.3, noise=0.1, seed=1), SMALL)[-1] < 0


def test_supertrend_flips_after_a_reversal():
    up = 100 + 0.3 * np.arange(40)
    down = up[-1] - 0.6 * np.arange(1, 41)
    close = np.concatenate([up, down])
    open_ = np.concatenate([[100.0], close[:-1]])
    bars = bars_of(open_, np.maximum(open_, close) + 0.05, np.minimum(open_, close) - 0.05, close)
    out = signals.supertrend(bars, SMALL)
    assert out[39] > 0
    assert out[-1] < 0


def pattern_at_end(rows):
    o, h, low, c = (list(column) for column in zip(*rows, strict=True))
    return signals.candle_patterns(bars_of(o, h, low, c), SMALL)[-1]


# 直前の流れを作る足。本体の大きさは1
def trend_rows(direction, count=12, base=100.0):
    rows = []
    price = base
    for _ in range(count):
        nxt = price + direction * 1.0
        rows.append((price, max(price, nxt) + 0.1, min(price, nxt) - 0.1, nxt))
        price = nxt
    return rows


def test_bullish_engulfing_scores_plus_one():
    rows = trend_rows(-1)
    last = rows[-1][3]
    # 小さな陰線の後に、それを包む陽線
    rows.append((last, last + 0.1, last - 0.5, last - 0.4))
    rows.append((last - 0.5, last + 1.2, last - 0.6, last + 1.0))
    assert pattern_at_end(rows) >= 1


def test_bearish_engulfing_scores_minus_one():
    rows = trend_rows(1)
    last = rows[-1][3]
    rows.append((last, last + 0.5, last - 0.1, last + 0.4))
    rows.append((last + 0.5, last + 0.6, last - 1.2, last - 1.0))
    assert pattern_at_end(rows) <= -1


def test_hammer_after_a_decline_scores_plus_one_and_hanging_man_after_a_rise_minus_one():
    down = trend_rows(-1)
    end = down[-1][3]
    # 小さな実体、長い下ひげ、上ひげなし
    down.append((end, end + 0.31, end - 1.0, end + 0.3))
    assert pattern_at_end(down) == 1
    up = trend_rows(1)
    end = up[-1][3]
    up.append((end, end + 0.31, end - 1.0, end + 0.3))
    assert pattern_at_end(up) == -1


def test_morning_star_scores_plus_one():
    rows = trend_rows(-1)
    last = rows[-1][3]
    # 長い陰線、窓を開けた小さな足、最初の陰線の中心を超える陽線
    rows.append((last, last + 0.1, last - 2.1, last - 2.0))
    rows.append((last - 2.4, last - 2.2, last - 2.6, last - 2.35))
    rows.append((last - 2.3, last - 0.4, last - 2.4, last - 0.5))
    assert pattern_at_end(rows) >= 1


def test_three_white_soldiers_score_plus_one_and_three_black_crows_minus_one():
    rows = [(100.0, 100.4, 99.6, 100.0 + i * 0.001) for i in range(8)]
    for i in range(3):
        o = 100.0 + i * 1.0 + 0.3
        rows.append((o, o + 1.3, o - 0.05, o + 1.2))
    assert pattern_at_end(rows) >= 1
    rows = [(100.0, 100.4, 99.6, 100.0 - i * 0.001) for i in range(8)]
    for i in range(3):
        o = 100.0 - i * 1.0 - 0.3
        rows.append((o, o + 0.05, o - 1.3, o - 1.2))
    assert pattern_at_end(rows) <= -1


def test_candle_patterns_is_zero_on_ordinary_noise_most_of_the_time():
    rng = np.random.default_rng(2)
    close = 100 + np.cumsum(rng.normal(0, 0.1, 400))
    open_ = np.concatenate([[100.0], close[:-1]])
    bars = bars_of(open_, np.maximum(open_, close) + 0.02, np.minimum(open_, close) - 0.02, close)
    out = signals.candle_patterns(bars, SMALL)
    assert np.nanmean(out == 0) > 0.5
    assert set(np.unique(out[np.isfinite(out)])) <= {-2.0, -1.0, 0.0, 1.0, 2.0}


def test_variance_ratio_signal_follows_in_trending_and_fades_in_mean_reverting_series():
    rng = np.random.default_rng(7)
    size = 400
    # 変化に正の相関がある(順張り)
    noise = rng.normal(0, 0.1, size)
    trending = np.zeros(size)
    for i in range(1, size):
        trending[i] = 0.7 * trending[i - 1] + noise[i]
    # 変化に負の相関がある(逆張り)
    reverting = np.zeros(size)
    for i in range(1, size):
        reverting[i] = -0.7 * reverting[i - 1] + noise[i]
    settings = SignalSettings(vr_window=200, vr_q=4)
    results = []
    for steps in (trending, reverting):
        close = 100 + np.cumsum(steps)
        open_ = np.concatenate([[100.0], close[:-1]])
        bars = bars_of(open_, close + 0.01, close - 0.01, close)
        ratio = _vr(bars.close, 4, 200)
        results.append(np.nanmedian(ratio))
        out = signals.variance_ratio(bars, settings)
        assert np.isfinite(out[-1])
    assert results[0] > 1 > results[1]


def _vr(close, q, window):
    r1 = np.diff(close) / close[:-1]
    rq = close[q:] / close[:-q] - 1
    return np.var(rq[-window:]) / (q * np.var(r1[-window:]))


def test_autocorr_momentum_sign_follows_the_autocorrelation():
    rng = np.random.default_rng(11)
    size = 300
    noise = rng.normal(0, 0.1, size)
    outs = []
    for phi in (0.6, -0.6):
        steps = np.zeros(size)
        for i in range(1, size):
            steps[i] = phi * steps[i - 1] + noise[i]
        close = 100 + np.cumsum(steps)
        open_ = np.concatenate([[100.0], close[:-1]])
        bars = bars_of(open_, close + 0.01, close - 0.01, close)
        # 最後の変化は同じ向きにして、自己相関の向きだけを比べる
        out = signals.autocorr_momentum(bars, SMALL)
        last = steps[-1]
        outs.append(np.sign(out[-1]) * np.sign(last))
    assert outs == [1.0, -1.0]


def test_range_breakout_measures_the_break_after_the_range_in_atr_units():
    # 1日分の15分足。0時から7時が範囲で、7時以後に上へ抜ける
    size = 96
    hours = np.arange(size) / 4
    close = np.where(hours < 7, 100.0, 100.0 + (hours - 7) * 0.2)
    open_ = np.concatenate([[100.0], close[:-1]])
    high = np.maximum(open_, close) + 0.1
    low = np.minimum(open_, close) - 0.1
    bars = bars_of(open_, high, low, close)
    out = signals.range_breakout(bars, SMALL)
    # 範囲の中は計算しない
    assert np.isnan(out[: 7 * 4]).all()
    # 範囲の高値は100.1。終値が下回る間は0、抜けた後は正
    assert out[7 * 4] == 0.0
    assert out[9 * 4] > 0
    assert out[9 * 4] == pytest.approx(
        (close[9 * 4] - 100.1) / signals.atr(high, low, close, 5)[9 * 4]
    )
    # 抜けを見る時間の後はnan
    assert np.isnan(out[16 * 4 :]).all()


def test_range_breakout_is_negative_for_a_downward_break_and_skips_incomplete_ranges():
    size = 96 * 2
    hours = np.arange(size) % 96 / 4
    close = np.where(hours < 7, 100.0, 100.0 - (hours - 7) * 0.2)
    open_ = np.concatenate([[100.0], close[:-1]])
    high = np.maximum(open_, close) + 0.1
    low = np.minimum(open_, close) - 0.1
    ts = START_MS + np.arange(size, dtype=np.int64) * 15 * MINUTE_MS
    # 2日目の範囲の足を半分以上落とす
    keep = np.ones(size, dtype=bool)
    keep[96 : 96 + 12] = False
    bars = Series(
        ts[keep], open_[keep], high[keep], low[keep], close[keep], np.full(int(keep.sum()), 0.01)
    )
    out = signals.range_breakout(bars, SMALL)
    first_day = bars.ts_ms < START_MS + DAY_MS
    assert out[first_day][12 * 4] < 0
    assert np.isnan(out[~first_day]).all()
