import numpy as np
import pytest

from fx_trader.predict.indicators import (
    adx,
    atr,
    bollinger_position,
    donchian_position,
    ema,
    macd,
    rsi,
    sma,
    stochastic,
)

NAN = np.nan

# 名前: (高値、安値、終値から出力の組を返す関数, 出力ごとの最初の有効な位置)
INDICATORS = {
    "sma": (lambda h, lo, c: (sma(c, 20),), (19,)),
    "ema": (lambda h, lo, c: (ema(c, 12),), (11,)),
    "rsi": (lambda h, lo, c: (rsi(c, 14),), (14,)),
    "atr": (lambda h, lo, c: (atr(h, lo, c, 14),), (13,)),
    "macd": (lambda h, lo, c: macd(c, 12, 26, 9), (25, 33, 33)),
    "stochastic": (lambda h, lo, c: (stochastic(h, lo, c, 14),), (13,)),
    "bollinger": (lambda h, lo, c: (bollinger_position(c, 20),), (19,)),
    "donchian": (lambda h, lo, c: (donchian_position(h, lo, c, 20),), (19,)),
    "adx": (lambda h, lo, c: (adx(h, lo, c, 14),), (27,)),
}


def random_walk(length):
    rng = np.random.default_rng(0)
    close = 141.0 + np.cumsum(rng.normal(0, 0.01, length))
    high = close + rng.uniform(0, 0.02, length)
    low = close - rng.uniform(0, 0.02, length)
    return high, low, close


def test_sma_ema():
    values = [1, 2, 3, 4, 5]
    np.testing.assert_array_equal(sma(values, 3), [NAN, NAN, 2, 3, 4])
    np.testing.assert_array_equal(ema(values, 3), [NAN, NAN, 2, 3, 4])


def test_ema_recursion():
    # 初期値は(2+4)/2=3、係数は2/3
    np.testing.assert_allclose(ema([2.0, 4.0, 9.0, 1.0], 2), [NAN, 3.0, 7.0, 3.0])


def test_rsi():
    np.testing.assert_array_equal(rsi(np.arange(1.0, 7.0), 3)[3:], [100, 100, 100])
    np.testing.assert_array_equal(rsi(np.arange(7.0, 1.0, -1), 3)[3:], [0, 0, 0])
    np.testing.assert_array_equal(rsi(np.full(6, 5.0), 3), [NAN, NAN, NAN, 50, 50, 50])


def test_rsi_wilder():
    np.testing.assert_allclose(rsi([1.0, 2.0, 1.0, 3.0], 2), [NAN, NAN, 50.0, 100 * 1.25 / 1.5])


def test_atr():
    close = 100.0 + 0.5 * np.arange(30)
    np.testing.assert_array_equal(atr(close + 1, close - 1, close, 14)[13:], np.full(17, 2.0))


def test_atr_uses_previous_close():
    # 真の値幅は2、3、1
    out = atr([10.0, 12.0, 11.0], [8.0, 9.0, 10.0], [9.0, 11.0, 10.5], 2)
    np.testing.assert_allclose(out, [NAN, 2.5, 1.75])
    # 前の終値から離れて始まる足は、その差を値幅に入れる
    np.testing.assert_allclose(atr([10.0, 21.0], [9.0, 20.0], [9.0, 20.0], 1), [1.0, 12.0])


def test_macd():
    close = random_walk(60)[2]
    line, signal, histogram = macd(close, 12, 26, 9)
    np.testing.assert_array_equal(line, ema(close, 12) - ema(close, 26))
    np.testing.assert_allclose(signal[33], line[25:34].mean())
    np.testing.assert_allclose(signal[34], 0.2 * line[34] + 0.8 * signal[33])
    np.testing.assert_array_equal(histogram, line - signal)


def test_positions():
    flat = np.full(30, 0.1)
    np.testing.assert_array_equal(stochastic(flat, flat, flat, 14)[13:], np.full(17, 50.0))
    np.testing.assert_array_equal(bollinger_position(flat, 20)[19:], np.zeros(11))
    np.testing.assert_array_equal(donchian_position(flat, flat, flat, 20)[19:], np.full(11, 0.5))


def test_position_values():
    high, low, close = [3.0, 4.0, 5.0], [1.0, 2.0, 3.0], [2.0, 3.0, 4.0]
    assert stochastic(high, low, close, 3)[2] == 75.0
    assert donchian_position(high, low, close, 3)[2] == 0.75
    # 母標準偏差を使う
    assert bollinger_position([1.0, 2.0, 3.0], 3)[2] == pytest.approx(1 / (2 * (2 / 3) ** 0.5))


def test_adx_trend():
    close = 100.0 + np.arange(40.0)
    np.testing.assert_allclose(adx(close + 1, close - 1, close, 14)[27:], np.full(13, 100.0))
    falling = close[::-1]
    np.testing.assert_allclose(adx(falling + 1, falling - 1, falling, 14)[27:], np.full(13, 100.0))


def test_adx_values():
    # 位置1から3の+DMは2、0、0、-DMは0、1、0
    high, low = [10.0, 12.0, 11.0, 11.0], [9.0, 10.0, 9.0, 9.0]
    close = [9.5, 11.0, 10.0, 10.0]
    # 位置2の平滑値は1と0.5、位置3は半分ずつなので、どちらのDXも100/3
    out = adx(high, low, close, 2)
    assert np.isnan(out[:3]).all()
    np.testing.assert_allclose(out[3], 100 / 3)


@pytest.mark.parametrize("name", INDICATORS)
def test_flat_series_has_no_nan_after_warmup(name):
    func, warmups = INDICATORS[name]
    flat = np.full(60, 141.362)
    for out, warmup in zip(func(flat, flat, flat), warmups, strict=True):
        assert len(out) == 60
        assert np.isnan(out[:warmup]).all()
        assert np.isfinite(out[warmup:]).all()


def test_flat_values_are_exact():
    flat = np.full(60, 141.362)
    np.testing.assert_array_equal(sma(flat, 20)[19:], flat[19:])
    np.testing.assert_array_equal(ema(flat, 12)[11:], flat[11:])
    for out in macd(flat, 12, 26, 9):
        assert (out[33:] == 0).all()
    assert (atr(flat, flat, flat, 14)[13:] == 0).all()
    assert (adx(flat, flat, flat, 14)[27:] == 0).all()
    assert (rsi(flat, 14)[14:] == 50).all()


@pytest.mark.parametrize("name", INDICATORS)
@pytest.mark.parametrize("length", [0, 1, 5])
def test_short_input_is_all_nan(name, length):
    func, _ = INDICATORS[name]
    for out in func(*random_walk(length)):
        assert len(out) == length
        assert np.isnan(out).all()


@pytest.mark.parametrize("name", INDICATORS)
def test_causal(name):
    func, _ = INDICATORS[name]
    high, low, close = random_walk(200)
    full = func(high, low, close)
    for length in (27, 40, 101, 199):
        prefix = func(high[:length].copy(), low[:length].copy(), close[:length].copy())
        for before, after in zip(prefix, full, strict=True):
            np.testing.assert_array_equal(before, after[:length])
