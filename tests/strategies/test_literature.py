import numpy as np
import pytest
from strategies_data import cut, walk

from fx_trader.models import MINUTE_MS
from fx_trader.predict.series import Series
from fx_trader.strategies.literature import (
    LITERATURE_NAMES,
    LITERATURE_SPECS,
    LiteratureSettings,
    literature_positions,
    position_pnl_bp,
)


# {
#   "責務": {"trend": "一定の傾きで上がる(または下がる)高安つきの足を作る"},
#   "引数": {"size": "本数", "slope": "1本あたりの変化", "start": "最初の価格"},
#   "戻り値": {"series": "足"}
# }
def trend(size=400, slope=0.5, start=100.0):
    ts = 1_704_672_000_000 + np.arange(size, dtype=np.int64) * MINUTE_MS
    close = start + slope * np.arange(size)
    open_ = np.concatenate([[start], close[:-1]])
    high = np.maximum(open_, close) + 0.1
    low = np.minimum(open_, close) - 0.1
    return Series(ts, open_, high, low, close, np.full(size, 0.01))


def test_specs_match_names():
    assert len(set(LITERATURE_NAMES)) == len(LITERATURE_NAMES) == len(LITERATURE_SPECS)
    assert all(s.source and s.license and s.method for s in LITERATURE_SPECS)


@pytest.mark.parametrize("name", LITERATURE_NAMES)
def test_positions_are_valid_and_same_length(name):
    series = walk(8, seed=3)
    pos = literature_positions(series, [name])[name]
    assert len(pos) == len(series.ts_ms)
    assert set(np.unique(pos)) <= {-1.0, 0.0, 1.0}


@pytest.mark.parametrize("name", LITERATURE_NAMES)
def test_positions_do_not_look_ahead(name):
    # 位置iの向きは、位置iまでの足だけで決まる。後ろを切り落としても、前の部分は同じ
    series = walk(8, seed=4, step=0.05)
    size = 6 * 1440 + 321
    full = literature_positions(series, [name])[name]
    part = literature_positions(cut(series, size), [name])[name]
    assert np.array_equal(full[:size], part)


def test_trend_followers_hold_the_trend_direction():
    up = trend(slope=0.5)
    down = trend(slope=-0.5, start=400.0)
    for name in ("donchian_turtle", "supertrend_trend", "ichimoku_cloud"):
        assert literature_positions(up, [name])[name][-1] == 1.0
        assert literature_positions(down, [name])[name][-1] == -1.0


def test_donchian_exits_on_short_channel():
    up = trend(size=200, slope=0.5)
    close = up.close.copy()
    # 最後の1本だけ7下げる。入りの20本の安値(約10下)は割らず、出の10本の安値(約5下)は割る
    close[-1] = close[-2] - 7.0
    high = np.maximum(up.high, close + 0.1)
    low = np.minimum(up.low, close - 0.1)
    series = Series(up.ts_ms, up.open, high, low, close, up.spread)
    pos = literature_positions(series, ["donchian_turtle"])["donchian_turtle"]
    assert pos[-2] == 1.0
    assert pos[-1] == 0.0


def test_rsi2_buys_pullback_above_trend():
    series = trend(size=300, slope=0.5)
    close = series.close.copy()
    close[-3:] = close[-4] - np.array([1.0, 2.0, 3.0])
    series = Series(
        series.ts_ms,
        series.open,
        np.maximum(series.high, close),
        np.minimum(series.low, close),
        close,
        series.spread,
    )
    pos = literature_positions(series, ["rsi2_connors"])["rsi2_connors"]
    assert pos[-1] == 1.0


def test_ibs_reversion_edges():
    ts = np.arange(3, dtype=np.int64) * MINUTE_MS
    high = np.array([10.0, 10.0, 10.0])
    low = np.array([0.0, 0.0, 0.0])
    close = np.array([1.0, 9.0, 5.0])
    series = Series(ts, close, high, low, close, np.zeros(3))
    pos = literature_positions(series, ["ibs_reversion"])["ibs_reversion"]
    assert pos.tolist() == [1.0, -1.0, 0.0]


def test_position_pnl_uses_next_bar_and_charges_turnover():
    close = np.array([100.0, 101.0, 102.0, 101.0])
    direction = np.array([1.0, 1.0, 0.0, 0.0])
    pnl = position_pnl_bp(close, direction, cost_bp=1.0)
    gain1 = np.log(101 / 100) * 1e4
    gain2 = np.log(102 / 101) * 1e4
    assert pnl[0] == 0.0
    assert pnl[1] == pytest.approx(gain1 - 1.0)
    assert pnl[2] == pytest.approx(gain2)
    assert pnl[3] == pytest.approx(-1.0)


def test_unknown_name_and_bad_settings():
    with pytest.raises(ValueError):
        literature_positions(walk(1), ["nope"])
    with pytest.raises(ValueError):
        LiteratureSettings(rsi_low=95.0)
    with pytest.raises(ValueError):
        LiteratureSettings(donchian_n=0)
