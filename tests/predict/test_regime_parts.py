"""局面の部品をまとめた列(predict/regime_parts.py)と、版10の結線の試験。"""

import importlib.util
import tomllib
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pytest

from fx_trader.macro import MacroSpec
from fx_trader.predict import regime_parts as rp
from fx_trader.predict import scoreboard as sb
from fx_trader.predict.macro import make_daily
from fx_trader.predict.series import Series

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location(
    "scoreboard_run", ROOT / "scripts/research/scoreboard_run.py"
)
runner = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(runner)

HOUR = 3_600_000
DAY = 86_400_000
START = int(datetime(2020, 1, 6, tzinfo=UTC).timestamp() * 1000)
CFG = tomllib.loads(runner.DEFAULT_CONFIG.read_text(encoding="utf-8"))["regime_parts"]


# {
#   "責務": {"_series": "週末の抜けがある、荒さが時期で変わる1分足の代わり(1時間おきの足)を作る"},
#   "引数": {"days": "日数", "seed": "乱数の種"},
#   "戻り値": {"series": "Series"}
# }
def _series(days: int = 500, seed: int = 1) -> Series:
    rng = np.random.default_rng(seed)
    ts = START + HOUR * np.arange(days * 24, dtype=np.int64)
    weekday = ((ts // DAY) + 3) % 7
    ts = ts[weekday < 5]
    scale = 0.0005 * (1 + 2 * (np.sin(np.arange(len(ts)) / 700) > 0))
    close = 100 * np.exp(np.cumsum(rng.normal(0, 1, len(ts)) * scale))
    flat = np.full(len(ts), 0.01)
    return Series(ts, close, close, close, close, flat)


# {
#   "責務": {"_daily": "VIXとS&P500の代わりの日足を作る"},
#   "引数": {"days": "日数"},
#   "戻り値": {"daily": "記号から系列への表"}
# }
def _daily(days: int = 900) -> dict:
    rng = np.random.default_rng(3)
    first = START - 400 * DAY
    starts = first + DAY * np.arange(days, dtype=np.int64) + 14 * HOUR
    out = {}
    for symbol, name in (("^VIX", "vix"), ("^GSPC", "gspc")):
        spec = MacroSpec(symbol, name, "us", "16:00", 0, ("1d",))
        close = 20 * np.exp(np.cumsum(rng.normal(0, 0.05, days)))
        out[symbol] = make_daily(spec, starts, close)
    return out


# {
#   "責務": {"_head": "系列の、指定の時刻までに終わる足だけを返す"},
#   "引数": {"s": "系列", "cut": "時刻(ms)"},
#   "戻り値": {"series": "切り詰めた系列"}
# }
def _head(s: Series, cut: int) -> Series:
    keep = s.ts_ms + 60_000 <= cut
    return Series(
        *(getattr(s, n)[keep] for n in ("ts_ms", "open", "high", "low", "close", "spread"))
    )


def test_columns_do_not_use_future_bars_or_daily():
    series = _series()
    daily = _daily()
    at = series.ts_ms[2000::37] + HOUR
    full = rp.regime_part_columns(series, at, daily, CFG)
    cut = int(at[len(at) // 2])
    short = {
        k: type(v)(v.spec, v.day[v.confirmed_ms <= cut], v.confirmed_ms[v.confirmed_ms <= cut],
                   v.close[v.confirmed_ms <= cut])
        for k, v in daily.items()
    }  # fmt: skip
    keep = at <= cut
    found = rp.regime_part_columns(_head(series, cut), at[keep], short, CFG)
    np.testing.assert_array_equal(found, full[keep])


def test_columns_have_names_and_vary():
    series = _series()
    at = series.ts_ms[2000::11] + HOUR
    values = rp.regime_part_columns(series, at, _daily(), CFG)
    assert values.shape == (len(at), len(rp.COLUMN_NAMES))
    for name in ("day_level", "day_trend", "vol_tier", "vix_jump", "spx_below", "hol_jp_to_next"):
        column = values[:, rp.COLUMN_NAMES.index(name)]
        assert len(np.unique(column[np.isfinite(column)])) > 1, name


def test_unknown_history_is_missing_not_zero():
    series = _series(days=30)
    at = series.ts_ms[50::9] + HOUR
    values = rp.regime_part_columns(series, at, _daily(days=100), CFG)
    for name in ("day_level", "day_trend", "vol_tier", "vix_jump", "spx_below"):
        assert np.isnan(values[:, rp.COLUMN_NAMES.index(name)]).all(), name


def test_variant_uses_the_new_columns_and_requires_them():
    variant = sb.variant_from_spec({"name": "v", "regime_parts": True})
    assert variant.regime_parts and not variant.regime
    n = 10
    rows = sb.Rows(
        ts_ms=np.arange(n), x=np.zeros((n, 2)), vol=np.zeros((n, 1)), change=np.zeros(n),
        close=np.ones(n), spread=np.ones(n), scale=np.ones(n), symbol=np.zeros(n, dtype=int),
        horizon_min=240, step_min=60,
    )  # fmt: skip
    with pytest.raises(ValueError, match="regime_parts"):
        sb.run_market(
            [rows], variant, sb.FoldConfig(1, 1, 1), 100, sb.CostConfig(0, 0, 0), sb.Learner("cpu")
        )


def test_registered_version_11_variants():
    config = tomllib.loads(runner.DEFAULT_CONFIG.read_text(encoding="utf-8"))
    variants = [sb.variant_from_spec(spec) for spec in config["variants"]]
    assert config["version"] == 11
    assert config["end"] == "2026-08-29"
    assert [(v.name, v.regime_parts, v.regime_parts_calendar) for v in variants] == [
        ("v3_pooled", False, True),
        ("v11_regime_no_calendar", True, False),
    ]
    assert not any(v.regime or v.trend or v.cross for v in variants)


def test_calendar_names_are_split_from_the_five_day_columns():
    assert rp.NO_CALENDAR_NAMES == ("day_level", "day_trend", "vol_tier", "vix_jump", "spx_below")
    assert len(rp.COLUMN_NAMES) == 24


def test_without_calendar_keeps_only_the_five_columns_in_order():
    matrix = np.arange(4 * len(rp.COLUMN_NAMES), dtype=float).reshape(4, -1)
    out = rp.without_calendar(matrix)
    assert out.shape == (4, 5)
    for k, name in enumerate(rp.NO_CALENDAR_NAMES):
        assert np.array_equal(out[:, k], matrix[:, rp.COLUMN_NAMES.index(name)]), name


def test_calendar_flag_defaults_to_true_and_can_be_turned_off():
    assert sb.variant_from_spec({"name": "a", "regime_parts": True}).regime_parts_calendar
    off = sb.variant_from_spec({"name": "b", "regime_parts": True, "regime_parts_calendar": False})
    assert off.regime_parts and not off.regime_parts_calendar


def test_symbol_without_rows_gives_empty_matrix():
    empty = np.array([], dtype=np.int64)
    values = rp.regime_part_columns(_series(days=30), empty, _daily(days=100), CFG)
    assert values.shape == (0, len(rp.COLUMN_NAMES))
