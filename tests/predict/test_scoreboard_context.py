"""関係と局面の列(predict/context.py)のテスト。設計は物差しの版5。"""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from fx_trader.predict import context as cx
from fx_trader.predict import scoreboard as sb
from fx_trader.predict.series import Series

MINUTE_MS = 60_000
HOUR_MS = 60 * MINUTE_MS
START_MS = 1_600_000_000_000 // HOUR_MS * HOUR_MS
FX = ("USD_JPY", "EUR_JPY", "GBP_JPY", "AUD_JPY", "EUR_USD")
CRYPTO = ("BTC_JPY", "ETH_JPY", "XRP", "SOL")
_SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "research" / "scoreboard_run.py"
_SPEC = importlib.util.spec_from_file_location("scoreboard_run_context", _SCRIPT)
runner = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(runner)


# {
#   "責務": {"_series": "乱歩の1分足を作る"},
#   "処理": ["対数の乱歩を積み、同じ値を始値・高値・安値・終値にする"],
#   "引数": {"minutes": "本数", "seed": "種"},
#   "戻り値": {"series": "1分足"}
# }
def _series(minutes: int, seed: int) -> Series:
    rng = np.random.default_rng(seed)
    close = 100.0 * np.exp(np.cumsum(rng.normal(0, 0.0003, minutes)))
    ts = START_MS + np.arange(minutes, dtype=np.int64) * MINUTE_MS
    return Series(ts, close, close, close, close, close * 0.00002)


# {
#   "責務": {"_rewrite": "指定の時刻以後に始まる足の値を書き換える"},
#   "引数": {"series": "1分足", "from_ms": "書き換える最初の足の開始"},
#   "戻り値": {"series": "書き換えた1分足"}
# }
def _rewrite(series: Series, from_ms: int) -> Series:
    close = np.where(series.ts_ms >= from_ms, series.close * 1.5, series.close)
    return Series(series.ts_ms, close, close, close, close, series.spread)


@pytest.mark.parametrize(("market", "symbols"), [("fx", FX), ("crypto", CRYPTO)])
def test_context_at_a_time_ignores_bars_that_end_later(market, symbols):
    series = [_series(60 * 1500, seed) for seed in range(len(symbols))]
    at = START_MS + 1200 * HOUR_MS
    base = cx.market_context(market, symbols, series)
    keep = base.grid_ms <= at
    # どの銘柄の後の足を書き換えても、過去の値は変わらない
    for changed in range(len(symbols)):
        other = list(series)
        other[changed] = _rewrite(series[changed], at)
        got = cx.market_context(market, symbols, other)
        np.testing.assert_array_equal(base.cross[keep], got.cross[keep])
        np.testing.assert_array_equal(base.regime[keep], got.regime[keep])
    # 直前の1本を書き換えると、その時刻の値は変わる
    other = list(series)
    other[1] = _rewrite(series[1], at - MINUTE_MS)
    got = cx.market_context(market, symbols, other)
    row = int(np.searchsorted(base.grid_ms, at))
    assert not np.array_equal(base.cross[row], got.cross[row], equal_nan=True)
    assert not np.array_equal(base.regime[row], got.regime[row], equal_nan=True)
    assert base.cross.shape == (len(base.grid_ms), len(symbols), len(base.cross_names))
    assert base.regime.shape == (len(base.grid_ms), len(symbols), len(base.regime_names))
    assert np.isfinite(base.cross[row]).any()
    assert np.isfinite(base.regime[row, 0]).all()


def test_stale_closes_are_missing():
    full, short = _series(60 * 100, 0), _series(60 * 50, 1)
    grid, close = cx.hourly_closes([full, short])

    assert np.isfinite(close[grid <= START_MS + 53 * HOUR_MS, 1]).all()
    assert np.isnan(close[grid > START_MS + 53 * HOUR_MS, 1]).all()


def test_currency_strength_follows_the_rising_base():
    minutes = 60 * 200
    flat = np.full(minutes, 100.0)
    rising = 100.0 * np.exp(np.arange(minutes) * 1e-6)
    ts = START_MS + np.arange(minutes, dtype=np.int64) * MINUTE_MS
    series = [Series(ts, v, v, v, v, v * 0.0) for v in (rising, flat, flat, flat, flat)]
    got = cx.market_context("fx", FX, series)
    names = list(got.cross_names)

    # USD_JPYだけが上がれば、その組の基準通貨は相手通貨より強い
    last = got.cross[-1, 0]
    assert last[names.index("base_24")] > last[names.index("quote_24")]


def test_variants_with_context_use_the_same_rows_and_need_attached_columns():
    series = [_series(160_000, seed) for seed in (3, 4)]
    parts = [sb.make_rows(s, 240, 60, (), "crypto", i) for i, s in enumerate(series)]
    market = cx.market_context("crypto", CRYPTO[:2], series)
    attached = cx.attach(parts, market)
    folds = sb.FoldConfig(train_days=40, calibrate_days=15, test_days=15)
    end_ms = int(max(p.ts_ms[-1] for p in parts)) + MINUTE_MS
    learner = sb.Learner(device="cpu", trees=20)
    cost = sb.CostConfig(fee_per_side=0.0, slippage_spreads=0.25, holding_per_day=0.0)

    base = sb.run_market(attached, sb.Variant("v0"), folds, end_ms, cost, learner)
    both = sb.run_market(
        attached, sb.Variant("v8", cross=True, regime=True), folds, end_ms, cost, learner
    )

    np.testing.assert_array_equal(base.ts_ms, both.ts_ms)
    assert not np.array_equal(base.p_up, both.p_up)
    with pytest.raises(ValueError, match="cross"):
        sb.run_market(parts, sb.Variant("v6", cross=True), folds, end_ms, cost, learner)


def test_judge_compares_against_the_registered_base_and_keeps_the_last_adopted():
    days = np.arange(400)

    def daily(loss: float) -> dict:
        flat = {name: np.full(400, loss) for name in ("size_err", "pinball", "brier")}
        return {"day": days, "money": np.zeros(400), **flat}

    specs = [
        {"name": "base", "targets": []},
        {"name": "one", "against": "base", "targets": ["brier"]},
        {"name": "two", "against": "base", "targets": ["brier"]},
    ]
    # twoはoneより悪いが、基準には勝つので採用。登録順で後の版が今の版になる
    found = {"base": {"fx": daily(1.0)}, "one": {"fx": daily(0.5)}, "two": {"fx": daily(0.8)}}
    decisions, champion = runner.judge(specs, found, ["fx"])

    assert [d["against"] for d in decisions] == ["base", "base"]
    assert [d["adopted"] for d in decisions] == [True, True]
    assert champion == "two"


def test_registered_variants_are_readable():
    config = runner.tomllib.loads(runner.DEFAULT_CONFIG.read_text(encoding="utf-8"))
    variants = [sb.variant_from_spec(spec) for spec in config["variants"]]

    assert config["end"] == "2026-08-29"
    # 版6の一覧は基準と、外部の日足の版(版5のcross・regimeの版は版5の記録に残す)
    assert config["version"] == 6
    assert [(v.name, v.cross, v.regime, v.macro) for v in variants] == [
        ("v3_pooled", False, False, False),
        ("v9_macro", False, False, True),
    ]
