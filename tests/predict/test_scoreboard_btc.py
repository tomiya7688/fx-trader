"""為替の行に足すBTCの列(版7の btc)のテスト。設計は物差しの版7。"""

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
PAIRS = ("USD_JPY", "EUR_USD")
_SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "research" / "scoreboard_run.py"
_SPEC = importlib.util.spec_from_file_location("scoreboard_run_btc", _SCRIPT)
runner = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(runner)


# {
#   "責務": {"_series": "乱歩の1分足を作る"},
#   "引数": {"minutes": "本数", "seed": "種", "offset": "最初の足を何分遅らせるか"},
#   "戻り値": {"series": "1分足"}
# }
def _series(minutes: int, seed: int, offset: int = 0) -> Series:
    rng = np.random.default_rng(seed)
    close = 100.0 * np.exp(np.cumsum(rng.normal(0, 0.0003, minutes)))
    ts = START_MS + (offset + np.arange(minutes, dtype=np.int64)) * MINUTE_MS
    return Series(ts, close, close, close, close, close * 0.00002)


# {
#   "責務": {"_rewrite": "指定の時刻以後に始まる足の値を書き換える"},
#   "引数": {"series": "1分足", "from_ms": "書き換える最初の足の開始"},
#   "戻り値": {"series": "書き換えた1分足"}
# }
def _rewrite(series: Series, from_ms: int) -> Series:
    close = np.where(series.ts_ms >= from_ms, series.close * 1.5, series.close)
    return Series(series.ts_ms, close, close, close, close, series.spread)


def test_btc_columns_ignore_bars_that_end_later():
    fx = [_series(60 * 300, 1), _series(60 * 300, 2)]
    btc = _series(60 * 300, 3)
    at = START_MS + 200 * HOUR_MS
    grid, base, names = cx.btc_columns(PAIRS, fx, btc)
    keep = grid <= at

    for fx_new, btc_new in (([_rewrite(fx[0], at), fx[1]], btc), (fx, _rewrite(btc, at))):
        other = cx.btc_columns(PAIRS, fx_new, btc_new)[1]
        np.testing.assert_array_equal(base[keep], other[keep])
    # 直前の1本を書き換えると、その時刻の値は変わる
    other = cx.btc_columns(PAIRS, fx, _rewrite(btc, at - MINUTE_MS))[1]
    row = int(np.searchsorted(grid, at))
    assert not np.array_equal(base[row], other[row])
    assert base.shape == (len(grid), len(names))


def test_btcusd_removes_the_yen_move_and_gaps_stay_missing():
    usd = _series(60 * 200, 1)
    # BTCは100時間目から始まり、150時間目で止まる
    first = 60 * 100
    btc = _series(60 * 50, 3, offset=first)
    grid, values, names = cx.btc_columns(("USD_JPY",), [usd], btc)
    at = int(np.searchsorted(grid, START_MS + 140 * HOUR_MS))
    end = 140 * 60 - 1
    btc_move = np.log(btc.close[end - first] / btc.close[end - 60 - first])
    usd_move = np.log(usd.close[end] / usd.close[end - 60])

    np.testing.assert_allclose(values[at, names.index("btc_1")], btc_move, rtol=1e-4)
    np.testing.assert_allclose(values[at, names.index("btcusd_1")], btc_move - usd_move, rtol=1e-4)
    # BTCの足がない時刻と、3時間より古くなった時刻は欠け
    assert np.isnan(values[grid < START_MS + 100 * HOUR_MS]).all()
    assert np.isnan(values[grid > START_MS + 153 * HOUR_MS]).all()


def test_attached_btc_is_used_only_by_the_btc_variant():
    series = [_series(160_000, seed) for seed in (3, 4)]
    parts = [sb.make_rows(s, 240, 60, (), "fx", i) for i, s in enumerate(series)]
    grid, values, _ = cx.btc_columns(PAIRS, series, _series(160_000, 9))
    attached = cx.attach_btc(parts, grid, values)
    folds = sb.FoldConfig(train_days=40, calibrate_days=15, test_days=15)
    end_ms = int(max(p.ts_ms[-1] for p in parts)) + MINUTE_MS
    learner = sb.Learner(device="cpu", trees=20)
    cost = sb.CostConfig(fee_per_side=0.0, slippage_spreads=0.25, holding_per_day=0.0)

    base = sb.run_market(attached, sb.Variant("v0"), folds, end_ms, cost, learner)
    with_btc = sb.run_market(attached, sb.Variant("v10", btc=True), folds, end_ms, cost, learner)

    np.testing.assert_array_equal(base.ts_ms, with_btc.ts_ms)
    assert not np.array_equal(base.p_up, with_btc.p_up)
    with pytest.raises(ValueError, match="btc"):
        sb.run_market(parts, sb.Variant("v10", btc=True), folds, end_ms, cost, learner)


def test_registered_version_7_variants():
    config = runner.tomllib.loads(runner.DEFAULT_CONFIG.read_text(encoding="utf-8"))
    variants = [sb.variant_from_spec(spec) for spec in config["variants"]]

    assert config["version"] == 7
    assert config["end"] == "2026-08-29"
    assert [(v.name, v.btc) for v in variants] == [("v3_pooled", False), ("v10_btc", True)]
