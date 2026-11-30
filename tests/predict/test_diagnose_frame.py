# {
#   "責務": {"test_diagnose_frame": "診断の行の、未来の足の不使用と費用の式を検査する"}
# }
import numpy as np
from diagnose_data import FIRST_MS, walk

from fx_trader.models import MINUTE_MS
from fx_trader.predict.backtest import Costs
from fx_trader.predict.decision import entry_cost
from fx_trader.predict.diagnose_frame import build_frame, clip_series
from fx_trader.predict.series import Series

COSTS = Costs(0.00002, 0.5)
GROUPS = ("trend", "levels")


def _build(series, **changes):
    options = dict(horizon_min=60, step_min=15, costs=COSTS, groups=())
    return build_frame(series, **(options | changes))


# {"責務": {"test_clip": "境目以後の足を切り落とす"}}
def test_clip_series_drops_bars_at_or_after_the_end():
    series = walk(3)
    end = int(series.ts_ms[1000])
    clipped = clip_series(series, end)
    assert clipped.ts_ms.max() < end
    assert len(clipped.ts_ms) == 1000
    assert clip_series(series, None) is series


# {"責務": {"test_cost": "費用はdecision.entry_costと同じ式で、割合のbpにする"}}
def test_cost_is_the_entry_cost_formula_in_bp():
    series = walk(6)
    frame = _build(series)
    price = series.close[frame.pos]
    expected = entry_cost(price, series.spread[frame.pos], COSTS) / price * 1e4
    assert np.allclose(frame.cost_bp, expected)
    # スプレッド×(1+2×すべり)と、手数料の2回分
    spread_part = series.spread[frame.pos] / price * 1e4 * 2.0
    assert np.allclose(frame.cost_bp - spread_part, 2 * 0.00002 * 1e4)


# {"責務": {"test_label": "結果は予測の時刻からの時間幅の先で、確定の時刻はその終わり"}}
def test_outcome_and_availability_follow_the_horizon():
    series = walk(6)
    frame = _build(series)
    ok = np.isfinite(frame.ret_bp)
    assert ok.sum() > 100
    assert np.all(frame.avail_ms == frame.ts_ms + 60 * MINUTE_MS)
    end = frame.pos[ok] + 60
    expected = np.log(series.close[end] / series.close[frame.pos[ok]]) * 1e4
    assert np.allclose(frame.ret_bp[ok], expected, rtol=1e-3, atol=1e-3)


# {"責務": {"test_no_future": "後ろの足を変えても、その時刻より前の行は変わらない"}}
def test_rows_before_a_cut_do_not_depend_on_later_bars():
    # 特徴の群trendは、20日分の足が要る
    series = walk(36)
    cut = 30 * 1440
    changed = Series(
        series.ts_ms,
        *(
            np.concatenate([getattr(series, name)[:cut], getattr(series, name)[cut:] * 1.37 + 5])
            for name in ("open", "high", "low", "close", "spread")
        ),
    )
    cut_ms = int(series.ts_ms[cut])
    a = _build(series, groups=GROUPS)
    b = _build(changed, groups=GROUPS)
    before_a, before_b = a.ts_ms <= cut_ms, b.ts_ms <= cut_ms
    assert before_a.sum() > 100
    assert np.array_equal(a.ts_ms[before_a], b.ts_ms[before_b])
    assert np.array_equal(a.matrix[before_a], b.matrix[before_b])
    # 結果は、確定の時刻が切れ目以前の行だけが同じ。確定が後の行は、切れ目より後の足に依存する
    settled = a.avail_ms[before_a] <= cut_ms
    assert settled.sum() > 100
    assert np.allclose(a.ret_bp[before_a][settled], b.ret_bp[before_b][settled])
    assert not np.allclose(a.ret_bp[before_a][~settled], b.ret_bp[before_b][~settled])


# {"責務": {"test_end": "終わりの時刻を指定すると、それ以後の足を読まない"}}
def test_end_ms_hides_later_bars():
    series = walk(12)
    end = FIRST_MS + 9 * 1440 * MINUTE_MS
    frame = _build(series, end_ms=end)
    assert frame.ts_ms.max() <= end
    # 終わりの近くの行は、結果が作れない(終わりより後の足を見ない)
    assert np.isnan(frame.ret_bp[frame.ts_ms > end - 60 * MINUTE_MS]).all()
    assert frame.series.ts_ms.max() < end


# {"責務": {"test_limits": "開始と行数で絞れる"}}
def test_from_and_max_rows_limit_the_rows():
    series = walk(12)
    full = _build(series)
    start = FIRST_MS + 6 * 1440 * MINUTE_MS
    later = _build(series, from_ms=start)
    assert later.ts_ms.min() >= start
    assert len(later.ts_ms) < len(full.ts_ms)
    last = _build(series, max_rows=50)
    assert len(last.ts_ms) == 50
    assert np.array_equal(last.ts_ms, full.ts_ms[-50:])


# {"責務": {"test_day": "1日後の時間幅は、市場の種類を渡せば作れる"}}
def test_day_horizon_with_market():
    series = walk(12)
    frame = _build(series, horizon_min=11440, step_min=60, market="fx")
    assert len(frame.ts_ms) > 0
