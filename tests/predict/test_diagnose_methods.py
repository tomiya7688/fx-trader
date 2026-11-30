# {
#   "責務": {"test_diagnose_methods": "診断の手法の登録と、外部の予想役の接続を検査する"}
# }
from dataclasses import replace

import numpy as np
import pytest
from diagnose_data import FIRST_MS, walk

from fx_trader.external.experts import external_names
from fx_trader.models import MINUTE_MS
from fx_trader.predict.backtest import Costs
from fx_trader.predict.diagnose_frame import build_frame
from fx_trader.predict.diagnose_methods import (
    DEFAULT_METHODS,
    MethodRegistry,
    default_registry,
    resolve_names,
)


def _frame(days=30):
    return build_frame(
        walk(days, seed=3), horizon_min=60, step_min=15, costs=Costs(0.00002, 0.5),
        groups=("trend", "levels"),
    )  # fmt: skip


# {"責務": {"test_resolve": "外部の予想役は、素の名前でもext:付きでも指定できる"}}
def test_resolve_names_accepts_bare_external_names():
    assert resolve_names(("tsmom", "ext:supertrend", "reversal")) == [
        "ext:tsmom",
        "ext:supertrend",
        "reversal",
    ]
    with pytest.raises(ValueError):
        resolve_names(("nope",))
    assert set(DEFAULT_METHODS) == {
        "reversal", "day_trend", "ridge_few", "ridge_all", "shallow_boost",
    }  # fmt: skip


# {"責務": {"test_register": "同じ名前の二重登録は断る"}}
def test_register_rejects_duplicates():
    registry = MethodRegistry()
    registry.register("a", lambda frame: None)
    with pytest.raises(ValueError):
        registry.register("a", lambda frame: None)


# {"責務": {"test_external": "外部の予想役が、学習の行だけで対応を作り、予測を返す"}}
@pytest.mark.parametrize("name", external_names())
def test_every_external_expert_fits_and_predicts(name):
    frame = _frame(30)
    registry = default_registry()
    used, skipped = registry.build(frame, [f"ext:{name}"])
    assert not skipped
    fit = used[f"ext:{name}"]
    rows = np.arange(len(frame.ts_ms))
    train = rows[(frame.avail_ms <= frame.ts_ms[len(rows) // 2]) & np.isfinite(frame.ret_bp)]
    predict = fit(frame, train)
    scores = predict(rows[len(rows) // 2 :])
    assert scores.shape == (len(rows) - len(rows) // 2,)
    assert np.isfinite(scores).any()


# {"責務": {"test_external_no_future": "外部の予想役の予測は、後の足を変えても変わらない"}}
def test_external_predictions_ignore_later_bars_and_outcomes():
    series = walk(30, seed=3)
    cut = 20 * 1440
    changed = replace(
        series,
        close=np.concatenate([series.close[:cut], series.close[cut:] * 1.2]),
        open=np.concatenate([series.open[:cut], series.open[cut:] * 1.2]),
        high=np.concatenate([series.high[:cut], series.high[cut:] * 1.2]),
        low=np.concatenate([series.low[:cut], series.low[cut:] * 1.2]),
    )
    cut_ms = FIRST_MS + cut * MINUTE_MS
    out = []
    for item in (series, changed):
        frame = build_frame(item, horizon_min=60, step_min=15, costs=Costs(0.00002, 0.5), groups=())
        fit = default_registry().build(frame, ["ext:tsmom"])[0]["ext:tsmom"]
        rows = np.arange(len(frame.ts_ms))
        train = rows[
            (frame.avail_ms <= FIRST_MS + 10 * 1440 * MINUTE_MS) & np.isfinite(frame.ret_bp)
        ]
        predict = fit(frame, train)
        before = rows[frame.ts_ms < cut_ms]
        out.append(predict(before))
    assert np.allclose(out[0], out[1], equal_nan=True)


# {"責務": {"test_builtin_few": "組み込みの手法は、特徴の列で動き、学習の行だけで標準化する"}}
def test_builtin_methods_run_on_real_features():
    frame = _frame(40)
    rows = np.arange(len(frame.ts_ms))
    train = rows[(frame.avail_ms <= frame.ts_ms[len(rows) // 2]) & np.isfinite(frame.ret_bp)]
    used, skipped = default_registry().build(frame, list(DEFAULT_METHODS))
    assert not skipped
    for name, fit in used.items():
        scores = fit(frame, train)(rows[len(rows) // 2 :])
        assert np.isfinite(scores).any(), name
