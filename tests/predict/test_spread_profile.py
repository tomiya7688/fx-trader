import numpy as np
import pytest

from fx_trader.events.calendar import Event
from fx_trader.predict.spread_profile import spread_profile

# 2024-01-01(月)0:00 日本時間
_MON = 1_704_034_800_000


def test_profile_groups_by_hour_weekday_and_events():
    ts = _MON + np.arange(48) * 3_600_000
    mid = np.full(48, 100.0)
    spread = np.where((ts - _MON) // 3_600_000 % 24 == 7, 0.03, 0.01)
    spread[5] = 0.0  # 正でない値は除く
    out = spread_profile(ts, mid, spread, [Event(int(ts[10]), "nfp", "USD", True)], 30)
    assert out["all"]["count"] == 47
    assert out["by_hour"][7]["median"] == pytest.approx(3.0)
    assert out["by_hour"][8]["median"] == pytest.approx(1.0)
    assert set(out["by_weekday"]) == {"月", "火"}
    assert out["by_weekday_hour"]["火07"]["count"] == 1
    assert out["events"]["near"]["count"] == 1


def test_profile_without_events():
    out = spread_profile(np.array([_MON]), np.array([100.0]), np.array([0.01]))
    assert "events" not in out and out["all"]["p90"] == pytest.approx(1.0)
