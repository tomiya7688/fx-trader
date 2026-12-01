import numpy as np
import pytest

pytest.importorskip("pandas")

from fx_trader.discovery.dataset import Dataset  # noqa: E402
from fx_trader.discovery.export import position_streams  # noqa: E402


def test_position_streams_nets_cost_and_assigns_exit_day():
    n = 4
    ds = Dataset(
        np.zeros((n, 1), dtype=np.float32),
        ["f"],
        np.array([0, 0, 1, 1]),
        np.arange(n),
        np.array([0, 3_600_000, 0, 3_600_000], dtype=np.int64),
        np.zeros(n, dtype=np.int64),
        {(12, 1): np.array([10.0, -10.0, 4.0, 4.0])},
    )
    pos = np.array([1.0, 1.0, -1.0, 0.0])
    st = position_streams(ds, pos, (12, 1), "t", "g", cost=2.0, symbols=("A", "B"))
    assert [s.name for s in st] == ["t:A", "t:B"]
    assert abs(st[0].pnl_bp.sum() - ((10 - 2) + (-10 - 2))) < 0.2
    assert abs(st[1].pnl_bp.sum() - (-4 - 2)) < 0.2
