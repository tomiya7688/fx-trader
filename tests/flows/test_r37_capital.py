import importlib.util
from pathlib import Path

import numpy as np

_spec = importlib.util.spec_from_file_location(
    "r37", Path(__file__).resolve().parents[2] / "scripts/research/r37_xlag_capital.py"
)
r37 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(r37)


# {
#   "責務": {"test_slots_and_peak": "本数の上限と同時の最大を、手で数えた値と比べる"},
#   "引数": [],
#   "戻り値": []
# }
def test_slots_and_peak() -> None:
    entry = np.array([0, 10, 20, 100])
    exit = np.array([100, 30, 40, 120])
    assert r37.peak(entry, exit) == 3
    assert r37.capped(entry, exit, 1).tolist() == [True, False, False, True]
    assert r37.capped(entry, exit, 2).tolist() == [True, True, False, True]
    assert r37.peak(np.array([]), np.array([])) == 0


# {
#   "責務": {"test_summary_yen": "円の合計と、上位の取引を除いた値を確かめる"},
#   "引数": [],
#   "戻り値": []
# }
def test_summary_yen() -> None:
    table = {
        "gross": np.array([30.0, 5.0]),
        "fee": np.array([10.0, 10.0]),
        "slip": np.array([1.0, 1.0]),
        "entry": np.array([0, 0]),
        "exit": np.array([180, 300]),
        "limit": 190,
    }
    found = r37.summary(table, np.array([True, True]), 100_000)
    assert found["net_yen"] == 150.0
    assert found["net_slip_yen"] == 130.0
    assert found["net_without_top1_yen"] == -50.0
    assert found["win_rate"] == 0.5
    assert found["late_exits"] == 1
