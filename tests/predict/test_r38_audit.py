import importlib.util
from pathlib import Path

import numpy as np

_spec = importlib.util.spec_from_file_location(
    "r38", Path(__file__).resolve().parents[2] / "scripts/research/r38_xrp_rebound_audit.py"
)
r38 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(r38)

MIN = 60_000


# {
#   "責務": {"_bars": "約定のある分だけの足を、分の番号と値から作る"},
#   "引数": {"minutes": "分の番号の列"},
#   "戻り値": ["足の列の対応(start, open, high, low)"]
# }
def _bars(minutes: list[int]) -> dict:
    start = np.array(minutes) * MIN
    base = 100.0 + np.array(minutes, dtype=float)
    return {"start": start, "open": base, "high": base + 0.5, "low": base - 0.5}


# {
#   "責務": {"test_next_trade_prices": "判断の後の最初の約定の足の始値で入り出る"},
#   "引数": [],
#   "戻り値": []
# }
def test_next_trade_prices() -> None:
    bars = _bars([0, 3, 60, 64])
    ts = np.array([1, 20]) * MIN
    gross, ok = r38.next_trade(bars, ts, np.array([1.0, -1.0]), horizon_min=60, wait_min=5)
    # 1行目: 3分の始値103で買い、61分以後の最初の64分の始値164で売る
    assert ok.tolist() == [True, False]
    assert gross[0] == np.log(164 / 103) * 1e4
    assert np.isnan(gross[1])


# {
#   "責務": {"test_adverse_prices": "不利な端は、買いは高値で入り安値で出る。売りは逆"},
#   "引数": [],
#   "戻り値": []
# }
def test_adverse_prices() -> None:
    bars = _bars([1, 61])
    ts = np.array([1, 1]) * MIN
    gross, ok = r38.next_trade(bars, ts, np.array([1.0, -1.0]), 60, 5, adverse=True)
    assert ok.all()
    assert gross[0] == np.log(160.5 / 101.5) * 1e4
    assert gross[1] == -np.log(161.5 / 100.5) * 1e4


# {
#   "責務": {"test_no_exit_bar": "出の足がまだない行は使わない"},
#   "引数": [],
#   "戻り値": []
# }
def test_no_exit_bar() -> None:
    _, ok = r38.next_trade(_bars([1, 30]), np.array([MIN]), np.array([1.0]), 60, 5)
    assert not ok[0]


# {
#   "責務": {"test_mismatch": "日付より前の行の欠けと予測の違いを数える"},
#   "引数": [],
#   "戻り値": []
# }
def test_mismatch() -> None:
    full = (np.array([1, 2, 3, 9]), np.array([0.1, 0.2, np.nan, 0.4]))
    same = (np.array([1, 2, 3]), np.array([0.1, 0.2, np.nan]))
    assert r38.mismatch(full, same, 5, 1e-12) == {"rows": 3, "missing": 0, "different": 0}
    other = (np.array([1, 3]), np.array([0.3, 0.0]))
    assert r38.mismatch(full, other, 5, 1e-12) == {"rows": 3, "missing": 1, "different": 2}


# {
#   "責務": {"test_mismatch_empty_short": "短いデータに行がなければ、全部の行を欠けと数える"},
#   "引数": [],
#   "戻り値": []
# }
def test_mismatch_empty_short() -> None:
    full = (np.array([1, 2]), np.array([0.1, 0.2]))
    empty = (np.array([], dtype=int), np.array([]))
    assert r38.mismatch(full, empty, 5, 1e-12) == {"rows": 2, "missing": 2, "different": 0}


# {
#   "責務": {"test_one_at_a_time": "同時に1本の時は、持っている間の合図を捨てる"},
#   "引数": [],
#   "戻り値": []
# }
def test_one_at_a_time() -> None:
    ts = np.array([0, 30, 60, 75]) * MIN
    assert r38.one_at_a_time(ts, 60).tolist() == [True, False, True, False]


# {
#   "責務": {"test_capital_by_hand": "元手の円、落ち込み、複利を手で数えた値と比べる"},
#   "引数": [],
#   "戻り値": []
# }
def test_capital_by_hand() -> None:
    day = 86_400_000
    ts = np.array([0, 2 * day, 2 * day + 1, 3 * day])
    net_bp = np.array([100.0, -200.0, -100.0, 50.0])
    found = r38.capital_path(net_bp, ts, first_ms=0, last_ms=3 * day, capital=100_000)
    # 日の円は +1000, 0, -3000, +500。落ち込みは 1000 から -2000 までの 3000 円
    assert found["days"] == 4
    assert found["total_yen"] == -1500.0
    assert found["max_dd_yen"] == 3000.0
    assert found["worst_day_yen"] == -3000.0
    assert np.isclose(found["compound_end_yen"], 100_000 * 1.01 * 0.98 * 0.99 * 1.005)
    assert np.isclose(found["compound_max_dd"], 1 - 0.98 * 0.99)


# {
#   "責務": {"test_capital_loss_chance": "毎日負ける列は、1年の大きな落ち込みの確率が1になる"},
#   "引数": [],
#   "戻り値": []
# }
def test_capital_loss_chance() -> None:
    day = 86_400_000
    ts = np.arange(400) * day
    found = r38.capital_path(np.full(400, -20.0), ts, 0, 399 * day, 100_000)
    assert found["year_dd20_chance"] == 1.0
    gain = r38.capital_path(np.full(400, 20.0), ts, 0, 399 * day, 100_000)
    assert gain["year_dd20_chance"] == 0.0
