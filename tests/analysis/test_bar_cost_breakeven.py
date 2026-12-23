"""足ごとの値幅と費用の損益分岐の測定(scripts/research/bar_cost_breakeven.py)のテスト。

設計: docs/verification/20261223-bar-cost-breakeven.md
"""

import importlib.util
from decimal import Decimal
from pathlib import Path

import numpy as np
import pytest

from fx_trader.costs.canonical import CostModel, load_cost_model, roundtrip_cost_bp
from fx_trader.models import Bar
from fx_trader.storage import Store

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "research" / "bar_cost_breakeven.py"
spec = importlib.util.spec_from_file_location("bar_cost_breakeven", SCRIPT)
bc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bc)

MIN = 60_000
HOUR = 60 * MIN
DAY = 24 * HOUR


# {
#   "責務": {"flat_model": "手数料1bp(片道)と価格差2bpだけの、往復4bpの費用の模型を作る"},
#   "引数": {},
#   "戻り値": ["費用の模型"]
# }
def flat_model() -> CostModel:
    return CostModel(
        fee_oneway_bp={"T": 1.0},
        spread_bp={"median": {"T": np.full(24, 2.0)}, "p75": {"T": np.full(24, 3.0)}},
        slip_notional=np.array([1e4, 1e5]),
        slip_curves={"T": np.zeros(2)},
        slip_fallback="T",
        carry_rate=0.0,
        carry_hour_jst=6,
    )


# {
#   "責務": {"test_pstar_and_yen_match_hand_calc": "値幅が一定の系列で、p*と円が手計算に合う"},
#   "引数": {},
#   "戻り値": []
# }
def test_pstar_and_yen_match_hand_calc():
    n = 1001
    t_end = HOUR * np.arange(1, n + 1, dtype=np.int64)
    close = 100.0 * np.exp(0.01 * (np.arange(n) % 2))  # 対数で±100bpを交互
    entry, hold, move = bc.next_bar_moves(t_end, close, HOUR)
    assert len(move) == n - 1  # 最後の足は次がないので捨てる
    assert np.allclose(move, 100.0)
    row = bc.summarize("T", "gmo_leverage", entry, hold, move, flat_model(), HOUR)
    assert row["exact_next_share"] == 1.0
    assert row["mean_abs_bp"] == pytest.approx(100.0)
    assert row["median_abs_bp"] == pytest.approx(100.0)
    assert row["cost_bp"] == pytest.approx(4.0)
    assert row["p_star"] == pytest.approx(0.5 + 4.0 / 200.0)
    per_year = 1000 / (1000 * HOUR / (365.25 * DAY))
    assert row["trades_per_year"] == pytest.approx(per_year)
    # p=0.52は損益分岐(0円)、p=0.55は1回6bp=60円
    assert row["yen_per_year"]["0.52"] == pytest.approx(0.0, abs=1e-6)
    assert row["yen_per_year"]["0.55"] == pytest.approx(60.0 * per_year)
    assert row["cost_p75_bp"] == pytest.approx(5.0)
    assert row["reachable"] is True


# {
#   "責務": {"test_unreachable_when_cost_exceeds_move": "費用が値幅以上なら到達不可の印を付ける"},
#   "引数": {},
#   "戻り値": []
# }
def test_unreachable_when_cost_exceeds_move():
    entry = HOUR * np.arange(10, dtype=np.int64)
    hold = np.full(10, HOUR)
    row = bc.summarize("T", "gmo_leverage", entry, hold, np.full(10, 3.0), flat_model(), HOUR)
    assert row["p_star"] > 1.0
    assert row["reachable"] is False


# {
#   "責務": {"test_next_bar_moves_pairs_forward_and_drops_holes": "次の足との対応と穴の除外"},
#   "引数": {},
#   "戻り値": []
# }
def test_next_bar_moves_pairs_forward_and_drops_holes():
    t_end = np.array([1 * HOUR, 2 * HOUR, 30 * DAY, 30 * DAY + HOUR], dtype=np.int64)
    close = np.array([100.0, 101.0, 150.0, 153.0])
    entry, hold, move = bc.next_bar_moves(t_end, close, HOUR)
    assert entry.tolist() == [1 * HOUR, 30 * DAY]
    assert hold.tolist() == [HOUR, HOUR]
    assert move == pytest.approx([1e4 * np.log(1.01), 1e4 * np.log(1.02)])


# {
#   "責務": {"test_exact_next_share_reports_sparse_series": "足が飛ぶ系列は割合が1未満になる"},
#   "引数": {},
#   "戻り値": []
# }
def test_exact_next_share_reports_sparse_series():
    t_end = HOUR * np.array([1, 2, 3, 8, 20], dtype=np.int64)
    entry, hold, move = bc.next_bar_moves(t_end, np.arange(100.0, 105.0), HOUR)
    row = bc.summarize("T", "gmo_leverage", entry, hold, move, flat_model(), HOUR)
    assert row["exact_next_share"] == pytest.approx(0.5)


# {
#   "責務": {"test_cost_matches_canonical_roundtrip": "配列の費用が正本の1件の関数と一致する"},
#   "引数": {},
#   "戻り値": []
# }
def test_cost_matches_canonical_roundtrip():
    model = load_cost_model()
    entry = np.array([1_600_000_000_000 + k * 7 * HOUR for k in range(8)], dtype=np.int64)
    hold = np.full(8, DAY)
    row = bc.summarize("BTC", "gmo_leverage", entry, hold, np.full(8, 100.0), model, DAY)
    expected = [
        roundtrip_cost_bp("BTC", "gmo_leverage", int(t), 100_000, DAY, model=model).total_bp
        for t in entry
    ]
    assert row["cost_bp"] == pytest.approx(float(np.mean(expected)))


# {
#   "責務": {"test_min_order": "最小数量の円の額と、建てられるかの判定"},
#   "引数": {},
#   "戻り値": []
# }
def test_min_order():
    assert bc.min_order(1000.0, 10.0) == {"min_order_jpy": 10000.0, "affordable": True}
    assert bc.min_order(20000.0, 10.0) == {"min_order_jpy": 200000.0, "affordable": False}


# {
#   "責務": {"test_check_discovery_rejects_boundary_rows": "境界以後の行は拒否する"},
#   "引数": {},
#   "戻り値": []
# }
def test_check_discovery_rejects_boundary_rows():
    bc.check_discovery(np.array([9, 10]), 11)
    with pytest.raises(ValueError):
        bc.check_discovery(np.array([9, 11]), 11)


# {
#   "責務": {"_fill": "発見期間の終わりの前後に、1分足を入れた保存先を作る"},
#   "引数": {"path": "保存先", "after": "境界より後の価格"},
#   "戻り値": []
# }
def _fill(path: Path, after: float) -> None:
    end = bc.discovery_end_ms("crypto")
    bars = []
    for i in range(-600, 600):
        price = Decimal(str((100 + i % 3) if i < 0 else after + i % 7))
        bars.append(
            Bar("gmo_crypto", "BTC_JPY", end + i * MIN, "trade", price, price, price, price, "file")
        )
    with Store(path) as store:
        store.upsert_bars(bars)


# {
#   "責務": {"test_measure_symbol_ignores_future_rows": "境界より後を書き換えても結果が同じ"},
#   "引数": {"tmp_path": "一時フォルダ"},
#   "戻り値": []
# }
def test_measure_symbol_ignores_future_rows(tmp_path):
    results = []
    for after in (100.0, 900.0):
        path = tmp_path / f"{int(after)}.sqlite3"
        _fill(path, after)
        with Store.read_only(path) as store:
            results.append(
                bc.measure_symbol(
                    store, "crypto", "gmo_crypto", "BTC_JPY", "BTC", load_cost_model()
                )
            )
    assert results[0] == results[1]
    assert results[0]["frames"]["1m"]["n"] == 599
    assert results[0]["last_close"] == 100 + (-1) % 3
