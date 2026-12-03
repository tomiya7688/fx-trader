# 指値の約定と効き(integration/limit_fill.py)のテスト。合成の約定の列で、手計算の値と一致するかを見る
import numpy as np

from fx_trader.integration.limit_fill import (
    EntryTable,
    causal_entries,
    effective_bp,
    entry_table,
    exit_index,
    forward_entries,
    limit_filled,
)


def _tape():
    # 0秒: 買い主導 100円。10秒: 売り主導 99.97(-3bp)。60秒: 買い主導 100.30(+30bp)。200秒: 売り主導 100.20。
    t = np.array([0.0, 10.0, 60.0, 200.0, 201.0])
    p = np.array([100.0, 99.97, 100.30, 100.20, 100.20])
    q = np.array([10.0, 5.0, 10.0, 10.0, 10.0])
    buy = np.array([True, False, True, False, False])
    return t, p, q, buy


def test_forward_entry_and_exit():
    t, p, _, buy = _tape()
    assert forward_entries(t, p, buy, 25.0, 60.0).tolist() == [0]
    assert exit_index(t, buy, 0, 180.0) == 3


def test_causal_entry_uses_only_the_past():
    t, p, _, buy = _tape()
    # 60秒の時点で、過去60秒(0秒の100円)に対し+30bpなので入る。0秒の入りは過去が無く入らない
    assert causal_entries(t, p, buy, 25.0, 60.0).tolist() == [2]


def test_limit_fill_by_quantity_passed():
    t, p, q, buy = _tape()
    # 買い指値は 100×(1-2bp)=99.98 。10秒の売り(99.97)は指値以下で数量5
    ok, limit = limit_filled(t, p, q, buy, 0, 400.0, 2.0, 60.0)  # 400円÷99.98=約4 ≤ 5
    assert ok and abs(limit - 99.98) < 1e-9
    assert not limit_filled(t, p, q, buy, 0, 600.0, 2.0, 60.0)[0]  # 数量6 > 5
    assert not limit_filled(t, p, q, buy, 0, 400.0, 4.0, 60.0)[0]  # 指値99.96に届かない
    assert not limit_filled(t, p, q, buy, 0, 400.0, 2.0, 5.0)[0]  # 窓の外


def test_effective_bp_adverse_selection_and_unfilled_zero():
    t, p, q, buy = _tape()
    tab = entry_table(t, p, q, buy, np.array([0]), [400.0], [2.0, 4.0], 180.0, 1.0, 60.0)
    assert tab.fill[0, 0, 0] and not tab.fill[0, 1, 0]
    ef = effective_bp(tab, [2.0, 4.0], 10.0)
    # k=2: 約定した1件が全件なので逆選択は0。効き=10+2-出の滑り(出200.のみ1件で滑り0)
    assert abs(ef["limit_filled"][0, 0] - 12.0) < 1e-6
    assert ef["fill_rate"][1, 0] == 0.0 and ef["limit_all"][1, 0] == 0.0
    # 成行: 10 - 往復の滑り(約定列が足りる小さい建玉なので0)
    assert abs(ef["market"][0] - 10.0) < 1e-6


def test_adverse_selection_negative_when_fills_lose():
    ret = np.array([20.0, 20.0, -10.0, -10.0])
    fill = np.zeros((4, 1, 1), bool)
    fill[2:, 0, 0] = True  # 約定は逆行した件だけ
    tab = EntryTable(ret, np.zeros((4, 1)), np.zeros((4, 1)), fill, np.zeros((4, 1)))
    ef = effective_bp(tab, [1.0], 10.0)
    assert abs(ef["adv"][0, 0] - (-10.0 - 5.0)) < 1e-9
    assert abs(ef["limit_filled"][0, 0] - (10.0 + 1.0 - 15.0)) < 1e-9
    assert abs(ef["limit_all"][0, 0] - 0.5 * (-4.0)) < 1e-9
