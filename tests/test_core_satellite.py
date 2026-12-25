"""核と衛星(core_satellite)の部品のテスト。

確かめること:
- 後の行を変えても、それより前の約定と口座の値は変わらない（未来を使わない）
- 現金は負にならず、初日の元手を超えて買わない
- 最小数量に届かない買付は建てず件数に数え、現金は残す
- 持つ分は期末まで売らない。売る分は利益の目標に達した翌日の寄りで売る
- 売った後は、売値から下落の翌日の寄りで現金の全部を買い戻す
- 日の損益の合計は、期末の口座の値から投入を引いた額と一致する
"""

from __future__ import annotations

import datetime as dt

import numpy as np

from fx_trader.predict.core_satellite import simulate_core_satellite

# 2024-01-01 から始める。日の番号は 1970-01-01 からの日数
DAY0 = (dt.date(2024, 1, 1) - dt.date(1970, 1, 1)).days


def _days(n: int) -> np.ndarray:
    return np.arange(DAY0, DAY0 + n, dtype=np.int64)


def _run(opens, closes, **kw):
    opens = np.asarray(opens, dtype=float)
    closes = np.asarray(closes, dtype=float)
    kw.setdefault("slot", 1000.0)
    kw.setdefault("cost", 0.0)
    kw.setdefault("unit", 1.0)
    kw.setdefault("hold_frac", 0.0)
    return simulate_core_satellite(_days(len(opens)), opens, closes, **kw)


def test_no_lookahead_changing_later_rows_keeps_earlier_values():
    base_o = [100.0, 101.0, 102.0, 103.0, 104.0, 105.0]
    base_c = [100.0, 110.0, 108.0, 90.0, 95.0, 120.0]
    a = _run(base_o, base_c, hold_frac=0.5, target=0.10, dip=0.10)
    alt_o = base_o[:4] + [50.0, 500.0]
    alt_c = base_c[:4] + [10.0, 900.0]
    b = _run(alt_o, alt_c, hold_frac=0.5, target=0.10, dip=0.10)
    # 日 0..3 の口座の値と損益は、後の行に依らない
    assert np.allclose(a.value[:4], b.value[:4])
    assert np.allclose(a.pnl[:4], b.pnl[:4])


def test_cash_never_negative_and_no_more_than_slot_is_spent():
    r = _run(
        [100.0, 100.0, 100.0, 80.0, 80.0],
        [100.0, 110.0, 95.0, 85.0, 120.0],
        hold_frac=0.0,
        target=0.10,
        dip=0.10,
    )
    assert r.cash_min >= 0.0
    # 売る分の買付額（費用込み）は、元手と売った代金の合計を超えない
    spent = sum(f[2] * f[3] for f in r.fills if f[1] in ("buy_trade", "rebuy"))
    proceeds = sum(f[2] * f[3] for f in r.fills if f[1] == "sell")
    assert spent <= 1000.0 + proceeds + 1e-9


def test_below_minimum_unit_is_counted_and_cash_kept():
    # 元手1000円で、寄値1500円の最小数量1株は買えない
    r = _run([1500.0, 1500.0], [1500.0, 1500.0], slot=1000.0, unit=1.0, hold_frac=0.0)
    assert r.buys == 0
    assert r.buy_failed == 1
    assert r.sells == 0
    assert np.allclose(r.value, 1000.0)


def test_hold_part_below_unit_is_counted_and_returns_to_trade():
    # 持つ分(50%=500円)では1株(1000円)に届かない。持つ分は0、残りの1000円は売る分へ回る
    r = _run(
        [1000.0, 1000.0, 1000.0], [1000.0, 1000.0, 1000.0], slot=1000.0, unit=1.0, hold_frac=0.5
    )
    assert r.hold_failed == 1
    assert r.hold_units == 0.0
    assert r.buys == 1


def test_hold_part_is_never_sold():
    # 持つ分(100株)は、目標に達して売る分が売られても残る
    opens = [10.0, 10.0, 12.0, 12.0, 12.0]
    closes = [10.0, 13.0, 12.0, 12.0, 12.0]
    r = _run(opens, closes, slot=2000.0, unit=1.0, hold_frac=0.5, target=0.20, dip=0.10)
    assert r.hold_units == 100.0
    assert r.sells >= 1
    # 売る分の全部が売られた後も、持つ分(100株)は残っている
    qty_trade_after = [f for f in r.fills if f[1] == "sell"]
    assert all(f[2] <= 100.0 for f in qty_trade_after)


def test_target_sells_next_open():
    # 日1の引け 110 は、平均 100 に対して +10%（費用0）。翌日（日2）の寄り 111 で売る
    opens = [100.0, 100.0, 111.0, 111.0]
    closes = [100.0, 110.0, 111.0, 111.0]
    r = _run(opens, closes, slot=1000.0, unit=1.0, hold_frac=0.0, target=0.10, dip=0.10)
    sells = [f for f in r.fills if f[1] == "sell"]
    assert len(sells) == 1
    assert sells[0][0] == 2
    assert sells[0][3] == 111.0


def test_rebuy_after_dip_from_sale_price_at_next_open():
    # 日2で 111 の寄りで売る（基準価格 111）。日2の引け 99 は 111×(1−10%)=99.9 以下なので、
    # 日3の寄り 98 で現金の全部を買い戻す
    opens = [100.0, 100.0, 111.0, 98.0, 98.0]
    closes = [100.0, 110.0, 99.0, 98.0, 98.0]
    r = _run(opens, closes, slot=1000.0, unit=1.0, hold_frac=0.0, target=0.10, dip=0.10)
    kinds = [(f[0], f[1]) for f in r.fills]
    assert (2, "sell") in kinds
    rebuys = [f for f in r.fills if f[1] == "rebuy"]
    assert len(rebuys) == 1
    assert rebuys[0][0] == 3
    assert rebuys[0][3] == 98.0
    # 買い戻しの株数は、売った現金（10株×111円＝1110円）で買える整数株
    assert rebuys[0][2] == float(int(1110.0 // 98.0))


def test_rebuy_failure_is_counted_once_and_stops():
    # 売った現金が1株の寄値に届かない時は、買えない件数を1とし、以後は買わない
    opens = [100.0, 100.0, 111.0, 2000.0, 2000.0, 400.0]
    closes = [100.0, 110.0, 99.0, 400.0, 300.0, 300.0]
    r = _run(opens, closes, slot=1000.0, unit=1.0, hold_frac=0.0, target=0.10, dip=0.10)
    assert r.buy_failed == 1
    assert [f for f in r.fills if f[1] == "rebuy"] == []


def test_pnl_sums_to_final_minus_invested():
    opens = [100.0, 102.0, 105.0, 99.0, 104.0, 110.0]
    closes = [101.0, 108.0, 97.0, 103.0, 109.0, 112.0]
    r = _run(opens, closes, slot=1000.0, cost=0.002, unit=1.0, hold_frac=0.5, target=0.05, dip=0.05)
    assert np.isclose(r.pnl.sum(), r.final_value - r.invested)
