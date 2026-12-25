"""押し目買い・保有の模擬（fx_trader.predict.dipbuy_hold）と事前登録の検査。

確かめること:
- 買いの条件は、判断する日より前の値だけで決まる（後の行を変えても前の条件・約定が変わらない）
- 条件が成り立つ日の翌日の寄りで買う。売りは判断の翌日の寄りで約定する
- 同じ銘柄の次の買いは、前の買いの日から min_gap_days 日以上あと
- 現金は負にならず、買付は最小数量の整数倍、届かない回は「買えなかった回」に数える
- 窓の開始より前には建てない
- 1分足から日足を作る時、日の境は設定の時差（日本時間7時＝UTC22時）
- 事前登録の値（版の数、比べる相手、クラス）と accumulate.toml の暗号資産の値が一致する
"""

from __future__ import annotations

import tomllib
from pathlib import Path

import numpy as np
import pytest

from fx_trader.predict.dipbuy_hold import (
    daily_from_minutes,
    dip_signal,
    simulate_dipbuy,
)

REPO = Path(__file__).resolve().parents[1]
DAY_MS = 86_400_000


def _flat_series(n: int, price: float = 100.0):
    days = np.arange(n, dtype=np.int64) + 20000
    arr = np.full(n, price, dtype=float)
    return days, arr.copy(), arr.copy(), arr.copy()


# 事前の条件: 前日の引けが直近N日の高値の最大から D 以上下
def test_signal_uses_only_days_before_t():
    days, highs, closes, _ = _flat_series(30)
    base = dip_signal(days, highs, closes, lookback=5, drop=0.3)
    # 日10以降の高値・終値を大きく変えても、日10より前の判定は変わらない
    highs2 = highs.copy()
    closes2 = closes.copy()
    highs2[10:] = 1000.0
    closes2[10:] = 1.0
    changed = dip_signal(days, highs2, closes2, lookback=5, drop=0.3)
    assert np.array_equal(base[:11], changed[:11])


def test_signal_fires_on_the_day_after_the_drop():
    days, highs, closes, _ = _flat_series(12)
    closes[7] = 60.0  # 日7の引け（高値100から40%下）
    sig = dip_signal(days, highs, closes, lookback=5, drop=0.3)
    # 日8の判定は、日7の引けで決まる（日8の寄りで買う）
    assert sig[8]
    assert not sig[7]


def test_signal_threshold_is_inclusive_and_window_excludes_today():
    days, highs, closes, _ = _flat_series(10)
    closes[5] = 70.0  # 高値100 × (1−0.3) = 70 ちょうど
    sig = dip_signal(days, highs, closes, lookback=3, drop=0.3)
    assert sig[6]
    # 窓は日t−N から t−1。日t自身の高値は入らない（高値を日6に大きく置いても日6の判定は変わらない）
    highs2 = highs.copy()
    highs2[6] = 500.0
    sig2 = dip_signal(days, highs2, closes, lookback=3, drop=0.3)
    assert sig2[6]


def test_signal_needs_full_contiguous_window():
    days, highs, closes, _ = _flat_series(10)
    closes[:] = 10.0
    days = days.copy()
    days[3:] += 1  # 日の番号に欠けがある（日2と日3の間に1日無い）
    sig = dip_signal(days, highs, closes, lookback=3, drop=0.3)
    # 日の番号が飛ぶ窓（日4・日5の判定）は買わない。欠けの前の窓は連続しているので買える
    assert sig[3]
    assert not sig[4]
    assert not sig[5]
    assert sig[6]
    # 履歴が N 日に満たない日は買わない（慣らし）
    assert not sig[:3].any()


def test_buy_at_next_open_and_sell_at_next_open():
    n = 20
    days, highs, closes, opens = _flat_series(n)
    closes[4] = 60.0  # 日4の引けで条件成立 → 日5の寄りで買う
    sig = dip_signal(days, highs, closes, lookback=3, drop=0.3)
    opens[5] = 50.0  # 日5の寄り（買値）
    # 日5の寄りの後、引けの上昇で +50% 超 → 判断は日10の引け、売りは日11の寄り
    closes[5:10] = 60.0
    closes[10] = 200.0
    opens[11] = 180.0
    run = simulate_dipbuy(
        days,
        opens,
        closes,
        sig,
        slot=10_000.0,
        cost=0.0,
        unit=0.0001,
        target=0.5,
        buy_fraction=0.1,
        min_gap_days=7,
    )
    kinds = [(f[0], f[1]) for f in run.fills]
    assert kinds[0] == (5, "buy")
    assert run.fills[0][3] == 50.0
    assert (11, "sell") in kinds
    sell = [f for f in run.fills if f[1] == "sell"][0]
    assert sell[3] == 180.0


def test_gap_between_buys_is_at_least_min_gap_days():
    n = 40
    days, highs, closes, opens = _flat_series(n)
    closes[:] = 50.0  # 常に条件成立（高値100から50%下）
    sig = dip_signal(days, highs, closes, lookback=3, drop=0.3)
    run = simulate_dipbuy(
        days,
        opens,
        closes,
        sig,
        slot=100_000.0,
        cost=0.0,
        unit=0.0001,
        target=None,
        buy_fraction=0.1,
        min_gap_days=7,
    )
    buy_days = [f[0] for f in run.fills if f[1] == "buy"]
    assert len(buy_days) >= 2
    gaps = np.diff(buy_days)
    assert (gaps >= 7).all()


def test_cash_never_negative_and_buy_is_multiple_of_unit():
    n = 30
    days, highs, closes, opens = _flat_series(n)
    closes[:] = 50.0
    opens[:] = 100.0
    sig = dip_signal(days, highs, closes, lookback=3, drop=0.3)
    run = simulate_dipbuy(
        days,
        opens,
        closes,
        sig,
        slot=5_000.0,
        cost=0.001,
        unit=0.01,
        target=None,
        buy_fraction=0.1,
        min_gap_days=1,
    )
    cash = [f[4] for f in run.fills]
    assert all(c >= -1e-9 for c in cash)
    for f in run.fills:
        if f[1] == "buy":
            assert f[2] / 0.01 == pytest.approx(round(f[2] / 0.01), abs=1e-9)


def test_first_buy_is_one_tenth_of_slot_floored_to_unit():
    n = 10
    days, highs, closes, opens = _flat_series(n)
    closes[:] = 50.0
    opens[:] = 100.0
    sig = dip_signal(days, highs, closes, lookback=3, drop=0.3)
    run = simulate_dipbuy(
        days,
        opens,
        closes,
        sig,
        slot=10_000.0,
        cost=0.0,
        unit=1.0,
        target=None,
        buy_fraction=0.1,
        min_gap_days=7,
    )
    first = [f for f in run.fills if f[1] == "buy"][0]
    # 枠1万円の1/10 = 1000円 ÷ 100円 = 10単位（整数）
    assert first[2] == pytest.approx(10.0)


def test_failed_buy_is_counted_and_not_filled():
    n = 10
    days, highs, closes, opens = _flat_series(n)
    closes[:] = 50.0
    opens[:] = 1000.0
    sig = dip_signal(days, highs, closes, lookback=3, drop=0.3)
    run = simulate_dipbuy(
        days,
        opens,
        closes,
        sig,
        slot=500.0,
        cost=0.0,
        unit=1.0,
        target=None,
        buy_fraction=0.1,
        min_gap_days=1,
    )
    assert run.buys == 0
    assert run.buy_failed >= 1
    assert run.fills == []


def test_no_action_before_start_and_value_is_slot_at_start():
    n = 30
    days, highs, closes, opens = _flat_series(n)
    closes[:] = 50.0
    sig = dip_signal(days, highs, closes, lookback=3, drop=0.3)
    run = simulate_dipbuy(
        days,
        opens,
        closes,
        sig,
        slot=10_000.0,
        cost=0.0,
        unit=1.0,
        target=None,
        buy_fraction=0.1,
        min_gap_days=7,
        start=10,
        end=20,
    )
    assert all(f[0] >= 10 and f[0] < 20 for f in run.fills)
    assert np.all(run.value[:10] == 0.0)
    assert np.all(run.value[20:] == 0.0)
    assert run.pnl.sum() == pytest.approx(run.net)


def test_future_rows_do_not_change_earlier_fills_and_values():
    n = 40
    days, highs, closes, opens = _flat_series(n)
    rng = np.random.default_rng(1)
    closes[:] = 100.0 + rng.normal(0, 10, n)
    highs[:] = closes + 5.0
    opens[:] = closes
    sig_a = dip_signal(days, highs, closes, lookback=5, drop=0.1)
    run_a = simulate_dipbuy(
        days,
        opens,
        closes,
        sig_a,
        slot=10_000.0,
        cost=0.001,
        unit=0.01,
        target=0.05,
        buy_fraction=0.1,
        min_gap_days=7,
    )
    k = 20
    closes2, highs2, opens2 = closes.copy(), highs.copy(), opens.copy()
    closes2[k:] *= 0.1
    highs2[k:] *= 0.1
    opens2[k:] *= 0.1
    sig_b = dip_signal(days, highs2, closes2, lookback=5, drop=0.1)
    run_b = simulate_dipbuy(
        days,
        opens2,
        closes2,
        sig_b,
        slot=10_000.0,
        cost=0.001,
        unit=0.01,
        target=0.05,
        buy_fraction=0.1,
        min_gap_days=7,
    )
    # 日20より前の口座の値と、日20より前の約定は変わらない
    assert np.array_equal(run_a.value[:k], run_b.value[:k])
    early_a = [f for f in run_a.fills if f[0] < k]
    early_b = [f for f in run_b.fills if f[0] < k]
    assert early_a == early_b


def test_daily_from_minutes_uses_shifted_day_boundary():
    # 日本時間7時（UTC22時）で日が替わる。UTC21:59 と UTC22:00 は別の日
    base = 20000 * DAY_MS
    t = np.array([base + 21 * 3_600_000 + 59 * 60_000, base + 22 * 3_600_000], dtype=np.int64)
    o = np.array([10.0, 20.0])
    h = np.array([11.0, 25.0])
    c = np.array([10.5, 22.0])
    shift = 2 * 3_600_000
    days, dop, dhi, dcl = daily_from_minutes(t, o, h, c, shift)
    assert len(days) == 2
    assert dop.tolist() == [10.0, 20.0]
    assert dhi.tolist() == [11.0, 25.0]
    assert dcl.tolist() == [10.5, 22.0]


def test_daily_high_is_max_and_close_is_last_within_day():
    base = 20000 * DAY_MS + 3 * 3_600_000  # 日の境の後
    t = base + np.arange(4, dtype=np.int64) * 60_000
    o = np.array([1.0, 2.0, 3.0, 4.0])
    h = np.array([5.0, 9.0, 7.0, 6.0])
    c = np.array([1.5, 2.5, 3.5, 4.5])
    days, dop, dhi, dcl = daily_from_minutes(t, o, h, c, 2 * 3_600_000)
    assert len(days) == 1
    assert dop[0] == 1.0
    assert dhi[0] == 9.0
    assert dcl[0] == 4.5


def test_pre_registration_matches_accumulate_crypto_costs():
    # 版2は現物の保存キー。銘柄名の末尾（_JPY）を除けば、費用・最小数量の値は accumulate.toml と同じ
    dip = tomllib.loads((REPO / "config" / "dipbuy_hold.toml").read_text(encoding="utf-8"))
    acc = tomllib.loads((REPO / "config" / "accumulate.toml").read_text(encoding="utf-8"))
    dc = dip["markets"]["crypto"]
    ac = acc["markets"]["crypto"]
    assert dip["version"] == 2 and dip["replaces_version"] == 1
    assert dc["fee_per_side_bp"] == ac["fee_per_side_bp"]
    assert dc["assumed_spread_bp"] == ac["assumed_spread_bp"]
    assert [x.removesuffix("_JPY") for x in ac["symbols"]] == dc["symbols"]
    for key in ("spread_bp", "min_units"):
        assert {k.removesuffix("_JPY"): v for k, v in ac[key].items()} == dc[key], key
    assert dip["end"] == acc["end"]
    assert dip["capital_jpy"] == acc["capital_jpy"]
    assert dip["crypto_day_shift_hours"] == acc["crypto_day_shift_hours"]
    # 版の数 = 押しの窓 × 押しの幅 × 目標 = 8、比べる相手 2
    versions = len(dip["lookbacks"]) * len(dip["drops"]) * len(dip["targets"])
    assert versions == dip["measure"]["sell_versions"] == 8
    assert dip["measure"]["comparisons"] == 2
    assert dip["compare_freq"] == "monthly"
