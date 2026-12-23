"""SB4の再測定(scripts/research/sb4_remeasure.py)のテスト。

設計: docs/verification/20261223-sb4-remeasure.md
"""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from fx_trader.predict.scoreboard import Predictions

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "research" / "sb4_remeasure.py"
spec = importlib.util.spec_from_file_location("sb4_remeasure", SCRIPT)
sr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sr)

HOUR = 3_600_000
DAY = 24 * HOUR
T0 = 1_640_995_200_000  # 2022-01-01 00:00 UTC（ミリ秒）


def make(ts, p_up, size, close, cost, change, overlap=4, symbols=None):
    # 予想の行を作る。使わない列は同じ長さの0で埋める。銘柄は省くと全部 USD_JPY。
    n = len(ts)
    zeros = np.zeros(n)
    return Predictions(
        ts_ms=np.asarray(ts, dtype=np.int64),
        symbol=np.array(symbols if symbols is not None else ["USD_JPY"] * n),
        change=np.asarray(change, dtype=float),
        close=np.asarray(close, dtype=float),
        spread=zeros,
        p_up=np.asarray(p_up, dtype=float),
        size=np.asarray(size, dtype=float),
        low=zeros,
        high=zeros,
        base_size=zeros,
        cost=np.asarray(cost, dtype=float),
        overlap=overlap,
    )


def test_selects_rows_by_edge_over_cost_ratio_and_cut_off():
    # 期待値 = |2p-1| * size / close。p=0.75なら|2p-1|=0.5。費用は1e-4(1bp)。
    # 行0: 期待値 4e-4 = 4倍。行1: 1.5e-4 = 1.5倍。行2: 0.5e-4 = 0.5倍(費用に届かない)。
    # 行3: 4倍だが cut_ms と同じか後(保留)なので選ばない。
    p = make(
        ts=[T0, T0 + HOUR, T0 + 2 * HOUR, T0 + 3 * HOUR],
        p_up=[0.75, 0.75, 0.75, 0.75],
        size=[8e-4, 3e-4, 1e-4, 8e-4],
        close=[1.0, 1.0, 1.0, 1.0],
        cost=[1e-4] * 4,
        change=[0.0] * 4,
    )
    cut = T0 + 2 * HOUR
    assert sr.select_mask(p, 1, cut).tolist() == [True, True, False, False]
    assert sr.select_mask(p, 2, cut).tolist() == [True, False, False, False]
    assert sr.select_mask(p, 3, cut).tolist() == [True, False, False, False]
    assert sr.select_mask(p, 5, cut).tolist() == [False, False, False, False]


def test_trade_net_is_gross_minus_cost_and_sign_follows_p_up():
    # 行0は上がると買い(+)、行1は下がると売り(-)で、正しく当たる。
    p = make(
        ts=[T0, T0 + HOUR],
        p_up=[0.8, 0.2],
        size=[0.001, 0.001],
        close=[1.0, 1.0],
        cost=[2e-4, 2e-4],
        change=[0.001, -0.001],
    )
    mask = np.array([True, True])
    t = sr.trades(p, mask)
    assert t["gross_bp"].tolist() == pytest.approx([10.0, 10.0])
    assert t["cost_bp"].tolist() == pytest.approx([2.0, 2.0])
    assert t["net_bp"].tolist() == pytest.approx([8.0, 8.0])


def test_yen_uses_capital_and_divides_by_overlap():
    # 1取引の費用の後が+10bp、元手10万円、同時の数4なら、1取引は 10万円 × 10/1e4 ÷ 4 = 25円。
    p = make(ts=[T0], p_up=[0.9], size=[0.001], close=[1.0], cost=[0.0], change=[0.001])
    t = sr.trades(p, np.array([True]))
    got = sr.period_stats(t, split_ms=T0 + DAY, capital_jpy=100_000)
    assert got["all"]["n"] == 1
    assert got["all"]["yen"] == pytest.approx(25.0)


def test_yen_splits_each_day_across_symbols_then_divides_by_overlap():
    # 同時刻の5組が各+10bp。日の和50bpを銘柄数5で割って10bp、
    # 10万円 × 10bp ÷ 1e4 ÷ 同時の数4 = 25円。
    symbols = ["EUR_JPY", "GBP_JPY", "AUD_JPY", "USD_JPY", "EUR_USD"]
    p = make(
        ts=[T0] * 5,
        p_up=[0.9] * 5,
        size=[0.001] * 5,
        close=[1.0] * 5,
        cost=[0.0] * 5,
        change=[0.001] * 5,
        symbols=symbols,
    )
    t = sr.trades(p, np.array([True] * 5))
    assert t["net_bp"].tolist() == pytest.approx([10.0] * 5)
    got = sr.period_stats(t, split_ms=T0 + DAY, capital_jpy=100_000)
    assert got["all"]["yen"] == pytest.approx(25.0)


def test_days_without_trades_count_as_zero_in_the_block_bootstrap():
    # 3取引日のうち真ん中の日は取引が無い。日の一覧は全取引日(3日)で、空の日は和0・件数0。
    day_a, day_b, day_c = T0, T0 + 2 * DAY, T0 + 4 * DAY
    all_ts = [day_a, day_b, day_c]
    p = make(
        ts=[day_a, day_c],
        p_up=[0.9, 0.9],
        size=[0.001, 0.001],
        close=[1.0, 1.0],
        cost=[0.0, 0.0],
        change=[0.001, 0.001],
    )
    t = sr.trades(p, np.array([True, True]))
    got = sr.period_stats(t, split_ms=T0 - DAY, capital_jpy=100_000, all_ts=np.asarray(all_ts))
    assert got["all"]["days"] == 3
    sums, counts = sr.aligned_day_sums(
        np.unique(sr.FX_CRYPTO_RULE.trading_day(np.asarray(all_ts))),
        sr.FX_CRYPTO_RULE.trading_day(np.asarray([day_a, day_c])),
        np.array([10.0, 10.0]),
    )
    assert sums.tolist() == pytest.approx([10.0, 0.0, 10.0])
    assert counts.tolist() == pytest.approx([1.0, 0.0, 1.0])


def test_split_puts_rows_before_and_after_cut_in_separate_periods():
    ts = [T0 - DAY, T0 + DAY]
    p = make(
        ts=ts,
        p_up=[0.9, 0.9],
        size=[0.001, 0.001],
        close=[1.0, 1.0],
        cost=[0.0, 0.0],
        change=[0.0005, -0.0005],
    )
    t = sr.trades(p, np.array([True, True]))
    got = sr.period_stats(t, split_ms=T0, capital_jpy=100_000)
    assert got["early"]["n"] == 1
    assert got["late"]["n"] == 1
    assert got["early"]["gross_bp"] == pytest.approx(5.0)
    assert got["late"]["gross_bp"] == pytest.approx(-5.0)


def test_block_interval_is_tight_for_constant_days_and_brackets_mean():
    sums = np.full(40, 10.0)
    counts = np.ones(40)
    low, high = sr.block_interval(sums, counts, block=5, reps=200, seed=1)
    assert low == pytest.approx(10.0)
    assert high == pytest.approx(10.0)
    rng = np.random.default_rng(0)
    noisy_sums = rng.normal(0.0, 1.0, 200)
    low, high = sr.block_interval(noisy_sums, np.ones(200), block=5, reps=500, seed=2)
    assert low < 0.0 < high


def test_block_interval_is_deterministic_for_a_seed():
    sums = np.arange(30, dtype=float)
    counts = np.ones(30)
    first = sr.block_interval(sums, counts, block=5, reps=300, seed=7)
    second = sr.block_interval(sums, counts, block=5, reps=300, seed=7)
    assert first == second


@pytest.mark.parametrize(
    ("early", "late", "late_low", "late_net", "expected"),
    [
        (0.9, -0.7, -1.0, -1.6, "調整不足の疑い"),
        (-0.5, -0.7, -1.0, -1.6, "関係ない"),
        (0.2, 1.5, 0.4, -0.8, "他の要因に負けている"),
        (0.2, 0.3, -0.2, -0.6, "効果が小さい"),
        (0.2, 1.5, 0.4, 0.2, "分からない"),
    ],
)
def test_classify_follows_the_pre_registered_order(early, late, late_low, late_net, expected):
    assert sr.classify(early, late, late_low, late_net) == expected
