# {
#   "責務": {"test_carry": "キャリー戦略の測定を、合成の価格で確かめる"}
# }
from dataclasses import replace
from datetime import date

import numpy as np
import pytest

from fx_trader.predict import carry
from fx_trader.predict.carry_command import merge_swaps, parse_swap_overrides
from fx_trader.predict.config import CarryConfig, ConfigError, carry_config

_DAY = 86_400_000
# 小さい窓の設定。最初の判定は位置 first_index になる
CONFIG = CarryConfig(
    leverage=2.0,
    margin_yen=100000.0,
    assumed_spread_rate=0.0,
    vol_window=5,
    vol_lookback=30,
    vol_min_history=10,
    vol_quantile=0.8,
    trend_window=8,
)


# {
#   "責務": {"_walk": "乱歩の終値を、連続した日の番号とともに作る"},
#   "引数": {"count": "日数", "seed": "乱数の種", "drift": "1日の平均の対数収益率"},
#   "戻り値": {"series": "(日の番号, 終値)"}
# }
def _walk(count: int, seed: int = 1, drift: float = 0.0, sigma: float = 0.004):
    rng = np.random.default_rng(seed)
    close = 100.0 * np.exp(np.cumsum(drift + sigma * rng.standard_normal(count)))
    return np.arange(18000, 18000 + count, dtype=np.int64), close


# {
#   "責務": {"_run": "1銘柄の模擬を、スプレッド0で行う"},
#   "引数": {"close": "終値", "days": "日の番号", "swaps": "(買い, 売り)", "strategy": "戦略"},
#   "戻り値": {"rows": "simulateの行"}
# }
def _run(days, close, swaps=(0.05, -0.05), strategy="always", config=CONFIG):
    rows = carry.simulate(
        days,
        {"AAA_JPY": close},
        {"AAA_JPY": np.zeros(len(days))},
        {"AAA_JPY": swaps},
        strategy,
        config,
    )
    assert rows is not None
    return rows


def test_swap_accrual_matches_rate_and_leverage():
    days, _ = _walk(60)
    flat = np.full(60, 100.0)
    rows = _run(days, flat, swaps=(0.0365, -0.0365))
    # 価格が動かないので、損益はスワップだけ。1日 = 倍率2 × 0.0365 ÷ 365
    assert rows["price"].sum() == pytest.approx(0.0)
    assert rows["swap"][0] == pytest.approx(2.0 * 0.0365 / 365)
    count = len(rows["days"])
    assert rows["swap"].sum() == pytest.approx(count * 2.0 * 0.0365 / 365)


def test_swap_uses_calendar_days_over_gaps():
    days = np.array([0, 1, 2, 3, 6, 7, 8, 9, 10, 13, 14, 15, 16, 17, 20], dtype=np.int64)
    config = replace(CONFIG, vol_window=2, vol_min_history=2, trend_window=2)
    close = np.full(len(days), 100.0)
    rows = _run(days, close, swaps=(0.0365, 0.0), config=config)
    start = carry.first_index(config)
    elapsed = np.diff(days)[start:]
    assert rows["swap"] == pytest.approx(2.0 * 0.0365 * elapsed / 365)


def test_short_side_is_chosen_when_it_earns():
    days, close = _walk(60, drift=-0.001)
    rows = _run(days, close, swaps=(-0.04, 0.03))
    # 売りが受け取る側。下げ相場の売りは価格でも儲かる
    assert rows["price"].sum() > 0
    assert rows["swap"].sum() > 0
    assert carry.carry_side(-0.04, 0.03) == (-1, 0.03)
    assert carry.carry_side(-0.04, -0.01) is None


def test_no_eligible_pair_returns_none():
    days, close = _walk(60)
    rows = carry.simulate(
        days, {"A": close}, {"A": np.zeros(60)}, {"A": (-0.01, -0.02)}, "always", CONFIG
    )
    assert rows is None


def test_spread_cost_on_entry_and_exit():
    days, _ = _walk(40)
    close = np.full(40, 100.0)
    rows = carry.simulate(
        days, {"A": close}, {"A": np.full(40, 0.0002)}, {"A": (0.01, 0.0)}, "always", CONFIG
    )
    assert rows is not None
    # 建てる時と最後の決済で、それぞれ 倍率2 × 0.0002 ÷ 2
    assert rows["cost"].sum() == pytest.approx(2 * 2.0 * 0.0001)
    assert rows["cost"][0] == pytest.approx(2.0 * 0.0001)


def test_flags_do_not_look_ahead():
    days, close = _walk(200, seed=3)
    changed = close.copy()
    changed[120:] *= np.linspace(1.0, 3.0, 80)
    for strategy in carry.STRATEGIES:
        before = carry.active_flags(close, strategy, CONFIG)
        after = carry.active_flags(changed, strategy, CONFIG)
        assert np.array_equal(before[:120], after[:120]), strategy


def test_simulated_rows_do_not_change_when_future_changes():
    days, close = _walk(200, seed=4)
    changed = close.copy()
    changed[150:] *= 2.0
    base = _run(days, close, strategy="vol_trend_filter")
    other = _run(days, changed, strategy="vol_trend_filter")
    # 日149から150への収益から変わる。それより前の行は同じ
    cut = int(np.searchsorted(base["days"], days[150]))
    for key in ("price", "swap", "cost"):
        assert np.array_equal(base[key][:cut], other[key][:cut]), key


def test_vol_filter_goes_flat_after_vol_spike():
    days, close = _walk(150, seed=5, sigma=0.002)
    spiky = close.copy()
    # 100日目から急に荒れる
    rng = np.random.default_rng(9)
    spiky[100:] = spiky[99] * np.exp(np.cumsum(0.05 * rng.standard_normal(50)))
    always = carry.active_flags(spiky, "always", CONFIG)
    filtered = carry.active_flags(spiky, "vol_filter", CONFIG)
    assert always[110:].all()
    assert not filtered[103:115].all()
    assert (filtered <= always).all()


def test_trend_guard_flat_below_moving_average():
    close = np.concatenate([np.linspace(100, 120, 60), np.linspace(120, 90, 40)])
    config = replace(CONFIG, vol_min_history=2)
    vol_only = carry.active_flags(close, "vol_filter", config)
    both = carry.active_flags(close, "vol_trend_filter", config)
    ma = carry.moving_average(close, config.trend_window)
    assert (both <= vol_only).all()
    assert not both[95]
    assert close[95] < ma[95]


def test_break_even_swap_zeroes_net():
    days, close = _walk(300, seed=6, drift=-0.0004)
    rows = carry.simulate(
        days, {"A": close}, {"A": np.full(300, 0.0004)}, {"A": (0.03, -0.03)}, "always", CONFIG
    )
    assert rows is not None
    price, cost, exposure = (float(rows[key].sum()) for key in ("price", "cost", "exposure"))
    rate = carry.break_even_swap(price, cost, exposure)
    assert rate is not None
    assert price + rate * exposure - cost == pytest.approx(0.0)
    # 価格が負けているので、必要な年率は正
    assert rate > 0
    assert carry.break_even_swap(1.0, 0.0, 0.0) is None


def test_split_halves_has_no_gap_or_overlap():
    days, close = _walk(120)
    rows = _run(days, close)
    first_end = int(rows["days"][40])
    early, late = carry.split_halves(rows, first_end)
    assert early["days"][-1] == first_end
    assert late["days"][0] == first_end + 1
    assert len(early["days"]) + len(late["days"]) == len(rows["days"])
    both = carry.period_stats(rows, 100000.0)["net_yen"]
    parts = (
        carry.period_stats(early, 100000.0)["net_yen"]
        + carry.period_stats(late, 100000.0)["net_yen"]
    )
    assert both == pytest.approx(parts)


def test_period_stats_splits_price_and_swap_yen():
    days, close = _walk(100, seed=2)
    rows = _run(days, close)
    stats = carry.period_stats(rows, 100000.0)
    assert stats["net_yen"] == pytest.approx(
        stats["price_yen"] + stats["swap_yen"] - stats["cost_yen"]
    )
    assert stats["days"] == len(rows["days"])
    assert 0 <= stats["win_day_ratio"] <= 1
    assert stats["max_drawdown"] >= 0
    table = carry.yearly_table(rows, 100000.0)
    assert sum(row["net_yen"] for row in table) == pytest.approx(stats["net_yen"])


def test_daily_rollover_is_jst_7():
    # UTC 21:59 は前の取引日、22:00 は次の取引日
    midnight = 20000 * _DAY
    ts = np.array([midnight + 21 * 3_600_000 + 59 * 60_000, midnight + 22 * 3_600_000])
    days, close, spread = carry.daily_from_minutes(ts, np.array([1.0, 2.0]), np.array([0.1, 0.3]))
    assert days.tolist() == [20000, 20001]
    assert close.tolist() == [1.0, 2.0]
    assert spread.tolist() == pytest.approx([0.1, 0.3])


def test_boundary_excludes_incomplete_day():
    days = np.array([100, 101, 102])
    # 日101は、翌日の日本時間7時(UTC 22時)に終わる
    end_of_101 = 102 * _DAY - 2 * 3_600_000
    assert carry.complete_days_mask(days, end_of_101).tolist() == [True, True, False]
    assert carry.complete_days_mask(days, end_of_101 - 1).tolist() == [True, False, False]


def test_evaluate_counts_trials_and_judges():
    days, close = _walk(400, seed=7, drift=0.0003)
    result = carry.evaluate(
        days,
        {"A": close},
        {"A": np.zeros(400)},
        {"A": (0.05, -0.05)},
        CONFIG,
        first_end=int(days[200]),
        alpha=0.05,
        correction="bonferroni",
        win_ratio_min=0.5,
    )
    assert result["trials"] == 3
    # 試した数3のボンフェローニの水準 1-0.05/3 は約2.13
    assert result["t_min"] == pytest.approx(2.1280, abs=1e-3)
    assert set(result["strategies"]) == set(carry.STRATEGIES)
    verdict = result["strategies"]["always"]["verdict"]
    assert set(verdict) == {"both_halves_positive", "t_ok", "money_ok", "win_day_ok"}
    # 同じ設定で、試した数を足すと下限は上がる
    more = carry.evaluate(
        days, {"A": close}, {"A": np.zeros(400)}, {"A": (0.05, -0.05)}, CONFIG,
        int(days[200]), 0.05, "bonferroni", 0.5, extra_trials=5,
    )  # fmt: skip
    assert more["t_min"] > result["t_min"]


def test_day_conversion_roundtrip():
    assert carry.day_to_text(carry.day_of(date(2018, 12, 31))) == "2018-12-31"
    assert carry.day_of(date(1970, 1, 2)) == 1


def test_parse_swap_overrides():
    assert parse_swap_overrides(["AUD_JPY=0.03"]) == {"AUD_JPY": {"long": 0.03, "short": -0.03}}
    assert parse_swap_overrides(["USD_JPY=0.04:-0.06"])["USD_JPY"] == {
        "long": 0.04,
        "short": -0.06,
    }
    for bad in ("AUD_JPY", "AUD_JPY=x", "AUD_JPY=2.0", "=0.1"):
        with pytest.raises(ValueError):
            parse_swap_overrides([bad])
    merged = merge_swaps({"A": {"long": 0.1, "short": 0.0}}, {"A": {"long": 0.2, "short": 0.0}})
    assert merged == {"A": (0.2, 0.0)}


def test_carry_config_validation():
    assert carry_config({}).verified is False
    assert carry_config({"swap_annual": {"AUD_JPY": {"long": 0.03, "short": -0.04}}}).swap_annual
    bads = [
        {"verified": 1},
        {"leverage": 0},
        {"vol_quantile": 0.2},
        {"unknown": 1},
        {"swap_annual": {"A": {"long": 0.1}}},
        {"first_half_end": {"fxcm": "x"}},
    ]
    for bad in bads:
        with pytest.raises(ConfigError):
            carry_config(bad)


# {
#   "責務": {"test_rate_swaps_use_previous_month": "金利差のスワップが、前の月の値と取り分で作られることを確かめる"},
#   "処理": [
#     "2つの月の値を持つ金利を作る",
#     "2月の日は1月の値、3月の日は2月の値を使う",
#     "買いはA−B−取り分、売りはB−A−取り分"
#   ],
#   "引数": {},
#   "戻り値": []
# }
def test_rate_swaps_use_previous_month():
    months = np.array([carry.day_of(date(2020, m, 1)) for m in (1, 2, 3)])
    rates = {"AAA": (months, np.array([0.05, 0.03, 0.01])), "JPY": (months, np.zeros(3))}
    days = np.array([carry.day_of(date(2020, 2, 10)), carry.day_of(date(2020, 3, 10))])
    long, short = carry.rate_swaps(days, rates, ["AAA_JPY"], 0.005)["AAA_JPY"]
    np.testing.assert_allclose(long, [0.05 - 0.005, 0.03 - 0.005])
    np.testing.assert_allclose(short, [-0.05 - 0.005, -0.03 - 0.005])
    with pytest.raises(ValueError):
        carry.rate_swaps(days, rates, ["AAA_USD"], 0.005)
    with pytest.raises(ValueError):
        early = np.array([carry.day_of(date(2020, 1, 10))])
        carry.rate_swaps(early, rates, ["AAA_JPY"], 0.005)


# {
#   "責務": {"test_time_varying_side_flips_and_pays_twice": "日ごとのスワップで、向きが変わる日に2回分の費用を払うことを確かめる"},
#   "処理": [
#     "前半は買い、後半は売りが受け取れるスワップの配列を作る",
#     "向きが変わった日の費用が、建てる時の2倍になる",
#     "どちらも0以下の日は建てない"
#   ],
#   "引数": {},
#   "戻り値": []
# }
def test_time_varying_side_flips_and_pays_twice():
    count = 60
    days, _ = _walk(count)
    close = np.full(count, 100.0)
    long = np.where(np.arange(count) < 40, 0.02, -0.03)
    short = -long - 0.01
    rows = carry.simulate(
        days, {"A": close}, {"A": np.full(count, 0.0002)}, {"A": (long, short)}, "always", CONFIG
    )
    assert rows is not None
    start = carry.first_index(CONFIG)
    flip = 40 - start
    assert rows["cost"][0] == pytest.approx(2.0 * 0.0001)
    assert rows["cost"][flip] == pytest.approx(2 * 2.0 * 0.0001)
    # 売りの年率(0.02)を受け取る
    assert rows["swap"][flip + 1] == pytest.approx(2.0 * 0.02 / 365)
    none = carry.simulate(
        days,
        {"A": close},
        {"A": np.zeros(count)},
        {"A": (np.zeros(count), np.zeros(count))},
        "always",
        CONFIG,
    )
    assert none is None
