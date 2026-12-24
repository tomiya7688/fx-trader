# {
#   "責務": {"テスト": "流れの向きに乗る取引の模擬を確かめる。次の足の始値で建てること、未来の足を書き換えても前の取引が変わらないこと、費用が引かれること、元手を超えて建てないことを見る"},
#   "補足": [
#     "合成データだけを使い、実データ（2026-08-29以降を含む価格）は読みません",
#     "乱数は種を固定して、結果を再現できるようにします"
#   ]
# }
import numpy as np
import pytest

from fx_trader.predict.trend_duration import TrendConfig, direction_and_age, trend_state
from fx_trader.predict.trend_trade import (
    MS_PER_HOUR,
    Pool,
    block_interval,
    completed_pool,
    holds_for_symbol,
    simulate_symbol,
    with_costs,
)

CFG = TrendConfig(lag=4, scale_window=8, horizon=3, rho=0.5, band=0.25, min_ref=1, cap=50)
T0 = 1_700_000_000_000


# {
#   "責務": {"_times": "1時間ごとの時刻(ms)の配列を作る"},
#   "引数": {"n": "本数"},
#   "戻り値": {"times": "ms の配列"}
# }
def _times(n):
    return T0 + MS_PER_HOUR * np.arange(n, dtype=np.int64)


# {
#   "責務": {"_path": "種を固定した乱歩の価格の始値と終値を作る（始値は前の終値の近く）"},
#   "引数": {"n": "本数", "seed": "乱数の種", "sigma": "1本の変化の大きさ"},
#   "戻り値": {"open": "始値の配列", "close": "終値の配列"}
# }
def _path(n, seed=1, sigma=0.01):
    rng = np.random.default_rng(seed)
    steps = rng.normal(0.0, sigma, size=n)
    close = 100.0 * np.exp(np.cumsum(steps))
    open_ = np.concatenate(([100.0], close[:-1])) * np.exp(rng.normal(0, sigma / 10, size=n))
    return open_, close


# {
#   "責務": {"_run": "1銘柄の模擬を、判断の向きと保有の本数を与えて1回実行する"},
#   "処理": ["向きと経過を出し、基準で保有を決め、建てて決済する"],
#   "引数": {"open_": "始値", "close": "終値", "t_ms": "時刻", "arm": "腕の名前", "limit": "読む最後の足の次の足の番号", "min_units": "最小注文の単位"},
#   "戻り値": {"trades": "取引の列", "hold": "判断時点ごとの保有の本数"}
# }
def _run(open_, close, t_ms, arm, limit, pool, min_units=None):
    direction, age = direction_and_age(close, CFG)
    hold = holds_for_symbol(direction, age, t_ms, pool, arm, fixed_bars=5)
    trades = simulate_symbol(
        "SYM", open_, t_ms, direction, hold, limit=limit, notional=10_000.0, min_units=min_units
    )
    return trades, hold


# {
#   "責務": {"test_entry_uses_next_open": "判断は閉じた足まで、建ては次の足の始値、決済は建てた足から H 本後の始値になることを確かめる"},
#   "処理": ["階段の価格で向きを出し、固定の保有で取引を作り、建値と決済値を検査する"],
#   "引数": [],
#   "戻り値": []
# }
def test_entry_uses_next_open_and_fixed_exit():
    n = 60
    close = np.concatenate([np.linspace(100, 110, 30), np.linspace(110, 100, 30)])
    open_ = np.concatenate(([close[0]], close[:-1]))
    t_ms = _times(n)
    direction, _ = direction_and_age(close, CFG)
    hold = np.where(direction != 0, 3.0, np.nan)
    trades = simulate_symbol("SYM", open_, t_ms, direction, hold, limit=n, notional=1.0)
    assert trades, "取引が1件も建たない"
    tr = trades[0]
    t_decide = tr.entry - 1
    assert direction[t_decide] != 0
    assert tr.entry == t_decide + 1
    assert tr.entry_price == open_[tr.entry]
    assert tr.exit == tr.entry + 3
    assert tr.exit_price == open_[tr.exit]
    assert tr.hold == 3
    assert tr.side == direction[t_decide]


# {
#   "責務": {"test_future_bars_do_not_change_earlier_trades": "未来の足を書き換えても、決済が書き換え点より前の取引は変わらないことを確かめる"},
#   "処理": ["元の価格で取引を作り、後半の価格を乱数で変えて作り直し、前の取引を比べる"],
#   "引数": [],
#   "戻り値": []
# }
def test_future_bars_do_not_change_earlier_trades():
    n = 400
    cut = 250
    open_, close = _path(n, seed=3)
    t_ms = _times(n)
    closes = {"A": close, "B": _path(n, seed=4)[1]}
    times = {"A": t_ms, "B": t_ms}
    pool = completed_pool(closes, times, CFG)
    trades1, _ = _run(open_, close, t_ms, "age", n, pool)

    close2 = close.copy()
    open2 = open_.copy()
    rng = np.random.default_rng(99)
    close2[cut:] = close2[cut:] * np.exp(rng.normal(0, 0.05, size=n - cut))
    open2[cut:] = open2[cut:] * np.exp(rng.normal(0, 0.05, size=n - cut))
    closes2 = {"A": close2, "B": closes["B"]}
    pool2 = completed_pool(closes2, times, CFG)
    trades2, _ = _run(open2, close2, t_ms, "age", n, pool2)

    early1 = [t for t in trades1 if t.exit < cut]
    early2 = [t for t in trades2 if t.exit < cut]
    assert early1, "比べる取引が無い"
    assert [(t.entry, t.exit, t.side, t.hold) for t in early1] == [
        (t.entry, t.exit, t.side, t.hold) for t in early2
    ]
    assert [t.entry_price for t in early1] == [t.entry_price for t in early2]
    assert [t.exit_price for t in early1] == [t.exit_price for t in early2]


# {
#   "責務": {"test_costs_are_subtracted": "費用の往復(bp)が、円の損益から引かれることを確かめる"},
#   "処理": ["同じ取引に10bpの費用を付け、円の損益が粗い損益から費用を引いた値になるか見る"],
#   "引数": [],
#   "戻り値": []
# }
def test_costs_are_subtracted():
    n = 60
    open_, close = _path(n, seed=5)
    t_ms = _times(n)
    direction, _ = direction_and_age(close, CFG)
    hold = np.where(direction != 0, 4.0, np.nan)
    trades = simulate_symbol("SYM", open_, t_ms, direction, hold, limit=n, notional=10_000.0)
    assert trades
    costed = with_costs(trades, [10.0] * len(trades))
    for raw, c in zip(trades, costed, strict=True):
        assert c.cost_jpy == pytest.approx(10_000.0 * 10.0 / 1e4)
        assert c.net_jpy == pytest.approx(c.gross_jpy - c.cost_jpy)
        assert c.gross_jpy == pytest.approx(
            raw.side * 10_000.0 * np.log(raw.exit_price / raw.entry_price)
        )


# {
#   "責務": {"test_never_exceeds_capital": "同じ銘柄は決済まで建て直さず、銘柄ごとの均等割りの枠で、同時の建玉が元手を超えないことを確かめる"},
#   "処理": ["9銘柄で取引を作り、各時刻の建玉の合計と銘柄ごとの重なりを数える"],
#   "引数": [],
#   "戻り値": []
# }
def test_never_exceeds_capital():
    n = 300
    capital = 100_000.0
    slots = 9
    notional = capital / slots
    t_ms = _times(n)
    all_trades = []
    closes = {}
    for k in range(slots):
        open_, close = _path(n, seed=10 + k)
        closes[f"S{k}"] = close
        direction, _ = direction_and_age(close, CFG)
        hold = np.where(direction != 0, 7.0, np.nan)
        all_trades += simulate_symbol(
            f"S{k}", open_, t_ms, direction, hold, limit=n, notional=notional
        )
    assert len(all_trades) > 20
    exposure = np.zeros(n + 2)
    for tr in all_trades:
        exposure[tr.entry : tr.exit] += tr.notional
    assert exposure.max() <= capital + 1e-6
    for k in range(slots):
        mine = sorted((t for t in all_trades if t.symbol == f"S{k}"), key=lambda t: t.entry)
        for a, b in zip(mine, mine[1:], strict=False):
            assert b.entry >= a.exit, "決済より前に同じ銘柄を建て直している"


# {
#   "責務": {"test_no_trade_without_baseline": "基準が無い（NaN）時は建てず、最小注文に届かない時も建てないことを確かめる"},
#   "処理": ["保有を全部 NaN にして取引が0件になること、最小注文を極端に大きくして0件になることを見る"],
#   "引数": [],
#   "戻り値": []
# }
def test_no_trade_without_baseline_or_min_units():
    n = 80
    open_, close = _path(n, seed=7)
    t_ms = _times(n)
    direction, _ = direction_and_age(close, CFG)
    nan_hold = np.full(n, np.nan)
    assert simulate_symbol("SYM", open_, t_ms, direction, nan_hold, limit=n, notional=1.0) == []
    hold = np.where(direction != 0, 3.0, np.nan)
    assert (
        simulate_symbol("SYM", open_, t_ms, direction, hold, limit=n, notional=1.0, min_units=(1e9))
        == []
    )


# {
#   "責務": {"test_exit_beyond_limit_is_not_booked": "読む範囲の外の足で決済になる取引を作らないことを確かめる"},
#   "処理": ["読む最後を決済より前に置き、取引が出ないか、出た取引の決済が範囲内か見る"],
#   "引数": [],
#   "戻り値": []
# }
def test_exit_beyond_limit_is_not_booked():
    n = 60
    open_, close = _path(n, seed=8)
    t_ms = _times(n)
    direction, _ = direction_and_age(close, CFG)
    hold = np.where(direction != 0, 5.0, np.nan)
    trades = simulate_symbol("SYM", open_, t_ms, direction, hold, limit=30, notional=1.0)
    assert all(t.exit < 30 for t in trades)


# {
#   "責務": {"test_baseline_is_causal": "判断時点の基準が、その時刻より後に終わった流れを使わないことを確かめる"},
#   "処理": ["同じ時刻の基準を、後の足を書き換えた系列と比べる"],
#   "引数": [],
#   "戻り値": []
# }
def test_baseline_is_causal():
    n = 300
    t_ms = _times(n)
    _, close = _path(n, seed=12)
    closes = {"A": close, "B": _path(n, seed=13)[1]}
    times = {"A": t_ms, "B": t_ms}
    p1 = completed_pool(closes, times, CFG)
    close2 = close.copy()
    close2[200:] = close2[200:] * 3.0
    p2 = completed_pool({"A": close2, "B": closes["B"]}, times, CFG)
    for t in range(0, 200, 7):
        assert p1.median_all(t_ms[t]) == p2.median_all(t_ms[t]) or (
            np.isnan(p1.median_all(t_ms[t])) and np.isnan(p2.median_all(t_ms[t]))
        )
        assert p1.median_age(t_ms[t], 2) == p2.median_age(t_ms[t], 2) or (
            np.isnan(p1.median_age(t_ms[t], 2)) and np.isnan(p2.median_age(t_ms[t], 2))
        )


# {
#   "責務": {"test_block_interval_mean": "時間ブロックの再標本化の点推定が、差の平均と一致することを確かめる"},
#   "処理": ["差の列と区間を作り、平均と区間の順序を見る"],
#   "引数": [],
#   "戻り値": []
# }
def test_block_interval_mean_and_order():
    diff = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    block = np.array([0, 0, 1, 1, 2, 2])
    out = block_interval(diff, block, n=500, seed=1, alpha=0.05)
    assert out["mean"] == pytest.approx(3.5)
    assert out["lower"] <= out["mean"] <= out["upper"]


# {
#   "責務": {"test_direction_and_age_match_trend_state": "全体の列から出した向きと経過が、判断時点ごとの trend_state と一致することを確かめる"},
#   "処理": ["ランダムな価格で数時点を選び、両方の出力を比べる"],
#   "引数": [],
#   "戻り値": []
# }
def test_direction_and_age_match_trend_state():
    _, close = _path(200, seed=21)
    direction, age = direction_and_age(close, CFG)
    for t in (10, 57, 120, 199):
        st = trend_state(close, t, CFG)
        assert direction[t] == st.direction
        assert age[t] == st.age


def test_pool_median_helpers_on_small_example():
    pool = Pool(np.array([10, 20, 30], dtype=np.int64), np.array([4, 6, 10]))
    assert pool.median_all(5) != pool.median_all(5)  # NaN: まだ完了した流れが無い
    assert pool.median_all(20) == 5.0
    assert pool.median_age(30, 5) == pytest.approx(np.median([1.0, 5.0]))
