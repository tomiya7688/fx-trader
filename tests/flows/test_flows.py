"""実需の時刻の流れ(暦、約定の価格、分解、条件つきの建て方)のテストです。"""

import datetime as dt

import numpy as np

from fx_trader.flows import analyze, calendar, conditional, features, prices, windows

MIN = 60_000
DAY = 86_400_000


def utc_ms(*args) -> int:
    return int(dt.datetime(*args, tzinfo=dt.UTC).timestamp() * 1000)


def make_quotes(start_ms: int, minutes: int, spread: float = 0.02, seed: int = 0):
    rng = np.random.default_rng(seed)
    ts = start_ms + np.arange(minutes, dtype=np.int64) * MIN
    mid = 150.0 * np.exp(np.cumsum(rng.normal(0, 1e-5, minutes)))
    return prices.Quotes(ts, mid - spread / 2, mid + spread / 2)


# 祝日と週末に当たる五十日は、直前の営業日へ繰り上がります
def test_gotobi_moves_to_previous_japanese_business_day():
    days = calendar.gotobi_days(dt.date(2025, 5, 1), dt.date(2025, 5, 31))
    # 5月3日から6日は祝日と週末なので、5日の五十日は2日です
    assert dt.date(2025, 5, 2) in days
    assert dt.date(2025, 5, 5) not in days
    # 10日(土)は9日(金)です
    assert dt.date(2025, 5, 9) in days
    assert dt.date(2025, 5, 30) in days


def test_japan_business_days_skip_bank_holidays_at_new_year():
    days = calendar.business_days(dt.date(2024, 12, 27), dt.date(2025, 1, 7), "JP")
    assert days == [
        dt.date(2024, 12, 27),
        dt.date(2024, 12, 30),
        dt.date(2025, 1, 6),
        dt.date(2025, 1, 7),
    ]


def test_month_end_is_the_last_business_day():
    ends = calendar.month_end_days(dt.date(2025, 11, 1), dt.date(2025, 11, 30), "JP")
    assert ends == {dt.date(2025, 11, 28)}


# ロンドンの16時は、夏はUTCの15時、冬は16時です
def test_local_times_follow_summer_time():
    got = calendar.local_ms([dt.date(2025, 1, 15), dt.date(2025, 7, 15)], "16:00", "Europe/London")
    assert list(got) == [utc_ms(2025, 1, 15, 16), utc_ms(2025, 7, 15, 15)]


def test_lookup_returns_nan_when_the_minute_is_missing():
    q = prices.Quotes(
        np.array([0, MIN, 3 * MIN]), np.array([1.0, 2.0, 4.0]), np.array([1.1, 2.1, 4.1])
    )
    bid, ask = prices.lookup(q, np.array([MIN, 2 * MIN, 3 * MIN]))
    assert bid[0] == 2.0 and ask[2] == 4.1
    assert np.isnan(bid[1]) and np.isnan(ask[1])


# 買いは売値で建てて買値で閉じ、粗利 - 価格差 - 手数料 = 差し引き です
def test_trades_use_executable_prices_and_decompose():
    day = dt.date(2025, 3, 3)
    anchor = calendar.local_ms([day], "09:55", "Asia/Tokyo")[0]
    ts = np.array([anchor, anchor + 60 * MIN])
    q = prices.Quotes(ts, np.array([99.99, 100.99]), np.array([100.01, 101.01]))
    rule = windows.Rule("t", "09:55", "Asia/Tokyo", 0, 60, 1)
    t = windows.trades(q, rule, [day], fee_bp=0.2)
    assert t.gross[0] == np.float64((101.0 / 100.0 - 1) * 1e4)
    assert np.isclose(t.net[0], (100.99 / 100.01 - 1) * 1e4 - 0.4)
    assert np.isclose(t.gross[0] - t.spread[0] - t.fee[0], t.net[0])
    short = windows.trades(q, windows.Rule("s", "09:55", "Asia/Tokyo", 0, 60, -1), [day])
    assert np.isclose(short.net[0], (99.99 / 101.01 - 1) * 1e4)
    assert short.net[0] < short.gross[0] < 0


def test_delay_moves_the_entry_only():
    day = dt.date(2025, 3, 3)
    anchor = calendar.local_ms([day], "09:55", "Asia/Tokyo")[0]
    q = make_quotes(anchor - 10 * MIN, 200, spread=0.0)
    rule = windows.Rule("t", "09:55", "Asia/Tokyo", 0, 60, 1)
    late = windows.trades(q, rule, [day], delay_min=1)
    bid, _ = prices.lookup(q, np.array([anchor + MIN, anchor + 60 * MIN]))
    assert np.isclose(late.net[0], (bid[1] / bid[0] - 1) * 1e4)


def test_path_profile_is_zero_at_the_anchor():
    q = make_quotes(utc_ms(2025, 3, 3), 3000)
    anchors = np.array([utc_ms(2025, 3, 3, 6), utc_ms(2025, 3, 4, 6)])
    path = windows.path_profile(q, anchors, np.array([-60, 0, 60]))
    assert path.shape == (2, 3)
    assert np.allclose(path[:, 1], 0.0)


# 建てる前の値は、建てる時刻より後の価格を変えても変わりません
def test_entry_features_do_not_use_the_future():
    q = make_quotes(utc_ms(2025, 2, 1), 40 * 1440)
    entry = np.array([utc_ms(2025, 3, 3, 1), utc_ms(2025, 3, 5, 1)])
    before = features.entry_features(q, entry)
    # 約定する分の価格を変えても、条件の値は変わりません
    cut = np.searchsorted(q.ts, entry[0], side="left")
    changed = prices.Quotes(q.ts, q.bid.copy(), q.ask.copy())
    changed.bid[cut:] *= 1.05
    changed.ask[cut:] *= 1.05
    after = features.entry_features(changed, entry)
    assert before.keys() == after.keys()
    for name in before:
        assert np.allclose(before[name][0], after[name][0], equal_nan=True), name


def test_condition_table_takes_cuts_from_discovery_only():
    feature = np.concatenate([np.linspace(0, 1, 90), np.linspace(100, 200, 90)])
    net = np.ones(180)
    period = np.array(["a"] * 90 + ["b"] * 90)
    table = analyze.condition_table(feature, net, period, discovery="a", bins=3)
    assert table["cuts"][-1] < 1.0
    assert table["rows"][-1]["b"]["n"] == 90


def test_best_window_is_found_on_discovery():
    rng = np.random.default_rng(1)
    offsets = np.arange(-60, 121, 5)
    path = rng.normal(0, 0.3, (400, offsets.size)).cumsum(axis=1)
    # 基準の後30分で、毎日3bp下がる形を入れます
    path -= 3.0 * np.clip(offsets / 30, 0, 1)
    path -= path[:, [int(np.flatnonzero(offsets == 0)[0])]]
    best = analyze.best_window(path, offsets, np.ones(400, bool), min_len=15, max_len=60)
    assert best["side"] == -1
    assert -10 <= best["entry"] <= 5 and 20 <= best["exit"] <= 45


# 条件に本物の偏りがあれば、条件つきは負ける日を減らします
def test_walk_forward_learns_the_condition_without_future():
    rng = np.random.default_rng(2)
    n = 3000
    x = rng.normal(size=(n, 3))
    y = 2.0 * x[:, 0] + rng.normal(0, 5, n)
    days = np.arange(n, dtype=np.int64)
    pred = conditional.walk_forward(x, y, days, warm_days=700, step_days=90)
    assert np.isnan(pred[:600]).all()
    seen = np.isfinite(pred)
    assert y[seen & (pred > 0)].mean() > 1.0 > y[seen].mean() + 0.5
    y2 = y.copy()
    y2[2000:] = -y2[2000:]
    pred2 = conditional.walk_forward(x, y2, days, warm_days=700, step_days=90)
    assert np.allclose(pred[:2000], pred2[:2000], equal_nan=True)


def test_size_is_zero_for_losing_predictions_and_bounded():
    pred = np.array([np.nan, -1.0, 0.0, 0.5, 100.0])
    size = conditional.size_from_prediction(pred, scale=1.0, cap=2.0)
    assert list(size) == [0.0, 0.0, 0.0, 0.5, 2.0]


def test_summary_counts_active_days():
    days = np.array([1, 1, 2, 3])
    values = np.array([1.0, 1.0, -1.0, 0.0])
    s = analyze.summary(days, values)
    assert s["n"] == 4 and s["days"] == 3
    assert np.isclose(s["day_win"], 1 / 3)
    assert np.isclose(s["worst_day"], -1.0)


# 本体の特徴と仮想取引の合図の五十日も、祝日を見ます
def test_app_calendar_follows_japanese_holidays():
    from fx_trader.predict.features import calendar_flags
    from fx_trader.predict.series import Series
    from fx_trader.strategies.signals import generate_signals

    days = np.array([dt.date(2025, 5, 2), dt.date(2025, 5, 5)], dtype="datetime64[D]")
    gotobi, _, _ = calendar_flags(days.astype(np.int64))
    assert gotobi.tolist() == [True, False]
    start = utc_ms(2025, 4, 29)
    ts = start + np.arange(9 * 1440, dtype=np.int64) * MIN
    flat = np.full(ts.size, 150.0)
    series = Series(ts, flat, flat, flat, flat, np.full(ts.size, 0.01))
    fired = {
        dt.datetime.fromtimestamp((int(ts[i]) + MIN + 9 * 3_600_000) / 1000, dt.UTC).date()
        for i, _ in generate_signals("gotobi_open", series)
    }
    assert fired == {dt.date(2025, 4, 30), dt.date(2025, 5, 2)}
