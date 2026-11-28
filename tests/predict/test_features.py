from dataclasses import fields, replace
from datetime import UTC, datetime

import numpy as np
import pytest

from fx_trader.models import MINUTE_MS, to_ms
from fx_trader.predict.features import HISTORY_MS, build_features, subset
from fx_trader.predict.indicators import adx, atr
from fx_trader.predict.series import Series, resample

# 月曜日の0時(UTC)
START_MS = to_ms(datetime(2026, 3, 2, tzinfo=UTC))
BASE_NAMES = (
    "ret_5",
    "ret_15",
    "ret_60",
    "ma_cross",
    "macd_hist",
    "adx",
    "rsi",
    "stoch",
    "bollinger",
    "donchian",
    "atr_rate",
    "spread_rate",
    "hour_sin",
    "hour_cos",
    "dow_sin",
    "dow_cos",
)


def make_series(close, start_ms=START_MS, spread=0.02):
    close = np.asarray(close, dtype=np.float64)
    ts = start_ms + np.arange(len(close), dtype=np.int64) * MINUTE_MS
    open_ = np.concatenate((close[:1], close[:-1]))
    return Series(
        ts,
        open_,
        np.maximum(open_, close),
        np.minimum(open_, close),
        close,
        np.full(len(close), spread),
    )


def walk(count, seed=1, level=150.0):
    steps = np.random.default_rng(seed).normal(0.0, 0.02, count)
    return make_series(level + np.cumsum(steps))


def take(series, keep):
    return Series(*(getattr(series, field.name)[keep] for field in fields(Series)))


def drop(series, *positions):
    return take(series, np.delete(np.arange(len(series.ts_ms)), positions))


def column(features, name):
    return features.matrix[:, features.names.index(name)]


def window_minutes(step_min):
    # 34本の長い足か、60分の変化率に必要な61分の長い方
    return max(34 * step_min, 61)


def test_rows_are_at_step_times():
    series = walk(1000)
    features = build_features(series, step_min=5, others={})
    assert features.names == BASE_NAMES
    assert features.matrix.dtype == np.float32
    assert features.matrix.shape == (len(features.ts_ms), len(BASE_NAMES))
    assert features.ts_ms.dtype == np.int64
    # 予測の時刻は、使う最後の足が終わった時刻
    assert np.array_equal(features.ts_ms, series.ts_ms[features.index] + MINUTE_MS)
    first = START_MS + window_minutes(5) * MINUTE_MS
    expected = np.arange(first, START_MS + 1001 * MINUTE_MS, 5 * MINUTE_MS)
    assert np.array_equal(features.ts_ms, expected)
    assert np.isfinite(features.matrix).all()


@pytest.mark.parametrize("step_min", [1, 5, 15])
def test_no_future(step_min):
    series = walk(1500)
    other = walk(1500, seed=2)
    full = build_features(series, step_min=step_min, others={"EUR_JPY": other})
    cut = 1100
    changed = replace(
        series,
        **{
            name: np.where(
                np.arange(1500) >= cut, getattr(series, name) * 1.5, getattr(series, name)
            )
            for name in ("open", "high", "low", "close", "spread")
        },
    )
    changed_other = replace(other, close=np.where(np.arange(1500) >= cut, 1.0, other.close))
    after = build_features(changed, step_min=step_min, others={"EUR_JPY": changed_other})
    before = full.index < cut
    assert before.sum() > 10
    assert np.array_equal(full.matrix[before], after.matrix[after.index < cut])


@pytest.mark.parametrize("step_min", [5, 15])
def test_row_does_not_need_later_bars(step_min):
    series = walk(1500)
    full = build_features(series, step_min=step_min, others={})
    for row in (0, len(full.ts_ms) // 2, len(full.ts_ms) - 2):
        # その行の足で系列を打ち切っても、同じ行になる
        short = build_features(
            take(series, slice(0, full.index[row] + 1)), step_min=step_min, others={}
        )
        assert short.ts_ms[-1] == full.ts_ms[row]
        assert np.array_equal(short.matrix[-1], full.matrix[row])


# {
#   "責務": {
#     "test_one_missing_minute_removes_only_rows_that_need_it":
#       "1分の欠けは、必要な区間に含む行だけを除くことを確かめる"
#   },
#   "処理": ["欠けがある場合とない場合の行の時刻を比べる"],
#   "引数": {"step_min": "予測の時刻の間隔(分)"},
#   "戻り値": []
# }
@pytest.mark.parametrize("step_min", [1, 5, 15])
def test_one_missing_minute_removes_only_rows_that_need_it(step_min):
    series = walk(2000)
    gap = 1003
    gap_ms = int(series.ts_ms[gap])
    features = build_features(drop(series, gap), step_min=step_min, others={})
    full = build_features(series, step_min=step_min, others={})
    # 欠けの影響があるのは、直近の変化率の61分に欠けを含む時刻だけ
    lost = (full.ts_ms - 61 * MINUTE_MS <= gap_ms) & (gap_ms < full.ts_ms)
    assert lost.any()
    assert np.array_equal(features.ts_ms, full.ts_ms[~lost])


# {
#   "責務": {
#     "test_rows_need_enough_full_buckets_in_range":
#       "直前の51本分の時間に、そろう足が34本必要なことを確かめる"
#   },
#   "処理": ["指定のまとまりから1分ずつ抜いて、行の有無を調べる"],
#   "引数": {
#     "step_min": "予測の時刻の間隔(分)",
#     "bucket": "予測の時刻で終わるまとまりの番号",
#     "holes": "欠けを作るまとまりの、何本前かの一覧",
#     "kept": "行が残る場合はTrue"
#   },
#   "戻り値": []
# }
@pytest.mark.parametrize(("step_min", "bucket"), [(5, 300), (15, 100)])
@pytest.mark.parametrize(
    ("holes", "kept"),
    [
        # 何本前のまとまりから1分を抜くか。51本の範囲に34本そろえば行を作る
        (range(14, 31), True),
        (range(14, 32), False),
        # 範囲のすぐ外(51本前)の欠けは数えない。範囲の一番古い本(50本前)は数える
        ((*range(14, 31), 51), True),
        ((*range(14, 31), 50), False),
    ],
)
def test_rows_need_enough_full_buckets_in_range(step_min, bucket, holes, kept):
    series = walk(2000)
    positions = [(bucket - back) * step_min + 1 for back in holes]
    features = build_features(drop(series, *positions), step_min=step_min, others={})
    ts_ms = START_MS + (bucket + 1) * step_min * MINUTE_MS
    assert (ts_ms in features.ts_ms.tolist()) is kept


# {
#   "責務": {
#     "test_last_bucket_must_be_complete":
#       "予測の時刻で終わるまとまりに欠けがあれば行を作らないことを確かめる"
#   },
#   "処理": ["まとまりの最後と最初の分を抜いて調べる"],
#   "引数": {"step_min": "予測の時刻の間隔(分)"},
#   "戻り値": []
# }
@pytest.mark.parametrize("step_min", [5, 15])
def test_last_bucket_must_be_complete(step_min):
    series = walk(2000)
    ts_ms = START_MS + 100 * step_min * MINUTE_MS
    last = 100 * step_min - 1
    for position in (last, last - step_min + 1):
        features = build_features(drop(series, position), step_min=step_min, others={})
        assert ts_ms not in features.ts_ms.tolist()


# {
#   "責務": {"gapped": "ばらばらの欠けと、まとまった欠けがある足を作る"},
#   "処理": ["乱数で分を選び、指定の範囲も除く"],
#   "引数": {
#     "series": "1分足",
#     "seed": "乱数の種",
#     "share": "ばらばらに抜く割合",
#     "block": "まとめて抜く位置の範囲"
#   },
#   "戻り値": {"series": "欠けがある1分足"}
# }
def gapped(series, seed, share=0.01, block=slice(1700, 2000)):
    # ばらばらの欠けと、まとまった欠けを作る
    keep = np.random.default_rng(seed).random(len(series.ts_ms)) >= share
    keep[block] = False
    return take(series, keep)


# {
#   "責務": {
#     "test_no_future_with_gaps": "欠けがある足でも、後の足が前の行に影響しないことを確かめる"
#   },
#   "処理": ["後の足の値と欠け方を変えて、前の行を比べる", "行の足で打ち切って比べる"],
#   "引数": {"step_min": "予測の時刻の間隔(分)"},
#   "戻り値": []
# }
@pytest.mark.parametrize("step_min", [1, 5, 15])
def test_no_future_with_gaps(step_min):
    series, other = gapped(walk(4000), 3), gapped(walk(4000, seed=2), 4)
    full = build_features(series, step_min=step_min, others={"x": other})
    cut_ms = START_MS + 3000 * MINUTE_MS
    later = series.ts_ms >= cut_ms
    changed = replace(
        series,
        **{
            name: np.where(later, getattr(series, name) * 1.5, getattr(series, name))
            for name in ("open", "high", "low", "close", "spread")
        },
    )
    # 後の足は、値を変えるだけでなく、抜き方も変える
    changed = take(changed, ~later | (np.arange(len(later)) % 3 == 0))
    changed_other = take(other, other.ts_ms < cut_ms)
    after = build_features(changed, step_min=step_min, others={"x": changed_other})
    before = full.ts_ms <= cut_ms
    kept = after.ts_ms <= cut_ms
    assert before.sum() > 20
    assert np.array_equal(full.ts_ms[before], after.ts_ms[kept])
    assert np.array_equal(full.matrix[before], after.matrix[kept])
    # 各行は、その行の足で系列を打ち切っても同じ
    for row in np.flatnonzero(before)[:: max(int(before.sum()) // 5, 1)]:
        short = build_features(
            take(series, slice(0, full.index[row] + 1)), step_min=step_min, others={"x": other}
        )
        assert short.ts_ms[-1] == full.ts_ms[row]
        assert np.array_equal(short.matrix[-1], full.matrix[row])


# {
#   "責務": {
#     "test_indicators_use_only_complete_buckets":
#       "指標がそろうまとまりだけから計算されることを確かめる"
#   },
#   "処理": ["そろう足の指標と比べ、変化率の区間に欠けがないか調べる"],
#   "引数": {"step_min": "予測の時刻の間隔(分)"},
#   "戻り値": []
# }
@pytest.mark.parametrize("step_min", [5, 15])
def test_indicators_use_only_complete_buckets(step_min):
    series = gapped(walk(4000), 5, share=0.005)
    features = build_features(series, step_min=step_min, others={})
    assert len(features.ts_ms) > 50
    bars = resample(series, step_min)
    last = np.searchsorted(bars.ts_ms, features.ts_ms - step_min * MINUTE_MS)
    assert np.array_equal(bars.ts_ms[last], features.ts_ms - step_min * MINUTE_MS)
    strength = adx(bars.high, bars.low, bars.close, 14)[last] / 100
    np.testing.assert_allclose(column(features, "adx"), strength, rtol=1e-6)
    width = (atr(bars.high, bars.low, bars.close, 14) / bars.close)[last]
    np.testing.assert_allclose(column(features, "atr_rate"), width, rtol=1e-6)
    for minutes in (5, 15, 60):
        assert np.array_equal(
            series.ts_ms[features.index] - series.ts_ms[features.index - minutes],
            np.full(len(features.index), minutes * MINUTE_MS),
        )


def test_other_symbols():
    series = walk(600)
    other = walk(600, seed=2, level=1.1)
    # 予測の時刻の直前の足の位置。5分ごとなので、位置は5の倍数-1
    rows = {name: 299 + offset for name, offset in zip("abcd", (0, 50, 100, 150), strict=True)}
    holes = (
        rows["a"],  # 同じ時刻の足がない
        rows["b"] - 15,  # 15分前の足がない
        rows["c"] - 7,  # 途中の足がない
        rows["d"] - 16,  # 必要な区間より前の抜け
    )
    features = build_features(series, step_min=5, others={"EUR_USD": drop(other, *holes)})
    present = set(features.index.tolist())
    assert rows["a"] not in present
    assert rows["b"] not in present
    assert rows["c"] not in present
    assert rows["d"] in present
    assert features.names == (*BASE_NAMES, "ret_15_EUR_USD")
    row = features.index.tolist().index(rows["d"])
    expected = other.close[rows["d"]] / other.close[rows["d"] - 15] - 1
    assert column(features, "ret_15_EUR_USD")[row] == pytest.approx(expected, rel=1e-5)


def test_other_symbols_are_ordered_by_name():
    series = walk(400)
    first, second = walk(400, seed=2), walk(400, seed=3)
    features = build_features(series, step_min=5, others={"b": second, "a": first})
    assert features.names[-2:] == ("ret_15_a", "ret_15_b")
    last = features.index[-1]
    assert column(features, "ret_15_a")[-1] == pytest.approx(
        first.close[last] / first.close[last - 15] - 1, rel=1e-5
    )


@pytest.mark.parametrize("count", [0, 10])
def test_no_bars_of_another_symbol_gives_no_rows(count):
    features = build_features(walk(400), step_min=5, others={"x": walk(count)})
    assert features.matrix.shape == (0, len(BASE_NAMES) + 1)
    assert len(features.ts_ms) == len(features.index) == 0


@pytest.mark.parametrize("count", [0, 1, 169])
def test_short_series_gives_no_rows(count):
    features = build_features(walk(count), step_min=5, others={})
    assert features.matrix.shape == (0, len(BASE_NAMES))
    assert features.matrix.dtype == np.float32
    assert len(features.ts_ms) == len(features.index) == 0


def test_scale_free():
    series = walk(1500)
    other = walk(1500, seed=2)
    scaled = Series(series.ts_ms, *(getattr(series, f.name) * 100 for f in fields(Series)[1:]))
    small = build_features(series, step_min=5, others={"x": other})
    large = build_features(
        scaled, step_min=5, others={"x": replace(other, close=other.close * 100)}
    )
    assert np.array_equal(small.ts_ms, large.ts_ms)
    np.testing.assert_allclose(large.matrix, small.matrix, rtol=1e-4, atol=1e-5)


def test_values_from_price():
    series = walk(600)
    features = build_features(series, step_min=5, others={})
    index = features.index
    for minutes in (5, 15, 60):
        expected = series.close[index] / series.close[index - minutes] - 1
        np.testing.assert_allclose(column(features, f"ret_{minutes}"), expected, rtol=1e-5)
    np.testing.assert_allclose(
        column(features, "spread_rate"), series.spread[index] / series.close[index], rtol=1e-6
    )


@pytest.mark.parametrize("sign", [1, -1])
def test_vote_features_are_centered(sign):
    # 加速しながら一方向に動く価格
    t = np.arange(600, dtype=np.float64)
    features = build_features(make_series(150 + sign * 1e-5 * t**2), step_min=5, others={})
    for name in ("ma_cross", "macd_hist", "donchian", "ret_15", "rsi", "stoch", "bollinger"):
        assert (sign * column(features, name) > 0).all(), name
    for name in ("rsi", "stoch", "donchian"):
        assert (sign * column(features, name) > 0.2).all(), name
        assert (np.abs(column(features, name)) <= 0.5).all(), name


def test_flat_prices():
    features = build_features(make_series(np.full(600, 150.0), spread=0.0), step_min=5, others={})
    assert len(features.ts_ms) > 0
    assert np.isfinite(features.matrix).all()
    for name in BASE_NAMES[:12]:
        assert (column(features, name) == 0).all(), name


def test_long_flat_after_moves_stays_small():
    moving = walk(500).close
    close = np.concatenate((moving, np.full(2000, moving[-1])))
    features = build_features(make_series(close), step_min=1, others={})
    flat = features.index >= 1500
    assert np.isfinite(features.matrix).all()
    for name in ("ma_cross", "macd_hist"):
        assert (np.abs(column(features, name)[flat]) < 1e-3).all(), name


def test_time_features_use_japan_time():
    # 3月2日(月)の15時(UTC)は、日本時間の3月3日(火)の0時
    series = walk(1000)
    features = build_features(series, step_min=5, others={})
    for hours, hour, weekday in ((9, 18, 0), (15, 0, 1)):
        row = features.ts_ms.tolist().index(START_MS + hours * 3_600_000)
        assert column(features, "hour_sin")[row] == pytest.approx(
            np.sin(2 * np.pi * hour / 24), abs=1e-6
        )
        assert column(features, "hour_cos")[row] == pytest.approx(
            np.cos(2 * np.pi * hour / 24), abs=1e-6
        )
        assert column(features, "dow_sin")[row] == pytest.approx(
            np.sin(2 * np.pi * weekday / 7), abs=1e-6
        )
        assert column(features, "dow_cos")[row] == pytest.approx(
            np.cos(2 * np.pi * weekday / 7), abs=1e-6
        )


def test_strength_and_range_columns():
    series = walk(1500)
    features = build_features(series, step_min=5, others={})
    bars = resample(series, 5)
    last = np.searchsorted(bars.ts_ms, features.ts_ms - 5 * MINUTE_MS)
    strength = adx(bars.high, bars.low, bars.close, 14)[last] / 100
    np.testing.assert_allclose(column(features, "adx"), strength, rtol=1e-6)
    width = (atr(bars.high, bars.low, bars.close, 14) / bars.close)[last]
    np.testing.assert_allclose(column(features, "atr_rate"), width, rtol=1e-6)


@pytest.mark.parametrize("step_min", [5, 15])
def test_history_is_enough_for_the_same_values(step_min):
    series = walk(20 * 1440)
    full = build_features(series, step_min=step_min, others={})
    recent = series.ts_ms >= full.ts_ms[-1] - HISTORY_MS
    short = build_features(take(series, recent), step_min=step_min, others={})
    np.testing.assert_allclose(short.matrix[-1], full.matrix[-1], rtol=1e-6, atol=1e-7)


# {
#   "責務": {
#     "test_history_is_enough_with_gaps":
#       "欠けがあっても、予測で読む履歴の長さで同じ値になることを確かめる"
#   },
#   "処理": ["全期間と履歴の期間の、最後の行を比べる"],
#   "引数": {"step_min": "予測の時刻の間隔(分)"},
#   "戻り値": []
# }
@pytest.mark.parametrize("step_min", [5, 15])
def test_history_is_enough_with_gaps(step_min):
    # 週末にあたる2日の欠けと、ばらばらの欠けがあっても、同じ値になる
    series = gapped(walk(20 * 1440), 6, share=0.003, block=slice(14 * 1440, 16 * 1440))
    full = build_features(series, step_min=step_min, others={})
    recent = series.ts_ms >= full.ts_ms[-1] - HISTORY_MS
    short = build_features(take(series, recent), step_min=step_min, others={})
    assert short.ts_ms[-1] == full.ts_ms[-1]
    np.testing.assert_allclose(short.matrix[-1], full.matrix[-1], rtol=1e-6, atol=1e-7)


def test_subset_keeps_the_masked_rows():
    features = build_features(walk(1000), step_min=5, others={})
    mask = np.arange(len(features.ts_ms)) % 3 == 0
    part = subset(features, mask)
    assert part.names == features.names
    assert np.array_equal(part.ts_ms, features.ts_ms[mask])
    assert np.array_equal(part.matrix, features.matrix[mask])
    assert np.array_equal(part.index, features.index[mask])
    assert part.matrix.dtype == np.float32
