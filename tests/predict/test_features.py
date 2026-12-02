import json
from dataclasses import fields, replace
from datetime import UTC, date, datetime

import numpy as np
import pytest
from features_v2_fixture import FIXTURE, fixture_inputs

from fx_trader.models import MINUTE_MS, to_ms
from fx_trader.predict import features as features_module
from fx_trader.predict.features import (
    FEATURE_GROUPS,
    FEATURE_VERSION,
    HISTORY_MS,
    build_features,
    calendar_flags,
    feature_names,
    subset,
)
from fx_trader.predict.indicators import adx, atr
from fx_trader.predict.series import Series, resample

# 月曜日の0時(UTC)
START_MS = to_ms(datetime(2026, 3, 2, tzinfo=UTC))
HOUR_MS = 3_600_000
DAY_MS = 24 * HOUR_MS
# macroは外部市場の系列が要るので、この試験の対象に含めない(tests/predict/test_macro_features.py)
# dailyは21日分の完了した日が要るので、短い合成の系列の試験からは外し、専用の試験で確かめる
ALL_GROUPS = tuple(group for group in FEATURE_GROUPS if group not in ("macro", "daily"))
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


# {
#   "責務": {
#     "test_history_is_enough_for_the_same_values":
#       "予測で読む履歴の長さで、最後の行が同じ値になることを確かめる"
#   },
#   "処理": ["全期間と履歴の期間の、最後の行を比べる"],
#   "引数": {"step_min": "予測の時刻の間隔(分)"},
#   "戻り値": []
# }
@pytest.mark.parametrize("step_min", [5, 15])
def test_history_is_enough_for_the_same_values(step_min):
    series = walk(50 * 1440)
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
    series = gapped(walk(50 * 1440), 6, share=0.003, block=slice(44 * 1440, 46 * 1440))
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


# {
#   "責務": {"segments": "指定の区間の分だけに足がある、乱歩の1分足を作る"},
#   "処理": ["区間ごとの時刻を並べ、続けて動く価格を割り当てる"],
#   "引数": {"spans": "(最初の足の開始, 足の数)の昇順の並び", "seed": "乱数の種"},
#   "戻り値": {"series": "1分足"}
# }
def segments(*spans, seed=7):
    ts = np.concatenate(
        [start + np.arange(count, dtype=np.int64) * MINUTE_MS for start, count in spans]
    )
    return replace(walk(len(ts), seed=seed), ts_ms=ts)


# {
#   "責務": {"day_start": "2026年3月の取引日が始まる時刻(日本時間7時)を返す"},
#   "処理": ["日付の0時(UTC)の2時間前にする"],
#   "引数": {"day": "3月の日"},
#   "戻り値": {"start_ms": "UTCエポックミリ秒"}
# }
def day_start(day):
    return to_ms(datetime(2026, 3, day, tzinfo=UTC)) - 2 * HOUR_MS


# {
#   "責務": {"jst": "2026年3月の日本時間をUTCエポックミリ秒にする"},
#   "処理": ["同じ値のUTCから9時間を引く"],
#   "引数": {"day": "日", "hour": "時", "minute": "分"},
#   "戻り値": {"ts_ms": "UTCエポックミリ秒"}
# }
def jst(day, hour, minute=0):
    return to_ms(datetime(2026, 3, day, hour, minute, tzinfo=UTC)) - 9 * HOUR_MS


# {
#   "責務": {"hour_atr": "テストの側で、各時刻までに終わった60分の足のATRを求める"},
#   "処理": ["そろう60分の足にまとめ、時刻までに終わった最後の足の値を選ぶ"],
#   "引数": {"series": "1分足", "ts_ms": "予測の時刻"},
#   "戻り値": {"atr": "時刻ごとの値"}
# }
def hour_atr(series, ts_ms):
    bars = resample(series, 60)
    last = np.searchsorted(bars.ts_ms + HOUR_MS, ts_ms, side="right") - 1
    assert (last >= 13).all()
    return atr(bars.high, bars.low, bars.close, 14)[last]


# {
#   "責務": {"day_rows": "指定の期間の足を選ぶ条件を返す"},
#   "処理": ["開始以後で終了より前の足を選ぶ"],
#   "引数": {"series": "1分足", "start_ms": "開始", "end_ms": "終了(含まない)"},
#   "戻り値": {"mask": "足ごとのbool"}
# }
def day_rows(series, start_ms, end_ms):
    return (series.ts_ms >= start_ms) & (series.ts_ms < end_ms)


# {
#   "責務": {
#     "test_feature_groups_match_the_design":
#       "特徴の版、履歴の長さ、群の列が設計と同じことを確かめる"
#   },
#   "処理": ["定数を設計の表と比べる"],
#   "引数": {},
#   "戻り値": []
# }
def test_feature_groups_match_the_design():
    assert FEATURE_VERSION == 5
    assert HISTORY_MS == 40 * DAY_MS
    assert list(FEATURE_GROUPS.items()) == [
        ("trend", ("ret_240", "ret_1440", "vol_ratio")),
        (
            "levels",
            ("prev_high", "prev_low", "prev_close", "day_open", "day_high", "day_low"),
        ),
        ("round", ("round_gap",)),
        (
            "session",
            ("sess_tokyo", "sess_europe", "sess_us", "to_fixing", "gotobi", "month_end"),
        ),
        ("events", ("nfp_day",)),
        (
            "daily",
            ("d_ret_1", "d_ret_5", "d_ret_20", "d_vol_5", "d_vol_20", "d_range_20", "d_z_5"),
        ),
        (
            "fixings",
            (
                "sess_london",
                "sess_ny",
                "to_ecb_fix",
                "to_london_fix",
                "to_ny_cut",
                "to_ny_close",
            ),
        ),
        ("event_clock", ("to_event", "since_event")),
        ("holidays", ("hol_jp", "hol_us", "hol_uk")),
        ("macro", ()),
    ]


# {
#   "責務": {
#     "test_calendar_flags_only_for_date_groups":
#       "日付の印は時間帯か指標の群がある場合だけ計算することを確かめる"
#   },
#   "処理": ["呼び出しを数えて特徴を作る"],
#   "引数": {"monkeypatch": "差し替え", "groups": "特徴の群", "calls": "期待する呼び出しの数"},
#   "戻り値": []
# }
@pytest.mark.parametrize(
    ("groups", "calls"),
    [
        ((), 0),
        (("trend", "levels", "round"), 0),
        (("session",), 1),
        (("events",), 1),
        (("session", "events"), 1),
    ],
)
def test_calendar_flags_only_for_date_groups(monkeypatch, groups, calls):
    seen = []

    # {
    #   "責務": {"spy": "日付の印の計算の呼び出しを数える"},
    #   "処理": ["日の配列を記録して、本物の関数を呼ぶ"],
    #   "引数": {"days": "取引日の番号"},
    #   "戻り値": {"flags": "本物の関数の結果"}
    # }
    def spy(days):
        seen.append(days)
        return calendar_flags(days)

    monkeypatch.setattr(features_module, "calendar_flags", spy)
    build_features(walk(3000), step_min=15, others={}, groups=groups)
    assert len(seen) == calls


# {
#   "責務": {
#     "test_group_names_are_in_the_table_order":
#       "列の名前が、基本、他の銘柄、群の表の順になることを確かめる"
#   },
#   "処理": ["順を入れ替えた指定で名前を調べる", "知らない群で失敗することを調べる"],
#   "引数": {},
#   "戻り値": []
# }
def test_group_names_are_in_the_table_order():
    names = feature_names(["b", "a"], ("events", "trend"))
    assert names == (
        *BASE_NAMES,
        "ret_15_a",
        "ret_15_b",
        "ret_240",
        "ret_1440",
        "vol_ratio",
        "nfp_day",
    )
    assert feature_names(["a"]) == (*BASE_NAMES, "ret_15_a")
    with pytest.raises(ValueError, match="unknown"):
        feature_names([], ("unknown",))


# {
#   "責務": {
#     "test_v2_columns_unchanged":
#       "群が空なら、版2で保存した値と名前、行が同じになることを確かめる"
#   },
#   "処理": ["保存した条件で同じ足を作り直し、特徴を完全一致で比べる"],
#   "引数": {},
#   "戻り値": []
# }
def test_v2_columns_unchanged():
    with np.load(FIXTURE, allow_pickle=False) as data:
        series, step_min, others = fixture_inputs(json.loads(str(data["parameters"])))
        features = build_features(series, step_min=step_min, others=others, groups=())
        assert features.names == tuple(data["names"].tolist())
        assert np.array_equal(features.ts_ms, data["ts_ms"])
        assert features.matrix.dtype == data["matrix"].dtype
        assert np.array_equal(features.matrix, data["matrix"])
        assert np.array_equal(features.index, data["index"])


# {
#   "責務": {
#     "test_new_features_ignore_future_bars":
#       "使う最後の足より後の足を変えても、全部の列が同じことを確かめる"
#   },
#   "処理": [
#     "後の足の値と欠け方を変えて、前の行を比べる",
#     "行の足で系列を打ち切って、同じ行になることを比べる"
#   ],
#   "引数": {},
#   "戻り値": []
# }
def test_new_features_ignore_future_bars():
    count, cut = 34_000, 31_000
    series, other = gapped(walk(count), 3, share=0.0005), walk(count, seed=2)
    full = build_features(series, step_min=60, others={"x": other}, groups=ALL_GROUPS)
    cut_ms = START_MS + cut * MINUTE_MS
    later = series.ts_ms >= cut_ms
    changed = replace(
        series,
        **{
            name: np.where(later, getattr(series, name) * 1.5, getattr(series, name))
            for name in ("open", "high", "low", "close", "spread")
        },
    )
    changed = take(changed, ~later | (np.arange(len(later)) % 3 == 0))
    changed_other = take(other, other.ts_ms < cut_ms)
    after = build_features(changed, step_min=60, others={"x": changed_other}, groups=ALL_GROUPS)
    before = full.ts_ms <= cut_ms
    assert before.sum() > 20
    assert np.array_equal(full.ts_ms[before], after.ts_ms[after.ts_ms <= cut_ms])
    assert np.array_equal(full.matrix[before], after.matrix[after.ts_ms <= cut_ms])
    # 各行は、その行の足で系列を打ち切っても同じ
    for row in np.flatnonzero(before)[:: max(int(before.sum()) // 4, 1)]:
        short = build_features(
            take(series, slice(0, full.index[row] + 1)),
            step_min=60,
            others={"x": other},
            groups=ALL_GROUPS,
        )
        assert short.ts_ms[-1] == full.ts_ms[row]
        assert np.array_equal(short.matrix[-1], full.matrix[row])


# {
#   "責務": {
#     "test_previous_day_is_finished":
#       "前の取引日の値が、終わった日の値になることを確かめる"
#   },
#   "処理": ["3つの取引日の足を作る", "各日の行の列を、前の日の値から求めた値と比べる"],
#   "引数": {},
#   "戻り値": []
# }
def test_previous_day_is_finished():
    # 火曜から木曜の3つの取引日。最初の日は前の日がないので行を作らない
    series = segments((day_start(3), 3 * 1440))
    features = build_features(series, step_min=15, others={}, groups=("levels",))
    assert features.ts_ms[0] > day_start(4)
    scale = hour_atr(series, features.ts_ms)
    close = series.close[features.index]
    for day in (4, 5):
        # 7時ちょうどの行は前の日に入るので、開始より後の行だけを選ぶ
        rows = (features.ts_ms > day_start(day)) & (features.ts_ms <= day_start(day + 1))
        assert rows.sum() > 80
        previous = day_rows(series, day_start(day - 1), day_start(day))
        for name, value in (
            ("prev_high", series.high[previous].max()),
            ("prev_low", series.low[previous].min()),
            ("prev_close", series.close[previous][-1]),
        ):
            expected = (close[rows] - value) / scale[rows]
            np.testing.assert_allclose(column(features, name)[rows], expected, rtol=1e-5, atol=1e-5)


# {
#   "責務": {
#     "test_previous_day_skips_weekend_and_short_day":
#       "前の取引日が、週末と足の少ない日を飛ばすことを確かめる"
#   },
#   "処理": ["土曜の足の数を変えて、月曜の行の前の日を調べる"],
#   "引数": {"short_minutes": "土曜の足の数", "previous_day": "期待する前の取引日(3月の日)"},
#   "戻り値": []
# }
@pytest.mark.parametrize(("short_minutes", "previous_day"), [(359, 6), (360, 7)])
def test_previous_day_skips_weekend_and_short_day(short_minutes, previous_day):
    # 木曜、金曜、足の少ない土曜、日曜を空けて月曜
    series = segments(
        (day_start(5), 1440),
        (day_start(6), 1440),
        (day_start(7), short_minutes),
        (day_start(9), 1440),
    )
    features = build_features(series, step_min=15, others={}, groups=("levels",))
    rows = features.ts_ms > day_start(9) + 240 * MINUTE_MS
    assert rows.sum() > 50
    previous = day_rows(series, day_start(previous_day), day_start(previous_day + 1))
    scale = hour_atr(series, features.ts_ms[rows])
    close = series.close[features.index[rows]]
    expected = (close - series.high[previous].max()) / scale
    np.testing.assert_allclose(column(features, "prev_high")[rows], expected, rtol=1e-5, atol=1e-5)
    expected = (close - series.close[previous][-1]) / scale
    np.testing.assert_allclose(column(features, "prev_close")[rows], expected, rtol=1e-5, atol=1e-5)


# {
#   "責務": {
#     "test_previous_day_is_searched_within_the_history":
#       "前の取引日を、履歴の期間の中だけで探すことを確かめる"
#   },
#   "処理": ["2つの取引日の間を空けて、後の日の行の有無を調べる"],
#   "引数": {"later_day": "2つ目の日が何日後か", "found": "行ができる場合はTrue"},
#   "戻り値": []
# }
@pytest.mark.parametrize(("later_day", "found"), [(38, True), (41, False)])
def test_previous_day_is_searched_within_the_history(later_day, found):
    first = day_start(2)
    second = first + later_day * DAY_MS
    series = segments((first, 1440), (second, 1440))
    features = build_features(series, step_min=15, others={}, groups=("levels",))
    assert bool((features.ts_ms > second).any()) is found
    assert not (features.ts_ms <= second).any()


# {
#   "責務": {
#     "test_day_levels_are_cumulative":
#       "当日の始値、高値、安値が、行の足までから求まることを確かめる"
#   },
#   "処理": ["2日目の全部の行を、その日の最初からの値と比べる"],
#   "引数": {},
#   "戻り値": []
# }
def test_day_levels_are_cumulative():
    series = segments((day_start(3), 2 * 1440))
    features = build_features(series, step_min=5, others={}, groups=("levels",))
    scale = hour_atr(series, features.ts_ms)
    first = 1440
    rows = np.flatnonzero(features.index >= first)
    assert len(rows) > 200
    for row in rows:
        index = features.index[row]
        close = series.close[index]
        for name, value in (
            ("day_open", series.open[first]),
            ("day_high", series.high[first : index + 1].max()),
            ("day_low", series.low[first : index + 1].min()),
        ):
            expected = (close - value) / scale[row]
            assert column(features, name)[row] == pytest.approx(expected, rel=1e-5, abs=1e-5)


# {
#   "責務": {
#     "test_seven_oclock_row":
#       "7時ちょうどの行は、6時59分の足の取引日を当日とすることを確かめる"
#   },
#   "処理": ["7時と次の行の当日と前の日の値を比べる"],
#   "引数": {},
#   "戻り値": []
# }
def test_seven_oclock_row():
    series = segments((day_start(3), 3 * 1440))
    features = build_features(series, step_min=15, others={}, groups=("levels",))
    scale = hour_atr(series, features.ts_ms)
    seven = day_start(5)
    # 7時ちょうどの行は6時59分の足の日、次の行は新しい日
    for ts_ms, today in ((seven, 4), (seven + 15 * MINUTE_MS, 5)):
        row = features.ts_ms.tolist().index(ts_ms)
        close = series.close[features.index[row]]
        day_open = series.open[day_rows(series, day_start(today), day_start(today + 1))][0]
        previous = day_rows(series, day_start(today - 1), day_start(today))
        for name, value in (("day_open", day_open), ("prev_close", series.close[previous][-1])):
            expected = (close - value) / scale[row]
            assert column(features, name)[row] == pytest.approx(expected, rel=1e-5, abs=1e-5)


# {
#   "責務": {"test_round_step": "区切りの幅が価格の桁で決まることを確かめる"},
#   "処理": ["指定の価格の周りの足を作り、区切りの価格との差を比べる"],
#   "引数": {"level": "中心の価格", "step": "期待する区切りの幅"},
#   "戻り値": []
# }
@pytest.mark.parametrize(("level", "step"), [(150.0, 0.5), (1.08, 0.005), (15_000_000.0, 50_000.0)])
def test_round_step(level, step):
    base = walk(3000)
    # 150円の乱歩と同じ割合で、指定の価格の周りを動かす
    series = replace(
        base,
        **{
            name: getattr(base, name) * (level / 150.0)
            for name in ("open", "high", "low", "close", "spread")
        },
    )
    features = build_features(series, step_min=15, others={}, groups=("round",))
    close = series.close[features.index]
    expected = (close - step * np.round(close / step)) / hour_atr(series, features.ts_ms)
    assert np.abs(expected).max() > 0.1
    np.testing.assert_allclose(column(features, "round_gap"), expected, rtol=1e-5, atol=1e-5)


# {
#   "責務": {
#     "test_flat_prices_give_zero_levels":
#       "値動きがない場合、ATRで割る列が0になることを確かめる"
#   },
#   "処理": ["同じ価格の足で列を調べる"],
#   "引数": {},
#   "戻り値": []
# }
def test_flat_prices_give_zero_levels():
    series = make_series(np.full(3 * 1440, 150.3), start_ms=day_start(3))
    features = build_features(series, step_min=15, others={}, groups=("levels", "round"))
    assert len(features.ts_ms) > 50
    for name in (*FEATURE_GROUPS["levels"], "round_gap"):
        assert (column(features, name) == 0).all(), name


# {
#   "責務": {"test_levels_need_the_hour_atr": "60分の足のATRが作れない行を除くことを確かめる"},
#   "処理": ["そろう60分の足が足りない系列で、行がないことを調べる"],
#   "引数": {},
#   "戻り値": []
# }
def test_levels_need_the_hour_atr():
    # 60分の足が14本そろわない行は作らない
    series = segments((day_start(3), 1440), (day_start(4), 1440))
    holes = np.arange(len(series.ts_ms)) % 60 == 30
    features = build_features(
        take(series, ~holes | (np.arange(len(holes)) >= 1440 + 13 * 60)),
        step_min=5,
        others={},
        groups=("round",),
    )
    assert len(features.ts_ms) == 0


# {
#   "責務": {
#     "test_calendar_flags":
#       "5と10の付く日、土日の振替、月末の平日、最初の金曜日の判定を確かめる"
#   },
#   "処理": ["日付を取引日の番号にして、3つの印を比べる"],
#   "引数": {
#     "day": "日付",
#     "gotobi": "5と10の付く日",
#     "month_end": "月末の平日",
#     "nfp": "最初の金曜日"
#   },
#   "戻り値": []
# }
@pytest.mark.parametrize(
    ("day", "gotobi", "month_end", "nfp"),
    [
        (date(2026, 3, 4), 0, 0, 0),
        (date(2026, 3, 5), 1, 0, 0),
        (date(2026, 3, 6), 0, 0, 1),
        (date(2026, 3, 10), 1, 0, 0),
        # 15日は日曜なので、直前の金曜日にする
        (date(2026, 3, 13), 1, 0, 0),
        (date(2026, 3, 14), 0, 0, 0),
        (date(2026, 3, 15), 0, 0, 0),
        # 20日は春分の日の祝日なので、直前の営業日にする
        (date(2026, 3, 19), 1, 0, 0),
        (date(2026, 3, 20), 0, 0, 0),
        (date(2026, 3, 30), 1, 0, 0),
        (date(2026, 3, 31), 0, 1, 0),
        # 5日は祝日で、2日から6日が休みなので、1日にする
        (date(2026, 5, 1), 1, 0, 1),
        # 10日は日曜なので、最初の金曜ではない8日にする
        (date(2026, 5, 8), 1, 0, 0),
        (date(2026, 5, 28), 0, 0, 0),
        # 30日は土曜、31日は日曜
        (date(2026, 5, 29), 1, 1, 0),
        (date(2026, 5, 30), 0, 0, 0),
        (date(2026, 5, 31), 0, 0, 0),
        # 30日がない月は、最後の日も含める。2026年の28日は土曜
        (date(2026, 2, 25), 1, 0, 0),
        (date(2026, 2, 26), 0, 0, 0),
        (date(2026, 2, 27), 1, 1, 0),
        (date(2026, 2, 28), 0, 0, 0),
        (date(2028, 2, 28), 0, 0, 0),
        (date(2028, 2, 29), 1, 1, 0),
        (date(2026, 12, 31), 0, 1, 0),
        (date(2027, 1, 1), 0, 0, 1),
    ],
)
def test_calendar_flags(day, gotobi, month_end, nfp):
    number = (day - date(1970, 1, 1)).days
    flags = calendar_flags(np.array([number], dtype=np.int64))
    assert [int(values[0]) for values in flags] == [gotobi, month_end, nfp]


# {
#   "責務": {
#     "test_calendar_columns_use_the_trading_day":
#       "日付の列が、取引日の日付で決まることを確かめる"
#   },
#   "処理": ["日本時間の7時の前後の行を調べる"],
#   "引数": {},
#   "戻り値": []
# }
def test_calendar_columns_use_the_trading_day():
    # 3月5日の取引日は、6日の7時まで続く
    series = segments((day_start(5), 2 * 1440))
    features = build_features(series, step_min=5, others={}, groups=("session", "events"))
    for ts_ms, gotobi, nfp in ((jst(6, 3), 1, 0), (jst(6, 7), 1, 0), (jst(6, 7, 5), 0, 1)):
        row = features.ts_ms.tolist().index(ts_ms)
        assert column(features, "gotobi")[row] == gotobi
        assert column(features, "nfp_day")[row] == nfp
        assert column(features, "month_end")[row] == 0


# {
#   "責務": {
#     "test_session_flags_use_japan_time":
#       "時間帯の列が、日本時間の固定の時刻で決まることを確かめる"
#   },
#   "処理": ["境目の時刻の行の3つの列を調べる"],
#   "引数": {
#     "hour": "日本時間の時",
#     "minute": "分",
#     "tokyo": "東京の値",
#     "europe": "欧州の値",
#     "us": "米国の値"
#   },
#   "戻り値": []
# }
@pytest.mark.parametrize(
    ("hour", "minute", "tokyo", "europe", "us"),
    [
        (8, 55, 0, 0, 0),
        (9, 0, 1, 0, 0),
        (14, 55, 1, 0, 0),
        (15, 0, 0, 0, 0),
        (15, 55, 0, 0, 0),
        (16, 0, 0, 1, 0),
        (21, 55, 0, 1, 0),
        (22, 0, 0, 1, 1),
        (0, 55, 0, 1, 1),
        (1, 0, 0, 0, 1),
        (5, 55, 0, 0, 1),
        (6, 0, 0, 0, 0),
    ],
)
def test_session_flags_use_japan_time(hour, minute, tokyo, europe, us):
    series = segments((day_start(4), 2 * 1440))
    features = build_features(series, step_min=5, others={}, groups=("session",))
    row = features.ts_ms.tolist().index(jst(5, hour, minute))
    values = [column(features, name)[row] for name in ("sess_tokyo", "sess_europe", "sess_us")]
    assert values == [tokyo, europe, us]


# {
#   "責務": {"test_minutes_to_the_fixing": "仲値までの分の列を確かめる"},
#   "処理": ["9時55分の前後の行を調べる"],
#   "引数": {},
#   "戻り値": []
# }
def test_minutes_to_the_fixing():
    series = segments((day_start(4), 2 * 1440))
    features = build_features(series, step_min=5, others={}, groups=("session",))
    for minute_of_day, expected in (((9, 50), 5), ((9, 55), 0), ((10, 0), 1435)):
        row = features.ts_ms.tolist().index(jst(5, *minute_of_day))
        assert column(features, "to_fixing")[row] == pytest.approx(expected / 1440)


# {
#   "責務": {
#     "test_vol_ratio_needs_history":
#       "28800本の変化がそろう行だけを作り、長い流れの値が合うことを確かめる"
#   },
#   "処理": ["行の位置を調べる", "直接求めた比と変化率を比べる", "足りない系列は0行"],
#   "引数": {},
#   "戻り値": []
# }
def test_vol_ratio_needs_history():
    series = walk(29_000)
    features = build_features(series, step_min=5, others={}, groups=("trend",))
    # 28800本の変化がそろう、最初の予測の時刻から行を作る
    assert np.array_equal(features.index, np.arange(28_804, 29_000, 5))
    changes = np.diff(np.log(series.close))
    for row, index in enumerate(features.index[:5]):
        short = np.sqrt(np.mean(changes[index - 60 : index] ** 2))
        long = np.sqrt(np.mean(changes[index - 28_800 : index] ** 2))
        assert column(features, "vol_ratio")[row] == pytest.approx(short / long, rel=1e-5)
        for minutes in (240, 1440):
            expected = series.close[index] / series.close[index - minutes] - 1
            assert column(features, f"ret_{minutes}")[row] == pytest.approx(expected, rel=1e-5)
    assert len(build_features(walk(28_800), step_min=5, others={}, groups=("trend",)).ts_ms) == 0


# {
#   "責務": {
#     "test_vol_ratio_of_flat_prices_is_zero":
#       "値動きがない場合、値動きの大きさの比が0になることを確かめる"
#   },
#   "処理": ["同じ価格の足で列を調べる"],
#   "引数": {},
#   "戻り値": []
# }
def test_vol_ratio_of_flat_prices_is_zero():
    series = make_series(np.full(29_000, 150.0))
    features = build_features(series, step_min=60, others={}, groups=("trend",))
    assert len(features.ts_ms) > 0
    assert (column(features, "vol_ratio") == 0).all()


# {
#   "責務": {"history_row": "予測の時刻の直前の、履歴の期間の足だけで特徴を作る"},
#   "処理": ["時刻より前で、時刻から履歴の長さ以内に始まる足を選んで、特徴を作る"],
#   "引数": {
#     "series": "1分足", "others": "他の銘柄の足", "ts_ms": "予測の時刻",
#     "step_min": "予測の時刻の間隔(分)", "groups": "特徴の群"
#   },
#   "戻り値": {"row": "時刻の行の値。行がなければNone"}
# }
def history_row(series, others, ts_ms, step_min, groups):
    # {
    #   "責務": {"recent": "足のうち、履歴の期間の足を返す"},
    #   "処理": ["開始が範囲に入る足を選ぶ"],
    #   "引数": {"whole": "1分足"},
    #   "戻り値": {"part": "範囲の足"}
    # }
    def recent(whole):
        return take(whole, (whole.ts_ms >= ts_ms - HISTORY_MS) & (whole.ts_ms < ts_ms))

    features = build_features(
        recent(series),
        step_min=step_min,
        others={name: recent(other) for name, other in others.items()},
        groups=groups,
    )
    found = np.flatnonzero(features.ts_ms == ts_ms)
    return features.matrix[found[0]] if len(found) else None


# {
#   "責務": {
#     "test_full_series_and_history_window_give_the_same_rows":
#       "学習の全期間と、予測で読む履歴の期間で、行の有無と値が同じになることを確かめる"
#   },
#   "処理": [
#     "平日だけの期間の後に、週の3日だけに足がある期間を続けた系列を作る",
#     "同じ時刻の行を、全期間の特徴と履歴の期間の特徴で比べる",
#     "行がある時刻とない時刻の両方を調べたことを確かめる"
#   ],
#   "引数": {"step_min": "予測の時刻の間隔(分)"},
#   "戻り値": []
# }
@pytest.mark.parametrize("step_min", [5, 15, 30, 60])
def test_full_series_and_history_window_give_the_same_rows(step_min):
    count = 100 * 1440
    day = np.arange(count) // 1440
    # 後半は足が少なく、28800本の変化が40日より長くかかる
    keep = np.where(day < 50, day % 7 < 5, day % 7 < 3)
    random = np.random.default_rng(3)
    keep &= random.random(count) >= 0.0005
    series = take(walk(count), keep)
    others = {"EUR_JPY": take(walk(count, seed=2, level=160.0), keep)}
    full = build_features(series, step_min=step_min, others=others, groups=ALL_GROUPS)
    step_ms = step_min * MINUTE_MS
    # 直前の分に足がある予測の時刻を、行の有無によらず等間隔に選ぶ
    ends = series.ts_ms + MINUTE_MS
    times = ends[(ends % step_ms == 0) & (ends > START_MS + 30 * DAY_MS)]
    times = times[:: max(len(times) // 60, 1)]
    present = 0
    for ts_ms in times.tolist():
        found = np.flatnonzero(full.ts_ms == ts_ms)
        row = history_row(series, others, ts_ms, step_min, ALL_GROUPS)
        assert (row is not None) == bool(len(found)), (ts_ms - START_MS) / DAY_MS
        if row is not None:
            present += 1
            np.testing.assert_allclose(row, full.matrix[found[0]], rtol=1e-6, atol=1e-6)
    assert 5 < present < len(times) - 5


# {
#   "責務": {
#     "test_vol_ratio_is_limited_to_the_history":
#       "必要な最も古い足が履歴の期間より前の行を、作らないことを確かめる"
#   },
#   "処理": [
#     "28800本目の足の開始が、予測の時刻のちょうど40日前になる欠けと、1分古くなる欠けを作る",
#     "最後の行の有無を調べる"
#   ],
#   "引数": {"extra_min": "40日より古くする分", "found": "行ができる場合はTrue"},
#   "戻り値": []
# }
@pytest.mark.parametrize(("extra_min", "found"), [(0, True), (1, False)])
def test_vol_ratio_is_limited_to_the_history(extra_min, found):
    # 後の区間は28800本。予測で使う最後の足から28800本前の足は、前の区間の最後の足になる
    recent = 28_800
    old_count = 100
    end_ms = START_MS + 60 * DAY_MS
    old_last = end_ms - HISTORY_MS - extra_min * MINUTE_MS
    series = segments(
        (old_last - (old_count - 1) * MINUTE_MS, old_count),
        (end_ms - recent * MINUTE_MS, recent),
    )
    features = build_features(series, step_min=60, others={}, groups=("trend",))
    assert bool((features.ts_ms == end_ms).any()) is found


# {
#   "責務": {
#     "test_hour_atr_is_limited_to_the_history":
#       "長い欠けの後は、履歴の期間の中で60分の足がそろうまで行を作らないことを確かめる"
#   },
#   "処理": ["2日の足の後に41日を空けて足を続け、欠けの後の最初の行の時刻を調べる"],
#   "引数": {},
#   "戻り値": []
# }
def test_hour_atr_is_limited_to_the_history():
    second = START_MS + 43 * DAY_MS
    series = segments((START_MS, 2 * 1440), (second, 1440))
    features = build_features(series, step_min=5, others={}, groups=("round",))
    after = features.ts_ms[features.ts_ms > second]
    # 14本目の60分の足が終わる時刻
    assert after[0] == second + 14 * HOUR_MS


# {
#   "責務": {
#     "test_history_is_enough_for_the_group_columns":
#       "週末の欠けがあっても、履歴の期間の足で群の列が同じ値になることを確かめる"
#   },
#   "処理": ["全期間と履歴の期間の、最後の行を比べる"],
#   "引数": {},
#   "戻り値": []
# }
def test_history_is_enough_for_the_group_columns():
    # 週末の欠けを入れた50日
    keep = (np.arange(50 * 1440) // 1440) % 7 < 5
    series = take(walk(50 * 1440), keep)
    full = build_features(series, step_min=60, others={}, groups=ALL_GROUPS)
    recent = series.ts_ms >= full.ts_ms[-1] - HISTORY_MS
    short = build_features(take(series, recent), step_min=60, others={}, groups=ALL_GROUPS)
    assert short.ts_ms[-1] == full.ts_ms[-1]
    np.testing.assert_allclose(short.matrix[-1], full.matrix[-1], rtol=1e-5, atol=1e-6)
