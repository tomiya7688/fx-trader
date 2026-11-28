from datetime import UTC, datetime

import numpy as np
import pytest

from fx_trader.models import MINUTE_MS, to_ms
from fx_trader.predict.splits import holdout_rows, walk_forward

DAY_MS = 86_400_000
START_MS = to_ms(datetime(2024, 1, 1, tzinfo=UTC))
SETTINGS = {
    "train_days": 10,
    "calibrate_days": 3,
    "test_days": 2,
    "embargo_min": 61,
}


def times(days, step_min=15):
    return np.arange(START_MS, START_MS + days * DAY_MS, step_min * MINUTE_MS, dtype=np.int64)


def boundary(ts):
    # 最後の5日を最終確認用にする
    return int(ts[-1]) - 5 * DAY_MS if len(ts) else START_MS


def split(ts, **changes):
    return walk_forward(ts, **{**SETTINGS, "holdout_start_ms": boundary(ts), **changes})


def test_order_and_embargo():
    ts = times(40)
    folds = split(ts)
    # 学習と補正の13日と、最終確認の5日を除いた分を、2日ずつ検証する
    assert len(folds) == 10
    for fold in folds:
        for part in (fold.train, fold.calibrate, fold.test):
            assert part.dtype == np.int64
            assert len(part) > 0
            assert np.all(np.diff(part) == 1)
        assert fold.train[-1] < fold.calibrate[0] <= fold.calibrate[-1] < fold.test[0]
        gap = SETTINGS["embargo_min"] * MINUTE_MS
        assert ts[fold.calibrate[0]] - ts[fold.train[-1]] >= gap
        assert ts[fold.test[0]] - ts[fold.calibrate[-1]] >= gap


def test_period_lengths_and_rolling():
    ts = times(40)
    folds = split(ts)
    for fold in folds:
        # 空きの分を除くと、各区間は指定の日数
        assert ts[fold.calibrate[0]] - ts[fold.train[0]] == 10 * DAY_MS
        assert ts[fold.test[0]] - ts[fold.calibrate[0]] == 3 * DAY_MS
    for previous, following in zip(folds, folds[1:], strict=False):
        assert ts[following.test[0]] - ts[previous.test[0]] == 2 * DAY_MS
        # 検証の行は重ならず、抜けもない
        assert following.test[0] == previous.test[-1] + 1
    # 最後の検証は、最終確認の期間の直前まで使う
    assert boundary(ts) - ts[folds[-1].test[-1]] <= 76 * MINUTE_MS


@pytest.mark.parametrize("horizon_min", [15, 60])
def test_label_does_not_cross(horizon_min):
    ts = times(40, step_min=5)
    folds = split(ts, embargo_min=horizon_min + 1)
    end = horizon_min * MINUTE_MS
    for fold in folds:
        assert ts[fold.train[-1]] + end < ts[fold.calibrate[0]]
        assert ts[fold.calibrate[-1]] + end < ts[fold.test[0]]
        assert ts[fold.test[-1]] + end < boundary(ts)


def test_row_reaching_the_next_part_is_removed():
    ts = times(40)
    fold = split(ts, embargo_min=60)[0]
    # 60分後が次の区間の開始にちょうど届く行は除き、その前の行は残す
    assert ts[fold.calibrate[0]] - ts[fold.train[-1]] == 75 * MINUTE_MS
    assert ts[fold.test[0]] - ts[fold.calibrate[-1]] == 75 * MINUTE_MS


def test_holdout_excluded():
    ts = times(40)
    held = holdout_rows(ts, boundary(ts))
    assert held.dtype == np.int64
    # 境目の時刻の行も最終確認用
    assert np.array_equal(held, np.arange(len(ts) - 5 * 96 - 1, len(ts)))
    used = np.concatenate([np.concatenate((f.train, f.calibrate, f.test)) for f in split(ts)])
    assert not np.isin(used, held).any()


def test_short_data():
    # 学習10日、補正3日、検証2日、最終確認5日の合計に足りない
    assert split(times(19)) == []
    assert len(split(times(21))) == 1
    assert split(times(1)) == []
    assert split(times(0)) == []
    assert holdout_rows(times(0), START_MS).tolist() == []


def test_empty_part_is_skipped():
    ts = times(40)
    # 15日目から19日目の行がないので、検証や補正が空になる分割ができる
    kept = ts[(ts < START_MS + 15 * DAY_MS) | (ts >= START_MS + 20 * DAY_MS)]
    folds = split(kept)
    assert 0 < len(folds) < 10
    for fold in folds:
        assert min(len(fold.train), len(fold.calibrate), len(fold.test)) > 0


def test_boundary_does_not_follow_the_data():
    longer = times(60)
    shorter = longer[: 40 * 96]
    fixed = boundary(shorter)
    first = split(shorter, holdout_start_ms=fixed)
    second = split(longer, holdout_start_ms=fixed)
    assert len(first) == len(second) == 10
    for one, other in zip(first, second, strict=True):
        for name in ("train", "calibrate", "test"):
            assert np.array_equal(getattr(one, name), getattr(other, name))
    # 後ろに足したデータは、すべて最終確認用になる
    assert longer[holdout_rows(longer, fixed)[0]] == shorter[holdout_rows(shorter, fixed)[0]]
    assert holdout_rows(longer, fixed)[-1] == len(longer) - 1


def test_data_ending_before_the_boundary():
    ts = times(30)
    later = START_MS + 40 * DAY_MS
    assert holdout_rows(ts, later).tolist() == []
    for fold in split(ts, holdout_start_ms=later):
        assert len(fold.test) > 0
    assert split(ts, holdout_start_ms=START_MS) == []
