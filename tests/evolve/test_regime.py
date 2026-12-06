"""局面の記述子と分割のテスト。判断の時点より後の情報を使わないことを確かめる。"""

import numpy as np
import pandas as pd
import pytest

from fx_trader.evolve import regime

MIN = 60_000
HOUR = 60 * MIN


def _table() -> pd.DataFrame:
    # ts は判断の時刻(ms)。end は約定から保有の終わりまで
    return pd.DataFrame(
        {
            "ts": [0, 2 * HOUR, 30 * HOUR, 50 * HOUR],
            "end": [HOUR, 3 * HOUR, 31 * HOUR, 51 * HOUR],
            "荒さ": ["静か", "荒れ", "静か", "荒れ"],
            "rule": ["r1", "r1", "r2", "r2"],
        }
    )


def test_descriptors_use_only_entry_time():
    t = _table()
    d = regime.describe(t)
    # 時間帯と曜日は ts から作る。end の列を変えても結果は同じ
    t2 = t.assign(end=t["end"] + 999 * HOUR)
    pd.testing.assert_frame_equal(d, regime.describe(t2))


def test_descriptor_columns_are_fixed_set():
    d = regime.describe(_table())
    assert list(d.columns) == ["時間帯", "曜日", "荒さ"]


def test_hour_and_weekday_from_utc_ms():
    t = pd.DataFrame({"ts": [0, 13 * HOUR], "end": [1, 2], "荒さ": ["a", "b"], "rule": ["r", "r"]})
    d = regime.describe(t)
    assert d["時間帯"].tolist() == [0, 13]
    # 1970-01-01 は木曜(3)
    assert d["曜日"].tolist() == [3, 3]


def test_training_mask_excludes_outcomes_not_known_at_cutoff():
    t = _table()
    # 判断の時刻 cut より前に決まった行だけ学べる(end < cut)
    m = regime.train_mask(t, cut_ms=31 * HOUR)
    assert m.tolist() == [True, True, False, False]


def test_split_purges_rows_overlapping_test_start():
    t = _table()
    # 検証の始まり 31h では、end=51h の行は学習に使えないのは当然。
    # end が 31h を跨ぐ行(ts=30h, end=31h)は、学習の終わりを cut にすると除かれる
    m = regime.train_mask(t, cut_ms=31 * HOUR)
    assert not m[2]


def test_splitter_rejects_nonmonotone_cutoffs():
    with pytest.raises(ValueError):
        regime.walk_cutoffs([10, 5])


def test_walk_cutoffs_are_increasing_and_unique():
    c = regime.walk_cutoffs([1, 2, 3])
    assert list(c) == [1, 2, 3]
    assert np.all(np.diff(c) > 0)
