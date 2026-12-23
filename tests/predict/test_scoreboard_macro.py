"""外部市場の日足の列(版6の macro)の先読みの検査。設計は物差しの版6。

予測の時刻に確定していない日足の値は、その時刻の行に入らないことを確かめる。
"""

from datetime import UTC, date, datetime

import numpy as np
from macro_data import daily, spec, weekdays

from fx_trader.models import to_ms
from fx_trader.predict.macro import macro_matrix
from fx_trader.predict.scoreboard import Variant

# 2026-03-02(月)の米国の引けは21:00 UTC。この時刻から月曜の日足が使える
CONFIRM_MON = to_ms(datetime(2026, 3, 2, 21, tzinfo=UTC))
MINUTE_MS = 60_000
DAY_MS = 86_400_000


# {
#   "責務": {"_grid": "日足の始まる前から2026-03-05までの予測の時刻(1時間ごと)を作る"},
#   "戻り値": {"ts_ms": "予測の時刻のUTCエポックミリ秒(int64の配列、昇順)"}
# }
def _grid() -> np.ndarray:
    start = CONFIRM_MON - 400 * DAY_MS
    end = CONFIRM_MON + 3 * DAY_MS
    return np.arange(start, end, 60 * MINUTE_MS, dtype=np.int64)


# {
#   "責務": {"_closes_with": "月曜の終値だけを書き換えた日足を作る"},
#   "引数": {"value": "月曜の終値"},
#   "戻り値": {"series": "日足(約40営業日、2026-03-02が最後)"}
# }
def _series(value: float | None = None, later: bool = False):
    days = weekdays(date(2026, 3, 2), 40)
    closes = np.linspace(100.0, 110.0, len(days))
    if value is not None:
        closes[-1] = value
    if later:
        # 月曜より後の日足を足す(月曜より後の値は、どれも月曜の時刻には使えない)
        days = [*days, date(2026, 3, 3), date(2026, 3, 4)]
        closes = np.concatenate([closes, [9.0, 99.0]])
    return daily(spec(features=("1d", "5d", "z20")), closes=closes, days=days)


def test_a_later_daily_bar_never_changes_earlier_rows():
    # (a) 後の行(月曜より後の日足)を書き換えても、月曜より前の時刻の列は変わらない
    ts = _grid()
    base = macro_matrix({"^GSPC": _series()}, ts)
    after = macro_matrix({"^GSPC": _series(later=True)}, ts)
    before = ts < CONFIRM_MON
    assert before.any()
    assert np.array_equal(base[before], after[before], equal_nan=True)


def test_the_same_day_value_is_not_used_before_its_confirmation():
    # (b) 月曜の終値を書き換えても、確定の前(CONFIRM_MON未満)の行は変わらない
    ts = _grid()
    base = macro_matrix({"^GSPC": _series()}, ts)
    changed = macro_matrix({"^GSPC": _series(value=150.0)}, ts)
    before = ts < CONFIRM_MON
    after = ts >= CONFIRM_MON
    assert np.array_equal(base[before], changed[before], equal_nan=True)
    assert after.any()
    assert not np.array_equal(base[after], changed[after], equal_nan=True)


def test_rows_are_kept_with_nan_instead_of_dropped():
    # 行の集合を変えないために、欠けは行を落とさずnanにする。系列の数と列の数は、設定どおり
    ts = _grid()
    matrix = macro_matrix({"^GSPC": _series()}, ts)
    # 系列は1つで特徴は1d・5d・z20の3列
    assert matrix.shape == (len(ts), 3)
    # 日足が1本もない時刻(最初の確定より前)はnan
    assert np.isnan(matrix[0]).all()


def test_variant_flag_macro_is_read_from_the_spec():
    # 版6の列は、版の設定の macro で付ける
    variant = Variant(name="v9_macro", scale=True, vol_features=True, pooled=True, macro=True)
    assert variant.macro
    assert not Variant(name="v3_pooled").macro
