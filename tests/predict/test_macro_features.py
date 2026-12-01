from dataclasses import replace
from datetime import UTC, date, datetime
from decimal import Decimal

import numpy as np
import pytest
from macro_data import daily, open_ms, spec, walk_closes, weekdays
from test_feature_groups import column, walk

from fx_trader.macro import confirm_ms
from fx_trader.models import MINUTE_MS, Bar, to_ms
from fx_trader.predict.features import (
    FEATURE_GROUPS,
    FEATURE_VERSION,
    build_features,
    feature_names,
)
from fx_trader.predict.macro import (
    MAX_STALE_MS,
    DailySeries,
    describe_macro,
    load_macro,
    macro_columns,
    macro_names,
)
from fx_trader.storage import Store

# 2026-03-02(月)の米国の引けは21:00 UTC
CONFIRM_MON = to_ms(datetime(2026, 3, 2, 21, tzinfo=UTC))
CONFIRM_FRI = to_ms(datetime(2026, 2, 27, 21, tzinfo=UTC))


def hourly_series():
    # 3月1日(日)0時UTCから50時間の1分足。予測の時刻は3月2日の10時UTCから
    return walk(3000, seed=5, start_ms=to_ms(datetime(2026, 3, 1, tzinfo=UTC)))


def build(macro, series=None):
    series = series or hourly_series()
    return build_features(series, step_min=60, others={}, groups=["macro"], macro=macro)


def test_feature_version_is_five_and_macro_group_is_last():
    assert FEATURE_VERSION == 5
    assert list(FEATURE_GROUPS)[-1] == "macro"
    assert FEATURE_GROUPS["macro"] == ()


def test_names_follow_symbol_order_and_feature_order():
    gspc, vix = spec(), spec("^VIX", "vix", features=("1d", "z20"))
    names = feature_names([], ["macro"], [vix, gspc])
    assert names[-4:] == ("macro_gspc_1d", "macro_gspc_5d", "macro_vix_1d", "macro_vix_z20")
    assert macro_names(vix) == ("macro_vix_1d", "macro_vix_z20")
    # 群なしの名前は変わらない
    assert feature_names([], [], [gspc]) == feature_names([], [])


def test_macro_group_without_series_fails():
    with pytest.raises(ValueError, match="macro"):
        build_features(hourly_series(), step_min=60, others={}, groups=["macro"])
    with pytest.raises(ValueError, match="macro"):
        feature_names([], ["macro"])


def test_columns_match_hand_calculation():
    series = daily(spec(features=("1d", "5d", "d1", "z20")))
    closes = series.close
    values = dict(
        zip(
            ("1d", "5d", "d1", "z20"),
            macro_columns(series, np.array([CONFIRM_MON + 1], dtype=np.int64)),
            strict=True,
        )
    )
    assert values["1d"][0] == pytest.approx(np.log(closes[-1] / closes[-2]))
    assert values["5d"][0] == pytest.approx(np.log(closes[-1] / closes[-6]))
    assert values["d1"][0] == pytest.approx(closes[-1] - closes[-2])
    window = closes[-20:]
    assert values["z20"][0] == pytest.approx((closes[-1] - window.mean()) / window.std())


def test_build_features_uses_the_latest_confirmed_close():
    macro = daily(spec())
    features = build({"^GSPC": macro})
    closes = macro.close
    after = features.ts_ms >= CONFIRM_MON
    before = ~after
    assert after.any() and before.any()
    one_day, five_day = column(features, "macro_gspc_1d"), column(features, "macro_gspc_5d")
    assert np.allclose(one_day[after], np.log(closes[-1] / closes[-2]), atol=1e-6)
    assert np.allclose(one_day[before], np.log(closes[-2] / closes[-3]), atol=1e-6)
    assert np.allclose(five_day[before], np.log(closes[-2] / closes[-7]), atol=1e-6)


def test_confirmation_boundary_is_inclusive_and_exact():
    macro = daily(spec())
    ts = np.array([CONFIRM_MON - 1, CONFIRM_MON, CONFIRM_MON + 1], dtype=np.int64)
    (one_day, _) = macro_columns(macro, ts)
    closes = macro.close
    assert one_day[0] == pytest.approx(np.log(closes[-2] / closes[-3]))
    assert one_day[1] == pytest.approx(np.log(closes[-1] / closes[-2]))
    assert one_day[2] == one_day[1]
    # 日足の確定の時刻は、設定の規則から求めた値
    assert macro.confirmed_ms[-1] == CONFIRM_MON
    assert macro.confirmed_ms[-2] == CONFIRM_FRI


def test_changing_later_daily_bars_never_changes_earlier_features():
    original = daily(spec(features=("1d", "5d", "z20")))
    macro = {"^GSPC": original}
    base = build(macro)
    # 月曜の足を書き換え、さらに後の日足を足す
    closes = original.close.copy()
    closes[-1] *= 1.5
    days = weekdays(date(2026, 3, 2), 40)
    later = [date(2026, 3, 3), date(2026, 3, 4)]
    changed = daily(
        spec(features=("1d", "5d", "z20")),
        closes=np.concatenate([closes, [9.0, 99.0]]),
        days=[*days, *later],
    )
    after = build({"^GSPC": changed})
    keep = base.ts_ms < CONFIRM_MON
    assert keep.any()
    assert np.array_equal(base.ts_ms[keep], after.ts_ms[: keep.sum()])
    assert np.array_equal(base.matrix[keep], after.matrix[: keep.sum()])
    # 確定した後の行は、書き換えた値が反映される
    assert not np.array_equal(base.matrix[~keep], after.matrix[keep.sum() :])


def test_holiday_uses_the_latest_confirmed_value():
    # 金曜の日足がない(休場)。月曜の前日比は、木曜からの変化
    days = [day for day in weekdays(date(2026, 3, 2), 41) if day != date(2026, 2, 27)]
    macro = daily(spec(), days=days, count=0)
    closes = macro.close
    ts = np.array([to_ms(datetime(2026, 3, 1, 23, tzinfo=UTC)), CONFIRM_MON], dtype=np.int64)
    (one_day, _) = macro_columns(macro, ts)
    assert one_day[0] == pytest.approx(np.log(closes[-2] / closes[-3]))
    assert one_day[1] == pytest.approx(np.log(closes[-1] / closes[-2]))


def test_rows_without_enough_history_are_dropped():
    # 5dは6本、z20は20本が必要
    five = daily(spec(features=("5d",)), count=5)
    assert len(build({"^GSPC": five}).ts_ms) == 0
    six = daily(spec(features=("5d",)), count=6)
    assert len(build({"^GSPC": six}).ts_ms) > 0
    nineteen = daily(spec(features=("z20",)), count=19)
    assert len(build({"^GSPC": nineteen}).ts_ms) == 0
    twenty = daily(spec(features=("z20",)), count=20)
    assert len(build({"^GSPC": twenty}).ts_ms) > 0


def test_stale_values_are_dropped():
    macro = daily(spec(), last=date(2026, 2, 13), count=40)
    # 最後の確定から10日を超える時刻の行は作らない
    last_confirm = int(macro.confirmed_ms[-1])
    ts = np.array([last_confirm + MAX_STALE_MS, last_confirm + MAX_STALE_MS + 1], dtype=np.int64)
    (one_day, _) = macro_columns(macro, ts)
    assert np.isfinite(one_day[0]) and np.isnan(one_day[1])
    assert len(build({"^GSPC": macro}).ts_ms) == 0


def test_nonpositive_price_gives_no_row():
    closes = walk_closes(40)
    closes[-1] = -5.0
    macro = daily(spec(), closes=closes)
    (one_day, five_day) = macro_columns(macro, np.array([CONFIRM_MON], dtype=np.int64))
    assert np.isnan(one_day[0]) and np.isnan(five_day[0])


def test_constant_level_gives_zero_zscore():
    macro = daily(spec(features=("z20",)), closes=np.full(40, 100.0))
    (z,) = macro_columns(macro, np.array([CONFIRM_MON], dtype=np.int64))
    assert z[0] == 0.0


def test_columns_without_the_group_are_unchanged():
    series = hourly_series()
    plain = build_features(series, step_min=60, others={})
    with_other_groups = build_features(
        series, step_min=60, others={}, groups=["session"], macro={"^GSPC": daily(spec())}
    )
    assert np.array_equal(plain.matrix, with_other_groups.matrix[:, : plain.matrix.shape[1]])


def test_two_series_add_columns_in_symbol_order():
    gspc = daily(spec(), seed=1)
    vix = daily(spec("^VIX", "vix", features=("z20",)), seed=2)
    features = build({"^VIX": vix, "^GSPC": gspc})
    assert features.names[-3:] == ("macro_gspc_1d", "macro_gspc_5d", "macro_vix_z20")


def test_full_history_and_short_history_give_the_same_latest_values():
    # 予測は直近だけを読み込むので、履歴の長さによらず同じ値でなければならない
    longer = daily(spec(features=("1d", "5d", "z20")), count=300, seed=9)
    shorter = daily(spec(features=("1d", "5d", "z20")), count=300, seed=9)
    short = replace(
        shorter,
        day=shorter.day[-40:],
        confirmed_ms=shorter.confirmed_ms[-40:],
        close=shorter.close[-40:],
    )
    ts = np.array([CONFIRM_MON + 3 * MINUTE_MS], dtype=np.int64)
    for left, right in zip(macro_columns(longer, ts), macro_columns(short, ts), strict=True):
        assert left[0] == right[0]


def bar(symbol, start_ms, close):
    price = Decimal(str(close))
    return Bar("yahoo_1d", symbol, start_ms, "trade", price, price, price, price, "file", None)


def test_load_macro_reads_the_daily_store(tmp_path):
    macro_spec = spec()
    days = weekdays(date(2026, 3, 2), 30)
    closes = walk_closes(30)
    with Store(tmp_path / "macro_aux.sqlite3") as store:
        store.upsert_bars(
            [bar("^GSPC", open_ms(day), round(c, 4)) for day, c in zip(days, closes, strict=True)]
        )
        # 別のシンボルは読まない
        store.upsert_bars([bar("^VIX", open_ms(days[0]), 20.0)])
        loaded = load_macro(store, [macro_spec], 0, 10**15)
        assert list(loaded) == ["^GSPC"]
        daily_series = loaded["^GSPC"]
        assert isinstance(daily_series, DailySeries) and len(daily_series.close) == 30
        assert daily_series.confirmed_ms[-1] == CONFIRM_MON
        assert np.allclose(daily_series.close, np.round(closes, 4))
        # 期間は、足の開始で切る
        part = load_macro(store, [macro_spec], open_ms(days[-5]), open_ms(days[-1]))
        assert len(part["^GSPC"].close) == 4
        assert describe_macro(loaded) == [
            {
                "symbol": "^GSPC",
                "rows": 30,
                "first_day": "2026-01-20",
                "last_day": "2026-03-02",
            }
        ]


def test_load_macro_fails_when_a_series_has_no_rows(tmp_path):
    with Store(tmp_path / "macro_aux.sqlite3") as store:
        with pytest.raises(ValueError, match="\\^VIX"):
            load_macro(store, [spec("^VIX", "vix")], 0, 10**15)


def test_confirm_time_follows_us_daylight_saving():
    # 夏時間の期間の引けは20:00 UTC
    summer = open_ms(date(2026, 7, 14), 13, 30)
    got = confirm_ms(spec(), np.array([summer], dtype=np.int64))
    assert got[0] == to_ms(datetime(2026, 7, 14, 20, tzinfo=UTC))
