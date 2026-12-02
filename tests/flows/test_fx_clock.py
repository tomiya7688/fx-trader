import datetime as dt

from fx_trader.flows import fx_clock


def _utc(y, m, d, h=0, mi=0):
    return dt.datetime(y, m, d, h, mi, tzinfo=dt.UTC)


def test_ny_close_moves_with_us_dst():
    # 冬(米標準時): NY17時 = UTC22時 = 日本7時。夏(米夏時間): UTC21時 = 日本6時
    assert fx_clock.ny_close_utc(dt.date(2026, 1, 15)) == _utc(2026, 1, 15, 22)
    assert fx_clock.ny_close_utc(dt.date(2026, 7, 15)) == _utc(2026, 7, 15, 21)
    assert fx_clock.jst_hour(fx_clock.ny_close_utc(dt.date(2026, 1, 15))) == 7
    assert fx_clock.jst_hour(fx_clock.ny_close_utc(dt.date(2026, 7, 15))) == 6


def test_london_fix_moves_with_uk_dst():
    # ロンドン16時: 冬はUTC16時(日本1時)、夏はUTC15時(日本0時)
    assert fx_clock.london_fix_utc(dt.date(2026, 1, 15)) == _utc(2026, 1, 15, 16)
    assert fx_clock.london_fix_utc(dt.date(2026, 7, 15)) == _utc(2026, 7, 15, 15)


def test_us_and_uk_dst_differ_in_transition_weeks():
    # 2026年: 米は3/8、英は3/29に夏時間へ。3/10はNYだけ夏時間
    d = dt.date(2026, 3, 10)
    assert fx_clock.ny_close_utc(d) == _utc(2026, 3, 10, 21)
    assert fx_clock.london_fix_utc(d) == _utc(2026, 3, 10, 16)


def test_tokyo_nakane_is_fixed_in_jst():
    # 仲値は日本時間9時55分(日本は夏時間なし): UTC0時55分
    assert fx_clock.tokyo_fix_utc(dt.date(2026, 7, 15)) == _utc(2026, 7, 15, 0, 55)
    assert fx_clock.tokyo_fix_utc(dt.date(2026, 1, 15)) == _utc(2026, 1, 15, 0, 55)
