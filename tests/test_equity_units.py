# ruff: noqa: E501  (JSON風コメントは日本語の長い文を含むため、行の長さの検査を外す)
"""株・ETFの分割から、分割の前の日の最小数量を調整後の株数へ直す部品(equity_units)のテスト。

確かめること:
- 比は「日 < 分割の日」の日だけに掛かる。分割の日の当日と、その後は基本の単位のまま
- 複数の分割は比の積になる。データ開始より前の分割は影響しない
- 読んでよい終わりの日(end)以降の分割は読まず、未確認の銘柄として記録する
- 未来の分割を知った後も、分割より前の判断と円は変わらない
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import numpy as np
import pytest

from fx_trader.predict.accumulate_sell import contribution_days, simulate_symbol
from fx_trader.predict.equity_units import (
    load_unit_factors,
    lot_base_for,
    lot_units_by_day,
    min_unit_by_day,
    split_events_from_data,
    unit_factors_from_data,
)

_EPOCH = dt.date(1970, 1, 1)


# {
#   "責務": {"_day": "ISOの日付を日の番号(1970-01-01からの日数)にする"},
#   "処理": ["日付を1970-01-01からの日数にする"],
#   "引数": {"text": "YYYY-MM-DD"},
#   "戻り値": {"number": "日の番号"}
# }
def _day(text: str) -> int:
    return (dt.date.fromisoformat(text) - _EPOCH).days


# {
#   "責務": {"test_ratio_applies_only_before_split_day": "分割の日より前だけ比が掛かる"},
#   "処理": ["1回の分割(比4)を入れ、各日の最小数量を求める", "分割の日の前後の値を確かめる"],
#   "引数": {},
#   "戻り値": []
# }
def test_ratio_applies_only_before_split_day():
    days = np.arange(_day("2024-01-01"), _day("2024-01-10"))
    split = _day("2024-01-05")
    units = min_unit_by_day(days, 1.0, [(split, 4.0)])
    assert list(units[days < split]) == [4.0, 4.0, 4.0, 4.0]
    assert list(units[days >= split]) == [1.0] * 5


# {
#   "責務": {"test_multiple_splits_multiply": "複数の分割は比の積になることを確かめる"},
#   "処理": ["2回の分割(比2と比5)を入れ、3区間の値を確かめる"],
#   "引数": {},
#   "戻り値": []
# }
def test_multiple_splits_multiply():
    days = np.arange(_day("2024-01-01"), _day("2024-01-10"))
    first, second = _day("2024-01-04"), _day("2024-01-07")
    units = min_unit_by_day(days, 1.0, [(first, 2.0), (second, 5.0)])
    assert units[days < first].tolist() == [10.0] * 3
    assert units[(days >= first) & (days < second)].tolist() == [5.0] * 3
    assert units[days >= second].tolist() == [1.0] * 3


# {
#   "責務": {"test_split_before_data_has_no_effect": "データより前の分割は影響しない"},
#   "処理": ["データより前の日に分割を入れ、全日の値が基本の単位のままか確かめる"],
#   "引数": {},
#   "戻り値": []
# }
def test_split_before_data_has_no_effect():
    days = np.arange(_day("2024-01-01"), _day("2024-01-10"))
    units = min_unit_by_day(days, 1.0, [(_day("2019-06-25"), 2.0)])
    assert units.tolist() == [1.0] * len(days)


# {
#   "責務": {"test_invalid_ratio_and_unit_raise": "正でない比や単位はエラーにすることを確かめる"},
#   "処理": ["比0、比の負の値、基本の単位0、比の無限大を順に入れる"],
#   "引数": {},
#   "戻り値": []
# }
@pytest.mark.parametrize(
    ("base", "ratio"), [(1.0, 0.0), (1.0, -2.0), (0.0, 2.0), (1.0, float("inf"))]
)
def test_invalid_ratio_and_unit_raise(base, ratio):
    days = np.arange(_day("2024-01-01"), _day("2024-01-03"))
    with pytest.raises(ValueError):
        min_unit_by_day(days, base, [(_day("2024-01-02"), ratio)])


# {
#   "責務": {"test_held_split_is_not_read": "end 以降の分割は読まず未確認として返すことを確かめる"},
#   "処理": ["end より前の分割1件と、end 以降の分割1件を持つ銘柄を作り、読み込む",
#     "保留期間の分割の比は表に入らず、件数があるので未確認になる"],
#   "引数": {},
#   "戻り値": []
# }
def test_held_split_is_not_read():
    data = {
        "銘柄": {
            "A.T": {
                "splits": [{"date": "2024-03-01", "ratio": 2.0}],
                "held_after_end": 0,
            },
            "B.T": {"splits": [], "held_after_end": 1},
        }
    }
    events, unresolved = split_events_from_data(data, "2026-08-29", _day_iso)
    assert events["A.T"] == [(_day("2024-03-01"), 2.0)]
    assert events["B.T"] == []
    assert unresolved == ["B.T"]


# {
#   "責務": {"_day_iso": "読み込み関数に渡す、ISOの日付から日の番号への変換"},
#   "処理": ["_day を呼ぶ"],
#   "引数": {"text": "YYYY-MM-DD"},
#   "戻り値": {"number": "日の番号"}
# }
def _day_iso(text: str) -> int:
    return _day(text)


# {
#   "責務": {"test_future_split_after_end_changes_nothing": "end 後の分割で結果が変わらない"},
#   "処理": ["end 後の分割(比3)を足す", "2つの表の最小数量が全日一致することを確かめる"],
#   "引数": {},
#   "戻り値": []
# }
def test_future_split_after_end_changes_nothing():
    base = {
        "銘柄": {"A.T": {"splits": [{"date": "2024-03-01", "ratio": 2.0}], "held_after_end": 0}}
    }
    later = {
        "銘柄": {
            "A.T": {
                "splits": [
                    {"date": "2024-03-01", "ratio": 2.0},
                    {"date": "2026-10-01", "ratio": 3.0},
                ],
                "held_after_end": 1,
            }
        }
    }
    days = np.arange(_day("2024-01-01"), _day("2026-08-01"))
    first, _ = split_events_from_data(base, "2026-08-29", _day_iso)
    second, _ = split_events_from_data(later, "2026-08-29", _day_iso)
    assert second == first
    assert (
        min_unit_by_day(days, 1.0, first["A.T"]).tolist()
        == min_unit_by_day(days, 1.0, second["A.T"]).tolist()
    )


# {
#   "責務": {"test_inserted_split_keeps_yen_results": "分割を知った後も前の円の結果が変わらない"},
#   "処理": [
#     "分割より前の日に切り、知らない世界と知った後の世界を作る",
#     "両方で積立ての模擬を走らせ、時価・損益・買付と売却の円・回数が全日一致することを確かめる",
#     "分割をまたぐ保有は比べない(分割の後の保有は、株数の扱いが変わるため)"
#   ],
#   "引数": {},
#   "戻り値": []
# }
def test_inserted_split_keeps_yen_results():
    rng = np.random.default_rng(7)
    n = 400
    days_all = np.arange(_day("2022-01-03"), _day("2022-01-03") + n)
    adjusted = 80.0 * np.exp(np.cumsum(rng.normal(0.0005, 0.03, n)))
    opens_adj = adjusted * np.exp(rng.normal(0.0, 0.005, n))
    split_at = int(n * 0.6)
    ratio = 4.0
    split_day = int(days_all[split_at])
    # 分割の前に知らなかった世界: 分割の前の価格は比の分だけ高い（未調整の生の価格）
    raw_c = np.where(days_all < split_day, adjusted * ratio, adjusted)
    raw_o = np.where(days_all < split_day, opens_adj * ratio, opens_adj)
    # 分割を知った後の世界: 分割の前の価格を比で割り、最小数量を比の分だけ多くする
    days = days_all[:split_at]
    contrib = contribution_days(days, "monthly")
    amount = 9000.0 / len(contrib)
    common = dict(
        slot=9000.0, cost=0.002, contrib_idx=contrib, amount=amount, target=0.05, stop=-0.2
    )
    before = simulate_symbol(days, raw_o[:split_at], raw_c[:split_at], unit=1.0, **common)
    units = min_unit_by_day(days, 1.0, [(split_day, ratio)])
    after = simulate_symbol(days, opens_adj[:split_at], adjusted[:split_at], unit=units, **common)
    assert np.allclose(before.value, after.value)
    assert np.allclose(before.pnl, after.pnl)
    assert before.buys == after.buys
    assert before.buy_failed == after.buy_failed
    assert before.sells == after.sells
    assert np.isclose(before.spent_total, after.spent_total)
    assert np.isclose(before.proceeds_total, after.proceeds_total)
    assert np.array_equal(before.starved, after.starved)


# {
#   "責務": {"test_unit_factor_scales_every_day": "倍率は全日の最小数量に掛かることを確かめる"},
#   "処理": [
#     "倍率100だけを入れ、全日の最小数量が100になることを確かめる",
#     "分割(比2)と倍率100を同時に入れ、分割の前は200、後は100になることを確かめる"
#   ],
#   "引数": {},
#   "戻り値": []
# }
def test_unit_factor_scales_every_day():
    days = np.arange(_day("2024-01-01"), _day("2024-01-06"))
    assert min_unit_by_day(days, 1.0, [], factor=100.0).tolist() == [100.0] * 5
    split = _day("2024-01-03")
    units = min_unit_by_day(days, 1.0, [(split, 2.0)], factor=100.0)
    assert units[days < split].tolist() == [200.0] * 2
    assert units[days >= split].tolist() == [100.0] * 3


# {
#   "責務": {"test_invalid_factor_raises": "正でない倍率はエラーにすることを確かめる"},
#   "処理": ["0、負の値、無限大、非数を順に入れ、ValueError になることを確かめる"],
#   "引数": {},
#   "戻り値": []
# }
@pytest.mark.parametrize("factor", [0.0, -100.0, float("inf"), float("nan")])
def test_invalid_factor_raises(factor):
    days = np.arange(_day("2024-01-01"), _day("2024-01-03"))
    with pytest.raises(ValueError):
        min_unit_by_day(days, 1.0, [], factor=factor)


# {
#   "責務": {"test_unit_factors_from_data": "表から調整の倍率だけを取り出すことを確かめる"},
#   "処理": [
#     "倍率のある銘柄と無い銘柄を持つ表を作る",
#     "倍率のある銘柄だけが辞書に入り、値が数値で返ることを確かめる",
#     "倍率が0の表はエラーになることを確かめる"
#   ],
#   "引数": {},
#   "戻り値": []
# }
def test_unit_factors_from_data():
    data = {
        "銘柄": {
            "1321.T": {"splits": [], "held_after_end": 1, "調整の倍率": 100.0},
            "A.T": {"splits": [], "held_after_end": 0},
        }
    }
    assert unit_factors_from_data(data) == {"1321.T": 100.0}
    with pytest.raises(ValueError):
        unit_factors_from_data({"銘柄": {"X.T": {"splits": [], "調整の倍率": 0.0}}})


# {
#   "責務": {"test_factor_does_not_clear_unresolved": "倍率があっても保留の分割は未確認のままを確かめる"},
#   "処理": [
#     "保留期間の分割があり倍率を持つ銘柄を読み込み、未確認の一覧に残ることを確かめる",
#     "分割の表には件が入らないことを確かめる"
#   ],
#   "引数": {},
#   "戻り値": []
# }
def test_factor_does_not_clear_unresolved():
    data = {"銘柄": {"1321.T": {"splits": [], "held_after_end": 1, "調整の倍率": 100.0}}}
    events, unresolved = split_events_from_data(data, "2026-08-29", _day_iso)
    assert events["1321.T"] == []
    assert unresolved == ["1321.T"]


# {
#   "責務": {"test_config_has_factor_for_1321": "分割の表に1321.Tの倍率100が入っていることを確かめる"},
#   "処理": ["config/equity_splits.json を読み、倍率が {1321.T: 100.0} だけか確かめる"],
#   "引数": {},
#   "戻り値": []
# }
def test_config_has_factor_for_1321():
    path = Path(__file__).resolve().parents[1] / "config" / "equity_splits.json"
    assert load_unit_factors(path) == {"1321.T": 100.0}


# {
#   "責務": {"test_lot_override_replaces_only_the_listed_symbol": "単元の上書きは一覧の銘柄だけに効き、他は市場の既定の単元のままになることを確かめる"},
#   "処理": ["上書きに1321.Tの1と1306.Tの10を入れ、各銘柄の基本の単位を求める", "一覧に無い銘柄は既定の単元を返すことを確かめる"],
#   "引数": {},
#   "戻り値": []
# }
def test_lot_override_replaces_only_the_listed_symbol():
    overrides = {"1321.T": 1.0, "1306.T": 10.0}
    assert lot_base_for("1321.T", 100.0, overrides) == 1.0
    assert lot_base_for("1306.T", 100.0, overrides) == 10.0
    assert lot_base_for("7203.T", 100.0, overrides) == 100.0
    assert lot_base_for("1321.T", 100.0, {}) == 100.0


# {
#   "責務": {"test_invalid_lot_override_raises": "0以下や有限でない単元の上書きはエラーにすることを確かめる"},
#   "処理": ["0、負の数、無限大を入れ、ValueError になることを確かめる"],
#   "引数": {},
#   "戻り値": []
# }
@pytest.mark.parametrize("bad", [0.0, -1.0, float("inf")])
def test_invalid_lot_override_raises(bad):
    with pytest.raises(ValueError):
        lot_base_for("1321.T", 100.0, {"1321.T": bad})


# {
#   "責務": {"test_1321_lot_equals_one_unit_with_factor_100": "1321.Tの1口に調整の倍率100を掛けると、元の版1と同じ100調整株になることを確かめる（二重掛けの回帰テスト）"},
#   "処理": ["上書き1を基本の単位にし、倍率100を掛けて日ごとの最小数量を求める", "全日が100（1口の代金は100調整株）になることを確かめる", "基本の単位を100のまま倍率を掛けた誤り（10000）にならないことを確かめる"],
#   "引数": {},
#   "戻り値": []
# }
def test_1321_lot_equals_one_unit_with_factor_100():
    days = np.array([_day("2021-12-07"), _day("2026-08-28")])
    base = lot_base_for("1321.T", 100.0, {"1321.T": 1.0})
    units = min_unit_by_day(days, base, [], 100.0)
    assert units.tolist() == [100.0, 100.0]


# {
#   "責務": {"test_1306_lot_of_ten_units_follows_split": "1306.Tの10口は、分割の前の日だけ分割の比を掛けた株数になることを確かめる"},
#   "処理": ["上書き10を基本の単位にし、分割の比10（2026-03-30）を入れて日ごとの最小数量を求める", "分割の前は100、後は10になることを確かめる"],
#   "引数": {},
#   "戻り値": []
# }
def test_1306_lot_of_ten_units_follows_split():
    days = np.array([_day("2026-03-27"), _day("2026-03-30"), _day("2026-08-28")])
    base = lot_base_for("1306.T", 100.0, {"1306.T": 10.0})
    units = min_unit_by_day(days, base, [(_day("2026-03-30"), 10.0)], 1.0)
    assert units.tolist() == [100.0, 10.0, 10.0]


# {
#   "責務": {"test_scoreboard_jp_lot_overrides_match_the_registered_units": "scoreboard の日本株の単元の上書きが登録の値（1321.T=1口、1306.T=10口）で、上書きは日本株の一覧の銘柄だけを指すことを確かめる"},
#   "処理": ["config/scoreboard.toml を読み、日本株の銘柄と上書きを比べる", "個別株（7203.T など）は上書きに無いことを確かめる"],
#   "引数": {},
#   "戻り値": []
# }
def test_scoreboard_jp_lot_overrides_match_the_registered_units():
    import tomllib

    path = Path(__file__).resolve().parents[1] / "config" / "scoreboard.toml"
    jp = tomllib.loads(path.read_text(encoding="utf-8"))["equity_daily"]["markets"]["jp"]
    assert jp["lot_overrides"] == {"1321.T": 1, "1306.T": 10}
    assert set(jp["lot_overrides"]) <= set(jp["symbols"])
    assert "7203.T" not in jp["lot_overrides"]


# {
#   "責務": {"test_lot_units_by_day_applies_override_once": "上書きの口数と分割の比は1回ずつ掛かり、二重掛けにならないことを確かめる"},
#   "処理": ["1306.T(10口・分割10倍)は分割の前が100株、後が10株になることを確かめる", "1321.T(1口・倍率100)は全日100株になることを確かめる", "上書きの無い銘柄は市場の単元のままになることを確かめる"],
#   "引数": [],
#   "戻り値": []
# }
def test_lot_units_by_day_applies_override_once():
    split = _day("2026-03-30")
    days = np.array([_day("2026-03-27"), split, _day("2026-04-01")])
    units = lot_units_by_day(days, 100.0, "1306.T", {"1306.T": 10.0}, [(split, 10.0)], 1.0)
    assert units.tolist() == [100.0, 10.0, 10.0]
    units_1321 = lot_units_by_day(days, 100.0, "1321.T", {"1321.T": 1.0}, [], 100.0)
    assert units_1321.tolist() == [100.0, 100.0, 100.0]
    units_other = lot_units_by_day(days, 100.0, "7203.T", {"1321.T": 1.0}, [], 1.0)
    assert units_other.tolist() == [100.0, 100.0, 100.0]
