"""週明けの行(為替の週末を数えない指標の条件)と、足した行の判定のテスト。
docs/features/prediction-scoreboard.md の「週明けの行」。"""

import dataclasses
import importlib.util
import json
from decimal import Decimal
from pathlib import Path

import numpy as np
import pytest

from fx_trader.predict import features
from fx_trader.predict import scoreboard as sb
from fx_trader.predict.series import Series
from fx_trader.storage import Bar, Store

_spec = importlib.util.spec_from_file_location(
    "scoreboard_run", Path(__file__).resolve().parents[2] / "scripts/research/scoreboard_run.py"
)
runner = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(runner)

MINUTE_MS = 60_000
HOUR_MS = 60 * MINUTE_MS
# 2022-01-03(月) 00:00 UTC
MONDAY_MS = 1_641_168_000_000
GROUPS = ("trend", "levels", "round", "events")


# {
#   "責務": {"_week_series": "金曜21時55分から日曜21時5分まで閉じる為替の合成の1分足を作る"},
#   "引数": {"weeks": "週の数", "seed": "乱数の種", "hole": "追加で抜く期間(開始と終了のミリ秒)"},
#   "戻り値": {"series": "1分足"}
# }
def _week_series(weeks: int, seed: int = 0, hole: tuple[int, int] | None = None) -> Series:
    ts = MONDAY_MS + np.arange(weeks * 7 * 1440, dtype=np.int64) * MINUTE_MS
    since = (ts - MONDAY_MS) % (7 * 24 * HOUR_MS)
    opened = (since < (4 * 24 + 21) * HOUR_MS + 55 * MINUTE_MS) | (
        since >= (6 * 24 + 21) * HOUR_MS + 5 * MINUTE_MS
    )
    if hole is not None:
        opened &= (ts < hole[0]) | (ts >= hole[1])
    ts = ts[opened]
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.0002, len(ts))))
    return Series(ts, close.copy(), close * 1.0001, close * 0.9999, close, close * 0.00002)


# {
#   "責務": {"_build": "物差しと同じ群の特徴を作る"},
#   "引数": {"series": "1分足", "closed": "週末を数えないか"},
#   "戻り値": {"found": "特徴"}
# }
def _build(series: Series, closed: bool) -> features.Features:
    return features.build_features(
        series, step_min=60, others={}, groups=GROUPS, weekend_closed=closed
    )


def test_open_time_skips_only_the_weekend():
    friday = MONDAY_MS + 4 * 24 * HOUR_MS + 22 * HOUR_MS
    sunday = MONDAY_MS + 6 * 24 * HOUR_MS + 21 * HOUR_MS
    got = features.open_time(np.array([friday - HOUR_MS, friday, friday + HOUR_MS, sunday]))
    assert got[1] - got[0] == HOUR_MS
    assert got[1] == got[2] == got[3]
    assert features.open_time(np.array([sunday + HOUR_MS]))[0] - got[3] == HOUR_MS
    # 平日は時刻の差のまま
    day = features.open_time(np.array([MONDAY_MS, MONDAY_MS + 30 * HOUR_MS]))
    assert day[1] - day[0] == 30 * HOUR_MS


def test_monday_rows_exist_only_when_the_weekend_is_not_counted():
    series = _week_series(12)
    current, fixed = _build(series, False), _build(series, True)
    # 10週目の月曜の 03:00 から 12:00
    start = MONDAY_MS + 9 * 7 * 24 * HOUR_MS
    window = (start + 3 * HOUR_MS, start + 12 * HOUR_MS)
    count = lambda f: int(((f.ts_ms >= window[0]) & (f.ts_ms <= window[1])).sum())  # noqa: E731
    assert count(current) == 0
    assert count(fixed) == 10
    # 今の行は全部残り、同じ値
    keep = np.isin(fixed.ts_ms, current.ts_ms)
    assert keep.sum() == len(current.ts_ms)
    np.testing.assert_array_equal(fixed.matrix[keep], current.matrix)


def test_weekday_holes_are_still_counted():
    # 水曜に20時間の穴。週末ではないので、どちらの数え方でも行の作り方は同じ
    start = MONDAY_MS + 9 * 7 * 24 * HOUR_MS + 2 * 24 * HOUR_MS
    series = _week_series(12, hole=(start, start + 20 * HOUR_MS))
    after = (start + 20 * HOUR_MS, start + 40 * HOUR_MS)
    current, fixed = _build(series, False), _build(series, True)
    pick = lambda f: f.ts_ms[(f.ts_ms >= after[0]) & (f.ts_ms < after[1])]  # noqa: E731
    np.testing.assert_array_equal(pick(current), pick(fixed))


def test_monday_features_do_not_use_later_bars():
    series = _week_series(12)
    at = MONDAY_MS + 9 * 7 * 24 * HOUR_MS + 5 * HOUR_MS
    cut = np.searchsorted(series.ts_ms, at)
    factor = np.where(np.arange(len(series.ts_ms)) >= cut, 3.0, 1.0)
    prices = (series.open, series.high, series.low, series.close)
    other = Series(series.ts_ms, *(value * factor for value in prices), series.spread)
    before, after = _build(series, True), _build(other, True)
    keep, again = before.ts_ms <= at, after.ts_ms <= at
    assert np.any(before.ts_ms[keep] == at)
    np.testing.assert_array_equal(before.ts_ms[keep], after.ts_ms[again])
    np.testing.assert_array_equal(before.matrix[keep], after.matrix[again])


def test_make_rows_passes_the_option_and_keeps_missing_previous_day():
    series = _week_series(12)
    current = sb.make_rows(series, 240, 60, GROUPS, "fx", 0)
    fixed = sb.make_rows(series, 240, 60, GROUPS, "fx", 0, weekend_closed=True)
    added = ~np.isin(fixed.ts_ms, current.ts_ms)
    assert added.sum() > 0
    names = sb.volatility_columns(series, np.arange(11_000, 11_001), 240)[1]
    # 日曜は閉じているので、月曜の1日前の荒さは欠けたまま残す
    assert np.isnan(fixed.vol[added][:, names.index("vol_prev_day")]).any()


# {
#   "責務": {"_predictions": "指定の時刻と誤差を持つ、手作りの予想を作る"},
#   "引数": {
#     "ts": "予測の時刻", "error": "大きさの予想の誤差(価格差)", "p": "上がる確率",
#     "size": "予想の大きさ(価格差)", "change": "実際の変化(価格差)"
#   },
#   "戻り値": {"found": "予想"}
# }
def _predictions(ts, error=0.0, p=0.5, change=0.1, size=None) -> sb.Predictions:
    n = len(ts)
    change = np.broadcast_to(np.asarray(change, dtype=float), (n,)).copy()
    size = np.abs(change) + error if size is None else np.full(n, size)
    return sb.Predictions(
        ts_ms=np.asarray(ts, dtype=np.int64),
        symbol=np.zeros(n, dtype=np.int16),
        change=change,
        close=np.full(n, 100.0),
        spread=np.full(n, 0.002),
        p_up=np.broadcast_to(np.asarray(p, dtype=float), (n,)).copy(),
        size=np.asarray(size, dtype=float),
        low=change - 0.1,
        high=change + 0.1,
        base_size=np.abs(change) + 0.05,
        cost=np.full(n, 0.0001),
        overlap=4,
    )


def test_split_added_matches_time_and_symbol():
    base = _predictions([1, 2, 3])
    cand = _predictions([0, 1, 2, 3, 4])
    old, common, added = sb.split_added(base, cand)
    assert old.ts_ms.tolist() == common.ts_ms.tolist() == [1, 2, 3]
    assert added.ts_ms.tolist() == [0, 4]
    # 銘柄が違う行は同じ行ではない
    other = dataclasses.replace(cand, symbol=np.ones(5, dtype=np.int16))
    assert len(sb.split_added(base, other)[0].ts_ms) == 0


# {
#   "責務": {"_days": "1日1行の時刻を作る"},
#   "引数": {"days": "日の数", "shift": "時刻をずらす時間数"},
#   "戻り値": {"ts": "時刻"}
# }
def _days(days: int, shift: int = 0) -> np.ndarray:
    return MONDAY_MS + np.arange(days, dtype=np.int64) * 24 * HOUR_MS + shift * HOUR_MS


def test_coverage_report_accepts_good_added_rows_and_trades_only_when_profitable():
    base_ts, add_ts = _days(400, 12), _days(400, 3)
    ts = np.sort(np.concatenate([base_ts, add_ts]))
    rng = np.random.default_rng(1)
    change = rng.choice([-0.1, 0.1], len(ts))
    base = _predictions(base_ts, change=change[np.isin(ts, base_ts)])
    # 足した行は大きさが当たり、向きも当たって費用を超える
    good = _predictions(ts, change=change, p=0.5 + 0.3 * np.sign(change))
    old, common, added = sb.split_added(base, good)
    same = dataclasses.replace(good, p_up=np.where(np.isin(ts, base_ts), 0.5, good.p_up))
    report = sb.coverage_report(base, same)
    assert report["add_rows"] is True
    assert report["trade_added"] is True
    assert report["rows"] == {"common": 400, "added": 400, "dropped": 0}
    # 足した行が半々の予想なら、足すが建てない
    flat = sb.coverage_report(base, _predictions(ts, change=change))
    assert flat["add_rows"] is True
    assert flat["trade_added"] is False


def test_coverage_report_rejects_bad_added_rows_and_worse_common_rows():
    base_ts, add_ts = _days(400, 12), _days(400, 3)
    ts = np.sort(np.concatenate([base_ts, add_ts]))
    change = np.random.default_rng(2).choice([-0.1, 0.1], len(ts))
    base = _predictions(base_ts, change=change[np.isin(ts, base_ts)])
    added = np.isin(ts, add_ts)
    # 足した行の大きさが基準(誤差0.05)より悪い
    wide = _predictions(ts, change=change, size=0.1)
    wide = dataclasses.replace(wide, size=np.where(added, 0.4, 0.1))
    report = sb.coverage_report(base, wide)
    assert report["add_rows"] is False
    assert any("基準" in r for r in report["reasons"])
    # 共通の行の大きさが悪くなる
    worse = dataclasses.replace(_predictions(ts, change=change), size=np.where(added, 0.1, 0.3))
    report = sb.coverage_report(base, worse)
    assert report["add_rows"] is False
    assert any("共通の行" in r for r in report["reasons"])
    # 足した行の向きが半々より悪い
    wrong = _predictions(ts, change=change)
    wrong = dataclasses.replace(wrong, p_up=np.where(added, 0.5 - 0.3 * np.sign(change), 0.5))
    report = sb.coverage_report(base, wrong)
    assert report["add_rows"] is False
    assert any("半々" in r for r in report["reasons"])


def test_coverage_report_needs_added_rows():
    base = _predictions(_days(40, 12))
    with pytest.raises(ValueError):
        sb.coverage_report(base, base)


def test_coverage_entry_records_yen_for_added_and_all_rows():
    base_ts, add_ts = _days(400, 12), _days(400, 3)
    ts = np.sort(np.concatenate([base_ts, add_ts]))
    change = np.random.default_rng(3).choice([-0.1, 0.1], len(ts))
    base = _predictions(base_ts, change=change[np.isin(ts, base_ts)])
    cand = _predictions(ts, change=change, p=0.5 + 0.3 * np.sign(change))
    entry = runner.coverage_entry(base, cand, 100_000, 20)
    assert sorted(entry["yen"]) == ["1", "20"]
    assert entry["yen"]["1"]["added"]["all"]["total_jpy"] > 0
    assert entry["summary"]["added"]["trades"] == 400
    json.dumps(entry, ensure_ascii=False)


def test_calendar_money_fills_idle_days_and_compounds():
    report = _load_report()
    daily = {"day": np.array([0, 2]), "money": np.array([100.0, -50.0])}
    found = report.calendar_money(daily, 100_000, 1.0)
    assert found["days"] == 3
    assert found["final_yen"] == pytest.approx(100_000 * 1.01 * 0.995)
    assert found["worst_day_yen"] == pytest.approx(-100_000 * 1.01 * 0.005)
    assert found["max_drawdown"] == pytest.approx(0.005)
    assert found["ruin_p"] == 0.0


def test_since_open_counts_hours_from_the_sunday_reopen():
    report = _load_report()
    sunday = MONDAY_MS - 3 * HOUR_MS  # 日曜21:00 UTC
    ts = np.array([sunday + HOUR_MS, sunday + 27 * HOUR_MS, sunday + 7 * 24 * HOUR_MS + HOUR_MS])
    assert report.hours_since_open(ts).tolist() == [1, 27, 1]


def test_causal_factor_is_the_weighted_median_of_older_days_only():
    report = _load_report()
    day = np.array([0, 0, 0, 1, 2, 3])
    size = np.array([1.0, 1.0, 4.0, 1.0, 1.0, 1.0])
    actual = np.array([2.0, 3.0, 2.0, 100.0, 1.0, 1.0])
    factor = report.causal_median_factor(day, actual, size, window=365, gap=2, min_rows=3)
    # 日0と1には2日以上前の行がない
    assert np.isnan(factor[:4]).all()
    # 日2は日0だけを使う。大きさを重みにした中央の比は0.5(重み4の行)
    assert factor[4] == pytest.approx(0.5)
    changed = actual.copy()
    changed[4:] = 1000.0
    assert report.causal_median_factor(day, changed, size, 365, 2, 3)[4] == pytest.approx(0.5)


def test_causal_factor_forgets_rows_older_than_the_window():
    report = _load_report()
    day = np.array([0, 10, 12])
    factor = report.causal_median_factor(
        day, np.array([9.0, 2.0, 1.0]), np.ones(3), window=5, gap=2, min_rows=1
    )
    assert factor[2] == pytest.approx(2.0)


# {
#   "責務": {"_load_report": "R51の稼ぎの分解の台本を読み込む"},
#   "引数": {},
#   "戻り値": {"module": "台本"}
# }
def _load_report():
    path = Path(__file__).resolve().parents[2] / "scripts/research/r51_monday_report.py"
    spec = importlib.util.spec_from_file_location("r51_report", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# {
#   "責務": {"_one_symbol": "1銘柄だけの為替の条件を作る"},
#   "引数": {},
#   "戻り値": {"config": "条件"}
# }
def _one_symbol() -> dict:
    market = {
        "source": "fxcm",
        "symbols": ["EUR_USD"],
        "start": "2022-01-01",
        "spread_percentile": 0,
    }
    return {
        "horizon_min": 60,
        "step_min": 60,
        "groups": list(GROUPS),
        "end": "2022-02-01",
        "markets": {"fx": market},
    }


# {
#   "責務": {"test_load_rows_stops_when_a_symbol_has_no_bars": "銘柄の足が1本も無ければ止まる"},
#   "処理": ["足の無い保存データから行を読む", "銘柄の名前のエラーと、控えが無いことを見る"],
#   "引数": {"tmp_path": "作業フォルダ"},
#   "戻り値": []
# }
def test_load_rows_stops_when_a_symbol_has_no_bars(tmp_path):
    db = tmp_path / "empty.sqlite3"
    Store(db).close()
    with pytest.raises(ValueError, match="EUR_USD の足がありません"):
        runner.load_rows(_one_symbol(), "fx", 0, db, tmp_path / "cache")
    assert not list((tmp_path / "cache").glob("rows-*"))


# {
#   "責務": {"test_load_rows_keeps_a_symbol_without_usable_rows": "行が作れない銘柄は止めない"},
#   "処理": ["数分だけの足を保存して行を読む", "行が0本で返ることを、控えからの読み直しでも見る"],
#   "引数": {"tmp_path": "作業フォルダ"},
#   "戻り値": []
# }
def test_load_rows_keeps_a_symbol_without_usable_rows(tmp_path):
    db = tmp_path / "short.sqlite3"
    store = Store(db)
    price = Decimal("1.1")
    store.upsert_bars(
        [
            Bar("fxcm", "EUR_USD", MONDAY_MS + i * MINUTE_MS, side, price, price, price, price,
                "file", None)
            for i in range(10)
            for side in ("bid", "ask")
        ]
    )  # fmt: skip
    store.close()
    for _ in range(2):
        rows = runner.load_rows(_one_symbol(), "fx", 0, db, tmp_path / "cache")
        assert len(rows.ts_ms) == 0


# {
#   "責務": {"test_table_shows_rows_of_each_symbol": "表に銘柄ごとの作った行の数が出る"},
#   "引数": {},
#   "戻り値": []
# }
def test_table_shows_rows_of_each_symbol():
    market = {"from": "a", "to": "b", "rows": 5, "leverage": 2.0, "variants": {}}
    run = {"logged_at": "t", "version": 3, "commit": "c", "device": "d", "capital_jpy": 100000}
    run |= {"decisions": [], "champion": "v"}
    run["markets"] = {"crypto": market | {"symbol_rows": {"BTC_JPY": 9944, "SOL": 0}}}
    assert "作った行: BTC_JPY 9944、SOL 0" in runner.table_text(run)
    run["markets"] = {"crypto": market}
    assert "作った行" not in runner.table_text(run)


# {
#   "責務": {"test_causal_factor_rejects_unsorted_days": "日が昇順でない行は止める"},
#   "引数": {},
#   "戻り値": []
# }
def test_causal_factor_rejects_unsorted_days():
    report = _load_report()
    with pytest.raises(ValueError, match="昇順"):
        report.causal_median_factor(np.array([5, 3]), np.ones(2), np.ones(2), min_rows=1)
