from dataclasses import replace
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal

import numpy as np
import pytest
from pipeline_data import REAL_CONFIG
from sklearn.linear_model import Ridge

from fx_trader.models import MINUTE_MS, Bar, to_ms
from fx_trader.predict import analog, cot, orchestrate, portfolio, rating
from fx_trader.predict.config import load_predict_config
from fx_trader.predict.features import Features, build_features, subset
from fx_trader.predict.labels import make_labels
from fx_trader.predict.orchestrate import (
    INDICATOR_EXPERTS,
    METHODS,
    SESSIONS,
    ExpertPanel,
    ExtraData,
    OrchestrationConfig,
    as_candidate,
    binned_ev,
    build_panel,
    combine,
    context_of,
    indicator_ev,
    performance_weights,
    select_experts,
    settled,
)
from fx_trader.predict.portfolio import Candidate, price_key
from fx_trader.predict.registry import _check_signals
from fx_trader.predict.series import Series
from fx_trader.predict.sessions import label_end_ms, prediction_window
from fx_trader.storage import Store

HOUR_MS = 3_600_000
DAY_MS = 24 * HOUR_MS
STEP_MS = 15 * MINUTE_MS
# 2026-03-03(火)の0時(UTC)。日の作り直しの境目と同じ
D0 = to_ms(datetime(2026, 3, 3, tzinfo=UTC))
FAR_MS = D0 + 1000 * DAY_MS
# 合算の結果のうち、行ごとの値の項目
ROW_KEYS = ("ts_ms", "direction", "ev", "cost", "stop_width", "atr", "hour", "vote", "weights")
DAYS = 6
NO_TRADE_MS = np.iinfo(np.int64).max


# {
#   "責務": {"make_config": "合成の価格の取引先の手数料と、指定の合算の値を持つ設定を作る"},
#   "処理": ["実際の設定を読み、手数料の表と合算の値を置き換える"],
#   "引数": {"changes": "合算の設定で置き換える値"},
#   "戻り値": {"config": "テスト用の設定"}
# }
def make_config(**changes):
    base = load_predict_config(REAL_CONFIG)
    values = {"refit_days": 1, "vol_days": 2} | changes
    return replace(
        base,
        fee_rates=base.fee_rates | {"gmo_x": 0.0},
        orchestration=replace(base.orchestration, **values),
    )


# {
#   "責務": {"walk_series": "乱歩の中値を持つ、欠けのない1分足を作る"},
#   "処理": ["種から作る乱歩を終値にし、前の終値を始値にして、高値と安値に幅を足す"],
#   "引数": {"days": "日数", "seed": "乱数の種"},
#   "戻り値": {"series": "D0から始まる1分足"}
# }
def walk_series(days=DAYS, seed=1):
    count = days * 1440
    rng = np.random.default_rng(seed)
    ts = D0 + np.arange(count, dtype=np.int64) * MINUTE_MS
    close = 100.0 + np.cumsum(rng.normal(0.0, 0.02, count))
    opened = np.concatenate(([100.0], close[:-1]))
    high = np.maximum(opened, close) + rng.uniform(0.0, 0.02, count)
    low = np.minimum(opened, close) - rng.uniform(0.0, 0.02, count)
    return Series(ts, opened, high, low, close, np.full(count, 0.002))


# {
#   "責務": {"perturbed": "指定の時刻までに終わらない足の、全部の価格を大きく変える"},
#   "処理": ["開始が指定の時刻以後の足の、価格とスプレッドを乱数で書き換える"],
#   "引数": {"series": "1分足", "from_ms": "この時刻以後に始まる足を変える"},
#   "戻り値": {"series": "書き換えた足"}
# }
def perturbed(series, from_ms):
    later = series.ts_ms >= from_ms
    rng = np.random.default_rng(99)
    count = int(later.sum())
    close = series.close.copy()
    close[later] = close[later] + rng.normal(3.0, 2.0, count)
    opened, high, low = series.open.copy(), series.high.copy(), series.low.copy()
    opened[later] = close[later] + rng.normal(0.0, 1.0, count)
    high[later] = np.maximum(opened[later], close[later]) + rng.uniform(0.0, 3.0, count)
    low[later] = np.minimum(opened[later], close[later]) - rng.uniform(0.0, 3.0, count)
    spread = series.spread.copy()
    spread[later] = spread[later] * 20
    return Series(series.ts_ms, opened, high, low, close, spread)


def truncated(series, end_ms):
    keep = series.ts_ms < end_ms
    return Series(*(getattr(series, name)[keep] for name in Series.__dataclass_fields__))


# {
#   "責務": {"signal_arrays": "指定の時刻の行を持つ、版の合図を作る"},
#   "処理": ["期待値の符号を向きにし、費用、損切りの幅、ATRは同じ値にする"],
#   "引数": {
#     "ts": "予測の時刻", "ev": "期待値", "cost": "往復の費用", "stop": "損切りの幅"
#   },
#   "戻り値": {"arrays": "load_signalsと同じ項目の配列"}
# }
def signal_arrays(ts, ev, cost=0.005, stop=0.3):
    ts = np.asarray(ts, dtype=np.int64)
    ev = np.broadcast_to(np.asarray(ev, dtype=np.float64), ts.shape).copy()
    direction = np.sign(ev).astype(np.int8)
    return {
        "ts_ms": ts,
        "direction": direction,
        "ev": ev,
        "cost": np.full(len(ts), cost),
        "stop_width": np.full(len(ts), stop),
        "atr": np.full(len(ts), stop / 2),
        "hour": ((ts // HOUR_MS + 9) % 24).astype(np.int8),
        "vote": direction.copy(),
    }


def make_candidate(version, arrays, *, horizon=15, step=15, symbol="XXX_JPY", **extra):
    values = {
        "version": version,
        "trial_id": 1,
        "source": "gmo_x",
        "symbol": symbol,
        "horizon_min": horizon,
        "step_min": step,
        "method": "logistic",
        "decision": "direction",
        "venue": "gmo_x",
        "venue_symbol": symbol,
        "signals": arrays,
        "holdout_ms": FAR_MS,
        "spread_table": None,
    }
    return Candidate(**(values | extra))


# {
#   "責務": {"two_versions": "3日目の後の行を持つ、行の一部が重ならない2つの版を作る"},
#   "処理": ["15分ごとの行を作り、版ごとに一部の行を除いて、乱数の期待値を入れる"],
#   "引数": {},
#   "戻り値": {"versions": "版の一覧"}
# }
def two_versions():
    ts = np.arange(D0 + 3 * DAY_MS, D0 + DAYS * DAY_MS, STEP_MS, dtype=np.int64)
    rng = np.random.default_rng(5)
    first = ts[np.arange(len(ts)) % 7 != 0]
    second = ts[np.arange(len(ts)) % 5 != 0]
    return [
        make_candidate("a", signal_arrays(first, rng.normal(0.0, 0.05, len(first)))),
        make_candidate("b", signal_arrays(second, rng.normal(0.0, 0.05, len(second)), cost=0.007)),
    ]


# {
#   "責務": {"assert_known_equal": "判断の時刻までに分かる表の値が、2つの表で同じか確かめる"},
#   "処理": [
#     "時刻までの行の予想役の値、場面、基本の値を比べる",
#     "時刻までに確定した取引の結果と正解の変化を、確定の印も含めて比べる"
#   ],
#   "引数": {"first": "元の表", "second": "後の値を変えた表", "now_ms": "判断の時刻"},
#   "戻り値": []
# }
def assert_known_equal(first, second, now_ms):
    assert np.array_equal(first.ts_ms, second.ts_ms)
    rows = first.ts_ms <= now_ms
    assert rows.any()
    np.testing.assert_array_equal(first.ev[rows], second.ev[rows])
    np.testing.assert_array_equal(first.context[rows], second.context[rows])
    for name, values in first.base.items():
        np.testing.assert_array_equal(values[rows], second.base[name][rows])
    done = settled(first.settle_ms, now_ms)
    np.testing.assert_array_equal(done, settled(second.settle_ms, now_ms))
    np.testing.assert_array_equal(first.settle_ms[done], second.settle_ms[done])
    np.testing.assert_array_equal(first.pnl[done], second.pnl[done])
    known = settled(first.label_ms, now_ms)
    np.testing.assert_array_equal(known, settled(second.label_ms, now_ms))
    np.testing.assert_array_equal(first.change[known], second.change[known])


def test_settled():
    times = np.array([5, 10, 11, NO_TRADE_MS], dtype=np.int64)
    assert settled(times, 10).tolist() == [True, True, False, False]


def test_panel_contents():
    versions = two_versions()
    series = walk_series()
    panel = build_panel(versions, series, make_config())
    union = np.union1d(versions[0].signals["ts_ms"], versions[1].signals["ts_ms"])
    assert np.array_equal(panel.ts_ms, union)
    assert panel.names == ("a", "b", *INDICATOR_EXPERTS)
    shape = (len(union), len(panel.names))
    assert panel.ev.shape == panel.pnl.shape == panel.settle_ms.shape == shape
    for column, version in enumerate(versions):
        present = np.isin(union, version.signals["ts_ms"])
        np.testing.assert_array_equal(panel.ev[present, column], version.signals["ev"])
        assert np.isnan(panel.ev[~present, column]).all()
    # 基本の値は、行を持つ最初の版の値
    first = np.isin(union, versions[0].signals["ts_ms"])
    np.testing.assert_array_equal(panel.base["cost"], np.where(first, 0.005, 0.007))
    assert sorted(panel.base) == ["atr", "cost", "hour", "stop_width"]
    assert panel.base["hour"].dtype == np.int8
    # 指標の予想役にも、確定した行がたまった後の行には値がある
    assert np.isfinite(panel.ev[:, 2:]).mean() > 0.9
    # 期待値の大きさが費用を超えない行と、値がない行は取引がない
    with np.errstate(invalid="ignore"):
        trading = np.abs(panel.ev) > panel.base["cost"][:, None]
    assert not np.isfinite(panel.pnl[~trading]).any()
    assert (panel.settle_ms[~np.isfinite(panel.pnl)] == NO_TRADE_MS).all()
    assert (panel.settle_ms[np.isfinite(panel.pnl)] < NO_TRADE_MS).all()
    assert np.isfinite(panel.pnl).sum(axis=0).min() > 0
    assert panel.context.min() >= 0 and panel.context.max() <= 15
    # 正解の変化は、時間幅の後の終値との差
    bar = (panel.ts_ms - D0) // MINUTE_MS - 1
    inside = bar + 15 < len(series.ts_ms)
    expected = series.close[bar[inside] + 15] - series.close[bar[inside]]
    np.testing.assert_allclose(panel.change[inside], expected)
    assert np.isnan(panel.change[~inside]).all()
    np.testing.assert_array_equal(panel.label_ms, panel.ts_ms + 15 * MINUTE_MS)


def test_panel_trade_result_matches_simulation_table():
    versions = two_versions()
    series = walk_series()
    config = make_config()
    panel = build_panel(versions, series, config)
    # 1つの版の取引の結果は、同じ条件の模擬の表と同じ値
    anchor = versions[0]
    signals = dict(anchor.signals)
    signals["direction"] = np.where(
        np.abs(signals["ev"]) > signals["cost"], np.sign(signals["ev"]), 0
    ).astype(np.int8)
    table = portfolio._table_for(
        replace(anchor, signals=signals),
        portfolio.Options("market", 0.0),
        series,
        np.ones(len(signals["ts_ms"]), dtype=bool),
        config,
        None,
    )
    rows = np.searchsorted(panel.ts_ms, table.pred_ms[table.filled])
    np.testing.assert_allclose(
        panel.pnl[rows, 0], table.pnl_unit[table.filled] / table.risk_unit[table.filled]
    )
    assert np.isfinite(panel.pnl[:, 0]).sum() == table.filled.sum()


def test_settle_time_is_exit_plus_minute():
    count = 2 * 1440
    ts = D0 + np.arange(count, dtype=np.int64) * MINUTE_MS
    flat = np.full(count, 100.0)
    series = Series(ts, flat, flat, flat, flat, np.full(count, 0.002))
    when = D0 + DAY_MS + 2 * HOUR_MS
    version = make_candidate("v", signal_arrays([when], 1.0, stop=5.0))
    panel = build_panel([version], series, make_config())
    # 建てるのは1分後の足、時間幅の15分後の足の始値で決済する
    exit_ms = when + MINUTE_MS + 15 * MINUTE_MS
    assert panel.settle_ms[0, 0] == exit_ms + MINUTE_MS
    assert panel.pnl[0, 0] < 0
    assert not settled(panel.settle_ms, exit_ms)[0, 0]
    assert settled(panel.settle_ms, exit_ms + MINUTE_MS)[0, 0]


def test_panel_future_bars_ignored():
    versions = two_versions()
    series = walk_series()
    config = make_config()
    base = build_panel(versions, series, config)
    trades = base.settle_ms[:, 0][base.settle_ms[:, 0] < D0 + (DAYS - 1) * DAY_MS]
    cuts = [
        # 作り直しの境目と、その前後の行
        D0 + 4 * DAY_MS - STEP_MS,
        D0 + 4 * DAY_MS,
        D0 + 4 * DAY_MS + STEP_MS,
        D0 + 4 * DAY_MS + 7 * HOUR_MS + 8 * MINUTE_MS,
        D0 + 5 * DAY_MS,
        # 決済の足が始まる時刻。この足の値は、まだ分からない
        int(trades[len(trades) // 3]) - MINUTE_MS,
        int(trades[len(trades) // 2]) - MINUTE_MS,
        int(trades[-1]) - MINUTE_MS,
    ]
    for now_ms in cuts:
        for changed in (perturbed(series, now_ms), truncated(series, now_ms)):
            other = build_panel(versions, changed, config)
            assert_known_equal(base, other, now_ms)
        # 書き換えは、後の行の値には届く
        later = base.ts_ms > now_ms + DAY_MS // 2
        if later.any():
            moved = build_panel(versions, perturbed(series, now_ms), config)
            assert not np.array_equal(base.ev[later], moved.ev[later], equal_nan=True)


def test_panel_stops_at_earliest_holdout():
    versions = two_versions()
    holdout = D0 + 5 * DAY_MS
    versions[1] = replace(versions[1], holdout_ms=holdout)
    series = walk_series()
    config = make_config()
    panel = build_panel(versions, series, config)
    assert panel.ts_ms.max() < holdout
    assert panel.holdout_ms == holdout
    known = np.isfinite(panel.change)
    assert (panel.label_ms[known] <= holdout).all()
    assert (panel.settle_ms[np.isfinite(panel.pnl)] <= holdout + MINUTE_MS).all()
    other = build_panel(versions, perturbed(series, holdout), config)
    for name in ("ts_ms", "ev", "pnl", "settle_ms", "change", "label_ms", "context"):
        np.testing.assert_array_equal(getattr(panel, name), getattr(other, name))


def test_panel_day_horizon_trades_every_entry_row():
    # 木曜の日本時間9時から1日分。24時間後は平日か、金曜の全決済
    ts = np.arange(D0 + 2 * DAY_MS, D0 + 3 * DAY_MS, HOUR_MS, dtype=np.int64)
    version = make_candidate("day", signal_arrays(ts, 0.1, stop=50.0), horizon=11440, step=60)
    panel = build_panel([version], walk_series(), make_config())
    filled = panel.ts_ms[np.isfinite(panel.pnl[:, 0])]
    # 建てない時間帯(日本時間3時から7時)の行を除く、全部の行に結果がある
    hours = (ts // HOUR_MS + 9) % 24
    assert filled.tolist() == ts[(hours < 3) | (hours >= 7)].tolist()
    assert len(filled) == 20
    assert panel.label_ms[0] == ts[0] + DAY_MS


def test_panel_mapping_fits_prediction_window_rows_only():
    # 4時間先は、建てない時間帯と、全決済までが4時間未満の時刻を予想しない
    series = walk_series(days=12)
    ts = np.arange(D0 + 8 * DAY_MS, D0 + 11 * DAY_MS, 30 * MINUTE_MS, dtype=np.int64)
    version = make_candidate("four", signal_arrays(ts, 0.05), horizon=240, step=30)
    config = make_config()
    panel = build_panel([version], series, config)
    features = build_features(series, step_min=30, others={})
    train = subset(features, prediction_window(features.ts_ms, 240, market="fx"))
    change = make_labels(series, train.index, 240, market="fx").change
    ends = label_end_ms(train.ts_ms, 240, market="fx")
    for column, name in enumerate(INDICATOR_EXPERTS, start=1):
        expected = indicator_ev(name, train, change, ends, ts, config.orchestration)
        np.testing.assert_array_equal(panel.ev[:, column], expected)
    # 日本時間0時から7時の行は、予想の窓の外。対応を作る行にも、値を持つ行にもしない
    outside = (ts // HOUR_MS + 9) % 24 < 7
    assert outside.any()
    assert np.isnan(panel.ev[outside, 1:]).all()
    assert np.isfinite(panel.ev[~outside, 1:]).any(axis=0).all()


def test_panel_second_version_uses_shared_stop_width():
    flat_ms = D0 + np.arange(2 * 1440, dtype=np.int64) * MINUTE_MS
    flat = np.full(len(flat_ms), 100.0)
    series = Series(flat_ms, flat, flat, flat, flat, np.full(len(flat_ms), 0.002))
    both = D0 + DAY_MS + 2 * HOUR_MS
    only_second = both + HOUR_MS
    first = make_candidate("a", signal_arrays([both], 1.0, cost=0.005, stop=5.0))
    second = make_candidate("b", signal_arrays([both, only_second], 1.0, cost=0.007, stop=1.0))
    panel = build_panel([first, second], series, make_config())
    # 同じ行の取引は、最初の版の損切りの幅と費用で、どの予想役も同じR
    pnl_unit = panel.pnl[0, 0] * (5.0 + 0.005)
    assert pnl_unit < 0
    assert panel.pnl[0, 1] == panel.pnl[0, 0]
    # 最初の版にない行は、後の版の値を使う
    assert panel.pnl[1, 1] == pytest.approx(pnl_unit / (1.0 + 0.007))


def test_panel_trade_cut_by_missing_prices_stays_unsettled():
    count = 2 * 1440
    ts = D0 + np.arange(count, dtype=np.int64) * MINUTE_MS
    flat = np.full(count, 100.0)
    series = Series(ts, flat, flat, flat, flat, np.full(count, 0.002))
    end_ms = int(ts[-1]) + MINUTE_MS
    # 2行目は、時間幅が終わる前に価格がなくなる
    rows = [end_ms - 40 * MINUTE_MS, end_ms - 10 * MINUTE_MS]
    version = make_candidate("v", signal_arrays(rows, 1.0, stop=5.0))
    panel = build_panel([version], series, make_config())
    assert np.isfinite(panel.pnl[0, 0])
    assert np.isnan(panel.pnl[1, 0])
    assert panel.settle_ms[1, 0] == NO_TRADE_MS


@pytest.mark.parametrize(
    "change",
    [{"symbol": "YYY_JPY"}, {"horizon": 60}, {"step": 5}, {"venue": "gmo_fx"}],
)
def test_panel_rejects_mixed_versions(change):
    first, second = two_versions()
    arrays = second.signals
    options = {"symbol": change.get("symbol", "XXX_JPY")}
    options |= {key: value for key, value in change.items() if key != "symbol"}
    other = make_candidate("b", arrays, **options)
    with pytest.raises(ValueError, match="同じ"):
        build_panel([first, other], walk_series(), make_config())


def test_panel_rejects_empty_and_duplicate_versions():
    first, _ = two_versions()
    with pytest.raises(ValueError):
        build_panel([], walk_series(), make_config())
    with pytest.raises(ValueError):
        build_panel([first, first], walk_series(), make_config())
    with pytest.raises(ValueError, match="合図"):
        build_panel([replace(first, holdout_ms=D0)], walk_series(), make_config())


def test_panel_cell_limit(monkeypatch):
    versions = two_versions()
    series = walk_series()
    rows = len(np.union1d(versions[0].signals["ts_ms"], versions[1].signals["ts_ms"]))
    cells = rows * (len(versions) + len(INDICATOR_EXPERTS))
    build_panel(versions, series, make_config(max_cells=cells))

    def forbidden(*args, **kwargs):
        raise AssertionError("上限を超える表の特徴は作らない")

    monkeypatch.setattr(orchestrate, "build_features", forbidden)
    with pytest.raises(ValueError, match="max_cells"):
        build_panel(versions, series, make_config(max_cells=cells - 1))


# {
#   "責務": {"made_features": "指定の時刻と列の値を持つ特徴を作る"},
#   "処理": ["指定の列を行列にする。指定のない指標の列は乱数にする"],
#   "引数": {"ts": "予測の時刻", "columns": "列の名前と値", "seed": "乱数の種"},
#   "戻り値": {"features": "特徴"}
# }
def made_features(ts, columns=None, seed=3):
    names = (*INDICATOR_EXPERTS[:-1], "adx", "atr_rate")
    rng = np.random.default_rng(seed)
    matrix = rng.normal(0.0, 1.0, (len(ts), len(names))).astype(np.float32)
    for name, values in (columns or {}).items():
        matrix[:, names.index(name)] = values
    return Features(np.asarray(ts, dtype=np.int64), matrix, names, np.arange(len(ts)))


@pytest.mark.parametrize("name", INDICATOR_EXPERTS)
def test_indicator_ev_uses_settled_only(name):
    ts = D0 + np.arange(12 * 96, dtype=np.int64) * STEP_MS
    features = made_features(ts)
    rng = np.random.default_rng(4)
    change = rng.normal(0.0, 1.0, len(ts))
    # 正解の終わりは5時間後。作り直しの境目の直前の行は、境目で確定していない
    label_ms = ts + 5 * HOUR_MS
    config = OrchestrationConfig(refit_days=1)
    base = indicator_ev(name, features, change, label_ms, ts, config)
    assert np.isfinite(base[-96:]).all()
    for now_ms in (D0 + 5 * DAY_MS, D0 + 8 * DAY_MS, D0 + 9 * DAY_MS + 7 * HOUR_MS):
        later = label_ms > now_ms
        moved = np.where(later, rng.normal(500.0, 100.0, len(ts)), change)
        other = indicator_ev(name, features, moved, label_ms, ts, config)
        rows = ts <= now_ms
        np.testing.assert_array_equal(base[rows], other[rows])
        assert not np.array_equal(base[~rows], other[~rows], equal_nan=True)
        # 判断の時刻の行だけを求めても、同じ値
        single = indicator_ev(name, features, moved, label_ms, np.array([now_ms]), config)
        np.testing.assert_array_equal(single, base[ts == now_ms])


@pytest.mark.parametrize("name", ["rsi", "hour"])
def test_indicator_ev_needs_rows(name):
    # 初日に199行か200行が確定し、翌日の行の値を求める
    for count, ready in ((199, False), (200, True)):
        early = D0 + np.arange(count, dtype=np.int64) * MINUTE_MS
        # 翌日と同じ時と曜日の組がある列にする
        late = D0 + DAY_MS + np.arange(3, dtype=np.int64) * MINUTE_MS
        ts = np.concatenate((early, late))
        features = made_features(ts, {"rsi": np.zeros(len(ts))})
        change = np.ones(len(ts))
        config = OrchestrationConfig(refit_days=1)
        values = indicator_ev(name, features, change, ts + MINUTE_MS, ts, config)
        assert np.isnan(values[:count]).all()
        assert np.isfinite(values[count:]).all() == ready
        assert np.isnan(values[count:]).all() == (not ready)


def test_indicator_ev_ignores_rows_without_answer():
    ts = D0 + np.arange(300, dtype=np.int64) * MINUTE_MS
    ts = np.concatenate((ts, [D0 + DAY_MS]))
    change = np.ones(len(ts))
    change[:150] = np.nan
    config = OrchestrationConfig(refit_days=1)
    values = indicator_ev("rsi", made_features(ts), change, ts + MINUTE_MS, ts, config)
    assert np.isnan(values[-1])


def test_indicator_ev_bin_means():
    # 値の小さい順の5つの区分で、変化の平均が区分の番号になる
    ts = np.concatenate((D0 + np.arange(500, dtype=np.int64) * MINUTE_MS, [D0 + DAY_MS] * 1))
    column = np.concatenate((np.arange(500) % 100, [0])).astype(np.float64)
    change = np.floor(column / 20)
    config = OrchestrationConfig(refit_days=1)
    features = made_features(ts, {"rsi": column})
    targets = D0 + DAY_MS
    for value, expected in ((3, 0.0), (25, 1.0), (99, 4.0), (1000, 4.0), (-1000, 0.0)):
        column[-1] = value
        features = made_features(ts, {"rsi": column})
        found = indicator_ev("rsi", features, change, ts + MINUTE_MS, np.array([targets]), config)
        assert found[0] == pytest.approx(expected)
    # 特徴の行がない時刻は、値がない
    missing = indicator_ev(
        "rsi", features, change, ts + MINUTE_MS, np.array([targets + MINUTE_MS]), config
    )
    assert np.isnan(missing[0])


def test_indicator_ev_hour_separates_friday():
    # D0は火曜。UTC 0時は日本時間9時
    monday_group = D0 + np.arange(2, dtype=np.int64)[:, None] * DAY_MS
    monday_group = (monday_group + np.arange(60) * MINUTE_MS).ravel()
    friday = D0 + 3 * DAY_MS + np.arange(120, dtype=np.int64) * MINUTE_MS
    ts = np.concatenate((monday_group, friday))
    change = np.concatenate((np.full(120, 1.0), np.full(120, -1.0)))
    config = OrchestrationConfig(refit_days=1)
    targets = np.array(
        [
            D0 + 7 * DAY_MS,  # 火曜の9時
            D0 + 10 * DAY_MS,  # 金曜の9時
            D0 + 11 * DAY_MS,  # 土曜の9時。確定した行がない組
            D0 + 7 * DAY_MS + HOUR_MS,  # 火曜の10時。確定した行がない組
        ]
    )
    values = indicator_ev("hour", made_features(ts), change, ts + MINUTE_MS, targets, config)
    assert values[:2].tolist() == [1.0, -1.0]
    assert np.isnan(values[2:]).all()


def test_indicator_ev_rejects_unknown_name_and_lengths():
    ts = D0 + np.arange(3, dtype=np.int64) * MINUTE_MS
    features = made_features(ts)
    with pytest.raises(ValueError):
        indicator_ev("adx", features, np.zeros(3), ts, ts, OrchestrationConfig())
    with pytest.raises(ValueError):
        indicator_ev("rsi", features, np.zeros(2), ts, ts, OrchestrationConfig())


def jst(day, hour, minute=0):
    return D0 + day * DAY_MS + (hour - 9) * HOUR_MS + minute * MINUTE_MS


def test_context_codes():
    # 前の10日は大きさ1。それより前の大きい値は、直近2日の平均に入らない
    old = D0 - 20 * DAY_MS + np.arange(1000, dtype=np.int64) * STEP_MS
    recent = np.arange(jst(8, 0), jst(10, 3), 5 * MINUTE_MS, dtype=np.int64)
    # 時間帯ごとの、日本時間の最初と最後の時刻
    times = {
        "early": (jst(10, 3), jst(10, 8, 55)),
        "tokyo": (jst(10, 9), jst(10, 15, 55)),
        "europe": (jst(10, 16), jst(10, 21, 55)),
        "us": (jst(10, 22), jst(11, 2, 55)),
    }
    assert tuple(times) == SESSIONS
    cases = []
    for session, (first, last) in enumerate(times.values()):
        for number, (high, trend) in enumerate(((0, 0), (0, 1), (1, 0), (1, 1))):
            when = first + number * 5 * MINUTE_MS if number < 2 else last - (3 - number) * 300_000
            cases.append((when, session * 4 + high * 2 + trend, high, trend))
    cases.sort()
    ts = np.concatenate((old, recent, [case[0] for case in cases]))
    atr = np.concatenate(
        (np.full(len(old), 100.0), np.ones(len(recent)), [2.0 if c[2] else 0.5 for c in cases])
    )
    adx = np.concatenate(
        (np.zeros(len(old) + len(recent)), [0.25 if c[3] else 0.2499 for c in cases])
    )
    features = made_features(ts, {"atr_rate": atr, "adx": adx})
    targets = np.array([case[0] for case in cases])
    codes = context_of(features, targets, OrchestrationConfig(vol_days=2))
    assert codes.tolist() == [case[1] for case in cases]
    assert sorted(codes.tolist()) == list(range(16))
    assert codes.dtype == np.int8


def test_context_uses_only_preceding_rows():
    ts = D0 + np.arange(10, dtype=np.int64) * STEP_MS
    atr = np.array([1.0] * 5 + [1.0, 9.0, 1.0, 1.0, 1.0])
    features = made_features(ts, {"atr_rate": atr, "adx": np.zeros(10)})
    config = OrchestrationConfig()
    codes = context_of(features, ts, config)
    # 前の行がない行と、前の平均と同じ値の行は、超えない
    high = (codes // 2) % 2
    assert high.tolist() == [0, 0, 0, 0, 0, 0, 1, 0, 0, 0]
    # 後の行を変えても、前の行の場面は同じ
    atr[7:] = 1000.0
    changed = context_of(made_features(ts, {"atr_rate": atr, "adx": np.zeros(10)}), ts, config)
    assert changed[:7].tolist() == codes[:7].tolist()
    # 特徴の行がない時刻は、時間帯だけ
    missing = context_of(features, np.array([ts[-1] + MINUTE_MS]), config)
    assert (missing % 4).tolist() == [0]


def store_quotes(store, symbol, start_ms, count, price):
    bars = []
    for minute in range(count):
        value = Decimal(f"{price + minute % 10 * 0.001:.3f}")
        for side, shift in (("bid", Decimal("0")), ("ask", Decimal("0.002"))):
            quoted = value + shift
            bars.append(
                Bar(
                    "gmo_fx",
                    symbol,
                    start_ms + minute * MINUTE_MS,
                    side,
                    quoted,
                    quoted,
                    quoted,
                    quoted,
                    "broker",
                )
            )
    store.upsert_bars(bars)


def test_load_prices_history_default(tmp_path):
    first = D0 + 2 * DAY_MS
    arrays = signal_arrays([first, first + HOUR_MS], 0.1)
    candidate = make_candidate(
        "v", arrays, symbol="EUR_USD", venue="gmo_fx", holdout_ms=D0 + 3 * DAY_MS
    )
    config = make_config()
    key, rate = price_key("gmo_fx", "EUR_USD"), price_key("gmo_fx", "USD_JPY")
    with Store(tmp_path / "db.sqlite3") as store:
        store_quotes(store, "EUR_USD", D0, 3 * 1440, 1.1)
        store_quotes(store, "USD_JPY", D0, 3 * 1440, 150.0)
        plain = portfolio.load_prices(store, [candidate], config)
        zero = portfolio.load_prices(store, [candidate], config, history_days=0)
        longer = portfolio.load_prices(store, [candidate], config, history_days=1)
    # 指定がない読み込みは、合図の2分前(円に直す値はさらに60分前)から
    assert plain[key].ts_ms[0] == first - 2 * MINUTE_MS
    assert plain[rate].ts_ms[0] == first - 62 * MINUTE_MS
    for name in (key, rate):
        for column in Series.__dataclass_fields__:
            np.testing.assert_array_equal(getattr(zero[name], column), getattr(plain[name], column))
    # 前の日数は入力の足だけを前へ延ばし、後ろの値は同じ
    assert longer[key].ts_ms[0] == first - DAY_MS - 2 * MINUTE_MS
    assert longer[rate].ts_ms[0] == plain[rate].ts_ms[0]
    tail = slice(1440, None)
    np.testing.assert_array_equal(longer[key].close[tail], plain[key].close)
    np.testing.assert_array_equal(longer[key].ts_ms[tail], plain[key].ts_ms)


# {
#   "責務": {"store_bars": "指定の価格の種類の、1分足を保存する"},
#   "処理": ["指定の時刻から、同じ値の足を指定の数だけ保存する"],
#   "引数": {
#     "store": "価格の保存先", "kind": "trade、bid、askのどれか",
#     "start_ms": "最初の足の開始", "count": "足の数", "price": "値"
#   },
#   "戻り値": []
# }
def store_bars(store, kind, start_ms, count, price):
    value = Decimal(price)
    store.upsert_bars(
        [
            Bar(
                "gmo_fx",
                "EUR_USD",
                start_ms + minute * MINUTE_MS,
                kind,
                value,
                value,
                value,
                value,
                "broker",
            )
            for minute in range(count)
        ]
    )


@pytest.mark.parametrize(
    ("spanned", "added"),
    [
        # 合図の期間は約定の足。追加の期間にだけ気配の足がある
        (("trade",), ("bid", "ask")),
        # 合図の期間は買値の足だけ。追加の期間にだけ約定の足がある
        (("bid",), ("trade",)),
        # 合図の期間は買値の足だけ。追加の期間にだけ売値の足がある
        (("bid",), ("bid", "ask")),
    ],
)
def test_load_prices_history_keeps_source_choice(tmp_path, spanned, added):
    first = D0 + 2 * DAY_MS
    arrays = signal_arrays([first, first + HOUR_MS], 0.1)
    candidate = make_candidate(
        "v",
        arrays,
        symbol="EUR_USD",
        venue="gmo_fx",
        holdout_ms=D0 + 3 * DAY_MS,
        spread_table={hour: 0.004 for hour in range(24)},
    )
    config = make_config()
    key = price_key("gmo_fx", "EUR_USD")
    with Store(tmp_path / "db.sqlite3") as store:
        # 合図の期間は、最初の合図の2分前から
        for number, kind in enumerate(spanned):
            store_bars(store, kind, first - 2 * MINUTE_MS, 600, f"1.{1 + number}")
        for number, kind in enumerate(added):
            store_bars(store, kind, D0 + DAY_MS, 600, f"1.{5 + number}")
        plain = portfolio.load_prices(store, [candidate], config)[key]
        longer = portfolio.load_prices(store, [candidate], config, history_days=1)[key]
    assert len(plain.ts_ms) == 600
    tail = longer.ts_ms >= first - 2 * MINUTE_MS
    for column in Series.__dataclass_fields__:
        np.testing.assert_array_equal(getattr(longer, column)[tail], getattr(plain, column))


# {
#   "責務": {"made_panel": "指定の行の数と予想役の数の、乱数の値を持つ予想役の表を作る"},
#   "処理": [
#     "1時間ごとの行にして、取引の結果は行の後の乱数の時刻に確定させる",
#     "一部の予想役の値と取引の結果を、値なしにする"
#   ],
#   "引数": {
#     "rows": "行の数", "experts": "予想役の数", "seed": "乱数の種",
#     "contexts": "場面の番号の数"
#   },
#   "戻り値": {"panel": "予想役の表"}
# }
def made_panel(rows=600, experts=4, seed=11, contexts=3):
    rng = np.random.default_rng(seed)
    ts = D0 + np.arange(rows, dtype=np.int64) * HOUR_MS
    shape = (rows, experts)
    cost = rng.uniform(0.004, 0.006, rows)
    ev = rng.normal(0.0, 0.03, shape)
    ev[rng.random(shape) < 0.1] = np.nan
    # 予想役ごとに平均が違うRにする
    pnl = rng.normal(np.linspace(-0.2, 0.5, experts), 1.0, shape)
    # 確定の時刻は時の単位にして、同じ時刻の結果と、行の時刻と同じ結果を含める
    settle = ts[:, None] + rng.integers(1, 30, shape) * HOUR_MS
    missing = np.isnan(ev) | (rng.random(shape) < 0.2)
    pnl[missing] = np.nan
    settle[missing] = NO_TRADE_MS
    return ExpertPanel(
        ts_ms=ts,
        names=tuple(f"e{number}" for number in range(experts)),
        ev=ev,
        pnl=pnl,
        settle_ms=settle,
        change=rng.normal(0.0, 0.03, rows),
        label_ms=ts + 4 * HOUR_MS,
        context=rng.integers(0, contexts, rows).astype(np.int8),
        base={
            "cost": cost,
            "stop_width": np.full(rows, 0.3),
            "atr": np.full(rows, 0.15),
            "hour": ((ts // HOUR_MS + 9) % 24).astype(np.int8),
        },
        holdout_ms=FAR_MS,
        market_class="fx",
    )


# {
#   "責務": {"later_changed": "指定の時刻より後に分かる値を、全部変えた表を作る"},
#   "処理": [
#     "時刻より後に確定する取引のRと正解の変化を乱数にする。結果がなかった所にも入れる",
#     "確定の時刻は、時刻より後の別の値にする",
#     "時刻より後の行の期待値、場面、費用を変える"
#   ],
#   "引数": {"panel": "予想役の表", "now_ms": "判断の時刻", "seed": "乱数の種"},
#   "戻り値": {"panel": "変えた表"}
# }
def later_changed(panel, now_ms, seed=7):
    rng = np.random.default_rng(seed)
    shape = panel.pnl.shape
    unknown = panel.settle_ms > now_ms
    pnl = np.where(unknown, rng.normal(50.0, 5.0, shape), panel.pnl)
    moved = now_ms + rng.integers(1, 100, shape) * MINUTE_MS
    settle = np.where(unknown, moved, panel.settle_ms)
    open_rows = panel.label_ms > now_ms
    change = np.where(open_rows, rng.normal(5.0, 1.0, shape[0]), panel.change)
    rows = panel.ts_ms > now_ms
    ev = np.where(rows[:, None], rng.normal(1.0, 1.0, shape), panel.ev)
    context = np.where(rows, 15, panel.context).astype(np.int8)
    base = dict(panel.base) | {"cost": np.where(rows, 9.0, panel.base["cost"])}
    return replace(
        panel, pnl=pnl, settle_ms=settle, change=change, ev=ev, context=context, base=base
    )


# {
#   "責務": {"first_rows": "表の先頭の指定の数の行だけの表を作る"},
#   "処理": ["行ごとの配列と基本の値を先頭で切る"],
#   "引数": {"panel": "予想役の表", "count": "残す行の数"},
#   "戻り値": {"panel": "切った表"}
# }
def first_rows(panel, count):
    names = ("ts_ms", "ev", "pnl", "settle_ms", "change", "label_ms", "context")
    changes = {name: getattr(panel, name)[:count] for name in names}
    base = {key: values[:count] for key, values in panel.base.items()}
    return replace(panel, base=base, **changes)


# {
#   "責務": {"reference_weights": "設計の手順のとおりに、全部の確定した結果から重みを計算する"},
#   "処理": [
#     "予想役ごとに、確定した結果の経過の日数の重みで、平均÷標準偏差を求める",
#     "有効な件数(重みの和の2乗÷重みの2乗の和)が下限未満なら成績なし。",
#     "標準偏差はstd_floor_r以上にする",
#     "場面の成績を、件数÷(件数+shrink_rows)で全場面の成績に混ぜる",
#     "正の成績を合計1にする"
#   ],
#   "引数": {"panel": "予想役の表", "row": "判断する行", "config": "合算の設定"},
#   "戻り値": {"weights": "予想役ごとの重み"}
# }
def reference_weights(panel, row, config):
    now_ms = panel.ts_ms[row]
    out = np.zeros(len(panel.names))

    def score(column, rows):
        if not rows.any():
            return None
        r = panel.pnl[rows, column]
        age = (now_ms - panel.settle_ms[rows, column]) / DAY_MS
        weight = 0.5 ** (age / config.half_life_days)
        mean = np.average(r, weights=weight)
        variance = np.average((r - mean) ** 2, weights=weight)
        effective = weight.sum() ** 2 / (weight**2).sum()
        if variance <= 1e-12 or effective < config.min_effective_rows:
            return None
        return mean / max(np.sqrt(variance), config.std_floor_r)

    for column in range(len(panel.names)):
        done = (panel.settle_ms[:, column] <= now_ms) & np.isfinite(panel.pnl[:, column])
        if not np.isfinite(panel.ev[row, column]) or done.sum() < config.min_expert_rows:
            continue
        total = score(column, done)
        if total is None:
            continue
        scene_rows = done & (panel.context == panel.context[row])
        scene = score(column, scene_rows)
        count = scene_rows.sum()
        if scene is None:
            mixed = total
        else:
            share = count / (count + config.shrink_rows)
            mixed = share * scene + (1 - share) * total
        out[column] = max(mixed, 0.0)
    return out / out.sum() if out.sum() else out


def perf_config(**changes):
    values = {"half_life_days": 3.0, "shrink_rows": 5, "min_expert_rows": 10} | changes
    return OrchestrationConfig(**values)


# {
#   "責務": {"result_panel": "指定の取引の結果を持つ表を作る"},
#   "処理": ["結果の行の後に、判断の行を足す。全部の予想役の期待値は同じ値にする"],
#   "引数": {
#     "results": "(確定の時刻, 場面, 予想役ごとのR)の一覧", "rows": "(判断の時刻, 場面)の一覧"
#   },
#   "戻り値": {"panel": "予想役の表。判断の行は結果の行の後"}
# }
def result_panel(results, rows):
    experts = len(results[0][2])
    count = len(results) + len(rows)
    first = min(settle for settle, _, _ in results) - DAY_MS
    ts = np.concatenate(
        (first + np.arange(len(results)) * MINUTE_MS, [when for when, _ in rows])
    ).astype(np.int64)
    assert np.all(np.diff(ts) > 0)
    pnl = np.full((count, experts), np.nan)
    settle = np.full((count, experts), NO_TRADE_MS, dtype=np.int64)
    context = np.zeros(count, dtype=np.int8)
    for number, (when, scene, r) in enumerate(results):
        pnl[number] = r
        settle[number] = np.where(np.isfinite(r), when, NO_TRADE_MS)
        context[number] = scene
    context[len(results) :] = [scene for _, scene in rows]
    return ExpertPanel(
        ts_ms=ts,
        names=tuple(f"e{number}" for number in range(experts)),
        ev=np.full((count, experts), 0.1),
        pnl=pnl,
        settle_ms=settle,
        change=np.zeros(count),
        label_ms=ts + HOUR_MS,
        context=context,
        base={
            "cost": np.full(count, 0.005),
            "stop_width": np.full(count, 0.3),
            "atr": np.full(count, 0.15),
            "hour": np.zeros(count, dtype=np.int8),
        },
        holdout_ms=FAR_MS,
        market_class="fx",
    )


@pytest.mark.parametrize(
    ("shrink", "effective", "floor"),
    [(0, 10, 0.25), (5, 10, 0.25), (100, 10, 0.25), (5, 1, 1.2), (5, 30, 0.25)],
)
def test_weights_match_full_recalculation(shrink, effective, floor):
    panel = made_panel(rows=400)
    config = perf_config(shrink_rows=shrink, min_effective_rows=effective, std_floor_r=floor)
    weights = combine(panel, "performance", config)["weights"]
    expected = np.array([reference_weights(panel, row, config) for row in range(400)])
    np.testing.assert_allclose(weights, expected, rtol=1e-8, atol=1e-12)
    # 重みのある行とない行の両方を比べている
    assert (expected.sum(axis=1) > 0).any() and (expected.sum(axis=1) == 0).any()
    for row in (0, 57, 200, 399):
        np.testing.assert_array_equal(performance_weights(panel, row, config), weights[row])


def test_weights_use_settled_only():
    panel = made_panel()
    config = perf_config()
    full = combine(panel, "performance", config)
    for row in (50, 123, 400, 598):
        now_ms = int(panel.ts_ms[row])
        other = later_changed(panel, now_ms)
        np.testing.assert_array_equal(performance_weights(other, row, config), full["weights"][row])
        changed = combine(other, "performance", config)
        for key in ROW_KEYS:
            np.testing.assert_array_equal(changed[key][: row + 1], full[key][: row + 1])
        # 変えた値は、後の行の重みには届く
        assert not np.array_equal(changed["weights"][row + 1 :], full["weights"][row + 1 :])


def test_weights_boundary_at_decision_time():
    config = perf_config(min_expert_rows=3, min_effective_rows=1)
    now_ms = D0 + DAY_MS
    history = [(now_ms - DAY_MS + n * HOUR_MS, 0, (n + 1.0, n + 2.0)) for n in range(3)]
    base = performance_weights(result_panel(history, [(now_ms, 0)]), 3, config)
    assert base.sum() == pytest.approx(1.0)
    for offset, used in ((0, True), (1, False)):
        results = [*history, (now_ms + offset, 0, (-40.0, 2.0))]
        panel = result_panel(results, [(now_ms, 0)])
        found = performance_weights(panel, 4, config)
        assert np.array_equal(found, base) != used
        np.testing.assert_array_equal(combine(panel, "performance", config)["weights"][4], found)


def test_weights_update_after_settle():
    config = perf_config(min_expert_rows=3, min_effective_rows=1)
    early, late = D0 + DAY_MS, D0 + DAY_MS + 2 * HOUR_MS
    history = [(D0 + n * HOUR_MS, 0, (n + 1.0, n + 2.0)) for n in range(3)]
    rows = [(early, 0), (late, 0)]

    def weights_with(settle_ms):
        panel = result_panel([*history, (settle_ms, 0, (-9.0, 2.0))], rows)
        return combine(panel, "performance", config)["weights"]

    without = weights_with(late + DAY_MS)
    # 4件目の結果は、2つの判断の間に確定する
    between = weights_with(early + HOUR_MS)
    np.testing.assert_array_equal(between[-2], without[-2])
    np.testing.assert_array_equal(without[-1], without[-2])
    assert not np.allclose(between[-1], without[-1])


def test_weights_half_life():
    now_ms = D0 + 30 * DAY_MS
    results = [(now_ms - 20 * DAY_MS, 0, (-1.0, 1.0)), (now_ms, 0, (2.0, 3.0))]
    config = OrchestrationConfig(half_life_days=20.0, min_expert_rows=1, min_effective_rows=1)
    weights = performance_weights(result_panel(results, [(now_ms, 0)]), 2, config)
    # 古い結果の重み0.5で、成績は1/√2と7/(2√2)。比は1:3.5
    np.testing.assert_allclose(weights, [1 / 4.5, 3.5 / 4.5])


def test_weights_shrink_to_all():
    rng = np.random.default_rng(21)
    now_ms = D0 + 10 * DAY_MS
    # 場面3の100件と、他の場面の300件。場面ごとの平均を変える
    here = rng.normal([0.8, 0.2], 1.0, (100, 2))
    elsewhere = rng.normal([0.1, 0.6], 1.0, (300, 2))
    results = [(D0 + n * MINUTE_MS, 3, tuple(r)) for n, r in enumerate(here)]
    results += [(D0 + (100 + n) * MINUTE_MS, 5, tuple(r)) for n, r in enumerate(elsewhere)]
    # 半分になる日数を大きくして、経過の重みをなくす
    config = OrchestrationConfig(half_life_days=1e12, shrink_rows=100)
    panel = result_panel(results, [(now_ms, 3)])
    weights = performance_weights(panel, len(results), config)
    every = np.concatenate((here, elsewhere))
    scene = here.mean(axis=0) / here.std(axis=0)
    total = every.mean(axis=0) / every.std(axis=0)
    mixed = 0.5 * scene + 0.5 * total
    assert (mixed > 0).all()
    np.testing.assert_allclose(weights, mixed / mixed.sum())


def test_weights_scene_without_spread_uses_all_scenes():
    now_ms = D0 + DAY_MS
    # 場面3は、予想役0が1件、予想役1が同じ値の2件。ばらつきがないので全場面だけを使う
    results = [
        (D0, 3, (5.0, 1.0)),
        (D0 + HOUR_MS, 3, (np.nan, 1.0)),
        (D0 + 2 * HOUR_MS, 5, (1.0, 3.0)),
    ]
    config = OrchestrationConfig(
        half_life_days=1e12, shrink_rows=1, min_expert_rows=2, min_effective_rows=1
    )
    weights = performance_weights(result_panel(results, [(now_ms, 3)]), 3, config)
    scores = np.array([3.0 / 2.0, np.mean([1, 1, 3]) / np.std([1, 1, 3])])
    np.testing.assert_allclose(weights, scores / scores.sum())


def test_no_positive_expert_no_trade():
    now_ms = D0 + DAY_MS
    # 予想役0は成績が負、予想役1は件数が足りない、予想役2はばらつきがない
    results = [
        (D0 + n * HOUR_MS, 0, (-1.0 - n, 1.0 + n if n < 2 else np.nan, 1.0)) for n in range(3)
    ]
    config = OrchestrationConfig(min_expert_rows=3, min_effective_rows=1)
    found = combine(result_panel(results, [(now_ms, 0)]), "performance", config)
    assert not found["weights"].any()
    assert found["direction"].tolist() == [0] * 4
    assert found["ev"].tolist() == [0.0] * 4
    assert found["vote"].tolist() == [0] * 4
    # 予想役1の件数が足りれば、予想役1だけで建てる
    results[2] = (results[2][0], 0, (-3.0, 4.0, 1.0))
    found = combine(result_panel(results, [(now_ms, 0)]), "performance", config)
    assert found["weights"][-1].tolist() == [0.0, 1.0, 0.0]
    assert found["direction"][-1] == 1 and found["ev"][-1] == pytest.approx(0.1)


def test_performance_skips_expert_without_value():
    now_ms = D0 + DAY_MS
    results = [(D0 + n * HOUR_MS, 0, (n + 1.0, 2.0 * n + 2.0)) for n in range(3)]
    config = OrchestrationConfig(min_expert_rows=3, min_effective_rows=1)
    panel = result_panel(results, [(now_ms, 0)])
    panel.ev[-1] = (np.nan, -0.2)
    found = combine(panel, "performance", config)
    assert found["weights"][-1].tolist() == [0.0, 1.0]
    assert found["ev"][-1] == pytest.approx(-0.2) and found["direction"][-1] == -1


def test_weights_ignore_few_near_equal_scene_results():
    now_ms = D0 + 10 * DAY_MS
    spread = [-0.7, 1.3] * 20
    # 予想役0は場面3の40件。予想役1は他の場面の38件と、場面3のほぼ同じ値の2件
    results = [(D0 + n * MINUTE_MS, 3, (r, np.nan)) for n, r in enumerate(spread)]
    others = spread[:38]
    results += [(D0 + (40 + n) * MINUTE_MS, 5, (np.nan, r)) for n, r in enumerate(others)]
    close = (0.500, 0.501)
    results += [(D0 + (78 + n) * MINUTE_MS, 3, (np.nan, r)) for n, r in enumerate(close)]
    config = OrchestrationConfig(half_life_days=1e12)
    panel = result_panel(results, [(now_ms, 3)])
    weights = performance_weights(panel, len(results), config)
    # 予想役1の場面の成績は作らず、全場面の成績だけにする
    every = np.array([*others, *close])
    scores = np.array([0.3, every.mean() / every.std()])
    np.testing.assert_allclose(weights, scores / scores.sum())
    assert weights[1] < 0.6


def test_weights_ignore_one_result_after_long_gap():
    gap = D0 + 365 * DAY_MS
    # 予想役1は古い負の40件と、1年後の大きい正の1件。予想役0は直近にも結果がある
    old = [(-0.5, -0.5), (1.3, -1.5)] * 20
    results = [(D0 + n * MINUTE_MS, 0, r) for n, r in enumerate(old)]
    recent = [-0.7, 1.3] * 10
    results += [(gap + n * MINUTE_MS, 0, (r, np.nan)) for n, r in enumerate(recent)]
    results += [(gap + 30 * MINUTE_MS, 0, (np.nan, 3.0))]
    panel = result_panel(results, [(gap + DAY_MS, 0)])
    weights = performance_weights(panel, len(results), OrchestrationConfig())
    assert weights.tolist() == [1.0, 0.0]


@pytest.mark.parametrize(("count", "used"), [(9, False), (10, True)])
def test_weights_need_effective_rows(count, used):
    results = [(D0, 0, (1.0 + n % 2,)) for n in range(count)]
    config = OrchestrationConfig(min_expert_rows=1)
    panel = result_panel(results, [(D0 + DAY_MS, 0)])
    weights = performance_weights(panel, count, config)
    assert weights.tolist() == [float(used)]


def test_weights_std_floor():
    # 予想役0の標準偏差0.01は下限の0.25にする。予想役1は0.5のまま。成績は2と1
    results = [(D0, 0, (0.49 + 0.02 * (n % 2), float(n % 2))) for n in range(20)]
    config = OrchestrationConfig(min_expert_rows=1)
    panel = result_panel(results, [(D0 + DAY_MS, 0)])
    weights = performance_weights(panel, 20, config)
    np.testing.assert_allclose(weights, [2 / 3, 1 / 3])


def test_equal_mean():
    panel = made_panel(rows=50)
    panel.ev[3] = np.nan
    panel.ev[4] = (np.nan, 0.5, np.nan, -0.1)
    found = combine(panel, "equal", OrchestrationConfig())
    present = np.isfinite(panel.ev)
    count = present.sum(axis=1)
    total = np.where(present, panel.ev, 0.0).sum(axis=1)
    expected = np.divide(total, count, out=np.zeros(50), where=count > 0)
    np.testing.assert_allclose(found["ev"], expected)
    assert found["ev"][3] == 0.0 and found["direction"][3] == 0
    assert found["weights"][4].tolist() == [0.0, 0.5, 0.0, 0.5]
    assert found["ev"][4] == pytest.approx(0.2) and found["direction"][4] == 1
    assert not found["weights"][3].any()


# {
#   "責務": {"learned_panel": "正解の変化が予想役の値で決まる、長い期間の表を作る"},
#   "処理": ["予想役の値の組み合わせに小さい乱数を足して、正解の変化にする"],
#   "引数": {"days": "日数"},
#   "戻り値": {"panel": "1時間ごとの行の表"}
# }
def learned_panel(days=30):
    panel = made_panel(rows=days * 24, experts=3, contexts=16)
    noise = np.random.default_rng(31).normal(0.0, 0.002, len(panel.ts_ms))
    change = 2 * np.nan_to_num(panel.ev[:, 0]) - 0.5 * np.nan_to_num(panel.ev[:, 1]) + noise
    return replace(panel, change=change)


def learned_config(**changes):
    return OrchestrationConfig(**({"learned_min_rows": 100, "ridge_alpha": 1.0} | changes))


def test_learned_refit_past_only():
    panel = learned_panel()
    config = learned_config()
    full = combine(panel, "learned", config)
    week = 7 * DAY_MS
    # 作り直しの時刻は、1970年1月1日(木)から7日ごと。D0は火曜
    for refit_ms in (D0 + 9 * DAY_MS, D0 + 16 * DAY_MS):
        assert refit_ms % week == 0
        # 作り直しの時刻より後に確定する値を全部変え、判断の行の値は変えない
        other = later_changed(panel, refit_ms)
        other = replace(other, ev=panel.ev, context=panel.context, base=panel.base)
        changed = combine(other, "learned", config)
        before = panel.ts_ms < refit_ms + week
        for key in ROW_KEYS:
            np.testing.assert_array_equal(changed[key][before], full[key][before])
        # 次の作り直しの後の予測には届く
        assert not np.array_equal(changed["ev"][~before], full["ev"][~before])
        # 作り直しの時刻にちょうど確定する行は使う
        exact = panel.label_ms == refit_ms
        assert exact.sum() == 1
        change = np.where(exact, panel.change + 100.0, panel.change)
        moved = combine(replace(panel, change=change), "learned", config)
        period = (panel.ts_ms >= refit_ms) & before
        assert not np.array_equal(moved["ev"][period], full["ev"][period])
        earlier = panel.ts_ms < refit_ms
        np.testing.assert_array_equal(moved["ev"][earlier], full["ev"][earlier])


def test_learned_matches_ridge_on_settled_rows():
    panel = learned_panel()
    panel.change[40] = np.nan
    config = learned_config()
    found = combine(panel, "learned", config)
    cost = panel.base["cost"]
    scaled = np.nan_to_num(panel.ev / cost[:, None])
    session, volatile, trend = panel.context // 4, panel.context // 2 % 2, panel.context % 2
    x = np.column_stack(
        [scaled]
        + [session == number for number in range(4)]
        + [volatile == 0, volatile == 1, trend == 0, trend == 1]
    ).astype(np.float64)
    refit_ms = D0 + 16 * DAY_MS
    known = (panel.label_ms <= refit_ms) & np.isfinite(panel.change)
    model = Ridge(alpha=1.0).fit(x[known], panel.change[known] / cost[known])
    period = (panel.ts_ms >= refit_ms) & (panel.ts_ms < refit_ms + 7 * DAY_MS)
    # 重みは、値がある予想役の正の係数を合計1にした値
    positive = np.clip(model.coef_[:3], 0.0, None) * np.isfinite(panel.ev[period])
    total = positive.sum(axis=1, keepdims=True)
    # 値がある予想役に正の係数がない行は建てない
    expected = np.where(total[:, 0] > 0, model.predict(x[period]) * cost[period], 0.0)
    np.testing.assert_allclose(found["ev"][period], expected, rtol=1e-9)
    shares = np.divide(positive, total, out=np.zeros_like(positive), where=total > 0)
    np.testing.assert_allclose(found["weights"][period], shares, rtol=1e-9)
    assert (total > 0).any()
    # 予想役の値で決まる変化を学習する
    assert np.corrcoef(found["ev"][period], panel.change[period])[0, 1] > 0.9


def test_learned_needs_rows():
    panel = learned_panel(days=20)
    refit_ms = D0 + 9 * DAY_MS
    count = int((panel.label_ms <= refit_ms).sum())
    for needed, ready in ((count, True), (count + 1, False)):
        found = combine(panel, "learned", learned_config(learned_min_rows=needed))
        early = panel.ts_ms < refit_ms
        assert not found["ev"][early].any() and not found["direction"][early].any()
        assert not found["weights"][early].any()
        period = (panel.ts_ms >= refit_ms) & (panel.ts_ms < refit_ms + 7 * DAY_MS)
        assert found["ev"][period].any() == ready
        assert found["direction"][period].any() == ready
        assert found["ev"][panel.ts_ms >= refit_ms + 7 * DAY_MS].any()


def test_learned_no_trade_without_expert_value_or_cost():
    panel = learned_panel()
    panel.ev[500] = np.nan
    panel.base["cost"][501] = 0.0
    found = combine(panel, "learned", learned_config())
    for row in (500, 501):
        assert found["ev"][row] == 0.0 and found["direction"][row] == 0
        assert not found["weights"][row].any()
    assert found["ev"][502] != 0.0


def test_learned_no_positive_coefficient_no_trade():
    panel = learned_panel()
    # 正解の変化は予想役1の値と反対に動くので、予想役1の係数は負になる
    panel.ev[500] = (np.nan, 0.3, np.nan)
    found = combine(panel, "learned", learned_config())
    assert found["ev"][500] == 0.0 and found["direction"][500] == 0
    assert found["vote"][500] == 0 and not found["weights"][500].any()
    # 重みのない行は、期待値もない
    traded = found["weights"].sum(axis=1) > 0
    assert traded.any()
    assert not found["ev"][~traded].any()


@pytest.mark.parametrize("method", METHODS)
def test_combine_ignores_later_values(method):
    panel = learned_panel()
    config = learned_config(min_expert_rows=10)
    full = combine(panel, method, config)
    assert full["direction"].any()
    for row in (230, 399, 600):
        now_ms = int(panel.ts_ms[row])
        for other in (later_changed(panel, now_ms), first_rows(panel, row + 1)):
            found = combine(other, method, config)
            for key in ROW_KEYS:
                np.testing.assert_array_equal(found[key][: row + 1], full[key][: row + 1])


@pytest.mark.parametrize("method", METHODS)
def test_combined_signals_shape(method):
    panel = learned_panel()
    config = learned_config(min_expert_rows=10)
    found = combine(panel, method, config)
    assert set(found) == {*ROW_KEYS, "holdout_ms"}
    assert found["holdout_ms"] == panel.holdout_ms
    anchor = make_candidate("a", signal_arrays([D0], 0.1), holdout_ms=FAR_MS)
    candidate = as_candidate(anchor, found, method)
    _check_signals(candidate.signals)
    assert candidate.version == f"orch:{method}:gmo_x:XXX_JPY_15m_step15m"
    assert candidate.method == method
    assert candidate.holdout_ms == anchor.holdout_ms
    for name in ("venue", "venue_symbol", "source", "symbol", "horizon_min", "step_min"):
        assert getattr(candidate, name) == getattr(anchor, name)
    signals = candidate.signals
    assert signals["ts_ms"].dtype == np.int64 and signals["ev"].dtype == np.float64
    assert signals["direction"].dtype == signals["vote"].dtype == signals["hour"].dtype == np.int8
    np.testing.assert_array_equal(signals["ts_ms"], panel.ts_ms)
    for name, values in panel.base.items():
        np.testing.assert_array_equal(signals[name], values)
    traded = np.abs(signals["ev"]) > signals["cost"]
    expected = np.where(traded, np.sign(signals["ev"]), 0)
    np.testing.assert_array_equal(signals["direction"], expected)
    np.testing.assert_array_equal(signals["vote"], signals["direction"])
    assert traded.any() and (~traded).any()
    assert np.isfinite(signals["ev"]).all()
    weights = found["weights"]
    assert weights.shape == panel.ev.shape and (weights >= 0).all()
    total = weights.sum(axis=1)
    assert (np.isclose(total, 1.0) | (total == 0.0)).all()
    assert not weights[~np.isfinite(panel.ev)].any()


def test_combine_and_candidate_reject_bad_input():
    panel = made_panel(rows=20)
    with pytest.raises(ValueError, match="方式"):
        combine(panel, "median", OrchestrationConfig())
    found = combine(panel, "equal", OrchestrationConfig())
    anchor = make_candidate("a", signal_arrays([D0], 0.1), holdout_ms=int(panel.ts_ms[-1]))
    with pytest.raises(ValueError, match="境目"):
        as_candidate(anchor, found, "equal")


def test_candidate_uses_earliest_holdout():
    versions = two_versions()
    holdout = D0 + 5 * DAY_MS
    versions[1] = replace(versions[1], holdout_ms=holdout)
    config = make_config()
    found = combine(build_panel(versions, walk_series(), config), "equal", config.orchestration)
    # 最初の版の境目が後でも、表の版の最小値にする
    assert as_candidate(versions[0], found, "equal").holdout_ms == holdout
    # 渡した版の境目が前なら、その値にして、境目以後の合図は誤りにする
    earlier = replace(versions[0], holdout_ms=D0 + 4 * DAY_MS)
    with pytest.raises(ValueError, match="境目"):
        as_candidate(earlier, found, "equal")
    empty = {key: found[key][:0] for key in ROW_KEYS} | {"holdout_ms": found["holdout_ms"]}
    assert as_candidate(earlier, empty, "equal").holdout_ms == D0 + 4 * DAY_MS
    # 表の境目以後の合図も誤りにする
    late = dict(found) | {"holdout_ms": int(found["ts_ms"][-1])}
    with pytest.raises(ValueError, match="境目"):
        as_candidate(versions[0], late, "equal")


def test_candidate_name_separates_venue_and_step():
    found = combine(made_panel(rows=5), "equal", OrchestrationConfig())
    anchors = [
        make_candidate("a", signal_arrays([D0], 0.1), venue=venue, step=step)
        for venue, step in (("gmo_x", 15), ("gmo_y", 15), ("gmo_x", 5))
    ]
    names = [as_candidate(anchor, found, "equal").version for anchor in anchors]
    assert names == [
        "orch:equal:gmo_x:XXX_JPY_15m_step15m",
        "orch:equal:gmo_y:XXX_JPY_15m_step15m",
        "orch:equal:gmo_x:XXX_JPY_15m_step5m",
    ]


@pytest.mark.parametrize("method", METHODS)
def test_combine_empty_panel(method):
    panel = first_rows(made_panel(rows=5), 0)
    found = combine(panel, method, OrchestrationConfig())
    assert len(found["ts_ms"]) == len(found["ev"]) == 0
    assert found["weights"].shape == (0, 4)


def test_combine_built_panel_runs_through_simulation_table():
    versions = two_versions()
    series = walk_series()
    config = make_config(min_expert_rows=5, learned_min_rows=50, refit_days=1)
    panel = build_panel(versions, series, config)
    for method in METHODS:
        found = combine(panel, method, config.orchestration)
        candidate = as_candidate(versions[0], found, method)
        table = portfolio._table_for(
            candidate,
            portfolio.Options("market", 0.0),
            series,
            np.ones(len(panel.ts_ms), dtype=bool),
            config,
            None,
        )
        assert table.filled.sum() > 0


# 追加の予想役の試験の、長い価格の始まり。版の入力の価格より30日前
LONG_START = D0 - 30 * DAY_MS
# 追加の予想役の試験の、軽い設定
EXTRA_SETTINGS = {
    "analog_window": 8,
    "analog_neighbors": 10,
    "analog_library_step_min": 30,
    "rating_timeframe_min": {15: 5},
}


# {
#   "責務": {"long_walk": "版の入力より前から始まる、長い期間の1分足を作る"},
#   "処理": ["walk_seriesと同じ作り方で、始まりを前にずらす"],
#   "引数": {"days": "日数", "seed": "乱数の種"},
#   "戻り値": {"series": "LONG_STARTから始まる1分足"}
# }
def long_walk(days=36, seed=2):
    series = walk_series(days, seed)
    names = ("open", "high", "low", "close", "spread")
    return Series(series.ts_ms - (D0 - LONG_START), *(getattr(series, name) for name in names))


# {
#   "責務": {"cot_rows": "円の週ごとの合成の建玉の行を作る"},
#   "処理": ["2025年1月7日(火)から毎週、乱数の買いと売りの行を作る"],
#   "引数": {"weeks": "週の数", "seed": "乱数の種"},
#   "戻り値": {"rows": "CotRowの一覧"}
# }
def cot_rows(weeks=70, seed=8):
    rng = np.random.default_rng(seed)
    first = date(2025, 1, 7)
    rows = []
    for week in range(weeks):
        long = int(rng.integers(10_000, 90_000))
        short = int(rng.integers(10_000, 90_000))
        rows.append(cot.CotRow(first + timedelta(weeks=week), "JPY", long, short, 200_000))
    return rows


# {
#   "責務": {"usd_versions": "USD_JPYの2つの版を作る"},
#   "処理": ["two_versionsの版の銘柄を置き換える"],
#   "引数": {},
#   "戻り値": {"versions": "版の一覧"}
# }
def usd_versions():
    return [replace(item, symbol="USD_JPY", venue_symbol="USD_JPY") for item in two_versions()]


# {
#   "責務": {"extra_config": "追加の予想役を軽い設定で使う、予測の設定を作る"},
#   "処理": ["make_configに軽い値と追加の予想役を足す"],
#   "引数": {"names": "追加の予想役", "changes": "合算の設定で置き換える値"},
#   "戻り値": {"config": "予測の設定"}
# }
def extra_config(names=("analog", "rating", "cot"), **changes):
    return make_config(**(EXTRA_SETTINGS | {"extra_experts": tuple(names)} | changes))


# {
#   "責務": {"full_extra": "長い価格と建玉の行を持つ、追加の予想役の入力を作る"},
#   "処理": ["long_walkとcot_rowsを入れる"],
#   "引数": {},
#   "戻り値": {"extra": "ExtraData"}
# }
def full_extra():
    return ExtraData(long_walk(), cot_rows(), {})


# {
#   "責務": {
#     "test_binned_ev_keeps_indicator_ev":
#       "区分の平均を分けても、指標の期待値が変わらないことを確認する"
#   },
#   "処理": [
#     "同じ値と時刻で、indicator_evとbinned_evの結果を比べる"
#   ],
#   "引数": {
#     "name": "指標の名前"
#   },
#   "戻り値": []
# }
@pytest.mark.parametrize("name", INDICATOR_EXPERTS[:-1])
def test_binned_ev_keeps_indicator_ev(name):
    ts = D0 + np.arange(12 * 96, dtype=np.int64) * STEP_MS
    features = made_features(ts)
    rng = np.random.default_rng(4)
    change = rng.normal(0.0, 1.0, len(ts))
    change[::17] = np.nan
    label_ms = ts + 5 * HOUR_MS
    # 特徴の行がない時刻も混ぜる
    targets_ms = np.concatenate((ts[::3], ts[:5] + MINUTE_MS))
    config = OrchestrationConfig(refit_days=1)
    expected = indicator_ev(name, features, change, label_ms, targets_ms, config)
    values = features.matrix[:, features.names.index(name)].astype(np.float64)
    targets = np.full(len(targets_ms), np.nan)
    targets[:-5] = values[np.searchsorted(ts, targets_ms[:-5])]
    found = binned_ev(values, change, label_ms, targets, targets_ms, config)
    np.testing.assert_array_equal(found, expected)


# {
#   "責務": {
#     "test_panel_without_extra_data_has_no_extra_columns":
#       "追加の入力がないか設定が空なら、今までと同じ表になることを確認する"
#   },
#   "処理": [
#     "追加なしの表と、列と値を比べる"
#   ],
#   "引数": {},
#   "戻り値": []
# }
def test_panel_without_extra_data_has_no_extra_columns():
    versions = usd_versions()
    series = walk_series()
    plain = build_panel(versions, series, make_config(extra_experts=()))
    for config, extra in ((extra_config(), None), (extra_config(names=()), full_extra())):
        panel = build_panel(versions, series, config, extra)
        assert panel.names == plain.names == ("a", "b", *INDICATOR_EXPERTS)
        assert panel.extra == () and panel.unavailable == {}
        for name in ("ev", "pnl", "settle_ms", "change", "label_ms", "context"):
            np.testing.assert_array_equal(getattr(panel, name), getattr(plain, name))


# {
#   "責務": {
#     "test_panel_adds_extra_columns_in_config_order":
#       "追加の予想役が、指標の後に設定の順で足されることを確認する"
#   },
#   "処理": [
#     "3つの追加の予想役の列、元の行の数、値の割合を調べる"
#   ],
#   "引数": {},
#   "戻り値": []
# }
def test_panel_adds_extra_columns_in_config_order():
    versions = usd_versions()
    config = extra_config(names=("cot", "rating", "analog"))
    panel = build_panel(versions, walk_series(), config, full_extra())
    assert panel.names == ("a", "b", *INDICATOR_EXPERTS, "cot", "rating", "analog")
    assert panel.extra == ("cot", "rating", "analog")
    assert panel.unavailable == {}
    assert (np.isfinite(panel.ev[:, -3:]).mean(axis=0) > 0.3).all()
    assert set(panel.extra_rows) == {"cot", "rating", "analog"}
    assert min(panel.extra_rows.values()) >= 200
    assert set(panel.value_share) == {"cot", "rating", "analog"}
    assert all(0 < share <= 1 for share in panel.value_share.values())
    # 追加の列も、期待値が費用を超える行は取引の結果を持つ
    assert panel.pnl.shape == panel.ev.shape
    assert (np.isfinite(panel.pnl[:, -2:]).sum(axis=0) > 0).all()


# {
#   "責務": {
#     "test_rating_column_matches_binned_mapping":
#       "テクニカル総合の列が、版の入力の行の区分の平均であることを確認する"
#   },
#   "処理": [
#     "同じ手順で作った期待値と比べる"
#   ],
#   "引数": {},
#   "戻り値": []
# }
def test_rating_column_matches_binned_mapping():
    versions = usd_versions()
    series = walk_series()
    config = extra_config(names=("rating",))
    panel = build_panel(versions, series, config, ExtraData(None, None, {}))
    features = build_features(series, step_min=15, others={})
    train = subset(features, prediction_window(features.ts_ms, 15, market="fx"))
    answers = make_labels(series, train.index, 15, market="fx").change
    ends = label_end_ms(train.ts_ms, 15, market="fx")
    values = rating.rating_values(series, train.ts_ms, 5)
    targets = rating.rating_values(series, panel.ts_ms, 5)
    expected = binned_ev(values, answers, ends, targets, panel.ts_ms, config.orchestration)
    np.testing.assert_array_equal(panel.ev[:, -1], expected)
    assert panel.extra_rows == {"rating": int(np.isfinite(values).sum())}
    assert panel.value_share == {"rating": float(np.isfinite(targets).mean())}


# {
#   "責務": {
#     "test_missing_long_prices_marks_unavailable":
#       "長い価格がない場合に、類似チャートと建玉の偏りを値なしにすることを確認する"
#   },
#   "処理": [
#     "理由を渡して表を作り、列と理由を調べる"
#   ],
#   "引数": {},
#   "戻り値": []
# }
def test_missing_long_prices_marks_unavailable():
    versions = usd_versions()
    reason = "長い価格がありません: fxcm USD_JPY"
    extra = ExtraData(None, cot_rows(), {"analog": reason, "cot": reason})
    panel = build_panel(versions, walk_series(), extra_config(), extra)
    assert panel.extra == ("rating",)
    assert panel.unavailable == {"analog": reason, "cot": reason}
    assert panel.names[-1] == "rating"


# {
#   "責務": {
#     "test_missing_cot_rows_marks_unavailable":
#       "建玉の行がない場合に、建玉の偏りを値なしにすることを確認する"
#   },
#   "処理": [
#     "理由がある場合とない場合の理由を調べる"
#   ],
#   "引数": {},
#   "戻り値": []
# }
def test_missing_cot_rows_marks_unavailable():
    versions = usd_versions()
    reason = "建玉のファイルがありません: cot.csv"
    extra = ExtraData(long_walk(), None, {"cot": reason})
    panel = build_panel(versions, walk_series(), extra_config(names=("cot",)), extra)
    assert panel.extra == ()
    assert panel.unavailable == {"cot": reason}
    # 理由を渡さない場合も、値なしの理由を残す
    bare = build_panel(versions, walk_series(), extra_config(), ExtraData(None, None, {}))
    assert set(bare.unavailable) == {"analog", "cot"}
    assert all(bare.unavailable.values())


# {
#   "責務": {
#     "test_unknown_cot_symbol_and_missing_rating_timeframe_are_unavailable":
#       "対象外の銘柄と、足の長さのない時間幅を値なしにすることを確認する"
#   },
#   "処理": [
#     "理由の文を調べる"
#   ],
#   "引数": {},
#   "戻り値": []
# }
def test_unknown_cot_symbol_and_missing_rating_timeframe_are_unavailable():
    config = extra_config(names=("rating", "cot"), rating_timeframe_min={60: 15})
    extra = ExtraData(long_walk(), cot_rows(), {})
    panel = build_panel(two_versions(), walk_series(), config, extra)
    assert panel.extra == ()
    assert "rating_timeframe_min" in panel.unavailable["rating"]
    assert "値のある行" in panel.unavailable["cot"]


# {
#   "責務": {
#     "test_torch_missing_marks_analog_unavailable":
#       "PyTorchがない場合に、類似チャートだけを値なしにすることを確認する"
#   },
#   "処理": [
#     "読み込みを失敗させて表を作る"
#   ],
#   "引数": {
#     "monkeypatch": "差し替え"
#   },
#   "戻り値": []
# }
def test_torch_missing_marks_analog_unavailable(monkeypatch):
    # {
    #   "責務": {"missing": "PyTorchがない場合と同じ例外を出す"},
    #   "処理": ["TorchMissingを出す"],
    #   "引数": {},
    #   "戻り値": []
    # }
    def missing():
        raise analog.TorchMissing("analogにはPyTorchが必要です")

    monkeypatch.setattr(analog, "_require_torch", missing)
    panel = build_panel(usd_versions(), walk_series(), extra_config(), full_extra())
    assert panel.extra == ("rating", "cot")
    assert "PyTorch" in panel.unavailable["analog"]


# {
#   "責務": {
#     "test_too_few_library_rows_marks_analog_unavailable":
#       "過去の形が近い形の数に足りない場合に、値なしにすることを確認する"
#   },
#   "処理": [
#     "近い形の数を大きくして表を作る"
#   ],
#   "引数": {},
#   "戻り値": []
# }
def test_too_few_library_rows_marks_analog_unavailable():
    config = extra_config(names=("analog",), analog_neighbors=100_000)
    panel = build_panel(usd_versions(), walk_series(), config, full_extra())
    assert panel.extra == ()
    assert "100000" in panel.unavailable["analog"]


# {
#   "責務": {
#     "test_extra_experts_ignore_holdout":
#       "境目より後の足と建玉を変えても、追加の予想役の列が同じことを確認する"
#   },
#   "処理": [
#     "境目より後の価格と、境目より後に利用できる建玉を変えて比べる"
#   ],
#   "引数": {},
#   "戻り値": []
# }
def test_extra_experts_ignore_holdout():
    holdout = D0 + 5 * DAY_MS
    versions = [replace(item, holdout_ms=holdout) for item in usd_versions()]
    config = extra_config()
    series, long, rows = walk_series(), long_walk(), cot_rows()
    base = build_panel(versions, series, config, ExtraData(long, rows, {}))
    assert base.extra == ("analog", "rating", "cot")
    delays = config.orchestration.cot_delays
    # 境目より後に利用できる建玉の行を、買いと売りを入れ替えて変える
    changed = [
        replace(row, long=row.short, short=row.long)
        if cot.available_ms(row.report_date, delays) >= holdout
        else row
        for row in rows
    ]
    assert changed != rows
    other = build_panel(
        versions,
        perturbed(series, holdout),
        config,
        ExtraData(perturbed(long, holdout), changed, {}),
    )
    for name in ("ts_ms", "ev", "pnl", "settle_ms", "change", "label_ms"):
        np.testing.assert_array_equal(getattr(base, name), getattr(other, name))
    assert base.extra_rows == other.extra_rows


# {
#   "責務": {
#     "test_extra_cell_limit_counts_requested_experts":
#       "表の上限に、設定の追加の予想役の数を含めることを確認する"
#   },
#   "処理": [
#     "1つ少ない上限で、特徴を作る前に失敗することを調べる"
#   ],
#   "引数": {
#     "monkeypatch": "差し替え"
#   },
#   "戻り値": []
# }
def test_extra_cell_limit_counts_requested_experts(monkeypatch):
    versions = usd_versions()
    rows = len(np.union1d(versions[0].signals["ts_ms"], versions[1].signals["ts_ms"]))
    cells = rows * (len(versions) + len(INDICATOR_EXPERTS) + 3)

    # {
    #   "責務": {"forbidden": "特徴を作ったら失敗にする"},
    #   "処理": ["例外を出す"],
    #   "引数": {"args": "元の引数", "kwargs": "元の名前付きの引数"},
    #   "戻り値": []
    # }
    def forbidden(*args, **kwargs):
        raise AssertionError("上限を超える表の特徴は作らない")

    monkeypatch.setattr(orchestrate, "build_features", forbidden)
    with pytest.raises(ValueError, match="max_cells"):
        build_panel(versions, walk_series(), extra_config(max_cells=cells - 1), full_extra())


# {
#   "責務": {
#     "test_panel_checks_time_between_extra_experts":
#       "追加の予想役ごとに、時間の上限を調べることを確認する"
#   },
#   "処理": [
#     "類似チャートの区切りで時間切れにする"
#   ],
#   "引数": {},
#   "戻り値": []
# }
def test_panel_checks_time_between_extra_experts():
    steps = []

    # {
    #   "責務": {"check": "区切りの名前を残し、類似チャートの区切りで時間切れにする"},
    #   "処理": ["名前を足し、類似チャートの区切りなら例外にする"],
    #   "引数": {"step": "区切りの名前"},
    #   "戻り値": [],
    #   "エラー": {"TimeoutError": "類似チャートの区切り"}
    # }
    def check(step):
        steps.append(step)
        if "analog" in step:
            raise TimeoutError(step)

    with pytest.raises(TimeoutError):
        build_panel(usd_versions(), walk_series(), extra_config(), full_extra(), check=check)
    assert any("analog" in step for step in steps)


# {
#   "責務": {
#     "test_select_experts_keeps_chosen_columns":
#       "指定の予想役の列だけを選ぶことを確認する"
#   },
#   "処理": [
#     "列、追加の予想役の名前、知らない名前の誤りを調べる"
#   ],
#   "引数": {},
#   "戻り値": []
# }
def test_select_experts_keeps_chosen_columns():
    panel = build_panel(usd_versions(), walk_series(), extra_config(), full_extra())
    names = ("a", "b", *INDICATOR_EXPERTS)
    chosen = select_experts(panel, names)
    assert chosen.names == names and chosen.extra == ()
    for name in ("ev", "pnl", "settle_ms"):
        np.testing.assert_array_equal(getattr(chosen, name), getattr(panel, name)[:, : len(names)])
    np.testing.assert_array_equal(chosen.ts_ms, panel.ts_ms)
    assert chosen.unavailable == panel.unavailable
    assert select_experts(panel, (*names, "cot")).extra == ("cot",)
    with pytest.raises(ValueError, match="予想役"):
        select_experts(panel, ("a", "unknown"))


# {
#   "責務": {
#     "test_cuda_runtime_error_retries_on_cpu":
#       "メモリ不足以外のCUDAの失敗で、CPUで1回だけやり直すことを確認する"
#   },
#   "処理": [
#     "装置の指定がない呼び出しだけを失敗させ、CPUの値で列ができることを調べる",
#     "CPUでも失敗すれば、誤りの文を理由にして値なしにすることを調べる"
#   ],
#   "引数": {"monkeypatch": "差し替え"},
#   "戻り値": []
# }
def test_cuda_runtime_error_retries_on_cpu(monkeypatch):
    original = analog.analog_values
    devices = []

    # {
    #   "責務": {"flaky": "装置の指定がなければCUDAの誤りにし、cpuなら本物を呼ぶ"},
    #   "処理": ["装置を記録して、指定がなければ例外を出す"],
    #   "引数": {"args": "元の引数", "kwargs": "元の名前付きの引数"},
    #   "戻り値": {"values": "元の結果"},
    #   "エラー": {"RuntimeError": "装置の指定がない"}
    # }
    def flaky(*args, **kwargs):
        devices.append(kwargs.get("device"))
        if kwargs.get("device") != "cpu":
            raise RuntimeError("CUDA error: driver failure")
        return original(*args, **kwargs)

    monkeypatch.setattr(analog, "analog_values", flaky)
    config = extra_config(names=("analog",))
    panel = build_panel(usd_versions(), walk_series(), config, full_extra())
    assert panel.extra == ("analog",) and devices == [None, "cpu"]

    # {
    #   "責務": {"broken": "どの装置でも失敗する"},
    #   "処理": ["例外を出す"],
    #   "引数": {"args": "元の引数", "kwargs": "元の名前付きの引数"},
    #   "戻り値": [],
    #   "エラー": {"RuntimeError": "常に"}
    # }
    def broken(*args, **kwargs):
        raise RuntimeError(f"failed on {kwargs.get('device')}")

    monkeypatch.setattr(analog, "analog_values", broken)
    panel = build_panel(usd_versions(), walk_series(), config, full_extra())
    assert panel.extra == ()
    assert "failed on cpu" in panel.unavailable["analog"]


# {
#   "責務": {
#     "test_time_limit_inside_analog_propagates":
#       "類似チャートの探索の中の時間切れは、値なしにせず伝わることを確認する"
#   },
#   "処理": ["探索の区切りで時間切れにして、例外が出ることを調べる"],
#   "引数": {},
#   "戻り値": []
# }
def test_time_limit_inside_analog_propagates():
    # {
    #   "責務": {"check": "探索の区切りで時間切れにする"},
    #   "処理": ["近い形の探索の区切りなら例外を出す"],
    #   "引数": {"step": "区切りの名前"},
    #   "戻り値": [],
    #   "エラー": {"TimeoutError": "探索の区切り"}
    # }
    def check(step):
        if "探索" in step:
            raise TimeoutError(step)

    config = extra_config(names=("analog",))
    with pytest.raises(TimeoutError, match="探索"):
        build_panel(usd_versions(), walk_series(), config, full_extra(), check=check)


# {
#   "責務": {
#     "test_extra_column_is_decided_on_rows_before_split":
#       "追加の予想役の列の有無を、選ぶ期間の行だけで決めることを確認する"
#   },
#   "処理": [
#     "境目より前の表の行だけ値がないテクニカル総合にして、境目の指定で列がなくなることを調べる",
#     "境目の指定がなければ、後の値で列ができることを調べる"
#   ],
#   "引数": {"monkeypatch": "差し替え"},
#   "戻り値": []
# }
def test_extra_column_is_decided_on_rows_before_split(monkeypatch):
    versions = usd_versions()
    split = D0 + 4 * DAY_MS
    stamps = np.union1d(versions[0].signals["ts_ms"], versions[1].signals["ts_ms"])

    # {
    #   "責務": {"late_values": "表の行のうち境目より前だけ値なしの、乱数の値を返す"},
    #   "処理": ["乱数の値を作り、境目より前の表の行の時刻をnanにする"],
    #   "引数": {"series": "1分足", "points": "時刻", "minutes": "足の長さ"},
    #   "戻り値": {"values": "値"}
    # }
    def late_values(series, points, minutes):
        values = np.random.default_rng(1).normal(0.0, 1.0, len(points))
        values[(points < split) & np.isin(points, stamps)] = np.nan
        return values

    monkeypatch.setattr(rating, "rating_values", late_values)
    config = extra_config(names=("rating",))
    extra = ExtraData(None, None, {})
    assert build_panel(versions, walk_series(), config, extra).extra == ("rating",)
    panel = build_panel(versions, walk_series(), config, extra, decide_before_ms=split)
    assert panel.extra == ()
    assert "選ぶ期間" in panel.unavailable["rating"]


# {
#   "責務": {
#     "test_extra_columns_ignore_data_after_split":
#       "境目より後の価格と建玉を変えても、追加の予想役の列の有無が同じことを確認する"
#   },
#   "処理": ["境目より後の版の入力、長い価格、建玉を変えて、列と理由を比べる"],
#   "引数": {},
#   "戻り値": []
# }
def test_extra_columns_ignore_data_after_split():
    versions = usd_versions()
    split = D0 + 4 * DAY_MS
    config = extra_config()
    rows = cot_rows()
    first = build_panel(
        versions, walk_series(), config, ExtraData(long_walk(), rows, {}), decide_before_ms=split
    )
    delays = config.orchestration.cot_delays
    # 境目より後に利用できる行だけ、買いと売りを入れ替える
    changed = [
        replace(row, long=row.short, short=row.long)
        if cot.available_ms(row.report_date, delays) >= split
        else row
        for row in rows
    ]
    assert changed != rows
    second = build_panel(
        versions,
        perturbed(walk_series(), split),
        config,
        ExtraData(perturbed(long_walk(), split), changed, {}),
        decide_before_ms=split,
    )
    assert first.extra == second.extra == ("analog", "rating", "cot")
    assert set(first.unavailable) == set(second.unavailable)
