import logging
import sqlite3
from dataclasses import asdict, astuple, replace
from decimal import Decimal

import numpy as np
import pytest
from paper_data import DAY_MS, T0, make_config, walk_series
from paper_models import (
    HORIZON_MIN,
    part,
    portfolio_record,
    quote_bars,
    save_trial_at,
    save_version,
    train_bundle,
    train_record,
)

from fx_trader.live_bars import LiveBarStore, LiveMinute
from fx_trader.models import MINUTE_MS, Bar
from fx_trader.paper import signals
from fx_trader.paper.account import ENTRY_RATE_MAX_AGE_MS
from fx_trader.paper.signals import (
    InputBars,
    LiveRates,
    ModelCache,
    SeriesCache,
    combined_input,
    day_plan,
    predict_from_series,
)
from fx_trader.predict import registry
from fx_trader.predict.backtest import Costs
from fx_trader.predict.decision import entry_cost, method_expected_value
from fx_trader.predict.evaluate import stop_widths
from fx_trader.predict.features import HISTORY_MS, build_features
from fx_trader.predict.models import combine, range_confidence
from fx_trader.predict.portfolio import Candidate, Chosen, Options, _chosen_row
from fx_trader.predict.registry import load_model, predict_latest
from fx_trader.predict.series import Series, load_series, spread_from_table
from fx_trader.predict.sessions import trading_day
from fx_trader.storage import Store

CONFIG = make_config()
MINUTES = 1200
START = T0 + 3 * DAY_MS
END = START + MINUTES * MINUTE_MS
SYMBOLS = [("gmo_fx", "USD_JPY"), ("gmo_fx", "EUR_JPY")]
USD = ("gmo_fx", "USD_JPY")
DAY = int(trading_day(END))
BEFORE = DAY * DAY_MS - 3 * 3_600_000


# {
#   "責務": {"trained": "模型を共有する"},
#   "処理": ["学習する"],
#   "引数": {},
#   "戻り値": {"value": "模型と特徴"}
# }
@pytest.fixture(scope="module")
def trained():
    return train_bundle()


# {
#   "責務": {"db": "価格の保存先の場所を返す"},
#   "処理": ["一時フォルダの中にする"],
#   "引数": {"tmp_path": "一時フォルダ"},
#   "戻り値": {"value": "場所"}
# }
@pytest.fixture
def db(tmp_path):
    return tmp_path / "market.sqlite3"


# {
#   "責務": {"store": "合成の足を持つ保存先を開く"},
#   "処理": ["足を保存して渡す"],
#   "引数": {"db": "価格の保存先のファイル"},
#   "戻り値": {"value": "保存先"}
# }
@pytest.fixture
def store(db):
    with Store(db) as opened:
        series = walk_series(START, MINUTES, seed=5, price=150.0, missing=[300, 301])
        opened.upsert_bars(quote_bars(*USD, series))
        yield opened


# {
#   "責務": {"root": "模型の保存先を返す"},
#   "処理": ["一時フォルダの中にする"],
#   "引数": {"tmp_path": "一時フォルダ"},
#   "戻り値": {"value": "場所"}
# }
@pytest.fixture
def root(tmp_path):
    return tmp_path / "models"


# {
#   "責務": {"full_load": "予測が使う期間をまとめて読む"},
#   "処理": ["load_seriesで読む"],
#   "引数": {"store": "価格の保存先", "now_ms": "現在の時刻", "history": "さかのぼる期間"},
#   "戻り値": {"value": "系列"}
# }
def full_load(store, now_ms, history=HISTORY_MS + 7 * MINUTE_MS):
    end = now_ms - MINUTE_MS + 1
    return load_series(store, *USD, now_ms - history, end, prefer_quotes=True)


# {
#   "責務": {"test_predict_latest_unchanged": "切り出した後も、予測が同じか確認する"},
#   "処理": ["切り出し前の式で予測を作り、predict_latestと合図の値を比べる"],
#   "引数": {"trained": "模型", "store": "保存先", "root": "模型の保存先"},
#   "戻り値": []
# }
def test_predict_latest_unchanged(trained, store, root):
    version = save_version(root, trained)
    models, meta = load_model(root, version)
    series = full_load(store, END)
    features = build_features(series, step_min=5, others={}, groups=[])
    row = np.flatnonzero(features.ts_ms == END)
    x = features.matrix[row]
    low, mid, high = models.range.predict(x)
    confidence = range_confidence(mid, models.change_calibrate, models.median_calibrate)
    up = models.direction.probability_up(x)
    expected = combine(features.ts_ms[row], up, low, mid, high, confidence, 0.5)[0]
    size, change = models.move.predict(x)
    last = int(features.index[row[0]])
    cost = float(entry_cost(series.close[last], series.spread[last], Costs(0.00002, 0.5)))

    latest = predict_latest(store, root, version, END)
    assert astuple(latest)[:7] == astuple(expected)[:7]
    assert latest.cost == cost
    found = predict_from_series(models, meta | {"version": version}, series, {}, END)
    assert found.prediction == latest
    assert (found.version, found.source, found.symbol) == (version, *USD)
    assert (found.pred_ms, found.horizon_min) == (END, HORIZON_MIN)
    assert found.direction == latest.entry
    assert found.ev == float(method_expected_value("change", up, size, change)[0])
    width = stop_widths(series, HORIZON_MIN, 2.0)[last]
    assert (found.stop_width, found.atr) == (width, width / 2.0)
    assert (found.price, found.spread) == (series.close[last], series.spread[last])


# {
#   "責務": {"test_future_bars_do_not_change_signal": "後の足で合図が変わらないことを確認する"},
#   "処理": ["後の足を足して比べる"],
#   "引数": {"trained": "学習済みの模型", "store": "価格の保存先", "root": "模型の保存先"},
#   "戻り値": []
# }
def test_future_bars_do_not_change_signal(trained, store, root):
    version = save_version(root, trained)
    models, meta = load_model(root, version)
    now = END - 100 * MINUTE_MS
    before = predict_from_series(models, meta, full_load(store, now), {}, now)
    # 後の足を大きく書き換えて、全部の足を渡す
    later = walk_series(now, 100, seed=99, price=190.0, step=2.0)
    store.upsert_bars(quote_bars(*USD, later))
    series = load_series(store, *USD, 0, END, prefer_quotes=True)
    assert series.ts_ms[-1] >= now
    assert predict_from_series(models, meta, series, {}, now) == before
    assert before is not None


# {
#   "責務": {"test_stale_bar_gives_late": "2分より古い足では合図がないことを確認する"},
#   "処理": ["境目の時刻で予測する"],
#   "引数": {"trained": "学習済みの模型", "store": "価格の保存先", "root": "模型の保存先"},
#   "戻り値": []
# }
def test_stale_bar_gives_late(trained, store, root):
    version = save_version(root, trained)
    models, meta = load_model(root, version)
    series = full_load(store, END)
    assert predict_from_series(models, meta, series, {}, END + 2 * MINUTE_MS).pred_ms == END
    assert predict_from_series(models, meta, series, {}, END + 2 * MINUTE_MS + 1) is None


# {
#   "責務": {"same": "2つの系列が同じか調べる"},
#   "処理": ["全部の項目を比べる"],
#   "引数": {"first": "1つ目の足", "second": "2つ目の足"},
#   "戻り値": {"value": "同じならTrue"}
# }
def same(first: Series, second: Series) -> bool:
    return all(
        np.array_equal(getattr(first, name), getattr(second, name))
        for name in Series.__dataclass_fields__
    )


# {
#   "責務": {
#     "test_cache_series_equals_full_load": "足し続けた系列がまとめて読んだ系列と同じか確認する"
#   },
#   "処理": ["1分ずつ進めて比べ、古い足の破棄を調べる"],
#   "引数": {"store": "価格の保存先"},
#   "戻り値": []
# }
def test_cache_series_equals_full_load(store):
    cache = SeriesCache(store, 10**9)
    now = END - 200 * MINUTE_MS
    for step in range(0, 201, 1):
        series = cache.update(*USD, now + step * MINUTE_MS)
    assert same(series, load_series(store, *USD, 0, END - MINUTE_MS + 1, prefer_quotes=True))
    assert cache.size_bytes == 48 * len(series.ts_ms)
    # 保持する期間より古い足は捨てる
    later = START + signals._KEEP_MS + 100 * MINUTE_MS
    trimmed = cache.update(*USD, later)
    assert trimmed.ts_ms[0] == START + 100 * MINUTE_MS
    assert cache.size_bytes == 48 * len(trimmed.ts_ms)


# {
#   "責務": {
#     "test_cache_reads_late_bars_and_only_quotes": "後の足と気配の足の読み方を確認する"
#   },
#   "処理": ["空の後に足を保存して読む"],
#   "引数": {"store": "価格の保存先"},
#   "戻り値": []
# }
def test_cache_reads_late_bars_and_only_quotes(store):
    cache = SeriesCache(store, 10**9)
    other = ("gmo_fx", "EUR_JPY")
    assert len(cache.update(*other, START + 10 * MINUTE_MS).ts_ms) == 0
    price = quote_bars(*other, walk_series(START, 1, price=160.0))
    # 約定の足だけの分は使わない
    trade = price[0]
    store.upsert_bars(
        [
            Bar(
                *other,
                START + MINUTE_MS,
                "trade",
                trade.open,
                trade.high,
                trade.low,
                trade.close,
                "broker",
            )
        ]
    )
    store.upsert_bars(price)
    assert cache.update(*other, START + 11 * MINUTE_MS).ts_ms.tolist() == [START]


# {
#   "責務": {"test_model_cache_drops_the_oldest": "最も古く使った版を捨てることを確認する"},
#   "処理": ["読み込みの順を調べる"],
#   "引数": {"trained": "学習済みの模型", "root": "模型の保存先", "monkeypatch": "差し替え"},
#   "戻り値": []
# }
def test_model_cache_drops_the_oldest(trained, root, monkeypatch):
    versions = [save_version(root, trained) for _ in range(3)]
    loads = []
    original = registry.load_model

    # {
    #   "責務": {"counting": "読み込みを数える"},
    #   "処理": ["名前を残して読み込む"],
    #   "引数": {"path": "ファイルの場所", "version": "版の名前"},
    #   "戻り値": {"value": "模型と情報"}
    # }
    def counting(path, version):
        loads.append(version)
        return original(path, version)

    monkeypatch.setattr(signals, "load_model", counting)
    size = registry.model_file_bytes(root, versions[0])
    cache = ModelCache(root, 2 * size)
    first, meta = cache.get(versions[0])
    assert meta["version"] == versions[0]
    cache.get(versions[1])
    assert cache.get(versions[0])[0] is first
    cache.get(versions[2])
    assert len(cache) == 2 and cache.size_bytes == 2 * size
    cache.get(versions[0])
    cache.get(versions[1])
    assert loads == [*versions, versions[1]]


# {
#   "責務": {
#     "test_planned_models_are_preloaded_and_kept":
#       "当日の版を上限まで先に読み、入らない版で追い出さないことを確認する"
#   },
#   "処理": [
#     "2版分の上限で3版の一覧を渡して先読みし、版を繰り返し使う",
#     "一覧を替えて、使わない版から捨てることを調べる"
#   ],
#   "引数": {"trained": "学習済みの模型", "root": "模型の保存先", "monkeypatch": "差し替え"},
#   "戻り値": []
# }
def test_planned_models_are_preloaded_and_kept(trained, root, monkeypatch):
    versions = [save_version(root, trained) for _ in range(3)]
    loads = []
    original = registry.load_model

    # {
    #   "責務": {"counting": "読み込みを数える"},
    #   "処理": ["名前を残して読み込む"],
    #   "引数": {"path": "ファイルの場所", "version": "版の名前"},
    #   "戻り値": {"value": "模型と情報"}
    # }
    def counting(path, version):
        loads.append(version)
        return original(path, version)

    monkeypatch.setattr(signals, "load_model", counting)
    cache = ModelCache(root, 2 * registry.model_file_bytes(root, versions[0]))
    cache.want(versions)
    while cache.preload_one():
        pass
    assert loads == versions[:2] and len(cache) == 2
    loads.clear()
    for _ in range(3):
        for version in versions:
            assert cache.get(version)[1]["version"] == version
    # 入らない版だけを毎回読み、保持した版は読み直さない
    assert loads == [versions[2]] * 3
    loads.clear()
    cache.want(versions[1:])
    while cache.preload_one():
        pass
    assert loads == [versions[2]] and len(cache) == 2
    assert versions[0] not in cache and versions[1] in cache


# {
#   "責務": {
#     "test_preload_skips_a_broken_version": "読めない版を飛ばして先読みを続けることを確認する"
#   },
#   "処理": ["1つ目の模型を壊し、ない版も混ぜて先読みする"],
#   "引数": {"trained": "学習済みの模型", "root": "模型の保存先"},
#   "戻り値": []
# }
def test_preload_skips_a_broken_version(trained, root):
    broken, good = (save_version(root, trained) for _ in range(2))
    (root / broken / "models.pkl").write_bytes(b"broken")
    cache = ModelCache(root, 10**9)
    cache.want([broken, "none-version", good])
    steps = 0
    while cache.preload_one():
        steps += 1
        assert steps < 5
    assert good in cache and broken not in cache


# {
#   "責務": {"trade_bars": "指定の中値の足から、約定の足を作る"},
#   "処理": ["値に差を足して約定の足にする"],
#   "引数": {"key": "取得元と銘柄", "series": "中値の足", "shift": "足す差"},
#   "戻り値": {"bars": "約定の足"}
# }
def trade_bars(key, series, shift=0.5):
    return [
        Bar(
            *key,
            ts_ms,
            "trade",
            *(
                Decimal(f"{getattr(series, name)[position] + shift:.5f}")
                for name in ("open", "high", "low", "close")
            ),
            "execution",
        )
        for position, ts_ms in enumerate(series.ts_ms.tolist())
    ]


BITFLYER = ("bitflyer", "BTC_JPY")
# 版に保存する、日本時間の時ごとの仮定のスプレッド。キーはJSONと同じ文字
TABLE = {str(hour): 3.0 + hour / 100 for hour in range(24)}


# {
#   "責務": {
#     "test_cache_loads_trade_sources_like_training":
#       "約定の足がある取得元を、学習と同じ約定の足と仮定のスプレッドで読むことを確認する"
#   },
#   "処理": [
#     "約定の足と、より後まで続く気配の足を保存する",
#     "約定の足の範囲は学習の読み方と同じで、後は気配の中値に仮定のスプレッドを付けるか調べる"
#   ],
#   "引数": {"tmp_path": "一時フォルダ"},
#   "戻り値": []
# }
def test_cache_loads_trade_sources_like_training(tmp_path):
    series = walk_series(START, 100, seed=2, price=1000.0, step=1.0)
    spread_at = spread_from_table(TABLE, "bitflyer BTC_JPY")
    middle, end = START + 60 * MINUTE_MS, START + 100 * MINUTE_MS
    with Store(tmp_path / "trade.sqlite3") as store:
        store.upsert_bars(quote_bars(*BITFLYER, series))
        store.upsert_bars(trade_bars(BITFLYER, part(series, 60)))
        cache = SeriesCache(store, 10**9)
        found = cache.update(*BITFLYER, middle, TABLE)
        trained_on = load_series(store, *BITFLYER, START, middle, spread_at)
        assert same(found, trained_on)
        found = cache.update(*BITFLYER, end, TABLE)
        quotes = load_series(store, *BITFLYER, START, end, quotes_only=True)
        assert found.ts_ms.tolist() == series.ts_ms.tolist()
        assert np.array_equal(found.close[:60], trained_on.close)
        assert np.array_equal(found.close[60:], quotes.close[60:])
        assert found.spread.tolist() == [spread_at(ts) for ts in found.ts_ms.tolist()]
        # まとめて読み直しても同じ
        again = SeriesCache(store, 10**9).update(*BITFLYER, end, TABLE)
        assert same(found, again)
        with pytest.raises(ValueError, match="スプレッド"):
            cache.update(*BITFLYER, end, None)
        with pytest.raises(ValueError, match="スプレッド"):
            cache.update(*BITFLYER, end, {"3": 1.0})


# {
#   "責務": {
#     "test_rebuild_reads_corrected_and_back_filled_bars":
#       "作り直しの後に、直した足と後から足した足を使うことを確認する"
#   },
#   "処理": ["読んだ後に足を直して足し、作り直しの前後を比べる"],
#   "引数": {"store": "価格の保存先", "refresh": "空き時間の読み直しを使うか"},
#   "戻り値": []
# }
@pytest.mark.parametrize("refresh", [True, False])
def test_rebuild_reads_corrected_and_back_filled_bars(store, refresh):
    now = START + 310 * MINUTE_MS
    cache = SeriesCache(store, 10**9)
    before = cache.update(*USD, now)
    # 欠けていた300分と301分を後から足し、前の足を直す
    added = walk_series(START + 300 * MINUTE_MS, 2, seed=9, price=151.0)
    fixed = walk_series(START + 100 * MINUTE_MS, 1, seed=8, price=170.0)
    store.upsert_bars(quote_bars(*USD, added) + quote_bars(*USD, fixed))
    assert same(cache.update(*USD, now), before)
    cache.invalidate()
    if refresh:
        assert cache.refresh_stale(now) is True
        assert cache.refresh_stale(now) is False
    after = cache.update(*USD, now)
    assert same(after, load_series(store, *USD, 0, now - MINUTE_MS + 1, quotes_only=True))
    assert len(after.ts_ms) == len(before.ts_ms) + 2
    assert cache.size_bytes == 48 * len(after.ts_ms)


# {
#   "責務": {"test_rates_use_the_last_finished_quote_bar": "円の値が終わった足の終値か確認する"},
#   "処理": ["時刻と通貨を変えて調べる"],
#   "引数": {"store": "価格の保存先"},
#   "戻り値": []
# }
def test_rates_use_the_last_finished_quote_bar(store):
    rates = LiveRates(store)
    series = load_series(store, *USD, 0, END, prefer_quotes=True)
    assert rates.at("JPY", START, "gmo_fx") == 1.0
    assert rates.at("USD", START + 10 * MINUTE_MS, "gmo_fx") == series.close[9]
    # 足がない分は、その前の足
    assert rates.at("USD", START + 301 * MINUTE_MS, "gmo_fx") == series.close[299]
    assert rates.at("USD", START, "gmo_fx") is None
    assert rates.at("EUR", END, "gmo_fx") is None


# {
#   "責務": {"test_entry_rate_refuses_a_quote_older_than_the_limit": "新規は古い気配を使わない"},
#   "処理": ["最後の気配の後の、上限の内と外の時刻で読む"],
#   "引数": {"store": "価格の保存先"},
#   "戻り値": []
# }
def test_entry_rate_refuses_a_quote_older_than_the_limit(store):
    rates = LiveRates(store)
    series = load_series(store, *USD, 0, END, prefer_quotes=True)
    last = int(series.ts_ms[-1])
    limit = ENTRY_RATE_MAX_AGE_MS
    assert rates.at("USD", last + limit - DAY_MS, "gmo_fx", max_age_ms=limit) == series.close[-1]
    assert rates.at("USD", last + limit + DAY_MS, "gmo_fx", max_age_ms=limit) is None
    # 円は古さに関係なく1
    assert rates.at("JPY", last + limit + DAY_MS, "gmo_fx", max_age_ms=limit) == 1.0


# {
#   "責務": {"test_settlement_rate_keeps_an_old_quote_and_warns": "決済は古くても使い警告"},
#   "処理": ["上限を指定せずに、上限より古い時刻で読み、値と警告を調べる"],
#   "引数": {"store": "価格の保存先", "caplog": "ログの記録"},
#   "戻り値": []
# }
def test_settlement_rate_keeps_an_old_quote_and_warns(store, caplog):
    rates = LiveRates(store)
    series = load_series(store, *USD, 0, END, prefer_quotes=True)
    last = int(series.ts_ms[-1])
    with caplog.at_level(logging.WARNING, logger="fx_trader.paper"):
        assert rates.at("USD", last + ENTRY_RATE_MAX_AGE_MS + DAY_MS, "gmo_fx") == series.close[-1]
    assert "古い" in caplog.text


# {
#   "責務": {"plan_for": "テストの取引日の版の一覧を作る"},
#   "処理": ["day_planを呼ぶ"],
#   "引数": {
#     "store": "価格の保存先",
#     "root": "模型の保存先",
#     "symbols": "対象の銘柄",
#     "day": "取引日"
#   },
#   "戻り値": {"value": "版の一覧"}
# }
def plan_for(store, root, symbols=SYMBOLS, day=DAY):
    return day_plan(store, root, CONFIG, symbols, day)


# {
#   "責務": {"test_no_adopted_portfolio": "採用がなければ判定と研究の版がないことを確認する"},
#   "処理": ["不採用と失敗の試行だけにする"],
#   "引数": {
#     "trained": "学習済みの模型",
#     "store": "価格の保存先",
#     "db": "価格の保存先のファイル",
#     "root": "模型の保存先"
#   },
#   "戻り値": []
# }
def test_no_adopted_portfolio(trained, store, db, root):
    version = save_version(root, trained)
    save_trial_at(store, db, train_record(version), BEFORE)
    save_trial_at(store, db, portfolio_record([(version, *USD)], adopted=False), BEFORE)
    failed = portfolio_record([(version, *USD)], status="failed")
    save_trial_at(store, db, failed, BEFORE)
    plan = plan_for(store, root)
    for account in ("judge", "research"):
        assert plan.accounts[account] == ()
        assert plan.problems[account][0] == "no_portfolio"
    (ledger,) = plan.accounts["symbol:gmo_fx:USD_JPY"]
    assert ledger.version == version
    assert ledger.options == Options("market", 0.0, (), 0.02)
    assert "symbol:gmo_fx:USD_JPY" not in plan.problems


# {
#   "責務": {
#     "test_adopted_portfolio_gives_the_chosen_conditions": "採用の版と条件が使われることを確認する"
#   },
#   "処理": ["採用の後に不採用を足す"],
#   "引数": {
#     "trained": "学習済みの模型",
#     "store": "価格の保存先",
#     "db": "価格の保存先のファイル",
#     "root": "模型の保存先"
#   },
#   "戻り値": []
# }
def test_adopted_portfolio_gives_the_chosen_conditions(trained, store, db, root):
    version = save_version(root, trained)
    # 同じ版が2回ある試行でも、口座の版は1回にする
    save_trial_at(store, db, portfolio_record([(version, *USD)] * 2), BEFORE - DAY_MS)
    # 後の不採用の試行があっても、最新の採用の試行を使う
    save_trial_at(store, db, portfolio_record([], adopted=False), BEFORE)
    plan = plan_for(store, root)
    for account in ("judge", "research"):
        (item,) = plan.accounts[account]
        assert (item.version, item.source, item.symbol) == (version, *USD)
        assert (item.horizon_min, item.step_min) == (HORIZON_MIN, 5)
        assert item.options == Options("limit", 1.5, (11,), 0.01, 100, 0.1, 1.0)
        assert account not in plan.problems
    assert [item.version for item in plan.versions()] == [version]


# {
#   "責務": {"test_symbol_without_model_is_recorded": "版のない銘柄の状態と理由を確認する"},
#   "処理": ["使えない版を混ぜる"],
#   "引数": {
#     "trained": "学習済みの模型",
#     "store": "価格の保存先",
#     "db": "価格の保存先のファイル",
#     "root": "模型の保存先"
#   },
#   "戻り値": []
# }
def test_symbol_without_model_is_recorded(trained, store, db, root):
    good = save_version(root, trained)
    broken = save_version(root, trained, symbol="EUR_JPY", feature_groups=["trend"])
    save_trial_at(store, db, train_record(good), BEFORE)
    save_trial_at(store, db, train_record(broken, symbol="EUR_JPY"), BEFORE)
    save_trial_at(store, db, train_record("missing", symbol="EUR_JPY", horizon=60), BEFORE)
    symbols = [*SYMBOLS, ("bitflyer", "BTC_JPY")]
    plan = plan_for(store, root, symbols)
    status, reason = plan.problems["symbol:gmo_fx:EUR_JPY"]
    assert status == "no_model"
    assert "ModelMismatch" in reason and "FileNotFoundError" in reason
    assert plan.problems["symbol:bitflyer:BTC_JPY"] == ("no_model", "版がありません")
    assert set(plan.excluded) == {broken, "missing"}
    assert [item.version for item in plan.versions()] == [good]


# {
#   "責務": {
#     "test_latest_version_of_each_horizon_is_used": "時間幅ごとの最新の版を使うことを確認する"
#   },
#   "処理": ["同じ時間幅の版を2つ記録する"],
#   "引数": {
#     "trained": "学習済みの模型",
#     "store": "価格の保存先",
#     "db": "価格の保存先のファイル",
#     "root": "模型の保存先"
#   },
#   "戻り値": []
# }
def test_latest_version_of_each_horizon_is_used(trained, store, db, root):
    old, new, long = (save_version(root, trained) for _ in range(3))
    save_trial_at(store, db, train_record(old), BEFORE)
    save_trial_at(store, db, train_record(new), BEFORE)
    save_trial_at(store, db, train_record(long, horizon=60), BEFORE)
    save_trial_at(store, db, train_record("x", status="failed"), BEFORE)
    plan = plan_for(store, root)
    found = [item.version for item in plan.accounts["symbol:gmo_fx:USD_JPY"]]
    assert found == [new, long]


# {
#   "責務": {"test_plan_is_fixed_for_the_day": "日の途中の版が当日に使われないことを確認する"},
#   "処理": ["始めの後の試行を足して比べる"],
#   "引数": {
#     "trained": "学習済みの模型",
#     "store": "価格の保存先",
#     "db": "価格の保存先のファイル",
#     "root": "模型の保存先"
#   },
#   "戻り値": []
# }
def test_plan_is_fixed_for_the_day(trained, store, db, root):
    first, second = (save_version(root, trained) for _ in range(2))
    day_start = DAY * DAY_MS - 2 * 3_600_000
    save_trial_at(store, db, train_record(first), day_start - 1000)
    before = plan_for(store, root)
    save_trial_at(store, db, train_record(second), day_start)
    save_trial_at(store, db, portfolio_record([(second, *USD)]), day_start + 3_600_000)
    assert plan_for(store, root) == before
    next_day = plan_for(store, root, day=DAY + 1)
    assert [item.version for item in next_day.versions()] == [second]


# {
#   "責務": {
#     "test_cache_reports_last_trade_bar_and_quote_tail":
#       "入力の最後の約定の足と、気配の足を含むかを返すことを確認する"
#   },
#   "処理": [
#     "約定の足が途中で終わる価格を読み、時刻ごとの値を調べる",
#     "約定の足が後から届いた作り直しの後と、気配だけの取得元も調べる"
#   ],
#   "引数": {"tmp_path": "一時フォルダ"},
#   "戻り値": []
# }
def test_cache_reports_last_trade_bar_and_quote_tail(tmp_path):
    series = walk_series(START, 100, seed=2, price=1000.0, step=1.0)
    middle, end = START + 60 * MINUTE_MS, START + 100 * MINUTE_MS
    with Store(tmp_path / "trade.sqlite3") as store:
        store.upsert_bars(quote_bars(*BITFLYER, series))
        store.upsert_bars(quote_bars(*USD, series))
        store.upsert_bars(trade_bars(BITFLYER, part(series, 60)))
        cache = SeriesCache(store, 10**9)
        found, used = cache.load(*BITFLYER, middle, TABLE)
        assert used == InputBars(True, middle - MINUTE_MS, False)
        assert same(found, cache.update(*BITFLYER, middle, TABLE))
        used = cache.load(*BITFLYER, end, TABLE)[1]
        assert used == InputBars(True, middle - MINUTE_MS, True)
        # 保持が先まで進んだ後でも、前の時刻の入力は気配の足を含まない
        used = cache.load(*BITFLYER, middle, TABLE)[1]
        assert used == InputBars(True, middle - MINUTE_MS, False)
        # 約定の取得元は、足ごとの印の1バイトも大きさに数える
        assert cache.size_bytes == 49 * len(series.ts_ms)
        assert cache.load(*USD, end)[1] == InputBars(False, None, False)
        store.upsert_bars(trade_bars(BITFLYER, series))
        cache.invalidate()
        used = cache.load(*BITFLYER, end, TABLE)[1]
        assert used == InputBars(True, end - MINUTE_MS, False)
        # 保持する期間に約定の足がない場合は、全部が気配
        later = START + signals._KEEP_MS + 200 * MINUTE_MS
        recent = walk_series(later - 10 * MINUTE_MS, 10, seed=3, price=1000.0)
        store.upsert_bars(quote_bars(*BITFLYER, recent))
        assert cache.load(*BITFLYER, later, TABLE)[1] == InputBars(True, None, True)
        fresh = SeriesCache(store, 10**9).load(*BITFLYER, later, TABLE)[1]
        assert fresh == InputBars(True, None, True)


# {
#   "責務": {"test_combined_input_takes_the_oldest_trade_bar": "複数の入力のまとめ方を確認する"},
#   "処理": ["約定の取得元と気配の取得元の入力をまとめる"],
#   "引数": {},
#   "戻り値": []
# }
def test_combined_input_takes_the_oldest_trade_bar():
    quotes = InputBars(False, None, False)
    fresh = InputBars(True, 120_000, False)
    old = InputBars(True, 60_000, True)
    empty = InputBars(True, None, True)
    assert combined_input([quotes, quotes]) == quotes
    assert combined_input([fresh, old]) == InputBars(True, 60_000, True)
    assert combined_input([fresh, empty]) == InputBars(True, None, True)
    assert combined_input([fresh, quotes]) == fresh


# {
#   "責務": {
#     "test_portfolio_exit_conditions_and_position_mode_are_kept":
#       "組み合わせの条件と数え方を落とさないことを確認する"
#   },
#   "処理": ["条件と数え方を記録した試行から版の一覧を作る"],
#   "引数": {
#     "trained": "学習済みの模型",
#     "store": "価格の保存先",
#     "db": "価格の保存先のファイル",
#     "root": "模型の保存先"
#   },
#   "戻り値": []
# }
def test_portfolio_exit_conditions_and_position_mode_are_kept(trained, store, db, root):
    version = save_version(root, trained)
    record = portfolio_record([(version, *USD)])
    record["chosen"][0] |= {
        "exit_rule": "trail",
        "take_profit_atr": 0.0,
        "trail_start_atr": 2.0,
        "trail_gap_atr": 0.5,
        "day_entry": "any",
    }
    record["config"] = {"position_mode": "horizon"}
    save_trial_at(store, db, train_record(version), BEFORE)
    save_trial_at(store, db, record, BEFORE)
    plan = plan_for(store, root)
    (item,) = plan.accounts["judge"]
    options = item.options
    assert (options.exit_rule, options.trail_start_atr, options.trail_gap_atr) == (
        "trail",
        2.0,
        0.5,
    )
    assert options.day_entry == "any"
    assert (plan.modes["judge"], plan.modes["research"]) == ("horizon", "horizon")
    # 銘柄ごとの台帳は、今の設定の数え方
    assert plan.modes["symbol:gmo_fx:USD_JPY"] == CONFIG.portfolio.position_mode


# {
#   "責務": {
#     "test_old_portfolio_keeps_the_symbol_mode":
#       "数え方の記録がない試行は以前の数え方になることを確認する"
#   },
#   "処理": ["今の設定を変えて版の一覧を作る"],
#   "引数": {
#     "trained": "学習済みの模型",
#     "store": "価格の保存先",
#     "db": "価格の保存先のファイル",
#     "root": "模型の保存先"
#   },
#   "戻り値": []
# }
def test_old_portfolio_keeps_the_symbol_mode(trained, store, db, root):
    version = save_version(root, trained)
    save_trial_at(store, db, portfolio_record([(version, *USD)]), BEFORE)
    settings = replace(CONFIG.portfolio, position_mode="horizon")
    plan = day_plan(store, root, replace(CONFIG, portfolio=settings), SYMBOLS, DAY)
    assert plan.modes["judge"] == "symbol"
    assert plan.modes["symbol:gmo_fx:USD_JPY"] == "horizon"


# {
#   "責務": {
#     "test_unsupported_portfolio_is_not_run":
#       "対応していない条件の組み合わせを使わないことを確認する"
#   },
#   "処理": ["条件を1つずつ変えて、口座の状態と理由を調べる"],
#   "引数": {
#     "trained": "学習済みの模型",
#     "store": "価格の保存先",
#     "db": "価格の保存先のファイル",
#     "root": "模型の保存先",
#     "changes": "置き換える条件",
#     "config": "試行の口座の設定",
#     "word": "理由に含まれる語"
#   },
#   "戻り値": []
# }
@pytest.mark.parametrize(
    ("changes", "config", "word"),
    [
        ({"exit_rule": "peak"}, {}, "peak"),
        ({"entry": "stop"}, {}, "stop"),
        ({"day_entry": "evening"}, {}, "evening"),
        ({"exit_rule": "trail", "trail_gap_atr": 0.0}, {}, "trail"),
        ({"exit_rule": "take_profit", "take_profit_atr": 0.0}, {}, "take_profit"),
        ({"scale_in": 2}, {}, "scale_in"),
        ({}, {"position_mode": "version"}, "version"),
    ],
)
def test_unsupported_portfolio_is_not_run(trained, store, db, root, changes, config, word):
    version = save_version(root, trained)
    record = portfolio_record([(version, *USD)])
    record["chosen"][0] |= changes
    record["config"] = config
    save_trial_at(store, db, train_record(version), BEFORE)
    save_trial_at(store, db, record, BEFORE)
    plan = plan_for(store, root)
    for account in ("judge", "research"):
        assert plan.accounts[account] == ()
        status, reason = plan.problems[account]
        assert status == "unsupported_portfolio" and word in reason
    assert plan.accounts["symbol:gmo_fx:USD_JPY"]


# {
#   "責務": {
#     "test_recorded_portfolio_rows_are_supported":
#       "組み合わせの模擬が記録する行を読めることを確認する"
#   },
#   "処理": ["模擬と同じ関数で行を作り、版の一覧を作る"],
#   "引数": {
#     "trained": "学習済みの模型",
#     "store": "価格の保存先",
#     "db": "価格の保存先のファイル",
#     "root": "模型の保存先"
#   },
#   "戻り値": []
# }
def test_recorded_portfolio_rows_are_supported(trained, store, db, root):
    version = save_version(root, trained)
    arrays = {"ts_ms": np.zeros(0, dtype=np.int64)}
    candidate = Candidate(
        version, 1, *USD, HORIZON_MIN, 5, "logistic", "change", *USD, arrays, 10**15
    )
    options = Options("limit", 0.0, (3,), 0.01, exit_rule="repredict", day_entry="any")
    record = portfolio_record([])
    record["chosen"] = [_chosen_row(Chosen(candidate, options))]
    record["config"] = asdict(CONFIG.portfolio)
    save_trial_at(store, db, record, BEFORE)
    plan = plan_for(store, root)
    (item,) = plan.accounts["judge"]
    assert item.options == options


# 記録中の約定の足

OHLC = ("open", "high", "low", "close")


# {
#   "責務": {"live_rows": "中値の足の位置から、記録中の約定の分の行を作る"},
#   "処理": ["約定があれば中値に差を足した四本値にし、なければ値のない行にする"],
#   "引数": {
#     "series": "中値の足", "positions": "足の位置", "shift": "足す差",
#     "complete": "そろったか", "trades": "約定の件数"
#   },
#   "戻り値": {"rows": "行の一覧"}
# }
def live_rows(series, positions, shift=7.0, complete=True, trades=1):
    rows = []
    for position in positions:
        ts_ms = int(series.ts_ms[position])
        if trades == 0:
            rows.append(LiveMinute(*BITFLYER, ts_ms, complete, 0, None, None, None, None, 0.0))
            continue
        prices = (float(getattr(series, name)[position]) + shift for name in OHLC)
        rows.append(LiveMinute(*BITFLYER, ts_ms, complete, trades, *prices, 1.0))
    return rows


# {
#   "責務": {"closes": "足の開始ごとの終値を返す"},
#   "処理": ["開始と終値を組にする"],
#   "引数": {"series": "足"},
#   "戻り値": {"closes": "開始から終値への辞書"}
# }
def closes(series):
    return dict(zip(series.ts_ms.tolist(), series.close.tolist(), strict=True))


# {
#   "責務": {"BrokenLive": "読み出しが常に失敗する、記録中の約定の足の保存先"},
#   "フィールド": {}
# }
class BrokenLive:
    # {
    #   "責務": {"minutes": "読み出しに失敗する"},
    #   "処理": ["失敗する"],
    #   "引数": {"source": "取得元", "symbol": "銘柄", "start_ms": "開始", "end_ms": "終了"},
    #   "戻り値": [],
    #   "エラー": {"sqlite3.OperationalError": "常に"}
    # }
    def minutes(self, source, symbol, start_ms, end_ms):
        raise sqlite3.OperationalError("database disk image is malformed")


# {
#   "責務": {
#     "test_series_prefers_confirmed_then_live_then_quote":
#       "確定した足、記録中の足、気配の中値の順に読み、遅れて確定した分に置き換えることを確認する"
#   },
#   "処理": [
#     "確定した足、記録中の足(約定0件の分とそろっていない分を含む)、気配の足を保存する",
#     "分ごとの出所を調べる",
#     "直近5分に後からそろった分と、照合で確定した足に置き換わるか調べる"
#   ],
#   "引数": {"tmp_path": "一時フォルダ"},
#   "戻り値": []
# }
def test_series_prefers_confirmed_then_live_then_quote(tmp_path):
    series = walk_series(START, 100, seed=2, price=1000.0, step=1.0)
    end = START + 100 * MINUTE_MS
    times = series.ts_ms.tolist()
    with (
        Store(tmp_path / "trade.sqlite3") as store,
        LiveBarStore(tmp_path / "live.sqlite3") as live,
    ):
        store.upsert_bars(quote_bars(*BITFLYER, series))
        confirmed = trade_bars(BITFLYER, part(series, 60))
        store.upsert_bars(confirmed)
        # 確定した足と重なる記録中の足は使わない
        live.upsert(live_rows(series, [p for p in range(55, 80) if p != 70]))
        live.upsert(live_rows(series, [70], trades=0))
        live.upsert(live_rows(series, [85], complete=False))
        cache = SeriesCache(store, 10**9, live, lambda: frozenset({BITFLYER}))
        found, used = cache.load(*BITFLYER, end, TABLE)
        quotes = closes(load_series(store, *BITFLYER, START, end, quotes_only=True))
        # 約定0件のそろった分は、学習と同じく足を作らない
        assert found.ts_ms.tolist() == [ts for p, ts in enumerate(times) if p != 70]
        expected = {bar.start_ms: float(bar.close) for bar in confirmed}
        expected |= {row.start_ms: row.close for row in live_rows(series, range(60, 80))}
        expected |= {ts: quotes[ts] for ts in times[80:]}
        del expected[times[70]]
        assert closes(found) == expected
        assert used == InputBars(True, times[59], True)
        spread_at = spread_from_table(TABLE, "bitflyer BTC_JPY")
        assert found.spread.tolist() == [spread_at(ts) for ts in found.ts_ms.tolist()]
        # 直近5分は読み直し、後からそろった分を使う
        live.upsert(live_rows(series, range(96, 100)))
        later = closes(cache.update(*BITFLYER, end + MINUTE_MS, TABLE))
        assert [later[ts] for ts in times[95:]] == [quotes[times[95]]] + [
            row.close for row in live_rows(series, range(96, 100))
        ]
        # 照合で確定した足は、作り直しで記録中の足と気配の足に置き換わる
        store.upsert_bars(trade_bars(BITFLYER, series))
        cache.invalidate()
        found, used = cache.load(*BITFLYER, end, TABLE)
        traded = trade_bars(BITFLYER, series)
        assert closes(found) == {bar.start_ms: float(bar.close) for bar in traded}
        assert used == InputBars(True, times[-1], False)


# {
#   "責務": {
#     "test_quote_tail_on_gap_or_unverified":
#       "欠けか照合の未合格でquote_tailが1、そろって合格なら0になることを確認する"
#   },
#   "処理": [
#     "確定した足の後を、そろった記録中の足だけにして、合格の前後を調べる",
#     "気配の足もない欠けの分と、その前の時刻を調べる",
#     "記録中の足の保存先が読めない場合と、記録中の足を使わない時刻を調べる"
#   ],
#   "引数": {"tmp_path": "一時フォルダ"},
#   "戻り値": []
# }
def test_quote_tail_on_gap_or_unverified(tmp_path):
    series = walk_series(START, 102, seed=2, price=1000.0, step=1.0)
    end = START + 100 * MINUTE_MS
    times = series.ts_ms.tolist()
    verified = set()
    with (
        Store(tmp_path / "trade.sqlite3") as store,
        LiveBarStore(tmp_path / "live.sqlite3") as live,
    ):
        store.upsert_bars(quote_bars(*BITFLYER, part(series, 100)))
        store.upsert_bars(trade_bars(BITFLYER, part(series, 60)))
        live.upsert(live_rows(series, [p for p in range(60, 100) if p != 75]))
        live.upsert(live_rows(series, [75], trades=0))
        cache = SeriesCache(store, 10**9, live, lambda: frozenset(verified))
        # 照合で合格していない銘柄の記録中の足は、確かめていない入力
        assert cache.load(*BITFLYER, end, TABLE)[1] == InputBars(True, times[59], True)
        # 記録中の足を使わない時刻は、合格の有無に関わらない
        assert cache.load(*BITFLYER, times[60], TABLE)[1] == InputBars(True, times[59], False)
        verified.add(BITFLYER)
        # 約定0件のそろった分は欠けではない
        assert cache.load(*BITFLYER, end, TABLE)[1] == InputBars(True, times[59], False)
        # 100分は記録がなく気配の足もない。101分はそろった分
        live.upsert(live_rows(series, [101]))
        found, used = cache.load(*BITFLYER, end + 2 * MINUTE_MS, TABLE)
        assert found.ts_ms.tolist()[-2:] == [times[99], times[101]]
        assert used == InputBars(True, times[59], True)
        # 欠けより前の時刻の入力は、欠けを含まない
        assert cache.load(*BITFLYER, end, TABLE)[1] == InputBars(True, times[59], False)
        # 保存先が読めなければ、全部をそろっていない分として気配で埋める
        broken = SeriesCache(store, 10**9, BrokenLive(), lambda: frozenset({BITFLYER}))
        found, used = broken.load(*BITFLYER, end, TABLE)
        assert found.ts_ms.tolist() == times[:100]
        assert used == InputBars(True, times[59], True)


# {
#   "責務": {
#     "test_training_ignores_live_bars":
#       "記録中の足があっても、学習の読み方の結果が同じことを確認する"
#   },
#   "処理": ["記録中の足を同じフォルダに保存する前と後で、load_seriesの結果を比べる"],
#   "引数": {"tmp_path": "一時フォルダ"},
#   "戻り値": []
# }
def test_training_ignores_live_bars(tmp_path):
    series = walk_series(START, 100, seed=2, price=1000.0, step=1.0)
    end = START + 100 * MINUTE_MS
    spread_at = spread_from_table(TABLE, "bitflyer BTC_JPY")
    with Store(tmp_path / "fx_trader.sqlite3") as store:
        store.upsert_bars(quote_bars(*BITFLYER, series))
        store.upsert_bars(trade_bars(BITFLYER, part(series, 60)))

        # {
        #   "責務": {"read": "学習と同じ2つの読み方で読む"},
        #   "処理": ["約定の足を優先する読み方と、気配を優先する読み方で読む"],
        #   "引数": {},
        #   "戻り値": {"found": "足の一覧"}
        # }
        def read():
            return [
                load_series(store, *BITFLYER, START, end, spread_at),
                load_series(store, *BITFLYER, START, end, spread_at, prefer_quotes=True),
            ]

        before = read()
        with LiveBarStore(tmp_path / "live_bars.sqlite3") as live:
            live.upsert(live_rows(series, range(100), shift=50.0))
        after = read()
    assert all(same(first, second) for first, second in zip(before, after, strict=True))


# {
#   "責務": {
#     "test_incomplete_live_row_marks_quote_tail":
#       "そろっていない記録中の行がある時に、気配で埋めてquote_tailが1になることを確認する"
#   },
#   "処理": [
#     "確定した足の後を記録中の行で埋め、1分だけそろっていない行にする",
#     "その分が気配の中値になり、合格した銘柄でもquote_tailが1か調べる"
#   ],
#   "引数": {"tmp_path": "一時フォルダ"},
#   "戻り値": []
# }
def test_incomplete_live_row_marks_quote_tail(tmp_path):
    series = walk_series(START, 100, seed=2, price=1000.0, step=1.0)
    end = START + 100 * MINUTE_MS
    times = series.ts_ms.tolist()
    with (
        Store(tmp_path / "trade.sqlite3") as store,
        LiveBarStore(tmp_path / "live.sqlite3") as live,
    ):
        store.upsert_bars(quote_bars(*BITFLYER, series))
        store.upsert_bars(trade_bars(BITFLYER, part(series, 60)))
        live.upsert(live_rows(series, [p for p in range(60, 100) if p != 90]))
        live.upsert(live_rows(series, [90], complete=False))
        cache = SeriesCache(store, 10**9, live, lambda: frozenset({BITFLYER}))
        found, used = cache.load(*BITFLYER, end, TABLE)
        quotes = closes(load_series(store, *BITFLYER, START, end, quotes_only=True))
        assert closes(found)[times[90]] == quotes[times[90]]
        assert used == InputBars(True, times[59], True)
        # そろっていない分より前の時刻の入力は、確かめた入力
        assert cache.load(*BITFLYER, times[90], TABLE)[1] == InputBars(True, times[59], False)


# {
#   "責務": {"test_planned_checks_each_key": "版の検査が行の銘柄ごとに行われることを確認する"},
#   "処理": [
#     "対象外の銘柄の行を先に調べ、同じ版の対象の銘柄の行が使えることを確認する",
#     "手数料の設定がない取引先の行は、先に使えた版でも除外されることを確認する",
#     "除外の理由は、その行の銘柄にだけ付くことを確認する"
#   ],
#   "引数": {"trained": "学習済みの模型", "root": "模型の保存先"},
#   "戻り値": {"value": "なし"}
# }
def test_planned_checks_each_key_and_keeps_reasons(trained, root):
    version = save_version(root, trained)
    options = Options("market", 0.0)
    known = {USD, ("bitflyer", "BTC_JPY")}
    fees = {"gmo_fx": CONFIG.fee_rates["gmo_fx"]}
    checked: dict = {}

    def planned(key):
        return signals._planned_version(
            version,
            key,
            HORIZON_MIN,
            options,
            known=known,
            fee_rates=fees,
            root=root,
            checked=checked,
        )

    # 対象外の銘柄の行を先に調べても、同じ版の対象の銘柄の行は使える
    item, reason = planned(("gmo_fx", "GBP_JPY"))
    assert item is None and reason is not None
    item, reason = planned(USD)
    assert reason is None and item is not None and item.symbol == "USD_JPY"
    # 手数料の設定がない取引先の行は、先に使えた版でも除外する。理由は行の銘柄にだけ付く
    item, reason = planned(("bitflyer", "BTC_JPY"))
    assert item is None and "手数料" in reason
    item, reason = planned(USD)
    assert reason is None and item is not None
