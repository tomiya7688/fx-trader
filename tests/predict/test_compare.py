import json
import shutil
import sqlite3
from dataclasses import replace
from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from pipeline_data import (
    DAY_MS,
    END_MS,
    HOLDOUT_MS,
    REAL_CONFIG,
    START_MS,
    make_crypto_db,
    make_fx_db,
    mid_prices,
    price_bars,
    small_config,
)
from test_portfolio import (
    T0,
    at,
    make_config,
    moving_series,
    save_version,
    signal_arrays,
    store_quotes,
)

from fx_trader.cli import main
from fx_trader.models import MINUTE_MS, Bar, Quote
from fx_trader.predict import analog, compare, cot, evaluate, registry
from fx_trader.predict.backtest import Costs
from fx_trader.predict.compare import (
    BASELINES,
    compare_exits,
    compare_positions,
    compare_versions,
    run_compare,
    run_compare_exits,
    run_compare_orchestration,
    run_compare_positions,
)
from fx_trader.predict.decision import DECISIONS, entry_cost
from fx_trader.predict.features import FEATURE_GROUPS
from fx_trader.predict.orchestrate import METHODS, combine
from fx_trader.predict.portfolio import Candidate, Options, _variants, trading_day
from fx_trader.predict.report import render_report
from fx_trader.predict.series import Series, floor_spread, venue_spread_table
from fx_trader.predict.sessions import forced_exit_ms, no_entry
from fx_trader.storage import Store

DEFAULT = Path(__file__).resolve().parents[2] / "config" / "default.toml"
STEP_MS = 15 * MINUTE_MS
ALL_GROUPS = tuple(FEATURE_GROUPS)
# 取得元ごとの、版の銘柄と入力の取得元
SOURCES = {
    "gmo_fx": ("USD_JPY", "gmo_fx"),
    "fxcm": ("USD_JPY", "gmo_fx"),
    "bitflyer": ("BTC_JPY", "bitflyer"),
}


# {
#   "責務": {"times": "合成の足の最初の日から数えた期間の、15分ごとの予測の時刻を返す"},
#   "処理": ["開始の日から終了の日の前までの時刻を並べる"],
#   "引数": {"first_day": "最初の日", "stop_day": "終わりの日(含まない)"},
#   "戻り値": {"ts_ms": "予測の時刻(int64)"}
# }
def times(first_day, stop_day):
    return np.arange(
        START_MS + int(first_day * DAY_MS), START_MS + int(stop_day * DAY_MS), STEP_MS
    ).astype(np.int64)


# {
#   "責務": {"alternating": "買いと売りを交互にした向きを返す"},
#   "処理": ["偶数の行を買い、奇数の行を売りにする"],
#   "引数": {"count": "行の数"},
#   "戻り値": {"direction": "向き(int8)"}
# }
def alternating(count):
    return np.where(np.arange(count) % 2 == 0, 1, -1).astype(np.int8)


# {
#   "責務": {"write_version": "情報と合図だけを持つ版のフォルダを作る"},
#   "処理": ["情報を書く。指定がNoneの項目は書かない", "合図を保存する"],
#   "引数": {
#     "root": "模型の保存先", "name": "版の名前", "ts_ms": "合図の予測の時刻",
#     "direction": "合図の向き。Noneは交互", "changes": "置き換える情報の項目"
#   },
#   "戻り値": {"name": "版の名前"},
#   "副作用": {"ファイル": "版のフォルダを作る"}
# }
def write_version(root, name, ts_ms, direction=None, **changes):
    source = changes.get("source", "gmo_fx")
    symbol, venue = SOURCES[source]
    meta = {
        "symbol": symbol,
        "horizon_min": 60,
        "step_min": 15,
        "source": source,
        "method": "logistic",
        "decision": "change",
        "holdout_start": HOLDOUT_MS,
        "input": {"source": venue, "symbol": symbol, "others": {}, "spread_tables": {}},
        "others": [],
        "config": {"threshold": 0.55, "atr_multiple": 2.0, "feature_groups": []},
        "feature_version": 3,
        "feature_groups": [],
        "signals": True,
    } | changes
    meta = {key: value for key, value in meta.items() if value is not None}
    directory = root / name
    directory.mkdir(parents=True)
    (directory / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    count = len(ts_ms)
    direction = alternating(count) if direction is None else direction
    registry.save_signals(
        root,
        name,
        {
            "ts_ms": np.asarray(ts_ms, dtype=np.int64),
            "direction": np.asarray(direction, dtype=np.int8),
            "ev": np.zeros(count),
            "cost": np.full(count, 0.01),
            "stop_width": np.full(count, 0.3),
            "atr": np.full(count, 0.15),
            "hour": np.zeros(count, dtype=np.int8),
            "vote": np.zeros(count, dtype=np.int8),
        },
    )
    return name


# {
#   "責務": {"root": "模型の保存先の一時フォルダを返す"},
#   "処理": ["まだないフォルダの場所を返す"],
#   "引数": {"tmp_path": "一時フォルダ"},
#   "戻り値": {"root": "模型の保存先"}
# }
@pytest.fixture
def root(tmp_path):
    return tmp_path / "data" / "models"


# {
#   "責務": {"store": "合成のFXの足を持つ保存先を開く"},
#   "処理": ["共有の保存先の写しを開いて渡し、終わったら閉じる"],
#   "引数": {"fx_db": "保存先の写し"},
#   "戻り値": {"store": "保存先"}
# }
@pytest.fixture
def store(fx_db):
    with Store(fx_db) as opened:
        yield opened


def test_compare_uses_common_period(store, root):
    early, late = times(1, 4), times(2, 5)
    write_version(root, "before", early, np.ones(len(early), dtype=np.int8))
    write_version(root, "after", late)
    # 重なりの期間の合図だけを持つ版
    inside_early = early >= late[0]
    inside_late = late <= early[-1]
    write_version(
        root, "before_cut", early[inside_early], np.ones(inside_early.sum(), dtype=np.int8)
    )
    write_version(root, "after_cut", late[inside_late], alternating(len(late))[inside_late])
    config = small_config()

    pair = compare_versions(store, root, config, ["before"], ["after"])["pairs"][0]
    cut = compare_versions(store, root, config, ["before_cut"], ["after_cut"])["pairs"][0]

    assert pair["period"] == {"start_ms": int(late[0]), "end_ms": int(early[-1])}
    assert pair["before"] == cut["before"]
    assert pair["after"] == cut["after"]
    assert pair["before"]["rows"] == pair["after"]["rows"] == int(inside_early.sum())
    # 15分ごとの合図と60分の保有なので、建てる時間帯の合図のおよそ4件に1件を建てる
    entries = int(np.count_nonzero(~no_entry(late[inside_late] + MINUTE_MS)))
    assert 0 < pair["after"]["trades"] <= entries
    assert pair["after"]["missing_prices"] == 0
    for key in ("mean", "win_day_ratio", "trades", "worst"):
        expected = pair["after"][key] - pair["before"][key]
        assert pair["difference"][key] == pytest.approx(expected)
    # 同じ日の数で平均を比べる
    assert pair["before"]["days"] == pair["after"]["days"] > 0
    for side in ("before", "after"):
        assert pair[side]["mean"] == pytest.approx(pair[side]["total"] / pair[side]["days"])


# {
#   "責務": {"alter_after_holdout": "境目以後の足と気配を、大きく違う値にする"},
#   "処理": ["境目以後の足を書き換え、境目以後に差の大きい気配を足す"],
#   "引数": {"store": "保存先", "source": "版の学習の取得元"},
#   "戻り値": [],
#   "副作用": {"データベース": "足と気配を変える"}
# }
def alter_after_holdout(store, source):
    symbol, venue = SOURCES[source]
    shifts = {"trade": 0.0} if source == "bitflyer" else {"bid": -0.01, "ask": 0.01}
    for name in {source, venue}:
        bars = price_bars(name, symbol, mid_prices(99), shifts, alter_from_ms=HOLDOUT_MS)
        store.upsert_bars([bar for bar in bars if bar.start_ms >= HOLDOUT_MS])
        store.insert_quotes(
            [
                Quote(name, symbol, HOLDOUT_MS + hour * 3_600_000, Decimal(100), Decimal(200))
                for hour in range(48)
            ]
        )


@pytest.mark.parametrize("source", ["gmo_fx", "fxcm", "bitflyer"])
def test_compare_ignores_holdout_prices(tmp_path, root, source):
    db = tmp_path / "prices.sqlite3"
    (make_crypto_db if source == "bitflyer" else make_fx_db)(db)
    ts = times(4, 6)
    ts = ts[ts < HOLDOUT_MS]
    # 最後の合図の取引は、境目をまたぐ長さを持つ
    assert HOLDOUT_MS - ts[-1] < 60 * MINUTE_MS
    write_version(root, "before", ts, np.ones(len(ts), dtype=np.int8), source=source)
    write_version(root, "after", ts, source=source)
    config = small_config()
    with Store(db) as store:
        first = compare_versions(store, root, config, ["before"], ["after"])
        alter_after_holdout(store, source)
        second = compare_versions(store, root, config, ["before"], ["after"])

    assert first["pairs"][0]["after"]["trades"] > 0
    assert second == first


def test_compare_reads_only_prices_before_the_holdout(store, root, monkeypatch):
    ts = times(1, 3)
    write_version(root, "before", ts, source="fxcm")
    write_version(root, "after", ts, source="fxcm")
    ends = []
    for name in ("iter_bars", "iter_quotes"):
        original = getattr(Store, name)

        # {
        #   "責務": {"spy": "読み出しの終わりの時刻を記録して、本物の読み出しを呼ぶ"},
        #   "処理": ["最後の引数の終わりの時刻を足す"],
        #   "引数": {"self": "保存先", "args": "読み出しの引数", "original": "本物の読み出し"},
        #   "戻り値": {"rows": "読み出しの結果"}
        # }
        def spy(self, *args, original=original):
            ends.append(args[-1])
            return original(self, *args)

        monkeypatch.setattr(Store, name, spy)

    compare_versions(store, root, small_config(), ["before"], ["after"])

    assert ends and max(ends) <= HOLDOUT_MS


def test_compare_uses_the_version_table_without_old_quotes(tmp_path, root):
    db = tmp_path / "prices.sqlite3"
    make_crypto_db(db)
    connection = sqlite3.connect(db)
    with connection:
        connection.execute("DELETE FROM quotes")
    connection.close()
    ts = times(1, 3)
    table = {str(hour): 0.02 for hour in range(24)}
    inputs = {"source": "bitflyer", "symbol": "BTC_JPY", "others": {}}
    for name in ("before", "after"):
        write_version(
            root,
            name,
            ts,
            source="bitflyer",
            input=inputs | {"spread_tables": {"BTC_JPY": table}},
        )
    with Store(db) as store:
        result = compare_versions(store, root, small_config(), ["before"], ["after"])
    assert result["pairs"][0]["after"]["trades"] > 0


def test_compare_does_not_use_holdout(store, root, fx_db):
    ts = times(1, 3)
    write_version(root, "before", ts)
    write_version(root, "after", ts)

    record = run_compare(store, root, small_config(), ["before"], ["after"], END_MS)

    assert record["status"] == "ok"
    assert store.holdout_boundary("USD_JPY", 60) is None
    connection = sqlite3.connect(fx_db)
    try:
        assert connection.execute("SELECT COUNT(*) FROM holdout_uses").fetchone() == (0,)
    finally:
        connection.close()


def test_compare_reads_v2_signals(store, root, monkeypatch):
    ts = times(1, 3)
    write_version(root, "old", ts, feature_version=2, feature_groups=None)
    write_version(root, "new", ts, feature_groups=list(ALL_GROUPS))
    # 模型のファイルは読めない内容にして、読み込みの関数も失敗させる
    (root / "old" / "models.pkl").write_bytes(b"not a pickle")

    # {
    #   "責務": {"refuse": "模型を読んだら失敗させる"},
    #   "処理": ["常に失敗する"],
    #   "引数": {"args": "読み込みの引数"},
    #   "戻り値": [],
    #   "エラー": {"AssertionError": "常に"}
    # }
    def refuse(*args):
        raise AssertionError("模型を読みました")

    monkeypatch.setattr(registry, "load_model", refuse)
    monkeypatch.setattr(registry.pickle, "load", refuse)

    result = compare_versions(store, root, small_config(), ["old"], ["new"])

    pair = result["pairs"][0]
    assert (pair["before_version"], pair["after_version"]) == ("old", "new")
    assert pair["before_groups"] == []
    assert pair["after_groups"] == list(ALL_GROUPS)
    assert pair["before"] == pair["after"]
    # 群の差が1つではないので、群の判定はしない
    assert result["groups"] == []


@pytest.mark.parametrize(
    "changes",
    [
        {"symbol": "EUR_JPY"},
        {"horizon_min": 240},
        {"source": "fxcm"},
        {"method": "boosting"},
        {"decision": "ev"},
        {"holdout_start": HOLDOUT_MS - MINUTE_MS},
    ],
)
def test_compare_rejects_mismatched_pairs(store, root, changes):
    ts = times(1, 3)
    write_version(root, "before", ts)
    write_version(root, "after", ts, **changes)
    with pytest.raises(ValueError, match="組"):
        compare_versions(store, root, small_config(), ["before"], ["after"])


# {
#   "責務": {"condition": "版の情報のうち、前と後で同じにする条件の項目を作る"},
#   "処理": ["基準の条件に、指定の値を置き換える"],
#   "引数": {"changes": "置き換える設定の項目"},
#   "戻り値": {"config": "版の情報の設定"}
# }
def condition(**changes):
    return {"threshold": 0.55, "atr_multiple": 2.0, "feature_groups": []} | changes


# {
#   "責務": {
#     "test_compare_rejects_different_conditions":
#       "群の他の条件が違う組を誤りにすることを確かめる"
#   },
#   "処理": ["条件を1つ変えた後の版と比べて、違う項目の名前を調べる"],
#   "引数": {
#     "store": "保存先",
#     "root": "模型の保存先",
#     "changes": "後の版の違う情報",
#     "name": "誤りに出る項目の名前"
#   },
#   "戻り値": []
# }
@pytest.mark.parametrize(
    ("changes", "name"),
    [
        ({"step_min": 5}, "step_min"),
        ({"others": ["EUR_JPY"]}, "others"),
        (
            {
                "input": {
                    "source": "gmo_fx",
                    "symbol": "USD_JPY",
                    "others": {"EUR_JPY": "EUR_JPY"},
                    "spread_tables": {},
                }
            },
            "input.others",
        ),
        (
            {
                "input": {
                    "source": "gmo_x",
                    "symbol": "USD_JPY",
                    "others": {},
                    "spread_tables": {},
                }
            },
            "input.source",
        ),
        ({"config": condition(threshold=0.6)}, "config.threshold"),
        ({"config": condition(train_days=10)}, "config.train_days"),
    ],
)
def test_compare_rejects_different_conditions(store, root, changes, name):
    ts = times(1, 3)
    write_version(root, "before", ts)
    write_version(root, "after", ts, **changes)
    with pytest.raises(ValueError, match="条件が違います") as error:
        compare_versions(store, root, small_config(), ["before"], ["after"])
    assert name in str(error.value)


# {
#   "責務": {
#     "test_compare_allows_different_groups_and_spread_tables":
#       "群と仮定のスプレッドの表の違いは許すことを確かめる"
#   },
#   "処理": ["群の項目がない版と全部の群の版を比べる"],
#   "引数": {"store": "保存先", "root": "模型の保存先"},
#   "戻り値": []
# }
def test_compare_allows_different_groups_and_spread_tables(store, root):
    ts = times(1, 3)
    inputs = {"source": "gmo_fx", "symbol": "USD_JPY", "others": {}}
    # 版2の版は、設定に群の項目がない。仮定のスプレッドの表はデータなので違ってよい
    write_version(
        root,
        "before",
        ts,
        config={"threshold": 0.55, "atr_multiple": 2.0},
        input=inputs | {"spread_tables": {"USD_JPY": {"0": 0.1}}},
    )
    write_version(root, "after", ts, config=condition(feature_groups=list(ALL_GROUPS)))
    assert compare_versions(store, root, small_config(), ["before"], ["after"])["tried_pairs"] == 1


# 後から足した口座の設定は、片方の版にだけあっても比較の模擬に使わないので、比べられる
@pytest.mark.parametrize("newer", ["after", "before"])
def test_compare_allows_portfolio_keys_added_after_training(store, root, newer):
    ts = times(1, 3)
    old = {"budget_yen": 100000.0, "limit_minutes": 5}
    added = {
        "trail_start_atr": [1.0],
        "trail_gap_atr": [0.5],
        "carry": {"verified": False},
        "position_mode": "symbol",
        "promotion_min_days": 10,
        "promotion_max_days": 20,
    }
    for name in ("before", "after"):
        portfolio = old | added if name == newer else old
        write_version(root, name, ts, config=condition(portfolio=portfolio))
    assert compare_versions(store, root, small_config(), ["before"], ["after"])["tried_pairs"] == 1


# 両方にある値の違いと、他の項目の片方だけの違いは、今までどおり比べない
@pytest.mark.parametrize(
    ("before", "after"),
    [
        ({"budget_yen": 1.0}, {"budget_yen": 2.0}),
        ({"budget_yen": 1.0}, {"budget_yen": 1.0, "limit_minutes": 5}),
        ({"trail_gap_atr": [0.5]}, {"trail_gap_atr": [1.0]}),
        (None, {"budget_yen": 1.0}),
    ],
)
def test_compare_rejects_other_portfolio_differences(store, root, before, after):
    ts = times(1, 3)
    for name, portfolio in (("before", before), ("after", after)):
        changes = {} if portfolio is None else {"portfolio": portfolio}
        write_version(root, name, ts, config=condition(**changes))
    with pytest.raises(ValueError, match="config.portfolio"):
        compare_versions(store, root, small_config(), ["before"], ["after"])


@pytest.mark.parametrize(
    ("before", "after", "message"),
    [
        ([], ["a"], "指定"),
        (["a"], [], "指定"),
        (["a", "a"], ["b"], "2つ"),
        (["a"], ["b", "c"], "2つ"),
        (["a", "other"], ["b"], "組"),
    ],
)
def test_compare_rejects_bad_version_lists(store, root, before, after, message):
    ts = times(1, 3)
    for name in ("a", "b", "c"):
        write_version(root, name, ts)
    write_version(root, "other", ts, method="boosting")
    with pytest.raises(ValueError, match=message):
        compare_versions(store, root, small_config(), before, after)


# {
#   "責務": {
#     "test_compare_rejects_unusable_versions": "比べられない版を誤りにすることを確かめる"
#   },
#   "処理": ["合図か情報が不正な後の版と比べて、理由を調べる"],
#   "引数": {
#     "store": "保存先",
#     "root": "模型の保存先",
#     "ts": "後の版の合図の時刻",
#     "changes": "後の版の情報",
#     "message": "理由"
#   },
#   "戻り値": []
# }
@pytest.mark.parametrize(
    ("ts", "changes", "message"),
    [
        (times(4, 6.5), {}, "境目以後"),
        (times(4, 5), {}, "重なり"),
        (times(1, 1), {}, "合図がありません"),
        (times(1, 3), {"holdout_start": None}, "holdout_start"),
        (times(1, 3), {"others": None}, "others"),
        (times(1, 3), {"config": None}, "config"),
    ],
)
def test_compare_rejects_unusable_versions(store, root, ts, changes, message):
    write_version(root, "before", times(1, 3))
    write_version(root, "after", ts, **changes)
    with pytest.raises(ValueError, match=message):
        compare_versions(store, root, small_config(), ["before"], ["after"])


def test_compare_pairs_several_ablations_with_one_version(store, root):
    ts = times(1, 3)
    without = {name: [other for other in ALL_GROUPS if other != name] for name in ALL_GROUPS}
    write_version(root, "full", ts, horizon_min=240, feature_groups=list(ALL_GROUPS))
    write_version(root, "no_trend", ts, horizon_min=240, feature_groups=without["trend"])
    write_version(
        root,
        "no_round",
        ts,
        np.ones(len(ts), dtype=np.int8),
        horizon_min=240,
        feature_groups=without["round"],
    )

    result = compare_versions(store, root, small_config(), ["no_trend", "no_round"], ["full"])

    assert [pair["before_version"] for pair in result["pairs"]] == ["no_trend", "no_round"]
    assert [group["group"] for group in result["groups"]] == ["trend", "round"]
    assert (result["tried_pairs"], result["tried_units"], result["tried_groups"]) == (2, 1, 2)
    # 10組そろわないので、採用は判定しない
    for group in result["groups"]:
        assert (group["tested"], group["adopted"]) == (1, None)


# {
#   "責務": {"unit_pairs": "1つの組の、手法ごとの比較の行を作る"},
#   "処理": ["前と後の1日の平均を持つ行にする"],
#   "引数": {
#     "symbol": "銘柄", "horizon_min": "時間幅", "before": "手法ごとの前の平均",
#     "after": "手法ごとの後の平均", "removed": "前の版で外した群の名前"
#   },
#   "戻り値": {"pairs": "比較の行"}
# }
def unit_pairs(symbol, horizon_min, before, after, removed=("trend",)):
    return [
        {
            "source": "gmo_fx",
            "symbol": symbol,
            "horizon_min": horizon_min,
            "before_groups": [name for name in ALL_GROUPS if name not in removed],
            "after_groups": list(ALL_GROUPS),
            "before": {"mean": old},
            "after": {"mean": new},
        }
        for old, new in zip(before, after, strict=True)
    ]


# {
#   "責務": {"ten_units": "指定の数の組で後が上回る、10組の比較の行を作る"},
#   "処理": ["5銘柄と2つの時間幅の組を作り、先頭の指定の数の組で後を大きくする"],
#   "引数": {"wins": "後が上回る組の数"},
#   "戻り値": {"pairs": "比較の行"}
# }
def ten_units(wins):
    units = [(f"S{number}", horizon) for number in range(5) for horizon in (240, 1440)]
    return [
        pair
        for position, (symbol, horizon) in enumerate(units)
        # 中央値は後の2番目の値。1つだけの大きな値では勝ちにならない
        for pair in unit_pairs(
            symbol,
            horizon,
            [0.0, 0.0, 0.0],
            [9.0, 0.1, -1.0] if position < wins else [9.0, -0.1, -1.0],
        )
    ]


@pytest.mark.parametrize(("wins", "adopted"), [(6, True), (5, False), (10, True), (0, False)])
def test_group_is_adopted_by_six_of_ten_units(wins, adopted):
    (group,) = compare._group_results(ten_units(wins))
    assert (group["group"], group["tested"], group["wins"]) == ("trend", 10, wins)
    assert group["adopted"] is adopted
    unit = group["units"][0]
    assert unit["pairs"] == 3
    assert unit["before_median"] == 0.0
    assert unit["after_median"] == (0.1 if wins else -0.1)


def test_group_needs_ten_units_and_one_removed_group():
    (group,) = compare._group_results(ten_units(10)[:-3])
    assert (group["tested"], group["adopted"]) == (9, None)
    # 15分、2つの群を外した組、全部の群でない後の版は、判定に使わない
    other = unit_pairs("S0", 15, [0.0], [1.0])
    other += unit_pairs("S0", 240, [0.0], [1.0], removed=("trend", "round"))
    other += [
        pair | {"after_groups": list(ALL_GROUPS[:-1])}
        for pair in unit_pairs("S0", 240, [0.0], [1.0], removed=("trend", "events"))
    ]
    assert compare._group_results(other) == []


def test_group_unit_without_a_daily_mean_is_not_won():
    (group,) = compare._group_results(unit_pairs("S0", 240, [None], [None]))
    assert group["wins"] == 0
    assert group["units"][0]["before_median"] is None


def test_compare_of_a_trained_version_matches_its_trades(trained):
    record = trained.record
    config = small_config()
    with Store(trained.db) as store:
        result = compare_versions(
            store, trained.models, config, [record["version"]], [record["version"]]
        )

    pair = result["pairs"][0]
    assert pair["before"] == pair["after"]
    assert pair["after"]["trades"] == record["results"]["trades"]["count"] > 0
    assert pair["after"]["rows"] == record["results"]["rows"]
    assert pair["after"]["missing_prices"] == 0


def test_compare_failure_is_recorded(store, root):
    record = run_compare(store, root, small_config(), ["missing"], ["missing"], END_MS)

    assert record["status"] == "failed"
    assert "FileNotFoundError" in record["reason"]
    (saved,) = store.trials()
    assert (saved["kind"], saved["status"], saved["before"]) == ("compare", "failed", ["missing"])


# {
#   "責務": {"options": "一時の保存先を使うコマンドの共通の引数を作る"},
#   "処理": ["保存先を差し替えた設定を書く"],
#   "引数": {"tmp_path": "一時フォルダ", "db": "保存先のファイル"},
#   "戻り値": {"options": "引数"}
# }
def options(tmp_path, db):
    config = tmp_path / "config.toml"
    text = DEFAULT.read_text(encoding="utf-8")
    config.write_text(
        text.replace('"data/fx_trader.sqlite3"', json.dumps(db.as_posix())), encoding="utf-8"
    )
    return ["--config", str(config), "--predict-config", str(REAL_CONFIG)]


# {
#   "責務": {
#     "test_compare_cli_records_trial":
#       "比較のコマンドが試行を記録して要約を表示することを確かめる"
#   },
#   "処理": ["2組の版を比べて、記録と出力を調べる"],
#   "引数": {"tmp_path": "一時フォルダ", "fx_db": "保存先の写し", "capsys": "出力の記録"},
#   "戻り値": []
# }
def test_compare_cli_records_trial(tmp_path, fx_db, capsys):
    db = tmp_path / "data" / "fx.sqlite3"
    db.parent.mkdir()
    db.write_bytes(fx_db.read_bytes())
    models = db.parent / "models"
    ts = times(1, 3)
    for method in ("logistic", "boosting"):
        write_version(models, f"before_{method}", ts, method=method)
        write_version(models, f"after_{method}", ts, method=method)
    arguments = [
        "compare",
        "--before",
        "before_logistic,before_boosting",
        "--after",
        "after_boosting, after_logistic",
    ]

    assert main([*options(tmp_path, db), *arguments], now_ms=END_MS) == 0

    with Store(db) as store:
        (record,) = store.trials()
    assert (record["kind"], record["status"], record["tried_pairs"]) == ("compare", "ok", 2)
    assert (record["tried_units"], record["tried_groups"]) == (1, 0)
    assert [pair["after_version"] for pair in record["pairs"]] == [
        "after_logistic",
        "after_boosting",
    ]
    output = capsys.readouterr().out
    assert "比べた組: 2件" in output
    assert "行の数" in output
    assert "USD_JPY" in output


# {
#   "責務": {
#     "test_compare_cli_shows_found_units":
#       "判定しない群で、見つかった組の数を表示することを確かめる"
#   },
#   "処理": ["1組だけの群の版を比べて、出力を調べる"],
#   "引数": {"tmp_path": "一時フォルダ", "fx_db": "保存先の写し", "capsys": "出力の記録"},
#   "戻り値": []
# }
def test_compare_cli_shows_found_units(tmp_path, fx_db, capsys):
    db = tmp_path / "data" / "fx.sqlite3"
    db.parent.mkdir()
    db.write_bytes(fx_db.read_bytes())
    ts = times(1, 3)
    full = list(ALL_GROUPS)
    models = db.parent / "models"
    write_version(models, "no_trend", ts, horizon_min=240, feature_groups=full[1:])
    write_version(models, "full", ts, horizon_min=240, feature_groups=full)
    arguments = ["compare", "--before", "no_trend", "--after", "full"]

    assert main([*options(tmp_path, db), *arguments], now_ms=END_MS) == 0

    assert "判定しない(組が1件。判定には10件必要)" in capsys.readouterr().out


def test_compare_cli_failure(tmp_path, fx_db, capsys):
    arguments = ["compare", "--before", "missing", "--after", "missing"]
    assert main([*options(tmp_path, fx_db), *arguments], now_ms=END_MS) == 1
    assert "比べられません" in capsys.readouterr().err
    with Store(fx_db) as store:
        assert len(store.trials()) == 1


@pytest.mark.parametrize("value", ["", "a,,b", "a,a"])
def test_compare_cli_rejects_bad_lists(value, capsys):
    with pytest.raises(SystemExit):
        main(["compare", "--before", value, "--after", "b"])
    assert "--before" in capsys.readouterr().err


# {
#   "責務": {"test_compare_section": "レポートの比較の節の値を確かめる"},
#   "処理": ["比べた試行のレポートで、行の数と判定しない理由を調べる"],
#   "引数": {"store": "保存先", "root": "模型の保存先"},
#   "戻り値": []
# }
def test_compare_section(store, root):
    ts = times(1, 3)
    full = list(ALL_GROUPS)
    write_version(
        root,
        "no_trend",
        ts,
        np.ones(len(ts), dtype=np.int8),
        horizon_min=1440,
        feature_groups=full[1:],
    )
    write_version(root, "full", ts, horizon_min=1440, feature_groups=full)
    run_compare(store, root, small_config(), ["no_trend"], ["full"], END_MS)
    (record,) = store.trials()
    pair = record["pairs"][0]

    html = render_report([record])

    section = html.split("<h2>前と後の比較</h2>")[1].split("<h2>最終確認の結果</h2>")[0]
    for caption in ("前と後の比較の組", "群の採用の判定", "群の判定の銘柄と時間幅"):
        assert f"<caption>{caption}</caption>" in section
    for text in (
        "no_trend",
        "full",
        "当日の終わり",
        "判定しない",
        f"{pair['before']['mean']:+.4%}",
        f"{pair['after']['mean']:+.4%}",
        f"{pair['difference']['mean']:+.4%}",
        "合図の足が価格にない数(前)",
        "予測の行の数(前)",
        "予測の行の数(後)",
        # 10組そろわない群は、見つかった組の数を出す
        "判定しない(組が1件。判定には10件必要)",
    ):
        assert text in section, text
    assert f"<td>{pair['before']['rows']:,}</td>" in section
    assert "<td>比較</td>" in html


def test_compare_section_without_records():
    html = render_report([])
    section = html.split("<h2>前と後の比較</h2>")[1].split("<h2>最終確認の結果</h2>")[0]
    assert "前と後の比較の組: 記録がありません" in section


def test_compare_costs_come_from_the_current_config(store, root):
    ts = times(1, 3)
    write_version(root, "before", ts)
    write_version(root, "after", ts)
    config = small_config()
    expensive = replace(config, fee_rates=config.fee_rates | {"gmo_fx": 0.01})

    cheap = compare_versions(store, root, config, ["before"], ["after"])["pairs"][0]
    costly = compare_versions(store, root, expensive, ["before"], ["after"])["pairs"][0]

    assert costly["after"]["total"] < cheap["after"]["total"]
    with pytest.raises(ValueError, match="手数料"):
        compare_versions(store, root, replace(config, fee_rates={}), ["before"], ["after"])


def test_compare_shares_the_exit_days(store, root):
    # 2日目の取引日は4時間分の行しかなく、市場が開いた日に数えない。後の版だけがその日に決済する
    ts = times(1, 1 + 26 / 24)
    early = ts < START_MS + DAY_MS + 20 * 3_600_000
    late = ts >= START_MS + DAY_MS + int(22.5 * 3_600_000)
    write_version(root, "before", ts, early.astype(np.int8))
    write_version(root, "after", ts, (early | late).astype(np.int8))

    pair = compare_versions(store, root, small_config(), ["before"], ["after"])["pairs"][0]

    assert pair["after"]["trades"] > pair["before"]["trades"]
    assert pair["before"]["days"] == pair["after"]["days"] == 2


def test_compare_uses_the_venue_spread_as_the_floor(store, root):
    ts = times(1, 3)
    write_version(root, "before", ts, source="fxcm")
    write_version(root, "after", ts, source="fxcm")
    config = small_config()
    first = compare_versions(store, root, config, ["before"], ["after"])["pairs"][0]
    # 境目より前の取引先の足の差を大きくすると、費用が増える
    shifts = {"bid": -0.5, "ask": 0.5}
    bars = price_bars("gmo_fx", "USD_JPY", mid_prices(1), shifts)
    store.upsert_bars([bar for bar in bars if bar.start_ms < HOLDOUT_MS])
    second = compare_versions(store, root, config, ["before"], ["after"])["pairs"][0]

    assert second["after"]["total"] < first["after"]["total"]


def test_compare_rejects_versions_without_prices(store, root):
    ts = times(1, 3)
    inputs = {"source": "gmo_fx", "symbol": "GBP_JPY", "others": {}, "spread_tables": {}}
    for name in ("before", "after"):
        write_version(root, name, ts, symbol="GBP_JPY", input=inputs)
    with pytest.raises(ValueError, match="価格がありません"):
        compare_versions(store, root, small_config(), ["before"], ["after"])


# 1日後の版の比較は、取引先の市場の時刻の決まりで模擬の売買をする
def test_compare_simulates_day_horizon(store, root, monkeypatch):
    ts_ms = times(1, 4)
    for name in ("before", "after"):
        write_version(root, name, ts_ms, horizon_min=11440)
        # 損切りに当たらない幅にして、時間の決済だけを調べる
        arrays = registry.load_signals(root, name)
        (root / name / "signals.npz").unlink()
        registry.save_signals(root, name, arrays | {"stop_width": np.full(len(ts_ms), 50.0)})
    made = []
    real = compare.simulate

    # {
    #   "責務": {"simulate": "取引を残して、元の模擬の売買を呼ぶ"},
    #   "処理": ["呼んで残す"],
    #   "引数": {"series": "足", "signals": "合図", "kwargs": "条件"},
    #   "戻り値": {"trades": "取引"}
    # }
    def simulate(series, signals, **kwargs):
        trades = real(series, signals, **kwargs)
        made.append((kwargs["market"], kwargs["carry"], trades))
        return trades

    monkeypatch.setattr(compare, "simulate", simulate)

    pair = compare_versions(store, root, small_config(), ["before"], ["after"])["pairs"][0]

    assert pair["before"] == pair["after"]
    assert len(made) == 2
    assert pair["carry_verified"] is False
    for market, carry, trades in made:
        assert market == "fx"
        assert carry == small_config().portfolio.carry.instrument("gmo_fx", "USD_JPY")
        assert any(len(trade.day_parts) >= 2 for trade in trades)
        # 3日の合図で、24時間の建玉は1日に1件ほど
        assert 1 <= len(trades) <= 4
        assert {trade.reason for trade in trades} == {"horizon"}
        for trade in trades:
            assert trade.exit_ms == forced_exit_ms(trade.entry_ms, 11440, "fx")


# {
#   "責務": {"saved_without_time": "比較の記録から、実行ごとに変わる項目を除く"},
#   "処理": ["経過の秒数を除く"],
#   "引数": {"record": "記録した試行の内容"},
#   "戻り値": {"values": "残りの項目"}
# }
def saved_without_time(record):
    return {key: value for key, value in record.items() if key != "elapsed_seconds"}


# {
#   "責務": {"exit_versions": "境目より前の合図を持つ、1時間と1日後の版を作る"},
#   "処理": ["2つの版を保存する"],
#   "引数": {"root": "模型の保存先"},
#   "戻り値": {"names": "版の名前"}
# }
def exit_versions(root):
    ts = times(1, 6)
    ts = ts[ts < HOLDOUT_MS]
    write_version(root, "hour", ts)
    write_version(root, "day", ts, horizon_min=11440)
    return ["hour", "day"]


@pytest.mark.parametrize("run", [run_compare_exits, run_compare_positions])
def test_compare_exits_ignores_holdout(tmp_path, root, monkeypatch, run):
    db = tmp_path / "prices.sqlite3"
    make_fx_db(db)
    names = exit_versions(root)
    config = small_config()
    ends = []
    for name in ("iter_bars", "iter_quotes"):
        original = getattr(Store, name)

        # {
        #   "責務": {"spy": "読み出しの終わりの時刻を記録して、本物の読み出しを呼ぶ"},
        #   "処理": ["最後の引数の終わりの時刻を足す"],
        #   "引数": {"self": "保存先", "args": "読み出しの引数", "original": "本物の読み出し"},
        #   "戻り値": {"rows": "読み出しの結果"}
        # }
        def spy(self, *args, original=original):
            ends.append(args[-1])
            return original(self, *args)

        monkeypatch.setattr(Store, name, spy)
    with Store(db) as store:
        first = run(store, root, config, names, END_MS)
        read = max(ends)
        alter_after_holdout(store, "gmo_fx")
        second = run(store, root, config, names, END_MS)
        assert store.holdout_boundary("USD_JPY", 60) is None
        assert [trial["kind"] for trial in store.trials()] == [first["kind"]] * 2
    connection = sqlite3.connect(db)
    try:
        assert connection.execute("SELECT COUNT(*) FROM holdout_uses").fetchone() == (0,)
    finally:
        connection.close()
    assert first["status"] == "ok", first["reason"]
    assert read <= HOLDOUT_MS
    assert saved_without_time(second) == saved_without_time(first)
    assert first["periods"]["end_ms"] <= HOLDOUT_MS


# {
#   "責務": {"goal": "記録した成績から、組み合わせの目的の値の組を作る"},
#   "処理": ["勝ちの日の割合(基準で頭打ち)、最悪の日が上限以内か、平均、負けた日の平均にする"],
#   "引数": {"item": "方式の成績", "config": "設定"},
#   "戻り値": {"key": "大きいほど良い値の組"}
# }
def goal(item, config):
    limit = -config.portfolio.budget_yen * config.portfolio.daily_loss_share
    return (
        min(item["win_day_ratio"], config.adopt_win_day_ratio),
        item["worst"] >= limit,
        item["mean"],
        item["mean_loss_day"] or 0.0,
    )


# 境目の違う版がある場合は、一番早い境目より前の合図と価格だけを使う
def test_compare_exits_uses_the_earliest_holdout(store, root, monkeypatch):
    ts = times(1, 6)
    write_version(root, "early", ts[ts < HOLDOUT_MS])
    later = HOLDOUT_MS + DAY_MS
    write_version(root, "late", ts[ts < later], holdout_start=later, horizon_min=240)
    ends = []
    original = Store.iter_bars

    # {
    #   "責務": {"spy": "読み出しの終わりの時刻を記録して、本物の読み出しを呼ぶ"},
    #   "処理": ["最後の引数の終わりの時刻を足す"],
    #   "引数": {"self": "保存先", "args": "読み出しの引数"},
    #   "戻り値": {"rows": "読み出しの結果"}
    # }
    def spy(self, *args):
        ends.append(args[-1])
        return original(self, *args)

    monkeypatch.setattr(Store, "iter_bars", spy)
    result = compare_exits(store, root, small_config(), ["early", "late"])
    assert ends and max(ends) <= HOLDOUT_MS
    assert result["periods"]["end_ms"] <= HOLDOUT_MS


def test_compare_exits_lists_every_method(store, root):
    names = exit_versions(root)
    config = small_config()
    result = compare_exits(store, root, config, names)
    assert [row["version"] for row in result["compared"]] == names
    for row in result["compared"]:
        variants = row["variants"]
        # 持ち切り1、利益確定2、追いかける4、予想し直し1
        assert [item["exit_rule"] for item in variants] == (
            ["hold"] + ["take_profit"] * 2 + ["trail"] * 4 + ["repredict"]
        )
        assert {item["entry"] for item in variants} == {"market"}
        for item in variants:
            assert {"trades", "mean", "win_day_ratio", "total", "worst"} <= item.keys()
        keys = [goal(item, config) for item in variants]
        assert row["chosen"] == variants[keys.index(max(keys))]
        assert row["confirm"]["exit_rule"] == row["chosen"]["exit_rule"]
        assert row["confirm"]["days"] > 0
    assert result["tried_conditions"] == 16
    assert result["carry_verified"] is False
    assert any(item["trades"] for row in result["compared"] for item in row["variants"])


# 選ぶ期間の方式は、確かめる期間の価格を変えても同じで、確かめる期間は選んだ方式を1回だけ模擬する
def test_compare_exits_judges_the_choice_once(store, root, monkeypatch):
    names = exit_versions(root)
    made = []
    original = compare.simulate_account

    # {
    #   "責務": {"spy": "模擬の期間と条件を記録して、本物の模擬を呼ぶ"},
    #   "処理": ["開始の時刻、版、条件を残す"],
    #   "引数": {"args": "元の引数", "kwargs": "元の名前付きの引数"},
    #   "戻り値": {"result": "元の結果"}
    # }
    def spy(chosen, prices, start_ms, end_ms, *args, **kwargs):
        made.append((start_ms, end_ms, chosen[0].candidate.version, chosen[0].options))
        return original(chosen, prices, start_ms, end_ms, *args, **kwargs)

    monkeypatch.setattr(compare, "simulate_account", spy)
    result = compare_exits(store, root, small_config(), names)
    split = result["periods"]["split_ms"]
    confirmed = [item for item in made if item[0] == split]
    assert [item[2] for item in confirmed] == names
    assert all(item[1] <= split for item in made if item[0] != split)


# {
#   "責務": {"opposite_case": "1日後の買いと15分の売買が重なる、2つの版と価格を作る"},
#   "処理": [
#     "毎日9時に1日後の買い、10時に15分の売り、1日目だけ12時に15分の買いを置く",
#     "10時の売りの後に値下がりして、11時に戻る値動きにする"
#   ],
#   "引数": {"store": "保存先", "root": "模型の保存先"},
#   "戻り値": {"names": "版の名前"}
# }
def opposite_case(store, root):
    days = 3
    short = {at(day, 10): -1 for day in range(days)} | {at(0, 12): 1}
    moves = {}
    for day in range(days):
        moves |= {at(day, 10, 5): -1.0, at(day, 11): 1.0}
    store_quotes(store, moving_series(days, moves=moves, spread=0.002), "gmo_fx", "USD_JPY")
    day_trades = {at(day, 9): 1 for day in range(days)}
    save_version(root, "long", signal_arrays(days, day_trades), horizon=11440)
    save_version(root, "short", signal_arrays(days, short), horizon=15)
    return ["long", "short"]


def test_compare_positions_opposite_share(tmp_path, root, monkeypatch):
    shares = {"long": 0.005, "short": 0.02}

    # {
    #   "責務": {"fixed": "版ごとに決めた取引額の割合の、成行の条件を返す"},
    #   "処理": ["版の名前で割合を選ぶ"],
    #   "引数": {"candidate": "版", "args": "使わない引数", "kwargs": "使わない引数"},
    #   "戻り値": {"options": "条件"}
    # }
    def fixed(candidate, *args, **kwargs):
        return Options("market", 0.0, (), shares[candidate.version])

    monkeypatch.setattr(compare, "choose_options", fixed)
    config = make_config(lot_sizes={})
    with Store(tmp_path / "db.sqlite3") as store:
        names = opposite_case(store, root)
        result = compare_positions(store, root, config, names)
    symbol, horizon = result["modes"]["symbol"], result["modes"]["horizon"]
    assert symbol["opposite_share"] == 0.0
    # 選ぶ期間の5件のうち、1日後の買いを持つ間の15分の売り2件
    assert horizon["trades"] == 5
    assert horizon["opposite_share"] == pytest.approx(2 / 5)
    assert symbol["trades"] == 2
    assert result["chosen_mode"] == "horizon"
    assert result["confirm"]["position_mode"] == "horizon"
    assert result["confirm"]["opposite_share"] == pytest.approx(1 / 2)
    assert [row["version"] for row in result["compared"]] == names
    # 版の条件の全部(1日後32と他16)と、2つの数え方
    assert result["tried_conditions"] == 32 + 16 + 2


def test_compare_positions_keeps_symbol_on_a_tie(store, root):
    ts = times(1, 4)
    write_version(root, "none", ts, np.zeros(len(ts), dtype=np.int8))
    result = compare_positions(store, root, small_config(), ["none"])
    assert result["chosen_mode"] == "symbol"
    assert result["modes"]["horizon"]["opposite_share"] is None


@pytest.mark.parametrize("function", [compare_exits, compare_positions])
@pytest.mark.parametrize("names", [[], ["missing"]])
def test_compare_methods_reject_bad_versions(store, root, function, names):
    with pytest.raises((ValueError, FileNotFoundError)):
        function(store, root, small_config(), names)


def test_compare_methods_failure_is_recorded(store, root):
    record = run_compare_exits(store, root, small_config(), ["missing"], END_MS)
    assert record["status"] == "failed"
    (saved,) = store.trials()
    assert (saved["kind"], saved["versions"]) == ("compare_exits", ["missing"])


@pytest.mark.parametrize(
    ("command", "kind", "words"),
    [
        ("compare-exits", "compare_exits", ("選んだ方式", "確かめる期間")),
        ("compare-positions", "compare_positions", ("反対の向き", "position_mode")),
    ],
)
def test_compare_method_cli_records_one_trial(tmp_path, fx_db, capsys, command, kind, words):
    db = tmp_path / "data" / "fx.sqlite3"
    db.parent.mkdir()
    db.write_bytes(fx_db.read_bytes())
    names = exit_versions(db.parent / "models")
    arguments = [command, "--versions", ",".join(names)]

    assert main([*options(tmp_path, db), *arguments], now_ms=END_MS) == 0

    with Store(db) as store:
        (record,) = store.trials()
    assert (record["kind"], record["status"], record["versions"]) == (kind, "ok", names)
    assert record["tried_conditions"] > 0
    output = capsys.readouterr().out
    for word in words:
        assert word in output
    assert main([*options(tmp_path, db), command, "--versions", "missing"], now_ms=END_MS) == 1
    assert "比べられません" in capsys.readouterr().err


def test_compare_method_sections(store, root):
    names = exit_versions(root)
    run_compare_exits(store, root, small_config(), names, END_MS)
    run_compare_positions(store, root, small_config(), names, END_MS)

    html = render_report(store.trials())

    exits = html.split("<h2>早めの換金の比較</h2>")[1].split("<h2>建玉の数え方の比較</h2>")[0]
    for text in (
        "早めの換金の選ぶ期間",
        "早めの換金の確かめる期間",
        "決めた時間まで持つ",
        "利益を追いかける",
        "予想し直して決済",
        "1日後",
        "持ち越しの費用は未確認",
    ):
        assert text in exits
    positions = html.split("<h2>建玉の数え方の比較</h2>")[1].split("<h2>最終確認の結果</h2>")[0]
    for text in ("1銘柄に1つ", "時間幅ごと", "反対の向きの割合", "持ち越しの費用は未確認"):
        assert text in positions


def test_compare_method_sections_without_records():
    html = render_report([])
    assert "早めの換金の選ぶ期間: 記録がありません" in html
    assert "建玉の数え方の選ぶ期間: 記録がありません" in html


# {
#   "責務": {
#     "test_compare_allows_horizons_added_after_training":
#       "後から足した時間幅の違いは比べられることを確認する"
#   },
#   "処理": ["時間幅の一覧と他の時間幅の間隔が違う組を比べる"],
#   "引数": {"store": "価格の保存先", "root": "模型の保存先"},
#   "戻り値": []
# }
def test_compare_allows_horizons_added_after_training(store, root):
    ts = times(1, 3)
    old = condition(horizons=[15, 60], step_minutes={"15": 5, "60": 15})
    new = condition(horizons=[15, 60, 11440], step_minutes={"15": 1, "60": 15, "11440": 60})
    write_version(root, "before", ts, config=old)
    write_version(root, "after", ts, config=new)
    assert compare_versions(store, root, small_config(), ["before"], ["after"])["tried_pairs"] == 1


# 合算の設定は学習に使わないので、片方の版にだけあっても、値が違っても比べられる
@pytest.mark.parametrize(
    ("before", "after"),
    [
        (None, {"half_life_days": 20.0}),
        ({"half_life_days": 20.0}, None),
        ({"half_life_days": 10.0}, {"half_life_days": 20.0}),
    ],
)
def test_compare_ignores_orchestration_settings(store, root, before, after):
    ts = times(1, 3)
    for name, values in (("before", before), ("after", after)):
        changes = {} if values is None else {"orchestration": values}
        write_version(root, name, ts, config=condition(**changes))
    assert compare_versions(store, root, small_config(), ["before"], ["after"])["tried_pairs"] == 1


# {
#   "責務": {
#     "test_compare_rejects_another_step_of_the_compared_horizon":
#       "比べる時間幅の間隔の違いは誤りになることを確認する"
#   },
#   "処理": ["間隔の違う組を比べる"],
#   "引数": {"store": "価格の保存先", "root": "模型の保存先"},
#   "戻り値": []
# }
def test_compare_rejects_another_step_of_the_compared_horizon(store, root):
    ts = times(1, 3)
    write_version(root, "before", ts, config=condition(step_minutes={"60": 15}))
    write_version(root, "after", ts, config=condition(step_minutes={"60": 30, "15": 5}))
    with pytest.raises(ValueError, match="config.step_minutes"):
        compare_versions(store, root, small_config(), ["before"], ["after"])


# {
#   "責務": {
#     "test_compare_positions_chooses_options_before_the_split":
#       "条件を決める処理が確かめる期間を使わないことを確認する"
#   },
#   "処理": ["条件を決める呼び出しの合図と価格の終わりを調べる"],
#   "引数": {"store": "価格の保存先", "root": "模型の保存先", "monkeypatch": "差し替え"},
#   "戻り値": []
# }
def test_compare_positions_chooses_options_before_the_split(store, root, monkeypatch):
    names = exit_versions(root)
    calls = []
    original = compare.choose_options

    # {
    #   "責務": {"spy": "条件を決める時の合図と価格の終わりを記録して、本物を呼ぶ"},
    #   "処理": ["選んだ行の最後の時刻と、価格の足の最後の終わりを残す"],
    #   "引数": {
    #     "candidate": "版", "series": "入力の1分足", "mask": "選ぶ期間の行",
    #     "config": "設定", "kwargs": "元の名前付きの引数"
    #   },
    #   "戻り値": {"options": "元の結果"}
    # }
    def spy(candidate, series, mask, config, **kwargs):
        ends = [int(item.ts_ms[-1]) + MINUTE_MS for item in (series, *kwargs["prices"].values())]
        calls.append((int(candidate.signals["ts_ms"][mask].max()), max(ends)))
        return original(candidate, series, mask, config, **kwargs)

    monkeypatch.setattr(compare, "choose_options", spy)
    result = compare_positions(store, root, small_config(), names)
    split = result["periods"]["split_ms"]
    assert len(calls) == len(names)
    for last_signal, price_end in calls:
        assert last_signal < split
        assert price_end <= split


# 合算の比較の価格の日数と、版の最終確認の境目
ORCH_DAYS = 12
ORCH_HOLDOUT = T0 + 10 * DAY_MS
ORCH_STEP_MS = 15 * MINUTE_MS
ORCH_SYMBOLS = ("USD_JPY", "EUR_JPY")
# 合算の12の条件の名前。二段目なしを先にする
COMBINED_NAMES = tuple(
    f"{method}_{tail}"
    for method in METHODS
    for tail in ("nometa", "meta0.5", "meta0.55", "meta0.6")
)
# 確かめる期間で比べる基準の条件
JUDGED_BASELINES = (*BASELINES, "equal_nometa")


# {
#   "責務": {"orchestration_config": "短い合成の価格で合算の比較が動く、軽い設定を作る"},
#   "処理": [
#     "決済の方式の候補を減らし、確かめる期間の必要な日数と最小数量をなくす",
#     "合算に必要な件数と日数を小さくする"
#   ],
#   "引数": {"changes": "合算の設定で置き換える値"},
#   "戻り値": {"config": "予測の設定"}
# }
def orchestration_config(**changes):
    base = make_config(
        lot_sizes={},
        confirm_min_days=1,
        take_profit_atr=(0.0,),
        trail_start_atr=(1.0,),
        trail_gap_atr=(0.5,),
    )
    # 追加の予想役は、指定した試験だけで使う
    values = {
        "extra_experts": (),
        "refit_days": 1,
        "vol_days": 1,
        "history_days": 2,
        "meta_min_rows": 20,
        "learned_min_rows": 50,
        "min_expert_rows": 5,
        "min_effective_rows": 2,
    } | changes
    return replace(base, orchestration=replace(base.orchestration, **values))


# {
#   "責務": {"walk": "数分ごとに乱数で動く、合算の比較の1分足を作る"},
#   "処理": ["5分ごとの段差を種から作り、累計した足にする"],
#   "引数": {"seed": "乱数の種", "after_ms": "この時刻以後の段差を大きくする。Noneは同じ"},
#   "戻り値": {"series": "1分足"}
# }
def walk(seed, after_ms=None):
    rng = np.random.default_rng(seed)
    moves = {}
    for minute in range(0, ORCH_DAYS * 1440, 5):
        ts_ms = T0 + minute * MINUTE_MS
        step = float(rng.normal(0.0, 0.05))
        if after_ms is not None and ts_ms >= after_ms:
            step = step * 7 + 0.01
        moves[ts_ms] = step
    return moving_series(ORCH_DAYS, price=150.0, moves=moves, spread=0.002)


# {
#   "責務": {"store_from": "指定の時刻以後の足だけを、気配の足として保存し直す"},
#   "処理": ["時刻以後の部分を取り出して保存する"],
#   "引数": {"store": "保存先", "series": "1分足", "from_ms": "この時刻以後", "symbol": "銘柄"},
#   "戻り値": [],
#   "副作用": {"データベース": "足を置き換える"}
# }
def store_from(store, series, from_ms, symbol):
    keep = series.ts_ms >= from_ms
    columns = type(series).__dataclass_fields__
    later = type(series)(*(getattr(series, name)[keep] for name in columns))
    store_quotes(store, later, "gmo_fx", symbol)


# {
#   "責務": {"orchestration_signals": "指定の日の範囲の、15分ごとの乱数の合図を作る"},
#   "処理": ["期待値を種から作り、費用を超える行を期待値の向きにする"],
#   "引数": {"seed": "乱数の種", "first_day": "最初の日", "stop_day": "終わりの日(含まない)"},
#   "戻り値": {"arrays": "load_signalsと同じ項目の配列"}
# }
def orchestration_signals(seed, first_day=3, stop_day=10):
    ts = np.arange(T0 + first_day * DAY_MS, T0 + stop_day * DAY_MS, ORCH_STEP_MS).astype(np.int64)
    ev = np.random.default_rng(seed).normal(0.0, 0.05, len(ts))
    direction = np.where(np.abs(ev) > 0.01, np.sign(ev), 0).astype(np.int8)
    return {
        "ts_ms": ts,
        "direction": direction,
        "ev": ev,
        "cost": np.full(len(ts), 0.01),
        "stop_width": np.full(len(ts), 0.5),
        "atr": np.full(len(ts), 0.25),
        "hour": ((ts // 3_600_000 + 9) % 24).astype(np.int8),
        "vote": direction.copy(),
    }


# {
#   "責務": {"orchestration_version": "合算の比較に使う版のフォルダを作る"},
#   "処理": ["情報を書き、合図を保存する。あれば前の版を消して作り直す"],
#   "引数": {
#     "root": "模型の保存先", "name": "版の名前", "arrays": "合図", "symbol": "銘柄",
#     "venue": "入力の取得元", "holdout": "最終確認の境目", "step_min": "予測の間隔",
#     "spread_tables": "版の仮定のスプレッドの表"
#   },
#   "戻り値": {"name": "版の名前"},
#   "副作用": {"ファイル": "版のフォルダを作る"}
# }
def orchestration_version(
    root,
    name,
    arrays,
    symbol="USD_JPY",
    venue="gmo_fx",
    holdout=ORCH_HOLDOUT,
    step_min=15,
    spread_tables=None,
):
    directory = root / name
    if directory.exists():
        shutil.rmtree(directory)
    directory.mkdir(parents=True)
    inputs = {"source": venue, "symbol": symbol, "others": {}}
    meta = {
        "symbol": symbol,
        "horizon_min": 60,
        "step_min": step_min,
        "source": venue,
        "method": "logistic",
        "decision": "change",
        "holdout_start": holdout,
        "input": inputs | {"spread_tables": spread_tables or {}},
        "others": [],
        "signals": True,
    }
    (directory / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    registry.save_signals(root, name, arrays)
    return name


# {
#   "責務": {"orchestration_template": "2銘柄の価格を持つ保存先を、1回だけ作る"},
#   "処理": ["銘柄ごとの足を保存する"],
#   "引数": {"tmp_path_factory": "一時フォルダの作成"},
#   "戻り値": {"path": "保存先のファイル。テストは書き換えない"}
# }
@pytest.fixture(scope="module")
def orchestration_template(tmp_path_factory):
    path = tmp_path_factory.mktemp("orchestration") / "prices.sqlite3"
    with Store(path) as opened:
        for seed, symbol in enumerate(ORCH_SYMBOLS, 31):
            store_quotes(opened, walk(seed), "gmo_fx", symbol)
    return path


# {
#   "責務": {"orch": "合算の比較の保存先の写しを開き、2銘柄に2つずつの版を作る"},
#   "処理": ["保存先を写し、版を作って、開いた保存先と版の名前を渡す"],
#   "引数": {
#     "orchestration_template": "共有の保存先", "tmp_path": "一時フォルダ", "root": "模型の保存先"
#   },
#   "戻り値": {"case": "store、db、root、1銘柄の版one、2銘柄の版both"}
# }
@pytest.fixture
def orch(orchestration_template, tmp_path, root):
    db = tmp_path / "orch.sqlite3"
    shutil.copy(orchestration_template, db)
    names = []
    for number, symbol in enumerate(ORCH_SYMBOLS):
        for offset, method in enumerate(("lg", "bo")):
            arrays = orchestration_signals(10 * number + offset)
            names.append(orchestration_version(root, f"{method}_{symbol}", arrays, symbol))
    with Store(db) as opened:
        yield SimpleNamespace(store=opened, db=db, root=root, one=names[:2], both=names)


# {
#   "責務": {"orchestrate_run": "合算の比較を実行して、記録を返す"},
#   "処理": ["固定の現在の時刻で実行する"],
#   "引数": {
#     "case": "orch", "names": "版の名前", "config": "設定。Noneは軽い設定",
#     "allow": "追加の予想役の準備の不足を、値なしにして続ける印"
#   },
#   "戻り値": {"record": "記録した試行"}
# }
def orchestrate_run(case, names, config=None, allow=False):
    config = config or orchestration_config()
    return run_compare_orchestration(
        case.store, case.root, config, names, END_MS, allow_missing_extras=allow
    )


# {
#   "責務": {"condition_of": "口座の模擬に渡した版から、条件の名前を返す"},
#   "処理": ["段階の口座、版なし、規則、合算、手法1つの版の順に見分ける"],
#   "引数": {"chosen": "版と条件", "tiered": "段階の口座の指定"},
#   "戻り値": {"name": "条件の名前"}
# }
def condition_of(chosen, tiered):
    if tiered:
        return "tiered"
    if not chosen:
        return "none"
    version = chosen[0].candidate.version
    if version.startswith(("rule:", "orch:")):
        return version.split(":")[1]
    return "single_model"


# {
#   "責務": {"spy_accounts": "口座の模擬の呼び出しを記録して、成績を置き換えられるようにする"},
#   "処理": ["呼び出しの期間、版、指定を残し、指定の関数で結果を変える"],
#   "引数": {"monkeypatch": "差し替え", "change": "呼び出しと結果を受け取り、結果を変える関数"},
#   "戻り値": {"calls": "呼び出しの一覧"}
# }
def spy_accounts(monkeypatch, change=None):
    calls = []
    original = compare.simulate_account

    # {
    #   "責務": {"spy": "本物の模擬を呼び、呼び出しを記録する"},
    #   "処理": ["模擬して、呼び出しの内容を残し、結果を変える"],
    #   "引数": {"args": "元の引数", "kwargs": "元の名前付きの引数"},
    #   "戻り値": {"result": "模擬の結果"}
    # }
    def spy(chosen, prices, start_ms, end_ms, config, **kwargs):
        result = original(chosen, prices, start_ms, end_ms, config, **kwargs)
        call = SimpleNamespace(
            name=condition_of(chosen, kwargs.get("tiered", False)),
            chosen=list(chosen),
            start_ms=start_ms,
            end_ms=end_ms,
        )
        calls.append(call)
        if change is not None:
            change(call, result)
        return result

    monkeypatch.setattr(compare, "simulate_account", spy)
    return calls


# {
#   "責務": {"test_orchestration_records_one_trial": "合算の比較が試行を1件記録することを確認する"},
#   "処理": ["条件の並び、期間、同じ日の数、選び方を調べる"],
#   "引数": {"orch": "テストの入力"},
#   "戻り値": []
# }
def test_orchestration_records_one_trial(orch):
    record = orchestrate_run(orch, orch.one)
    assert record["status"] == "ok", record["reason"]
    (saved,) = orch.store.trials()
    assert saved["kind"] == "compare_orchestration" and saved["versions"] == orch.one
    assert saved["elapsed_seconds"] > 0
    names = [row["name"] for row in record["conditions"]]
    assert names == [*BASELINES, *COMBINED_NAMES, "tiered"]
    periods = record["periods"]
    assert periods["start_ms"] < periods["split_ms"] < periods["end_ms"] <= ORCH_HOLDOUT
    # 全部の条件を、同じ市場が開いた日で比べる
    assert len({row["select"]["days"] for row in record["conditions"]}) == 1
    judged = [row for row in record["conditions"] if row["confirm"] is not None]
    assert len({row["confirm"]["days"] for row in judged}) == 1
    assert any(row["select"]["trades"] for row in record["conditions"])
    # 選ぶのは、合算の条件の中で目的の順が一番の条件。同じなら先の条件
    combined = [row for row in record["conditions"] if row["name"] in COMBINED_NAMES]
    keys = [goal(row["select"], orchestration_config()) for row in combined]
    assert record["selected"] == combined[keys.index(max(keys))]["name"]
    # 日が64未満なので、偶然の確率は判定できず、採用しない
    assert record["overfit"]["determinable"] is False
    assert record["adopted"] is False
    assert json.loads(json.dumps(record)) == record


# {
#   "責務": {"test_confirm_used_once": "確かめる期間の模擬が条件ごとに1回であることを確認する"},
#   "処理": ["口座の模擬の呼び出しを調べる"],
#   "引数": {"orch": "テストの入力", "monkeypatch": "テストの入力"},
#   "戻り値": []
# }
def test_confirm_used_once(orch, monkeypatch):
    calls = spy_accounts(monkeypatch)
    record = orchestrate_run(orch, orch.one)
    assert record["status"] == "ok", record["reason"]
    split = record["periods"]["split_ms"]
    confirmed = [call.name for call in calls if call.start_ms == split]
    expected = set(JUDGED_BASELINES) | {record["selected"], "tiered"}
    assert sorted(confirmed) == sorted(expected)
    # 選ぶ期間の模擬は、境目より後の合図を使わない
    assert all(call.end_ms == split for call in calls if call.start_ms != split)
    judged = {row["name"] for row in record["conditions"] if row["confirm"] is not None}
    assert judged == expected
    # 段階の表と条件は、両方の期間で同じ
    select_call, confirm_call = [call for call in calls if call.name == "tiered"]
    assert [item.tiers for item in select_call.chosen] == [i.tiers for i in confirm_call.chosen]
    assert all(item.tiers is not None for item in confirm_call.chosen)
    (selected,) = [c for c in calls if c.name == record["selected"] and c.start_ms == split]
    assert [item.options for item in confirm_call.chosen] == [i.options for i in selected.chosen]


# {
#   "責務": {"test_all_variants_counted": "試した条件の全部を数えることを確認する"},
#   "処理": ["条件を決める呼び出しの数と記録の数を比べる"],
#   "引数": {"orch": "テストの入力", "monkeypatch": "テストの入力"},
#   "戻り値": []
# }
def test_all_variants_counted(orch, monkeypatch):
    variants, names = [], []
    original = compare.choose_options

    # {
    #   "責務": {"spy": "条件を決める版の名前と、試す条件の数を記録して、本物を呼ぶ"},
    #   "処理": ["数を足して呼ぶ"],
    #   "引数": {"candidate": "版", "series": "足", "mask": "行", "used": "設定"},
    #   "戻り値": {"options": "元の結果"}
    # }
    def spy(candidate, series, mask, used, **kwargs):
        variants.append(len(_variants(candidate, used)))
        names.append(candidate.version)
        return original(candidate, series, mask, used, **kwargs)

    monkeypatch.setattr(compare, "choose_options", spy)
    record = orchestrate_run(orch, orch.both)
    assert record["status"] == "ok", record["reason"]
    # 基準4、手法1つの版4、合算12、段階1
    assert record["condition_count"] == 4 + 4 + 12 + 1
    assert len(variants) == 2 * (3 + 2 + 12)
    assert record["option_trials"] == sum(variants) > 0
    assert record["tried_conditions"] == 4 + 4 + 12 + 1 + sum(variants)
    # 版の名前は、取引先、銘柄、時間幅、間隔、方式、閾値で一意
    assert len(set(names)) == len(names)
    for symbol in ORCH_SYMBOLS:
        for name in COMBINED_NAMES:
            assert f"orch:{name}:gmo_fx:{symbol}_60m_step15m" in names
    # 偶然の確率の条件は、版ごとの試しも含む全部
    assert record["overfit"]["all"]["conditions"] == 4 + 4 + 1 + 12 + 1
    assert record["overfit"]["selectable"]["conditions"] == len(COMBINED_NAMES)
    assert sorted(row["version"] for row in record["version_trials"]) == sorted(orch.both)
    assert [group["venue_symbol"] for group in record["groups"]] == ["EUR_JPY", "USD_JPY"]
    for group in record["groups"]:
        rows = [r for r in record["version_trials"] if r["venue_symbol"] == group["venue_symbol"]]
        keys = [goal(row["select"], orchestration_config()) for row in rows]
        assert group["single_version"] == rows[keys.index(max(keys))]["version"]


# {
#   "責務": {
#     "test_orchestration_ignores_holdout": "最終確認の期間の合図と価格を使わないことを確認する"
#   },
#   "処理": ["境目以後の値を変えて、同じ結果になることを調べる"],
#   "引数": {"orch": "テストの入力", "monkeypatch": "テストの入力"},
#   "戻り値": []
# }
def test_orchestration_ignores_holdout(orch, monkeypatch):
    # 境目の違う版の、早い境目以後の合図と価格は使わない
    later = ORCH_HOLDOUT + DAY_MS
    orchestration_version(orch.root, "late", orchestration_signals(7, 3, 11), holdout=later)
    names = [orch.one[0], "late"]
    ends = []
    for name in ("iter_bars", "iter_quotes"):
        original = getattr(Store, name)

        # {
        #   "責務": {"spy": "読み出しの終わりの時刻を記録して、本物の読み出しを呼ぶ"},
        #   "処理": ["最後の引数の終わりの時刻を足す"],
        #   "引数": {"self": "保存先", "args": "読み出しの引数", "original": "本物の読み出し"},
        #   "戻り値": {"rows": "読み出しの結果"}
        # }
        def spy(self, *args, original=original):
            ends.append(args[-1])
            return original(self, *args)

        monkeypatch.setattr(Store, name, spy)
    first = orchestrate_run(orch, names)
    read = max(ends)
    changed = orchestration_signals(7, 3, 11)
    after = changed["ts_ms"] >= ORCH_HOLDOUT
    assert after.any()
    changed["ev"] = np.where(after, -3 * changed["ev"], changed["ev"])
    changed["direction"] = np.where(after, -changed["direction"], changed["direction"])
    orchestration_version(orch.root, "late", changed, holdout=later)
    store_from(orch.store, walk(31, after_ms=ORCH_HOLDOUT), ORCH_HOLDOUT, "USD_JPY")
    second = orchestrate_run(orch, names)
    assert first["status"] == "ok", first["reason"]
    assert read <= ORCH_HOLDOUT
    assert saved_without_time(second) == saved_without_time(first)
    assert orch.store.holdout_boundary("USD_JPY", 60) is None
    connection = sqlite3.connect(orch.db)
    try:
        assert connection.execute("SELECT COUNT(*) FROM holdout_uses").fetchone() == (0,)
    finally:
        connection.close()


# {
#   "責務": {
#     "test_orchestration_selection_ignores_confirm_prices": "選択の確認"
#   },
#   "処理": ["境目より後の価格を変えて、選ぶ期間の結果を比べる"],
#   "引数": {"orch": "テストの入力"},
#   "戻り値": []
# }
def test_orchestration_selection_ignores_confirm_prices(orch):
    first = orchestrate_run(orch, orch.one)
    assert first["status"] == "ok", first["reason"]
    split = first["periods"]["split_ms"]
    store_from(orch.store, walk(31, after_ms=split), split, "USD_JPY")
    second = orchestrate_run(orch, orch.one)
    for key in ("selected", "tiers", "overfit", "groups", "version_trials", "chosen"):
        assert second[key] == first[key], key
    assert [row["select"] for row in second["conditions"]] == [
        row["select"] for row in first["conditions"]
    ]
    assert [row["confirm"] for row in second["conditions"]] != [
        row["confirm"] for row in first["conditions"]
    ]


# {
#   "責務": {
#     "test_orchestration_meta_uses_ungated_and_cut_prices": "二段目の入力の確認"
#   },
#   "処理": ["呼び出しの引数を調べる"],
#   "引数": {"orch": "テストの入力", "monkeypatch": "テストの入力"},
#   "戻り値": []
# }
def test_orchestration_meta_uses_ungated_and_cut_prices(orch, monkeypatch):
    outcomes, inputs = [], []
    original_outcomes, original_features = compare.meta.meta_outcomes, compare.meta.meta_features

    # {
    #   "責務": {"spy_outcomes": "結果を作る候補を記録して、本物を呼ぶ"},
    #   "処理": ["候補を残す"],
    #   "引数": {"candidate": "候補", "series": "足", "config": "設定"},
    #   "戻り値": {"outcomes": "元の結果"}
    # }
    def spy_outcomes(candidate, series, config, **kwargs):
        outcomes.append(candidate)
        return original_outcomes(candidate, series, config, **kwargs)

    # {
    #   "責務": {"spy_features": "入力を作る引数を記録して、本物を呼ぶ"},
    #   "処理": ["引数を残す"],
    #   "引数": {"combined": "合算", "panel": "表", "features": "特徴"},
    #   "戻り値": {"x": "元の結果"}
    # }
    def spy_features(combined, panel, features):
        inputs.append((panel, features))
        return original_features(combined, panel, features)

    monkeypatch.setattr(compare.meta, "meta_outcomes", spy_outcomes)
    monkeypatch.setattr(compare.meta, "meta_features", spy_features)
    config = orchestration_config()
    record = orchestrate_run(orch, orch.one, config)
    assert record["status"] == "ok", record["reason"]
    assert [c.version.split(":")[1] for c in outcomes] == [f"{m}_nometa" for m in METHODS]
    for candidate, (panel, features), method in zip(outcomes, inputs, METHODS, strict=True):
        direction = combine(panel, method, config.orchestration)["direction"]
        np.testing.assert_array_equal(candidate.signals["direction"], direction)
        assert features.ts_ms.max() <= ORCH_HOLDOUT


# {
#   "責務": {
#     "test_orchestration_passes_history_days": "価格の読み込みに前の日数を渡すことを確認する"
#   },
#   "処理": ["読み込みの引数を調べる"],
#   "引数": {"orch": "テストの入力", "monkeypatch": "テストの入力"},
#   "戻り値": []
# }
def test_orchestration_passes_history_days(orch, monkeypatch):
    found = []
    original = compare.load_prices

    # {
    #   "責務": {"spy": "読み込みの指定を記録して、本物を呼ぶ"},
    #   "処理": ["名前付きの引数を残す"],
    #   "引数": {"args": "元の引数", "kwargs": "元の名前付きの引数"},
    #   "戻り値": {"prices": "元の結果"}
    # }
    def spy(*args, **kwargs):
        found.append(kwargs)
        return original(*args, **kwargs)

    monkeypatch.setattr(compare, "load_prices", spy)
    record = orchestrate_run(orch, orch.one, orchestration_config(history_days=3))
    assert record["status"] == "ok", record["reason"]
    assert found and all(kwargs["history_days"] == 3 for kwargs in found)


# {
#   "責務": {
#     "test_orchestration_drops_other_step_versions": "間隔の違う版を理由を残して外すことを確認する"
#   },
#   "処理": ["間隔の違う版を足して比べる"],
#   "引数": {"orch": "テストの入力"},
#   "戻り値": []
# }
def test_orchestration_drops_other_step_versions(orch):
    orchestration_version(orch.root, "odd", orchestration_signals(8), step_min=5)
    record = orchestrate_run(orch, ["odd", *orch.one])
    assert record["status"] == "ok", record["reason"]
    (dropped,) = record["dropped"]
    assert dropped["version"] == "odd" and "予測の間隔" in dropped["reason"]
    (group,) = record["groups"]
    assert group["versions"] == orch.one and group["step_min"] == 15


# {
#   "責務": {
#     "test_orchestration_drops_symbol_needing_the_version_spread_table": "版の表の不使用"
#   },
#   "処理": ["選ぶ期間の気配がない銘柄を足して比べる"],
#   "引数": {"orch": "テストの入力"},
#   "戻り値": []
# }
def test_orchestration_drops_symbol_needing_the_version_spread_table(orch):
    series = walk(40)
    orch.store.upsert_bars(
        [
            Bar("bitflyer", "BTC_JPY", ts, "trade", *[Decimal(f"{mid:.5f}")] * 4, "broker")
            for ts, mid in zip(series.ts_ms.tolist(), series.close.tolist(), strict=True)
        ]
    )
    # 選ぶ期間より後の気配だけがある。版の表は、確かめる期間の気配を含み得る
    later = T0 + 9 * DAY_MS
    orch.store.insert_quotes(
        [
            Quote("bitflyer", "BTC_JPY", later + hour * 3_600_000, Decimal(1), Decimal(2))
            for hour in range(24)
        ]
    )
    table = {str(hour): 0.02 for hour in range(24)}
    orchestration_version(
        orch.root,
        "btc",
        orchestration_signals(9),
        "BTC_JPY",
        "bitflyer",
        spread_tables={"BTC_JPY": table},
    )
    record = orchestrate_run(orch, [*orch.one, "btc"])
    assert record["status"] == "ok", record["reason"]
    (dropped,) = record["dropped"]
    assert dropped["version"] == "btc" and "版の表は使いません" in dropped["reason"]
    assert record["spread_fallbacks"] == ["bitflyer:BTC_JPY"]
    assert record["spread_table_includes_confirm"] is False
    assert [group["venue_symbol"] for group in record["groups"]] == ["USD_JPY"]
    # 全部の版が使えなければ失敗にする
    alone = orchestrate_run(orch, ["btc"])
    assert alone["status"] == "failed" and alone["adopted"] is False
    assert [row["version"] for row in alone["dropped"]] == ["btc"]


# {
#   "責務": {
#     "test_orchestration_cell_limit_fails": "予想役の表の上限超えで試行が失敗することを確認する"
#   },
#   "処理": ["上限を小さくして実行する"],
#   "引数": {"orch": "テストの入力"},
#   "戻り値": []
# }
def test_orchestration_cell_limit_fails(orch):
    record = orchestrate_run(orch, orch.one, orchestration_config(max_cells=10))
    assert record["status"] == "failed" and "max_cells" in record["reason"]
    assert record["adopted"] is False


# {
#   "責務": {"test_orchestration_time_limit": "時間の上限を超えた試行が失敗することを確認する"},
#   "処理": ["時計を進めて、記録と呼び出しを調べる"],
#   "引数": {"orch": "テストの入力", "monkeypatch": "テストの入力", "late": "テストの入力"},
#   "戻り値": []
# }
@pytest.mark.parametrize("late", ["start", "end"])
def test_orchestration_time_limit(orch, monkeypatch, late):
    now = [0.0]
    monkeypatch.setattr(compare, "time", SimpleNamespace(monotonic=lambda: now[0]))
    original = compare.choose_options
    options_made = []

    # {
    #   "責務": {"slow": "条件を決める処理を、上限より長くかかったことにする"},
    #   "処理": ["最初から遅い場合は、時計を300分進めて、本物を呼ぶ"],
    #   "引数": {"args": "元の引数", "kwargs": "元の名前付きの引数"},
    #   "戻り値": {"options": "元の結果"}
    # }
    def slow(*args, **kwargs):
        options_made.append(args[0].version)
        if late == "start":
            now[0] += 300 * 60
        return original(*args, **kwargs)

    # {
    #   "責務": {"finish": "最後の確かめる期間の模擬の後で、上限を超えたことにする"},
    #   "処理": ["確かめる期間の段階の口座の後に、時計を進める"],
    #   "引数": {"call": "呼び出し", "result": "結果"},
    #   "戻り値": []
    # }
    def finish(call, result):
        if late == "end" and call.name == "tiered" and call.start_ms > T0 + 4 * DAY_MS:
            now[0] += 300 * 60

    monkeypatch.setattr(compare, "choose_options", slow)
    calls = spy_accounts(monkeypatch, finish)
    record = orchestrate_run(orch, orch.one)
    assert record["status"] == "failed" and "time_limit_minutes" in record["reason"]
    assert record["adopted"] is False
    assert all(row["confirm"] is None for row in record.get("conditions", []))
    if late == "start":
        # 超えた後は、次の条件を始めない
        assert not calls and len(options_made) == 1
        assert record["option_trials"] > 0
    else:
        assert calls[-1].name == "tiered"


# {
#   "責務": {"judged_run": "合算の条件の1つを選ばせ、成績を置き換えて、合算の比較を実行する"},
#   "処理": [
#     "選ぶ期間は指定の条件の目的の順を一番にする",
#     "確かめる期間の1日の平均を指定の値にする。指定がなければ、選ぶ条件と段階は100、他は0",
#     "全体の基準は満たすことにして、偶然の確率を指定の値にする",
#     "日ごとの表の指定があれば、偶然の確率は置き換えず、表を指定の関数で作る"
#   ],
#   "引数": {
#     "case": "orch", "monkeypatch": "差し替え", "means": "条件ごとの確かめる期間の平均",
#     "overfit": "偶然の確率の結果", "choose": "選ばせる条件", "failing": "基準を満たさない条件",
#     "config": "設定", "pbo": "偶然の確率の関数の置き換え。Noneは指定の値を返す",
#     "matrix": "日ごとの表を作る関数。指定があれば、本物の偶然の確率を使う"
#   },
#   "戻り値": {"record": "記録した試行"}
# }
def judged_run(
    case,
    monkeypatch,
    means=None,
    overfit=None,
    choose="performance_nometa",
    failing=(),
    config=None,
    pbo=None,
    matrix=None,
    guard_ok=True,
):
    values = {choose: 100.0, "tiered": 100.0} | (means or {})
    # 選ぶ期間の開始より後に始まる模擬は、確かめる期間
    first_start = []

    # {
    #   "責務": {"change": "模擬の結果の成績を置き換える"},
    #   "処理": ["選ぶ期間は選ばせる条件を一番にし、確かめる期間は指定の平均にする"],
    #   "引数": {"call": "呼び出し", "result": "結果"},
    #   "戻り値": []
    # }
    def change(call, result):
        first_start.append(call.start_ms)
        if call.start_ms > first_start[0]:
            result.daily |= {"mean": values.get(call.name, 0.0), "failing": call.name in failing}
        elif call.name == choose:
            result.daily |= {"win_day_ratio": 1.0, "worst": 0.0, "mean": 1e9}

    # {
    #   "責務": {"criteria": "指定の条件の他は、全体の基準を満たすことにする"},
    #   "処理": ["置き換えた成績の印を見る"],
    #   "引数": {"daily": "日ごとの成績", "used": "設定"},
    #   "戻り値": {"criteria": "採用の印"}
    # }
    def criteria(daily, used):
        return {"adopted": not daily.get("failing", False)}

    found = {"probability": 0.0, "determinable": True} if overfit is None else overfit
    with monkeypatch.context() as patch:
        calls = spy_accounts(patch, change)
        patch.setattr(compare, "confirm_criteria", criteria)
        # 合成の日ごとの値は偏るので、関門の基準は指定の結果に置き換える
        patch.setattr(
            compare,
            "assess_guard",
            lambda daily, trials, settings: {
                "trial_count": trials,
                "criteria": {"interval_low_corrected": guard_ok, "beats_random": False},
            },
        )
        if matrix is not None:
            patch.setattr(compare, "_daily_matrix", matrix)
        else:
            patch.setattr(compare, "pbo", pbo or (lambda *args, **kwargs: dict(found)))
        record = orchestrate_run(case, case.one, config)
    assert record["status"] == "ok", record["reason"]
    assert record["selected"] == choose
    assert any(call.start_ms == record["periods"]["split_ms"] for call in calls)
    return record


# {
#   "責務": {"test_baselines_required": "基準を全部上回らないと採用しないことを確認する"},
#   "処理": ["基準ごとに確かめる期間の平均を置き換えて判定する"],
#   "引数": {"orch": "テストの入力", "monkeypatch": "テストの入力"},
#   "戻り値": []
# }
def test_baselines_required(orch, monkeypatch):
    assert judged_run(orch, monkeypatch)["adopted"] is True
    for name in JUDGED_BASELINES:
        record = judged_run(orch, monkeypatch, means={name: 200.0})
        assert record["adopted"] is False, name
        assert record["criteria"]["beats"][name] is False
    # 同じ平均は上回っていない
    record = judged_run(orch, monkeypatch, means={"rule_rsi": 100.0})
    assert record["adopted"] is False and record["criteria"]["beats"]["rule_rsi"] is False
    # 段階の口座の平均も、全部の基準を上回る
    assert judged_run(orch, monkeypatch, means={"tiered": -1.0})["adopted"] is False
    # 均等の二段目なしを選んだ場合は、均等の基準を上回れないので採用しない
    record = judged_run(orch, monkeypatch, choose="equal_nometa")
    assert record["adopted"] is False and record["criteria"]["beats"]["equal_nometa"] is False


# {
#   "責務": {"test_adoption_needs_the_guard": "補正した関門を満たさないと採用しないことを確認する"},
#   "処理": ["関門を通す場合は採用し、通さない場合は他の基準を満たしても採用しない"],
#   "引数": {"orch": "テストの入力", "monkeypatch": "テストの入力"},
#   "戻り値": []
# }
def test_adoption_needs_the_guard(orch, monkeypatch):
    assert judged_run(orch, monkeypatch)["criteria"]["guard_ok"] is True
    record = judged_run(orch, monkeypatch, guard_ok=False)
    assert record["adopted"] is False and record["criteria"]["guard_ok"] is False
    assert record["guard"]["trial_count"] >= 1


# {
#   "責務": {
#     "test_orchestration_needs_both_accounts": "1倍と段階の両方の口座の基準が必要なことを確認する"
#   },
#   "処理": ["片方の口座の基準を不合格にする"],
#   "引数": {"orch": "テストの入力", "monkeypatch": "テストの入力", "name": "テストの入力"},
#   "戻り値": []
# }
@pytest.mark.parametrize("name", ["performance_nometa", "tiered"])
def test_orchestration_needs_both_accounts(orch, monkeypatch, name):
    record = judged_run(orch, monkeypatch, failing=(name,))
    assert record["adopted"] is False
    key = "tiered" if name == "tiered" else "judge"
    assert record["criteria"][key]["adopted"] is False


# {
#   "責務": {
#     "test_orchestration_needs_confirm_days": "日数の下限の確認"
#   },
#   "処理": ["必要な日数を増やして判定する"],
#   "引数": {"orch": "テストの入力", "monkeypatch": "テストの入力"},
#   "戻り値": []
# }
def test_orchestration_needs_confirm_days(orch, monkeypatch):
    config = orchestration_config()
    config = replace(config, portfolio=replace(config.portfolio, confirm_min_days=60))
    record = judged_run(orch, monkeypatch, config=config)
    assert record["adopted"] is False
    for key in ("judge", "tiered"):
        assert record["criteria"][key]["enough_days"] is False
        assert record["criteria"][key]["adopted"] is False


# {
#   "責務": {
#     "test_high_pbo_blocks_adoption": "偶然の確率が高いか判定できないと採用しないことを確認する"
#   },
#   "処理": ["確率を置き換えて判定する"],
#   "引数": {
#     "orch": "テストの入力",
#     "monkeypatch": "テストの入力",
#     "probability": "テストの入力",
#     "determinable": "テストの入力",
#     "adopted": "テストの入力"
#   },
#   "戻り値": []
# }
@pytest.mark.parametrize(
    ("probability", "determinable", "adopted"),
    [(0.49, True, True), (0.5, True, False), (0.9, True, False), (None, False, False)],
)
def test_high_pbo_blocks_adoption(orch, monkeypatch, probability, determinable, adopted):
    overfit = {"probability": probability, "determinable": determinable}
    record = judged_run(orch, monkeypatch, overfit=overfit)
    assert record["adopted"] is adopted
    assert record["criteria"]["overfit_ok"] is adopted


# {
#   "責務": {
#     "test_orchestration_cli_and_report": "コマンドの表示と、レポートの合算の比較の節を確認する"
#   },
#   "処理": ["コマンドを実行して、記録からレポートを作る"],
#   "引数": {"tmp_path": "テストの入力", "orch": "テストの入力", "capsys": "テストの入力"},
#   "戻り値": []
# }
def test_orchestration_cli_and_report(tmp_path, orch, capsys):
    # 模型の保存先は、保存先と同じフォルダのmodels
    db = orch.root.parent / "fx.sqlite3"
    db.write_bytes(orch.db.read_bytes())
    arguments = [
        "compare-orchestration",
        "--versions",
        ",".join(orch.one),
        "--allow-missing-extras",
    ]
    # 建玉のファイルは一時フォルダのないファイルにして、値なしの理由を表示させる
    predict = tmp_path / "predict.toml"
    missing = json.dumps((tmp_path / "none" / "cot.csv").as_posix())
    predict.write_text(
        REAL_CONFIG.read_text(encoding="utf-8")
        .replace('"data/external/cot.csv"', missing)
        # 追加の予想役は既定で無効なので、このテストでは有効にする
        .replace("extra_experts = []", 'extra_experts = ["analog", "rating", "cot"]'),
        encoding="utf-8",
    )
    command = [*options(tmp_path, db)[:-1], str(predict), *arguments]
    # 準備の不足を許す印がなければ、重い処理の前に失敗する
    assert main(command[:-1], now_ms=END_MS) == 1
    assert "--allow-missing-extras" in capsys.readouterr().err
    assert main(command, now_ms=END_MS) == 0
    output = capsys.readouterr().out
    for word in ("試した条件", "偶然の確率", "判定できません", "選んだ条件", "採用: しない"):
        assert word in output, word
    assert "追加の予想役" in output and "建玉のファイルがありません" in output
    with Store(db) as store:
        failed, record = store.trials()
    assert failed["status"] == "failed" and failed["confirm_started"] is False
    assert (record["kind"], record["status"]) == ("compare_orchestration", "ok")
    assert record["allow_missing_extras"] is True
    # 実際の設定の作り直しは7日ごとなので、選ぶ期間にテクニカル総合の期待値がなく、
    # どの組にも追加の列がない。指標までの組だけにした理由を残す
    assert record["expert_sets"] == ["base"] and record["expert_sets_reason"]
    html = render_report([record])
    section = html.split("<h2>合算の比較</h2>")[1].split("<h2>最終確認の結果</h2>")[0]
    for text in (
        "合算の比較の判定",
        "合算の比較の選ぶ期間",
        "合算の比較の確かめる期間",
        "合算の比較の基準との差",
        "勝った日と負けた日の平均の比",
        "段階の倍率",
        "偶然の確率",
        "判定できません",
        "何もしない",
        "移動平均の交差",
        "手法1つの版",
        "試した条件の数",
        "倍率の段階",
        "合算の比較の追加の予想役",
        "選んだ予想役の組",
        "建玉のファイルがありません",
    ):
        assert text in section, text
    assert "<td>合算の比較</td>" in html
    missing = [*options(tmp_path, db), "compare-orchestration", "--versions", "no"]
    assert main(missing, now_ms=END_MS) == 1
    assert "比べられません" in capsys.readouterr().err


# {
#   "責務": {"test_orchestration_report_overfit_text": "偶然の確率の判定の言葉を確認する"},
#   "処理": ["確率を持つ記録からレポートを作る"],
#   "引数": {"probability": "テストの入力", "determinable": "テストの入力", "text": "テストの入力"},
#   "戻り値": []
# }
@pytest.mark.parametrize(
    ("probability", "determinable", "text"),
    [
        (0.5, True, "偶然の疑いが高い"),
        (0.49, True, "しきい値未満"),
        (None, False, "判定できません"),
    ],
)
def test_orchestration_report_overfit_text(probability, determinable, text):
    overfit = {"probability": probability, "determinable": determinable}
    record = {
        "kind": "compare_orchestration",
        "status": "ok",
        "id": 1,
        "orchestration": {"pbo_max": 0.5},
        "overfit": overfit | {"all": {"days": 70, "conditions": 9}},
    }
    html = render_report([record])
    section = html.split("<h2>合算の比較</h2>")[1].split("<h2>最終確認の結果</h2>")[0]
    assert text in section
    assert ("偶然の疑いが高い" in section.split("<table>")[-1]) is (text == "偶然の疑いが高い")


# {
#   "責務": {"test_orchestration_report_without_records": "試行がないレポートの表示を確認する"},
#   "処理": ["空の一覧からレポートを作る"],
#   "引数": {},
#   "戻り値": []
# }
def test_orchestration_report_without_records():
    assert "合算の比較の選ぶ期間: 記録がありません" in render_report([])


# {
#   "責務": {"test_pbo_gate_uses_the_larger_probability": "大きい方の確率で判定することを確認する"},
#   "処理": ["全部の条件と合算の条件で違う確率を返して判定する"],
#   "引数": {
#     "orch": "テストの入力", "monkeypatch": "テストの入力", "everything": "全部の条件の確率",
#     "combos": "合算の12件の確率", "probability": "期待する判定の確率", "adopted": "期待する採用"
#   },
#   "戻り値": []
# }
@pytest.mark.parametrize(
    ("everything", "combos", "probability", "adopted"),
    [
        (0.1, 0.9, 0.9, False),
        (0.9, 0.1, 0.9, False),
        (0.1, 0.2, 0.2, True),
        (0.1, None, None, False),
        (None, 0.1, None, False),
    ],
)
def test_pbo_gate_uses_the_larger_probability(
    orch, monkeypatch, everything, combos, probability, adopted
):
    # {
    #   "責務": {"fake": "表の列の数で、合算の12件か全部かを見分けて確率を返す"},
    #   "処理": ["指定の確率を結果にする。Noneは判定できない"],
    #   "引数": {"daily": "日ごとの表", "blocks": "区切りの数", "kwargs": "他の指定"},
    #   "戻り値": {"result": "確率と判定の印"}
    # }
    def fake(daily, blocks, **kwargs):
        value = combos if daily.shape[1] == len(COMBINED_NAMES) else everything
        return {"probability": value, "determinable": value is not None}

    record = judged_run(orch, monkeypatch, pbo=fake)
    overfit = record["overfit"]
    assert overfit["all"]["probability"] == everything
    assert overfit["selectable"]["probability"] == combos
    assert overfit["probability"] == probability
    assert overfit["determinable"] is (probability is not None)
    assert record["criteria"]["overfit_ok"] is adopted
    assert record["adopted"] is adopted


# {
#   "責務": {"test_weak_columns_do_not_dilute_the_pbo_gate": "弱い条件で薄まらないことを確認する"},
#   "処理": [
#     "合算の12件の列を、前半の一番が後半の最下位になる値か、常に同じ順の値にする",
#     "他の列と、足した多くの列を、いつも大きく負ける値にして、本物の偶然の確率で判定する"
#   ],
#   "引数": {
#     "orch": "テストの入力", "monkeypatch": "テストの入力", "persistent": "順が変わらないか"
#   },
#   "戻り値": []
# }
@pytest.mark.parametrize("persistent", [False, True])
def test_weak_columns_do_not_dilute_the_pbo_gate(orch, monkeypatch, persistent):
    config = orchestration_config(pbo_blocks=8, pbo_min_days=8)
    # 基準の5つの列の後が、合算の12件の列
    first = len(BASELINES)

    # {
    #   "責務": {"diluted": "合算の12件の他に、弱い列を多く持つ日ごとの表を作る"},
    #   "処理": [
    #     "全部の列を大きい負けにして、40列を足す",
    #     "合算の列は、合計が0の乱数か、列ごとに差を付けた乱数にする"
    #   ],
    #   "引数": {"daily": "条件ごとの日ごとの損益"},
    #   "戻り値": {"matrix": "64日の表"}
    # }
    def diluted(daily):
        matrix = np.full((64, len(daily) + 40), -100.0)
        noise = np.random.default_rng(5).normal(0.0, 1.0, (64, len(COMBINED_NAMES)))
        if persistent:
            noise += 10.0 * np.arange(len(COMBINED_NAMES))
        else:
            noise -= noise.mean(axis=0)
        matrix[:, first : first + len(COMBINED_NAMES)] = noise
        return matrix

    record = judged_run(orch, monkeypatch, config=config, matrix=diluted)
    overfit = record["overfit"]
    assert overfit["all"]["determinable"] and overfit["selectable"]["determinable"]
    assert overfit["all"]["probability"] < config.orchestration.pbo_max
    if persistent:
        assert overfit["selectable"]["probability"] == 0.0
    else:
        assert overfit["selectable"]["probability"] > config.orchestration.pbo_max
    assert overfit["probability"] == max(
        overfit["all"]["probability"], overfit["selectable"]["probability"]
    )
    assert record["criteria"]["overfit_ok"] is persistent
    assert record["adopted"] is persistent


# {
#   "責務": {"test_orchestration_determinable_pbo": "偶然の確率の入力の確認"},
#   "処理": [
#     "必要な日の数を小さくして、本物の偶然の確率の呼び出しと、口座の模擬の結果を記録する",
#     "日×条件の表が、選ぶ期間の模擬の日ごとの損益と同じ並びであることを調べる",
#     "区切りの数、日の下限、目的の指定と、記録した結果を調べる"
#   ],
#   "引数": {"orch": "テストの入力", "monkeypatch": "テストの入力"},
#   "戻り値": []
# }
def test_orchestration_determinable_pbo(orch, monkeypatch):
    config = orchestration_config(pbo_blocks=4, pbo_min_days=4)
    seen = []
    original = compare.pbo

    # {
    #   "責務": {"spy": "本物の偶然の確率を呼び、引数と結果を記録する"},
    #   "処理": ["表の写し、引数、結果を残す"],
    #   "引数": {"daily": "日ごとの表", "blocks": "区切りの数", "kwargs": "他の指定"},
    #   "戻り値": {"result": "元の結果"}
    # }
    def spy(daily, blocks, **kwargs):
        result = original(daily, blocks, **kwargs)
        seen.append((np.array(daily), blocks, kwargs, result))
        return result

    # {
    #   "責務": {"keep": "模擬の時点の日ごとの損益を、呼び出しに残す"},
    #   "処理": ["日と損益の組を写す"],
    #   "引数": {"call": "呼び出し", "result": "結果"},
    #   "戻り値": []
    # }
    def keep(call, result):
        call.daily = {day: value for day, value in result.daily["daily"]}

    monkeypatch.setattr(compare, "pbo", spy)
    calls = spy_accounts(monkeypatch, keep)
    record = orchestrate_run(orch, orch.both, config)
    assert record["status"] == "ok", record["reason"]
    periods = record["periods"]
    split = periods["split_ms"]
    selection = [call for call in calls if call.start_ms != split]
    assert all(call.end_ms == split for call in selection)
    # 版を1つだけ使う口座が先に呼ばれる。表では条件の後に並ぶ
    singles, named = selection[: len(orch.both)], selection[len(orch.both) :]
    assert [call.name for call in singles] == ["single_model"] * len(orch.both)
    assert [call.name for call in named] == [*BASELINES, *COMBINED_NAMES, "tiered"]
    columns = [call.daily for call in (*named, *singles)]
    days = sorted(set().union(*columns))
    expected = np.array([[column.get(day, 0.0) for column in columns] for day in days])
    assert days[0] >= trading_day(periods["start_ms"])
    assert days[-1] <= trading_day(split - 1)
    # 確かめる期間の日は、表に入らない
    confirm = set().union(*(call.daily for call in calls if call.start_ms == split))
    assert max(confirm) > days[-1]
    assert len(days) >= 4 and np.any(expected != 0.0)
    goal_limit = config.portfolio.budget_yen * config.portfolio.daily_loss_share
    arguments = {"min_days": 4, "goal": (config.adopt_win_day_ratio, goal_limit)}
    everything, combos = seen
    first = len(BASELINES)
    np.testing.assert_array_equal(everything[0], expected)
    np.testing.assert_array_equal(combos[0], expected[:, first : first + len(COMBINED_NAMES)])
    for call in (everything, combos):
        assert call[1] == 4 and call[2] == arguments
    overfit = record["overfit"]
    assert overfit["determinable"] is True
    assert overfit["all"] == everything[3] and overfit["selectable"] == combos[3]
    assert overfit["all"]["days"] == len(days)
    assert overfit["all"]["conditions"] == len(columns)
    assert overfit["probability"] == max(everything[3]["probability"], combos[3]["probability"])


# {
#   "責務": {"test_orchestration_marks_confirm_started": "確かめる期間の使用の印を確認する"},
#   "処理": [
#     "成功、確かめる期間の前の失敗、確かめる期間の最初の模擬の失敗の記録を調べる"
#   ],
#   "引数": {"orch": "テストの入力", "monkeypatch": "テストの入力"},
#   "戻り値": []
# }
def test_orchestration_marks_confirm_started(orch, monkeypatch):
    done = orchestrate_run(orch, orch.one)
    assert done["status"] == "ok" and done["confirm_started"] is True
    early = orchestrate_run(orch, orch.one, orchestration_config(max_cells=10))
    assert early["status"] == "failed" and early["confirm_started"] is False
    split = done["periods"]["split_ms"]
    original = compare.simulate_account

    # {
    #   "責務": {"broken": "確かめる期間の模擬だけを失敗にする"},
    #   "処理": ["開始が境目なら例外にする"],
    #   "引数": {
    #     "chosen": "版と条件", "prices": "価格", "start_ms": "開始", "args": "他の引数",
    #     "kwargs": "他の名前付きの引数"
    #   },
    #   "戻り値": {"result": "模擬の結果"}
    # }
    def broken(chosen, prices, start_ms, *args, **kwargs):
        if start_ms == split:
            raise RuntimeError("confirm failed")
        return original(chosen, prices, start_ms, *args, **kwargs)

    monkeypatch.setattr(compare, "simulate_account", broken)
    late = orchestrate_run(orch, orch.one)
    assert late["status"] == "failed" and late["confirm_started"] is True
    assert [row.get("confirm_started") for row in orch.store.trials()] == [True, False, True]


# {
#   "責務": {"flag_training": "版の学習の試行を、仮定のスプレッドの表の印を付けて保存する"},
#   "処理": ["学習の試行を1件保存する"],
#   "引数": {
#     "store": "保存先", "flag": "最終確認の期間の気配を含み得るかの印", "values": "版の指定"
#   },
#   "戻り値": [],
#   "副作用": {"データベース": "試行を1件保存する"}
# }
def flag_training(store, flag, **values):
    record = {"kind": "train", "status": "ok", "spread_table_includes_holdout": flag}
    store.save_trial(record | values)


# {
#   "責務": {
#     "test_orchestration_drops_versions_trained_with_holdout_spreads": "表の印の版の除外"
#   },
#   "処理": ["成功と失敗の学習の試行に印を付けて、外す版と理由と境目を調べる"],
#   "引数": {"orch": "テストの入力"},
#   "戻り値": []
# }
def test_orchestration_drops_versions_trained_with_holdout_spreads(orch):
    early = ORCH_HOLDOUT - DAY_MS
    orchestration_version(orch.root, "early", orchestration_signals(7, 3, 9), holdout=early)
    orchestration_version(orch.root, "partly", orchestration_signals(8))
    usd, eur = orch.one[0], orch.both[2]
    flag_training(orch.store, False, version=usd)
    flag_training(orch.store, None, version=eur)
    flag_training(orch.store, True, version="early")
    # 版を保存した後に失敗した学習は、版の一覧だけを持つ
    flag_training(orch.store, True, status="failed", versions=["partly"])
    record = orchestrate_run(orch, [usd, "early", "partly", eur])
    assert record["status"] == "ok", record["reason"]
    assert [row["version"] for row in record["dropped"]] == ["early", "partly"]
    assert all("spread_table_includes_holdout" in row["reason"] for row in record["dropped"])
    used = sorted(name for group in record["groups"] for name in group["versions"])
    assert used == sorted([usd, eur])
    # 外した版があっても、最終確認の境目は指定の全部の版の一番早い値
    assert record["periods"]["end_ms"] <= early
    alone = orchestrate_run(orch, ["early"])
    assert alone["status"] == "failed" and alone["adopted"] is False
    assert [row["version"] for row in alone["dropped"]] == ["early"]
    assert "使える版がありません" in alone["reason"]


# 費用の作り直しの確認に使う、選ぶ期間の暗号資産の気配の差
SPLIT_QUOTE_SPREAD = 0.04


# {
#   "責務": {"crypto_quotes": "指定の時刻から1時間ごとの、同じ差の気配を保存する"},
#   "処理": ["時刻を1時間ずつ進めて、気配を作って保存する"],
#   "引数": {"store": "保存先", "from_ms": "最初の時刻", "hours": "時の数", "spread": "気配の差"},
#   "戻り値": [],
#   "副作用": {"データベース": "bitflyerのBTC_JPYの気配を足す"}
# }
def crypto_quotes(store, from_ms, hours, spread):
    bid, ask = Decimal(150), Decimal(150) + Decimal(str(spread))
    store.insert_quotes(
        [
            Quote("bitflyer", "BTC_JPY", from_ms + hour * 3_600_000, bid, ask)
            for hour in range(hours)
        ]
    )


# {
#   "責務": {"crypto_version": "約定の足と最初の4日の気配を持つ、暗号資産の版を作る"},
#   "処理": [
#     "約定の足と、全部の時がそろう気配を保存する",
#     "保存した費用0.01で向きを決めた合図の版を作る"
#   ],
#   "引数": {"case": "orch"},
#   "戻り値": ["版の名前", "1分足", "保存した合図"],
#   "副作用": {"データベース": "足と気配を足す", "ファイル": "版のフォルダを作る"}
# }
def crypto_version(case):
    series = walk(40)
    case.store.upsert_bars(
        [
            Bar("bitflyer", "BTC_JPY", ts, "trade", *[Decimal(f"{mid:.5f}")] * 4, "broker")
            for ts, mid in zip(series.ts_ms.tolist(), series.close.tolist(), strict=True)
        ]
    )
    crypto_quotes(case.store, T0, 96, SPLIT_QUOTE_SPREAD)
    arrays = orchestration_signals(9)
    # 費用が高い取引先でも、費用を超える行と超えない行の両方ができる大きさにする
    ev = arrays["ev"] * 20
    direction = np.where(np.abs(ev) > 0.01, np.sign(ev), 0).astype(np.int8)
    arrays |= {"ev": ev, "direction": direction, "vote": direction.copy()}
    name = orchestration_version(case.root, "btc", arrays, "BTC_JPY", "bitflyer")
    return name, series, arrays


# {
#   "責務": {"crypto_costs": "合図の足の終値と選ぶ期間の気配の差から、期待する費用を求める"},
#   "処理": ["予測の時刻の1分前に始まる足の終値を取り出して、費用の式に入れる"],
#   "引数": {"series": "1分足", "ts_ms": "予測の時刻", "config": "予測の設定"},
#   "戻り値": {"cost": "行ごとの往復の費用"}
# }
def crypto_costs(series, ts_ms, config):
    close = series.close[(ts_ms - MINUTE_MS - T0) // MINUTE_MS]
    costs = Costs(config.fee_rates["bitflyer"], config.slippage_spreads)
    return entry_cost(close, np.full(len(ts_ms), SPLIT_QUOTE_SPREAD), costs)


# {
#   "責務": {"split_data": "時間の上限なしで、1つの版の合算の比較の版と価格を読む"},
#   "処理": ["_orchestration_dataを、何もしない時間の確認で呼ぶ"],
#   "引数": {"case": "orch", "config": "予測の設定", "name": "版の名前"},
#   "戻り値": ["版", "(開始, 境目, 終了)の時刻", "価格の対応表"]
# }
def split_data(case, config, name):
    return compare._orchestration_data(
        case.store, case.root, config, [name], {}, check=lambda step: None
    )


# {
#   "責務": {
#     "test_split_cost_ignores_confirm_quotes": "確かめる期間の気配が費用に入らないことを確認する"
#   },
#   "処理": [
#     "版と価格を読み、選ぶ期間の表の費用であることを調べる",
#     "境目以後に差の大きい気配を足して読み直し、全部の行の費用と向きを比べる"
#   ],
#   "引数": {"orch": "テストの入力"},
#   "戻り値": []
# }
def test_split_cost_ignores_confirm_quotes(orch):
    name, series, arrays = crypto_version(orch)
    config = orchestration_config()
    (first,), (_, split, _), _ = split_data(orch, config, name)
    expected = crypto_costs(series, arrays["ts_ms"], config)
    np.testing.assert_allclose(first.signals["cost"], expected)
    assert (first.signals["ts_ms"] >= split).any()
    crypto_quotes(orch.store, split, (ORCH_HOLDOUT - split) // 3_600_000, 5.0)
    # 足した気配は、境目より後まで読む表を変える大きさ
    before = venue_spread_table(orch.store, "bitflyer", "BTC_JPY", split)
    assert venue_spread_table(orch.store, "bitflyer", "BTC_JPY", ORCH_HOLDOUT) != before
    (second,), periods, _ = split_data(orch, config, name)
    assert periods[1] == split
    for key in ("cost", "direction"):
        np.testing.assert_array_equal(second.signals[key], first.signals[key])


# {
#   "責務": {
#     "test_split_cost_applies_venue_floor_before_split":
#       "買値と売値の足がある取引先で、選ぶ期間の足の下限が費用に効くことを確認する"
#   },
#   "処理": [
#     "時の中で足の差が変わる足を保存し、合図の足の差が下限より小さい行と大きい行を作る",
#     "版と価格を読み、下限の表を当てた費用と向きを調べる",
#     "境目以後の合図の足でない足を差の大きい足にして読み直し、全部の行の費用と向きを比べる"
#   ],
#   "引数": {"orch": "テストの入力"},
#   "戻り値": []
# }
def test_split_cost_applies_venue_floor_before_split(orch):
    base = walk(31)
    minute = base.ts_ms // MINUTE_MS % 60
    # 毎時の最初の10分の差0.05が時の90%の値になる。44分の合図の足は下限より大きい
    spread = np.where(minute < 10, 0.05, np.where(minute == 44, 0.08, 0.002))
    store_quotes(orch.store, replace(base, spread=spread), "gmo_fx", "USD_JPY")
    arrays = orchestration_signals(11)
    arrays["ev"] = arrays["ev"] * 3
    name = orchestration_version(orch.root, "floored", arrays)
    config = orchestration_config()
    (first,), (_, split, _), _ = split_data(orch, config, name)
    table = venue_spread_table(orch.store, "gmo_fx", "USD_JPY", split)
    assert table == pytest.approx(dict.fromkeys(range(24), 0.05))
    bars = (arrays["ts_ms"] - MINUTE_MS - T0) // MINUTE_MS
    used = np.where(minute[bars] == 44, 0.08, 0.05)
    assert set(used.tolist()) == {0.05, 0.08}
    costs = Costs(config.fee_rates["gmo_fx"], config.slippage_spreads)
    expected = entry_cost(base.close[bars], used, costs)
    # 保存する価格は小数5桁なので、丸めの分を許す
    np.testing.assert_allclose(first.signals["cost"], expected, rtol=1e-3)
    entered = first.signals["direction"] != 0
    np.testing.assert_array_equal(entered, np.abs(arrays["ev"]) > first.signals["cost"])
    assert entered.any() and not entered.all()
    # 合図の足を変えるとその行の費用は正しく変わるので、他の足だけを変える
    later = (base.ts_ms >= split) & (base.ts_ms // MINUTE_MS % 15 != 14)
    wide = Series(*(getattr(base, column)[later] for column in Series.__dataclass_fields__))
    wide = replace(wide, spread=np.full(len(wide.ts_ms), 5.0))
    store_quotes(orch.store, wide, "gmo_fx", "USD_JPY")
    # 足した足は、境目より後まで読む表を変える大きさ
    assert venue_spread_table(orch.store, "gmo_fx", "USD_JPY", split) == table
    assert venue_spread_table(orch.store, "gmo_fx", "USD_JPY", ORCH_HOLDOUT) != table
    (second,), periods, _ = split_data(orch, config, name)
    assert periods[1] == split
    for key in ("cost", "direction"):
        np.testing.assert_array_equal(second.signals[key], first.signals[key])


# {
#   "責務": {
#     "test_orchestration_time_limit_covers_split_cost":
#       "費用の作り直しの間に時間の上限を超えた試行が失敗することを確認する"
#   },
#   "処理": [
#     "下限の表か最初の版の作り直しで時計を300分進めて、比較を実行する",
#     "試行の失敗の理由と、その後の作り直しと模擬がないことを調べる"
#   ],
#   "引数": {"orch": "テストの入力", "monkeypatch": "テストの入力", "slow": "時間がかかる処理"},
#   "戻り値": []
# }
@pytest.mark.parametrize("slow", ["venue_spread_table", "with_split_cost"])
def test_orchestration_time_limit_covers_split_cost(orch, monkeypatch, slow):
    now = [0.0]
    monkeypatch.setattr(compare, "time", SimpleNamespace(monotonic=lambda: now[0]))
    made = {"venue_spread_table": 0, "with_split_cost": 0}
    for name in made:
        original = getattr(compare, name)

        # {
        #   "責務": {"spy": "呼び出しを数え、指定の処理は上限より長くかかったことにする"},
        #   "処理": ["数を足し、指定の処理なら時計を300分進めて、本物を呼ぶ"],
        #   "引数": {"args": "元の引数", "name": "処理の名前", "original": "本物の処理"},
        #   "戻り値": {"result": "元の結果"}
        # }
        def spy(*args, name=name, original=original):
            made[name] += 1
            if name == slow:
                now[0] += 300 * 60
            return original(*args)

        monkeypatch.setattr(compare, name, spy)
    calls = spy_accounts(monkeypatch)
    record = orchestrate_run(orch, orch.both)
    assert record["status"] == "failed" and "time_limit_minutes" in record["reason"]
    assert "費用の作り直し" in record["reason"]
    assert record["adopted"] is False and record["confirm_started"] is False
    # 超えた後は、次の下限の表も版の作り直しも始めない
    assert made == {"venue_spread_table": 1, "with_split_cost": int(slow == "with_split_cost")}
    assert not calls


# {
#   "責務": {"plain_candidate": "指定の合図を持つ、USD_JPYの版の候補を作る"},
#   "処理": ["取引先と学習の取得元をgmo_fxにする"],
#   "引数": {"signals": "合図", "decision": "建てる判定の方式"},
#   "戻り値": {"candidate": "候補"}
# }
def plain_candidate(signals, decision="change"):
    return Candidate(
        version="v",
        trial_id=0,
        source="gmo_fx",
        symbol="USD_JPY",
        horizon_min=60,
        step_min=15,
        method="logistic",
        decision=decision,
        venue="gmo_fx",
        venue_symbol="USD_JPY",
        signals=signals,
        holdout_ms=ORCH_HOLDOUT,
    )


# {
#   "責務": {
#     "test_split_cost_matches_saved_when_tables_equal":
#       "下限の表が学習と同じなら、保存した費用と向きと一致することを確認する"
#   },
#   "処理": [
#     "学習の合図を作る関数で、一部の時に下限が効く表の費用と向きを作る",
#     "同じ足と表で作り直して比べる"
#   ],
#   "引数": {"decision": "建てる判定の方式"},
#   "戻り値": []
# }
@pytest.mark.parametrize("decision", DECISIONS)
def test_split_cost_matches_saved_when_tables_equal(decision):
    config = orchestration_config()
    series = walk(40)
    # 偶数の時だけ下限が効き、他の時は足のスプレッドのまま
    table = {hour: 0.03 for hour in range(0, 24, 2)}
    ts_ms = np.arange(T0 + DAY_MS, T0 + 3 * DAY_MS, ORCH_STEP_MS).astype(np.int64)
    count = len(ts_ms)
    rng = np.random.default_rng(5)
    predicted = SimpleNamespace(
        prob_up=rng.uniform(0.0, 1.0, count),
        size=rng.uniform(0.0, 0.3, count),
        expected_change=rng.normal(0.0, 0.1, count),
    )
    data = SimpleNamespace(
        segment=floor_spread(series, table),
        positions=(ts_ms - MINUTE_MS - T0) // MINUTE_MS,
        predicted=predicted,
        costs=Costs(config.fee_rates["gmo_fx"], config.slippage_spreads),
        decision=decision,
        ts_ms=ts_ms,
        stop=np.full(len(series.ts_ms), 0.5),
        votes=np.zeros(count, dtype=np.int8),
    )
    saved = evaluate._market_signals(data, 2.0) | evaluate._method_signals(data)
    rebuilt = compare.with_split_cost(plain_candidate(saved, decision), series, table, config)
    assert set(np.unique(saved["direction"]).tolist()) == {-1, 0, 1}
    assert rebuilt.signals.keys() == saved.keys()
    for key in saved:
        np.testing.assert_array_equal(rebuilt.signals[key], saved[key], err_msg=key)
    assert rebuilt.signals["direction"].dtype == np.int8


# {
#   "責務": {"test_split_cost_missing_bar_no_entry": "合図の足がない行は建てないことを確認する"},
#   "処理": [
#     "1つの合図の足を抜いた足と、足の終わりより後の合図を使う",
#     "足がない行の費用が値なしで向きが0になり、元の合図が変わらないことを調べる"
#   ],
#   "引数": {},
#   "戻り値": []
# }
def test_split_cost_missing_bar_no_entry():
    full = walk(40)
    late = T0 + (ORCH_DAYS + 1) * DAY_MS
    ts_ms = np.array([T0 + DAY_MS, T0 + DAY_MS + ORCH_STEP_MS, late], dtype=np.int64)
    # 2行目の合図の足だけを抜く。前後の足は残る
    keep = full.ts_ms != ts_ms[1] - MINUTE_MS
    series = Series(*(getattr(full, name)[keep] for name in Series.__dataclass_fields__))
    saved = {
        "ts_ms": ts_ms,
        "direction": np.ones(3, dtype=np.int8),
        "ev": np.full(3, 10.0),
        "cost": np.full(3, 0.01),
    }
    rebuilt = compare.with_split_cost(plain_candidate(saved), series, {}, orchestration_config())
    assert np.isfinite(rebuilt.signals["cost"][0])
    assert np.isnan(rebuilt.signals["cost"][1:]).all()
    assert rebuilt.signals["direction"].tolist() == [1, 0, 0]
    assert saved["direction"].tolist() == [1, 1, 1]
    assert saved["cost"].tolist() == [0.01, 0.01, 0.01]


# {
#   "責務": {
#     "test_orchestration_uses_split_cost":
#       "約定の足だけの暗号資産の合算と版1つの口座が、作り直した費用を使うことを確認する"
#   },
#   "処理": [
#     "口座の模擬に渡した版の費用と向きを調べる",
#     "試行の費用の出所と向きが変わった行の数、レポートの表示を調べる"
#   ],
#   "引数": {"orch": "テストの入力", "monkeypatch": "テストの入力"},
#   "戻り値": []
# }
def test_orchestration_uses_split_cost(orch, monkeypatch):
    name, series, arrays = crypto_version(orch)
    config = orchestration_config()
    calls = spy_accounts(monkeypatch)
    record = orchestrate_run(orch, [name], config)
    assert record["status"] == "ok", record["reason"]
    expected = crypto_costs(series, arrays["ts_ms"], config)
    direction = np.where(np.abs(arrays["ev"]) > expected, np.sign(arrays["ev"]), 0)
    changed = int(np.count_nonzero(direction != arrays["direction"]))
    assert changed > 0 and np.count_nonzero(direction) > 0
    seen = set()
    for call in calls:
        for item in call.chosen:
            signals = item.candidate.signals
            np.testing.assert_allclose(signals["cost"], expected, err_msg=call.name)
            if call.name == "single_model":
                np.testing.assert_array_equal(signals["direction"], direction)
            if call.name in COMBINED_NAMES:
                entered = signals["direction"] != 0
                assert (np.abs(signals["ev"][entered]) > expected[entered]).all()
            seen.add(call.name)
    assert {"single_model", *COMBINED_NAMES} <= seen
    assert record["cost_source"] == "split"
    assert record["direction_changed_rows"] == changed
    html = render_report([record])
    section = html.split("<h2>合算の比較</h2>")[1].split("<h2>最終確認の結果</h2>")[0]
    for text in ("合図の費用", "選ぶ期間の表で作り直し", "向きが変わった行の数", f"<td>{changed}"):
        assert text in section, text


# 追加の予想役を含む予想役の組の、合算の条件の名前
EXT_NAMES = tuple(f"{name}_ext" for name in COMBINED_NAMES)


# {
#   "責務": {"cot_file": "円の週ごとの合成の建玉を、一時フォルダのCSVに保存する"},
#   "処理": ["2025年1月7日(火)から70週の行を作り、保存する"],
#   "引数": {"tmp_path": "一時フォルダ"},
#   "戻り値": {"path": "CSVの場所"}
# }
def cot_file(tmp_path):
    rng = np.random.default_rng(8)
    rows = []
    for week in range(70):
        day = date(2025, 1, 7) + timedelta(weeks=week)
        for currency in ("JPY", "EUR", "GBP", "AUD"):
            long, short = (int(value) for value in rng.integers(10_000, 90_000, 2))
            rows.append(cot.CotRow(day, currency, long, short, 200_000))
    path = tmp_path / "external" / "cot.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    cot.save_cot(path, rows, END_MS)
    return path


# {
#   "責務": {"ext_config": "追加の予想役を軽い値で使う、合算の比較の設定を作る"},
#   "処理": ["長い価格は同じ保存先のgmo_fx、建玉は一時フォルダのCSVにする"],
#   "引数": {"tmp_path": "一時フォルダ", "changes": "合算の設定で置き換える値"},
#   "戻り値": {"config": "予測の設定"}
# }
def ext_config(tmp_path, **changes):
    values = {
        "extra_experts": ("analog", "rating", "cot"),
        "analog_source": "gmo_fx",
        "cot_path": str(cot_file(tmp_path)),
        "analog_window": 8,
        "analog_neighbors": 10,
        "analog_library_step_min": 30,
        "rating_timeframe_min": {60: 15},
    }
    return orchestration_config(**(values | changes))


# {
#   "責務": {
#     "test_empty_extra_experts_keeps_results":
#       "追加の予想役が空なら、今までと同じ条件と数で、長い価格と建玉を読まないことを確認する"
#   },
#   "処理": [
#     "長い価格と建玉の読み込みを失敗にして、追加の予想役が空の比較を実行する",
#     "条件の並び、数、予想役の組の記録を調べる"
#   ],
#   "引数": {"orch": "テストの入力", "monkeypatch": "差し替え"},
#   "戻り値": []
# }
def test_empty_extra_experts_keeps_results(orch, monkeypatch):
    # {
    #   "責務": {"forbidden": "呼ばれたら失敗にする"},
    #   "処理": ["例外を出す"],
    #   "引数": {"args": "元の引数", "kwargs": "元の名前付きの引数"},
    #   "戻り値": []
    # }
    def forbidden(*args, **kwargs):
        raise AssertionError("追加の予想役が空なら読まない")

    monkeypatch.setattr(compare, "load_cot", forbidden)
    monkeypatch.setattr(compare, "load_series", forbidden)
    record = orchestrate_run(orch, orch.both, orchestration_config(extra_experts=()))
    assert record["status"] == "ok", record["reason"]
    assert [row["name"] for row in record["conditions"]] == [
        *BASELINES,
        *COMBINED_NAMES,
        "tiered",
    ]
    assert record["condition_count"] == 4 + 4 + 12 + 1
    assert record["expert_sets"] == ["base"] and record["selected_set"] == "base"
    assert all("extra" not in group for group in record["groups"])
    # 実データの設定の値でも、空なら同じ結果
    again = orchestrate_run(orch, orch.both, ext_config(orch.root.parent, extra_experts=()))
    drop = ("elapsed_seconds", "orchestration", "id")
    assert {k: v for k, v in again.items() if k not in drop} == {
        k: v for k, v in record.items() if k not in drop
    }


# {
#   "責務": {
#     "test_all_variants_counted_with_expert_sets":
#       "2つの予想役の組の条件を全部数え、偶然の確率の列に含めることを確認する"
#   },
#   "処理": ["追加の予想役を使う比較を実行して、条件の名前、数、偶然の確率の列の数を調べる"],
#   "引数": {"orch": "テストの入力", "monkeypatch": "差し替え"},
#   "戻り値": []
# }
def test_all_variants_counted_with_expert_sets(orch, monkeypatch):
    variants, names = [], []
    original = compare.choose_options

    # {
    #   "責務": {"spy": "条件を決める版の名前と、試す条件の数を記録して、本物を呼ぶ"},
    #   "処理": ["数を足して呼ぶ"],
    #   "引数": {"candidate": "版", "series": "足", "mask": "行", "used": "設定"},
    #   "戻り値": {"options": "元の結果"}
    # }
    def spy(candidate, series, mask, used, **kwargs):
        variants.append(len(_variants(candidate, used)))
        names.append(candidate.version)
        return original(candidate, series, mask, used, **kwargs)

    monkeypatch.setattr(compare, "choose_options", spy)
    record = orchestrate_run(orch, orch.both, ext_config(orch.root.parent))
    assert record["status"] == "ok", record["reason"]
    assert [row["name"] for row in record["conditions"]] == [
        *BASELINES,
        *COMBINED_NAMES,
        *EXT_NAMES,
        "tiered",
    ]
    # 基準4、手法1つの版4、合算12×2組、段階1
    assert record["condition_count"] == 4 + 4 + 24 + 1
    assert len(variants) == 2 * (3 + 2 + 24)
    assert record["option_trials"] == sum(variants) > 0
    assert record["tried_conditions"] == 4 + 4 + 24 + 1 + sum(variants)
    assert len(set(names)) == len(names)
    for symbol in ORCH_SYMBOLS:
        for name in EXT_NAMES:
            assert f"orch:{name}:gmo_fx:{symbol}_60m_step15m" in names
    assert record["overfit"]["all"]["conditions"] == 4 + 4 + 1 + 24 + 1
    assert record["overfit"]["selectable"]["conditions"] == 24
    assert record["expert_sets"] == ["base", "ext"]
    assert record["selected_set"] == ("ext" if record["selected"].endswith("_ext") else "base")
    for group in record["groups"]:
        extra = group["extra"]
        assert extra["experts"] == ["analog", "rating", "cot"]
        assert extra["unavailable"] == {}
        assert set(extra["rows"]) == set(extra["value_share"]) == {"analog", "rating", "cot"}
        assert extra["rows"]["analog"] > 0
        assert all(0 < share <= 1 for share in extra["value_share"].values())


# {
#   "責務": {
#     "test_expert_sets_are_selected_on_the_select_period":
#       "確かめる期間の価格を変えても、選ぶ予想役の組と条件が同じことを確認する"
#   },
#   "処理": ["境目より後の価格を変えて、選ぶ期間の結果を比べる"],
#   "引数": {"orch": "テストの入力"},
#   "戻り値": []
# }
def test_expert_sets_are_selected_on_the_select_period(orch):
    config = ext_config(orch.root.parent)
    first = orchestrate_run(orch, orch.one, config)
    assert first["status"] == "ok", first["reason"]
    split = first["periods"]["split_ms"]
    store_from(orch.store, walk(31, after_ms=split), split, "USD_JPY")
    second = orchestrate_run(orch, orch.one, config)
    for key in ("selected", "selected_set", "tiers", "overfit", "version_trials", "chosen"):
        assert second[key] == first[key], key
    assert [row["select"] for row in second["conditions"]] == [
        row["select"] for row in first["conditions"]
    ]
    assert [row["confirm"] for row in second["conditions"]] != [
        row["confirm"] for row in first["conditions"]
    ]


# {
#   "責務": {
#     "test_equal_baseline_follows_selected_set":
#       "均等の基準は、選んだ組の予想役を使うことを確認する"
#   },
#   "処理": [
#     "追加を含む組の条件が選ぶ期間で一番になるように成績を変える",
#     "確かめる期間の基準が、追加を含む組の均等の二段目なしであることを調べる"
#   ],
#   "引数": {"orch": "テストの入力", "monkeypatch": "差し替え"},
#   "戻り値": []
# }
def test_equal_baseline_follows_selected_set(orch, monkeypatch):
    original = compare.objective

    # {
    #   "責務": {"favored": "追加を含む組の学習で重み付けする条件を、一番にする"},
    #   "処理": ["日ごとの成績に印があれば、一番大きい順にする"],
    #   "引数": {"daily": "日ごとの成績", "config": "設定"},
    #   "戻り値": {"key": "目的の順"}
    # }
    def favored(daily, config):
        if daily.get("favored"):
            return (float("inf"),)
        return original(daily, config)

    # {
    #   "責務": {"mark": "選ぶ期間の追加を含む組の条件に印を付ける"},
    #   "処理": ["条件がlearned_nometa_extなら、日ごとの成績に印を足す"],
    #   "引数": {"call": "呼び出し", "result": "結果"},
    #   "戻り値": []
    # }
    def mark(call, result):
        if call.name == "learned_nometa_ext":
            result.daily["favored"] = True

    monkeypatch.setattr(compare, "objective", favored)
    calls = spy_accounts(monkeypatch, mark)
    record = orchestrate_run(orch, orch.one, ext_config(orch.root.parent))
    assert record["status"] == "ok", record["reason"]
    assert record["selected"] == "learned_nometa_ext" and record["selected_set"] == "ext"
    split = record["periods"]["split_ms"]
    confirmed = sorted(call.name for call in calls if call.start_ms == split)
    expected = [*BASELINES, "equal_nometa_ext", "learned_nometa_ext", "tiered"]
    assert confirmed == sorted(expected)
    assert set(record["differences"]) == {*BASELINES, "equal_nometa_ext"}
    baseline = [row["name"] for row in record["conditions"] if row["baseline"]]
    assert baseline == [*BASELINES, "equal_nometa_ext"]


# {
#   "責務": {
#     "test_missing_cot_file_marks_unavailable":
#       "建玉のファイルがなくても、比較を続けて理由を残すことを確認する"
#   },
#   "処理": ["ないファイルを指定して比べる"],
#   "引数": {"orch": "テストの入力"},
#   "戻り値": []
# }
def test_missing_cot_file_marks_unavailable(orch):
    missing = orch.root.parent / "none" / "cot.csv"
    config = ext_config(orch.root.parent, cot_path=str(missing))
    record = orchestrate_run(orch, orch.one, config, allow=True)
    assert record["allow_missing_extras"] is True
    assert record["status"] == "ok", record["reason"]
    (group,) = record["groups"]
    assert group["extra"]["experts"] == ["analog", "rating"]
    assert "建玉のファイルがありません" in group["extra"]["unavailable"]["cot"]
    assert EXT_NAMES[0] in [row["name"] for row in record["conditions"]]


# {
#   "責務": {
#     "test_missing_long_prices_marks_unavailable":
#       "長い価格がない銘柄でも、比較を続けて理由を残すことを確認する"
#   },
#   "処理": ["価格のない取得元を指定して比べる"],
#   "引数": {"orch": "テストの入力"},
#   "戻り値": []
# }
def test_missing_long_prices_marks_unavailable(orch):
    config = ext_config(orch.root.parent, analog_source="nowhere")
    record = orchestrate_run(orch, orch.one, config, allow=True)
    assert record["status"] == "ok", record["reason"]
    (group,) = record["groups"]
    assert group["extra"]["experts"] == ["rating"]
    for name in ("analog", "cot"):
        assert "長い価格がありません" in group["extra"]["unavailable"][name]


# {
#   "責務": {
#     "test_long_prices_are_read_once_per_symbol_before_holdout":
#       "長い価格を銘柄ごとに1回、最終確認の境目より前だけ読むことを確認する"
#   },
#   "処理": ["長い価格の読み込みの引数を記録して、2銘柄を比べる"],
#   "引数": {"orch": "テストの入力", "monkeypatch": "差し替え"},
#   "戻り値": []
# }
def test_long_prices_are_read_once_per_symbol_before_holdout(orch, monkeypatch):
    calls = []
    original = compare.load_series

    # {
    #   "責務": {"spy": "読み込みの引数を記録して、本物を呼ぶ"},
    #   "処理": ["引数を足して呼ぶ"],
    #   "引数": {"args": "元の引数", "kwargs": "元の名前付きの引数"},
    #   "戻り値": {"series": "元の結果"}
    # }
    def spy(*args, **kwargs):
        calls.append(args[1:5])
        return original(*args, **kwargs)

    monkeypatch.setattr(compare, "load_series", spy)
    record = orchestrate_run(orch, orch.both, ext_config(orch.root.parent))
    assert record["status"] == "ok", record["reason"]
    assert sorted(call[1] for call in calls) == sorted(ORCH_SYMBOLS)
    assert all(call[0] == "gmo_fx" and call[3] <= ORCH_HOLDOUT for call in calls)


# {
#   "責務": {
#     "test_time_limit_applies_to_extra_experts":
#       "追加の予想役の計算の区切りでも、時間の上限を調べることを確認する"
#   },
#   "処理": ["類似チャートの値の計算で時計を進め、試行が失敗することを調べる"],
#   "引数": {"orch": "テストの入力", "monkeypatch": "差し替え"},
#   "戻り値": []
# }
def test_time_limit_applies_to_extra_experts(orch, monkeypatch):
    now = [0.0]
    monkeypatch.setattr(compare, "time", SimpleNamespace(monotonic=lambda: now[0]))
    original = analog.analog_values

    # {
    #   "責務": {"slow": "類似チャートの値の計算を、上限より長くかかったことにする"},
    #   "処理": ["時計を300分進めて、本物を呼ぶ"],
    #   "引数": {"args": "元の引数", "kwargs": "元の名前付きの引数"},
    #   "戻り値": {"values": "元の結果"}
    # }
    def slow(*args, **kwargs):
        now[0] += 300 * 60
        return original(*args, **kwargs)

    monkeypatch.setattr(analog, "analog_values", slow)
    record = orchestrate_run(orch, orch.one, ext_config(orch.root.parent))
    assert record["status"] == "failed" and "time_limit_minutes" in record["reason"]
    assert "analog" in record["reason"]


# {
#   "責務": {
#     "test_preflight_fails_before_heavy_work":
#       "追加の予想役の準備の不足は、価格を読む前に全部を挙げて失敗にすることを確認する"
#   },
#   "処理": [
#     "PyTorch、建玉のファイル、長い価格を全部ないことにして、価格の読み込みを失敗にする",
#     "試行が失敗し、理由に3つの不足と続ける印の案内があり、確かめる期間を使わないことを調べる"
#   ],
#   "引数": {"orch": "テストの入力", "monkeypatch": "差し替え"},
#   "戻り値": []
# }
def test_preflight_fails_before_heavy_work(orch, monkeypatch):
    # {
    #   "責務": {"forbidden": "呼ばれたら失敗にする"},
    #   "処理": ["例外を出す"],
    #   "引数": {"args": "元の引数", "kwargs": "元の名前付きの引数"},
    #   "戻り値": []
    # }
    def forbidden(*args, **kwargs):
        raise AssertionError("準備の確認の前に価格を読まない")

    # {
    #   "責務": {"no_torch": "PyTorchがない場合と同じ例外を出す"},
    #   "処理": ["例外を出す"],
    #   "引数": {},
    #   "戻り値": []
    # }
    def no_torch():
        raise analog.TorchMissing("PyTorchを読み込めません")

    monkeypatch.setattr(compare, "load_prices", forbidden)
    monkeypatch.setattr(compare, "require_torch", no_torch)
    missing = orch.root.parent / "none" / "cot.csv"
    config = ext_config(orch.root.parent, analog_source="nowhere", cot_path=str(missing))
    record = orchestrate_run(orch, orch.both, config)
    assert record["status"] == "failed" and record["confirm_started"] is False
    assert record["allow_missing_extras"] is False
    reason = record["reason"]
    for text in ("PyTorch", "建玉のファイルがありません", "--allow-missing-extras"):
        assert text in reason, text
    for symbol in ORCH_SYMBOLS:
        assert f"長い価格がありません: nowhere {symbol}" in reason


# {
#   "責務": {
#     "test_preflight_passes_when_everything_exists":
#       "準備がそろえば、許す印なしで比較を続けることを確認する"
#   },
#   "処理": [
#     "そろった設定で比べ、成功と印の記録を調べる",
#     "列の有無を、選ぶ期間の境目より前の行で決めるよう渡すことを調べる"
#   ],
#   "引数": {"orch": "テストの入力", "monkeypatch": "差し替え"},
#   "戻り値": []
# }
def test_preflight_passes_when_everything_exists(orch, monkeypatch):
    original = compare.build_panel
    splits = []

    # {
    #   "責務": {"spy": "列の有無を決める境目を記録して、本物を呼ぶ"},
    #   "処理": ["名前付きの引数を記録して呼ぶ"],
    #   "引数": {"args": "元の引数", "kwargs": "元の名前付きの引数"},
    #   "戻り値": {"panel": "元の結果"}
    # }
    def spy(*args, **kwargs):
        splits.append(kwargs.get("decide_before_ms"))
        return original(*args, **kwargs)

    monkeypatch.setattr(compare, "build_panel", spy)
    record = orchestrate_run(orch, orch.one, ext_config(orch.root.parent))
    assert record["status"] == "ok", record["reason"]
    assert splits == [record["periods"]["split_ms"]]
    assert record["allow_missing_extras"] is False
    assert record["expert_sets"] == ["base", "ext"]


# {
#   "責務": {
#     "test_no_group_with_extras_uses_base_only":
#       "どの組にも追加の予想役の列がなければ、指標までの組だけにすることを確認する"
#   },
#   "処理": [
#     "建玉だけを使う設定で建玉のファイルをなくし、許す印で比べる",
#     "条件、数、偶然の確率の列、理由の記録を、追加なしの比較と比べる"
#   ],
#   "引数": {"orch": "テストの入力"},
#   "戻り値": []
# }
def test_no_group_with_extras_uses_base_only(orch):
    missing = orch.root.parent / "none" / "cot.csv"
    config = ext_config(orch.root.parent, extra_experts=("cot",), cot_path=str(missing))
    record = orchestrate_run(orch, orch.one, config, allow=True)
    assert record["status"] == "ok", record["reason"]
    plain = orchestrate_run(orch, orch.one, orchestration_config(extra_experts=()))
    assert record["expert_sets"] == ["base"]
    assert "追加の予想役の列がある組がありません" in record["expert_sets_reason"]
    assert [row["name"] for row in record["conditions"]] == [
        row["name"] for row in plain["conditions"]
    ]
    for key in ("condition_count", "option_trials", "tried_conditions", "selected", "overfit"):
        assert record[key] == plain[key], key


# {
#   "責務": {
#     "test_long_series_read_errors_are_unavailable":
#       "長い価格の読み込みの誤りを、値なしの理由にすることを確認する"
#   },
#   "処理": ["読み込みを、データベース、OS、値の誤りで失敗させて、理由を調べる"],
#   "引数": {"monkeypatch": "差し替え", "error": "出す例外"},
#   "戻り値": []
# }
@pytest.mark.parametrize(
    "error", [sqlite3.OperationalError("locked"), OSError("disk"), ValueError("bad")]
)
def test_long_series_read_errors_are_unavailable(monkeypatch, error):
    # {
    #   "責務": {"failing": "指定の例外を出す"},
    #   "処理": ["例外を出す"],
    #   "引数": {"args": "元の引数", "kwargs": "元の名前付きの引数"},
    #   "戻り値": []
    # }
    def failing(*args, **kwargs):
        raise error

    monkeypatch.setattr(compare, "load_series", failing)
    series, reason = compare._long_series(None, "fxcm", "USD_JPY", ORCH_HOLDOUT)
    assert series is None and "長い価格を読めません" in reason and str(error) in reason
