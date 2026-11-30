import json

import pytest
from pipeline_data import REAL_CONFIG
from test_portfolio import (
    DAY_MS,
    T0,
    at,
    moving_series,
    signal_arrays,
    store_quotes,
)

from fx_trader.cli import main
from fx_trader.predict.compare_guard import compare_versions, run_compare
from fx_trader.predict.config import load_predict_config
from fx_trader.predict.registry import save_signals
from fx_trader.predict.report import render_report
from fx_trader.storage import Store

DAYS = 6
HOLDOUT_MS = at(4, 0)
CONFIG = load_predict_config(REAL_CONFIG)


# {
#   "責務": {"save_version": "期間の中の合図だけを持つ、最終確認の境目つきの版を保存する"},
#   "処理": ["情報を書く", "合図を保存する"],
#   "引数": {
#     "root": "模型の保存先", "name": "版の名前", "arrays": "合図",
#     "first": "検証の最初の予測の時刻", "last": "最後の予測の時刻", "changes": "上書きする項目"
#   },
#   "戻り値": []
# }
def save_version(root, name, arrays, first, last, **changes):
    directory = root / name
    directory.mkdir(parents=True)
    # 統合した比較は検証の期間を合図の時刻から求めるので、期間の外の合図は保存しない
    inside = (arrays["ts_ms"] >= first) & (arrays["ts_ms"] <= last)
    arrays = {key: value[inside] for key, value in arrays.items()}
    meta = {
        "config": {"atr_multiple": 2.0},
        "symbol": "USD_JPY",
        "horizon_min": 15,
        "step_min": 5,
        "source": "fxcm",
        "method": "lgbm",
        "decision": "direction",
        "others": [],
        "input": {"source": "gmo_fx", "symbol": "USD_JPY", "others": {}, "spread_tables": {}},
        "holdout_start": HOLDOUT_MS,
        "test_period": {"start_ms": first, "end_ms": last},
        "signals": True,
    }
    (directory / "meta.json").write_text(json.dumps(meta | changes), encoding="utf-8")
    save_signals(root, name, arrays)


def rising_prices(days=DAYS, after_holdout=0.5):
    moves = {
        at(day, 10, 6): (0.5 if at(day, 10) < HOLDOUT_MS else after_holdout) for day in range(days)
    }
    return moving_series(days, moves=moves, spread=0.002)


@pytest.fixture
def setup(tmp_path):
    root = tmp_path / "models"
    store = Store(tmp_path / "fx.sqlite3")
    # 統合した比較は、学習の取得元(fxcm)の足を読み、入力の取引先(gmo_fx)のスプレッドを下限にする
    store_quotes(store, rising_prices(), "fxcm", "USD_JPY")
    store_quotes(store, rising_prices(), "gmo_fx", "USD_JPY")
    arrays = signal_arrays(DAYS, {at(day, 10): 1 for day in range(DAYS)})
    yield store, root, arrays
    store.close()


def test_compare_uses_common_period(setup):
    store, root, arrays = setup
    save_version(root, "old", arrays, at(0, 0), at(3, 23))
    save_version(root, "new", arrays, at(2, 7), at(3, 23))
    result = compare_versions(store, root, CONFIG, ["old"], ["new"])
    (pair,) = result["pairs"]
    assert pair["period"] == {"start_ms": at(2, 7), "end_ms": at(3, 23)}
    # 重なりの2日だけで比べるので、どちらも同じ成績になる
    assert pair["before"]["trades"] == pair["after"]["trades"] == 2
    assert pair["before"]["days"] == pair["after"]["days"] == 2
    assert pair["difference"]["mean"] == pytest.approx(0.0)


def test_compare_reads_v2_signals(setup):
    store, root, arrays = setup
    # 特徴の版2の版: 模型のファイルがなく、情報と合図だけ
    save_version(root, "old", arrays, at(0, 0), at(3, 23), feature_version=2)
    save_version(root, "new", arrays, at(0, 0), at(3, 23), feature_groups=["trend"])
    assert not list((root / "old").glob("model*"))
    result = compare_versions(store, root, CONFIG, ["old"], ["new"])
    assert result["count"] == 1
    assert result["pairs"][0]["before"]["trades"] == 4


def test_compare_ignores_holdout_prices(tmp_path):
    root = tmp_path / "models"
    arrays = signal_arrays(DAYS, {at(day, 10): 1 for day in range(DAYS)})
    save_version(root, "old", arrays, at(0, 0), at(3, 23))
    save_version(root, "new", arrays, at(0, 0), at(3, 23))
    results = []
    for number, after in enumerate((0.5, -3.0)):
        with Store(tmp_path / f"fx{number}.sqlite3") as store:
            for venue in ("fxcm", "gmo_fx"):
                store_quotes(store, rising_prices(after_holdout=after), venue, "USD_JPY")
            results.append(compare_versions(store, root, CONFIG, ["old"], ["new"]))
    assert results[0] == results[1]
    # 境目以後の足がないので、境目より前の4日だけが取引になる
    assert results[0]["pairs"][0]["before"]["trades"] == 4


def test_compare_does_not_use_holdout(setup):
    store, root, arrays = setup
    save_version(root, "old", arrays, at(0, 0), at(3, 23))
    save_version(root, "new", arrays, at(0, 0), at(3, 23))
    run_compare(store, root, CONFIG, ["old"], ["new"], T0 + 10 * DAY_MS)
    assert [trial["kind"] for trial in store.trials()] == ["compare_guard"]
    assert store._db.execute("SELECT COUNT(*) FROM holdout_uses").fetchone()[0] == 0


@pytest.mark.parametrize(
    "changes",
    [
        {"symbol": "EUR_JPY"},
        {"horizon_min": 60},
        {"method": "boosting"},
        {"decision": "change"},
        {"holdout_start": HOLDOUT_MS + DAY_MS},
    ],
)
def test_compare_rejects_mismatched_pairs(setup, changes):
    store, root, arrays = setup
    save_version(root, "old", arrays, at(0, 0), at(3, 23))
    save_version(root, "new", arrays, at(0, 0), at(3, 23), **changes)
    with pytest.raises(ValueError, match="同じ組がありません"):
        compare_versions(store, root, CONFIG, ["old"], ["new"])


def test_compare_rejects_duplicate_pair_and_no_overlap(setup):
    store, root, arrays = setup
    save_version(root, "a", arrays, at(0, 0), at(1, 23))
    save_version(root, "b", arrays, at(0, 0), at(1, 23))
    save_version(root, "c", arrays, at(2, 7), at(3, 23))
    with pytest.raises(ValueError, match="同じ組"):
        compare_versions(store, root, CONFIG, ["a", "b"], ["c"])
    with pytest.raises(ValueError, match="重なりがありません"):
        compare_versions(store, root, CONFIG, ["a"], ["c"])


def test_compare_cli_records_trial(tmp_path, capsys):
    data = tmp_path / "data"
    data.mkdir()
    db = data / "fx.sqlite3"
    config = tmp_path / "config.toml"
    default = REAL_CONFIG.parent / "default.toml"
    text = default.read_text(encoding="utf-8")
    config.write_text(
        text.replace('"data/fx_trader.sqlite3"', json.dumps(db.as_posix())), encoding="utf-8"
    )
    arrays = signal_arrays(DAYS, {at(day, 10): 1 for day in range(DAYS)})
    with Store(db) as store:
        store_quotes(store, rising_prices(), "fxcm", "USD_JPY")
        store_quotes(store, rising_prices(), "gmo_fx", "USD_JPY")
    save_version(data / "models", "old", arrays, at(0, 0), at(3, 23))
    save_version(data / "models", "new", arrays, at(0, 0), at(3, 23))
    code = main(
        ["--config", str(config), "--predict-config", str(REAL_CONFIG)]
        + ["compare-guard", "--before", "old", "--after", "new"],
        now_ms=T0 + 10 * DAY_MS,
    )
    assert code == 0
    assert "試した組: 1" in capsys.readouterr().out
    with Store(db) as store:
        (trial,) = store.trials()
    assert trial["kind"] == "compare_guard"
    assert trial["pair_count"] == 1
    # 比べられない場合は、統合した比較と同じく、失敗した試行として記録する
    code = main(
        ["--config", str(config), "--predict-config", str(REAL_CONFIG)]
        + ["compare-guard", "--before", "old", "--after", "missing"],
        now_ms=T0 + 10 * DAY_MS,
    )
    assert code == 1
    with Store(db) as store:
        assert [trial["status"] for trial in store.trials()] == ["ok", "failed"]


def test_compare_section(setup):
    store, root, arrays = setup
    save_version(root, "old", arrays, at(0, 0), at(3, 23))
    save_version(root, "new", arrays, at(0, 0), at(3, 23))
    record = run_compare(store, root, CONFIG, ["old"], ["new"], T0 + 10 * DAY_MS)
    html = render_report([record])
    assert "前と後の比較" in html
    assert "USD_JPY" in html
    assert "試した組の数: 1" in html
    assert "前と後の比較の試行がありません" in render_report([])


def test_compare_adds_random_baseline(setup):
    store, root, arrays = setup
    config = {"atr_multiple": 2.0}
    save_version(root, "old", arrays, at(0, 0), at(3, 23), config=config)
    save_version(root, "new", arrays, at(1, 0), at(3, 23), config=config)
    plain = compare_versions(store, root, CONFIG, ["old"], ["new"])
    assert "random" not in plain["pairs"][0]["before"]
    result = compare_versions(store, root, CONFIG, ["old"], ["new"], random_runs=12, seed=1)
    drawn = result["pairs"][0]["before"]["random"]
    assert drawn["runs"] == 12
    assert 0 <= drawn["rank"] <= 1
    assert drawn["beats"] is (result["pairs"][0]["before"]["mean"] > drawn["p95"])
    # 同じ種なら同じ結果
    again = compare_versions(store, root, CONFIG, ["old"], ["new"], random_runs=12, seed=1)
    assert again["pairs"][0]["before"]["random"] == drawn


def test_compare_checks_the_difference_against_random_and_trial_count(setup):
    store, root, arrays = setup
    config = {"atr_multiple": 2.0}
    save_version(root, "old", arrays, at(0, 0), at(3, 23), config=config)
    save_version(root, "new", arrays, at(1, 0), at(3, 23), config=config)
    alone = compare_versions(store, root, CONFIG, ["old"], ["new"], random_runs=12, seed=1)
    guard = alone["pairs"][0]["guard"]
    assert guard["trial_count"] == 1
    assert guard["level"] == pytest.approx(0.95)
    assert guard["difference_exceeds"] is (guard["difference"] > guard["difference_threshold"])
    # 乱数の差の分布は、結果に残さない
    assert "null_difference" not in alone["pairs"][0]["after"]["random"]
    # 同じ銘柄と時間幅で、検証の期間が重なる別の設定を試すと、水準が厳しくなる
    for number in range(9):
        store.save_trial(
            {
                "kind": "train",
                "status": "ok",
                "symbol": "USD_JPY",
                "horizon_min": 15,
                "source": "fxcm",
                "method": "lgbm",
                "decision": "direction",
                "results": {},
                "config": {"edge_margin": 1.0 + number},
                "periods": {"test_first_ms": at(0, 0), "test_last_ms": at(3, 23)},
            }
        )
    many = compare_versions(store, root, CONFIG, ["old"], ["new"], random_runs=12, seed=1)
    strict = many["pairs"][0]["guard"]
    assert strict["trial_count"] == 9
    assert strict["level"] == pytest.approx(1 - 0.05 / 9)
    assert strict["difference_threshold"] >= guard["difference_threshold"]
    plain = compare_versions(store, root, CONFIG, ["old"], ["new"])
    assert "guard" not in plain["pairs"][0]
