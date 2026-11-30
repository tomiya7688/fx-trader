import json
import sqlite3
from dataclasses import replace
from datetime import UTC, datetime

import numpy as np
import pytest
from pipeline_data import END_MS, REAL_CONFIG, small_config

from fx_trader.cli import main
from fx_trader.models import MINUTE_MS, to_ms
from fx_trader.predict.blend import BlendSettings
from fx_trader.predict.config import load_predict_config
from fx_trader.predict.experts import INDICATOR_EXPERTS
from fx_trader.predict.orchestrate_blend import BlendData, compare_blends, run_orchestration
from fx_trader.predict.portfolio import Candidate, price_key
from fx_trader.predict.series import Series
from fx_trader.storage import Store

DAY_MS = 86_400_000
# 2026-03-04(水)の日本時間7時。取引日の始まり
T0 = to_ms(datetime(2026, 3, 3, 22, tzinfo=UTC))
STEP_MS = 5 * MINUTE_MS
HORIZON_MIN = 15
DAYS = 6
SPLIT_MS = T0 + DAYS * DAY_MS
SETTINGS = BlendSettings(min_fit_rows=100, refit_days=1)
DEFAULT_TOML = REAL_CONFIG.parent / "default.toml"


# {
#   "責務": {"make_config": "テストの取引先の手数料を0にした設定を作る"},
#   "処理": ["実際の設定に、取引先gmo_xの手数料0を足す"],
#   "引数": {},
#   "戻り値": {"config": "設定"}
# }
def make_config():
    config = load_predict_config(REAL_CONFIG)
    return replace(config, fee_rates={"gmo_x": 0.0} | dict(config.fee_rates))


# {
#   "責務": {"make_case": "小さな値動きの価格と、結果に当たる予想役と外れる予想役の行を作る"},
#   "処理": [
#     "1分ごとの小さな値動きの中値を作る",
#     "5分ごとの行の、15分後までの変化を求める",
#     "予想役0は結果に近い値、予想役1は結果の逆の値にする"
#   ],
#   "引数": {"seed": "乱数の種", "bad_only": "Trueなら、両方の予想役を結果の逆にする"},
#   "戻り値": {"prices": "価格の対応表", "base": "版", "data": "行ごとの値"}
# }
def make_case(seed=0, bad_only=False):
    rng = np.random.default_rng(seed)
    count = DAYS * 1440
    ts = T0 + np.arange(count, dtype=np.int64) * MINUTE_MS
    mid = 100.0 + np.cumsum(rng.normal(0.0, 0.02, count))
    series = Series(ts, mid.copy(), mid.copy(), mid.copy(), mid.copy(), np.full(count, 0.001))
    rows = np.arange(10, count - 20, 5)
    # 予測の時刻は、使う最後の足の開始の1分後。正解は15分後の足の終値との差
    bar = rows - 1
    outcome = mid[bar + HORIZON_MIN] - mid[bar]
    ts_rows = ts[bar] + MINUTE_MS
    noise = rng.normal(0.0, 0.01, len(rows))
    good = outcome * 0.9 + noise
    bad = -outcome
    forecasts = np.column_stack([bad if bad_only else good, bad])
    data = BlendData(
        names=("good", "bad"),
        groups=("model", "model"),
        ts_ms=ts_rows,
        forecasts=forecasts,
        cost=np.full(len(rows), 0.01),
        outcome=outcome,
        known_ms=ts_rows + HORIZON_MIN * MINUTE_MS,
        scene=np.zeros(len(rows), dtype=np.int8),
        atr=np.full(len(rows), 0.1),
        stop_width=np.full(len(rows), 5.0),
        hour=((ts_rows // 3_600_000 + 9) % 24).astype(np.int8),
        vote=np.zeros(len(rows), dtype=np.int8),
    )
    base = Candidate(
        version="v",
        trial_id=1,
        source="gmo_x",
        symbol="USD_JPY",
        horizon_min=HORIZON_MIN,
        step_min=5,
        method="lgbm",
        decision="direction_size",
        venue="gmo_x",
        venue_symbol="USD_JPY",
        signals={"ts_ms": ts_rows},
        holdout_ms=T0 + 1000 * DAY_MS,
    )
    return {price_key("gmo_x", "USD_JPY"): series}, base, data


def compare(prices, base, data, split_ms=SPLIT_MS):
    return compare_blends(base, data, prices, T0, split_ms, make_config(), SETTINGS)


def test_compare_runs_three_methods_and_each_expert_alone():
    prices, base, data = make_case()
    result = compare(prices, base, data)
    assert set(result["methods"]) == {"equal", "performance", "learned"}
    assert set(result["experts"]) == {"good", "bad"}
    assert result["tried"] == 5
    for row in (*result["methods"].values(), *result["experts"].values()):
        assert "mean" in row["summary"]
        assert row["signals"] >= 0


def test_weighting_by_results_beats_the_equal_weights_and_is_adopted():
    prices, base, data = make_case()
    result = compare(prices, base, data)
    methods = result["methods"]
    equal = methods["equal"]["summary"]["mean"]
    performance = methods["performance"]["summary"]["mean"]
    assert methods["equal"]["adopted"] is None
    assert performance > equal
    assert methods["performance"]["adopted"] is True
    assert "performance" in result["adopted"]
    weights = methods["performance"]["mean_weights"]
    assert weights["good"] > 0.9
    assert weights["bad"] == 0.0


def test_no_adoption_and_no_trade_when_no_expert_has_a_good_record():
    prices, base, data = make_case(bad_only=True)
    result = compare(prices, base, data)
    methods = result["methods"]
    # 当たる予想役がないので、成績で重み付けは建てない
    assert methods["performance"]["signals"] == 0
    assert methods["performance"]["rows_without_signal"] == len(data.ts_ms)
    assert methods["performance"]["adopted"] is False
    assert "performance" not in result["adopted"]
    assert set(methods["performance"]["mean_weights"].values()) == {0.0}


def test_rows_outside_the_select_period_are_rejected():
    prices, base, data = make_case()
    with pytest.raises(ValueError, match="選ぶ期間の外"):
        compare(prices, base, data, split_ms=int(data.ts_ms[-1]))
    with pytest.raises(ValueError, match="選ぶ期間の外"):
        compare_blends(
            base, data, prices, int(data.ts_ms[0]) + 1, SPLIT_MS, make_config(), SETTINGS
        )


def test_prices_after_the_split_never_change_the_comparison():
    prices, base, data = make_case()
    split = T0 + 4 * DAY_MS
    keep = data.ts_ms < split
    data = replace_rows(data, keep)
    first = compare(prices, base, data, split_ms=split)
    changed = {}
    for key, series in prices.items():
        later = series.ts_ms + MINUTE_MS > split
        scale = np.where(later, 3.0, 1.0)
        changed[key] = Series(
            series.ts_ms,
            series.open * scale,
            series.high * scale,
            series.low * scale,
            series.close * scale,
            series.spread,
        )
    second = compare(changed, base, data, split_ms=split)
    assert first == second


def replace_rows(data, keep):
    values = {
        name: getattr(data, name)[keep]
        if isinstance(getattr(data, name), np.ndarray)
        else getattr(data, name)
        for name in data.__dataclass_fields__
    }
    return BlendData(**values)


# {
#   "責務": {"run_on": "学習済みの版と合成の価格で、合算の比較を実行する"},
#   "処理": ["保存先を開いて比較を実行し、記録の一覧を返す"],
#   "引数": {"trained": "学習の結果", "db": "価格と試行の保存先。Noneなら学習の結果の保存先"},
#   "戻り値": {"records": "記録の一覧"}
# }
def run_on(trained, db=None):
    with Store(db or trained.db) as store:
        return run_orchestration(
            store, trained.models, small_config(), "fxcm", END_MS, settings=SETTINGS
        )


def test_run_records_one_trial_with_model_and_indicator_experts(trained):
    records = run_on(trained)
    assert len(records) == 1
    record = records[0]
    assert record["kind"] == "orchestrate"
    assert record["status"] == "ok", record["reason"]
    assert (record["source"], record["symbol"], record["horizon_min"]) == ("fxcm", "USD_JPY", 15)
    names = [item["name"] for item in record["experts_list"]]
    assert names == ["model:logistic", *(spec.name for spec in INDICATOR_EXPERTS)]
    periods = record["periods"]
    assert periods["start_ms"] < periods["split_ms"] < periods["end_ms"]
    assert record["rows"] > 0
    assert set(record["methods"]) == {"equal", "performance", "learned"}
    assert record["tried"] == 3 + len(names)
    assert record["confirm_used"] is False
    assert record["holdout_used"] is False
    with Store(trained.db) as store:
        saved = store.trials()[-1]
    assert saved["kind"] == "orchestrate"
    assert saved["tried"] == record["tried"]


def test_run_does_not_use_the_holdout_or_the_confirm_period(trained):
    with Store(trained.db) as store:
        before = len(store.trials())
    first = run_on(trained)[0]
    connection = sqlite3.connect(trained.db)
    try:
        with connection:
            # 選ぶ期間の終わり以後に始まる足を、全部の取得元と銘柄で書き換える
            changed = connection.execute(
                "UPDATE bars SET open = CAST(CAST(open AS REAL) * 2 AS TEXT),"
                " high = CAST(CAST(high AS REAL) * 2 AS TEXT),"
                " low = CAST(CAST(low AS REAL) * 2 AS TEXT),"
                " close = CAST(CAST(close AS REAL) * 2 AS TEXT)"
                " WHERE start_ms >= ?",
                (first["periods"]["split_ms"],),
            ).rowcount
            assert changed > 1000
        used = connection.execute("SELECT COUNT(*) FROM holdout_uses").fetchone()[0]
    finally:
        connection.close()
    assert used == 0
    second = run_on(trained)[0]
    assert second["status"] == "ok", second["reason"]
    for key in ("methods", "experts", "adopted", "rows", "periods"):
        assert second[key] == first[key]
    with Store(trained.db) as store:
        assert len(store.trials()) == before + 2


def test_run_without_versions_records_nothing(tmp_path):
    db = tmp_path / "fx.sqlite3"
    with Store(db) as store:
        assert run_orchestration(store, tmp_path / "models", small_config(), "fxcm", END_MS) == []
        assert store.trials() == []


def test_run_failure_is_recorded_with_a_reason(trained, monkeypatch):
    from fx_trader.predict import orchestrate_blend as orchestrate

    def broken(*args, **kwargs):
        raise RuntimeError("壊れた")

    monkeypatch.setattr(orchestrate, "indicator_rows", broken)
    record = run_on(trained)[0]
    assert record["status"] == "failed"
    assert "壊れた" in record["reason"]
    with Store(trained.db) as store:
        assert store.trials()[-1]["status"] == "failed"


def test_orchestrate_cli_records_trial(trained, tmp_path, capsys):
    config = tmp_path / "config.toml"
    text = DEFAULT_TOML.read_text(encoding="utf-8")
    config.write_text(
        text.replace('"data/fx_trader.sqlite3"', json.dumps(trained.db.as_posix())),
        encoding="utf-8",
    )
    # 版の保存先は、設定の保存先の隣のmodelsにある
    assert trained.models.name == "models"
    code = main(
        ["--config", str(config), "--predict-config", str(REAL_CONFIG), "orchestrate"]
        + ["--source", "fxcm"],
        now_ms=END_MS,
    )
    out = capsys.readouterr().out
    assert code == 0, out
    assert "均等" in out
    assert "成績で重み付け" in out
    assert "学習で重み付け" in out
    with Store(trained.db) as store:
        assert store.trials()[-1]["kind"] == "orchestrate"


def test_orchestrate_cli_without_versions_fails(tmp_path, capsys):
    data = tmp_path / "data"
    data.mkdir()
    config = tmp_path / "config.toml"
    text = DEFAULT_TOML.read_text(encoding="utf-8")
    db = data / "fx.sqlite3"
    config.write_text(
        text.replace('"data/fx_trader.sqlite3"', json.dumps(db.as_posix())), encoding="utf-8"
    )
    code = main(
        ["--config", str(config), "--predict-config", str(REAL_CONFIG), "orchestrate"]
        + ["--source", "fxcm"],
        now_ms=END_MS,
    )
    assert code == 1
    assert "版がありません" in capsys.readouterr().err


def test_run_adds_generated_strategies_as_experts(trained):
    with Store(trained.db) as store:
        records = run_orchestration(
            store,
            trained.models,
            small_config(),
            "fxcm",
            END_MS,
            settings=SETTINGS,
            strategies=("tokyo_open", "ma_cross"),
        )
    (record,) = records
    assert record["status"] == "ok", record["reason"]
    assert record["generated"] == ["tokyo_open", "ma_cross"]
    listed = {item["name"]: item["group"] for item in record["experts_list"]}
    assert listed["gen:tokyo_open"] == listed["gen:ma_cross"] == "generated"
    plain = run_on(trained)[0]
    # 試した数に、生成戦略の数が入る
    assert record["tried"] == plain["tried"] + 2
    assert record["confirm_used"] is False and record["holdout_used"] is False
