from dataclasses import replace

import numpy as np
import pytest
from pipeline_data import REAL_CONFIG
from test_backtest import COSTS, flat, run
from test_compare_guard import CONFIG as COMPARE_CONFIG
from test_compare_guard import DAYS, rising_prices, save_version, store_quotes
from test_portfolio import (
    at,
    make_candidate,
    make_config,
    moving_series,
    options,
    signal_arrays,
)
from test_portfolio import run as run_account

from fx_trader.config import ConfigError
from fx_trader.predict.backtest import Costs, EdgeWeight, simulate
from fx_trader.predict.compare_guard import compare_versions
from fx_trader.predict.config import load_predict_config
from fx_trader.predict.decision import (
    DECISIONS,
    decide,
    entry_cost,
    entry_weight,
    method_expected_value,
)
from fx_trader.predict.metrics import weight_comparison
from fx_trader.predict.portfolio import Chosen, price_key
from fx_trader.predict.registry import load_signals, save_signals
from fx_trader.predict.series import load_series
from fx_trader.storage import Store

ON = EdgeWeight(enabled=True, scale_costs=2.0, w_max=1.0, w_min=0.1)


def test_weight_is_monotone_in_net_edge_with_bounds_and_floor():
    cost = 1.0
    expected = np.linspace(0.0, 5.0, 501)
    weight = entry_weight(expected, cost, ON)
    assert (np.diff(weight) >= 0).all()
    assert weight.max() == 1.0 and weight.min() == 0.0
    # 純期待値が費用の2倍(期待値が費用の3倍)で上限になる
    assert entry_weight(3.0, cost, ON) == 1.0
    assert entry_weight(10.0, cost, ON) == 1.0
    # 費用以下は0。下限の重み0.1に届けば、そのまま使う
    assert entry_weight(1.0, cost, ON) == 0.0
    assert entry_weight(1.25, cost, ON) == pytest.approx(0.125)
    # 下限未満は0にする
    assert entry_weight(1.1, cost, ON) == 0.0
    # 重みは中間の値を連続的にとる
    assert entry_weight(2.0, cost, ON) == pytest.approx(0.5)


def test_weight_uses_the_sign_free_size_and_the_parameters():
    wide = EdgeWeight(True, scale_costs=4.0, w_max=2.0, w_min=0.0)
    assert entry_weight(-3.0, 1.0, wide) == pytest.approx(0.5)
    assert entry_weight(-3.0, 1.0, ON) == 1.0
    assert entry_weight(100.0, 1.0, wide) == 2.0
    # 費用が広いほど、同じ期待値でも小さい
    assert entry_weight(2.0, 0.5, ON) > entry_weight(2.0, 1.0, ON) > entry_weight(2.0, 1.5, ON)


def test_disabled_weight_is_one_for_every_row():
    weight = entry_weight([0.0, 5.0, np.nan, -1.0], 1.0, EdgeWeight())
    assert weight.tolist() == [1.0, 1.0, 1.0, 1.0]
    assert entry_weight(np.zeros(3), np.ones(3), EdgeWeight()).shape == (3,)


def test_non_finite_and_zero_cost_rows():
    weight = entry_weight([np.nan, np.inf, 2.0, 2.0, 0.0], [1.0, 1.0, np.nan, 0.0, 0.0], ON)
    assert weight.tolist() == [0.0, 0.0, 0.0, 1.0, 0.0]


@pytest.mark.parametrize("decision", DECISIONS)
def test_weight_agrees_with_decide(decision):
    generator = np.random.default_rng(3)
    count = 2000
    prob = generator.uniform(0, 1, count)
    size = generator.uniform(0, 3, count)
    change = generator.normal(0, 2, count)
    cost = entry_cost(np.full(count, 100.0), generator.uniform(0.0, 1.0, count), Costs(0.0, 0.0))
    margin_cost = cost * 1.5
    side = decide(decision, prob, size, change, margin_cost)
    expected = method_expected_value(decision, prob, size, change)
    weight = entry_weight(expected, margin_cost, ON)
    # decideが建てない行は重み0。重みが正の行は、decideと同じ向き
    assert (weight[side == 0] == 0).all()
    positive = weight > 0
    assert (side[positive] == np.sign(expected[positive])).all()
    assert positive.any() and (~positive).any()
    # 下限が0なら、decideが建てる行は全部重みが正
    loose = entry_weight(expected, margin_cost, replace(ON, w_min=0.0))
    assert ((loose > 0) == (side != 0)).all()


def test_weight_depends_only_on_the_row_values():
    expected = np.array([0.5, 2.0, 4.0, 1.4])
    cost = np.array([1.0, 1.0, 2.0, 0.5])
    together = entry_weight(expected, cost, ON)
    alone = [entry_weight(e, c, ON) for e, c in zip(expected, cost, strict=True)]
    assert together.tolist() == [float(value) for value in alone]
    # 他の行を変えても、その行の重みは変わらない
    expected[3] = 100.0
    assert entry_weight(expected, cost, ON)[:3].tolist() == together[:3].tolist()


def test_config_default_override_and_reject(tmp_path):
    assert load_predict_config(REAL_CONFIG).edge_weight == EdgeWeight(False, 2.0, 1.0, 0.1)
    text = REAL_CONFIG.read_text(encoding="utf-8")
    path = tmp_path / "predict.toml"
    path.write_text(text.replace("enabled = false", "enabled = true"), encoding="utf-8")
    assert load_predict_config(path).edge_weight.enabled is True
    # 表を省略した設定は、使わない
    start = text.index("[edge_weight]")
    end = text.index("[fee_rates]")
    path.write_text(text[:start] + text[end:], encoding="utf-8")
    assert load_predict_config(path).edge_weight == EdgeWeight()
    bad = [
        ("scale_costs = 2.0", "scale_costs = 0.0"),
        ("w_max = 1.0", "w_max = 0.0"),
        ("w_min = 0.1", "w_min = 1.5"),
        ("w_min = 0.1", "w_min = -0.1"),
        ("enabled = false", "enabled = 1"),
        ("w_max = 1.0", "w_max = nan"),
    ]
    for old, new in bad:
        path.write_text(text.replace(old, new, 1), encoding="utf-8")
        with pytest.raises(ConfigError):
            load_predict_config(path)


def test_simulate_scales_pnl_by_weight_and_skips_zero():
    series = flat(40)
    base = run(series, [(0, 1)], horizon_min=5)
    widths = np.full(len(series.ts_ms), 50.0)
    weight = np.ones(len(series.ts_ms))
    weight[0] = 0.5
    (trade,) = simulate(series, [(0, 1)], horizon_min=5, stop=widths, costs=COSTS, weight=weight)
    assert trade.weight == 0.5
    assert trade.pnl_rate == pytest.approx(base[0].pnl_rate * 0.5)
    assert trade.entry_price == base[0].entry_price
    # 重みが1なら同じ取引。重みなしは1
    weight[0] = 1.0
    same = simulate(series, [(0, 1)], horizon_min=5, stop=widths, costs=COSTS, weight=weight)
    assert same == base and base[0].weight == 1.0
    # 重み0かnanの合図は建てず、次の合図の建玉を妨げない
    weight[:] = np.nan
    weight[3] = 0.0
    weight[10] = 2.0
    trades = simulate(
        series, [(0, 1), (3, 1), (10, 1)], horizon_min=5, stop=widths, costs=COSTS, weight=weight
    )
    assert [item.weight for item in trades] == [2.0]
    assert trades[0].pnl_rate < 0
    with pytest.raises(ValueError, match="weightの長さ"):
        simulate(series, [(0, 1)], horizon_min=5, stop=widths, costs=COSTS, weight=np.ones(3))


def test_costs_default_has_weighting_off():
    assert Costs(0.0, 0.0).edge_weight == EdgeWeight(enabled=False)


def test_old_signals_load_with_unit_weight(tmp_path):
    root = tmp_path / "models"
    (root / "v1").mkdir(parents=True)
    (root / "v1" / "meta.json").write_text("{}", encoding="utf-8")
    count = 4
    old = {
        "ts_ms": np.arange(count, dtype=np.int64),
        "direction": np.ones(count, dtype=np.int8),
        "ev": np.ones(count),
        "cost": np.ones(count),
        "stop_width": np.ones(count),
        "atr": np.ones(count),
        "hour": np.zeros(count, dtype=np.int8),
        "vote": np.ones(count, dtype=np.int8),
    }
    # 旧い形式の合図(列なし)を直接置く
    np.savez_compressed(root / "v1" / "signals.npz", **old)
    loaded = load_signals(root, "v1")
    assert loaded["weight"].tolist() == [1.0] * count
    assert loaded["weight"].dtype == np.float64

    (root / "v2").mkdir()
    (root / "v2" / "meta.json").write_text("{}", encoding="utf-8")
    weights = np.array([0.0, 0.25, 1.0, 0.7])
    save_signals(root, "v2", old | {"weight": weights})
    assert load_signals(root, "v2")["weight"].tolist() == weights.tolist()
    # 保存は旧い形でもできる
    (root / "v3").mkdir()
    (root / "v3" / "meta.json").write_text("{}", encoding="utf-8")
    save_signals(root, "v3", old)
    assert load_signals(root, "v3")["weight"].tolist() == [1.0] * count
    for number, bad in enumerate((-0.5, np.nan, np.inf), start=4):
        (root / f"v{number}").mkdir()
        (root / f"v{number}" / "meta.json").write_text("{}", encoding="utf-8")
        with pytest.raises(ValueError, match="weight"):
            save_signals(root, f"v{number}", old | {"weight": np.full(count, bad)})
    with pytest.raises(ValueError, match="過不足"):
        save_signals(root, "v1x", {key: value for key, value in old.items() if key != "vote"})


def account_positions(weight, *, lot=None, stop=10.0, risk_share=0.02):
    series = moving_series(1)
    arrays = signal_arrays(1, {at(0, 10): 1}, stop=stop)
    if weight is not None:
        arrays["weight"] = np.full(len(arrays["ts_ms"]), weight)
    lots = {"gmo_fx": {"USD_JPY": lot}} if lot else {}
    config = make_config(lot_sizes=lots)
    candidate = make_candidate("usd", "USD_JPY", arrays, venue="gmo_fx")
    chosen = [Chosen(candidate, options(risk_share=risk_share))]
    return run_account(chosen, {price_key("gmo_fx", "USD_JPY"): series}, 1, config)


def test_account_units_follow_the_weight_within_limits():
    full = account_positions(None)
    assert account_positions(1.0).positions[0]["units"] == full.positions[0]["units"]
    half = account_positions(0.5)
    assert half.positions[0]["units"] == pytest.approx(full.positions[0]["units"] * 0.5)
    assert half.positions[0]["weight"] == 0.5
    assert half.trades[0].weight == 0.5
    # 1回の損失の見込みは、重みを掛けても上限を超えない
    assert half.positions[0]["risk"] <= full.positions[0]["risk"] * 0.5 * (1 + 1e-9)
    # 1を超える重みは、上限で決めた数量より増やさない
    big = account_positions(3.0)
    assert big.positions[0]["units"] == pytest.approx(full.positions[0]["units"])
    # 重み0の合図は建てない
    assert account_positions(0.0).positions == []


def test_account_weight_rounds_down_to_lots_like_unweighted_orders():
    # 重みなしは約199.8単位を100単位に切り下げる(既存の挙動)
    assert account_positions(None, lot=100.0).positions[0]["units"] == 100.0
    # 重み0.5は約99.9単位で、切り下げると最小数量に満たず建てない
    skipped = account_positions(0.5, lot=100.0)
    assert skipped.positions == [] and skipped.skipped["lot"] == 1
    # 重み0.7は約139.9単位を100単位にする
    assert account_positions(0.7, lot=100.0).positions[0]["units"] == 100.0


def test_trade_weights_are_not_used_by_the_vote_baseline():
    from fx_trader.predict.portfolio import _voter

    arrays = signal_arrays(1, {at(0, 10): 1}, votes={at(0, 10): -1})
    arrays["weight"] = np.full(len(arrays["ts_ms"]), 0.3)
    candidate = make_candidate("usd", "USD_JPY", arrays, venue="gmo_fx")
    assert (_voter(candidate).signals["weight"] == 1.0).all()


def test_weight_comparison_reports_both_sides():
    series = flat(40)
    widths = np.full(len(series.ts_ms), 50.0)
    weights = np.full(len(series.ts_ms), 0.5)
    signals = [(0, 1), (10, 1)]
    weighted = simulate(series, signals, horizon_min=5, stop=widths, costs=COSTS, weight=weights)
    plain = simulate(series, signals, horizon_min=5, stop=widths, costs=COSTS)

    def day_of(ms):
        return ms // 86_400_000

    result = weight_comparison(weighted, plain, day_of, {day_of(int(series.ts_ms[0]))})
    assert result["weighted"]["total"] == pytest.approx(result["unweighted"]["total"] * 0.5)
    assert result["total_difference"] == pytest.approx(result["unweighted"]["total"] * -0.5)
    assert result["mean_difference"] == pytest.approx(result["total_difference"])
    empty = weight_comparison([], [], day_of, [])
    assert empty["mean_difference"] is None and empty["total_difference"] == 0


def test_compare_can_turn_weights_off_on_either_side(tmp_path):
    root = tmp_path / "models"
    store = Store(tmp_path / "fx.sqlite3")
    # 統合した比較は学習の取得元(fxcm)の足を読む
    for venue in ("fxcm", "gmo_fx"):
        store_quotes(store, rising_prices(), venue, "USD_JPY")
    arrays = signal_arrays(DAYS, {at(day, 10): 1 for day in range(DAYS)})
    arrays["weight"] = np.full(len(arrays["ts_ms"]), 0.5)
    save_version(root, "w", arrays, at(0, 0), at(3, 23))
    result = compare_versions(
        store, root, COMPARE_CONFIG, ["w"], ["w"], weight_before=False, weight_after=True
    )
    (pair,) = result["pairs"]
    assert pair["before"]["trades"] == pair["after"]["trades"] == 4
    assert pair["after"]["mean"] == pytest.approx(pair["before"]["mean"] * 0.5)
    assert pair["difference"]["mean"] == pytest.approx(-pair["before"]["mean"] * 0.5)
    # 既定は、保存した重みを使う。重みがなければ今までと同じ
    default = compare_versions(store, root, COMPARE_CONFIG, ["w"], ["w"])["pairs"][0]
    assert default["before"] == default["after"] == pair["after"]
    # 重みが0の合図は、重みを使う側だけ建てない
    arrays["weight"][:] = 0.0
    save_version(root, "z", arrays, at(0, 0), at(3, 23))
    zero = compare_versions(
        store, root, COMPARE_CONFIG, ["z"], ["z"], weight_before=False, weight_after=True
    )["pairs"][0]
    assert zero["before"]["trades"] == 4 and zero["after"]["trades"] == 0
    store.close()


def train_signals(fx_template, tmp_path_factory, **changes):
    import shutil

    from pipeline_data import END_MS, small_config
    from predict_helpers import light_models

    from fx_trader.predict.evaluate import train

    root = tmp_path_factory.mktemp("weights")
    db, saved = root / "fx.sqlite3", root / "models"
    shutil.copy(fx_template, db)
    with light_models(), Store(db) as store:
        records = train(
            store,
            small_config(**changes),
            saved,
            symbol="USD_JPY",
            horizon_min=15,
            source="fxcm",
            methods=["logistic"],
            now_ms=END_MS,
            progress=lambda message: None,
        )
    assert all(record["status"] == "ok" for record in records)
    return {
        record["decision"]: (load_signals(saved, record["version"]), record["results"])
        for record in records
        if record["status"] == "ok"
    }


def test_training_saves_weights_and_disabled_matches_the_old_results(fx_template, tmp_path_factory):
    off = train_signals(fx_template, tmp_path_factory)
    on = train_signals(fx_template, tmp_path_factory, edge_weight=EdgeWeight(True, 0.5, 1.0, 0.0))
    for decision, (signals, results) in off.items():
        # 使わない設定は、全部1で、成績に重みの項目を足さない
        assert (signals["weight"] == 1.0).all()
        assert "unweighted" not in results
        weighted, weighted_results = on[decision]
        # 向きと期待値は、重みの設定に影響されない
        assert (weighted["direction"] == signals["direction"]).all()
        assert np.array_equal(weighted["ev"], signals["ev"], equal_nan=True)
        # decideが建てる行は、下限0なら重みが正。建てない行は0
        entered = signals["direction"] != 0
        assert (weighted["weight"][~entered] == 0).all()
        assert (weighted["weight"][entered] > 0).all()
        assert (weighted["weight"] <= 1.0).all()
        # 重みを使わない成績は、使わない設定の成績と同じ
        assert weighted_results["unweighted"]["trades"] == results["trades"]
        assert weighted_results["unweighted"]["daily"] == results["daily"]


def test_predict_latest_weight_matches_the_decision(tmp_path):
    from test_registry import CONFIG, END_MS, START_MS, fx_bars, make_meta, train

    from fx_trader.predict.registry import predict_latest, save_model

    with Store(tmp_path / "fx.sqlite3") as store:
        store.upsert_bars(fx_bars())
        series = load_series(store, "gmo_fx", "USD_JPY", START_MS, END_MS)
        bundle, features = train(series, {}, move_kind="boosting")
        results = {}
        for name, weighting in (
            ("off", {}),
            ("on", {"enabled": True, "scale_costs": 0.5, "w_max": 1.0, "w_min": 0.0}),
        ):
            meta = make_meta(features, config=CONFIG | {"edge_weight": weighting})
            version = save_model(tmp_path / "models", bundle, meta | {"decision": "change"})
            results[name] = predict_latest(store, tmp_path / "models", version, END_MS)
    # 使わない設定の重みは1。使う設定は、建てる判定と同じ向きで、建てなければ0
    assert results["off"].weight == 1.0
    assert results["on"].entry == results["off"].entry
    assert (results["on"].weight > 0) == (results["on"].entry != 0)
    assert 0.0 <= results["on"].weight <= 1.0
