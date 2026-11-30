# {
#   "責務": {"test_diagnose_command": "diagnoseの境目、費用、記録、試した数を検査する"}
# }
from decimal import Decimal
from pathlib import Path

import pytest
from diagnose_data import DAY_MS, FIRST_MS, walk

from fx_trader.models import Bar
from fx_trader.predict import guard
from fx_trader.predict.config import load_predict_config
from fx_trader.predict.diagnose_command import count_diagnose_trials, run_diagnose
from fx_trader.storage import Store

CONFIG = load_predict_config(Path(__file__).parents[2] / "config" / "predict.toml")
DAYS = 40
# 保存した最終確認の境目がないので、現在から最終確認の日数を引いた時刻より後は読まない
CUT_DAYS = 30
NOW_MS = FIRST_MS + CUT_DAYS * DAY_MS + CONFIG.holdout_days * DAY_MS


@pytest.fixture
def store(tmp_path):
    series = walk(DAYS, seed=11)
    with Store(tmp_path / "fx.sqlite3") as opened:
        bars = []
        for ts_ms, mid, spread in zip(
            series.ts_ms.tolist(), series.close.tolist(), series.spread.tolist(), strict=True
        ):
            for price_type, side in (("bid", -1), ("ask", 1)):
                price = Decimal(f"{mid + side * spread / 2:.5f}")
                bars.append(
                    Bar(
                        "gmo_fx", "USD_JPY", ts_ms, price_type, price, price, price, price, "broker"
                    )
                )
        opened.upsert_bars(bars)
        yield opened


def run(store, **changes):
    options = dict(source="gmo_fx", symbol="USD_JPY", horizon_min=60, stages=("ic",), now_ms=NOW_MS)
    return run_diagnose(store, CONFIG, **(options | changes))


# {"責務": {"test_boundary": "最終確認の境目以後の価格を読まない"}}
def test_boundary_is_respected(store):
    result = run(store)
    boundary = NOW_MS - CONFIG.holdout_days * DAY_MS
    assert result["period"]["last_ms"] <= boundary
    assert result["rows"] > 100
    assert result["holdout_used"] is False and result["confirm_used"] is False


# {"責務": {"test_cost": "費用は設定の手数料とすべりから決まる"}}
def test_cost_comes_from_the_config(store):
    result = run(store)
    assert result["cost"]["fee_rate"] == CONFIG.fee_rates["gmo_fx"]
    assert result["cost"]["slippage_spreads"] == CONFIG.slippage_spreads
    # 往復の手数料だけで4bp。スプレッドが小さいので、それより少し大きい
    assert result["cost"]["mean_bp"] >= 2 * CONFIG.fee_rates["gmo_fx"] * 1e4


# {"責務": {"test_no_write": "--recordなしでは、試行を書かない"}}
def test_no_record_by_default(store):
    before = len(store.trials())
    run(store)
    assert len(store.trials()) == before


# {"責務": {"test_record": "recordで試行に鍵、期間、条件、要約を残し、再実行で数を増やさない"}}
def test_record_saves_keys_and_a_rerun_does_not_inflate(store):
    first = run(store, record=True)
    saved = [item for item in store.trials() if item["kind"] == "diagnose"]
    assert len(saved) == 1
    record = saved[0]
    assert record["status"] == "ok"
    assert record["symbol"] == "USD_JPY" and record["horizon_min"] == 60
    assert record["tried"] == first["trial_count"] == len(record["trial_keys"])
    assert record["periods"]["test_first_ms"] <= record["periods"]["test_last_ms"]
    assert record["conditions"]["stages"] == ["ic"]
    assert "ic" in record["summary"] and "edge" in record["summary"]["ic"]
    again = run(store, record=True)
    assert again["trial_count"] == first["trial_count"]
    counted = count_diagnose_trials(store.trials(), symbol="USD_JPY", horizon_min=60, keys=[])
    assert counted == first["trial_count"]


# {"責務": {"test_guard": "記録した鍵は、guard.count_trialsの試行数に数えられる"}}
def test_recorded_keys_count_in_the_guard_trial_count(store):
    result = run(store, record=True)
    period = (result["period"]["first_ms"], result["period"]["last_ms"])
    counted = guard.count_trials(store.trials(), symbol="USD_JPY", horizon_min=60, period=period)
    assert counted == result["trial_count"]
    # 別の時間幅、期間が重ならないものは数えない
    assert guard.count_trials(store.trials(), symbol="USD_JPY", horizon_min=15, period=period) == 1
    far = (period[1] + 10 * DAY_MS, period[1] + 20 * DAY_MS)
    assert guard.count_trials(store.trials(), symbol="USD_JPY", horizon_min=60, period=far) == 1


# {"責務": {"test_more_stages": "段階を増やすと、鍵が増える。手法を足しても増える"}}
def test_more_stages_and_methods_add_keys(store):
    ic = run(store)
    more = run(store, stages=("ic", "decile"), methods=("tsmom",))
    assert more["trial_count"] > ic["trial_count"]
    assert "ext:tsmom" in more["methods"]["used"]


# {"責務": {"test_errors": "足がない、手数料や時間幅の設定がない、知らない手法は断る"}}
def test_bad_inputs_are_rejected(store):
    with pytest.raises(ValueError):
        run(store, symbol="NOPE_JPY")
    with pytest.raises(ValueError):
        run(store, horizon_min=7)
    with pytest.raises(ValueError):
        run(store, source="unknown_source")
    with pytest.raises(ValueError):
        run(store, methods=("nope",))
    with pytest.raises(ValueError):
        run(store, stages=("nope",))


# {"責務": {"test_limits": "from_yearとmax_rowsで行を絞れる"}}
def test_from_year_and_max_rows_limit_rows(store):
    full = run(store)
    small = run(store, max_rows=50)
    assert small["rows"] == 50 < full["rows"]
    # 開始の年が系列の始まりと同じなら、全部の行
    assert run(store, from_year=2016)["rows"] == full["rows"]
    # 価格が届く範囲より後の年は、価格がない
    with pytest.raises(ValueError):
        run(store, from_year=2030)


# {
#   "責務": {"_crypto_store": "暗号資産の2銘柄(BTCとETH)の買値と売値の足を持つ保存先を作る"},
#   "引数": {"path": "データベースのパス"},
#   "戻り値": {"store": "開いた保存先"}
# }
def _crypto_store(path):
    store = Store(path)
    for symbol, seed in (("BTC", 21), ("ETH", 22)):
        series = walk(DAYS, seed=seed)
        bars = []
        for ts_ms, mid, spread in zip(
            series.ts_ms.tolist(), series.close.tolist(), series.spread.tolist(), strict=True
        ):
            for price_type, side in (("bid", -1), ("ask", 1)):
                price = Decimal(f"{mid + side * spread / 2:.5f}")
                bars.append(
                    Bar(
                        "gmo_crypto",
                        symbol,
                        ts_ms,
                        price_type,
                        price,
                        price,
                        price,
                        price,
                        "broker",
                    )
                )
        store.upsert_bars(bars)
    return store


# {"責務": {"test_pool": "pooled_ridgeを指定した時だけ、他の銘柄を読む"}}
def test_pooled_ridge_reads_peers_only_when_asked(tmp_path):
    with _crypto_store(tmp_path / "crypto.sqlite3") as crypto:
        base = dict(source="gmo_crypto", symbol="BTC", horizon_min=60, now_ms=NOW_MS)
        base |= {"stages": ("decile",)}
        asked = run_diagnose(crypto, CONFIG, methods=("pooled_ridge",), **base)
        assert "pooled_ridge" in asked["methods"]["used"]
        plain = run_diagnose(crypto, CONFIG, **base)
        assert "pooled_ridge" not in plain["methods"]["used"]


# {"責務": {"test_pool_alone": "プールの対象でない銘柄では、pooled_ridgeを理由つきで飛ばす"}}
def test_pooled_ridge_is_skipped_for_a_symbol_outside_the_pool(store):
    result = run(store, methods=("pooled_ridge",), stages=("decile",))
    assert "pooled_ridge" in result["methods"]["skipped"]
