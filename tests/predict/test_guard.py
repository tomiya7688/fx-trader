# {
#   "責務": {"test_guard": "過学習の関門の、試行数の補正、乱数基準、安定性、シャッフルを検査する"}
# }
from pathlib import Path

import numpy as np
import pytest

from fx_trader.config import ConfigError
from fx_trader.predict import guard
from fx_trader.predict.config import GuardConfig, guard_config, load_predict_config

REAL_CONFIG = Path(__file__).resolve().parents[2] / "config" / "predict.toml"


# {
#   "責務": {"_steady": "毎日ほぼ同じ利益が出る日ごとの損益を作る"},
#   "処理": ["平均と小さな揺れから、種を固定して作る"],
#   "引数": {"days": "日数", "mean": "平均", "spread": "揺れの大きさ"},
#   "戻り値": {"daily": "日ごとの損益"}
# }
def _steady(days=120, mean=0.001, spread=0.002):
    return (mean + spread * np.random.default_rng(1).standard_normal(days)).tolist()


# {
#   "責務": {"_trial": "学習の成功した試行の記録を作る"},
#   "処理": ["手法、方式、検証の期間、設定を持つ表にする"],
#   "引数": {
#     "method": "手法", "first": "検証の最初", "last": "検証の最後", "decision": "方式",
#     "symbol": "銘柄", "extra": "設定に足す項目"
#   },
#   "戻り値": {"record": "試行の記録"}
# }
def _trial(method="linear", first=1000, last=2000, decision="ev", symbol="USD_JPY", **extra):
    return {
        "kind": "train",
        "status": "ok",
        "symbol": symbol,
        "horizon_min": 60,
        "source": "gmo_fx",
        "method": method,
        "decision": decision,
        "results": {},
        "config": {"train_days": 10} | extra,
        "periods": {"test_first_ms": first, "test_last_ms": last},
    }


def test_required_z_grows_with_the_trial_count():
    for correction in ("bonferroni", "deflated"):
        values = [guard.required_z(n, 0.05, correction) for n in (1, 2, 10, 100, 1000)]
        assert values == sorted(values)
        assert len(set(values)) == len(values)
    assert guard.required_z(1, 0.05, "bonferroni") == pytest.approx(1.645, abs=1e-3)
    assert guard.required_z(1, 0.05, "deflated") == pytest.approx(1.645, abs=1e-3)
    with pytest.raises(ValueError, match="補正"):
        guard.required_z(1, 0.05, "unknown")


def test_deflated_is_never_looser_than_one_trial():
    assert guard.expected_max_normal(1) == 0.0
    assert guard.expected_max_normal(100) == pytest.approx(2.5, abs=0.1)


def test_same_result_passes_alone_and_fails_after_many_trials():
    daily = _steady(mean=0.0006)
    config = GuardConfig()
    few = guard.assess_guard(daily, 1, config)
    many = guard.assess_guard(daily, 10_000, config)
    assert few["criteria"]["interval_low_corrected"] is True
    assert many["criteria"]["interval_low_corrected"] is False
    assert many["level"] > few["level"]
    assert many["values"]["corrected_lower"] < few["values"]["corrected_lower"]


def test_count_trials_matches_market_horizon_and_period():
    trials = [
        _trial("linear"),
        _trial("forest"),
        _trial("linear", decision="margin"),
        # 同じ設定は1つ
        _trial("linear"),
        # 設定が違う
        _trial("linear", train_days=20),
        # 別の時間幅、別の銘柄、期間が重ならない、失敗は数えない
        {**_trial("linear"), "horizon_min": 15},
        _trial("linear", symbol="EUR_JPY"),
        _trial("linear", first=5000, last=6000),
        {**_trial("linear"), "status": "failed"},
        {**_trial("linear"), "kind": "final_check"},
    ]
    assert guard.count_trials(trials, symbol="USD_JPY", horizon_min=60, period=(1500, 3000)) == 4
    # 今回の組は、記録にある組と重ならない分だけ増える
    extra = [guard.trial_key(_trial("tcn")), guard.trial_key(_trial("linear"))]
    got = guard.count_trials(
        trials, symbol="USD_JPY", horizon_min=60, period=(1500, 3000), extra=extra
    )
    assert got == 5
    assert guard.count_trials([], symbol="USD_JPY", horizon_min=60, period=(0, 1)) == 1


def test_trial_key_ignores_the_guard_settings():
    first = _trial(guard={"shuffle_runs": 0})
    second = _trial(guard={"shuffle_runs": 9})
    assert guard.trial_key(first) == guard.trial_key(second)


def test_concentrated_profit_is_rejected():
    # 1日だけ大きな利益で、あとは小さな損
    daily = [-0.0005] * 119 + [0.2]
    result = guard.stability(daily, GuardConfig())
    assert result["criteria"]["no_concentration"] is False
    assert result["values"]["top_day_share"] > 0.6
    assert result["criteria"]["positive_segments"] is False


def test_profit_only_in_late_segments_is_rejected():
    daily = [-0.001] * 70 + [0.004] * 50
    result = guard.stability(daily, GuardConfig(segments=6))
    assert result["values"]["total"] > 0
    assert result["values"]["positive_segment_share"] <= 0.5
    assert result["criteria"]["positive_segments"] is False


def test_large_segment_loss_is_rejected():
    daily = [0.002] * 100 + [-0.02] * 20
    result = guard.stability(daily, GuardConfig(segments=6, max_segment_loss_ratio=0.5))
    assert result["values"]["worst_segment"] < 0
    assert result["criteria"]["segment_loss"] is False


def test_steady_profit_passes_stability():
    result = guard.stability(_steady(mean=0.002, spread=0.001), GuardConfig())
    assert all(result["criteria"].values())


def test_too_few_days_or_no_profit_fails_stability():
    assert not any(guard.stability([0.1, 0.1], GuardConfig()).get("criteria", {}).values())
    losing = guard.stability([-0.01] * 60, GuardConfig())
    assert losing["values"]["top_day_share"] is None
    assert losing["criteria"]["no_concentration"] is False


# {
#   "責務": {"_Dist": "分位点と順位だけを持つ、乱数の分布の代わり"},
#   "フィールド": {"mean": "回ごとの1日の平均損益"}
# }
class _Dist:
    # {
    #   "責務": {"__init__": "回ごとの値を保持する"},
    #   "処理": ["配列にする"],
    #   "引数": {"mean": "回ごとの値"},
    #   "戻り値": []
    # }
    def __init__(self, mean):
        self.mean = np.asarray(mean, dtype=float)

    # {
    #   "責務": {"quantile": "分位点を返す"},
    #   "処理": ["numpyの分位点"],
    #   "引数": {"level": "割合"},
    #   "戻り値": {"value": "分位点"}
    # }
    def quantile(self, level):
        return float(np.quantile(self.mean, level))

    # {
    #   "責務": {"rank": "順位を返す"},
    #   "処理": ["小さい割合"],
    #   "引数": {"value": "値"},
    #   "戻り値": {"share": "割合"}
    # }
    def rank(self, value):
        return float(np.mean(self.mean < value))


def test_version_not_beating_random_is_not_adopted():
    daily = _steady(mean=0.002, spread=0.001)
    dist = _Dist(np.linspace(-0.001, 0.003, 1000))
    result = guard.assess_guard(daily, 1, GuardConfig())
    assert guard.guard_passes(result)
    guard.apply_random(result, 0.002, dist)
    assert result["criteria"]["beats_random"] is False
    assert result["evaluated"]["beats_random"] is True
    criteria = guard.merge_criteria(
        {"interval_low_positive": True, "win_days": True, "beats_baseline": True, "adopted": True},
        result,
    )
    assert criteria["adopted"] is False
    assert "beats_shuffle" not in criteria
    guard.apply_random(result, 0.0035, dist)
    assert result["criteria"]["beats_random"] is True


def test_random_level_follows_the_trial_count():
    dist = _Dist(np.linspace(0.0, 1.0, 1001))
    mild = guard.apply_random(guard.assess_guard(_steady(), 1, GuardConfig()), 0.97, dist)
    strict = guard.apply_random(guard.assess_guard(_steady(), 100, GuardConfig()), 0.97, dist)
    assert mild["criteria"]["beats_random"] is True
    assert strict["criteria"]["beats_random"] is False
    assert strict["values"]["random_threshold"] > mild["values"]["random_threshold"]
    assert strict["values"]["random_resolvable"] is False


def test_random_runs_grow_with_trials_up_to_the_limit():
    config = GuardConfig()
    assert guard.random_runs_for(1, config) == 300
    assert guard.random_runs_for(40, config) == 800
    assert guard.random_runs_for(10_000, config) == 2000


def test_shuffle_moves_whole_blocks_of_valid_rows():
    change = np.arange(20, dtype=float)
    valid = np.ones(20, dtype=bool)
    valid[[3, 4]] = False
    change[~valid] = np.nan
    shuffled = guard.shuffle_change(change, valid, 4, np.random.default_rng(0))
    assert np.isnan(shuffled[3]) and np.isnan(shuffled[4])
    assert sorted(shuffled[valid]) == sorted(change[valid])
    assert not np.array_equal(shuffled[valid], change[valid])
    rows = np.flatnonzero(valid)
    # 検証できる行を4行ずつにしたブロックは、元のどれかのブロックと同じ並び
    originals = [change[rows[i : i + 4]].tolist() for i in range(0, 16, 4)]
    for start in range(0, 16, 4):
        assert shuffled[rows[start : start + 4]].tolist() in originals
    # 端数のブロック(最後の2行)は動かない
    assert np.array_equal(shuffled[rows[-2:]], change[rows[-2:]])


def test_shuffle_block_is_at_least_the_horizon():
    config = GuardConfig(shuffle_block_min=60)
    assert guard.shuffle_block_rows(15, 5, config) == 12
    assert guard.shuffle_block_rows(240, 30, config) == 8
    assert guard.shuffle_block_rows(1440, 60, config) == 24


def test_shuffle_check_needs_the_real_result_to_beat_the_null():
    config = GuardConfig(shuffle_runs=5)
    base = guard.assess_guard(_steady(), 1, config)
    beaten = guard.apply_shuffle(dict_copy(base), 0.001, [0.0, 0.0005, 0.002, -0.001, 0.0], config)
    assert beaten["criteria"]["beats_shuffle"] is False
    won = guard.apply_shuffle(dict_copy(base), 0.003, [0.0, 0.0005, 0.002, -0.001, 0.0], config)
    assert won["criteria"]["beats_shuffle"] is True
    assert won["values"]["shuffle_p_value"] == pytest.approx(1 / 6)
    few = guard.apply_shuffle(dict_copy(base), 0.003, [0.0, 0.001], config)
    assert few["criteria"]["beats_shuffle"] is False


# {
#   "責務": {"dict_copy": "関門の結果を、入れ子ごと複製する"},
#   "処理": ["JSONの往復で複製する"],
#   "引数": {"value": "関門の結果"},
#   "戻り値": {"copy": "複製"}
# }
def dict_copy(value):
    import json

    return json.loads(json.dumps(value))


def test_guard_config_defaults_and_limits():
    config = load_predict_config(REAL_CONFIG)
    assert config.guard == GuardConfig()
    assert guard_config({}) == GuardConfig()
    assert guard_config({"shuffle_runs": 5}).shuffle_runs == 5
    for bad in (
        {"alpha": 0.1},
        {"alpha": 0},
        {"correction": "none"},
        {"random_runs": 10},
        {"segments": 1},
        {"min_positive_segment_share": 0.4},
        {"max_top_day_share": 1.5},
        {"shuffle_runs": -1},
        {"unknown": 1},
    ):
        with pytest.raises(ConfigError):
            guard_config(bad)
    with pytest.raises(ConfigError):
        guard_config([])


# {"責務": {"test_count_trials_diagnose": "診断の鍵も、市場と時間幅が同じで期間が重なれば数える"}}
def test_count_trials_counts_diagnose_keys():
    diagnose = {
        "kind": "diagnose",
        "status": "ok",
        "symbol": "USD_JPY",
        "horizon_min": 60,
        "trial_keys": ["diagnose|ic|a", "diagnose|ic|b", "diagnose|ic|a"],
        "periods": {"test_first_ms": 1000, "test_last_ms": 2000},
    }
    trials = [_trial("linear"), diagnose]
    got = guard.count_trials(trials, symbol="USD_JPY", horizon_min=60, period=(1500, 3000))
    assert got == 3
    other = [
        {**diagnose, "horizon_min": 15},
        {**diagnose, "symbol": "EUR_JPY"},
        {**diagnose, "periods": {"test_first_ms": 5000, "test_last_ms": 6000}},
        {**diagnose, "status": "failed"},
    ]
    assert guard.count_trials(other, symbol="USD_JPY", horizon_min=60, period=(1500, 3000)) == 1


# {
#   "責務": {"test_win_day_summary": "勝ちの日の下限とシャープを、見送りの日を勝ちにせず求める"}
# }
def test_win_day_summary_reports_lower_bound_and_sharpe():
    daily = [10.0] * 80 + [-10.0] * 15 + [0.0] * 5
    summary = guard.win_day_summary(daily, 0.8, 1.645)
    assert summary["days"] == 100 and summary["wins"] == 80 and summary["flat_days"] == 5
    assert summary["ratio"] == pytest.approx(0.8)
    assert summary["ratio_traded"] == pytest.approx(80 / 95)
    assert summary["wilson_lower"] < 0.8
    assert summary["meets_target"] is False
    assert summary["required_sharpe"] == pytest.approx(0.8416, abs=1e-3)
    assert summary["sharpe_gap"] == pytest.approx(summary["sharpe"] - summary["required_sharpe"])
    strong = guard.win_day_summary([1.0] * 400 + [-1.0] * 20, 0.8, 1.645)
    assert strong["meets_target"] is True
    with pytest.raises(ValueError, match="目標"):
        guard.win_day_summary(daily, 1.0, 1.0)
    assert guard.win_day_summary([], 0.8, 1.0)["ratio"] is None


# {
#   "責務": {"test_wilson_lower": "下限は日数が増えると上がり、zが大きいほど下がる"}
# }
def test_wilson_lower_is_monotone():
    assert guard.wilson_lower(0, 0, 1.0) is None
    assert guard.wilson_lower(80, 100, 1.0) < guard.wilson_lower(800, 1000, 1.0)
    assert guard.wilson_lower(80, 100, 3.0) < guard.wilson_lower(80, 100, 1.0)
    assert guard.wilson_lower(0, 10, 2.0) == 0.0


# {
#   "責務": {"test_count_family_trials": "市場をまたいで、指定の種類の鍵を重複なしに全部数える"}
# }
def test_count_family_trials_spans_markets_and_kinds():
    records = [
        _trial(symbol="USD_JPY", method="a"),
        _trial(symbol="BTC_JPY", method="b", first=9000, last=9500),
        {"kind": "leadlag", "status": "ok", "trial_keys": ["k1", "k2"]},
        {"kind": "leadlag", "status": "ok", "trial_keys": ["k2", "k3"]},
        {"kind": "leadlag", "status": "failed", "trial_keys": ["k9"]},
        {"kind": "other", "status": "ok", "trial_keys": ["x"]},
    ]
    assert guard.count_family_trials(records, kinds=["train", "leadlag"]) == 5
    assert guard.count_family_trials(records, kinds=["train", "leadlag"], extra=["k1", "new"]) == 6
    assert guard.count_family_trials([], kinds=["train"]) == 1
    # 同じ市場と期間に絞る数より、全体の数は同じか多い
    narrow = guard.count_trials(records, symbol="USD_JPY", horizon_min=60, period=(1000, 2000))
    assert guard.count_family_trials(records, kinds=["train"]) >= narrow
