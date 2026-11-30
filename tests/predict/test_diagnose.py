# {
#   "責務": {"test_diagnose": "診断の4段階の、未来の漏れ、偽陽性、信号の検出を検査する"}
# }
import json
from dataclasses import replace

import numpy as np
import pytest
from diagnose_data import FAST, NAMES, synthetic_frame, year_start_ms

from fx_trader.predict.config import GuardConfig
from fx_trader.predict.diagnose import (
    DiagnoseOptions,
    diagnose,
    planned_keys,
    render,
    trial_keys_for,
)
from fx_trader.predict.diagnose_methods import MethodRegistry, default_registry
from fx_trader.predict.diagnose_stages import adaptive_choices, make_folds

STAGES = ("ic", "decile", "scene", "adaptive")
CHEAP = ("reversal", "day_trend", "ridge_few", "ridge_all")


def _run(frame, methods=CHEAP, stages=STAGES, options=FAST, **extra):
    return diagnose(frame, methods=methods, stages=stages, options=options, **extra)


# {"責務": {"test_noise": "信号のない乱数では、どの段階も優位ありと出さない(偽陽性の確認)"}}
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_noise_never_reports_an_edge(seed):
    result = _run(synthetic_frame(seed=seed))
    assert result["verdict"]["stages"] == dict.fromkeys(STAGES, False)
    assert result["verdict"]["any_edge"] is False
    # 判定のための材料は出ている(データ不足で黙っているのではない)
    assert len(result["ic"]["features"]) == len(NAMES)
    assert result["decile"]["methods"]["reversal"]["edges"]
    assert result["scene"]["tested"] > 0
    assert result["adaptive"]["runs"][0]["candidates"] > 0


# {"責務": {"test_noise_boost": "浅いブースティングを含めても、乱数で優位と出さない"}}
def test_noise_with_boosting_has_no_edge():
    result = _run(synthetic_frame(seed=5, per_year=1800), methods=("shallow_boost", "reversal"))
    assert result["verdict"]["any_edge"] is False
    assert "shallow_boost" in result["methods"]["used"]


# {"責務": {"test_reversal": "埋め込んだ反転を、特徴のIC、十分位、場面、適応運用が検出する"}}
def test_embedded_reversal_is_detected():
    result = _run(synthetic_frame(seed=3, reversal=5.0))
    by_name = {row["name"]: row for row in result["ic"]["features"]}
    assert by_name["ret_15"]["edge"] and by_name["ret_15"]["ic_mean"] < 0
    # 埋め込んでいない特徴は、優位と出ない
    assert not by_name["rsi"]["edge"]
    reversal = result["decile"]["methods"]["reversal"]
    assert reversal["edge"]
    deciles = [row["mean_bp"] for row in reversal["deciles"]]
    # 予測が高い(反転の期待が上)ほど、先のリターンが高い
    assert deciles[-1] > deciles[0] + 3
    assert result["decile"]["edge"]
    assert result["adaptive"]["edge"]
    assert result["verdict"]["any_edge"]


# {"責務": {"test_hour": "埋め込んだ時間帯の癖(日本時間10時)を、時間帯の表が検出する"}}
def test_embedded_hour_effect_is_detected():
    result = _run(synthetic_frame(seed=4, hour_effect=5.0), stages=("ic",))
    hours = {row["hour"]: row for row in result["ic"]["hours"]}
    assert hours[10]["edge"] and hours[10]["mean_bp"] > 3
    assert [hour for hour, row in hours.items() if row["edge"]] == [10]
    assert result["ic"]["edge"]


# {"責務": {"test_hour_cost": "平均が費用に届かない時間帯の癖は、優位と出さない"}}
def test_hour_effect_below_cost_is_not_an_edge():
    result = _run(synthetic_frame(seed=4, hour_effect=1.5, cost=3.0), stages=("ic",))
    hours = {row["hour"]: row for row in result["ic"]["hours"]}
    assert not hours[10]["edge"]


# {"責務": {"test_scene": "東京の帯だけの反転を、場面の検定が選び、確認期間で保つ"}}
def test_scene_selects_the_tokyo_reversal():
    result = _run(synthetic_frame(seed=6, reversal=9.0, tokyo_only=True), stages=("scene",))
    scene = result["scene"]
    assert scene["edge"]
    chosen = [(row["scene"] // 4, row["method"]) for row in scene["chosen"]]
    assert chosen and all(band == 0 for band, _ in chosen)
    assert any(method == "reversal" for _, method in chosen)
    assert scene["eval_total"]["net_mean"] > 0
    assert scene["eval_total"]["lower"] > 0


# {"責務": {"test_adaptive_skip": "どの組も信頼下限が0を超えなければ建てない"}}
def test_adaptive_does_not_trade_without_a_proven_pair():
    options = replace(FAST, adaptive_z=(50.0,))
    result = _run(synthetic_frame(seed=7), stages=("adaptive",), options=options)
    run = result["adaptive"]["runs"][0]
    assert run["candidates"] > 0
    assert run["trades"] == 0 and run["abstained"] == run["candidates"]
    assert not run["edge"]


# {"責務": {"test_embargo": "結果が検証の年の始まりより後に確定する行は、学習に使わない"}}
def test_training_rows_must_be_settled_before_the_test_year():
    frame = synthetic_frame(seed=8, years=6)
    folds = make_folds(frame, FAST)
    assert folds
    for fold in folds:
        start = year_start_ms(fold.year)
        assert np.all(frame.avail_ms[fold.train] <= start)
        assert np.all(frame.year[fold.train] < fold.year)
        assert np.all(frame.year[fold.train] >= fold.year - FAST.train_years)
        assert np.all(np.isfinite(frame.ret_bp[fold.train]))
        assert np.all(frame.year[fold.test] == fold.year)


# {"責務": {"test_leak_fold": "後の年や確定前の結果を変えても、その年までの予測は変わらない"}}
def test_scores_do_not_change_when_later_outcomes_change():
    frame = synthetic_frame(seed=9, years=7, reversal=4.0)
    cut_year = 2020
    start = year_start_ms(cut_year)
    rng = np.random.default_rng(1)
    ret = frame.ret_bp.copy()
    later = frame.ts_ms >= start
    ret[later] = rng.standard_normal(later.sum()) * 40
    # 前の年の最後の行の結果が、検証の年の始まりより後に確定する場合も変える
    pending = (frame.ts_ms < start) & (frame.avail_ms > start)
    ret[pending] = 500.0
    other = replace(frame, ret_bp=ret)
    a = _run(frame, methods=("reversal", "ridge_all"), stages=("decile",), return_scores=True)
    b = _run(other, methods=("reversal", "ridge_all"), stages=("decile",), return_scores=True)
    for name in ("reversal", "ridge_all"):
        sa, sb = a["_scores"][name].score, b["_scores"][name].score
        same = frame.year <= cut_year
        assert np.array_equal(np.isnan(sa[same]), np.isnan(sb[same]))
        assert np.allclose(sa[same], sb[same], equal_nan=True)
        # 閾値も学習期間だけで決まる
        assert np.allclose(
            a["_scores"][name].row_abs_quantile(0.7)[same],
            b["_scores"][name].row_abs_quantile(0.7)[same],
            equal_nan=True,
        )
        # 結果で学習する手法は、後の年の予測が変わる(変えたことが効いている)
        if name == "ridge_all":
            assert not np.allclose(
                sa[frame.year == cut_year + 1], sb[frame.year == cut_year + 1], equal_nan=True
            )


# {"責務": {"test_leak_adaptive": "適応運用の判断は、結果が確定する前の成績を使わない"}}
def test_adaptive_choices_ignore_outcomes_that_are_not_settled():
    frame = synthetic_frame(seed=10, years=7, reversal=4.0)
    horizon_ms = frame.horizon_min * 60_000
    cut = year_start_ms(2021)
    ret = frame.ret_bp.copy()
    later = frame.ts_ms >= cut
    ret[later] = -ret[later] * 5 + 300
    other = replace(frame, ret_bp=ret)
    a = _run(frame, methods=CHEAP, stages=("adaptive",), return_scores=True)
    b = _run(other, methods=CHEAP, stages=("adaptive",), return_scores=True)
    choose_a = adaptive_choices(frame, a["_scores"], a["_folds"], FAST, z=1.0)
    choose_b = adaptive_choices(other, b["_scores"], b["_folds"], FAST, z=1.0)
    # 変えた行の結果は、確定の時刻(時間幅の後)まで、他の行の判断に使われない
    safe = frame.ts_ms < cut + horizon_ms
    assert np.array_equal(choose_a[safe], choose_b[safe])
    assert (choose_a >= 0).sum() > 0
    # 確定の後の行は、変えた結果を使って判断が変わる
    assert not np.array_equal(choose_a, choose_b)


# {"責務": {"test_registry": "手法を登録で差し替え・追加できる"}}
def test_custom_method_can_be_registered_and_used():
    registry = MethodRegistry()

    def make(frame):
        column = frame.names.index("ret_15")

        def fit(_frame, rows):
            def predict(rows_):
                return -frame.matrix[rows_, column]

            return predict

        return fit

    registry.register("mine", make)
    frame = synthetic_frame(seed=3, reversal=5.0)
    result = _run(frame, methods=("mine",), stages=("decile",), registry=registry)
    assert result["methods"]["used"] == ["mine"]
    assert result["decile"]["methods"]["mine"]["edge"]
    with pytest.raises(ValueError):
        _run(frame, methods=("nope",), registry=registry)


# {"責務": {"test_default": "標準の登録に、組み込み5手法と外部の8手法がある"}}
def test_default_registry_has_builtins_and_externals():
    names = default_registry().names()
    for name in ("reversal", "day_trend", "ridge_few", "ridge_all", "shallow_boost"):
        assert name in names
    assert len([name for name in names if name.startswith("ext:")]) == 8


# {"責務": {"test_skip": "必要な列がない手法は、理由つきで飛ばす"}}
def test_method_without_required_columns_is_skipped_with_a_reason():
    frame = synthetic_frame(seed=1)
    keep = [i for i, name in enumerate(frame.names) if name not in ("day_low", "day_open")]
    narrow = replace(frame, names=tuple(frame.names[i] for i in keep), matrix=frame.matrix[:, keep])
    result = _run(narrow, methods=("day_trend", "reversal"), stages=("decile",))
    assert result["methods"]["used"] == ["reversal"]
    assert "day_trend" in result["methods"]["skipped"]


# {"責務": {"test_keys": "試した数の鍵は、条件が同じなら重なり、条件が違えば別になる"}}
def test_trial_keys_are_stable_and_condition_dependent():
    frame = synthetic_frame(seed=1)
    first = planned_keys(frame, CHEAP, STAGES, FAST)
    again = planned_keys(frame, CHEAP, STAGES, FAST)
    assert first == again and len(set(first)) == len(first)
    other = planned_keys(frame, CHEAP, STAGES, replace(FAST, hl_days=30.0))
    assert set(other) != set(first)
    assert set(other) & set(first)
    result = _run(frame, stages=("ic",))
    assert result["trial_keys"] == trial_keys_for(frame, CHEAP, ("ic",), FAST)
    assert result["trial_count"] == len(result["trial_keys"]) == len(NAMES) + 24


# {"責務": {"test_prior": "記録済みの鍵は、同じなら増えず、違えば足される。補正のzが大きくなる"}}
def test_prior_keys_raise_the_trial_count_once():
    frame = synthetic_frame(seed=1)
    base = _run(frame, stages=("ic",))
    same = _run(frame, stages=("ic",), prior_keys=base["trial_keys"])
    assert same["trial_count"] == base["trial_count"]
    more = _run(frame, stages=("ic",), prior_keys=["diagnose|other|1"] * 3 + ["diagnose|x|2"])
    assert more["trial_count"] == base["trial_count"] + 2
    assert more["z"] > base["z"]


# {"責務": {"test_guard": "補正は設定のguardのαと方式で決まる"}}
def test_correction_follows_the_guard_config():
    frame = synthetic_frame(seed=1)
    bonferroni = _run(frame, stages=("ic",), guard=GuardConfig(correction="bonferroni"))
    deflated = _run(frame, stages=("ic",), guard=GuardConfig(correction="deflated"))
    assert bonferroni["z"] != deflated["z"]
    assert bonferroni["correction"] == "bonferroni"


# {"責務": {"test_short": "年や行が足りなければ、データ不足と書いて優位ありにしない"}}
def test_too_little_data_is_reported_not_judged():
    frame = synthetic_frame(seed=1, years=2, per_year=500)
    result = _run(frame, options=DiagnoseOptions())
    assert result["verdict"]["any_edge"] is False
    assert "データ不足" in result["decile"]["note"]
    assert "データ不足" in result["scene"]["note"]
    assert "データ不足" in result["adaptive"]["note"]
    assert all(not row["edge"] for row in result["ic"]["features"])


# {"責務": {"test_json": "結果はJSONにでき、表にできる"}}
def test_result_is_json_serializable_and_renders():
    result = _run(synthetic_frame(seed=3, reversal=5.0))
    text = json.dumps({key: value for key, value in result.items() if not key.startswith("_")})
    assert json.loads(text)["verdict"]["any_edge"] is True
    table = render(result)
    for word in ("ic", "decile", "scene", "adaptive", "reversal", "優位あり"):
        assert word in table
