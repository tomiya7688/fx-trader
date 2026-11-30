# {
#   "責務": {"test_guard_train": "学習の採用判定に、過学習の関門が結線されていることを検査する"}
# }
import numpy as np
import pytest
from pipeline_data import END_MS, MINUTES, price_bars, small_config

from fx_trader.predict import evaluate
from fx_trader.predict.evaluate import train
from fx_trader.storage import Store

pytestmark = pytest.mark.usefixtures("light_training")

# 関門の判定に必要なキー
GUARD_KEYS = {
    "interval_low_corrected",
    "beats_random",
    "positive_segments",
    "segment_loss",
    "no_concentration",
}


# {
#   "責務": {"run_train": "合成の価格で、指定の設定で学習する"},
#   "処理": ["保存先と模型のフォルダで、15分の学習を呼ぶ"],
#   "引数": {"db": "保存先", "root": "模型の保存先", "config": "予測の設定", "extra": "引数"},
#   "戻り値": {"records": "試行の内容"}
# }
def run_train(db, root, config, **extra):
    with Store(db) as store:
        return train(
            store,
            config,
            root,
            symbol="USD_JPY",
            horizon_min=15,
            source="fxcm",
            methods=["logistic"],
            now_ms=END_MS,
            progress=lambda message: None,
            **extra,
        )


# {
#   "責務": {"_force_base_adoption": "既存の基準を全部満たした扱いにして、関門だけの効きを見る"},
#   "処理": ["採用の基準の結果を、全部真に置き換える"],
#   "引数": {"monkeypatch": "差し替え"},
#   "戻り値": []
# }
def _force_base_adoption(monkeypatch):
    original = evaluate.meets_criteria
    monkeypatch.setattr(
        evaluate,
        "meets_criteria",
        lambda *args, **kwargs: {key: True for key in original(*args, **kwargs)},
    )


def test_train_records_the_guard_and_never_loosens(fx_db, tmp_path):
    records = run_train(fx_db, tmp_path / "models", small_config())
    assert records
    for record in records:
        results = record["results"]
        guard = results["guard"]
        assert GUARD_KEYS <= set(results["criteria"])
        assert set(guard["criteria"]) == GUARD_KEYS
        assert guard["trial_count"] >= len(records)
        assert guard["level"] == pytest.approx(1 - guard["alpha"] / guard["trial_count"])
        base = ("interval_low_positive", "win_days", "beats_baseline")
        # 採用は、既存の基準と関門の基準の全部の積
        assert record["adopted"] is all(
            results["criteria"][k] for k in results["criteria"] if k != "adopted"
        )
        # 他の基準で不採用の組は、乱数を計算しない
        if not all(results["criteria"][name] for name in base):
            assert guard["evaluated"]["beats_random"] is False
            assert record["adopted"] is False
        assert "beats_shuffle" not in results["criteria"]
        assert record["config"]["guard"]["shuffle_runs"] == 0


def test_trial_count_grows_with_each_new_setting(fx_db, tmp_path):
    first = run_train(fx_db, tmp_path / "models", small_config())
    second = run_train(fx_db, tmp_path / "models", small_config(edge_margin=1.5))
    again = run_train(fx_db, tmp_path / "models", small_config(edge_margin=1.5))
    before = first[0]["results"]["guard"]
    after = second[0]["results"]["guard"]
    assert after["trial_count"] > before["trial_count"]
    assert after["z"] > before["z"]
    # 同じ設定のやり直しは、試行数を増やさない
    assert again[0]["results"]["guard"]["trial_count"] == after["trial_count"]


def test_not_beating_random_is_not_adopted(fx_db, tmp_path, monkeypatch):
    _force_base_adoption(monkeypatch)

    # 乱数の分布を、どの版も超えられない高さにする
    class Dist:
        mean = np.full(300, 10.0)

        # {
        #   "責務": {"quantile": "とても高い点を返す"},
        #   "処理": ["固定の値を返す"],
        #   "引数": {"level": "水準"},
        #   "戻り値": {"value": "点"}
        # }
        def quantile(self, level):
            return 10.0

        # {
        #   "責務": {"rank": "最低の順位を返す"},
        #   "処理": ["0を返す"],
        #   "引数": {"value": "値"},
        #   "戻り値": {"share": "割合"}
        # }
        def rank(self, value):
            return 0.0

    monkeypatch.setattr(evaluate, "random_baseline", lambda *args, **kwargs: Dist())
    # 安定性などの関門も、満たす成績にそろえる
    monkeypatch.setattr(
        evaluate,
        "assess_guard",
        lambda daily, count, guard: _passing_guard(count, guard),
    )
    records = run_train(fx_db, tmp_path / "models", small_config())
    for record in records:
        results = record["results"]
        assert results["guard"]["evaluated"]["beats_random"] is True
        assert results["criteria"]["beats_random"] is False
        assert record["adopted"] is False


# {
#   "責務": {"_passing_guard": "乱数基準以外を満たす関門の結果を作る"},
#   "処理": ["基準を真にした結果を返す"],
#   "引数": {"count": "試行数", "guard": "関門の設定"},
#   "戻り値": {"guard": "関門の結果"}
# }
def _passing_guard(count, guard):
    return {
        "trial_count": count,
        "alpha": guard.alpha,
        "correction": guard.correction,
        "level": 1 - guard.alpha / count,
        "z": 2.0,
        "criteria": {
            "interval_low_corrected": True,
            "beats_random": False,
            "positive_segments": True,
            "segment_loss": True,
            "no_concentration": True,
        },
        "values": {},
        "evaluated": {"beats_random": False, "beats_shuffle": False},
    }


# {
#   "責務": {"_pass_guard": "関門の基準を全部満たした扱いにする"},
#   "処理": ["乱数基準まで真にした関門の結果を、成績に加えて基準を足す"],
#   "引数": {
#     "results": "成績", "data": "評価区間", "guard": "関門の設定", "count": "試行数",
#     "atr_multiple": "損切りの倍率"
#   },
#   "戻り値": []
# }
def _pass_guard(results, data, guard, count, atr_multiple):
    outcome = _passing_guard(count, guard)
    outcome["criteria"]["beats_random"] = True
    outcome["evaluated"]["beats_random"] = True
    results["guard"] = outcome
    results["criteria"] = evaluate.merge_criteria(results["criteria"], outcome)


# {
#   "責務": {"_shuffle_run": "関門を満たした扱いにして、シャッフル検定を行う学習の結果を返す"},
#   "処理": ["既存の基準と関門を全部真にして、指定の回数のシャッフルで学習する"],
#   "引数": {"db": "保存先", "root": "模型の保存先", "monkeypatch": "差し替え", "runs": "回数"},
#   "戻り値": {"records": "試行の内容"}
# }
def _shuffle_run(db, root, monkeypatch, runs):
    _force_base_adoption(monkeypatch)
    monkeypatch.setattr(evaluate, "_guarded", _pass_guard)
    return run_train(db, root, small_config(), shuffle_runs=runs)


def test_shuffle_is_off_by_default_and_on_by_argument(fx_db, tmp_path, monkeypatch):
    records = _shuffle_run(fx_db, tmp_path / "models", monkeypatch, 3)
    for record in records:
        results = record["results"]
        assert record["config"]["guard"]["shuffle_runs"] == 3
        assert "beats_shuffle" in results["criteria"]
        values = results["guard"]["values"]
        assert 0 < values["shuffle_runs"] <= 3
        assert record["adopted"] is all(
            value for key, value in results["criteria"].items() if key != "adopted"
        )
        assert record["adopted"] is results["criteria"]["beats_shuffle"]


def test_shuffle_keeps_a_learnable_relation(fx_db, tmp_path, monkeypatch):
    # 周期のある価格は、正解を並べ替えると当たらなくなるので、本物の成績が分布を超える
    records = _shuffle_run(fx_db, tmp_path / "models", monkeypatch, 3)
    assert all(record["results"]["criteria"]["beats_shuffle"] for record in records)


def test_shuffle_rejects_a_false_relation_in_random_prices(tmp_path, monkeypatch):
    # 価格が乱数だけの市場。既存の基準を満たした扱いにしても、偽の関係は採用されない
    db = tmp_path / "walk.sqlite3"
    with Store(db) as store:
        for seed, symbol in ((1, "USD_JPY"), (2, "EUR_JPY")):
            steps = np.random.default_rng(10 + seed).normal(0, 0.01, MINUTES)
            mid = 150.0 + np.cumsum(steps)
            for source, shift in (("fxcm", 0.0), ("gmo_fx", 0.003)):
                shifts = {"bid": shift - 0.01, "ask": shift + 0.01}
                store.upsert_bars(price_bars(source, symbol, mid, shifts))
    records = _shuffle_run(db, tmp_path / "models", monkeypatch, 6)
    assert records
    assert all("beats_shuffle" in record["results"]["criteria"] for record in records)
    assert not any(record["adopted"] for record in records)
