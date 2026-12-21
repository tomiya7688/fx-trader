"""予想の精度の段階A(値の持ち方と足ごと)の道具のテスト。小さな合成データだけを使い、実データは読まない。"""

import datetime as dt

import numpy as np
import pytest

from fx_trader.predict import accuracy_stage_a as sa

DAY_MS = 86_400_000


def _ms(text: str) -> int:
    return int(dt.datetime.fromisoformat(text).replace(tzinfo=dt.UTC).timestamp() * 1000)


# {
#   "責務": {"_series": "日足の合成系列(前の変化が次の変化に効く)を作る"},
#   "処理": ["2012-01-01から日ごとの時刻を並べる", "次の変化 = phi*今の変化 + 雑音 で作る", "終値は変化を積み上げる"],
#   "引数": {"n": "本数", "phi": "自己回帰の係数", "seed": "乱数の種"},
#   "戻り値": {"close,t,r": "終値、足の終わりの時刻(ms)、対数の変化"}
# }
def _series(n=1500, phi=0.0, seed=0):
    rng = np.random.default_rng(seed)
    r = np.zeros(n)
    for i in range(1, n):
        r[i] = phi * r[i - 1] + rng.normal(0, 0.01)
    close = 100.0 * np.exp(np.cumsum(r))
    t = _ms("2012-01-01T00:00:00") + DAY_MS * np.arange(1, n + 1)
    return close, t, np.r_[np.nan, np.diff(np.log(close))]


# {
#   "責務": {"_lag_x": "判断の時刻に分かる遅れの変化だけの特徴を作る(テスト用)"},
#   "処理": ["特徴 = 直近の変化とその1つ前を、割る値は使わず生の値で並べる"],
#   "引数": {"r": "対数の変化"},
#   "戻り値": {"X": "(n,2)の配列。足の終わりまでに分かる値だけ"}
# }
def _lag_x(r):
    r1 = np.nan_to_num(r)
    r2 = np.r_[0.0, r1[:-1]]
    return np.c_[r1, r2]


def test_holdout_guard_raises_on_or_after_holdout():
    ok = np.array([_ms("2026-08-28T23:59:00")])
    sa.guard_period(ok, "fx")
    bad = np.array([_ms("2026-08-28T23:59:00"), _ms("2026-08-29T00:00:00")])
    with pytest.raises(sa.HoldoutError):
        sa.guard_period(bad, "fx")
    with pytest.raises(sa.HoldoutError):
        sa.guard_period(np.array([_ms("2027-01-01T00:00:00")]), "crypto")


def test_period_start_per_asset():
    assert sa.period_start_ms("fx") == _ms("2012-01-01T00:00:00")
    assert sa.period_start_ms("crypto") == _ms("2021-04-15T00:00:00")


def test_state_codes_bin2_bin3_bin7():
    r = np.array([0.0, 0.2, -0.2, 0.9, -0.9, 0.0])
    z = np.array([0.0, 0.2, -0.2, 0.9, -0.9, np.nan])
    assert list(sa.state_codes("bin2", r, z, np.empty(0))) == [-1, 1, 0, 1, 0, -1]
    assert list(sa.state_codes("bin3", r, z, np.empty(0))) == [1, 1, 1, 2, 0, -1]
    edges = np.array([1.0, 2.0])  # 小(<1)・中・大(>=2)
    zz = np.array([0.1, 0.7, -0.7, 1.5, -1.5, 2.5, -2.5])
    got = list(sa.state_codes("bin7", zz, zz, edges))
    assert got == [3, 4, 2, 5, 1, 6, 0]
    assert sa.n_states("bin7", edges) == 7
    assert sa.n_states("bin2", np.empty(0)) == 2


def test_fit_edges_uses_only_masked_rows():
    rng = np.random.default_rng(1)
    r = rng.normal(size=300)
    z = r.copy()
    mask = np.zeros(300, bool)
    mask[:200] = True
    e1 = sa.fit_edges("logret", r, z, mask)
    r2 = r.copy()
    r2[200:] = 99.0
    assert np.array_equal(e1, sa.fit_edges("logret", r2, r2, mask))
    b1 = sa.fit_edges("bin7", r, z, mask)
    assert len(b1) == 2 and b1[0] < b1[1]
    # 同じ値ばかりなら重複を除く
    flat = np.zeros(100)
    assert len(sa.fit_edges("logret", flat, flat, np.ones(100, bool))) == 1


def test_trailing_sigma_ignores_future():
    r = np.r_[np.nan, np.random.default_rng(2).normal(size=200)]
    s1 = sa.trailing_sigma(r, window=50, min_n=30)
    r2 = r.copy()
    r2[120:] = 50.0
    s2 = sa.trailing_sigma(r2, window=50, min_n=30)
    assert np.array_equal(s1[:120], s2[:120], equal_nan=True)
    assert np.isnan(s1[10])


def test_make_folds_purges_label_end_and_year_blocks():
    _, t, _ = _series(1200)
    folds = sa.make_folds(t, min_train=100)
    assert folds
    for f in folds:
        assert f["test_rows"].size > 0
        # 学習の行のラベルの終わり(次の足の終わり)は、テスト区間の始め以前
        assert np.all(t[f["train_rows"] + 1] <= f["test_start_ms"])
        assert np.all(t[f["test_rows"]] >= f["test_start_ms"])
        assert np.all(t[f["test_rows"]] < f["test_end_ms"])
        assert f["train_rows"].size >= 100
    # テスト区間は重ならず時間順
    starts = [f["test_start_ms"] for f in folds]
    assert starts == sorted(starts)


def test_no_lookahead_changing_later_bars_keeps_earlier_predictions():
    close, t, r = _series(1200, phi=0.3)
    base = sa.evaluate_class("bin3", close, t, _lag_x(r), min_train=150)
    k = 900
    close2 = close.copy()
    close2[k:] = close2[k:] * np.exp(np.random.default_rng(9).normal(0, 0.2, len(close) - k))
    r2 = np.r_[np.nan, np.diff(np.log(close2))]
    alt = sa.evaluate_class("bin3", close2, t, _lag_x(r2), min_train=150)
    keep_a = base["rows"] < k
    keep_b = alt["rows"] < k
    assert keep_a.sum() > 50
    assert np.array_equal(base["rows"][keep_a], alt["rows"][keep_b])
    # 予想そのものは、行k-1(ラベルが変えた足)まで同じ。真の区分の確率はラベルに依るので、k-1の手前まで比べる
    assert np.array_equal(base["pred"][keep_a], alt["pred"][keep_b])
    before = base["rows"] < k - 1
    assert np.allclose(base["p_true"][before], alt["p_true"][alt["rows"] < k - 1])
    assert np.array_equal(base["base_pred"]["ma"][keep_a], alt["base_pred"]["ma"][keep_b])
    assert np.array_equal(base["base_pred"]["persist"][keep_a], alt["base_pred"]["persist"][keep_b])


def test_evaluate_class_records_folds_and_beats_majority_on_predictable_series():
    close, t, r = _series(1600, phi=0.7, seed=3)
    res = sa.evaluate_class("bin2", close, t, _lag_x(r), min_train=150)
    assert res["folds"] and all("edges" in f and "train_n" in f for f in res["folds"])
    model_hit = res["hit"].mean()
    maj_hit = res["base_hit"]["majority"].mean()
    assert model_hit > maj_hit + 0.1
    assert set(res["base_hit"]) == {"majority", "persist", "ma"}
    assert res["logloss"].shape == res["hit"].shape
    assert res["pred"].shape == res["hit"].shape
    assert np.isfinite(res["logloss"]).all()


def test_evaluate_class_edges_use_train_only():
    close, t, r = _series(1200, phi=0.0, seed=4)
    res = sa.evaluate_class("logret", close, t, _lag_x(r), min_train=150)
    f = res["folds"][0]
    rt = r[1:]
    train = f["train_rows"]
    expect = np.unique(np.quantile(rt[train], np.linspace(0.1, 0.9, 9)))
    assert np.allclose(f["edges"], expect)


def test_evaluate_class_rejects_holdout_rows():
    close, t, r = _series(60)
    t = t.copy()
    t[-1] = _ms("2026-08-29T00:00:00")
    with pytest.raises(sa.HoldoutError):
        sa.evaluate_class("bin2", close, t, _lag_x(r), min_train=10)


def test_evaluate_level_returns_errors_and_direction():
    close, t, r = _series(1400, phi=0.5, seed=5)
    res = sa.evaluate_level(close, t, _lag_x(r), min_train=150)
    assert res["abs_err"].shape == res["rel_err"].shape
    assert set(res["base_rel_err"]) == {"persist", "ma"}
    assert set(res["base_hit"]) == {"majority", "persist", "ma"}
    assert (res["rel_err"] >= 0).all()


def test_judge_cell_insufficient_rows_is_recorded_not_tested():
    out = sa.judge_cell(
        t=np.arange(100) * DAY_MS, gain=np.ones(100), base_gains={"a": np.zeros(100)}, n_bars=299
    )
    assert out["status"] == "本数不足"
    assert out["p_discovery"] is None


def test_judge_cell_detects_better_and_not_equal():
    rng = np.random.default_rng(6)
    n = 800
    t = _ms("2020-01-01T00:00:00") + DAY_MS * np.arange(n)
    base = rng.binomial(1, 0.5, n).astype(float)
    better = rng.binomial(1, 0.65, n).astype(float)
    out = sa.judge_cell(t, better, {"x": base, "y": base}, n_bars=n)
    assert out["status"] == "検定"
    assert out["p_discovery"] < 0.05
    assert out["confirm_same_direction"] is True
    same = sa.judge_cell(t, base, {"x": base}, n_bars=n)
    assert same["p_discovery"] >= 0.05
    # 強い基準に負けるなら最大のp値(悪い方)を使う
    worse = sa.judge_cell(t, better, {"weak": base, "strong": better + 0.0}, n_bars=n)
    assert worse["p_discovery"] >= 0.05


def test_judge_cell_bootstrap_method_runs():
    rng = np.random.default_rng(7)
    n = 600
    t = _ms("2020-01-01T00:00:00") + DAY_MS * np.arange(n)
    out = sa.judge_cell(
        t, rng.binomial(1, 0.7, n).astype(float), {"b": rng.binomial(1, 0.5, n).astype(float)},
        n_bars=n, method="bootstrap", boot=300,
    )  # fmt: skip
    assert out["p_discovery"] < 0.05


def test_family_decision_pads_to_full_family_and_requires_direction():
    cells = [
        {"status": "検定", "p_discovery": 1e-9, "mean_diff_discovery": 0.1, "confirm_same_direction": True},
        {"status": "検定", "p_discovery": 1e-9, "mean_diff_discovery": 0.1, "confirm_same_direction": False},
        {"status": "検定", "p_discovery": 0.01, "mean_diff_discovery": 0.1, "confirm_same_direction": True},
        {"status": "本数不足", "p_discovery": None, "mean_diff_discovery": None, "confirm_same_direction": None},
    ]  # fmt: skip
    out = sa.family_decision(cells, n_family=3720, q=0.05)
    assert [c["passed"] for c in out["cells"]] == [True, False, False, False]
    assert out["n_family"] == 3720
    assert out["n_tested"] == 3 and out["n_insufficient"] == 1
    # 分母が小さいなら同じp値でも通る(分母の効きの確認)
    small = sa.family_decision(cells[:3], n_family=3, q=0.05)
    assert small["cells"][2]["passed"] is True
    with pytest.raises(ValueError):
        sa.family_decision(cells, n_family=2)


def test_predictor_count_is_3720():
    assert sa.REPS == ("bin2", "bin3", "bin7", "logret", "level")
    assert len(sa.FRAMES) == 12
    assert sa.predictor_count() == 31 * 12 * 10 == 3720
