# 60分予測の外れの分解部品(error_decomp)と改善案の歩進(improved_walk)のテスト
import numpy as np
import pandas as pd

from fx_trader.predict import error_decomp as ED
from fx_trader.predict.improved_walk import Variant, sample_weights, walk_variants

BAR = 300_000
DAY = 86_400_000


def _rows(n=6000, seed=0):
    rng = np.random.default_rng(seed)
    t = 1_600_000_000_000 + np.arange(n) * BAR
    y = rng.normal(0, 0.002, n)
    # スコアは結果と弱く相関(当たりが自信と合う)
    s = 0.3 * np.sign(y) * np.abs(rng.normal(0, 0.1, n)) + rng.normal(0, 0.1, n)
    sym = np.array(["A", "B"])[np.arange(n) % 2]
    return s, y, t, sym


def test_trade_frame_uses_only_trailing_threshold_and_cost():
    s, y, t, sym = _rows()
    df = ED.trade_frame(s, y, t, sym, 0.1, 2.0, 12)
    assert len(df) > 0
    # 費用後は総損益から費用を引いた値
    assert np.allclose(df["net"], df["gross"] - 2.0)
    # 直前の履歴(200行)が無い最初の行は取引にならない
    assert df["t"].min() >= t[0] + 200 * BAR
    assert set(df["hour"]).issubset(set(range(24)))
    assert set(df["dow"]).issubset(set(range(7)))


def test_trade_frame_conf_overrides_selection_but_not_direction():
    s, y, t, sym = _rows()
    conf = np.abs(s) * 0 + 1.0
    df = ED.trade_frame(s, y, t, sym, 0.5, 0.0, 12, conf=conf)
    # 自信が全部同じなら、向きはスコアの符号のまま
    assert (df["dir"].isin([-1.0, 1.0])).all()
    assert np.allclose(df["gross"], df["dir"] * y[np.isin(t, df["t"])] * 1e4)


def test_slice_table_counts_add_up():
    s, y, t, sym = _rows()
    df = ED.trade_frame(s, y, t, sym, 0.2, 1.0, 12)
    tab = ED.slice_table(df, "sym")
    assert tab["n"].sum() == len(df)
    assert set(tab.index) == {"A", "B"}


def test_vol_bucket_gives_three_equal_groups_per_symbol():
    rng = np.random.default_rng(1)
    vol = rng.uniform(1, 2, 3000)
    sym = np.array(["A", "B", "C"])[np.arange(3000) % 3]
    b = ED.vol_bucket(vol, sym)
    for k in ("1低", "2中", "3高"):
        assert abs((b == k).mean() - 1 / 3) < 0.02


def test_calibration_is_near_ideal_for_calibrated_scores():
    rng = np.random.default_rng(2)
    n = 200_000
    p = rng.uniform(0.3, 0.7, n)
    y = np.where(rng.uniform(size=n) < p, 1.0, -1.0)
    tab, slope, ece = ED.calibration_deciles(p - 0.5, y)
    assert len(tab) == 10
    assert abs(slope - 1.0) < 0.1
    assert ece < 0.01


def test_confidence_decile_rho_is_high_when_confidence_matches_accuracy():
    rng = np.random.default_rng(3)
    n = 100_000
    conf = rng.uniform(0, 1, n)
    sign = np.where(rng.uniform(size=n) < 0.5 + 0.2 * conf, 1.0, -1.0)
    s = conf * 0.5
    y = sign * 0.001
    tab, rho = ED.confidence_decile_table(s, y, 0.0)
    assert rho > 0.9
    assert tab["acc"].iloc[-1] > tab["acc"].iloc[0]


def test_error_overlap_detects_identical_models():
    rng = np.random.default_rng(4)
    y = rng.normal(size=5000)
    a = y + rng.normal(size=5000)
    corr, all_wrong, indep, n = ED.error_overlap(
        {"a": a, "b": a.copy(), "c": rng.normal(size=5000)}, y
    )
    assert n == 5000
    assert corr.loc["a", "b"] > 0.99
    # 同一の模型を含むので、全部が外す割合は独立の仮定より大きい
    assert all_wrong > indep


def test_window_stats_wilson_and_windows():
    daily = pd.Series(np.r_[np.full(100, 1.0), np.full(50, -1.0)], index=np.arange(150))
    ws = ED.window_stats(daily)
    assert ws["全期間"]["win"] == 100 / 150
    assert 0 < ws["全期間"]["wilson"] < ws["全期間"]["win"]
    assert ws["90"]["days"] == 90
    # 直近90日は負けの50日を含む
    assert ws["90"]["win"] < ws["全期間"]["win"]


def test_window_stats_reports_negative_skew_for_small_wins_big_losses():
    d = pd.Series(np.r_[np.full(60, 1.0), np.full(40, -1.7)], index=np.arange(100))
    ws = ED.window_stats(d)
    assert ws["全期間"]["win"] == 0.6
    assert ws["全期間"]["mean"] < 0
    assert ws["全期間"]["median"] > 0


def test_feature_contrib_finds_the_informative_feature():
    rng = np.random.default_rng(5)
    n = 30_000
    t = 1_600_000_000_000 + np.arange(n) * 3_600_000 * 2
    x = rng.normal(size=(n, 3))
    y = -0.3 * x[:, 0] + rng.normal(size=n)
    sym = np.array(["A"] * n)
    tab = ED.feature_contrib(x, y, t, sym, ["f0", "f1", "f2"])
    assert tab.index[0] == "f0"
    assert tab.loc["f0", "ic"] < 0


def test_sample_weights_decay_and_payoff():
    t = np.array([0, 90 * DAY, 180 * DAY], dtype=np.int64)
    z = np.array([1.0, 1.0, 1.0])
    w = sample_weights(t, z, 180 * DAY, Variant("x", half_life_days=90))
    assert abs(w.mean() - 1.0) < 1e-9
    # 半減期ごとに半分
    assert abs(w[0] / w[1] - 0.5) < 1e-9 and abs(w[1] / w[2] - 0.5) < 1e-9
    wp = sample_weights(t, np.array([0.0, 1.0, 5.0]), 0, Variant("p", payoff_weight=True))
    # 値幅の重みには下限0.2と上限3がある
    assert abs(wp[2] / wp[0] - 15.0) < 1e-9


def test_walk_variants_is_walk_forward_and_fills_only_test_quarters():
    n = 40_000
    rng = np.random.default_rng(6)
    t = 1_500_000_000_000 + np.arange(n) * 3_600_000 * 3
    x = rng.normal(size=(n, 4))
    z = -0.2 * x[:, 0] + rng.normal(size=n)
    y = z * 0.001
    out = walk_variants(x, y, z, t, 12, [Variant("base", cap=4000)], q_skip=3)
    p, ev = out["base"]
    assert np.isfinite(p).any() and np.isnan(p[:100]).all()
    # 学習した特徴の向き(負)が出る
    ok = np.isfinite(p)
    assert np.corrcoef(p[ok], x[ok, 0])[0, 1] < -0.5
    assert np.isfinite(ev[ok]).all()


def test_vol_target_uses_only_past_days_and_caps_scale():
    from fx_trader.predict.stream_sizing import vol_target

    rng = np.random.default_rng(7)
    d = pd.Series(rng.normal(1.0, 5.0, 300), index=np.arange(300))
    d.iloc[150] = 500.0
    scaled, scale = vol_target(d, lookback=60, min_days=20, cap=3.0)
    assert scale.max() <= 3.0 + 1e-12
    # 量が決まらない最初の20日は除かれる
    assert scaled.index.min() == 20
    # 巨大な日の当日の量は、その日の損益を見ずに決まる(前日までの窓だけ)
    d2 = d.copy()
    d2.iloc[150] = -500.0
    _, scale2 = vol_target(d2, lookback=60, min_days=20, cap=3.0)
    assert np.isclose(scale.loc[150], scale2.loc[150])
    # 巨大な日の後は荒さが上がるので、量が下がる
    assert scale.loc[151] < scale.loc[149]


def test_vol_target_scale_ignores_later_days():
    # {
    #   "責務": "後の日の損益を書き換えても、判断の時点より前の量が変わらないことを確かめる",
    #   "処理": ["同じ損益の流れの後半だけ桁の違う値に変え、前半の量を比べる"],
    #   "引数": [],
    #   "戻り値": []
    # }
    from fx_trader.predict.stream_sizing import vol_target

    rng = np.random.default_rng(11)
    d = pd.Series(rng.normal(1.0, 5.0, 300), index=np.arange(300))
    _, scale = vol_target(d, lookback=60, min_days=20, cap=3.0)
    later = d.copy()
    later.iloc[200:] = later.iloc[200:] * 40.0
    _, scale_later = vol_target(later, lookback=60, min_days=20, cap=3.0)
    early = scale.loc[:199]
    assert np.allclose(early.values, scale_later.loc[:199].values, rtol=0, atol=0)
