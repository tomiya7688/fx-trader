# ruff: noqa: E501
# 分析ツールのテスト: 合成データで、既知の答えと一致することを確かめる
import argparse
import json

import numpy as np
import pytest

from fx_trader.analysis import command, daily, errors, measures, methods, pnl, robust, scenes
from fx_trader.analysis.core import (
    DAY_MS,
    HOUR_MS,
    bonferroni_z,
    cluster_t,
    day_index,
    drawdown,
    jst_parts,
    ranks,
    wilson,
)
from fx_trader.analysis.data import (
    PredSet,
    event_offset_min,
    load_pred_npz,
    load_trades_csv,
    make_trades,
    preds_to_trades,
)
from fx_trader.analysis.report import Options, analyze_pred, analyze_trades, sanitize

# 2025-01-06 00:00 UTC は日本時間で月曜の9:00
T0 = 1_736_121_600_000


def _trades(ts, net, method=None, sym=None, **kw):
    return make_trades(
        np.asarray(ts, dtype=np.int64),
        net=np.asarray(net, dtype=float),
        method=method,
        sym=sym,
        **kw,
    )


def test_day_boundary_and_jst_parts():
    base = 20000 * DAY_MS
    assert day_index(base + 21 * HOUR_MS + 59 * 60_000) + 1 == day_index(base + 22 * HOUR_MS)
    p = jst_parts(np.array([T0]))
    assert (p["hour"][0], p["dow"][0], p["month"][0], p["year"][0]) == (9, 0, 1, 2025)


def test_wilson_known_value():
    lo, hi = wilson(8, 10)
    assert lo == pytest.approx(0.4902, abs=1e-3)
    assert hi == pytest.approx(0.9433, abs=1e-3)


def test_ranks_average_ties():
    assert ranks([10, 20, 20, 30]).tolist() == [1.0, 2.5, 2.5, 4.0]


def test_cluster_t_reduces_to_classic_t_when_all_clusters_distinct():
    x = np.array([1.0, 2.0, 4.0, 7.0, 3.0])
    r = cluster_t(x, np.arange(5))
    assert r["t"] == pytest.approx(x.mean() / (x.std(ddof=1) / np.sqrt(5)))


def test_calibration_perfect_and_overconfident():
    ps = np.linspace(0.05, 0.95, 10)
    n = 4000
    p = np.repeat(ps, n)
    # 実際の率が予測と一致: ECEは0、Brierは mean p(1-p)、傾きは1
    o = np.concatenate([(np.arange(n) < round(q * n)).astype(float) for q in ps])
    c = measures.calibration(p, o)
    assert c["ece"] == pytest.approx(0.0, abs=1e-3)
    assert c["brier"] == pytest.approx(float((ps * (1 - ps)).mean()), abs=1e-3)
    assert c["slope"] == pytest.approx(1.0, abs=0.02)
    assert len(c["deciles"]) == 10
    # 実際の率が logit の半分の傾きの過信: 傾き0.5、ECEは |実際-予測| の平均
    true = 1 / (1 + np.exp(-0.5 * np.log(ps / (1 - ps))))
    o2 = np.concatenate([(np.arange(n) < round(q * n)).astype(float) for q in true])
    c2 = measures.calibration(p, o2)
    assert c2["slope"] == pytest.approx(0.5, abs=0.03)
    assert c2["ece"] == pytest.approx(float(np.abs(true - ps).mean()), abs=2e-3)


def test_accuracy_by_coverage_known():
    conf = np.arange(1, 101, dtype=float)
    correct = (conf > 90).astype(float)  # 上位10%だけ全部当たり
    rows = {r["coverage"]: r for r in measures.accuracy_by_coverage(conf, correct)}
    assert rows[0.1]["accuracy"] == 1.0 and rows[0.1]["n"] == 10
    assert rows[0.2]["accuracy"] == pytest.approx(0.5)
    assert rows[1.0]["accuracy"] == pytest.approx(0.1)
    assert rows[0.02]["n"] == 2


def test_information_coefficient_and_decay():
    rng = np.random.default_rng(1)
    p = 0.5 + rng.uniform(-0.2, 0.2, 500)
    assert measures.information_coefficient(p, p - 0.5)["ic"] == pytest.approx(1.0)
    assert measures.information_coefficient(p, np.exp(p))["rank_ic"] == pytest.approx(1.0)
    assert measures.information_coefficient(p, -p)["rank_ic"] == pytest.approx(-1.0)
    # y[i] = p[i-2] なら、2行遅れの順位ICだけが1になる
    y = np.concatenate([[0.1, 0.2], p[:-2] - 0.5])
    s = np.array(["A"] * 500)
    dec = {d["lag_rows"]: d["rank_ic"] for d in measures.ic_decay(p, y, s, 1_800_000, lags=(0, 2))}
    assert dec[2] == pytest.approx(1.0)
    assert abs(dec[0]) < 0.2


def test_pnl_summary_known_values():
    d = pnl.pnl_summary([10, -5, 10, -5, 10], np.arange(5))
    assert d["mean"] == pytest.approx(4.0)
    assert d["win_rate"] == pytest.approx(0.6)
    assert (d["avg_win"], d["avg_loss"]) == (10.0, 5.0)
    assert d["win_loss_ratio"] == pytest.approx(2.0)
    assert d["profit_factor"] == pytest.approx(3.0)
    assert d["breakeven_win_rate"] == pytest.approx(1 / 3)
    assert d["median"] == 10.0


def test_pnl_distribution_moments():
    x = np.array([-1.0, 0.0, 0.0, 1.0] * 50)
    d = pnl.pnl_summary(x, np.arange(len(x)))
    assert d["skew"] == pytest.approx(0.0, abs=1e-9)
    assert d["excess_kurtosis"] == pytest.approx(-1.0, abs=1e-9)  # P(0)=1/2, P(±1)=1/4 で尖度2
    assert d["quantiles"]["p50"] == 0.0


def test_cost_and_lag_sensitivity():
    cs = pnl.cost_sensitivity([10.0] * 4, [2.0] * 4, mults=(1.0, 1.5, 2.0))
    assert [r["mean"] for r in cs["rows"]] == [8.0, 7.0, 6.0]
    assert cs["breakeven_mult"] == pytest.approx(5.0)
    assert pnl.cost_sensitivity([np.nan], [np.nan]) is None
    rows = pnl.lag_sensitivity([1, 1, 3, 3], [4.0, 6.0, 1.0, 3.0], [0, 1, 2, 3])
    assert [(r["lag"], r["mean"]) for r in rows] == [(1.0, 5.0), (3.0, 2.0)]


def test_mae_mfe_known():
    m = pnl.mae_mfe([-3.0, 5.0], [2.0, 8.0], [1.0, 2.0])
    assert (m["mae_mean"], m["mae_max"], m["mfe_mean"], m["mfe_max"]) == (4.0, 5.0, 5.0, 8.0)
    assert m["giveback_mean"] == pytest.approx(3.5)
    assert pnl.mae_mfe([np.nan], [np.nan], [1.0]) is None


def _scene_trades():
    # 日本時間9時台は平均+10、15時台は平均-10、12時台は平均0(各60日、標準偏差5の雑音)
    rng = np.random.default_rng(0)
    ts, net = [], []
    for hour, mu in ((9, 10.0), (12, 0.0), (15, -10.0)):
        for d in range(60):
            ts.append(T0 + d * DAY_MS + (hour - 9) * HOUR_MS)
            net.append(mu + rng.normal(0, 5))
    return _trades(ts, net)


def test_scene_hours_known_means_and_significance():
    rep = scenes.scene_report(_scene_trades(), min_n=30)
    rows = {r["label"]: r for r in rep["families"]["時間帯(日本時間)"]}
    assert rows["09時"]["mean"] == pytest.approx(10.0, abs=1.5)
    assert rows["15時"]["mean"] == pytest.approx(-10.0, abs=1.5)
    assert rows["09時"]["n"] == 60
    assert rows["09時"]["significant"] and rows["15時"]["significant"]
    assert not rows["12時"]["significant"]
    assert rep["strongest"][0]["label"] in ("09時", "15時")
    # 補正p = p × 検定した数(上限1)
    assert rows["12時"]["p_family"] == pytest.approx(min(1.0, rows["12時"]["p"] * 3))
    # 全部が同じ曜日のはずがない(60日連続): 月曜の件数は 9/60 の倍数
    assert sum(r["n"] for r in rep["families"]["曜日"]) == 180


def test_scene_vol_terciles_and_event_windows():
    n = 90
    ts = T0 + np.arange(n) * HOUR_MS
    net = np.where(np.arange(n) < 30, 5.0, -5.0)
    tr = _trades(
        ts,
        net,
        extra={"vol": np.arange(n, dtype=float), "event_min": np.tile([-30.0, 30.0, 500.0], 30)},
    )
    rep = scenes.scene_report(tr, min_n=5)
    vol = {r["label"]: r for r in rep["families"]["値動きの水準"]}
    assert vol["低ボラ"]["mean"] == 5.0 and vol["高ボラ"]["mean"] == -5.0
    ev = {r["label"]: r["n"] for r in rep["families"]["イベント前後"]}
    assert ev == {"イベント前": 30, "イベント後": 30, "イベントから遠い": 30}


def test_event_offset_signed_minutes():
    ev = np.array([T0, T0 + 10 * HOUR_MS])
    off = event_offset_min(np.array([T0 - 600_000, T0 + 1_200_000, T0 + 9 * HOUR_MS]), ev)
    assert off.tolist() == [-10.0, 20.0, -60.0]


def test_drawdown_known():
    dd = drawdown([1, 2, 3, 4, 5], [5, -3, -4, 2, 10])
    assert dd["depth"] == 7.0
    assert dd["recovery_days"] == 2 and dd["duration_days"] == 4
    assert drawdown([1, 2], [3, -1])["recovery_days"] is None
    assert drawdown([1, 2], [3, 4])["depth"] == 0.0


def test_daily_report_known():
    pnl_d = np.array([10, -5, 10, 10, -5, 10, 10, -5, 10, 10, -5, 10], dtype=float)
    d = daily.daily_report(np.arange(len(pnl_d)), pnl_d, runs=200)
    assert d["win_rate"] == pytest.approx(8 / 12)
    assert d["win_wilson"][0] == pytest.approx(wilson(8, 12)[0])
    assert d["mean"] == pytest.approx(pnl_d.mean())
    assert d["sharpe"] == pytest.approx(pnl_d.mean() / pnl_d.std(ddof=1))
    assert d["worst_days"][0]["pnl"] == -5.0
    alt = daily.autocorr(np.array([1.0, -1.0] * 20))
    assert alt[1] == pytest.approx(-1.0, abs=0.06) and alt[2] == pytest.approx(1.0, abs=0.06)


def test_daily_series_groups_by_7am_jst():
    # 日本時間6:59と7:00は別の取引日
    t = np.array([T0 - 2 * HOUR_MS - 60_000, T0 - 2 * HOUR_MS])
    keys, sums, cnt = daily.daily_series(t, [1.0, 2.0])
    assert len(keys) == 2 and sums.tolist() == [1.0, 2.0]


def test_loss_streaks_known():
    r = errors.loss_streaks(np.arange(8), [-1, -1, 1, -1, 1, -1, -1, -1])
    assert r["streak_count"] == {1: 1, 2: 1, 3: 1}
    assert r["max_streak"] == 3 and r["loss_rate"] == pytest.approx(6 / 8)


def test_confident_misses_lifts_concentrated_hour():
    # 自信が高いのに外れた取引は、全部が日本時間3時台
    n = 400
    hour = np.where(np.arange(n) < 40, 3, 12)
    ts = T0 + (np.arange(n) % 60) * DAY_MS + (hour - 9) * HOUR_MS
    conf = np.where(np.arange(n) < 40, 0.9, 0.55)
    gross = np.where(np.arange(n) < 40, -10.0, 5.0)
    tr = _trades(ts, gross - 1, gross=gross, cost=np.ones(n), conf=conf)
    r = errors.confident_misses(tr, top_frac=0.1)
    assert r["n_misses"] == 40 and r["miss_rate"] == 1.0
    top = r["lifts"][0]
    assert (top["family"], top["label"]) == ("時間帯(日本時間)", "03時")
    assert top["lift"] == pytest.approx(10.0)


def test_loss_concentration_shares():
    # 20日。1日だけ-100、残りは-1と+3
    d = np.arange(20)
    net = np.where(d == 5, -100.0, np.where(d % 2 == 0, -1.0, 3.0))
    tr = _trades(T0 + d * DAY_MS, net)
    r = errors.loss_concentration(tr)
    loss_total = -100.0 - 1.0 * 9  # 偶数日(5を除く)は10日のうち9日で-1... 5は奇数日
    loss_total = -100.0 + -10.0
    assert r["total_loss"] == pytest.approx(loss_total)
    assert r["top5pct_days_share"] == pytest.approx(100.0 / 110.0)
    assert r["worst_days"][0]["pnl"] == -100.0


def _method_trades():
    rng = np.random.default_rng(3)
    a = rng.normal(2, 5, 120)
    days = np.arange(120)
    rows = {"A": a, "B": 2 * a, "C": -a, "D": rng.normal(0, 5, 120)}
    ts = np.concatenate([T0 + days * DAY_MS] * 4)
    net = np.concatenate(list(rows.values()))
    meth = np.repeat(list(rows), 120)
    return _trades(ts, net, method=meth), rows


def test_method_correlation_matrix_known():
    tr, _ = _method_trades()
    names, _, P, A, E = methods.daily_matrix(tr)
    C = methods.pairwise_corr(P, A)
    i = {n: k for k, n in enumerate(names)}
    assert C[i["A"], i["B"]] == pytest.approx(1.0)
    assert C[i["A"], i["C"]] == pytest.approx(-1.0)
    assert abs(C[i["A"], i["D"]]) < 0.3
    assert np.allclose(C, C.T, equal_nan=True)
    # 誤りの率(その日の負け取引の割合)も、AとBでは同じ日に外れる
    CE = methods.pairwise_corr(E, A)
    assert CE[i["A"], i["B"]] == pytest.approx(1.0)


def test_effective_n_known():
    assert methods.effective_n(np.eye(5))["effective_n"] == pytest.approx(5.0)
    c = np.full((4, 4), 0.5)
    np.fill_diagonal(c, 1.0)
    e = methods.effective_n(c)
    assert e["effective_n"] == pytest.approx(4 / (1 + 3 * 0.5))
    assert e["limit_inf"] == pytest.approx(2.0)
    full = np.ones((3, 3))
    assert methods.effective_n(full)["effective_n"] == pytest.approx(1.0)


def test_greedy_prefers_stronger_and_marginal_sign():
    rng = np.random.default_rng(5)
    n = 200
    strong = rng.normal(3, 3, n)  # 日勝率が高い
    noise = rng.normal(0, 3, n)
    ts = np.concatenate([T0 + np.arange(n) * DAY_MS] * 2)
    tr = _trades(ts, np.concatenate([strong, noise]), method=np.repeat(["strong", "noise"], n))
    names, _, P, A, _ = methods.daily_matrix(tr)
    chosen, steps = methods.greedy_select(P, A, names)
    assert steps[0]["added"] == "strong"
    mg = methods.marginal_contribution(P, A, names)
    assert mg["rows"][0]["method"] == "strong"
    rep = methods.methods_report(tr, min_days=20)
    assert rep["eff_pnl"]["n"] == 2 and rep["greedy"][0]["added"] == "strong"


def test_robust_halves_periods_and_bonferroni():
    n = 400
    ts = T0 + np.arange(n) * (DAY_MS // 2)
    net = np.where(np.arange(n) < 200, 3.0, -3.0) + np.where(np.arange(n) % 2, 1, -1) * 0.5
    tr = _trades(ts, net)
    h = robust.split_halves(tr)
    assert h["first"]["mean"] > 0 > h["second"]["mean"] and not h["same_sign"]
    assert robust.bonferroni_check(3.0, 10)["required_z"] == pytest.approx(bonferroni_z(0.05, 10))
    assert bonferroni_z(0.05, 10) == pytest.approx(2.5758, abs=1e-3)
    assert robust.bonferroni_check(3.0, 100)["passes"] is False
    assert robust.bonferroni_check(3.0, 10)["passes"] is True
    per = robust.by_period(tr, min_n=5)
    assert per["pooled_mean"] == pytest.approx(float(net.mean()))
    assert len(per["years"]) >= 1 and len(per["quarters"]) >= 1


def test_sign_flip_detects_edge_but_not_noise():
    rng = np.random.default_rng(2)
    d = np.arange(200)
    assert robust.sign_flip_test(d, rng.normal(1, 2, 200))["p_value"] < 0.01
    assert robust.sign_flip_test(d, rng.normal(0, 2, 200), seed=1)["p_value"] > 0.05


def _pred_set(n=6000, signal=True, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.normal(0, 0.002, n)
    p = np.clip(0.5 + (np.sign(y) * 0.05 if signal else rng.uniform(-0.05, 0.05, n)), 0.01, 0.99)
    t = T0 + np.arange(n, dtype=np.int64) * 1_800_000
    return PredSet("m", p, y, t, np.array(["X"] * n), 1_800_000)


def test_label_shift_control_kills_a_real_signal():
    ps = _pred_set()
    rows = {r["shift"]: r for r in robust.label_shift(ps, 0.2, 0.0)}
    assert rows[0]["accuracy"] == 1.0 and rows[0]["rank_ic"] > 0.7
    assert abs(rows[100]["accuracy"] - 0.5) < 0.06
    assert abs(rows[100]["rank_ic"]) < 0.1


def test_analyze_pred_end_to_end_and_json():
    ps = _pred_set()
    opt = Options(coverage=0.2, cost_bp=1.0, horizon_min=60.0, runs=50)
    r = analyze_pred(ps, opt)
    assert r["pred"]["accuracy"][0]["accuracy"] == 1.0
    assert r["pred"]["calibration"]["n"] == 6000
    assert r["trades"]["n"] == pytest.approx(1200, abs=2)
    assert r["trades"]["pnl"]["mean"] > 0
    json.dumps(sanitize(r))  # nan/numpy があっても落ちない


def test_preds_to_trades_cost_and_direction():
    ps = _pred_set(signal=True)
    tr = preds_to_trades(ps, 1.0, 2.0, 60.0)
    assert np.allclose(tr.gross - tr.cost, tr.net)
    assert (tr.gross >= 0).all()  # 完全な予測は常に費用前で当たる
    assert set(tr.extra) >= {"vol", "trend"}


def test_csv_loaders_trades_daily_and_npz(tmp_path):
    f = tmp_path / "t.csv"
    f.write_text("sym,lag,ts_s,pnl_bp\nBTC,1,1748742907,6.5\nBTC,3,1748742907,4.0\n")
    tr = load_trades_csv(f)
    assert len(tr) == 2 and tr.lag.tolist() == [1.0, 3.0] and tr.net[0] == 6.5
    assert tr.ts_ms[0] == 1748742907000
    g = tmp_path / "g.csv"
    g.write_text(
        "side,gross_bp,cost_bp,ts_ms,p_up\nbuy,10,2,1736121600000,0.7\nsell,-5,2,1736121600000,0.4\n"
    )
    t2 = load_trades_csv(g)
    assert t2.net.tolist() == [8.0, -7.0] and t2.conf.tolist() == pytest.approx([0.7, 0.6])
    s = tmp_path / "s.csv"
    s.write_text("stream,group,day,pnl_bp,trades\nfx:USD,fx,19000,3.0,2\nfx:USD,fx,19001,-1.0,1\n")
    t3 = load_trades_csv(s)
    assert not t3.time_resolved and day_index(t3.ts_ms).tolist() == [19000, 19001]
    bad = tmp_path / "b.csv"
    bad.write_text("x,y\n1,2\n")
    with pytest.raises(ValueError):
        load_trades_csv(bad)
    ps = _pred_set(n=50)
    ps.p[3] = np.nan
    np.savez(tmp_path / "p_12.npz", Y=ps.y, T=ps.t, S=ps.s, logit=ps.p, gbm=ps.p)
    sets = load_pred_npz(tmp_path / "p_12.npz")
    assert [x.name for x in sets] == ["logit", "gbm"] and len(sets[0].p) == 49


def test_command_runs_text_and_json(tmp_path, capsys):
    ps = _pred_set(n=3000)
    np.savez(tmp_path / "p_12.npz", Y=ps.y, T=ps.t, S=ps.s, logit=ps.p)
    parser = argparse.ArgumentParser()
    command.add_arguments(parser)
    out_json = tmp_path / "o.json"
    assert (
        command.run(
            parser.parse_args(["--pred", str(tmp_path / "p_12.npz"), "--json-out", str(out_json)])
        )
        == 0
    )
    text = capsys.readouterr().out
    assert "較正" in text and "日単位" in text
    assert "logit" in json.loads(out_json.read_text(encoding="utf-8"))
    assert command.run(parser.parse_args([])) == 2
    capsys.readouterr()
    f = tmp_path / "t.csv"
    f.write_text(
        "sym,ts_s,pnl_bp\n"
        + "\n".join(f"A,{1748742907 + i * 40000},{(-1) ** i * 3 + 1}" for i in range(80))
    )
    capsys.readouterr()
    assert command.run(parser.parse_args(["--trades", str(f), "--json"])) == 0
    assert json.loads(capsys.readouterr().out)["n"] == 80


def test_analyze_trades_handles_tiny_input():
    tr = _trades([T0], [1.0])
    r = analyze_trades(tr, Options(runs=10))
    assert r["n"] == 1
