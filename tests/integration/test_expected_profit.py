# 期待損益の層のテスト: 費用の控除・区間による金額・最小注文の配り直し・未来を使わないこと・較正
from dataclasses import replace

import numpy as np

from fx_trader.integration.combiner import Policy, run_combiner
from fx_trader.integration.expected_profit import (
    CostModel,
    attach_costs,
    forecast_window,
    plan_orders,
    realloc_min_order,
    size_fraction,
    symbol_of,
    yen_days,
)
from fx_trader.integration.expected_profit_eval import (
    calibration_summary,
    compare_arms,
    expected_profit_review,
    forecast_all,
    quarterly_refit,
    trade_level_study,
)
from fx_trader.integration.review import format_review, review_run
from fx_trader.integration.streams import Stream, build_book


def _book(n_days=120, seed=0, means=(60.0, 40.0, -20.0), names=("BTC_a", "SOL_b", "XRP_c")):
    rng = np.random.default_rng(seed)
    days = np.arange(20000, 20000 + n_days)
    streams = []
    for nm, m in zip(names, means, strict=True):
        trades = np.full(n_days, 5)
        streams.append(Stream(nm, nm, days, rng.normal(m, 30.0, n_days), trades))
    return build_book(streams)


def test_symbol_of_and_per_trade_cost():
    assert symbol_of("BTC_flow_x") == "BTC" and symbol_of("mm:P:DOGE") == "DOGE"
    assert symbol_of("EURUSD_x") is None and symbol_of("TESTBTCX") is None
    m = CostModel()
    assert m.per_trade_bp("BTC") == 1.0  # 手数料0 + 滑り1bp(スプレッドは損益に含む)
    assert m.per_trade_bp("SOL") == 7.0  # 往復の手数料6bp + 滑り1bp
    assert m.per_trade_bp(None) == 0.0
    assert CostModel(spread_included=False).per_trade_bp("BTC") == 1.0 + 2.7
    assert CostModel(scale=2.0).per_trade_bp("SOL") == 14.0


def test_attach_costs_subtracts_trades_times_cost_only_on_active_days():
    b = _book()
    net = attach_costs(b, CostModel())
    j = net.names.index("SOL_b")
    assert np.allclose(net.pnl[:, j], b.pnl[:, j] - 5 * 7.0)
    # 取引の無い日は0のまま
    b2 = replace(b, active=np.zeros_like(b.active))
    assert np.all(attach_costs(b2, CostModel()).pnl == 0)
    # 名前で対象を絞る
    only = attach_costs(b, CostModel(), names={"SOL_b"})
    assert np.allclose(only.pnl[:, 0], b.pnl[:, 0])


def test_size_fraction_skip_shrink_full():
    # 小さい期待損益は見送り、下限が正なら満額、下限が負なら縮める
    f = size_fraction(
        mu=[1.0, 10.0, 10.0, -5.0],
        lower=[-9.0, 5.0, -10.0, -20.0],
        exp_cost=[10.0, 10.0, 10.0, 0.0],
    )
    assert f[0] == 0.0  # 期待1 <= 費用10×0.25
    assert f[1] == 1.0
    assert 0.0 < f[2] < 1.0 and abs(f[2] - 0.5) < 1e-9
    assert f[3] == 0.0


def test_forecast_uses_only_history_and_window_matches_all():
    b = _book(n_days=150)
    f = forecast_all(b, 45.0, 20.0, 20)
    # 第t日の予測は、第t日以降を書き換えても変わらない
    pn = b.pnl.copy()
    pn[100:] += 1000.0
    f2 = forecast_all(replace(b, pnl=pn), 45.0, 20.0, 20)
    assert np.allclose(f["mu"][:100], f2["mu"][:100]) and not np.allclose(
        f["mu"][101:], f2["mu"][101:]
    )
    # 窓の版と、全期間の逐次の版が(窓が全履歴なら)一致する
    t = 140
    w = forecast_window(b.pnl[:t], b.active[:t], b.trades[:t], np.zeros(3), 45.0, 20.0, 20)
    assert np.allclose(w["mu"], f["mu"][t]) and np.allclose(w["lower"], f["lower"][t])


def test_realloc_min_order_drops_dust_and_redistributes():
    syms = ("BTC", "BTC", "BTC", "XRP")
    cap = lambda v: v / v.sum()  # noqa: E731
    w = np.array([0.4, 0.3, 0.02, 0.28])
    out = realloc_min_order(w, syms, 100_000.0, cap)  # BTC最小15,000円: 0.02×10万=2,000円は届かない
    assert out[2] == 0.0 and abs(out.sum() - 1.0) < 1e-9
    assert out[0] > 0.4 and out[3] > 0.28
    # 予算が小さすぎて、どれも届かなければ全部0
    assert realloc_min_order(w, ("BTC",) * 4, 1_000.0, cap).sum() == 0.0


def test_yen_days_min_order_skip_and_loss_cap():
    pnl = np.array([[100.0, 100.0], [-1e6, -1e6]])
    w = np.array([[0.9, 0.1], [0.5, 0.5]])
    yen, skipped = yen_days(pnl, w, ("BTC", "XRP"), budget=100_000.0, frac=0.5, lev=1.0, cap=0.05)
    # N=5万円。1日目のBTCは4.5万円(最小1.5万円以上)、XRPは5千円(最小1千円以上)で建つ
    assert skipped == 0 and abs(yen[0] - (45_000 + 5_000) * 100 * 1e-4) < 1e-9
    assert yen[1] == -0.05 * 100_000.0  # 日の損失上限で止まる
    _, sk = yen_days(pnl, w, ("BTC", "XRP"), budget=10_000.0, frac=0.5, lev=1.0, cap=0.05)
    assert sk >= 2  # N=5千円ではBTCが建てられない


def test_ep_method_prefers_net_positive_and_drops_net_negative_stream():
    # 粗利は正でも、費用(取引数×7bp)を引くと負になる流れ(SOL)は、層が重み0にする
    rng = np.random.default_rng(1)
    n = 200
    days = np.arange(20000, 20000 + n)
    st = [
        Stream("BTC_ok", "g1", days, rng.normal(50, 20, n), np.full(n, 5)),
        Stream(
            "SOL_thin", "g2", days, rng.normal(30, 20, n), np.full(n, 10)
        ),  # 粗利30 - 70 = 純-40
    ]
    gross = build_book(st)
    net = attach_costs(gross, CostModel())
    res = run_combiner(net, Policy(method="ep", warmup_days=30, max_weight=1.0, group_cap=1.0))
    j = net.names.index("SOL_thin")
    assert res.weights[60:, j].max() == 0.0 and res.weights[60:, 0].min() > 0.9
    # 費用を見ない既存方式は、SOLにも重みを置く
    blind = run_combiner(
        gross, Policy(method="adaptive", warmup_days=30, max_weight=1.0, group_cap=1.0)
    )
    assert blind.weights[60:, j].mean() > 0.1


def test_ep_weights_use_no_future():
    b = attach_costs(_book(n_days=160), CostModel())
    pol = Policy(method="ep", warmup_days=30)
    r1 = run_combiner(b, pol)
    pn = b.pnl.copy()
    pn[120:] = -999.0  # 第120日以降を壊しても、前の重みは変わらない
    r2 = run_combiner(replace(b, pnl=pn), pol)
    assert np.allclose(r1.weights[:120], r2.weights[:120])


def test_calibration_summary_perfect_and_noise():
    rng = np.random.default_rng(0)
    p = rng.normal(0, 10, 2000)
    good = calibration_summary(p, p + rng.normal(0, 1, 2000))
    assert (
        abs(good["slope"] - 1.0) < 0.05 and good["spearman"] > 0.95 and len(good["deciles"]) == 10
    )
    bad = calibration_summary(p, rng.normal(0, 10, 2000))
    assert abs(bad["slope"]) < 0.15 and abs(bad["spearman"]) < 0.1
    assert calibration_summary([1.0, 2.0], [1.0, 2.0]) == {"n": 2}


def test_review_contains_expected_profit_and_lines():
    b = attach_costs(_book(n_days=200, means=(80.0, 50.0, 30.0)), CostModel())
    pol = Policy(method="ep", warmup_days=30)
    res = run_combiner(b, pol)
    rec = review_run(b, res, pol.key(), 0, pol, {"budget": 1_000_000.0})
    ep = rec["expected_profit"]
    assert ep["portfolio_calibration"]["n"] > 20 and ep["stream_calibration"]["slope"] is not None
    assert set(ep["yen"]) >= {"全期間"} and "decision_quality" in ep
    text = "\n".join(format_review(rec))
    assert "期待損益の較正" in text and "層の円の損益" in text
    assert expected_profit_review(b, res, pol, None)["n_active_days"] == int(res.active.sum())


def test_compare_arms_and_refit_run_and_realloc_beats_dust():
    gross = _book(n_days=220, means=(80.0, 60.0, 40.0), names=("BTC_a", "ETH_b", "XRP_c"))
    net = attach_costs(gross, CostModel())
    pol = Policy(method="ep", warmup_days=30)
    cfg = {"budget": 100_000.0, "frac": 0.2, "lev": 1.0}
    r = compare_arms(gross, net, pol, cfg, meta=False)
    assert "層あり:ep(最小注文の配り直しあり)" in r["arms"] and "等配分(費用後)" in r["arms"]
    on = r["arms"]["層あり:ep(最小注文の配り直しあり)"]["skipped_min_order"]
    assert on == 0
    q = quarterly_refit(
        net,
        pol,
        [{"halflife_days": 45.0}, {"halflife_days": 20.0, "ep_risk": 0.0}],
        cfg,
        quarter_days=60,
    )
    assert len(q["chosen"]) >= 2 and "全期間" in q["metrics"]


def test_plan_orders_has_action_reason_and_yen():
    b = attach_costs(_book(n_days=200, means=(80.0, 50.0, -40.0)), CostModel())
    rows = plan_orders(b, Policy(method="ep", ep_notional_jpy=200_000.0), 1_000_000.0, 0.1, 2.0)
    by = {r["stream"]: r for r in rows}
    assert by["XRP_c"]["action"] == "skip" and by["XRP_c"]["notional_jpy"] == 0.0
    assert by["BTC_a"]["action"] in ("take", "shrink") and by["BTC_a"]["expected_yen"] > 0
    assert all(r["reason"] for r in rows)


def test_expected_from_forecast_cost_interval_and_action():
    from fx_trader.integration.expected_profit import expected_from_forecast

    # 値幅20bp・確率0.7 → 期待幅8bp。BTCの費用(滑り1bp+スプレッド2.7bp=3.7bp)を引いて純4.3bp
    o = expected_from_forecast(
        [0.7, 0.51, 0.3], [20.0, 20.0, 20.0], "BTC", n_eff=10_000.0, mag_cv=0.05
    )
    assert abs(o["net_bp"][0] - (8.0 - 3.7)) < 1e-9 and o["side"][0] == 1 and o["side"][2] == -1
    assert (
        o["action"][0] == "take" and o["expected_yen"][0] > 0 and o["lower_bp"][0] < o["net_bp"][0]
    )
    assert o["action"][1] == "skip" and o["notional_jpy"][1] == 0.0  # 期待幅0.4bpは費用に届かない
    # 標本が少ないと区間が広がり、下限が負なら金額を縮める
    w = expected_from_forecast([0.7], [20.0], "BTC", n_eff=15.0, mag_cv=0.5)
    assert w["action"][0] == "shrink" and 0 < w["frac"][0] < o["frac"][0]
    # SOLは往復の手数料6bpが乗り、同じ予想でも純が小さい
    sol = expected_from_forecast([0.7], [20.0], "SOL", n_eff=10_000.0, mag_cv=0.05)
    assert sol["net_bp"][0] < o["net_bp"][0]


def test_trade_level_study_skips_negative_after_cost_and_layer_beats_always():
    import pandas as pd

    rng = np.random.default_rng(0)
    n = 3000
    z = rng.uniform(3, 6, n)
    ts = 1_700_000_000 + np.sort(rng.uniform(0, 60 * 86400, n))
    # zが大きいほど粗利が増える。zが小さい取引は、費用(滑り4bp)を引くと負
    pnl = (z - 4.5) * 4.0 + rng.normal(0, 3, n)
    df = pd.DataFrame({"sym": "BTC", "lag": 1, "ts_s": ts, "pnl_bp": pnl, "z": z})
    st = trade_level_study(df, np.full(n, 4.0), notional_jpy=100_000.0)
    assert st["calibration"]["slope"] > 0.5 and st["calibration"]["spearman"] > 0.3
    assert st["skip"]["n"] > 0 and st["skip"]["mean_real_bp"] < st["taken"]["mean_real_bp"]
    assert st["layer"]["total_yen"] > st["always_trade"]["total_yen"]


def test_stack_study_disagreement_skipped_and_beats_single():
    import pandas as pd

    from fx_trader.integration.expected_profit_eval import build_events, stack_features, stack_study

    rng = np.random.default_rng(3)
    n = 1500
    ts = 1_700_000_000 + np.sort(rng.uniform(0, 80 * 86400, n))
    z = rng.uniform(3, 6, n)
    rows = []
    for t, zz in zip(ts, z, strict=True):
        edge = (zz - 4.5) * 4.0
        for m, noise in (("a", 3.0), ("b", 6.0)):
            rows.append(
                ("BTC", m, t, edge + rng.normal(0, noise), zz + rng.normal(0, 0.3), 1.0, 1.0)
            )
    df = pd.DataFrame(rows, columns=["sym", "method", "ts_s", "pnl_bp", "z", "side", "slip"])
    ev = build_events(df, ["a", "b"])
    assert ev["Z"].shape == (n, 2)
    # 逆向きの手法がある出来事は「割れ」になる
    ev2 = dict(ev)
    ev2["S"] = ev["S"].copy()
    ev2["S"][0, 1] = -1.0
    _, _, agree, against = stack_features(ev2)
    assert against[0] == 1 and agree[0] == 1
    r = stack_study(df, ["a", "b"], notional_jpy=100_000.0)
    assert r["arms"]["合成(層あり)"]["total_yen"] > r["arms"]["単体:a(全部建てる)"]["total_yen"]


def test_recalibrate_fixes_overconfidence_and_decide_from_forecast():
    from fx_trader.integration.expected_profit import decide_from_forecast
    from fx_trader.integration.expected_profit_eval import (
        walkforward_recalibrate,
        win_probability_report,
    )

    rng = np.random.default_rng(5)
    n = 4000
    ts = 1_700_000_000 + np.arange(n) * 3000.0
    pred = rng.normal(0, 4, n)
    real = 0.3 * pred + rng.normal(0, 3, n)  # 自信過剰(傾き0.3)
    mu, lo, fitted = walkforward_recalibrate(pred, pred - 1.0, real, ts, refit_s=5 * 86400.0)
    assert fitted.sum() > 1000
    cal = calibration_summary(mu[fitted], real[fitted])
    raw = calibration_summary(pred[fitted], real[fitted])
    assert abs(cal["slope"] - 1.0) < 0.2 and raw["slope"] < 0.5
    rep = win_probability_report(mu[fitted], real[fitted], ts[fitted], refit_s=5 * 86400.0)
    assert rep["after"]["ece"] < 0.03 and rep["passed"]
    out = decide_from_forecast(
        [5.0, 5.0, 0.1], [2.0, -5.0, -1.0], [1.0, 1.0, 1.0], "BTC", 100_000.0
    )
    assert list(out["action"]) == ["take", "shrink", "skip"] and out["expected_yen"][0] > 0


def test_gmo_fee_table_covers_all_14_leverage_symbols():
    from fx_trader.integration.expected_profit import FEE_ONEWAY_BP, MIN_UNITS

    zero = {"BTC", "ETH", "BCH", "LTC", "XRP"}
    three = {"DOT", "ATOM", "ADA", "LINK", "DOGE", "SOL", "SUI", "MNT", "BNB"}
    assert {s for s, v in FEE_ONEWAY_BP.items() if v == 0.0} == zero
    assert {s for s, v in FEE_ONEWAY_BP.items() if v == 3.0} == three
    assert set(MIN_UNITS) == zero | three
    for s in zero | three:
        assert symbol_of(f"xlag:{s}:24") == s
    assert CostModel().per_trade_bp("LINK") == 7.0
    assert CostModel().per_trade_bp("LTC") == 1.0


def test_fx_pairs_have_api_fee_and_unknown_pair_fails():
    import pytest

    from fx_trader.integration.expected_profit import FX_FEE_ONEWAY_BP

    assert len(FX_FEE_ONEWAY_BP) == 21
    assert all(v == 0.2 for v in FX_FEE_ONEWAY_BP.values())
    assert symbol_of("flow:USD_JPY:nakane") == "USD_JPY"
    # 往復の手数料0.4bp + 滑り1bp
    assert CostModel().per_trade_bp("EUR_USD") == pytest.approx(1.4)
    # FXに見えるが表に無い名前は、費用0で通さず失敗にする
    with pytest.raises(ValueError):
        symbol_of("flow:XXX_YYY:a")
