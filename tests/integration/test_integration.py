# 統合器のテスト: 未来を使わないこと、評価モード、上限、日の勝率の指標
import numpy as np

from fx_trader.integration.combiner import Policy, run_combiner
from fx_trader.integration.metrics import daily_metrics, required_sharpe, wilson
from fx_trader.integration.stops import apply_daily_stop
from fx_trader.integration.streams import (
    Stream,
    build_book,
    load_streams,
    save_streams,
    streams_from_trades,
    trading_day,
)  # fmt: skip


def _stream(name, pnl, group="g", start=100):
    pnl = np.asarray(pnl, dtype=float)
    d = np.arange(start, start + len(pnl))
    return Stream(name, group, d, pnl, np.ones(len(pnl), dtype=int))


def test_trading_day_boundary_is_7_jst():
    # 日本時間6:59(UTC 21:59)は前の日、7:00(UTC 22:00)は次の日
    base = 20000 * 86_400_000
    assert trading_day(base + 21 * 3_600_000 + 59 * 60_000) + 1 == trading_day(
        base + 22 * 3_600_000
    )


def test_required_sharpe_80pct():
    assert abs(required_sharpe(0.8) - 0.8416) < 1e-3


def test_wilson_bounds():
    lo, hi = wilson(80, 100)
    assert 0.70 < lo < 0.8 < hi < 0.88


def test_daily_metrics_ignores_inactive_days():
    m = daily_metrics([5, -1, 0, 3], [True, True, False, True])
    assert m["days"] == 3 and m["abstain_days"] == 1
    assert abs(m["win_rate"] - 2 / 3) < 1e-9 and m["worst_bp"] == -1


def test_combiner_does_not_use_future():
    rng = np.random.default_rng(1)
    a = rng.normal(1, 1, 200)
    book = build_book([_stream("a", a)])
    pol = Policy(warmup_days=30)
    base = run_combiner(book, pol)
    # 最後の日の値を変えても、それより前の重みは変わらない
    a2 = a.copy()
    a2[-1] = -1e6
    changed = run_combiner(build_book([_stream("a", a2)]), pol)
    assert np.array_equal(base.weights[:-1], changed.weights[:-1])


def test_selects_only_positive_streams_and_abstains_when_all_bad():
    rng = np.random.default_rng(2)
    good = rng.normal(2, 1, 300)
    bad = rng.normal(-2, 1, 300)
    book = build_book([_stream("good", good, "g1"), _stream("bad", bad, "g2")])
    res = run_combiner(book, Policy(max_weight=1.0, group_cap=1.0))
    assert res.weights[:, 1].max() == 0 and res.weights[:, 0].max() > 0
    only_bad = build_book([_stream("bad", bad)])
    r2 = run_combiner(only_bad, Policy())
    assert not r2.active.any()


def test_abstain_mode_stops_after_losses_and_keeps_tracking():
    noise = np.random.default_rng(3).normal(0, 0.3, 150)
    up = np.r_[np.full(60, 2.0), np.full(30, -5.0), np.full(60, 2.0)] + noise
    pol = Policy(warmup_days=30, abstain_lookback=10, min_sharpe=-9)
    res = run_combiner(build_book([_stream("a", up)]), pol)
    # 損失期に入って10日後には見送りになり、その間も建てていたらの損益は記録される
    assert (~res.active[75:88]).any() and res.virtual[75:88].any()


def test_caps_limit_group_weight():
    rng = np.random.default_rng(4)
    s = [_stream(f"s{i}", rng.normal(1, 1, 200), "same") for i in range(4)]
    res = run_combiner(build_book(s), Policy(max_weight=1.0, group_cap=0.5))
    assert res.weights.sum(1).max() <= 0.5 + 1e-9


def test_vol_target_scales_weights():
    rng = np.random.default_rng(5)
    x = rng.normal(1, 4, 300)
    book = build_book([_stream("a", x)])
    res = run_combiner(book, Policy(vol_target_bp=2.0, max_weight=1.0, group_cap=1.0))
    w = res.weights[res.active, 0]
    assert w.size and 0.2 < w.mean() < 0.9


def test_stop_cuts_trades_after_limit_and_resets_next_day():
    day = 20000 * 86_400_000
    ts = np.array([day, day + 1000, day + 2000, day + 86_400_000])
    keep = apply_daily_stop(ts, [-6, -6, 10, 1], loss_limit_bp=10)
    assert keep.tolist() == [True, True, False, True]


def test_csv_roundtrip(tmp_path):
    s = streams_from_trades("x", "g", [20000 * 86_400_000, 20000 * 86_400_000 + 5000], [1.5, 2.0])
    save_streams([s], tmp_path / "s.csv")
    (back,) = load_streams(tmp_path / "s.csv")
    assert back.name == "x" and abs(back.pnl_bp[0] - 3.5) < 1e-6 and back.trades[0] == 2


def test_days_without_trades_of_selected_streams_are_not_active():
    pnl = np.r_[np.full(60, 1.0), 0.0, np.full(30, 1.0)] + np.r_[np.arange(91) % 3 * 0.1]
    pnl[60] = 0.0
    trades = np.r_[np.ones(60, dtype=int), 0, np.ones(30, dtype=int)]
    s = Stream("a", "g", np.arange(100, 191), pnl, trades)
    res = run_combiner(build_book([s]), Policy(warmup_days=30, min_sharpe=-9, abstain_floor_bp=-9))
    assert not res.active[60] and res.active[59] and res.active[61]


def test_adaptive_methods_downweight_bad_stream_and_do_not_use_future():
    from fx_trader.integration.streams import with_vol_regime

    rng = np.random.default_rng(7)
    good, bad = rng.normal(2, 1, 300), rng.normal(0.0, 1, 300)
    book = with_vol_regime(build_book([_stream("good", good, "a"), _stream("bad", bad, "b")]))
    for method in ("ewma", "hedge", "mv", "ctx"):
        pol = Policy(method=method, min_sharpe=-9, max_weight=1.0, group_cap=1.0, warmup_days=60)
        res = run_combiner(book, pol)
        assert res.weights[100:, 0].mean() > res.weights[100:, 1].mean(), method
        g2 = good.copy()
        g2[-1] = -1e6
        b2 = with_vol_regime(build_book([_stream("good", g2, "a"), _stream("bad", bad, "b")]))
        r2 = run_combiner(b2, pol)
        assert np.allclose(res.weights[:-1], r2.weights[:-1]), method


def test_meta_selects_method_by_performance_and_keeps_floor():
    from fx_trader.integration.combiner import run_meta
    from fx_trader.integration.streams import with_vol_regime

    rng = np.random.default_rng(11)
    s = [_stream(f"s{i}", rng.normal(0.5 + 0.3 * (i % 2), 1, 400), f"g{i}") for i in range(6)]
    book = with_vol_regime(build_book(s))
    pol = Policy(min_sharpe=-9, max_weight=1.0, group_cap=1.0, warmup_days=40)
    res, lam = run_meta(book, pol, methods=("select", "ewma", "hedge"), floor=0.09)
    assert lam.shape == (len(book.days), 3)
    assert np.allclose(lam.sum(1), 1.0) and lam[100:].min() >= 0.09 / 3 - 1e-9
    assert res.active.any()


def test_hierarchical_budget_moves_to_the_better_group_automatically():
    from fx_trader.integration.combiner import group_shares

    rng = np.random.default_rng(21)
    # 前半は仲間Aが強く、後半は仲間Bが強い。予算の割合が自動で移る
    a = np.r_[rng.normal(3, 1, 200), rng.normal(0, 1, 200)]
    b = np.r_[rng.normal(0, 1, 200), rng.normal(3, 1, 200)]
    a2 = a + rng.normal(0, 0.5, 400)
    b2 = b + rng.normal(0, 0.5, 400)
    book = build_book(
        [
            _stream("a1", a, "A"),
            _stream("a2", a2, "A"),
            _stream("b1", b, "B"),
            _stream("b2", b2, "B"),
        ]
    )
    pol = Policy(
        method="ewma",
        hierarchical=True,
        halflife_days=30,
        min_sharpe=0.0,
        max_weight=1.0,
        group_cap=1.0,
        warmup_days=40,
    )
    res = run_combiner(book, pol)
    sh = group_shares(book, res)
    assert sh["A"][80:180].mean() > 0.7 and sh["B"][300:].mean() > 0.7


def test_every_method_weights_recent_evidence_more_than_old():
    # 古い期間だけ良く、直近が悪い流れ(old)と、直近だけ良い流れ(new)。全期間を同じ重みで見る実装は落ちる
    from fx_trader.integration.streams import with_vol_regime

    rng = np.random.default_rng(5)
    old = np.r_[rng.normal(3, 1, 150), rng.normal(-2, 1, 100)]
    new = np.r_[rng.normal(-2, 1, 150), rng.normal(3, 1, 100)]
    book = with_vol_regime(build_book([_stream("old", old, "a"), _stream("new", new, "b")]))
    for method in ("select", "ewma", "hedge", "mv", "ctx"):
        pol = Policy(
            method=method, min_sharpe=-9, max_weight=1.0, group_cap=1.0,
            lookback_days=250, halflife_days=20, warmup_days=40, min_active=5,
        )  # fmt: skip
        w = run_combiner(book, pol).weights
        assert w[230:, 1].mean() > w[230:, 0].mean(), method


def test_multi_method_penalizes_fat_tail_stream_and_extended_metrics_exist():
    from fx_trader.integration.metrics import extended_metrics
    from fx_trader.integration.streams import with_vol_regime

    rng = np.random.default_rng(3)
    steady = rng.normal(1.0, 1.0, 300)
    # 同じ平均だが、まれに大損する流れ(勝率は高いが裾が重い)
    tail = np.where(rng.random(300) < 0.05, -18.0, 1.9) + rng.normal(0, 0.2, 300)
    book = with_vol_regime(build_book([_stream("steady", steady, "a"), _stream("tail", tail, "b")]))
    pol = Policy(
        method="multi", min_sharpe=-9, max_weight=1.0, group_cap=1.0, warmup_days=60, min_active=5
    )
    w = run_combiner(book, pol).weights
    assert w[100:, 0].mean() > w[100:, 1].mean()
    ex = extended_metrics(tail)
    assert ex["cvar5_bp"] < -10 and ex["max_losing_streak"] >= 1 and "sortino" in ex


def test_regime_labels_use_only_past_and_hier_separates_global_and_regime_reliability():
    from fx_trader.integration.regime import causal_labels
    from fx_trader.integration.streams import with_context

    rng = np.random.default_rng(9)
    n = 500
    rv = np.abs(rng.normal(1, 0.3, n))
    rv[250:] *= 1.0
    eff = rng.random(n)
    lab, rough = causal_labels(rv, eff, history=200, min_days=40)
    rv2 = rv.copy()
    rv2[-1] = 99.0  # 最後の日を変えても、それより前の場面は変わらない
    lab2, _ = causal_labels(rv2, eff, history=200, min_days=40)
    assert np.array_equal(lab[:-1], lab2[:-1])
    # 荒い日(場面が荒い)だけ負ける流れ: 全体では正でも、荒い日の信頼度は低い
    days = np.arange(100, 100 + n)
    pnl = np.where(rough, -3.0, 1.0) + rng.normal(0, 0.5, n)
    book = with_context(build_book([Stream("s", "g", days, pnl, np.ones(n, dtype=int))]), days, lab)
    pol = Policy(
        method="hier", min_sharpe=-9, max_weight=1.0, group_cap=1.0, warmup_days=80, min_active=5
    )
    w = run_combiner(book, pol).weights[:, 0]
    assert w[rough & (np.arange(n) > 120)].mean() < w[~rough & (np.arange(n) > 120)].mean()


def test_pool_borrows_reliability_from_similar_streams_but_keeps_own_evidence():
    from fx_trader.integration.streams import with_meta

    rng = np.random.default_rng(13)
    n = 400
    days = np.arange(100, 100 + n)

    # 手法Aは全銘柄で強い。手法Bは全銘柄で無い。流れ(A,sol)は、途中から始まって標本が少ない
    def stream(name, mean, start=0):
        pnl = rng.normal(mean, 1.0, n - start)
        return Stream(name, "crypto", days[start:], pnl, np.ones(n - start, dtype=int))

    ss = [stream("A:btc", 0.5), stream("A:eth", 0.5), stream("B:btc", 0.0), stream("B:eth", 0.0),
          stream("A:sol", 0.5, 360), stream("B:sol", 0.0, 360)]  # fmt: skip
    book = with_meta(build_book(ss), lambda nm: (nm.split(":")[0], nm.split(":")[1], "crypto"))
    pol = Policy(
        method="pool",
        min_sharpe=-9,
        max_weight=1.0,
        group_cap=1.0,
        warmup_days=60,
        min_active=10,
        lookback_days=400,
    )
    w = run_combiner(book, pol).weights
    # 標本の少ない新しい流れでも、手法Aは手法Bより大きな重みを借りる
    assert w[395:, 4].mean() > w[395:, 5].mean()
    assert w[395:, 0].mean() > w[395:, 2].mean()


def test_attribution_finds_the_stream_that_causes_loss_days_and_skill_is_positive():
    from fx_trader.integration.attribution import (
        leave_one_out,
        loss_day_autopsy,
        selection_skill,
        stream_attribution,
    )  # fmt: skip

    rng = np.random.default_rng(17)
    n = 300
    good = rng.normal(1.0, 1.0, n)
    # 悪い流れ: 平均は正だが、まれに大損する(負けの日の主因になる)
    bad = np.where(rng.random(n) < 0.03, -20.0, 1.5)
    book = build_book([_stream("good", good, "a"), _stream("bad", bad, "b")])
    pol = Policy(
        method="ewma",
        min_sharpe=-9,
        max_weight=1.0,
        group_cap=1.0,
        warmup_days=40,
        min_active=5,
        abstain_floor_bp=-99,
    )
    res = run_combiner(book, pol)
    rows = stream_attribution(book, res)
    by = {r["stream"]: r for r in rows}
    assert (
        by["bad"]["on_loss_days_bp"] < by["good"]["on_loss_days_bp"]
        or by["bad"]["total_bp"] < by["good"]["total_bp"]
    )
    assert loss_day_autopsy(book, res)[0]["worst_stream"] == "bad"
    loo = {r["stream"]: r for r in leave_one_out(book, res)}
    # 悪い流れは、97%の日は+1.5で勝つ(日勝率には効く)。良い流れを外すと日勝率は上がる
    assert loo["good"]["win_rate_change"] > 0
    assert "weighted_hit" in selection_skill(book, res)


def test_review_record_is_complete_and_saved_as_json_lines(tmp_path):
    import json

    from fx_trader.integration.review import format_review, review_run, save_review

    rng = np.random.default_rng(23)
    book = build_book([_stream(f"s{i}", rng.normal(0.8, 1, 200), f"g{i % 2}") for i in range(5)])
    res = run_combiner(book, Policy(method="ewma", min_sharpe=-9, warmup_days=40, min_active=5))
    rec = review_run(book, res, "k", 123)
    for key in ("overall", "extended", "recent", "top_contributors", "leave_one_out", "selection_skill",
                "reliability_calibration", "loss_day_autopsy"):  # fmt: skip
        assert key in rec
    save_review(rec, tmp_path / "r.jsonl")
    save_review(rec, tmp_path / "r.jsonl")
    lines = (tmp_path / "r.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2 and json.loads(lines[-1])["policy"] == "k"
    assert format_review(rec)


def test_メタ選択は等配分を候補に持ち_等配分に大きくは負けない():
    # 全流れが同じ程度に良い表では、選ぶ意味が無いので、メタ統合は等配分と近い成績になる
    import numpy as np

    from fx_trader.integration.combiner import Policy, run_combiner, run_meta
    from fx_trader.integration.streams import StreamBook

    rng = np.random.default_rng(3)
    t_n, n = 200, 6
    pnl = rng.normal(5.0, 8.0, (t_n, n))
    book = StreamBook(
        days=np.arange(t_n), names=[f"s{i}" for i in range(n)], groups=["g"] * n,
        pnl=pnl, active=np.ones((t_n, n), dtype=bool),
    )  # fmt: skip
    pol = Policy(warmup_days=20, min_active=10, lookback_days=60, group_cap=1.0, max_weight=1.0)
    eq = run_combiner(book, Policy(**{**pol.__dict__, "method": "equal"}))
    meta, lam = run_meta(book, pol)
    assert lam.shape[1] >= 6
    a, b = eq.pnl[eq.active], meta.pnl[meta.active]
    assert b.mean() > 0.7 * a.mean()


def test_topkは良い流れだけを拾い_メタ統合は等配分より良い():
    # 一部の流れだけ平均が高い表で、上位k本の追従と、方式を選ぶ統合が、等配分を上回る
    import numpy as np

    from fx_trader.integration.combiner import Policy, run_combiner, run_meta
    from fx_trader.integration.streams import StreamBook

    rng = np.random.default_rng(5)
    t_n, n = 260, 20
    mu = np.r_[np.full(4, 12.0), np.full(n - 4, -1.0)]
    pnl = rng.normal(mu, 10.0, (t_n, n))
    book = StreamBook(
        days=np.arange(t_n), names=[f"s{i}" for i in range(n)], groups=["g"] * n,
        pnl=pnl, active=np.ones((t_n, n), dtype=bool),
    )  # fmt: skip
    pol = Policy(
        warmup_days=30, min_active=10, lookback_days=60, group_cap=1.0, max_weight=1.0, top_k=4
    )
    eq = run_combiner(book, Policy(**{**pol.__dict__, "method": "equal"}))
    tk = run_combiner(book, Policy(**{**pol.__dict__, "method": "topk"}))
    meta, _ = run_meta(book, pol)
    assert tk.pnl[tk.active].mean() > eq.pnl[eq.active].mean()
    assert meta.pnl[meta.active].mean() > eq.pnl[eq.active].mean()


def test_ebtopkは流れが多くても偶然の高成績に釣られず_本物の流れを選ぶ():
    # 本物の流れ1本(日シャープ約0.5)と、無意味な300本。建てた日の平均損益は、ebtopkの方が上位だけの追従より大きい
    import numpy as np

    from fx_trader.integration.combiner import Policy, run_combiner
    from fx_trader.integration.streams import StreamBook

    rng = np.random.default_rng(11)
    t_n, n = 200, 301
    pnl = rng.normal(0.0, 10.0, (t_n, n))
    pnl[:, 0] += 5.0
    book = StreamBook(
        days=np.arange(t_n), names=[f"s{i}" for i in range(n)], groups=["real"] + ["noise"] * (n - 1),
        pnl=pnl, active=np.ones((t_n, n), dtype=bool),
    )  # fmt: skip
    pol = Policy(
        warmup_days=30,
        min_active=10,
        lookback_days=120,
        halflife_days=45,
        group_cap=1.0,
        max_weight=1.0,
        top_k=5,
    )
    tk = run_combiner(book, Policy(**{**pol.__dict__, "method": "topk"}))
    eb = run_combiner(book, Policy(**{**pol.__dict__, "method": "ebtopk"}))
    # 偶然の高成績を拾わないので、建てた日の平均損益は、上位だけの追従より大きい
    assert eb.pnl[eb.active].mean() > tk.pnl[tk.active].mean()
