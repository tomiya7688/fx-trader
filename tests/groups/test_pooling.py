# 任意の軸のpool(pooling)のテスト: 従来のpoolと同じ結果、重なる軸、動的な軸、統合器との接続
import numpy as np

from fx_trader.groups.pooling import meta_at, meta_from_taxonomy, pool_scores_axes, symbol_of_stream
from fx_trader.groups.taxonomy import load_default
from fx_trader.integration.combiner import Policy, run_combiner
from fx_trader.integration.streams import StreamBook
from fx_trader.integration.weighting import _pool_scores


def _data(seed=0, t=120, n=8):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((t, n)) * 10 + np.linspace(-1, 3, n)
    act = rng.random((t, n)) > 0.1
    return x, act


def test_axes_pool_matches_legacy_pool():
    x, act = _data()
    meta = {
        "method": np.array(["a", "a", "b", "b", "a", "a", "b", "b"]),
        "symbol": np.array(["P", "Q", "P", "Q", "P", "Q", "P", "Q"]),
        "asset": np.array(["u", "u", "u", "u", "v", "v", "v", "v"]),
    }
    pol = Policy(min_sharpe=0.0)
    old = _pool_scores(x, act, pol, meta)
    new = pool_scores_axes(
        x, act, pol, {"axes": dict(meta), "pool_order": ["asset", ["method", "symbol"]]}
    )
    assert np.allclose(old, new)
    # 既存の meta(axes無し)は従来の経路のまま
    assert np.allclose(_pool_scores(x, act, pol, meta), old)


def test_overlapping_axes_and_nest_off_differ():
    x, act = _data(1)
    ax = {
        "r": np.array(list("aabbaabb"), dtype=object),
        "p": np.array(list("xyxyxyxy"), dtype=object),
    }
    pol = Policy(min_sharpe=-9.0)
    s1 = pool_scores_axes(x, act, pol, {"axes": ax, "pool_order": [["r", "p"]]})
    s2 = pool_scores_axes(x, act, pol, {"axes": ax, "pool_order": ["r", "p"], "pool_nest": True})
    s3 = pool_scores_axes(x, act, pol, {"axes": ax, "pool_order": ["r", "p"], "pool_nest": False})
    assert (s1 >= 0).all() and not np.allclose(s1, s2) and not np.allclose(s2, s3)


def test_unknown_labels_skip_axis():
    x, act = _data(2)
    pol = Policy(min_sharpe=-9.0)
    ax = {"r": np.array([""] * 8, dtype=object)}
    s_none = pool_scores_axes(x, act, pol, {"axes": ax, "pool_order": ["r"]})
    s_glob = pool_scores_axes(
        x, act, pol, {"axes": {"r": np.array(["a"] * 8, dtype=object)}, "pool_order": []}
    )
    assert np.allclose(s_none, s_glob)


def test_dynamic_axis_row_selected_and_combiner_runs():
    t, n = 90, 6
    rng = np.random.default_rng(3)
    pnl = rng.standard_normal((t, n)) * 5 + 0.5
    lab = np.zeros((t, n), dtype=np.int64)
    lab[:, :3] = 1
    lab[:, 3:] = 2
    meta = {
        "axes": {"d": lab, "s": np.array(list("aabbcc"), dtype=object)},
        "pool_order": ["d", "s"],
    }
    assert meta_at(meta, 10)["axes"]["d"].tolist() == [1, 1, 1, 2, 2, 2]
    book = StreamBook(
        days=np.arange(t), names=tuple(f"s{i}" for i in range(n)), groups=("g",) * n,
        pnl=pnl, active=np.ones((t, n), bool), meta=meta,
    )  # fmt: skip
    res = run_combiner(
        book, Policy(method="pool", warmup_days=20, min_sharpe=-9, abstain_lookback=5)
    )
    assert res.pnl.shape == (t,) and np.isfinite(res.pnl).all()


def test_dynamic_label_future_irrelevant():
    # 日tの重みは、日tの行のラベルだけを使う(後の行を変えても同じ)
    x, act = _data(4, t=60)
    n = x.shape[1]
    lab = np.random.default_rng(5).integers(1, 3, size=(60, n))
    m1 = {"axes": {"d": lab}, "pool_order": ["d"]}
    lab2 = lab.copy()
    lab2[41:] = 1
    m2 = {"axes": {"d": lab2}, "pool_order": ["d"]}
    pol = Policy(min_sharpe=-9.0)
    a = pool_scores_axes(x[:40], act[:40], pol, meta_at(m1, 40))
    b = pool_scores_axes(x[:40], act[:40], pol, meta_at(m2, 40))
    assert np.allclose(a, b)


def test_meta_from_taxonomy_names():
    tax = load_default()
    assert symbol_of_stream("cr60m:logit_qt:BTC", tax) == "BTC"
    assert symbol_of_stream("fx240m:logit:AUD_JPY", tax) == "AUD_JPY"
    names = ["cr60m:logit:BTC", "cr60m:logit:ETH", "fx60m:logit:AUD_JPY"]
    meta = meta_from_taxonomy(
        names, ["purpose", "geo_continent"], [["purpose"], ["geo_continent"]], tax=tax
    )
    assert (
        meta["axes"]["purpose"][0] == "store_of_value"
        and meta["axes"]["geo_continent"][2] == "oceania"
    )
