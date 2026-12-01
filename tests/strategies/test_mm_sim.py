# {
#   "責務": {"test_mm_sim": "板貼りの再現(strategies/mm_sim.py)を、合成の約定で検査する: 約定モデル・遅延・在庫の上限・skew・毒性の回避・日の損益"},
#   "補足": ["data/とネットワークは使いません。価格10000円、刻み1円、1個=1の合成データです"]
# }
import numpy as np
import pytest

pytest.importorskip("numba")

from fx_trader.strategies.mm_sim import MMParams, bn_toxicity, daily_result, markouts, run_mm  # noqa: E402

T0 = 1_700_000_000.0


# {
#   "責務": {"_bounce": "買い手主導(10010)と売り手主導(9990)が交互に出る、上下に跳ねるだけの約定の列を作る"},
#   "引数": {"n": "約定の数", "dt": "間隔(秒)"},
#   "戻り値": "(時刻, 価格, 数量, 向き)。数量は全部1"
# }
def _bounce(n=400, dt=0.2):
    t = T0 + dt * np.arange(n)
    side = np.where(np.arange(n) % 2 == 0, 1, -1)
    px = np.where(side > 0, 10010.0, 9990.0)
    return t, px, np.ones(n), side


def _run(t, px, sz, sd, tox=None, **kw):
    base = dict(delta_bp=5.0, skew_bp=0.0, inv_max=3.0, latency_s=0.2, step_s=0.2, queue_mult=0.0)
    base.update(kw)
    return run_mm(t, px, sz, sd, np.ones(len(t)), tox, int(T0), 1.0, MMParams(**base))


def test_bounce_captures_spread_and_rebate():
    t, px, sz, sd = _bounce()
    r = _run(t, px, sz, sd)
    assert len(r.fills) > 20
    buys = r.fills[r.fills[:, 1] > 0]
    sells = r.fills[r.fills[:, 1] < 0]
    assert buys[:, 2].max() < 10000 and sells[:, 2].min() > 10000  # 基準(10000)の内側に置く
    assert r.cash[-1] + r.inv[-1] * r.ref[-1] > 0  # 跳ねるだけなら稼ぐ


def test_strict_cross_no_fill_when_price_equal():
    # 売りの約定が、買い指値と同じ価格(9995)なら、待ちがinfの時は約定しない。0なら約定する
    t = T0 + 0.2 * np.arange(200)
    side = np.where(np.arange(200) % 2 == 0, 1, -1)
    px = np.where(side > 0, 10005.0, 9995.0)
    strict = _run(t, px, np.ones(200), side, queue_mult=np.inf)
    front = _run(t, px, np.ones(200), side, queue_mult=0.0)
    assert (strict.fills[:, 1] > 0).sum() == 0
    assert (front.fills[:, 1] > 0).sum() > 0


def test_fill_quantity_limited_by_row_size():
    t, px, sz, sd = _bounce()
    r = _run(t, px, sz * 0.25, sd)  # 行の数量が0.25なら、1回の約定は0.25まで
    assert r.fills[:, 3].max() <= 0.25 + 1e-12


def test_latency_blocks_fills_before_effective():
    t, px, sz, sd = _bounce(n=40)
    fast = _run(t, px, sz, sd, latency_s=0.2)
    slow = _run(t, px, sz, sd, latency_s=3.0)  # 全体が8秒。3秒は指値が反映されない
    assert len(slow.fills) < len(fast.fills)
    assert (
        slow.fills[:, 0].min() >= 14
    )  # 判断が1秒後・反映が3秒後なので、最初の約定は約4秒(行20)付近以降


def test_inventory_cap_stops_buying():
    # 売り手主導だけが下がり続ける。買いは上限(3個)で止まる
    n = 300
    t = T0 + 0.2 * np.arange(n)
    side = np.where(np.arange(n) % 3 == 0, 1, -1)
    px = np.where(side > 0, 10010.0, 9990.0 - np.arange(n) * 2.0)
    r = _run(t, px, np.ones(n), side)
    assert r.inv.max() <= 3.0 + 1e-9
    assert r.inv.max() > 0


def test_skew_moves_quotes_against_inventory():
    t, px, sz, sd = _bounce()
    a = _run(t, px, sz, sd, skew_bp=0.0)
    b = _run(t, px, sz, sd, skew_bp=4.0)
    # 在庫が増えた時に、売りを近づけ買いを遠ざけるので、買いの約定の平均価格が下がる(遠い)か、数が減る
    pa = a.fills[a.fills[:, 1] > 0]
    pb = b.fills[b.fills[:, 1] > 0]
    assert len(pb) <= len(pa)


def test_toxicity_pulls_the_dangerous_side():
    t, px, sz, sd = _bounce(n=600, dt=0.2)  # 120秒
    n_sec = 140
    close = np.full(n_sec, 100.0)
    close[60:] = 100.0 * (1 + 0.004)  # 60秒に、Binanceが40bp跳ねる
    close += np.random.default_rng(0).normal(0, 0.002, n_sec)  # 小さな揺れ(直近の変動を非ゼロに)
    z = bn_toxicity(close)
    assert z[61] > 3 and z[10] < 3
    base = _run(t, px, sz, sd, z, tox_thr=0.0)
    pull = _run(t, px, sz, sd, z, tox_thr=3.0, tox_pull_s=20.0)
    window = (t >= T0 + 62) & (t < T0 + 80)  # 61〜62秒は、判断・反映の遅れの間(古い指値が残る)
    rows = np.where(window)[0]

    def sells_in(res):
        f = res.fills[res.fills[:, 1] < 0]
        return int(np.isin(f[:, 0], rows).sum())

    assert sells_in(base) > 0
    assert sells_in(pull) == 0  # 上がる時は売りを引くので、その間は売り指値が約定しない


def test_bn_toxicity_is_causal():
    close = np.cumprod(1 + np.random.default_rng(1).normal(0, 1e-4, 400)) * 100
    z1 = bn_toxicity(close)
    close2 = close.copy()
    close2[300:] *= 1.05
    z2 = bn_toxicity(close2)
    assert np.allclose(z1[:300], z2[:300])  # 未来が変わっても過去の得点は変わらない


def test_unwind_flattens_inventory_with_taker_cost():
    # 売り手主導が続いて買いが約定し、売り指値には当たらない(買い手主導は最初の1件だけ)。在庫が2秒を超えたら成行で縮める
    n = 400
    t = T0 + 0.2 * np.arange(n)
    side = np.where(np.arange(n) == 0, 1, -1)
    px = np.where(side > 0, 9990.0, 9980.0)
    r = _run(t, px, np.ones(n), side, stale_s=2.0, inv_max=1.0, delta_bp=2.0)
    assert r.counts["taker"] > 0
    assert (r.fills[:, 4] == 0).sum() == r.counts["taker"]
    t_fill = r.fills[r.fills[:, 4] == 0]
    assert (t_fill[:, 1] < 0).all()  # 買い在庫を、売りの成行で縮める


def test_daily_result_and_markouts():
    t, px, sz, sd = _bounce(n=400)
    r = _run(t, px, sz, sd)
    ts_ms = (t * 1000).astype(np.int64)
    d = daily_result(r, ts_ms, 30000.0)
    assert len(d["days"]) >= 1
    assert abs(d["pnl_jpy"].sum() - (r.cash[-1] + r.inv[-1] * r.ref[-1])) < 1e-6
    assert d["fills"].sum() == len(r.fills)
    mo = markouts(r, t, (1,))
    assert len(mo[1]) == (r.fills[:, 4] == 1).sum()


def test_engine_matches_simulator_quotes_and_tracker_matches_batch():
    # 運用の部品(MMEngine)と研究(run_mm)が、同じ関数 quote_at で同じ指値を出すこと、逐次の毒性が一括と同じ値であることを確かめる
    from fx_trader.strategies.mm_engine import MMEngine, ToxicityTracker
    from fx_trader.strategies.mm_sim import MMParams, quote_at

    close = np.cumprod(1 + np.random.default_rng(3).normal(0, 2e-4, 3000)) * 100
    batch = bn_toxicity(close)
    tr = ToxicityTracker()
    for i, c in enumerate(close):
        tr.on_trade(T0 + i + 0.5, float(c))
    # 秒iの終値は、秒i+1に最初の約定が来た時に確定する。最後に確定した秒は2998
    assert abs(tr.z - batch[2998]) < 1e-9

    p = MMParams(
        delta_bp=3.0, skew_bp=1.0, inv_max=3.0, tox_thr=2.0, tox_pull_s=10.0, requote_bp=0.0
    )
    eng = MMEngine(p, tick=1.0, lot=1.0)
    eng.on_gmo(10010.0, 1)
    eng.on_gmo(9990.0, -1)
    acts = eng.decide(T0 + 10)
    ref, bpx, bq, apx, aq, _, _ = quote_at(
        10010.0, 9990.0, 1.0, 0.0, 0.0, T0 + 10, -1e18, -1e18, p.to_array(), 1.0
    )
    placed = {a.side: a.price for a in acts if a.kind == "place"}
    assert placed == {1: bpx, -1: apx}
    eng.on_own_fill(1, 1.0)
    assert eng.inv == 1.0
    again = eng.decide(T0 + 10.2)
    assert any(a.kind == "place" for a in again)  # 約定があったので出し直す
