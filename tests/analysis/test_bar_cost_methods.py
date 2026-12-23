"""取引の方法の比較(scripts/research/bar_cost_methods.py)のテスト。

設計: docs/verification/20261223-bar-cost-methods.md
"""

import importlib.util
from decimal import Decimal
from pathlib import Path

import numpy as np
import pytest

from fx_trader.costs.canonical import CostModel, load_cost_model, roundtrip_cost_bp
from fx_trader.models import Bar
from fx_trader.storage import Store

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "research" / "bar_cost_methods.py"
spec = importlib.util.spec_from_file_location("bar_cost_methods", SCRIPT)
bm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bm)

HOUR = 3_600_000
ALL_METHODS = (*bm.METHODS, *bm.EXTRA)


# {
#   "責務": {"flat_model": "手数料1bp(片道)と価格差2bpだけの、往復4bpの費用の模型を作る"},
#   "引数": {},
#   "戻り値": ["費用の模型"]
# }
def flat_model() -> CostModel:
    return CostModel(
        fee_oneway_bp={"T": 1.0},
        spread_bp={"median": {"T": np.full(24, 2.0)}, "p75": {"T": np.full(24, 3.0)}},
        slip_notional=np.array([1e4, 1e5]),
        slip_curves={"T": np.zeros(2)},
        slip_fallback="T",
        carry_rate=0.0,
        carry_hour_jst=6,
    )


# {
#   "責務": {"_case": "乱数の価格から、1足の材料を作る"},
#   "引数": {"close": "終値の配列"},
#   "戻り値": ["prepareの結果"]
# }
def _case(close):
    n = len(close)
    bars = {
        "t_end": HOUR * np.arange(1, n + 1, dtype=np.int64),
        "c": close,
        "h": close * 1.001,
        "l": close * 0.999,
    }
    return bm.prepare(bars, HOUR, "T", "gmo_leverage", flat_model(), np.full(n, 1000.0))


# {
#   "責務": {"test_signed_moves_match_breakeven_pairs": "次の足との対応が損益分岐の測定と同じ"},
#   "引数": {},
#   "戻り値": []
# }
def test_signed_moves_match_breakeven_pairs():
    t_end = np.array([HOUR, 2 * HOUR, 900 * HOUR, 901 * HOUR], dtype=np.int64)
    close = np.array([100.0, 99.0, 150.0, 153.0])
    idx, entry, hold, ret = bm.signed_moves(t_end, close, HOUR)
    assert idx.tolist() == [0, 2]
    assert entry.tolist() == [HOUR, 900 * HOUR]
    assert hold.tolist() == [HOUR, HOUR]
    assert ret == pytest.approx([-0.01, 0.02])
    other = bm.bc.next_bar_moves(t_end, close, HOUR)
    assert other[0].tolist() == entry.tolist()


# {
#   "責務": {"test_positions_do_not_use_future": "後の足と予想を変えても前の建玉は同じ"},
#   "処理": ["添字600以降の価格・予想・自信を書き換え、600までの建玉を比べる"],
#   "引数": {},
#   "戻り値": []
# }
def test_positions_do_not_use_future():
    rng = np.random.default_rng(1)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, 1000)))
    changed = close.copy()
    changed[601:] = changed[601:] * np.exp(np.cumsum(rng.normal(0, 0.05, len(changed) - 601)))
    n = len(close) - 1
    true = np.sign(np.diff(close))
    s = np.where(rng.random(n) < 0.6, true, -true)
    q = 0.5 + 0.3 * rng.random(n)
    s2, q2 = s.copy(), q.copy()
    s2[601:] = -s2[601:]
    q2[601:] = 0.99
    a, b = _case(close), _case(changed)
    for method in bm.METHODS:
        pa = bm.positions(method, a, s, q)
        pb = bm.positions(method, b, s2, q2)
        assert np.array_equal(pa[:601], pb[:601]), method
        assert np.any(pa != 0), method


# {
#   "責務": {"test_cost_is_charged_per_position_segment": "持ち続ける方法の費用は入れ替えの分だけ"},
#   "引数": {},
#   "戻り値": []
# }
def test_cost_is_charged_per_position_segment():
    case = _case(np.full(9, 100.0))  # 値動き0。損益は費用だけになる
    pos = np.array([1, 1, 1, -1, -1, 0, 1, 1], dtype=float)
    net, trades = bm.evaluate(case, pos, "hold", case["gap"])
    assert trades.sum() == 3
    assert net.sum() == pytest.approx(-3 * 40.0)  # 往復4bp × 10万円
    assert np.flatnonzero(trades).tolist() == [0, 3, 6]
    net, trades = bm.evaluate(case, pos, "bar", case["gap"])
    assert trades.sum() == 7
    assert net.sum() == pytest.approx(-7 * 40.0)
    # 建玉の量を半分にすると費用も半分
    net, _ = bm.evaluate(case, pos * 0.5, "bar", case["gap"])
    assert net.sum() == pytest.approx(-7 * 20.0)


# {
#   "責務": {"test_hold_cost_matches_canonical": "持ち続けた区間の費用が正本の1件の値と一致する"},
#   "引数": {},
#   "戻り値": []
# }
def test_hold_cost_matches_canonical():
    n = 100
    close = np.full(n, 100.0)
    model = load_cost_model()
    bars = {"t_end": HOUR * np.arange(1, n + 1), "c": close, "h": close, "l": close}
    case = bm.prepare(bars, HOUR, "BTC", "gmo_leverage", model, np.zeros(n))
    pos = np.ones(n - 1)
    net, _ = bm.evaluate(case, pos, "hold", case["gap"])
    one = roundtrip_cost_bp("BTC", "gmo_leverage", HOUR, 100_000, int((n - 1) * HOUR), model=model)
    assert one.carry_bp > 0
    assert net.sum() == pytest.approx(-one.total_bp * 10)


# {
#   "責務": {"test_position_rules": "E・D・Q2の入れ替えの規則"},
#   "引数": {},
#   "戻り値": []
# }
def test_position_rules():
    case = _case(np.full(9, 100.0))
    s = np.array([1, -1, 1, -1, -1, -1, 1, 1], dtype=float)
    q = np.array([0.5, 0.9, 0.9, 0.5, 0.9, 0.5, 0.5, 0.9])
    assert bm.positions("E2", case, s, q).tolist() == [1, 1, 1, 1, -1, -1, -1, 1]
    case["fc_bp"] = np.full(8, 10.0)  # (2×0.9−1)×10 = 8bp > 費用4bp
    case["cost_nom"] = np.full(8, 4.0)
    assert bm.positions("Q2", case, s, q).tolist() == [0, -1, 1, 1, -1, -1, -1, 1]
    assert bm.positions("Q1", case, s, q).tolist() == [0, -1, 1, 0, -1, 0, 0, 1]
    assert bm.positions("Q5", case, s, q).tolist() == [0, -1, 1, 0, -1, -1, 0, 1]


# {
#   "責務": {"test_hit_rate_uses_only_past_bars": "的中率の推定は前の足だけで、足りない間はNaN"},
#   "引数": {},
#   "戻り値": []
# }
def test_hit_rate_uses_only_past_bars():
    n = bm.MIN_HIT_BARS
    ret = np.r_[np.full(n, 0.01), 0.0, -0.01, 0.01]
    s = np.r_[np.full(n, 1.0), 1.0, 1.0, 1.0]
    s[:10] = -1.0
    p = bm.past_hit_rate(s, ret)
    assert np.isnan(p[:n]).all()  # 前の足がMIN_HIT_BARS本に満たない
    assert p[n] == pytest.approx((n - 10) / n)
    assert p[n + 1] == p[n]  # 値動き0の足は数えない
    assert p[n + 2] == pytest.approx((n - 10) / (n + 1))  # 直前の外れが入る


# {
#   "責務": {"test_c_and_d_wait_for_past_accuracy": "CとDは過去の的中率が分かるまで建てない"},
#   "処理": ["全部当たる予想は推定できた足から建て、全部外れる予想は建てない"],
#   "引数": {},
#   "戻り値": []
# }
def test_c_and_d_wait_for_past_accuracy():
    rng = np.random.default_rng(7)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, 400)))
    case = _case(close)
    true = np.sign(case["ret"])
    q = np.full(len(true), 0.9)
    for method in ("C", "D"):
        right = bm.positions(method, case, true, q)
        assert not right[: bm.MIN_HIT_BARS].any(), method
        assert right[bm.MIN_HIT_BARS :].any(), method
        assert not bm.positions(method, case, -true, q).any(), method


# {
#   "責務": {"test_signal_is_calibrated": "表示の自信と的中率が合い、自信過剰だけずれる"},
#   "引数": {},
#   "戻り値": []
# }
def test_signal_is_calibrated():
    ret = np.random.default_rng(2).normal(0, 1, 400_000)
    for sc in bm.SCENARIOS:
        s, q = bm.make_signal(ret, sc, np.random.default_rng(3))
        hit = s * np.sign(ret) > 0
        assert hit.mean() == pytest.approx(sc["p"], abs=0.006), sc["name"]
        if sc["over"]:
            assert q.mean() - hit.mean() > 0.01
        else:
            assert q.mean() == pytest.approx(hit.mean(), abs=0.006), sc["name"]
            high = q > np.quantile(q, 0.9)
            if high.any():
                assert hit[high].mean() == pytest.approx(q[high].mean(), abs=0.01)


# {
#   "責務": {"test_signal_prefix_is_stable": "後の値幅を変えても、前の仮の信号は同じ"},
#   "引数": {},
#   "戻り値": []
# }
def test_signal_prefix_is_stable():
    ret = np.random.default_rng(4).normal(0, 1, 500)
    other = ret.copy()
    other[300:] = -other[300:]
    for sc in bm.SCENARIOS:
        a = bm.make_signal(ret, sc, np.random.default_rng(5))
        b = bm.make_signal(other, sc, np.random.default_rng(5))
        assert np.array_equal(a[0][:300], b[0][:300])
        assert np.array_equal(a[1], b[1])


# {
#   "責務": {"test_ruin_stops_at_capital": "累積の損が元手に達したら破産にして止める"},
#   "引数": {},
#   "戻り値": []
# }
def test_ruin_stops_at_capital():
    entry = HOUR * np.arange(5, dtype=np.int64)
    net = np.array([1000.0, -60_000.0, -50_000.0, 90_000.0, 1.0])
    trades = np.ones(5)
    m = bm.metrics(net, trades, entry, np.full(5, HOUR))
    years = 5 * HOUR / bm.YEAR_MS
    assert m["ruin_ms"] == 2 * HOUR
    assert m["yen"] == pytest.approx(-100_000 / years)
    assert m["mdd"] == pytest.approx(110_000.0)
    assert m["trades"] == 3


# {
#   "責務": {"test_maker_fills_only_through_limit": "指値は価格が通り抜けた時だけ約定する"},
#   "引数": {},
#   "戻り値": []
# }
def test_maker_fills_only_through_limit():
    case = _case(np.full(5, 100.0))
    case["low_next"] = np.array([99.0, 100.0, 99.995, 99.0])
    case["high_next"] = np.array([100.0, 101.0, 101.0, 100.0])
    pos = np.array([1.0, 1.0, 1.0, -1.0])
    # 価格差2bpなので、買いは99.99、売りは100.01を超える必要がある
    assert bm.maker_fill(case, pos).tolist() == [1.0, 0.0, 0.0, 0.0]


# {
#   "責務": {"test_measure_symbol_ignores_rows_after_discovery": "境界以後の行は結果を変えない"},
#   "引数": {"tmp_path": "一時フォルダ"},
#   "戻り値": []
# }
def test_measure_symbol_ignores_rows_after_discovery(tmp_path):
    end = bm.bc.discovery_end_ms("crypto")
    results = []
    for after in (100, 900):
        path = tmp_path / f"{after}.sqlite3"
        bars = []
        for i in range(-600, 600):
            price = Decimal(str((100 + (i * 7) % 5) if i < 0 else after + i % 7))
            t = end + i * 60_000
            bars.append(
                Bar("gmo_crypto", "BTC_JPY", t, "trade", price, price, price, price, "file")
            )
        with Store(path) as store:
            store.upsert_bars(bars)
        with Store.read_only(path) as store:
            results.append(
                bm.measure_symbol(
                    store, "crypto", "gmo_crypto", "BTC_JPY", "BTC", load_cost_model(), None
                )
            )
    assert results[0] == results[1]
    cell = results[0]["frames"]["1m"]["scenarios"][bm.SCENARIOS[0]["name"]]
    assert set(cell["methods"]) == set(ALL_METHODS)


# {
#   "責務": {"test_summary_counts_red_a_and_split_half": "要約がAの赤字と別の方法の黒字を数える"},
#   "引数": {},
#   "戻り値": []
# }
def test_summary_counts_red_a_and_split_half():
    def row(yen, y1, y2, trades=100.0):
        return {"yen": yen, "y1": y1, "y2": y2, "trades": trades, "ruin": 0.0}

    methods = {m: row(-10.0, -10.0, -10.0) for m in ALL_METHODS}
    methods["B"] = row(5.0, 3.0, -2.0)
    methods["Q1"] = row(8.0, 1.0, 9.0)
    frame = {"n": 100, "exact_next_share": 1.0, "scenarios": {}}
    for sc in bm.SCENARIOS:
        frame["scenarios"][sc["name"]] = {"methods": methods}
    result = {"symbols": [{"symbol": "T", "status": "ok", "frames": {"1h": frame}}]}
    s = bm.summarize_results(result)[bm.SCENARIOS[0]["name"]]
    assert s["target"] == 1
    assert s["a_red"] == 1
    assert s["a_red_other_black"] == 1
    assert s["a_red_noconf_black"] == 1
    assert s["frames"]["1h"]["best"] == "Q1"
    assert s["split"]["chosen_positive"] == 0  # 前半はB、後半は-2
    assert s["split"]["chosen_never_traded"] == 0
    assert s["split"]["chosen_idle_second_half"] == 0
    for trades, never, idle in ((0.0, 1, 0), (40.0, 0, 1)):
        methods["B"] = row(0.0, 3.0, 0.0, trades)
        s = bm.summarize_results(result)[bm.SCENARIOS[0]["name"]]
        assert s["split"]["chosen_never_traded"] == never
        assert s["split"]["chosen_idle_second_half"] == idle
    assert s["split"]["hindsight_positive"] == 1
