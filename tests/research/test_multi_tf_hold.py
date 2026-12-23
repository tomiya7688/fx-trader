import importlib.util
import sys
from pathlib import Path

import numpy as np

_dir = Path(__file__).resolve().parents[2] / "scripts" / "research"
sys.path.insert(0, str(_dir))


# {
#   "責務": {"_load": "スクリプトをファイルから読み込む"},
#   "引数": {"name": "モジュール名"},
#   "戻り値": {"mod": "読み込んだモジュール"}
# }
def _load(name):
    s = importlib.util.spec_from_file_location(name, _dir / f"{name}.py")
    mod = importlib.util.module_from_spec(s)
    sys.modules[name] = mod
    s.loader.exec_module(mod)
    return mod


scan = _load("multi_tf_scan")
hold = _load("multi_tf_hold")

STEP = 60000
T0 = scan.to_ms("2024-01-01")


# {
#   "責務": {"_agg": "テスト用に、終値の対数の変化から足の配列(aggregate互換)を直接作る"},
#   "引数": {"r": "足ごとの対数の変化"},
#   "戻り値": {"agg": "k,t,c,step_msを持つdict"}
# }
def _agg(r):
    n = len(r)
    c = 100 * np.exp(np.cumsum(r))
    k = np.arange(n, dtype=np.int64) + T0 // STEP
    return {"k": k, "t": k * STEP, "c": c, "step_ms": STEP}


# {
#   "責務": {"_regime_series": "数十足の保有で初めて効く系列(ゆっくり切り替わる傾き+雑音)を作る"},
#   "引数": {"n": "足数", "seed": "乱数の種"},
#   "戻り値": {"r": "対数の変化"}
# }
def _regime_series(n=40000, seed=3):
    rng = np.random.default_rng(seed)
    drift = np.repeat(rng.choice([-3e-4, 3e-4], size=n // 300 + 1), 300)[:n]
    return drift + rng.normal(0, 5e-4, n)


# {
#   "責務": {"test_trades_do_not_overlap": "1取引の終わりの後に次の建てが始まる"},
#   "引数": {},
#   "戻り値": []
# }
def test_trades_do_not_overlap():
    n = 100
    agg = _agg(np.random.default_rng(0).normal(0, 1e-3, n))
    code = np.zeros(n, dtype=np.int8)
    for H in (1, 5, 20):
        tr = hold.select_trades(code, agg["k"], agg["t"], agg["c"], STEP, H, T0, T0 + 10**12)
        idx = tr["idx"]
        assert len(idx) > 0
        assert np.all(np.diff(idx) >= H)
        assert idx[0] == 0
        assert np.all(np.diff(idx) == H)  # 欠けのない系列では、閉じた次の判断で再び建てる


# {
#   "責務": {"test_h1_matches_stage1": "H=1の損益が段階1のrule_pnlと一致する"},
#   "引数": {},
#   "戻り値": []
# }
def test_h1_matches_stage1():
    r = _regime_series(30000, 5)
    agg = _agg(r)
    bounds = (T0, T0 + 15000 * STEP, T0 + 15000 * STEP, T0 + 30000 * STEP)
    for rep in ("bin2", "bin3", "logret"):
        old = scan.scan_series(agg, rep, bounds, 200, 11, "shift")["rule"]
        new = hold.evaluate_unit(agg, rep, bounds, 1, 200, 11)
        assert new["n_trades"] == old["n_trades"], rep
        assert abs(new["net_bp"] - old["net_bp"]) < 1e-9, rep
        assert abs(new["gross_bp"] - old["gross_bp"]) < 1e-9, rep
        assert abs(new["yen_per_year"] - old["yen_per_year"]) < 1e-6, rep


# {
#   "責務": {"test_entry_state_does_not_use_later_rows": "後の行を変えても前の建ての状態と損益が変わらない"},
#   "引数": {},
#   "戻り値": []
# }
def test_entry_state_does_not_use_later_rows():
    r = _regime_series(5000, 7)
    r2 = r.copy()
    r2[3000:] *= -4.0
    H = 5
    out = []
    for rr in (r, r2):
        agg = _agg(rr)
        z = scan.standardize(scan.log_returns(agg["k"], agg["c"]))
        code = scan.state_codes("bin3", scan.log_returns(agg["k"], agg["c"]), z, np.empty(0))
        out.append(hold.select_trades(code, agg["k"], agg["t"], agg["c"], STEP, H, T0, T0 + 10**12))
    ia, ib = out
    keep = ia["idx"] + H < 3000
    assert keep.sum() > 100
    n = int(keep.sum())
    assert np.array_equal(ia["idx"][:n], ib["idx"][:n])
    assert np.array_equal(ia["a"][:n], ib["a"][:n])
    assert np.allclose(ia["x"][:n], ib["x"][:n])
    # 後ろは実際に変わっている(空振りでないことの確認)
    assert not np.allclose(ia["x"][n + 5 :], ib["x"][n + 5 :])


# {
#   "責務": {"test_cost_per_round_trip": "費用が取引ごとに往復COST_BPだけ引かれる"},
#   "引数": {},
#   "戻り値": []
# }
def test_cost_per_round_trip():
    a = np.array([0, 1, 0, 1])
    x = np.array([30.0, -20.0, 10.0, -40.0])
    direction = np.array([1.0, -1.0])
    res = hold.apply_rule(direction, a, x, years=1.0)
    gross = (30 + 20 + 10 + 40) / 4
    assert res["n_trades"] == 4
    assert abs(res["gross_bp"] - gross) < 1e-12
    assert abs(res["net_bp"] - (gross - scan.COST_BP)) < 1e-12
    assert abs(res["yen_per_year"] - scan.RULE_CAPITAL_YEN * (gross - 10) / 1e4 * 4) < 1e-9
    # 向きが0の状態は建てず、費用も引かれない
    res0 = hold.apply_rule(np.array([0.0, -1.0]), a, x, years=1.0)
    assert res0["n_trades"] == 2


# {
#   "責務": {"test_longer_hold_detected": "保有を延ばした方が有利な系列で、その効果を検出できる"},
#   "引数": {},
#   "戻り値": []
# }
def test_longer_hold_detected():
    agg = _agg(_regime_series(40000, 3))
    bounds = (T0, T0 + 20000 * STEP, T0 + 20000 * STEP, T0 + 40000 * STEP)
    u1 = hold.evaluate_unit(agg, "bin2", bounds, 1, 500, 21)
    u20 = hold.evaluate_unit(agg, "bin2", bounds, 20, 500, 21)
    assert u1["net_bp"] < 0  # 1足では費用に負ける
    assert u20["net_bp"] > 0  # 20足なら費用の後でもプラス
    assert u20["p_disc"] < 0.05
    assert u20["judged"] and u20["same_direction"]
    assert u20["yen_per_year"] > 0


# {
#   "責務": {"test_small_count_not_judged": "件数30未満の単位は判定に使われない"},
#   "引数": {},
#   "戻り値": []
# }
def test_small_count_not_judged():
    assert not hold.is_judged(29, 100, 2, 2, 2)
    assert not hold.is_judged(100, 29, 2, 2, 2)
    assert not hold.is_judged(100, 100, 2, 1, 2)  # 発見で建てた状態が1つ
    assert hold.is_judged(30, 30, 2, 2, 2)
    # 短い系列のH=20は件数不足で参考になる
    agg = _agg(_regime_series(1000, 4))
    bounds = (T0, T0 + 500 * STEP, T0 + 500 * STEP, T0 + 1000 * STEP)
    u = hold.evaluate_unit(agg, "bin2", bounds, 20, 100, 5)
    assert not u["judged"]
    units = [u]
    hold.finalize_hold(units)
    assert units[0]["verdict"] == "reference"
    assert units[0]["q_disc"] == 1.0


# {
#   "責務": {"test_reproducible_with_seed": "乱数の種を固定すると同じ結果になる"},
#   "引数": {},
#   "戻り値": []
# }
def test_reproducible_with_seed():
    agg = _agg(_regime_series(20000, 9))
    bounds = (T0, T0 + 10000 * STEP, T0 + 10000 * STEP, T0 + 20000 * STEP)
    a = hold.evaluate_unit(agg, "bin3", bounds, 5, 300, 77)
    b = hold.evaluate_unit(agg, "bin3", bounds, 5, 300, 77)
    assert a == b


# {
#   "責務": {"test_finalize_family_size": "BHの族の大きさは全単位の数で、合格は4条件すべてが必要"},
#   "引数": {},
#   "戻り値": []
# }
def test_finalize_family_size():
    def mk(p, net, same):
        return {"judged": True, "p_disc": p, "net_bp": net, "same_direction": same}

    units = [mk(1e-4, 5.0, True), mk(1e-4, -1.0, True), mk(1e-4, 5.0, False), mk(0.9, 5.0, True)]
    s = hold.finalize_hold(units)
    assert s["trials"] == 4
    assert [u["verdict"] for u in units] == ["pass", "discovery_only", "discovery_only", "fail"]


# {
#   "責務": {"test_close_state_is_hold_return": "閉じる時の状態はH足の変化の符号化で、閉じる足1本の状態ではない"},
#   "引数": {},
#   "戻り値": []
# }
def test_close_state_is_hold_return():
    agg = _agg(_regime_series(3000, 2))
    k, t, c = agg["k"], agg["t"], agg["c"]
    H = 5
    code_b, _ = hold.hold_return_codes("bin2", k, c, t, STEP, H, T0 + 10**12)
    j = np.arange(H, len(c))
    expect = (np.log(c[j] / c[j - H]) > 0).astype(np.int8)
    assert np.array_equal(code_b[H:], expect)
    # H=1は段階1の状態と同じ
    r = scan.log_returns(k, c)
    z = scan.standardize(r)
    c1, _ = hold.hold_return_codes("bin3", k, c, t, STEP, 1, T0 + 10**12)
    assert np.array_equal(c1, scan.state_codes("bin3", r, z, np.empty(0)))
