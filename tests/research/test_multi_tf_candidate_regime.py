import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

_root = Path(__file__).resolve().parents[2]
_dir = _root / "scripts" / "research"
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
rg = _load("multi_tf_regime")
hold = _load("multi_tf_hold")
cr = _load("multi_tf_candidate_regime")

MIN = 60000
T0 = scan.to_ms("2024-01-01")


# {
#   "責務": {"_agg": "テスト用の連続1分足から5分足の集約を作る"},
#   "引数": {"n": "1分足の本数", "seed": "乱数の種", "tweak_from": "この行以降の変化を5倍にする"},
#   "戻り値": {"agg": "aggregateの結果"}
# }
def _agg(n=40000, seed=0, tweak_from=None):
    rng = np.random.default_rng(seed)
    r = rng.normal(0, 1e-4, n)
    if tweak_from is not None:
        r[tweak_from:] *= 5
    c = 100 * np.exp(np.cumsum(r))
    o = np.r_[100.0, c[:-1]]
    h = np.maximum(o, c) * 1.00005
    lo = np.minimum(o, c) * 0.99995
    ts = T0 + np.arange(n) * MIN
    return scan.aggregate(ts, o, h, lo, c, 5)


# {
#   "責務": {"test_region_list_is_18_and_family_234": "暗号資産の区分は18で、13候補との積が234"},
#   "引数": {},
#   "戻り値": []
# }
def test_region_list_is_18_and_family_234():
    assert len(cr.region_list()) == 18
    assert len(cr.CANDIDATES) == 13
    assert len(cr.region_list()) * len(cr.CANDIDATES) == 234


# {
#   "責務": {"test_regimes_do_not_use_future": "後の行を書き換えても、前の取引の局面が変わらない"},
#   "引数": {},
#   "戻り値": []
# }
def test_regimes_do_not_use_future():
    base = _agg(40000, 1)
    changed = _agg(40000, 1, tweak_from=30000)
    d0 = T0
    d1 = T0 + 20000 * MIN  # 発見の終わり(変更はこれより後)
    bounds = (d0, d1, d1, T0 + 40000 * MIN)
    a = cr.candidate_trades(base, "bin3", 5, bounds)
    b = cr.candidate_trades(changed, "bin3", 5, bounds)
    # 発見期間の取引は後の行の変更の影響を受けない(局面も損益も同じ)
    assert a["vol_threshold"] == b["vol_threshold"]
    assert np.array_equal(a["disc"]["net"], b["disc"]["net"])
    for fam in rg.FAMILIES:
        assert np.array_equal(a["disc"]["lab"][fam], b["disc"]["lab"][fam]), fam
    # 局面そのものも、変更より前の足では同じ
    cut = 30000 // 5 - 2
    la = rg.regime_labels(base, "crypto", 2.2e-4)
    lb = rg.regime_labels(changed, "crypto", 2.2e-4)
    for fam in rg.FAMILIES:
        assert np.array_equal(la[fam][0][:cut], lb[fam][0][:cut]), fam
    # 検査が空振りでないこと(後ろは実際に変わる)
    assert not np.array_equal(la["vol"][0][cut + 10 :], lb["vol"][0][cut + 10 :])


# {
#   "責務": {"test_trades_do_not_overlap": "取引が重ならない(次の建て位置が前の閉じる位置以後)"},
#   "引数": {},
#   "戻り値": []
# }
def test_trades_do_not_overlap():
    agg = _agg(40000, 4)
    k, t, c, step = agg["k"], agg["t"], agg["c"], agg["step_ms"]
    r = scan.log_returns(k, c)
    z = scan.standardize(r)
    edges = scan.fit_edges("bin3", r, z, t + step <= T0 + 40000 * MIN)
    code = scan.state_codes("bin3", r, z, edges)
    for H in (5, 20):
        tr = hold.select_trades(code, k, t, c, step, H, T0, T0 + 40000 * MIN)
        assert len(tr["idx"]) > 10
        assert np.all(np.diff(tr["idx"]) >= H)


# {
#   "責務": {"test_hac_and_bh_match_existing": "HACとBHが既存の実装と一致する"},
#   "引数": {},
#   "戻り値": []
# }
def test_hac_and_bh_match_existing():
    from fx_trader.analysis.inference_overfit import hac_tstat

    rng = np.random.default_rng(0)
    y = rng.normal(0.2, 1.0, 300)
    mt = cr.mean_test(y, 5)
    ref = hac_tstat(y, 5)
    assert mt["t"] == pytest.approx(ref["t"])
    assert mt["p"] == pytest.approx(ref["p_one_sided"])
    # 差のHAC t値を、statsmodelsのOLS(HAC、Bartlett核、補正なし)と比べる
    sm = pytest.importorskip("statsmodels.api")
    ind = rng.random(300) < 0.3
    y2 = y + 0.5 * ind
    res = sm.OLS(y2, sm.add_constant(ind.astype(float))).fit(
        cov_type="HAC", cov_kwds={"maxlags": 5, "use_correction": False}
    )
    dt = cr.diff_test(y2, ind, 5)
    assert dt["diff"] == pytest.approx(res.params[1])
    assert dt["t"] == pytest.approx(res.tvalues[1], rel=1e-8)
    # BHは手計算と一致(m=4: 0.01,0.02,0.03,0.5)
    p = np.array([0.5, 0.01, 0.03, 0.02])
    q = scan.bh_adjust(p)
    assert q == pytest.approx([0.5, 0.04, 0.04, 0.04])


# {
#   "責務": {"test_finalize_four_conditions": "4条件のうち1つでも欠ければ合格にならない"},
#   "引数": {},
#   "戻り値": []
# }
def test_finalize_four_conditions():
    def unit(**kw):
        u = {
            "judged": True,
            "n_trades": 100,
            "mean_bp": 5.0,
            "all_mean_bp": 1.0,
            "p_mean": 1e-6,
            "p_diff": 1e-6,
            "yen_per_year": 100.0,
        }
        u.update(kw)
        return u

    units = [unit(), unit(n_trades=20, judged=False), unit(mean_bp=0.5), unit(yen_per_year=-1.0)]
    units += [unit(p_mean=0.9, p_diff=0.9) for _ in range(5)]
    s = cr.finalize_units(units)
    assert units[0]["verdict"] == "pass"
    assert units[1]["verdict"] == "reference"
    assert units[2]["verdict"] != "pass"  # 全取引の平均以下
    assert units[3]["verdict"] != "pass"  # 円がマイナス
    assert units[4]["verdict"] != "pass"
    assert s["family_size"] == 9
    assert s["passed"] == 1


# {
#   "責務": {"test_reproduces_stage_2b": "13候補の取引列(向きを掛ける前の件数)が段階2bと一致する"},
#   "処理": ["実データの建てる前の取引数を、段階2bの件数と照合する。データが無ければ飛ばす",
#            "向きは2b(次の1足)と2c(H足)で違うため、損益は比べない"],
#   "引数": {},
#   "戻り値": []
# }
def test_reproduces_stage_2b():
    hold_json = _root / "results" / "discovery" / "multi_tf_hold.json"
    if not hold_json.exists() or not Path(scan.DEFAULT_DB).exists():
        pytest.skip("データか段階2bの結果が無い")
    exp = {
        (u["asset"], u["symbol"], u["frame"], u["rep"], u["H"]): sum(u["cond_n_conf"])
        for u in json.loads(hold_json.read_text(encoding="utf-8"))["units"]
    }
    db = scan.open_readonly(scan.DEFAULT_DB)
    cfg = scan.ASSETS["crypto"]
    d0, d1 = scan.to_ms(cfg["disc_start"]), scan.to_ms(cfg["disc_end"])
    c0, c1 = scan.to_ms(scan.CONF_START), scan.to_ms(scan.CONF_END)
    by = {}
    for cand in cr.CANDIDATES:
        by.setdefault(cand[1], []).append(cand)
    checked = 0
    for sym, items in by.items():
        ts, o, h, lo, c = scan.load_minutes(db, "crypto", sym, d0, c1)
        assert int(ts.max()) < scan.to_ms(scan.HOLD_OUT)
        aggs = {}
        for cand in items:
            fr, rep, H = cand[2], cand[3], cand[4]
            if fr not in aggs:
                aggs[fr] = scan.aggregate(ts, o, h, lo, c, scan.FRAMES[fr], 0)
            tr = cr.candidate_trades(aggs[fr], rep, H, (d0, d1, c0, c1))
            assert tr["conf"]["nominal"] == exp[cand], cand
            checked += 1
    assert checked == 13
