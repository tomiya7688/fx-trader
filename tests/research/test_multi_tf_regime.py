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
rg = _load("multi_tf_regime")

MIN = 60000
T0 = scan.to_ms("2024-01-01")


# {
#   "責務": {"_agg": "テスト用の連続1分足から5分足の集約を作る"},
#   "引数": {"n": "1分足の本数", "seed": "乱数の種", "tweak_from": "この行以降の変化を2倍にする(Noneなら変えない)"},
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
#   "責務": {"test_regime_labels_do_not_use_future": "後の行を変えても、前の局面の値が変わらない"},
#   "引数": {},
#   "戻り値": []
# }
def test_regime_labels_do_not_use_future():
    base = _agg(40000, 1)
    changed = _agg(40000, 1, tweak_from=30000)  # 1分足の30000行目以降だけを変える
    cut = 30000 // 5 - 2  # 変更より前の5分足
    a = rg.regime_labels(base, "fx", vol_thr=2.2e-4)
    b = rg.regime_labels(changed, "fx", vol_thr=2.2e-4)
    for fam in rg.FAMILIES:
        assert np.array_equal(a[fam][0][:cut], b[fam][0][:cut]), fam
    # 後ろは実際に変わっている(検査が空振りでないことの確認)
    assert not np.array_equal(a["vol"][0][cut + 10 :], b["vol"][0][cut + 10 :])


# {
#   "責務": {"test_threshold_uses_discovery_only": "確認期間の値を変えても閾値が変わらない"},
#   "引数": {},
#   "戻り値": []
# }
def test_threshold_uses_discovery_only():
    base = _agg(40000, 2)
    changed = _agg(40000, 2, tweak_from=30000)
    d0 = T0
    d1 = T0 + 29000 * MIN  # 発見の終わり(変更はこれより後)
    t1 = rg.fit_vol_threshold(base, d0, d1)
    t2 = rg.fit_vol_threshold(changed, d0, d1)
    assert t1 == t2
    assert t1 > 0
    # 発見の中を変えると閾値は変わる
    t3 = rg.fit_vol_threshold(_agg(40000, 2, tweak_from=5000), d0, d1)
    assert t3 != t1


# {
#   "責務": {"test_session_and_weekday_buckets": "時間帯と曜日の区分が事前登録どおり"},
#   "引数": {},
#   "戻り値": []
# }
def test_session_and_weekday_buckets():
    h = 3600000
    day = 86400000
    base = scan.to_ms("2024-01-01")  # 月曜
    ms = np.array([base + x * h for x in (0, 6, 7, 12, 13, 20, 21, 23)])
    assert list(rg.session_bucket(ms)) == [0, 0, 1, 1, 2, 2, 3, 3]
    wd = np.array([base + i * day for i in range(7)])
    assert list(rg.weekday_bucket(wd, "crypto")) == [0, 1, 2, 3, 4, 5, 6]
    assert list(rg.weekday_bucket(wd, "fx")) == [0, 1, 2, 3, 4, -1, -1]
    assert rg.FAMILY_SIZES["fx"] == {"vol": 2, "jump": 2, "session": 4, "weekday": 5, "range": 3}
    assert rg.FAMILY_SIZES["crypto"]["weekday"] == 7


# {
#   "責務": {"test_transition_index_matches_scan": "遷移の取り方が段階1と同じ"},
#   "引数": {},
#   "戻り値": []
# }
def test_transition_index_matches_scan():
    agg = _agg(20000, 3)
    k, t = agg["k"], agg["t"]
    r = scan.log_returns(k, agg["c"])
    z = scan.standardize(r)
    code = scan.state_codes("bin3", r, z, np.empty(0))
    lo, hi = T0, T0 + 15000 * MIN
    idx = rg.transition_index(code, k, t, lo, hi, agg["step_ms"])
    a, b = scan.transitions(code, k, t, lo, hi, agg["step_ms"])
    assert np.array_equal(code[idx], a)
    assert np.array_equal(code[idx + 1], b)


# {
#   "責務": {"_synthetic": "局面0でだけ次の状態が今の状態と一致する人工データを作る"},
#   "引数": {"n": "件数", "share": "局面0の割合", "seed": "乱数の種"},
#   "戻り値": {"a,b,reg": "今の状態・次の状態・局面(0か1)"}
# }
def _synthetic(n=20000, share=0.01, seed=5):
    rng = np.random.default_rng(seed)
    a = rng.integers(0, 2, n)
    reg = (rng.random(n) >= share).astype(np.int8)  # 0が希少な局面
    b = np.where(reg == 0, a, rng.integers(0, 2, n))
    return a, b, reg


# {
#   "責務": {"test_detected_only_when_split_by_regime": "局面で分けた時だけ検出される"},
#   "引数": {},
#   "戻り値": []
# }
def test_detected_only_when_split_by_regime():
    a, b, reg = _synthetic()
    whole = rg.regime_null_test(a, b, np.zeros(len(a), np.int8), 2, 1, 2000, 11)
    assert whole[0]["p"] > 0.05  # 分けないと、希少な局面の関係は薄まって見えない
    split = rg.regime_null_test(a, b, reg, 2, 2, 2000, 11)
    assert split[0]["n"] > 0
    assert split[0]["p"] < 0.01  # 局面0では強く検出される
    assert split[1]["p"] > 0.05  # 局面1は関係なし


# {
#   "責務": {"test_small_units_are_not_judged": "件数30未満の単位は判定に使われない"},
#   "引数": {},
#   "戻り値": []
# }
def test_small_units_are_not_judged():
    assert rg.is_judged(30, 30, 2)
    assert not rg.is_judged(29, 500, 2)
    assert not rg.is_judged(500, 29, 2)
    assert not rg.is_judged(500, 500, 1)
    # 件数20の単位は、完全に一致していてもp=1(検定しない)
    a = np.array([0, 1] * 10)
    reg = np.zeros(20, np.int8)
    out = rg.regime_null_test(a, a.copy(), reg, 2, 1, 500, 1)
    assert out[0]["p"] == 1.0
    # 判定に使わない単位は、BH族の中ではp=1として数え、合格にならない
    units = [
        {"judged": False, "p_disc": 1e-9, "p_conf": 1e-9, "same_direction": True, "net_bp": 5.0},
        {"judged": True, "p_disc": 1e-9, "p_conf": 1e-9, "same_direction": True, "net_bp": 5.0},
    ]
    s = rg.finalize_regime(units)
    assert units[0]["verdict"] == "reference"
    assert units[1]["verdict"] == "pass"
    assert s["trials"] == 2 and s["judged"] == 1 and s["passed"] == 1


# {
#   "責務": {"test_pass_requires_positive_yen_and_same_direction": "合格には同じ向きと費用後の円プラスが要る"},
#   "引数": {},
#   "戻り値": []
# }
def test_pass_requires_positive_yen_and_same_direction():
    base = {"judged": True, "p_disc": 1e-9, "p_conf": 1e-9, "same_direction": True, "net_bp": 1.0}
    units = [
        dict(base),
        dict(base, same_direction=False),
        dict(base, net_bp=-0.1),
        dict(base, p_conf=0.9),
    ]
    rg.finalize_regime(units)
    assert [u["verdict"] for u in units] == [
        "pass",
        "discovery_only",
        "discovery_only",
        "discovery_only",
    ]


# {
#   "責務": {"test_seed_reproducible": "乱数の種を固定すると結果が再現する"},
#   "引数": {},
#   "戻り値": []
# }
def test_seed_reproducible():
    a, b, reg = _synthetic(5000, share=0.3, seed=9)
    r1 = rg.regime_null_test(a, b, reg, 2, 2, 500, 77)
    r2 = rg.regime_null_test(a, b, reg, 2, 2, 500, 77)
    key = lambda out: [(x["p"], x["mi"], x["done"], x["n"]) for x in out]  # noqa: E731
    assert key(r1) == key(r2)
    r3 = rg.regime_null_test(a, b, reg, 2, 2, 500, 78)
    assert [x["p"] for x in r3] != [] and isinstance(r3[0]["p"], float)
