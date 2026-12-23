import importlib.util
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
hold = _load("multi_tf_hold")
rg = _load("multi_tf_regime")
ho = _load("multi_tf_holdout")

MIN = 60000
T0 = scan.to_ms("2024-01-01")


# {
#   "責務": {"_agg": "テスト用の連続1分足の集約を作る"},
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
    return scan.aggregate(ts, o, h, lo, c, 1)


# {
#   "責務": {"test_no_lookahead": "保留の後の行を書き換えても、前の取引の損益と局面が変わらない"},
#   "引数": {},
#   "戻り値": []
# }
def test_no_lookahead():
    base = _agg(30000, 1)
    changed = _agg(30000, 1, tweak_from=25000)
    d0, d1 = T0, T0 + 12000 * MIN
    h0, h1 = d1, T0 + 30000 * MIN
    a = ho.region_trades(base, (d0, d1, h0, h1))
    b = ho.region_trades(changed, (d0, d1, h0, h1))
    assert a["vol_threshold"] == b["vol_threshold"]
    assert np.array_equal(a["disc_net"], b["disc_net"])
    # 変更(25000行目)より十分前に閉じる保留の取引は同じ
    cut = T0 + (25000 - 2 * ho.H) * MIN
    ia, ib = a["hold_t"] < cut, b["hold_t"] < cut
    assert ia.sum() > 5
    assert np.array_equal(a["hold_t"][ia], b["hold_t"][ib])
    assert np.array_equal(a["hold_net"][ia], b["hold_net"][ib])
    # 空振りでないこと(後ろは変わる)
    assert not np.array_equal(a["hold_net"], b["hold_net"])


# {
#   "責務": {"test_trades_no_overlap": "保留の取引は重ならず保留前に建てない"},
#   "引数": {},
#   "戻り値": []
# }
def test_trades_do_not_overlap_and_start_in_holdout():
    agg = _agg(30000, 4)
    d0, d1 = T0, T0 + 12000 * MIN
    h0, h1 = d1, T0 + 30000 * MIN
    tr = ho.region_trades(agg, (d0, d1, h0, h1))
    assert len(tr["hold_t"]) > 5
    assert tr["hold_t"].min() >= h0
    # 局面で絞った後でも、建て時刻の間隔は保有足(H分)以上
    assert np.all(np.diff(tr["hold_t"]) >= ho.H * MIN)


# {
#   "責務": {"test_net_pnl_after_cost": "費用の後の損益=向き×変化−往復費用"},
#   "引数": {},
#   "戻り値": []
# }
def test_net_pnl_after_cost():
    out = ho.net_pnl_bp([1, -1, 1], [25.0, -3.0, -4.0])
    assert out == pytest.approx([15.0, -7.0, -14.0])
    j = ho.judge(np.full(40, 20.0), 0.5)
    assert j["n_trades"] == 40
    assert j["yen_per_year"] == pytest.approx(100000 * 20.0 / 1e4 * 40 / 0.5)
    assert ho.judge(np.full(10, 20.0), 0.5)["conds"][0] is False


# {
#   "責務": {"test_hac_one_sided_p": "HACの片側p値が既存実装と一致する"},
#   "引数": {},
#   "戻り値": []
# }
def test_hac_one_sided_p():
    from scipy import stats

    from fx_trader.analysis.inference_overfit import hac_tstat

    rng = np.random.default_rng(0)
    y = rng.normal(0.5, 1.0, 400)
    r = ho.hac_one_sided(y, 20)
    ref = hac_tstat(y, 20)
    assert r["t"] == pytest.approx(ref["t"])
    assert r["p"] == pytest.approx(stats.norm.sf(ref["t"]))
    assert r["p"] < 0.05
    assert ho.hac_one_sided(-y, 20)["p"] > 0.95
    assert ho.hac_one_sided([1.0], 20)["p"] == 1.0
