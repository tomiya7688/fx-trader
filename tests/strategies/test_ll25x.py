# {
#   "責務": {"test_ll25x": "先行遅行の拡張の集計(scripts/research/ll25x_eval.py)の部品を、合成の取引で確かめる"}
# }
import importlib.util
import sys
from pathlib import Path

import numpy as np

_DIR = Path(__file__).resolve().parents[2] / "scripts" / "research"


# {
#   "責務": {"_load": "研究スクリプトをモジュールとして読む"},
#   "戻り値": {"mod": "ll25x_eval のモジュール"}
# }
def _load():
    sys.path.insert(0, str(_DIR))
    spec = importlib.util.spec_from_file_location("ll25x_eval_t", _DIR / "ll25x_eval.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# {
#   "責務": {"test_subset_and_book": "銘柄で流れを絞り、統合の表にできることを確かめる"}
# }
def test_subset_and_book():
    m = _load()
    d = np.arange(10, 15)
    s = {
        "BTC_lev_jump_both_l1_w10_s3_h30": ("g1", d, np.ones(5), np.ones(5, int)),
        "SOL_lev_jump_both_l1_w10_s3_h30": ("g2", d, -np.ones(5), np.ones(5, int)),
    }
    assert list(m.subset(s, ("SOL",))) == ["SOL_lev_jump_both_l1_w10_s3_h30"]
    book = m.to_book(m.subset(s, ("BTC", "SOL")))
    assert book.pnl.shape == (5, 2)
    assert book.active.all()


# {
#   "責務": {"test_per_trade_breakdown": "1回あたりの費用が、往復の手数料とスプレッドの割合で出ることを確かめる"}
# }
def test_per_trade_breakdown():
    m = _load()
    t = {
        "fam": np.zeros(4, np.int8), "sym": np.array([3, 3, 4, 4], np.int8),
        "gross": np.array([10.0, 6.0, 4.0, 0.0]),
    }  # fmt: skip
    r = m.per_trade_breakdown(t, "lev_sp0")
    assert r["SOL"]["gross"] == 8.0 and r["SOL"]["cost"] == 6.0 and r["SOL"]["net"] == 2.0
    assert r["DOGE"]["net"] == -4.0 and r["DOGE"]["win_trade"] == 0.0
    r100 = m.per_trade_breakdown(t, "lev_sp100")
    assert abs(r100["SOL"]["cost"] - (6.0 + 5.1)) < 1e-9


# {
#   "責務": {"test_vol_bins": "動きの3分位で、低い日の勝率が分かれることを確かめる"}
# }
def test_vol_bins():
    m = _load()
    vol = np.arange(9, dtype=float)
    ew = np.array([-1, -1, -1, 1, 1, -1, 1, 1, 1], float)
    rows = m.vol_bins(ew, vol)
    assert [r["days"] for r in rows] == [3, 3, 3]
    assert rows[0]["win"] == 0.0 and rows[2]["win"] == 1.0


# {
#   "責務": {"test_window_stats": "最後のN日を分母Nで数えることを確かめる"}
# }
def test_window_stats():
    m = _load()
    x = np.array([5.0, 1.0, -1.0, 2.0, 0.0])
    r = m.window_stats(x, 4)
    assert r["active"] == 3 and abs(r["cal_win"] - 0.5) < 1e-9
