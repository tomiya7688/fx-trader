"""P7の選択規則(selector_weights)の検査: 未来を使わない、確信の条件、top1常時の選び方。"""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np

_PATH = Path(__file__).resolve().parents[2] / "scripts" / "research" / "p7_selection_run.py"
_spec = importlib.util.spec_from_file_location("p7_selection_run", _PATH)
P7 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(P7)


# {
#   "責務": {"_book": "検査用の流れの表を作る"},
#   "引数": {"pnl": "日×流れの損益(bp)"},
#   "戻り値": {"book": "pnlだけを持つ表"}
# }
def _book(pnl: np.ndarray):
    return SimpleNamespace(pnl=pnl)


# {
#   "責務": {"test_no_lookahead": "第t日の判定は、第t日より後の損益を変えても変わらない"},
#   "処理": [
#     "ランダムな損益を作り、ある日以降を大きく書き換えて、前の日の重みと確信が同じことを見る"
#   ],
#   "引数": {},
#   "戻り値": "なし(assertで検査)"
# }
def test_no_lookahead():
    rng = np.random.default_rng(0)
    pnl = rng.normal(0.0, 5.0, size=(200, 6))
    w_ebt = np.full((200, 6), 1.0 / 6)
    W1, conf1, top1a = P7.selector_weights(_book(pnl), w_ebt)
    cut = 150
    pnl2 = pnl.copy()
    pnl2[cut:] += 1000.0
    W2, conf2, top1b = P7.selector_weights(_book(pnl2), w_ebt)
    assert np.array_equal(conf1[:cut], conf2[:cut])
    assert np.array_equal(top1a[:cut], top1b[:cut])
    assert np.allclose(W1[:cut], W2[:cut])


# {
#   "責務": {"test_confident_uses_top1": "1位が2位より0.5bp以上高く正なら、その流れに重み1を置く"},
#   "処理": [
#     "流れ0だけ毎日+10bp、他は毎日0にして、90日を過ぎた日は流れ0が確信で選ばれることを見る"
#   ],
#   "引数": {},
#   "戻り値": "なし(assertで検査)"
# }
def test_confident_uses_top1():
    pnl = np.zeros((120, 3))
    pnl[:, 0] = 10.0
    w_ebt = np.full((120, 3), 1.0 / 3)
    W, conf, top1 = P7.selector_weights(_book(pnl), w_ebt)
    assert not conf[: P7.TRAIL].any()
    assert conf[P7.TRAIL :].all()
    assert (top1[P7.TRAIL :] == 0).all()
    assert np.allclose(W[P7.TRAIL :], np.array([1.0, 0.0, 0.0]))


# {
#   "責務": {"test_gap_blocks_confidence": "差が0.5bp未満なら確信とせず、ebtopkの重みを使う"},
#   "処理": ["流れ0と1の平均差を0.2bpにして、確信が無く重みがebtopkのままであることを見る"],
#   "引数": {},
#   "戻り値": "なし(assertで検査)"
# }
def test_gap_blocks_confidence():
    pnl = np.zeros((120, 2))
    pnl[:, 0] = 1.2
    pnl[:, 1] = 1.0
    w_ebt = np.full((120, 2), 0.5)
    W, conf, _ = P7.selector_weights(_book(pnl), w_ebt)
    assert not conf.any()
    assert np.allclose(W, w_ebt)
