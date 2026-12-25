# {
#   "責務": {"test_modes_stale_writer": "並行する追記で緊急停止と承認が失われないかを確かめる"},
#   "補足": [
#     "画面の緊急停止は別の ModeManager が記録へ直接追記する。実行処理の管理は古い状態のまま動く",
#     "古い状態で承認すると、緊急停止の後に実践が並び、復元時に承認が捨てられる"
#   ]
# }
import pytest
from modes_data import D0, SYMBOL, at, cfg, change

from fx_trader.ledger.journal import load, save
from fx_trader.ledger.records import SCOPE_ALL, ModeChange
from fx_trader.modes.manager import ModeError, ModeManager
from fx_trader.modes.state import make_reason
from fx_trader.storage import Store

OTHER = "EUR_JPY"
SYMBOLS = [SYMBOL, OTHER]
MODEL = change(at(D0, 1), SCOPE_ALL, "evaluation", make_reason("model", ["v1|same"]))


@pytest.fixture
def store(tmp_path):
    with Store(tmp_path / "db" / "fx.sqlite3") as opened:
        yield opened


# {
#   "責務": {"_open": "同じ保存先から、書き手の管理を作る"},
#   "引数": {"store": "保存先"},
#   "戻り値": {"manager": "管理"}
# }
def _open(store):
    return ModeManager.open(store, cfg(order_confirmed=True), SYMBOLS)


# {
#   "責務": {"test_global_approval_refused": "古い管理は、緊急停止の後に全体を承認できない"},
#   "補足": ["銘柄の承認は、拒否の後も記録に残る"],
#   "処理": [
#     "銘柄が実践の状態で、実行処理の管理と画面の管理を開く",
#     "画面の管理が緊急停止を追記した後、実行処理の管理で全体を承認すると拒否される",
#     "記録は増えず、復元すると緊急停止のままで、銘柄は実践のまま残る"
#   ],
#   "引数": {"store": "保存先"},
#   "戻り値": []
# }
def test_global_approval_is_refused_after_another_writer_stopped_everything(store):
    save(store, [MODEL, change(at(D0, 2), SYMBOL, "practice", make_reason("approve"))])
    runtime = _open(store)
    screen = _open(store)
    screen.user_stop(at(D0 + 1, 1))
    before = len(load(store, ModeChange))
    with pytest.raises(ModeError):
        runtime.approve_global(at(D0 + 1, 2))
    assert len(load(store, ModeChange)) == before
    restored = _open(store)
    assert restored.mode(SCOPE_ALL) == "emergency"
    assert restored.mode(SYMBOL) == "practice"
    assert restored.state.resets == 0
