"""モードの承認・取り消し・復元の不具合の再現検査。偽の接続だけを使う(実注文・実鍵・通信はしない)。"""

import pytest
from modes_data import SYMBOL, at, cfg, change

from fx_trader.ledger.journal import save
from fx_trader.modes.gate import advance_revocations, confirm_revoked
from fx_trader.modes.manager import ModeError, ModeManager
from fx_trader.modes.state import make_reason
from fx_trader.storage import Store

OTHER = "EUR_JPY"
NOW = at(3, 5)
PRACTICE = [
    change(at(2, 2), scope, "practice", make_reason("approve")) for scope in ("all", SYMBOL, OTHER)
]


@pytest.fixture
def store(tmp_path):
    with Store(tmp_path / "fx.sqlite3") as opened:
        yield opened


# {
#   "責務": {"make": "保存した承認の記録から、本番の口座の管理を作る"},
#   "引数": {"store": "保存先"},
#   "戻り値": {"manager": "本番の口座の管理"}
# }
def make(store):
    save(store, list(PRACTICE))
    return ModeManager.open(store, cfg(), [SYMBOL, OTHER])


# {
#   "責務": {"テスト": "即時決済の取消は業者がない間に完了しないことを確かめる"},
#   "引数": {"store": "保存先(フィクスチャ)"},
#   "戻り値": []
# }
def test_close_now_without_a_real_connection_is_not_completed(store):
    # 即時決済を選んだ本番の取り消しは、業者に接続できない間は取消済みにしない(建玉が残るため)
    manager = make(store)
    manager.request_revoke(SYMBOL, NOW, close_now=True)
    advance_revocations(manager, NOW, None, ())
    assert manager.state.scope(SYMBOL).revoke == "requested"


# {
#   "責務": {"テスト": "取消失敗の即時決済は業者がないと確認を断ることを確かめる"},
#   "引数": {"store": "保存先(フィクスチャ)"},
#   "戻り値": []
# }
def test_confirm_refuses_done_for_a_failed_close_now_without_a_connection(store):
    # 取消失敗で即時決済を選んだ対象は、建玉の一覧を取れない時に確認で取消済みにしない
    manager = make(store)
    manager.request_revoke(SYMBOL, NOW, close_now=True)
    manager.record_revoke(SYMBOL, "failed", NOW + 1000, "注文: e1")
    with pytest.raises(ModeError):
        confirm_revoked(manager, SYMBOL, NOW + 2000, None)
    assert manager.state.scope(SYMBOL).revoke == "failed"
