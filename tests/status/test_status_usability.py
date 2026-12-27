# {
#   "責務": {"test_status_usability": "状態の画面の英語表示・空欄・説明不足を防ぐ"},
#   "補足": [
#     "偽の保存先と偽の資格情報だけを使い、実の資格情報・実の注文・実の口座には触れません",
#     "PySide6が入っていない環境では、このファイルを飛ばします"
#   ]
# }
import os
import re
import sqlite3

import pytest
from status_data import NOW, fill_ledger, sample_snapshot

pytest.importorskip("PySide6.QtWidgets", exc_type=ImportError)
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QThreadPool  # noqa: E402
from PySide6.QtWidgets import QApplication, QLabel, QPushButton, QTableWidget  # noqa: E402

import fx_trader.status.gui as gui_module  # noqa: E402
from fx_trader.status.credentials import CredentialStoreError  # noqa: E402
from fx_trader.status.gui import StatusWindow  # noqa: E402
from fx_trader.status.keys_gui import KeysDialog  # noqa: E402
from fx_trader.status.store import StatusStore  # noqa: E402
from fx_trader.storage import Store  # noqa: E402

# 英語の例外の文や、Pythonの内部の表記が利用者に出ていないかを見る
ENGLISH_LEAK = re.compile(
    r"[A-Za-z]+(Error|Exception)|'NoneType'|object has no|database is locked|Errno|Win32"
)


# {
#   "責務": {"window": "見本の記録と状態で窓を作る。保存先のパスも返す"},
#   "処理": ["記録と状態を保存し、確認は常に実行する"],
#   "引数": {"tmp_path": "一時フォルダ"},
#   "戻り値": {"window": "(窓, 記録のファイル, 状態のファイル)"}
# }
def window(tmp_path):
    QApplication.instance() or QApplication([])
    ledger_path = tmp_path / "ledger.sqlite3"
    status_path = tmp_path / "status.sqlite3"
    with Store(ledger_path) as ledger:
        fill_ledger(ledger)
    with StatusStore(status_path) as status:
        status.publish(sample_snapshot(), NOW - 1000)
    win = StatusWindow(
        ledger_path,
        status_path,
        now_ms=lambda: NOW,
        confirm=lambda *_: False,
        pick_scopes=lambda scopes: scopes[:1],
        confirm_revoke=lambda *_: None,
    )
    return win, ledger_path, status_path


# {
#   "責務": {"line": "名前で状態の1行の文を読む"},
#   "処理": ["objectNameで部品を探し、文字を返す"],
#   "引数": {"win": "窓", "name": "部品の名前"},
#   "戻り値": {"text": "表示の文"}
# }
def line(win, name):
    return win.findChild(QLabel, name).text()


# {
#   "責務": {"test_malformed_snapshot_shows_one_japanese_reason": "壊れた記録で理由が1回出る"},
#   "処理": ["偽の保存先と偽の資格情報で、画面の状態を作って操作し、結果を確かめる"],
#   "引数": {"tmp_path": "一時フォルダ(テスト用)"},
#   "戻り値": []
# }
def test_malformed_snapshot_shows_one_japanese_reason(tmp_path):
    win, _, status_path = window(tmp_path)
    with sqlite3.connect(status_path) as db:
        db.execute("UPDATE snapshot SET body = '{\"bad\": 1}' WHERE id = 1")
    win.refresh()
    text = line(win, "status-trader")
    assert "状態の記録を読めません" in text
    assert text.count("読めません") == 1
    assert not ENGLISH_LEAK.search(text), text


# {
#   "責務": {"test_unreadable_state_lines_say_why_instead_of_a_bare_dash": "理由を出す"},
#   "処理": ["偽の保存先と偽の資格情報で、画面の状態を作って操作し、結果を確かめる"],
#   "引数": {"tmp_path": "一時フォルダ(テスト用)"},
#   "戻り値": []
# }
def test_unreadable_state_lines_say_why_instead_of_a_bare_dash(tmp_path):
    win, ledger_path, _ = window(tmp_path)
    ledger_path.write_bytes(b"not a database at all")
    win.refresh()
    for name in (
        "status-overall-mode",
        "status-reason",
        "status-review",
        "status-evaluation",
        "status-approval",
        "status-quote",
    ):
        assert line(win, name) != "-", name
        assert "読めない" in line(win, name), name


# {
#   "責務": {"test_operation_db_error_is_shown_in_japanese_only": "依頼のDB例外は日本語だけ"},
#   "処理": ["偽の保存先と偽の資格情報で、画面の状態を作って操作し、結果を確かめる"],
#   "引数": {"tmp_path": "一時フォルダ(テスト用)"},
#   "戻り値": []
# }
def test_operation_db_error_is_shown_in_japanese_only(tmp_path, monkeypatch):
    win, *_ = window(tmp_path)

    def locked(*_args, **_kwargs):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(gui_module, "StatusStore", locked)
    message = win.run_operation("approve")
    assert (
        message
        and "依頼を作りませんでした" in message
        and "データベースに接続できません" in message
    )
    assert not ENGLISH_LEAK.search(message), message
    assert not ENGLISH_LEAK.search(win._banner.text()), win._banner.text()


# {
#   "責務": {"test_services_table_plain_headers": "常駐の見出しとボタン説明"},
#   "処理": ["偽の保存先と偽の資格情報で、画面の状態を作って操作し、結果を確かめる"],
#   "引数": {"tmp_path": "一時フォルダ(テスト用)"},
#   "戻り値": []
# }
def test_services_table_uses_plain_headers_and_buttons_explain_themselves(tmp_path):
    win, *_ = window(tmp_path)
    table = win.findChild(QTableWidget, "table-services")
    headers = [table.horizontalHeaderItem(i).text() for i in range(table.columnCount())]
    assert "PID" not in headers
    assert "プロセス番号" in headers
    for kind in ("start", "stop", "restart", "watch", "refresh"):
        button = win.findChild(QPushButton, f"service-{kind}")
        assert button is not None and button.toolTip(), kind


# {
#   "責務": {"test_services_rows_fill_after_background_read": "表が読み取り後に埋まるかを見る"},
#   "処理": [
#     "読み取りは別スレッドで、PowerShellのプロセス一覧取得を含み十数秒かかる",
#     "固定の短い待ちでは完了を待てないため、読み取りの完了を上限つきで待つ",
#     "完了後にイベントを処理してから表を確かめる。上限を超えた時だけ失敗させる"
#   ],
#   "引数": {"tmp_path": "一時フォルダ(テスト用)"},
#   "戻り値": []
# }
def test_services_rows_fill_after_background_read(tmp_path):
    win, *_ = window(tmp_path)
    # 上限(ミリ秒)。通常は10秒前後で終わるため、余裕を持って60秒まで待つ
    assert QThreadPool.globalInstance().waitForDone(60000), "常駐の読み取りが60秒以内に終わりません"
    for _ in range(5):
        QApplication.processEvents()
    table = win.findChild(QTableWidget, "table-services")
    assert table.rowCount() >= 1


# {
#   "責務": {"test_credential_error_on_state_check_is_japanese": "画面の不具合を防ぐ"},
#   "処理": ["偽の保存先と偽の資格情報で、画面の状態を作って操作し、結果を確かめる"],
#   "引数": {"tmp_path": "一時フォルダ(テスト用)"},
#   "戻り値": []
# }
def test_credential_error_on_state_check_is_japanese():
    class Broken:
        def save(self, target, value):
            raise CredentialStoreError("保存できません(Win32 エラー 5)")

        def exists(self, target):
            raise CredentialStoreError("読めません(Win32 エラー 5)")

        def delete(self, target):
            raise CredentialStoreError("削除できません(Win32 エラー 5)")

    QApplication.instance() or QApplication([])
    dialog = KeysDialog(lambda: Broken())
    dialog.refresh_state()
    texts = [label.text() for label in dialog._states.values()]
    assert texts and all("確認できません" in t for t in texts)
    assert not any(ENGLISH_LEAK.search(t) for t in texts), texts


# {
#   "責務": {"test_pick_scopes_dialog_select_all_then_confirm": "画面の不具合を防ぐ"},
#   "処理": ["偽の保存先と偽の資格情報で、画面の状態を作って操作し、結果を確かめる"],
#   "引数": {"tmp_path": "一時フォルダ(テスト用)"},
#   "戻り値": []
# }
def test_pick_scopes_dialog_select_all_then_confirm(tmp_path):
    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QDialogButtonBox

    win, *_ = window(tmp_path)
    scopes = ["all", "USD_JPY", "BTC_JPY"]

    def press_select_all_and_confirm():
        dialog = QApplication.activeModalWidget()
        assert dialog is not None, "対象を選ぶ画面が出ていません"
        dialog.findChild(QPushButton, "approve-select-all").click()
        dialog.findChild(QDialogButtonBox).button(QDialogButtonBox.StandardButton.Ok).click()

    QTimer.singleShot(100, press_select_all_and_confirm)
    assert win._ask_scopes(scopes) == scopes


# {
#   "責務": {"test_pick_scopes_dialog_defaults_to_cancel_and_has_no_blank_ok": "既定はキャンセル"},
#   "処理": ["偽の保存先と偽の資格情報で、画面の状態を作って操作し、結果を確かめる"],
#   "引数": {"tmp_path": "一時フォルダ(テスト用)"},
#   "戻り値": []
# }
def test_pick_scopes_dialog_defaults_to_cancel_and_has_no_blank_ok(tmp_path):
    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QDialogButtonBox

    win, *_ = window(tmp_path)
    seen = {}

    def inspect_and_cancel():
        dialog = QApplication.activeModalWidget()
        box = dialog.findChild(QDialogButtonBox)
        seen["ok_enabled"] = box.button(QDialogButtonBox.StandardButton.Ok).isEnabled()
        seen["cancel_default"] = box.button(QDialogButtonBox.StandardButton.Cancel).isDefault()
        seen["defaults"] = [(b.text(), b.isDefault()) for b in dialog.findChildren(QPushButton)]
        dialog.reject()

    QTimer.singleShot(100, inspect_and_cancel)
    assert win._ask_scopes(["all", "USD_JPY"]) is None
    assert seen["ok_enabled"] is False and seen["cancel_default"] is True, seen


class Mem:
    def save(self, target, value):
        pass

    def exists(self, target):
        return False

    def delete(self, target):
        return False


# {
#   "責務": {"test_keys_buttons_explain_what_they_do": "APIキーの各ボタンに説明があるかを見る"},
#   "処理": ["偽の保存先と偽の資格情報で、画面の状態を作って操作し、結果を確かめる"],
#   "引数": {"tmp_path": "一時フォルダ(テスト用)"},
#   "戻り値": []
# }
def test_keys_buttons_explain_what_they_do():
    # {
    #   "責務": {"test_keys_buttons_explain_what_they_do": "APIキーの各ボタンに説明があるかを見る"},
    #   "処理": ["保存、削除、閉じるの各ボタンのツールヒントが空でないことを見る"],
    #   "引数": {},
    #   "戻り値": []
    # }
    QApplication.instance() or QApplication([])
    dialog = KeysDialog(lambda: Mem())
    buttons = {b.objectName(): b for b in dialog.findChildren(QPushButton)}
    for name in ("key-save", "key-close", "key-delete-gmo", "key-delete-bitflyer"):
        assert buttons[name].toolTip(), name
