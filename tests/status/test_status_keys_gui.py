# {
#   "責務": {"test_status_keys_gui": "APIキーの登録画面を、偽の保存先だけで検査する"},
#   "補足": [
#     "本物の資格情報マネージャーには書きません。保存先は、メモリの中の偽の保存先を渡します",
#     "値が画面の文字、保存先の外のファイルに出ないことを確かめます"
#   ]
# }
import os

import pytest
from status_data import NOW, fill_ledger, sample_snapshot

pytest.importorskip("PySide6.QtWidgets", exc_type=ImportError)
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication, QLabel, QLineEdit, QPushButton  # noqa: E402

from fx_trader.status.credentials import target_name  # noqa: E402
from fx_trader.status.gui import StatusWindow  # noqa: E402
from fx_trader.status.keys_gui import KeysDialog  # noqa: E402
from fx_trader.status.store import StatusStore  # noqa: E402
from fx_trader.storage import Store  # noqa: E402

SECRET = "SECRET-VALUE-456"


# {
#   "責務": {"qapp": "ダイアログを作る前に QApplication を1つ用意する。テストの順番に依らず動かす"},
#   "処理": ["既にあればそれを使い、なければ作る", "テストの間は同じ QApplication を使う"],
#   "戻り値": {"app": "QApplication"}
# }
@pytest.fixture(autouse=True)
def qapp():
    app = QApplication.instance() or QApplication([])
    yield app


# {
#   "責務": {"MemoryStore": "偽の保存先。資格情報マネージャーと同じ3つの操作を、辞書で行う"},
#   "フィールド": {"items": "対象の名前から値への辞書", "calls": "呼ばれた操作の名前の一覧"}
# }
class MemoryStore:
    def __init__(self) -> None:
        self.items: dict[str, str] = {}
        self.calls: list[str] = []

    # {
    #   "責務": {"save": "偽の保存先に値を書く"},
    #   "引数": {"target": "対象の名前", "value": "値"},
    #   "戻り値": []
    # }
    def save(self, target: str, value: str) -> None:
        self.calls.append("save")
        self.items[target] = value

    # {
    #   "責務": {"exists": "偽の保存先に対象があるかを返す"},
    #   "引数": {"target": "対象の名前"},
    #   "戻り値": {"present": "あればTrue"}
    # }
    def exists(self, target: str) -> bool:
        self.calls.append("exists")
        return target in self.items

    # {
    #   "責務": {"delete": "偽の保存先から対象を消す"},
    #   "引数": {"target": "対象の名前"},
    #   "戻り値": {"removed": "消したならTrue"}
    # }
    def delete(self, target: str) -> bool:
        self.calls.append("delete")
        return self.items.pop(target, None) is not None


# {
#   "責務": {"window": "見本のデータの窓を、偽の保存先つきで作る"},
#   "引数": {"tmp_path": "一時フォルダ", "store": "偽の保存先", "opened": "開いた回数"},
#   "戻り値": {"window": "(窓, 記録のファイル, 状態のファイル)"}
# }
def window(tmp_path, store, opened):
    QApplication.instance() or QApplication([])
    ledger_path = tmp_path / "ledger.sqlite3"
    status_path = tmp_path / "status.sqlite3"
    with Store(ledger_path) as ledger:
        fill_ledger(ledger)
    with StatusStore(status_path) as status:
        status.publish(sample_snapshot(), NOW - 1000)

    def factory():
        opened.append(1)
        return store

    win = StatusWindow(ledger_path, status_path, now_ms=lambda: NOW, credential_store=factory)
    return win, ledger_path, status_path


# {
#   "責務": {"test_store_is_opened_only_when_the_dialog_is_used": "窓だけでは保存先を開かない検査"},
#   "引数": {"tmp_path": "一時フォルダ"},
#   "戻り値": []
# }
def test_store_is_opened_only_when_the_dialog_is_used(tmp_path):
    opened = []
    win, _, _ = window(tmp_path, MemoryStore(), opened)
    assert opened == []
    dialog = KeysDialog(win._credential_store, win)
    assert opened == []
    dialog.refresh_state()
    assert len(opened) == 1


# {
#   "責務": {"test_keys_are_masked_and_state_is_shown": "伏せ字と登録の有無の表示の検査"},
#   "引数": {"tmp_path": "一時フォルダ"},
#   "戻り値": []
# }
def test_keys_are_masked_and_state_is_shown(tmp_path):
    store = MemoryStore()
    dialog = KeysDialog(lambda: store)
    dialog.refresh_state()
    edit = dialog.findChild(QLineEdit, "key-gmo-api_key")
    assert edit.echoMode() == QLineEdit.EchoMode.Password
    assert "未登録" in dialog.findChild(QLabel, "keys-state-gmo").text()


def test_state_and_message_names_carry_their_text(tmp_path):
    # 登録の状態とお知らせは、UIAの Name に今の文を含める(見出しだけでは読めないため)
    store = MemoryStore()
    dialog = KeysDialog(lambda: store)
    dialog.refresh_state()
    state = dialog.findChild(QLabel, "keys-state-gmo")
    assert state.accessibleName() == f"GMOコインの登録の状態: {state.text()}"
    assert "未登録" in state.accessibleName()
    message = dialog.findChild(QLabel, "keys-message")
    dialog._show_message("保存しました")
    assert message.accessibleName() == "お知らせ: 保存しました"


# {
#   "責務": {"test_save_writes_only_to_the_store": "保存先だけに書き、値を出さない検査"},
#   "引数": {"tmp_path": "一時フォルダ"},
#   "戻り値": []
# }
def test_save_writes_only_to_the_store(tmp_path):
    store = MemoryStore()
    win, ledger_path, status_path = window(tmp_path, store, [])
    dialog = KeysDialog(lambda: store, win)
    dialog.findChild(QLineEdit, "key-gmo-api_key").setText(SECRET)
    dialog.findChild(QLineEdit, "key-gmo-api_secret").setText("OTHER-SECRET-789")
    dialog.save_keys()
    assert store.items[target_name("gmo", "api_key")] == SECRET
    assert dialog.findChild(QLineEdit, "key-gmo-api_key").text() == ""
    assert "登録済み" in dialog.findChild(QLabel, "keys-state-gmo").text()
    visible = " ".join(label.text() for label in dialog.findChildren(QLabel))
    visible += dialog.findChild(QLabel, "keys-message").text()
    assert SECRET not in visible and "OTHER-SECRET" not in visible
    for path in (ledger_path, status_path):
        assert SECRET.encode() not in path.read_bytes()


# {
#   "責務": {"test_delete_needs_confirmation_and_defaults_to_keep": "確認なしで消さない検査"},
#   "引数": {"tmp_path": "一時フォルダ"},
#   "戻り値": []
# }
def test_delete_needs_confirmation_and_defaults_to_keep(tmp_path):
    store = MemoryStore()
    store.items[target_name("bitflyer", "api_key")] = SECRET
    dialog = KeysDialog(lambda: store, confirm_delete=lambda label: False)
    dialog.delete_venue("bitflyer")
    assert target_name("bitflyer", "api_key") in store.items
    dialog = KeysDialog(lambda: store, confirm_delete=lambda label: True)
    dialog.delete_venue("bitflyer")
    assert store.items == {}
    assert "未登録" in dialog.findChild(QLabel, "keys-state-bitflyer").text()


# {
#   "責務": {"test_widgets_carry_automation_names": "部品に名前がある検査"},
#   "戻り値": []
# }
def test_widgets_carry_automation_names():
    dialog = KeysDialog(lambda: MemoryStore())
    for kind, name in (
        (QLineEdit, "key-gmo-api_key"),
        (QPushButton, "key-save"),
        (QPushButton, "key-delete-gmo"),
        (QLabel, "keys-message"),
    ):
        widget = dialog.findChild(kind, name)
        assert widget is not None and widget.accessibleName(), name


# {
#   "責務": {"test_whitespace_only_value_is_not_saved": "空白だけの入力を保存しない検査"},
#   "戻り値": []
# }
def test_whitespace_only_value_is_not_saved():
    store = MemoryStore()
    dialog = KeysDialog(lambda: store)
    dialog.findChild(QLineEdit, "key-gmo-api_key").setText("   ")
    dialog.save_keys()
    assert store.items == {}
    assert "入力されたキーはありません" in dialog.findChild(QLabel, "keys-message").text()


# {
#   "責務": {"test_whitespace_only_input_clears_the_field": "空白だけの欄を空にする検査"},
#   "戻り値": []
# }
def test_whitespace_only_input_clears_the_field():
    store = MemoryStore()
    dialog = KeysDialog(lambda: store)
    edit = dialog.findChild(QLineEdit, "key-gmo-api_key")
    edit.setText("   ")
    dialog.save_keys()
    assert store.items == {}
    assert edit.text() == ""


# {
#   "責務": {"test_pasted_value_is_saved_trimmed": "前後の空白と改行を落として保存する検査"},
#   "戻り値": []
# }
def test_pasted_value_is_saved_trimmed():
    store = MemoryStore()
    dialog = KeysDialog(lambda: store)
    dialog.findChild(QLineEdit, "key-gmo-api_key").setText(f" {SECRET}\n")
    dialog.save_keys()
    assert store.items[target_name("gmo", "api_key")] == SECRET


# 保存先が途中で失敗するための偽の保存先。指定した対象だけ保存に失敗させる
class FailingStore(MemoryStore):
    def __init__(self, fail_on: str) -> None:
        super().__init__()
        self._fail_on = fail_on

    # {
    #   "責務": {"save": "失敗する対象だけ保存に失敗する"},
    #   "引数": {"target": "対象の名前", "value": "値"},
    #   "戻り値": [],
    #   "エラー": {"CredentialStoreError": "失敗対象のとき"}
    # }
    def save(self, target: str, value: str) -> None:
        from fx_trader.status.credentials import CredentialStoreError

        if target == self._fail_on:
            raise CredentialStoreError("保存できない(テスト)")
        super().save(target, value)


# {
#   "責務": {"test_partial_save_failure_says_what_was_saved": "保存できた項目も伝える検査"},
#   "戻り値": []
# }
def test_partial_save_failure_says_what_was_saved():
    store = FailingStore(fail_on=target_name("gmo", "api_secret"))
    dialog = KeysDialog(lambda: store)
    dialog.findChild(QLineEdit, "key-gmo-api_key").setText(SECRET)
    dialog.findChild(QLineEdit, "key-gmo-api_secret").setText("OTHER-SECRET-789")
    dialog.save_keys()
    message = dialog.findChild(QLabel, "keys-message").text()
    assert "GMOコイン APIキー" in message
    assert "保存できませんでした" in message
    assert "一部だけ" in dialog.findChild(QLabel, "keys-state-gmo").text()
    assert SECRET not in message and "OTHER-SECRET" not in message


# {
#   "責務": {"test_partial_state_names_the_missing_field": "足りない項目の名前を出す検査"},
#   "戻り値": []
# }
def test_partial_state_names_the_missing_field():
    from fx_trader.status.keys_gui import keys_state_text

    text = keys_state_text({"api_key": True, "api_secret": False})
    assert "APIシークレット" in text
    assert "APIキーは登録済み" not in text
