# {
#   "責務": {"test_status_real_dialogs": "実の確認の画面を操作して、承認と画面の収まりを試す"},
#   "補足": ["PySide6が入っていない環境では、このファイルを飛ばします"]
# }
import os

import pytest
from status_data import NOW

pytest.importorskip("PySide6.QtWidgets", exc_type=ImportError)
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import Qt, QTimer  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import (  # noqa: E402
    QApplication,
    QDialogButtonBox,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
)
from test_status_gui import window  # noqa: E402

from fx_trader.ledger.journal import load  # noqa: E402
from fx_trader.ledger.records import ModeChange  # noqa: E402
from fx_trader.status.gui import (  # noqa: E402
    StatusWindow,
    initial_size,
    overall_lines,
    view_tables,
)
from fx_trader.status.keys_gui import KeysDialog  # noqa: E402
from fx_trader.status.render import render_fragment  # noqa: E402
from fx_trader.status.store import StatusStore  # noqa: E402
from fx_trader.status.view import load_view  # noqa: E402
from fx_trader.storage import Store  # noqa: E402

_OK = QDialogButtonBox.StandardButton.Ok
_CANCEL = QDialogButtonBox.StandardButton.Cancel


# {
#   "責務": {"Keys": "呼ばれた操作を覚えるだけの、偽の資格情報の保存先"},
#   "フィールド": {"calls": "呼ばれた操作の名前の一覧"}
# }
class Keys:
    def __init__(self):
        self.calls = []

    def exists(self, target):
        return False

    def save(self, target, value):
        self.calls.append("save")

    def delete(self, target):
        self.calls.append("delete")
        return False


# {
#   "責務": {"drive": "開く確認の画面を順に操作する"},
#   "処理": ["画面のobjectNameが一致したら手順を1回実行する。残った画面は時間切れで閉じる"],
#   "引数": {"steps": "(objectName, 画面を受ける関数)の一覧"},
#   "戻り値": {"left": "未実行の手順の一覧。全部実行すれば空"}
# }
def drive(steps):
    left = list(steps)
    timer = QTimer(QApplication.instance())
    ticks = [0]

    def tick():
        ticks[0] += 1
        dialog = QApplication.activeModalWidget()
        if dialog is not None and left and dialog.objectName() == left[0][0]:
            left.pop(0)[1](dialog)
        elif dialog is not None and ticks[0] > 200:
            dialog.reject()
        if not left or ticks[0] > 200:
            timer.stop()

    timer.timeout.connect(tick)
    timer.start(20)
    return left


# {
#   "責務": {"select_all": "対象の画面で、全部を選んで確認へ進む"},
#   "処理": ["すべて選ぶを押してから確認へ進むを押す"],
#   "引数": {"dialog": "対象を選ぶ画面"},
#   "戻り値": []
# }
def select_all(dialog):
    dialog.findChild(QPushButton, "approve-select-all").click()
    dialog.findChild(QDialogButtonBox).button(_OK).click()


# {
#   "責務": {"written": "記録のモード変更の件数と、状態の依頼の一覧を返す"},
#   "処理": ["両方の保存先を開いて読む"],
#   "引数": {"ledger_path": "記録のファイル", "status_path": "状態のファイル"},
#   "戻り値": {"written": "(モード変更の件数, 依頼の一覧)"}
# }
def written(ledger_path, status_path):
    with Store(ledger_path) as ledger:
        changes = len(load(ledger, ModeChange))
    with StatusStore(status_path) as status:
        return changes, status.requests()


# {
#   "責務": {"test_keys_that_close_the_approve_dialog_write_nothing": "Enterとescは何も書かない"},
#   "処理": ["実の2つの画面を開き、確認の画面でキーを押して、記録が変わらないことを見る"],
#   "引数": {"tmp_path": "一時フォルダ", "key": "押すキー"},
#   "戻り値": []
# }
@pytest.mark.parametrize("key", [Qt.Key.Key_Return, Qt.Key.Key_Escape])
def test_keys_that_close_the_approve_dialog_write_nothing(tmp_path, key):
    win, ledger_path, status_path = window(tmp_path, pick_scopes=None)
    before = written(ledger_path, status_path)
    left = drive(
        [
            ("pick-scopes", select_all),
            ("confirm-approve", lambda d: QTest.keyClick(QApplication.focusWidget() or d, key)),
        ]
    )
    assert win.run_operation("approve") is None
    assert win.findChild(QLabel, "status-banner").text().startswith("取りやめました")
    assert left == []
    assert written(ledger_path, status_path) == before


# {
#   "責務": {"test_real_approve_dialog_lists_targets_and_requests_once": "一括承認の通し"},
#   "処理": ["全対象と口座が本文に出ること、実行を2回押しても対象ごとに1件なことを見る"],
#   "引数": {"tmp_path": "一時フォルダ"},
#   "戻り値": []
# }
def test_real_approve_dialog_lists_targets_and_requests_once(tmp_path):
    win, ledger_path, status_path = window(tmp_path, pick_scopes=None)
    seen = {}

    def run(dialog):
        seen["text"] = dialog.findChild(QPlainTextEdit, "approve-detail").toPlainText()
        button = dialog.findChild(QPushButton, "approve-run")
        assert dialog.findChild(QPushButton, "approve-cancel") is not None
        button.click()
        button.click()

    left = drive([("pick-scopes", select_all), ("confirm-approve", run)])
    win.run_operation("approve")
    assert left == []
    requests = written(ledger_path, status_path)[1]
    scopes = [r.params["scope"] for r in requests]
    assert sorted(scopes) == sorted(win._scopes) and scopes[-1] == "all"
    assert "承認先の口座: main" in seen["text"]
    for scope in ("全体", "USD_JPY", "BTC_JPY", "EUR_JPY"):
        assert f"■ {scope}" in seen["text"]


# {
#   "責務": {"test_enter_in_key_field_does_not_delete_or_save": "キーの欄のEnterは何もしない"},
#   "処理": ["画面を開き、既定のボタンが無いことと、Enterで削除の確認が出ないことを見る"],
#   "引数": {},
#   "戻り値": []
# }
def test_enter_in_key_field_does_not_delete_or_save():
    QApplication.instance() or QApplication([])
    store, asked = Keys(), []
    dialog = KeysDialog(lambda: store, confirm_delete=lambda label: asked.append(label) or True)
    dialog.show()
    QApplication.processEvents()
    assert not [b.text() for b in dialog.findChildren(QPushButton) if b.isDefault()]
    edit = dialog._edits[("gmo", "api_key")]
    edit.setFocus()
    QTest.keyClicks(edit, "abc")
    QTest.keyClick(edit, Qt.Key.Key_Return)
    assert asked == [] and store.calls == []
    assert dialog.isVisible() and edit.text() == "abc"
    dialog.reject()


# {
#   "責務": {"test_unpublished_account_is_not_shown_as_running": "情報の無い口座を動作中にしない"},
#   "処理": ["空の記録と状態で、窓とWebの表示が「不明」「記録はありません」になることを見る"],
#   "引数": {"tmp_path": "一時フォルダ"},
#   "戻り値": []
# }
def test_unpublished_account_is_not_shown_as_running(tmp_path):
    ledger_path, status_path = tmp_path / "ledger.sqlite3", tmp_path / "status.sqlite3"
    with Store(ledger_path), StatusStore(status_path):
        pass
    view = load_view(ledger_path, status_path, NOW)
    row = view_tables(view)["accounts"][1][0]
    assert "含みは不明" in row[3] and row[6] == "不明" and row[7].startswith("不明")
    lines = overall_lines(view)
    assert lines["status-reason"] == "停止の記録はありません"
    assert lines["status-evaluation"].startswith("不明")
    page = render_fragment(view)
    assert "含みは不明" in page and "停止の記録はありません" in page
    assert "<td>動作中</td>" not in page


# {
#   "責務": {"test_long_results_do_not_grow_the_window": "窓が小さい画面に収まる"},
#   "処理": [
#     "結果と操作の説明は送れる欄にあり、結果が長くても窓の最小の高さが変わらないことを見る"
#   ],
#   "引数": {"tmp_path": "一時フォルダ"},
#   "戻り値": []
# }
def test_long_results_do_not_grow_the_window(tmp_path):
    win, *_ = window(tmp_path)
    win.show()
    QApplication.processEvents()
    before = win.minimumSizeHint().height()
    win._set_result_text("\n".join(f"対象{i}: 通りました" for i in range(12)))
    QApplication.processEvents()
    assert win.minimumSizeHint().height() == before <= 660
    scroll = win.findChild(QScrollArea, "op-scroll")
    for name in ("op-result", "op-help"):
        assert scroll.isAncestorOf(win.findChild(QLabel, name))
    assert isinstance(win, StatusWindow)
    win.hide()


# {
#   "責務": {"test_initial_size_fits_the_screen": "最初の大きさは画面の使える範囲を超えない"},
#   "処理": ["広い画面では既定、150%の拡大の画面では使える範囲の内側になることを見る"],
#   "引数": {},
#   "戻り値": []
# }
def test_initial_size_fits_the_screen():
    assert initial_size(1920, 1040) == (1100, 900)
    width, height = initial_size(1280, 693)
    assert width <= 1280 and height <= 693 - 30


# {
#   "責務": {"test_double_click_after_dialog_does_not_reach_window": "確認の画面の二度押しの検査"},
#   "処理": [
#     "確認の画面の実行と取りやめは、窓の操作ボタンに重なる位置にある",
#     "画面が閉じた直後は緊急停止のほかの操作が押せず、二度押しの間隔の後に戻ることを見る"
#   ],
#   "引数": {"tmp_path": "一時フォルダ", "button": "確認の画面で押すボタン"},
#   "戻り値": []
# }
@pytest.mark.parametrize("button", ["approve-run", "approve-cancel"])
def test_double_click_after_dialog_does_not_reach_window(tmp_path, button):
    win, ledger_path, status_path = window(tmp_path, pick_scopes=None)
    left = drive(
        [
            ("pick-scopes", select_all),
            ("confirm-approve", lambda d: d.findChild(QPushButton, button).click()),
        ]
    )
    win.findChild(QPushButton, "op-approve").click()
    assert left == []
    count = len(written(ledger_path, status_path)[1])
    held = [win.findChild(QPushButton, n) for n in ("op-approve", "op-evaluation_start")]
    assert not any(b.isEnabled() for b in held)
    for item in held:
        item.click()
    assert len(written(ledger_path, status_path)[1]) == count
    assert win.findChild(QPushButton, "op-emergency_stop").isEnabled()
    QTest.qWait(QApplication.doubleClickInterval() + 200)
    assert all(b.isEnabled() for b in held)
