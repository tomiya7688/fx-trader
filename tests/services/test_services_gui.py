import os

import pytest

pytest.importorskip("PySide6.QtWidgets", exc_type=ImportError)
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import shiboken6  # noqa: E402
from PySide6.QtWidgets import QApplication, QLabel, QPushButton  # noqa: E402

from fx_trader.services import gui  # noqa: E402
from fx_trader.services.control import ServiceStatus  # noqa: E402
from fx_trader.services.gui import ServicesPanel  # noqa: E402


def test_panel_shows_rows_and_selected_names(tmp_path):
    QApplication.instance() or QApplication([])
    panel = ServicesPanel(tmp_path / "s.toml", tmp_path, tmp_path, interval_ms=10**9)
    panel.fill(
        [
            ServiceStatus("price", "価格", "固まり", (1, 2), 9000),
            ServiceStatus("paper", "仮想", "停止", (), None),
        ]
    )
    assert panel.table.rowCount() == 2
    assert panel.table.item(0, 0).text() == "固まり"
    panel.table.selectRow(1)
    assert panel.selected_names() == ["paper"]
    assert {
        b.objectName() for b in panel.findChildren(type(panel.findChild(object, "service-start")))
    } >= {
        "service-start",
        "service-stop",
        "service-restart",
        "service-watch",
    }


# {
#   "責務": {"test_job_finishing_after_panel_is_gone_is_silent": "受け手の消えた処理が黙る検査"},
#   "引数": [],
#   "戻り値": []
# }
def test_job_finishing_after_panel_is_gone_is_silent():
    QApplication.instance() or QApplication([])
    signals = gui._Done()
    job = gui._Job(lambda: "done", signals)
    shiboken6.delete(signals)
    job.run()


# {
#   "責務": {"test_missing_registry_is_reported_not_raised": "一覧が無くても落ちず理由を出す検査"},
#   "処理": ["存在しない一覧で更新し、お知らせに読めないことが出るかを見る"],
#   "引数": {"tmp_path": "一時フォルダ"},
#   "戻り値": []
# }
def test_missing_registry_is_reported_not_raised(tmp_path):
    QApplication.instance() or QApplication([])
    panel = ServicesPanel(tmp_path / "none.toml", tmp_path, tmp_path, interval_ms=10**9)
    panel.refresh()
    assert "読めません" in panel.message.text()
    panel.run_action("start")
    assert "読めません" in panel.message.text()


# {
#   "責務": {"test_columns_fit_text_and_message_is_readable": "列の文字切れとお知らせの名前の検査"},
#   "処理": ["長い内容の行を書き、列の幅が中身以上で、お知らせの名前に文が入ることを見る"],
#   "引数": {"tmp_path": "一時フォルダ"},
#   "戻り値": []
# }
def test_columns_fit_text_and_message_is_readable(tmp_path):
    QApplication.instance() or QApplication([])
    panel = ServicesPanel(tmp_path / "none.toml", tmp_path, tmp_path, interval_ms=10**9)
    title = "先行遅行の記録(Binance・GMO)の長い内容の説明"
    panel.fill([ServiceStatus("leadlag", title, "稼働", (1, 2), 1)])
    assert panel.table.columnWidth(2) >= panel.table.fontMetrics().horizontalAdvance(title)
    panel.refresh()
    assert panel.message.text() in panel.message.accessibleName()
    assert panel.message.wordWrap()


class _FakePool:
    """開始された作業を記録するだけの偽のスレッドプール(実際の常駐処理は動かさない)。"""

    def __init__(self):
        self.started = []

    def start(self, job):
        self.started.append(job)


def _panel_with_fake_pool(tmp_path, confirm, names=("price", "paper")):
    QApplication.instance() or QApplication([])
    panel = ServicesPanel(
        tmp_path / "s.toml", tmp_path, tmp_path, interval_ms=10**9, confirm=confirm
    )
    panel._pool = _FakePool()
    panel.fill([ServiceStatus(n, n, "稼働", (1,), 1) for n in names])
    return panel


# {
#   "責務": {"test_cancel_starts_nothing": "取りやめなら作業を始めない検査"},
#   "処理": ["確認を取りやめで返す偽の確認を入れ、停止と再起動で作業が1件も始まらないことを見る"],
#   "引数": {"tmp_path": "一時フォルダ"},
#   "戻り値": []
# }
def test_stop_and_restart_ask_first_and_cancel_starts_nothing(tmp_path, monkeypatch):
    monkeypatch.setattr(
        gui, "load_registry", lambda path: [ServiceStatus("a", "a", "", (), None)] * 2
    )
    asked = []

    def decline(kind, names, all_names):
        asked.append((kind, names, all_names))
        return False

    panel = _panel_with_fake_pool(tmp_path, decline)
    panel.table.selectRow(0)
    panel.run_action("stop")
    panel.run_action("restart")
    assert [k for k, _, _ in asked] == ["stop", "restart"]
    assert asked[0][1] == ["price"]
    assert panel._pool.started == []
    assert "取りやめ" in panel.message.text()


# {
#   "責務": {"test_confirmed_runs_selected_or_all": "実行の時だけ作業を始める検査"},
#   "処理": ["確認を実行で返し、行を選んだ時と選ばない時の作業が1件ずつ始まることを見る"],
#   "引数": {"tmp_path": "一時フォルダ"},
#   "戻り値": []
# }
def test_confirmed_stop_runs_the_selected_or_all(tmp_path, monkeypatch):
    monkeypatch.setattr(
        gui, "load_registry", lambda path: [ServiceStatus("a", "a", "", (), None)] * 2
    )
    panel = _panel_with_fake_pool(tmp_path, lambda kind, names, all_names: True)
    panel.table.selectRow(1)
    panel.run_action("stop")
    panel.table.clearSelection()
    panel.run_action("restart")
    assert len(panel._pool.started) == 2


# {
#   "責務": {"test_start_and_watch_do_not_ask": "起動と見張りは確認を出さない検査(操作は変えない)"},
#   "処理": ["確認が呼ばれないことを、呼ばれたら失敗する偽の確認で見る"],
#   "引数": {"tmp_path": "一時フォルダ"},
#   "戻り値": []
# }
def test_start_and_watch_do_not_ask(tmp_path, monkeypatch):
    monkeypatch.setattr(gui, "load_registry", lambda path: [])

    def must_not_ask(kind, names, all_names):
        raise AssertionError("確認を出してはいけません")

    panel = _panel_with_fake_pool(tmp_path, must_not_ask, names=())
    panel.run_action("start")
    panel.run_action("watch")
    assert len(panel._pool.started) == 2


# {
#   "責務": {"test_target_text": "対象の文が、名前か『すべて（件数）』になる検査"},
#   "処理": ["選んだ名前は名前のまま、選んでいない時は件数つきの『すべて』になることを見る"],
#   "引数": {},
#   "戻り値": []
# }
def test_target_text_names_or_all_with_count():
    assert gui.target_text(["price"], ["price", "paper"]) == "price"
    assert gui.target_text([], ["price", "paper", "leadlag"]) == "すべて（3件）"


# {
#   "責務": {"test_dialog_defaults_to_cancel": "既定とEscがキャンセルの検査"},
#   "処理": ["QMessageBox.execを偽にし、既定とEscの割り当てと、押さずに閉じた時の結果を見る"],
#   "引数": {"monkeypatch": "実行を差し替える道具", "tmp_path": "一時フォルダ"},
#   "戻り値": []
# }
def test_dialog_defaults_to_cancel_and_escape_cancels(tmp_path, monkeypatch):
    QApplication.instance() or QApplication([])
    from PySide6.QtWidgets import QMessageBox

    boxes = []

    def fake_exec(self):
        boxes.append(self)
        return 0

    monkeypatch.setattr(QMessageBox, "exec", fake_exec)
    monkeypatch.setattr(gui.ServicesPanel, "_hold_buttons", lambda self: None)
    panel = _panel_with_fake_pool(tmp_path, None)
    assert panel._ask_confirm("stop", [], ["price", "paper"]) is False
    box = boxes[0]
    cancel = box.findChild(QPushButton, "confirm-cancel")
    assert box.defaultButton() is cancel
    assert box.escapeButton() is cancel
    assert box.findChild(QPushButton, "confirm-run") is not None


class _SnapshotPool:
    """開始された読み取りを記録するだけの偽のスレッドプール(実際の読み取りは行わない)。"""

    def __init__(self):
        self.started = []

    def start(self, job):
        self.started.append(job)


def _panel_for_read(tmp_path, monkeypatch):
    QApplication.instance() or QApplication([])
    monkeypatch.setattr(gui, "load_registry", lambda path: [])
    panel = ServicesPanel(tmp_path / "s.toml", tmp_path, tmp_path, interval_ms=10**9)
    panel._pool = _SnapshotPool()
    return panel


# {
#   "責務": {"test_loading_note_shows_while_reading": "読み取り中に説明が見える検査"},
#   "処理": ["偽のプールで読み取りを始め、説明が見えることと、読み取りが1件だけ始まったことを見る"],
#   "引数": {"tmp_path": "一時フォルダ", "monkeypatch": "一覧の読み込みを差し替える道具"},
#   "戻り値": []
# }
def test_loading_note_shows_while_reading(tmp_path, monkeypatch):
    panel = _panel_for_read(tmp_path, monkeypatch)
    panel.refresh()
    note = panel.findChild(QLabel, "services-loading")
    assert note is not None
    assert note.text() == "読み取り中です(10秒ほどかかります)"
    assert not note.isHidden()
    assert len(panel._pool.started) == 1


# {
#   "責務": {"test_loading_note_hides_when_read_finishes": "終われば説明が消え表が埋まる検査"},
#   "処理": ["読み取りの作業を1回実行し、説明が隠れ、表に行が入ることを見る"],
#   "引数": {"tmp_path": "一時フォルダ", "monkeypatch": "読み取りの結果を差し替える道具"},
#   "戻り値": []
# }
def test_loading_note_hides_when_read_finishes(tmp_path, monkeypatch):
    panel = _panel_for_read(tmp_path, monkeypatch)
    monkeypatch.setattr(
        gui.runner,
        "snapshot",
        lambda services, data: ([ServiceStatus("price", "価格", "稼働", (1,), 1)],),
    )
    panel.refresh()
    panel._pool.started[0].run()
    note = panel.findChild(QLabel, "services-loading")
    assert note.isHidden()
    assert panel.table.rowCount() == 1


# {
#   "責務": {"test_loading_note_shows_plain_reason_on_failure": "失敗時に平易な理由が出る検査"},
#   "処理": ["読み取りが例外で失敗する偽の結果にし、説明が隠れず、日本語の理由が出ることを見る"],
#   "引数": {"tmp_path": "一時フォルダ", "monkeypatch": "読み取りの結果を差し替える道具"},
#   "戻り値": []
# }
def test_loading_note_shows_plain_reason_on_failure(tmp_path, monkeypatch):
    panel = _panel_for_read(tmp_path, monkeypatch)

    def broken(services, data):
        raise OSError("ps failed")

    monkeypatch.setattr(gui.runner, "snapshot", broken)
    panel.refresh()
    panel._pool.started[0].run()
    note = panel.findChild(QLabel, "services-loading")
    assert not note.isHidden()
    assert note.text() == "読み取りに失敗しました。ファイルを開けません"
    assert "ps failed" not in note.text()
