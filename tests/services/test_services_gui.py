import os

import pytest

pytest.importorskip("PySide6.QtWidgets", exc_type=ImportError)
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import shiboken6  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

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
