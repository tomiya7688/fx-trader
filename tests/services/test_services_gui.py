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
