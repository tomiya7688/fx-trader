# {
#   "責務": {"test_status_gui": "PySide6の状態の画面を、画面なし(offscreen)で試す"},
#   "補足": ["PySide6が入っていない環境では、このファイルを飛ばします"]
# }
import os
import re

import pytest
from status_data import NOW, fill_ledger, sample_snapshot

pytest.importorskip("PySide6.QtWidgets", exc_type=ImportError)
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication, QLabel, QPushButton, QTableWidget, QTabWidget  # noqa: E402

from fx_trader.status.gui import StatusWindow, overall_lines, reason_text, view_tables  # noqa: E402
from fx_trader.status.operations import OPERATIONS  # noqa: E402
from fx_trader.status.store import StatusStore  # noqa: E402
from fx_trader.status.view import load_view  # noqa: E402
from fx_trader.storage import Store  # noqa: E402


# {
#   "責務": {"window": "見本のデータで窓を作る"},
#   "処理": ["記録と状態を保存し、確認は常に実行する、対象は先頭を選ぶ関数を渡す"],
#   "引数": {"tmp_path": "一時フォルダ", "alive": "取引の処理が動いているか", "run": "確認の結果"},
#   "戻り値": {"window": "(窓, 記録のファイル, 状態のファイル)"}
# }
def window(tmp_path, alive=True, run=True, **extra):
    QApplication.instance() or QApplication([])
    ledger_path = tmp_path / "ledger.sqlite3"
    status_path = tmp_path / "status.sqlite3"
    with Store(ledger_path) as ledger:
        fill_ledger(ledger)
    with StatusStore(status_path) as status:
        status.publish(sample_snapshot(), NOW - 1000 if alive else NOW - 60_000)
    options = {"pick_scopes": lambda scopes: scopes[:1]}
    options.update(extra)
    win = StatusWindow(
        ledger_path,
        status_path,
        now_ms=lambda: NOW,
        confirm=lambda *_: run,
        **options,
    )
    return win, ledger_path, status_path


def test_tables_and_lines_follow_the_view(tmp_path):
    _, ledger_path, status_path = window(tmp_path)
    view = load_view(ledger_path, status_path, NOW)
    tables = view_tables(view)
    assert set(tables) == {"accounts", "positions", "symbols", "alerts", "requests"}
    assert len(tables["accounts"][1]) == len(view.panels)
    assert overall_lines(view)["status-trader"] == "動作中"


def test_widgets_carry_automation_names(tmp_path):
    win, *_ = window(tmp_path)
    for kind in ("emergency_stop", "close_all", "approve"):
        button = win.findChild(QPushButton, f"op-{kind}")
        assert button is not None and button.accessibleName()
    assert win.findChild(QLabel, "status-overall-mode").accessibleName() == "モード"
    table = win.findChild(QTableWidget, "table-accounts")
    assert table.rowCount() >= 1 and table.accessibleName()


def test_emergency_stop_needs_no_confirmation(tmp_path):
    win, ledger_path, status_path = window(tmp_path, run=False)
    message = win.run_operation("emergency_stop")
    assert message and "受け付け" in message
    with StatusStore(status_path) as status:
        assert any(r.kind == "emergency_stop" for r in status.requests())


def test_declined_confirmation_creates_no_request(tmp_path):
    win, _, status_path = window(tmp_path, run=False)
    assert win.run_operation("close_all") is None
    with StatusStore(status_path) as status:
        assert not any(r.kind == "close_all" for r in status.requests())


def test_confirmed_operation_creates_a_request(tmp_path):
    win, _, status_path = window(tmp_path, run=True)
    assert win.run_operation("close_all")
    with StatusStore(status_path) as status:
        assert any(r.kind == "close_all" for r in status.requests())


def test_trader_down_creates_no_request_and_says_so(tmp_path):
    win, _, status_path = window(tmp_path, alive=False)
    message = win.run_operation("close_all")
    assert "停止中" in message
    with StatusStore(status_path) as status:
        assert not any(r.kind == "close_all" for r in status.requests())
    assert "停止中" in win.findChild(QLabel, "status-trader").text()


def test_unreadable_database_shows_no_last_display(tmp_path):
    win, ledger_path, _ = window(tmp_path)
    ledger_path.unlink()
    win.refresh()
    assert "読めません" in win.findChild(QLabel, "status-trader").text()
    assert win.findChild(QTableWidget, "table-accounts").rowCount() == 0


# {
#   "責務": {"test_cancel_replaces_the_old_banner": "取りやめで前の受付の文を残さない検査"},
#   "処理": ["緊急停止を受け付けさせた後、確認で取りやめた操作のお知らせを検査する"],
#   "引数": {"tmp_path": "一時フォルダ"},
#   "戻り値": []
# }
def test_cancel_replaces_the_old_banner(tmp_path):
    win, _, _ = window(tmp_path, run=False)
    assert "受け付け" in win.run_operation("emergency_stop")
    assert win.run_operation("close_all") is None
    banner = win.findChild(QLabel, "status-banner").text()
    assert "受け付け" not in banner
    assert "取りやめ" in banner


# {
#   "責務": {"test_policy_is_shown_in_japanese": "売買の方針の内部の語を画面に出さない検査"},
#   "引数": {"tmp_path": "一時フォルダ"},
#   "戻り値": []
# }
def test_policy_is_shown_in_japanese(tmp_path):
    _, ledger_path, status_path = window(tmp_path)
    tables = view_tables(load_view(ledger_path, status_path, NOW))
    policies = {row[1] for row in tables["accounts"][1]}
    assert "model" not in policies and "external" not in policies
    assert policies == {"予測モデル"}


# {
#   "責務": {"test_table_columns_fit_their_text": "表の列の幅が中身の文字を切らない検査"},
#   "引数": {"tmp_path": "一時フォルダ"},
#   "戻り値": []
# }
def test_table_columns_fit_their_text(tmp_path):
    win, *_ = window(tmp_path)
    for name, table in win._tables.items():
        metrics = table.fontMetrics()
        for column in range(table.columnCount()):
            texts = [table.horizontalHeaderItem(column).text()]
            texts += [table.item(r, column).text() for r in range(table.rowCount())]
            widest = max(metrics.horizontalAdvance(text) for text in texts)
            assert table.columnWidth(column) >= widest, (name, column)


# {
#   "責務": {"test_row_numbers_are_hidden": "表の左の行番号を出さない検査"},
#   "引数": {"tmp_path": "一時フォルダ"},
#   "戻り値": []
# }
def test_row_numbers_are_hidden(tmp_path):
    win, *_ = window(tmp_path)
    assert all(table.verticalHeader().isHidden() for table in win._tables.values())


# {
#   "責務": {"test_window_starts_outside_the_repository_root": "リポジトリの外で窓が作れる検査"},
#   "処理": ["作業フォルダを一時フォルダにしてから窓を作る"],
#   "引数": {"tmp_path": "一時フォルダ", "monkeypatch": "作業フォルダを変える道具"},
#   "戻り値": []
# }
def test_window_starts_outside_the_repository_root(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    win, *_ = window(tmp_path)
    assert win.findChild(QLabel, "status-overall-mode") is not None


# {
#   "責務": {"test_batch_approve_order": "対象ごとに依頼し全体を最後にする検査"},
#   "処理": ["3つの対象を選び、確認で実行を選ぶ。依頼の順と件数を見る"],
#   "引数": {"tmp_path": "一時フォルダ"},
#   "戻り値": []
# }
def test_batch_approve_order(tmp_path):
    shown = []

    def confirm_approve(items, down):
        shown.extend(items)
        return True

    win, _, status_path = window(
        tmp_path,
        pick_scopes=lambda scopes: list(reversed(scopes)),
        confirm_approve=confirm_approve,
    )
    chosen = list(reversed(win._scopes))
    assert win.run_operation("approve")
    with StatusStore(status_path) as status:
        approved = [r.params["scope"] for r in status.requests() if r.kind == "approve"]
    assert approved == [s for s in chosen if s != "all"] + ["all"]
    assert [scope for scope, _ in shown] == approved


# {
#   "責務": {"test_batch_approve_cancel_creates_nothing": "取りやめで依頼を作らない検査"},
#   "引数": {"tmp_path": "一時フォルダ"},
#   "戻り値": []
# }
def test_batch_approve_cancel_creates_nothing(tmp_path):
    win, _, status_path = window(
        tmp_path,
        pick_scopes=lambda scopes: list(scopes),
        confirm_approve=lambda items, down: False,
    )
    assert win.run_operation("approve") is None
    assert "取りやめ" in win.findChild(QLabel, "status-banner").text()
    with StatusStore(status_path) as status:
        assert not any(r.kind == "approve" for r in status.requests())


# {
#   "責務": {"test_batch_approve_with_trader_down_asks_nothing": "停止中は画面を出さない検査"},
#   "引数": {"tmp_path": "一時フォルダ"},
#   "戻り値": []
# }
def test_batch_approve_with_trader_down_asks_nothing(tmp_path):
    def must_not_ask(*_):
        raise AssertionError("停止中は選ぶ画面を出さない")

    win, _, status_path = window(
        tmp_path, alive=False, pick_scopes=must_not_ask, confirm_approve=must_not_ask
    )
    message = win.run_operation("approve")
    assert "1件も作りませんでした" in message
    with StatusStore(status_path) as status:
        assert not any(r.kind == "approve" for r in status.requests())


# {
#   "責務": {"test_detail_lists_every_target_and_the_disclaimer": "全対象と許可の文が出る検査"},
#   "戻り値": []
# }
def test_detail_lists_every_target_and_the_disclaimer():
    from fx_trader.status.gui import approve_detail_text

    text = approve_detail_text([("USD_JPY", [("勝率", "60.0%")]), ("all", [("勝率", "55.0%")])])
    assert "USD_JPY" in text and "全体" in text
    assert "  勝率: 60.0%" in text and "  勝率: 55.0%" in text
    assert "取引してもよい" in text and "仮想口座" in text


# {
#   "責務": {"test_reason_has_no_internal_codes": "停止の理由に内部の符号を出さない検査"},
#   "処理": ["実データの形式と旧形式の理由を、利用者向けの文に直し、符号が残らないことを確かめる"],
#   "戻り値": []
# }
def test_reason_has_no_internal_codes():
    cases = [
        "stop:G1+G2 日の損失が上限に達した",
        "G1: 日の損失が上限に達した",
        "emergency:user_stop 利用者の緊急停止の操作",
    ]
    for raw in cases:
        text = reason_text(raw)
        assert text
        assert not re.search(r"G\d|S\d|user_stop|stop:|emergency:|:", text), text
    assert reason_text("G1: 日の損失が上限に達した") == (
        "停止ルールで評価に変えました(日の損失が上限に達した)"
    )
    assert reason_text("-") == "-"


# {
#   "責務": {"test_virtual_account_is_labelled": "仮想口座の識別子に仮想と付く検査"},
#   "引数": {"tmp_path": "一時フォルダ"},
#   "戻り値": []
# }
def test_virtual_account_is_labelled(tmp_path):
    _, ledger_path, status_path = window(tmp_path)
    rows = view_tables(load_view(ledger_path, status_path, NOW))["accounts"][1]
    assert rows and rows[0][0] == "main(仮想)"


# {
#   "責務": {"test_each_table_shows_six_rows": "既定の大きさで、各表が6行見えることを検査する"},
#   "処理": ["1100x900で窓を出し、表のある各タブを選んで、表の表示域の高さを測る"],
#   "引数": {"tmp_path": "一時フォルダ"},
#   "戻り値": []
# }
def test_each_table_shows_six_rows(tmp_path):
    win, *_ = window(tmp_path)
    win.resize(1100, 900)
    win.show()
    app = QApplication.instance()
    tabs = win.findChild(QTabWidget, "status-tabs")
    assert tabs is not None and tabs.count() >= 5
    for name, table in win._tables.items():
        page = table
        while page.parent() is not tabs:
            page = page.parent()
        tabs.setCurrentIndex(tabs.indexOf(page))
        for _ in range(3):
            app.processEvents()
        rows = table.viewport().height() // table.verticalHeader().defaultSectionSize()
        assert rows >= 6, (name, rows)
    win.close()


# {
#   "責務": {"test_operation_buttons_explain_themselves": "操作ボタンに説明がある検査"},
#   "引数": {"tmp_path": "一時フォルダ"},
#   "戻り値": []
# }
def test_operation_buttons_explain_themselves(tmp_path):
    win, *_ = window(tmp_path)
    help_label = win.findChild(QLabel, "op-help")
    assert help_label is not None
    for kind, op in OPERATIONS.items():
        button = win.findChild(QPushButton, f"op-{kind}")
        assert button.toolTip() == op.description
        assert op.description in help_label.text()
    assert win.findChild(QPushButton, "open-keys").toolTip()
