# {
#   "責務": {"test_status_display_layout": "状態の画面の表示を窓で確かめる"},
#   "補足": [
#     "偽の保存先だけを使い、実の資格情報・実の注文・実の口座には触れません",
#     "PySide6が入っていない環境では、このファイルを飛ばします"
#   ]
# }
import os

import pytest
from status_data import NOW, sample_snapshot

pytest.importorskip("PySide6.QtWidgets", exc_type=ImportError)
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication  # noqa: E402

from fx_trader.ledger.journal import save  # noqa: E402
from fx_trader.ledger.records import ModeChange  # noqa: E402
from fx_trader.modes.state import make_reason  # noqa: E402
from fx_trader.modes.status import ORDER_NOTE  # noqa: E402
from fx_trader.status.gui import StatusWindow, approve_summary, view_tables  # noqa: E402
from fx_trader.status.snapshot import ResumeProgress, SymbolSnapshot  # noqa: E402
from fx_trader.status.store import StatusStore  # noqa: E402
from fx_trader.status.view import load_view  # noqa: E402
from fx_trader.storage import Store  # noqa: E402

# 窓の既定の幅(論理ピクセル)。150%の拡大で画面に収まる幅の目安
WIDTH = 1100


# {
#   "責務": {"practice_case": "全体と銘柄を実践にし、承認の文が長くなる見本の記録と銘柄を返す"},
#   "処理": ["USD_JPYだけ承認済みの実践、EUR_JPYは満たしていない基準が4件の評価にする"],
#   "引数": {},
#   "戻り値": {"case": "(記録の一覧, 銘柄の状態の一覧)"}
# }
def practice_case():
    rows = [
        ModeChange(
            NOW - 3 * 86_400_000, "all", "practice", make_reason("approve", (), "利用者の承認")
        ),
        ModeChange(
            NOW - 2 * 86_400_000, "USD_JPY", "practice", make_reason("approve", (), "利用者の承認")
        ),
    ]
    symbols = (
        SymbolSnapshot("USD_JPY", 150.25, NOW - 2000, ResumeProgress(3, 10, 40, 100)),
        SymbolSnapshot(
            "EUR_JPY",
            170.5,
            NOW - 2000,
            ResumeProgress(1, 10, 5, 100, ("day_win", "drawdown", "profit_factor", "c9_holdout")),
        ),
    )
    return rows, symbols


# {
#   "責務": {"no_credentials": "資格情報を読まないことを保証する。呼ばれたら失敗させる"},
#   "処理": ["呼ばれた時点で例外を出す"],
#   "引数": {},
#   "戻り値": []
# }
def no_credentials():
    raise RuntimeError("このテストは資格情報を読みません")


# {
#   "責務": {"make_window": "指定の記録と銘柄の状態で、表示した窓を作る"},
#   "処理": ["記録と状態を一時フォルダに保存し、時刻を固定して窓を作り、表示して描画を進める"],
#   "引数": {"tmp_path": "一時フォルダ", "rows": "モード変更の記録", "symbols": "銘柄の状態"},
#   "戻り値": {"window": "表示した窓"}
# }
def make_window(tmp_path, rows, symbols):
    app = QApplication.instance() or QApplication([])
    ledger_path = tmp_path / "ledger.sqlite3"
    status_path = tmp_path / "status.sqlite3"
    with Store(ledger_path) as ledger:
        save(ledger, rows)
    snapshot = sample_snapshot(symbols=symbols)
    with StatusStore(status_path) as status:
        status.publish(snapshot, NOW - 1000)
    win = StatusWindow(
        ledger_path,
        status_path,
        now_ms=lambda: NOW,
        credential_store=no_credentials,
        interval_ms=600_000,
    )
    win.resize(WIDTH, 900)
    win.show()
    for _ in range(20):
        app.processEvents()
    return win


# {
#   "責務": {"symbol_rows": "状態の画面の銘柄の表の行を、銘柄の名前で引けるようにする"},
#   "処理": ["view_tablesの銘柄の表から、銘柄ごとに行を集める"],
#   "引数": {"view": "画面の表示"},
#   "戻り値": {"rows": "銘柄の名前から行(セルの一覧)への辞書"}
# }
def symbol_rows(view):
    header, rows = view_tables(view)["symbols"]
    return header, {row[0]: row for row in rows}


# {
#   "責務": {"test_order_note_is_shown_in_full": "取引の対象の注文の文を、省かず全文で出す"},
#   "処理": ["承認の文が長い銘柄の表示を作り、取引の対象の行の承認の文に全文が入ることを確かめる"],
#   "引数": {"tmp_path": "一時フォルダ"},
#   "戻り値": []
# }
def test_order_note_is_shown_in_full(tmp_path):
    win = make_window(tmp_path, *practice_case())
    try:
        _, by_symbol = symbol_rows(load_view(win.ledger_path, win.status_path, NOW))
        assert ORDER_NOTE in by_symbol["USD_JPY"][2]
    finally:
        win.close()


# {
#   "責務": {"test_symbol_table_fits_window": "銘柄の表が窓に収まり、再開の基準の列も見える"},
#   "処理": ["列の幅の合計を表示の幅と比べる。既知の未解決のためxfailで記録する"],
#   "引数": {"tmp_path": "一時フォルダ"},
#   "戻り値": []
# }
@pytest.mark.xfail(
    strict=True,
    reason="未解決: 承認の文が長く列の幅の合計が窓を超える。列幅の方針の決定が要る",
)
def test_symbol_table_fits_window(tmp_path):
    win = make_window(tmp_path, *practice_case())
    try:
        table = win._tables["symbols"]
        for _ in range(10):
            QApplication.instance().processEvents()
        total = sum(table.columnWidth(c) for c in range(table.columnCount()))
        assert total <= table.viewport().width()
    finally:
        win.close()


# {
#   "責務": {"test_row_gives_overall_reason": "評価中の理由を銘柄の行に出す"},
#   "処理": ["全体を評価中にし、理由の無い銘柄の承認の文に、全体が評価中の文が入ることを確かめる"],
#   "引数": {"tmp_path": "一時フォルダ"},
#   "戻り値": []
# }
def test_row_gives_overall_reason(tmp_path):
    rows = [
        ModeChange(
            NOW - 86_400_000, "USD_JPY", "evaluation", make_reason("permit", (), "利用者の承認")
        )
    ]
    symbols = (SymbolSnapshot("USD_JPY", 150.25, NOW - 2000, ResumeProgress(3, 10, 40, 100)),)
    win = make_window(tmp_path, rows, symbols)
    try:
        view = load_view(win.ledger_path, win.status_path, NOW)
        _, by_symbol = symbol_rows(view)
        assert "全体が評価中です" in by_symbol["USD_JPY"][2]
    finally:
        win.close()


# {
#   "責務": {"test_bulk_result_names_the_visible_panel": "一括の結果の文は見える欄を指す"},
#   "処理": ["件数の文を作り、同じ名前のタブを指す言い方が無いことを確かめる"],
#   "引数": {},
#   "戻り値": []
# }
def test_bulk_result_names_the_visible_panel():
    text = approve_summary([])
    assert "「依頼の結果」の欄" not in text
    assert "結果は画面の下の欄に出します" in text
