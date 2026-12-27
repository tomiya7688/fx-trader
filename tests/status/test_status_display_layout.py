# {
#   "責務": {
#     "test_status_display_layout": "銘柄の表が窓に収まり、承認の全文を選んだ行で読めると確かめる"
#   },
#   "補足": [
#     "偽の保存先(一時フォルダ)だけを使い、実の資格情報・実の注文・実の口座には触れません",
#     "PySide6が入っていない環境では、このファイルを飛ばします",
#     "150%は、QT_SCALE_FACTOR=1.5 を付けた別のプロセスで確かめます(Windowsの拡大と同じ仕組み)"
#   ]
# }
import os

import pytest
from status_data import NOW, sample_snapshot

pytest.importorskip("PySide6.QtWidgets", exc_type=ImportError)
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import subprocess  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

from PySide6.QtWidgets import QApplication, QLabel, QTabWidget  # noqa: E402

from fx_trader.ledger.journal import save  # noqa: E402
from fx_trader.ledger.records import ModeChange  # noqa: E402
from fx_trader.modes.state import make_reason  # noqa: E402
from fx_trader.modes.status import CHECK_TEXT, ORDER_NOTE  # noqa: E402
from fx_trader.status.gui import (  # noqa: E402
    StatusWindow,
    approve_summary,
    symbol_approval_short,
    view_tables,
)
from fx_trader.status.snapshot import ResumeProgress, SymbolSnapshot  # noqa: E402
from fx_trader.status.store import StatusStore  # noqa: E402
from fx_trader.status.view import load_view  # noqa: E402
from fx_trader.storage import Store  # noqa: E402

# 窓の既定の幅(論理ピクセル)。窓の最初の大きさの上限
WIDTH = 1100
# 150%を確かめる別のプロセスの、拡大の倍率と、子の検査を選ぶ印
CHILD_ENV = "STATUS_LAYOUT_CHILD"
SCALE_150 = "1.5"
# 列の幅に足す余白。gui.py の _fit_columns と同じ値
_PADDING = 24


# {
#   "責務": {
#     "practice_case": "全体を実践にし、USD_JPYは承認済みの実践、EUR_JPYは基準待ちの記録を返す"
#   },
#   "処理": ["承認の記録と、銘柄の状態(基準の未達4件を含む)を作る"],
#   "引数": {},
#   "戻り値": {"case": "(記録の一覧, 銘柄の状態の一覧)"}
# }
def practice_case():
    rows = [
        # EUR_JPYは承認済みだが、実践へ上げていないので基準待ちになる
        ModeChange(
            NOW - 4 * 86_400_000, "EUR_JPY", "evaluation", make_reason("permit", (), "利用者の承認")
        ),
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
#   "処理": [
#     "記録と状態を一時フォルダに保存し、時刻を固定して窓を作る",
#     "窓を表示して、描画を進める"
#   ],
#   "引数": {
#     "tmp_path": "一時フォルダ", "rows": "モード変更の記録",
#     "symbols": "銘柄の状態"
#   },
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
#   "責務": {"symbol_table": "窓の銘柄の表を取り出す"},
#   "処理": ["窓の表の一覧から、銘柄の表を取る"],
#   "引数": {"win": "状態の窓"},
#   "戻り値": {"table": "銘柄の表"}
# }
def symbol_table(win):
    return win._tables["symbols"]


# {
#   "責務": {"select_symbol": "銘柄の表で、銘柄の名前の行を選び、描画を進める"},
#   "処理": ["行の番号を探して選び、選びの変更が届くまで描画を進める"],
#   "引数": {"win": "状態の窓", "symbol": "銘柄の名前"},
#   "戻り値": []
# }
def select_symbol(win, symbol):
    table = symbol_table(win)
    for row in range(table.rowCount()):
        if table.item(row, 0).text() == symbol:
            table.selectRow(row)
            break
    else:
        raise AssertionError(f"銘柄の行が無い: {symbol}")
    for _ in range(5):
        QApplication.instance().processEvents()


# {
#   "責務": {"detail_label": "表の下の承認の全文の欄を取り出す"},
#   "処理": ["objectNameで欄を探す(UI Automationの名前と同じ部品)"],
#   "引数": {"win": "状態の窓"},
#   "戻り値": {"label": "承認の全文の欄"}
# }
def detail_label(win):
    label = win.findChild(QLabel, "status-symbol-detail")
    assert label is not None
    return label


# {
#   "責務": {"check_symbol_table_fits": "銘柄の表の全列が窓に入り、文字が切れないことを確かめる"},
#   "処理": [
#     "銘柄の表を今の表にして描画させ、列の幅の合計が表の表示域に収まることを確かめる",
#     "各セルの文字の幅が、その列の幅の中に収まることを確かめる"
#   ],
#   "引数": {"tmp_path": "一時フォルダ"},
#   "戻り値": {"window_width": "窓の幅(論理ピクセル)"}
# }
def check_symbol_table_fits(tmp_path):
    app = QApplication.instance() or QApplication([])
    win = make_window(tmp_path, *practice_case())
    try:
        # 銘柄の表を今の表にして、実際に描画させる(3番目の「銘柄」のタブ)
        win.findChild(QTabWidget, "status-tabs").setCurrentIndex(2)
        table = symbol_table(win)
        for _ in range(10):
            app.processEvents()
        total = sum(table.columnWidth(c) for c in range(table.columnCount()))
        assert total <= table.viewport().width(), f"列の幅{total}が表示域を超えた"
        assert table.geometry().right() <= win.width(), "表が窓の右端を超えた"
        metrics = table.fontMetrics()
        for row in range(table.rowCount()):
            for column in range(table.columnCount()):
                text = table.item(row, column).text()
                needed = metrics.horizontalAdvance(text) + _PADDING
                assert needed <= table.columnWidth(column), f"文字が切れる: {text}"
        return win.width()
    finally:
        win.close()


# {
#   "責務": {"test_symbol_table_fits_window": "100%で、銘柄の表の全列が窓に入ることを確かめる"},
#   "処理": ["拡大のない窓で、check_symbol_table_fits を行う"],
#   "引数": {"tmp_path": "一時フォルダ"},
#   "戻り値": []
# }
def test_symbol_table_fits_window(tmp_path):
    check_symbol_table_fits(tmp_path)


# {
#   "責務": {
#     "test_child_fits_window_at_150_percent": "150%の子で、銘柄の表が窓に収まると確かめる"
#   },
#   "処理": [
#     "印の環境変数が無ければ飛ばす",
#     "拡大が150%で効いていることを確かめてから、check_symbol_table_fits を行う"
#   ],
#   "引数": {"tmp_path": "一時フォルダ"},
#   "戻り値": []
# }
def test_child_fits_window_at_150_percent(tmp_path):
    if os.environ.get(CHILD_ENV) != "1":
        pytest.skip("150%の子のプロセスでだけ動く")
    app = QApplication.instance() or QApplication([])
    assert app.primaryScreen().devicePixelRatio() == float(SCALE_150), "150%の拡大が効いていない"
    check_symbol_table_fits(tmp_path)


# {
#   "責務": {
#     "test_symbol_table_fits_window_at_150_percent": "150%の別のプロセスで検査が成功する"
#   },
#   "処理": [
#     "同じファイルの150%の検査だけを、拡大の環境変数を付けた子のpytestで動かす",
#     "子の終了コードが0で、検査が飛ばされていない(成功した)ことを確かめる"
#   ],
#   "引数": {"tmp_path": "一時フォルダ"},
#   "戻り値": []
# }
def test_symbol_table_fits_window_at_150_percent(tmp_path):
    env = {**os.environ, CHILD_ENV: "1", "QT_SCALE_FACTOR": SCALE_150}
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            str(Path(__file__).resolve()),
            "-q",
            "-p",
            "no:cacheprovider",
            "-k",
            "test_child_fits_window_at_150_percent",
            "-rs",
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=170,
    )
    assert result.returncode == 0, result.stdout[-2000:]
    assert " passed" in result.stdout and "skipped" not in result.stdout


# {
#   "責務": {"test_symbol_approval_cell_is_short": "承認欄は短い文で、基準の件数だけを示す"},
#   "処理": ["取引の対象と、基準待ちの銘柄の承認欄の文を、短い文の関数と表の両方で確かめる"],
#   "引数": {"tmp_path": "一時フォルダ"},
#   "戻り値": []
# }
def test_symbol_approval_cell_is_short(tmp_path):
    win = make_window(tmp_path, *practice_case())
    try:
        _, rows = view_tables(load_view(win.ledger_path, win.status_path, NOW))["symbols"]
        by_symbol = {row[0]: row for row in rows}
        assert by_symbol["USD_JPY"][2] == "承認済み・取引の対象"
        assert by_symbol["EUR_JPY"][2] == "承認済み・基準待ち(4件)"
        assert symbol_approval_short("valid", True, ()) == "承認済み・取引の対象"
        assert symbol_approval_short("valid", False, ()) == "承認済み・基準待ち"
        assert symbol_approval_short(None, False, ()) == "未承認"
    finally:
        win.close()


# {
#   "責務": {
#     "test_selected_row_shows_all_reasons": "行を選ぶと、足りない基準を全部、表の下の欄に出す"
#   },
#   "処理": ["EUR_JPYの行を選び、4件の基準の文がすべて欄に入り、ほかN件の省きが無いことを確かめる"],
#   "引数": {"tmp_path": "一時フォルダ"},
#   "戻り値": []
# }
def test_selected_row_shows_all_reasons(tmp_path):
    win = make_window(tmp_path, *practice_case())
    try:
        select_symbol(win, "EUR_JPY")
        text = detail_label(win).text()
        for name in ("day_win", "drawdown", "profit_factor", "c9_holdout"):
            assert CHECK_TEXT[name] in text
        assert "ほか" not in text
        assert detail_label(win).accessibleName() == text
    finally:
        win.close()


# {
#   "責務": {
#     "test_selected_trading_row_shows_order_note": "取引の対象の行で、注文が出ない理由の全文を出す"
#   },
#   "処理": ["USD_JPYの行を選び、欄に注文が出ない理由の全文が入ることを確かめる"],
#   "引数": {"tmp_path": "一時フォルダ"},
#   "戻り値": []
# }
def test_selected_trading_row_shows_order_note(tmp_path):
    win = make_window(tmp_path, *practice_case())
    try:
        select_symbol(win, "USD_JPY")
        assert ORDER_NOTE in detail_label(win).text()
    finally:
        win.close()


# {
#   "責務": {
#     "test_no_selection_shows_how_to_see_full_text": "全文の出し方を1行で示す"
#   },
#   "処理": ["行を選ばない窓の欄に「行を選ぶと」の案内が出て、改行が無いことを確かめる"],
#   "引数": {"tmp_path": "一時フォルダ"},
#   "戻り値": []
# }
def test_no_selection_shows_how_to_see_full_text(tmp_path):
    win = make_window(tmp_path, *practice_case())
    try:
        text = detail_label(win).text()
        assert text.startswith("行を選ぶと")
        assert "\n" not in text
    finally:
        win.close()


# {
#   "責務": {"test_selection_survives_refresh": "毎秒の更新の後も、選んだ行と全文の欄を保つ"},
#   "処理": ["EUR_JPYを選び、更新を1回行い、選びと欄の文が変わらないことを確かめる"],
#   "引数": {"tmp_path": "一時フォルダ"},
#   "戻り値": []
# }
def test_selection_survives_refresh(tmp_path):
    win = make_window(tmp_path, *practice_case())
    try:
        select_symbol(win, "EUR_JPY")
        before = detail_label(win).text()
        win.refresh()
        for _ in range(5):
            QApplication.instance().processEvents()
        selected = symbol_table(win).selectionModel().selectedRows()
        assert len(selected) == 1
        assert symbol_table(win).item(selected[0].row(), 0).text() == "EUR_JPY"
        assert detail_label(win).text() == before
    finally:
        win.close()


# {
#   "責務": {
#     "test_row_gives_overall_reason": "評価中の銘柄の表の短い文が基準待ちで出ることを確かめる"
#   },
#   "処理": ["全体を評価中にし、理由の無い銘柄の表の承認欄が基準待ちの文で始まることを確かめる"],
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
        _, rows_by_symbol = view_tables(load_view(win.ledger_path, win.status_path, NOW))["symbols"]
        by_symbol = {row[0]: row for row in rows_by_symbol}
        # 表の短い文は「基準待ち」の件数で示し、全体の理由の全文は行を選んだ時の欄に出す
        assert by_symbol["USD_JPY"][2].startswith("承認済み・基準待ち")
    finally:
        win.close()


# {
#   "責務": {
#     "test_selected_evaluation_row_shows_overall_reason": "評価中の行の全文に全体の理由を出す"
#   },
#   "処理": ["USD_JPYを評価中にして行を選び、承認の全文の欄に全体が評価中の文が入ることを確かめる"],
#   "引数": {"tmp_path": "一時フォルダ"},
#   "戻り値": []
# }
def test_selected_evaluation_row_shows_overall_reason_in_full(tmp_path):
    rows = [
        ModeChange(
            NOW - 86_400_000, "USD_JPY", "evaluation", make_reason("permit", (), "利用者の承認")
        )
    ]
    symbols = (SymbolSnapshot("USD_JPY", 150.25, NOW - 2000, ResumeProgress(3, 10, 40, 100)),)
    win = make_window(tmp_path, rows, symbols)
    try:
        select_symbol(win, "USD_JPY")
        assert "全体が評価中です" in detail_label(win).text()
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
