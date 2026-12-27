# {
#   "責務": {"test_status_gui": "PySide6の状態の画面を、画面なし(offscreen)で試す"},
#   "補足": ["PySide6が入っていない環境では、このファイルを飛ばします"]
# }
import os
import re
import sqlite3

import pytest
from status_data import NOW, fill_ledger, sample_snapshot, trade

pytest.importorskip("PySide6.QtWidgets", exc_type=ImportError)
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication, QLabel, QPushButton, QTableWidget, QTabWidget  # noqa: E402

from fx_trader.ledger.journal import save  # noqa: E402
from fx_trader.ledger.records import ModeChange  # noqa: E402
from fx_trader.modes.state import make_reason  # noqa: E402
from fx_trader.status.fmt import signed_yen  # noqa: E402
from fx_trader.status.gui import (  # noqa: E402
    StatusWindow,
    overall_lines,
    result_lines,
    scope_label,
    view_tables,
)
from fx_trader.status.operations import NOTICES, OPERATIONS  # noqa: E402
from fx_trader.status.reasons import reason_text  # noqa: E402
from fx_trader.status.snapshot import AccountDetail, PositionView  # noqa: E402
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
    options = {"pick_scopes": lambda scopes: scopes[:1], "confirm_revoke": lambda *_: None}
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
    assert win.findChild(QLabel, "status-overall-mode").accessibleName().startswith("モード")
    table = win.findChild(QTableWidget, "table-accounts")
    assert table.rowCount() >= 1 and table.accessibleName()


def test_value_labels_expose_their_current_text_as_name(tmp_path):
    # UIAの Name は見出しだけでなく、今の値も含むこと(値が読めないと状態を確認できないため)
    win, *_ = window(tmp_path)
    win.refresh()
    assert win.findChild(QLabel, "status-overall-mode").accessibleName() == "モード: 評価"
    assert win.findChild(QLabel, "status-trader").accessibleName() == "取引の処理: 動作中"


def test_reason_and_change_time_are_not_double_parenthesised(tmp_path):
    # 理由の文の後ろの時刻は、理由の括弧と続けると読みにくいので、全角の括弧で「変わった時刻」にする
    _, ledger_path, status_path = window(tmp_path)
    view = load_view(ledger_path, status_path, NOW)
    text = overall_lines(view)["status-reason"]
    assert ")(" not in text
    assert text.endswith("（変わった時刻: 2026-11-30 09:00）")


def test_banner_and_help_names_carry_their_text(tmp_path):
    # お知らせと操作の説明は、UI Automation の Name に文の中身を含める(見出しだけでは読めないため)
    win, *_ = window(tmp_path, run=False)
    win.run_operation("emergency_stop")
    banner = win.findChild(QLabel, "status-banner")
    assert banner.accessibleName() == f"お知らせ: {banner.text()}"
    assert banner.text() != ""
    help_label = win.findChild(QLabel, "op-help")
    assert help_label.accessibleName().startswith("操作の説明: 緊急停止")


def test_emergency_reason_is_not_repeated(tmp_path):
    # 利用者の緊急停止は、理由の文を1回だけ出す(同じ意味の補足を付けない)
    win, ledger_path, status_path = window(tmp_path, run=False)
    win.run_operation("emergency_stop")
    text = overall_lines(load_view(ledger_path, status_path, NOW))["status-reason"]
    assert text.startswith("緊急停止にしました(利用者が緊急停止を操作した)")
    assert "利用者の緊急停止の操作" not in text


def test_request_status_is_shown_in_japanese(tmp_path):
    # 依頼の結果の「状態」は内部の語(done など)でなく、日本語で出す
    _, ledger_path, status_path = window(tmp_path)
    with StatusStore(status_path) as status:
        request_id = status.add_request("emergency_stop", {}, NOW)
        status.claim(NOW)
        status.finish(request_id, True, "受け付けました", NOW)
    view = load_view(ledger_path, status_path, NOW)
    rows = view_tables(view)["requests"][1]
    assert rows[0][2] == "実行済み", rows
    assert rows[0][3] == "受け付けました"


def test_price_cell_separates_price_time_and_age(tmp_path):
    # 現在の価格の欄は、値と時刻・経過を括弧で分けて読めるようにする(空白だけでつなげない)
    _, ledger_path, status_path = window(tmp_path)
    view = load_view(ledger_path, status_path, NOW)
    rows = view_tables(view)["symbols"][1]
    btc = next(row for row in rows if row[0] == "BTC_JPY")
    assert btc[3] == "9,600,000(10:04:30、30秒前)", btc


def test_unreadable_database_message_has_no_english(tmp_path):
    # 壊れたDBの理由は、内部の英語の例外文を出さず、日本語で出す
    QApplication.instance() or QApplication([])
    ledger_path = tmp_path / "ledger.sqlite3"
    status_path = tmp_path / "status.sqlite3"
    ledger_path.write_bytes(b"not a database" * 100)
    status_path.write_bytes(b"not a database" * 100)
    win = StatusWindow(ledger_path, status_path, now_ms=lambda: NOW)
    win.refresh()
    text = win.findChild(QLabel, "status-trader").text()
    assert "読めません" in text, text
    assert not re.search(r"[A-Za-z]{4,}", text), text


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

    def confirm_approve(items, down, account_id):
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
        confirm_approve=lambda items, down, account_id: False,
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

    text = approve_detail_text(
        [("USD_JPY", [("勝率", "60.0%")]), ("all", [("勝率", "55.0%")])], "only-01"
    )
    assert text.startswith("承認先の口座: only-01(仮想)")
    assert "USD_JPY" in text and "全体" in text
    assert "  勝率: 60.0%" in text and "  勝率: 55.0%" in text
    assert "許可の記録です" in text and "取引しません" in text and "仮想口座" in text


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
    assert reason_text("G1: 日の損失が上限に達した").startswith(
        "停止ルールで評価に変わりました（原因は日の損失が上限に達した）。"
    )
    assert reason_text("-") == "停止の記録はありません"


# {
#   "責務": {"test_reason_texts_follow_the_rules": "停止の番号の説明が判定条件と一致するかを検査"},
#   "処理": [
#     "G3は連敗でなく直近の日の勝率で判定するので、説明に連続の語を使わない",
#     "G4とG5は日数を設定で変えられるので、説明に固定の日数を書かない"
#   ],
#   "引数": [],
#   "戻り値": []
# }
def test_reason_texts_follow_the_rules():
    assert "勝率" in reason_text("stop:G3")
    assert "連続" not in reason_text("stop:G3")
    assert "2日" not in reason_text("stop:G4")
    assert "2日" not in reason_text("stop:G5")


# {
#   "責務": {"test_paper_start_is_not_an_approval": "仮想の開始の文が承認と混ざらないか検査"},
#   "処理": ["approve:paperの文は仮想の運用の開始だけを書き、承認・成績・実践へ変えた文を含めない"],
#   "引数": [],
#   "戻り値": []
# }
def test_paper_start_is_not_an_approval():
    text = reason_text(make_reason("approve", ["paper"]))
    assert text == reason_text("approve:paper")
    assert "成績は判定していません" in text
    assert "承認" not in text
    assert "成績で" not in text
    assert "実践に変えました" not in text


# {
#   "責務": {"test_review_and_model_keep_their_information": "見直しの理由と版が消えないか検査"},
#   "処理": [
#     "review:の理由は、符号ではなく日本語の理由を出す",
#     "model:の版は版の名前を残し、変更種別を日本語にする"
#   ],
#   "引数": [],
#   "戻り値": []
# }
def test_review_and_model_keep_their_information():
    assert "短い期間に停止を繰り返した" in reason_text("review:repeat_stop")
    assert "基準を満たせない日が続いた" in reason_text("review:no_recovery")
    changed = reason_text("model:v20261201|changed")
    assert "v20261201" in changed
    assert "手法や指標の組み合わせを変えた" in changed
    same = reason_text("model:v20261201|same")
    assert "v20261201" in same
    assert "変えた" not in same
    assert "same" not in same and "changed" not in changed


# {
#   "責務": {"test_every_reason_code_is_shown_in_japanese": "理由の符号が全て日本語で出るか検査"},
#   "処理": [
#     "manager.pyが使う番号と種類を、make_reasonで作って表示する",
#     "表示に日本語が含まれ、符号がそのまま残らないことを確かめる"
#   ],
#   "引数": [],
#   "戻り値": []
# }
def test_every_reason_code_is_shown_in_japanese():
    codes = [f"G{n}" for n in range(1, 9)] + [f"S{n}" for n in range(1, 4)]
    codes += ["user_stop", "order_failures", "price_gap", "auto", "repeat_stop", "no_recovery"]
    japanese = re.compile(r"[ぁ-んァ-ヶ一-龠]")
    for code in codes:
        for event in ("stop", "hit", "resume", "emergency"):
            text = reason_text(make_reason(event, [code], "メモ"))
            assert japanese.search(text), (event, code, text)
            assert f"{code}" not in text.replace("(", " ").split(" ")[0], text
            assert code not in text, (event, code, text)
    for kind in ("same", "changed"):
        assert japanese.search(reason_text(make_reason("model", [f"v1|{kind}"])))
    assert reason_text(make_reason("release")) == "緊急停止を解除しました"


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


# {
#   "責務": {"test_revoke_asks_only_approved_scopes": "取り消しは承認済みの対象だけを選ばせる検査"},
#   "処理": ["承認を記録し、全部を選んで取り消す。即時決済を選んだ値が依頼に入ることを確かめる"],
#   "引数": {"tmp_path": "一時フォルダ"},
#   "戻り値": []
# }
def test_revoke_asks_only_approved_scopes(tmp_path):
    asked = []
    win, ledger_path, status_path = window(
        tmp_path,
        pick_scopes=lambda scopes: asked.append(scopes) or scopes,
        confirm_revoke=lambda scopes, down: True,
    )
    with Store(ledger_path) as ledger:
        save(
            ledger,
            [ModeChange(NOW - 100, "EUR_JPY", "practice", make_reason("approve"))],
        )
    assert "受け付けました" in win.run_operation("revoke_approval")
    assert "EUR_JPY" in asked[0] and "BTC_JPY" not in asked[0]
    with StatusStore(status_path) as status:
        sent = [r.params for r in status.requests() if r.kind == "revoke_approval"]
    assert {"scope": "EUR_JPY", "close_now": "1", "account_id": "main"} in sent


def test_revoke_cancel_creates_nothing(tmp_path):
    win, ledger_path, status_path = window(tmp_path, confirm_revoke=lambda scopes, down: None)
    with Store(ledger_path) as ledger:
        save(ledger, [ModeChange(NOW - 100, "EUR_JPY", "practice", make_reason("approve"))])
    assert win.run_operation("revoke_approval") is None
    with StatusStore(status_path) as status:
        assert status.requests() == []


def test_confirming_a_failure_without_any_says_so(tmp_path):
    win, _, status_path = window(tmp_path)
    assert "対象はありません" in win.run_operation("confirm_revoked")
    with StatusStore(status_path) as status:
        assert status.requests() == []


def test_approval_state_is_shown_in_japanese(tmp_path):
    _, ledger_path, status_path = window(tmp_path)
    with Store(ledger_path) as ledger:
        save(
            ledger,
            [
                ModeChange(NOW - 100, "EUR_JPY", "practice", make_reason("approve")),
                ModeChange(NOW - 90, "EUR_JPY", "practice", make_reason("revoke", ["request"])),
            ],
        )
    view = load_view(ledger_path, status_path, NOW)
    rows = {row[0]: row for row in view_tables(view)["symbols"][1]}
    assert rows["EUR_JPY"][2] == "承認の取消中" and rows["BTC_JPY"][2] == "未承認"
    assert overall_lines(view)["status-approval"] == "未承認"
    for step in ("request", "retry", "failed", "done"):
        assert "revoke" not in reason_text(make_reason("revoke", [step]))


def test_revoke_uses_the_account_shown_on_the_screen(tmp_path):
    # mainの記録も公開も無く、only-01だけを使う形
    QApplication.instance() or QApplication([])
    ledger_path = tmp_path / "ledger.sqlite3"
    status_path = tmp_path / "status.sqlite3"
    with Store(ledger_path) as ledger:
        change = ModeChange(NOW - 100, "EUR_JPY", "practice", make_reason("approve"), "only-01")
        save(ledger, [change])
    detail = AccountDetail("only-01", "model", "evaluation", None)
    with StatusStore(status_path) as status:
        status.publish(sample_snapshot(accounts=(detail,)), NOW - 1000)
    win = StatusWindow(
        ledger_path,
        status_path,
        now_ms=lambda: NOW,
        pick_scopes=lambda scopes: scopes,
        confirm_revoke=lambda scopes, down: False,
    )
    view = load_view(ledger_path, status_path, NOW)
    rows = {row[0]: row for row in view_tables(view)["symbols"][1]}
    assert rows["EUR_JPY"][2].startswith("承認済み・")
    assert "受け付けました" in win.run_operation("revoke_approval")
    with StatusStore(status_path) as status:
        sent = [r.params for r in status.requests() if r.kind == "revoke_approval"]
    assert sent == [{"scope": "EUR_JPY", "account_id": "only-01"}]


# {
#   "責務": {"test_approve_uses_shown_account": "mainが無い時、一括承認が画面の口座を使う検査"},
#   "処理": [
#     "mainの記録も公開も無く、only-01だけの記録と公開を用意する",
#     "only-01の仮想取引を1件保存する。判定が既定のmainに戻れば件数0になり失敗する",
#     "一括承認でUSD_JPYを選び、確認に出る口座・判定の件数と損益と依頼の口座を見る"
#   ],
#   "引数": {"tmp_path": "一時フォルダ"},
#   "戻り値": []
# }
def test_approve_uses_the_account_shown_without_main(tmp_path):
    QApplication.instance() or QApplication([])
    ledger_path = tmp_path / "ledger.sqlite3"
    status_path = tmp_path / "status.sqlite3"
    with Store(ledger_path) as ledger:
        save(
            ledger,
            [
                ModeChange(NOW - 100, "USD_JPY", "practice", make_reason("approve"), "only-01"),
                # 表示口座の取引は1件・+1500円。mainの取引は無いままにする(有無で表示口座が変わる)
                trade(trade_id="v1", account_id="only-01", pnl=1500.0),
            ],
        )
    detail = AccountDetail("only-01", "model", "evaluation", None)
    with StatusStore(status_path) as status:
        status.publish(sample_snapshot(accounts=(detail,)), NOW - 1000)
    shown = []
    dialog_accounts = []

    def confirm_approve(items, down, account_id):
        shown.extend(items)
        dialog_accounts.append(account_id)
        return True

    win = StatusWindow(
        ledger_path,
        status_path,
        now_ms=lambda: NOW,
        pick_scopes=lambda scopes: ["USD_JPY"],
        confirm_approve=confirm_approve,
    )
    assert "受け付けました" in win.run_operation("approve")
    with StatusStore(status_path) as status:
        sent = [r.params for r in status.requests() if r.kind == "approve"]
    assert sent == [{"scope": "USD_JPY", "account_id": "only-01"}]
    assert [scope for scope, _ in shown] == ["USD_JPY"]
    assert dialog_accounts == ["only-01"]
    judgement = dict(shown[0][1])
    assert judgement["仮想口座の取引"] == "1件"
    assert judgement["損益の合計"] == signed_yen(1500.0)


def test_a_failure_in_the_middle_shows_accepted_and_missing_targets(tmp_path, monkeypatch):
    win, ledger_path, status_path = window(
        tmp_path,
        pick_scopes=lambda scopes: scopes,
        confirm_revoke=lambda scopes, down: False,
    )
    with Store(ledger_path) as ledger:
        save(
            ledger,
            [
                ModeChange(NOW - 100, scope, "practice", make_reason("approve"))
                for scope in ("EUR_JPY", "USD_JPY")
            ],
        )
    original = StatusStore.add_request

    def second_fails(self, kind, params, now_ms):
        if params["scope"] != "EUR_JPY":
            raise sqlite3.OperationalError("locked")
        return original(self, kind, params, now_ms)

    monkeypatch.setattr(StatusStore, "add_request", second_fails)
    message = win.run_operation("revoke_approval")
    assert "1件受け付けました" in message
    missing = message.split("依頼を作っていない対象: ")[1]
    assert "USD_JPY" in missing and "EUR_JPY" not in missing


# {
#   "責務": {"_close_window": "仮想口座の建玉を公開して窓を作り、確認の内容を記録する"},
#   "処理": ["窓を作り、口座の一覧(建玉つき)を公開し、確認の関数を記録用の関数に差し替える"],
#   "引数": {"tmp_path": "一時フォルダ", "accounts": "仮想口座の一覧。空の一覧は口座の情報なし"},
#   "戻り値": {"window": "(窓, 確認の記録の一覧, 状態のファイル)"}
# }
def _close_window(tmp_path, accounts):
    win, _, status_path = window(tmp_path, run=True)
    with StatusStore(status_path) as status:
        status.publish(sample_snapshot(accounts=accounts), NOW - 1000)
    asked = []

    def record(kind, description, lines, down):
        asked.append(list(lines))
        return True

    win._confirm = record
    return win, asked, status_path


def _positions(count):
    return tuple(
        PositionView(f"r{n}", f"SYM{n}", 1 if n % 2 else -1, 100.0 * n, 0.0, None, None, None)
        for n in range(1, count + 1)
    )


def test_close_all_confirmation_shows_count_and_first_positions(tmp_path):
    accounts = (AccountDetail("main", "model", "evaluation", None, _positions(7)),)
    win, asked, status_path = _close_window(tmp_path, accounts)
    assert win.run_operation("close_all")
    lines = asked[0]
    assert ("建玉の件数", "7件") in lines
    assert ("対象", "仮想口座: main") in lines
    assert ("口座 main", "7件") in lines
    assert ("建玉1", "main SYM1 買い 100") in lines and ("建玉5", "main SYM5 買い 500") in lines
    assert ("建玉6", "main SYM6 売り 600") not in lines
    assert ("残り", "2件") in lines
    with StatusStore(status_path) as status:
        assert any(r.kind == "close_all" for r in status.requests())


def test_close_all_with_no_positions_creates_no_request(tmp_path):
    accounts = (AccountDetail("main", "model", "evaluation", None, ()),)
    win, asked, status_path = _close_window(tmp_path, accounts)
    assert win.run_operation("close_all") == NOTICES["close_all_empty"]
    assert asked == []
    with StatusStore(status_path) as status:
        assert not any(r.kind == "close_all" for r in status.requests())


def test_close_all_unknown_positions_say_unknown_and_still_allow_request(tmp_path):
    win, asked, status_path = _close_window(tmp_path, ())
    assert win.run_operation("close_all")
    assert ("建玉の件数", "分かりません") in asked[0]
    with StatusStore(status_path) as status:
        assert any(r.kind == "close_all" for r in status.requests())


def test_stop_reason_gives_cause_change_and_next_step():
    text = reason_text(make_reason("stop", ["G1"]))
    assert text.startswith("停止ルールで評価に変わりました（原因は日の損失が上限に達した）。")
    assert "このアプリはまだ実際の業者へ注文を出さないため、実の建玉はありません" in text
    assert "この停止ルールでは仮想の取引は止めません" in text and "利用者の操作は不要です" in text
    assert "実の建玉を決済" not in text and "実の新規注文を止め" not in text
    assert "仮想の取引は続きます" not in text
    assert "緊急停止" in text
    assert "変えました" not in text


def test_stop_text_reads_naturally_for_any_cause():
    # 原因の文の末尾が「ため」に続けられない形でも、自然な日本語になる
    for raw in ["stop:S2", "stop:ZZ9", "stop:G3+S2"]:
        text = reason_text(raw)
        assert "停止ルールで評価に変わりました（原因は" in text
        assert "未満ため" not in text and "低いため" not in text and "未知ため" not in text
    assert "（原因は直近の利益÷損失が基準未満）" in reason_text("stop:S2")
    assert "（原因はZZ9）" in reason_text("stop:ZZ9")


# {
#   "責務": {"test_empty_tables_show_a_note_and_hide_it_when_rows_arrive":
#     "行が無い表に空の説明を出し、行で消すことを確かめる"},
#   "処理": [
#     "依頼が無い窓で空の説明を出すことを見る",
#     "依頼を1件入れて更新し、説明が消えることを見る"
#   ],
#   "引数": {"tmp_path": "一時フォルダ"},
#   "戻り値": []
# }
def test_empty_tables_show_a_note_and_hide_it_when_rows_arrive(tmp_path):
    win, _, status_path = window(tmp_path)
    label = win.findChild(QLabel, "empty-requests")
    assert label is not None and label.text() == "まだ依頼はありません"
    assert not label.isHidden()
    with StatusStore(status_path) as status:
        status.add_request("emergency_stop", {}, NOW)
    win.refresh()
    assert label.isHidden()


# {
#   "責務": {"test_every_table_has_an_empty_note_with_its_own_text":
#     "全部の表に空の説明があり、表ごとに文が違うことを確かめる"},
#   "処理": ["5つの表の空の説明の文を集め、5つとも空でなく、重ならないことを見る"],
#   "引数": {"tmp_path": "一時フォルダ"},
#   "戻り値": []
# }
def test_every_table_has_an_empty_note_with_its_own_text(tmp_path):
    win, *_ = window(tmp_path)
    texts = {}
    for name in ("accounts", "positions", "symbols", "alerts", "requests"):
        label = win.findChild(QLabel, f"empty-{name}")
        assert label is not None, name
        texts[name] = label.text()
    assert all(texts.values()), texts
    assert len(set(texts.values())) == 5, texts
    assert texts["alerts"] == "異常はありません"


# {
#   "責務": {"test_unreadable_database_does_not_claim_empty_tables":
#     "読めない時は、空の表を『異常はありません』と言わないことを確かめる"},
#   "処理": ["壊れたDBで更新し、空の説明が『読めない』を出すことを見る"],
#   "引数": {"tmp_path": "一時フォルダ"},
#   "戻り値": []
# }
def test_unreadable_database_does_not_claim_empty_tables(tmp_path):
    QApplication.instance() or QApplication([])
    ledger_path = tmp_path / "ledger.sqlite3"
    status_path = tmp_path / "status.sqlite3"
    ledger_path.write_bytes(b"not a database" * 100)
    status_path.write_bytes(b"not a database" * 100)
    win = StatusWindow(ledger_path, status_path, now_ms=lambda: NOW)
    win.refresh()
    for name in ("alerts", "requests"):
        assert "読めない" in win.findChild(QLabel, f"empty-{name}").text()


# {
#   "責務": {"test_resume_column_names_its_numbers":
#     "再開の基準の値に、取引日と件数の名前が付くことを確かめる"},
#   "処理": ["銘柄の表の再開の基準の欄が、名前つきの文になっていることを見る"],
#   "引数": {"tmp_path": "一時フォルダ"},
#   "戻り値": []
# }
def test_resume_column_names_its_numbers(tmp_path):
    _, ledger_path, status_path = window(tmp_path)
    view = load_view(ledger_path, status_path, NOW)
    header, rows = view_tables(view)["symbols"]
    assert header[-1] == "再開の基準(取引日、件数)", header
    cells = [row[-1] for row in rows if row[-1] != "-"]
    assert cells and all(cell.startswith("取引日 ") and "、件数 " in cell for cell in cells), cells


# {
#   "責務": {"test_operation_names_say_what_happens": "操作名が起きることを表すことを確かめる"},
#   "処理": ["3つの操作の名前を見る。内部の識別子は変わらないことも見る"],
#   "引数": {},
#   "戻り値": []
# }
def test_operation_names_say_what_happens():
    assert OPERATIONS["confirm_revoked"].label == "取消失敗を取消済みにする"
    assert OPERATIONS["evaluation_stop"].label == "仮想口座の評価を止める"
    assert OPERATIONS["evaluation_start"].label == "仮想口座の評価を再開する"
    assert set(OPERATIONS) >= {"confirm_revoked", "evaluation_stop", "evaluation_start"}


# {
#   "責務": {
#     "test_stopping_evaluation_asks_and_cancel_creates_nothing":
#     "評価の停止で確認の画面が出て、取りやめると依頼が作られないことを確かめる"
#   },
#   "処理": ["確認の画面の実物を差し替えずに開き、キャンセルで閉じた時に依頼が無いことを見る"],
#   "引数": {"tmp_path": "一時フォルダ", "monkeypatch": "差し替え"},
#   "戻り値": []
# }
def test_stopping_evaluation_asks_and_cancel_creates_nothing(tmp_path, monkeypatch):
    from PySide6.QtWidgets import QMessageBox

    shown = []

    def fake_exec(self):
        # 確認の画面は出るが、利用者は何も押さない(取りやめと同じ)
        shown.append((self.windowTitle(), self.text()))
        return 0

    monkeypatch.setattr(QMessageBox, "exec", fake_exec)
    _, ledger_path, status_path = window(tmp_path)
    win = StatusWindow(ledger_path, status_path, now_ms=lambda: NOW)
    assert win.run_operation("evaluation_stop") is None
    assert len(shown) == 1, shown
    assert shown[0][0] == "確認: 仮想口座の評価を止める"
    assert "仮想口座の評価を止めます" in shown[0][1]
    with StatusStore(status_path) as status:
        assert not any(r.kind == "evaluation_stop" for r in status.requests())


# {
#   "責務": {"test_symbol_mode_matches_approval": "承認の無い銘柄を実践と表示しないことを確かめる"},
#   "処理": ["見本の記録のUSD_JPYは実践の変更を持つが承認は無い", "銘柄の表でモードと承認を読む"],
#   "引数": {"tmp_path": "一時フォルダ"},
#   "戻り値": []
# }
def test_symbol_mode_matches_approval(tmp_path):
    win, _, _ = window(tmp_path)
    table = win.findChild(QTableWidget, "table-symbols")
    rows = {
        table.item(r, 0).text(): (table.item(r, 1).text(), table.item(r, 2).text())
        for r in range(table.rowCount())
    }
    mode, approval = rows["USD_JPY"]
    assert approval == "未承認"
    assert mode != "実践"


# {
#   "責務": {"result_window": "結果の欄を読む検査用に、時計を渡せる窓を作る"},
#   "処理": ["窓と同じ作りで、時計の関数だけを差し替える"],
#   "引数": {"tmp_path": "一時フォルダ", "clock": "現在の時刻を返す関数"},
#   "戻り値": {"window": "(窓, 状態のファイル)"}
# }
def result_window(tmp_path, clock, **extra):
    win, _, status_path = window(tmp_path, **extra)
    win.now_ms = clock
    return win, status_path


# {
#   "責務": {"test_approve_result_shows_on_the_same_screen": "承認の結果が同じ窓に出る検査"},
#   "処理": [
#     "2銘柄を承認し、結果の欄に両方が処理中と出ることを見る",
#     "取引の処理が1件を通し、1件を理由つきで拒否したあと、欄が対象ごとに変わることを見る"
#   ],
#   "引数": {"tmp_path": "一時フォルダ"},
#   "戻り値": []
# }
def test_approve_result_shows_on_the_same_screen(tmp_path):
    win, status_path = result_window(
        tmp_path,
        lambda: NOW,
        pick_scopes=lambda scopes: ["EUR_JPY", "USD_JPY"],
        confirm_approve=lambda items, down, account_id: True,
    )
    win.run_operation("approve")
    panel = win.findChild(QLabel, "op-result")
    assert "処理中" in panel.text()
    assert "EUR_JPY" in panel.text() and "USD_JPY" in panel.text()
    assert panel.accessibleName().startswith("依頼の結果:")
    with StatusStore(status_path) as status:
        first, second = [r.id for r in status.requests() if r.kind == "approve"]
        assert len(status.claim(NOW)) == 2
        assert status.finish(first, True, "承認しました", NOW)
        assert status.finish(second, False, "判定の条件を満たしません", NOW)
    win.refresh()
    assert "処理中" not in panel.text()
    assert "通りました: 承認しました" in panel.text()
    assert "拒否されました: 判定の条件を満たしません" in panel.text()
    assert panel.accessibleName() == f"依頼の結果: {panel.text()}"


# {
#   "責務": {"test_batch_result_covers_more_than_recent_requests": "7件すべての結果が出る検査"},
#   "処理": ["7対象を承認し、全部を通して、欄に7件の結果が出ることを見る"],
#   "引数": {"tmp_path": "一時フォルダ"},
#   "戻り値": []
# }
def test_batch_result_covers_more_than_recent_requests(tmp_path):
    scopes = ["EUR_JPY", "USD_JPY", "GBP_JPY", "AUD_JPY", "CAD_JPY", "CHF_JPY", "all"]
    win, status_path = result_window(
        tmp_path,
        lambda: NOW,
        pick_scopes=lambda _: list(scopes),
        confirm_approve=lambda items, down, account_id: True,
    )
    win.run_operation("approve")
    with StatusStore(status_path) as status:
        status.claim(NOW)
        for request in [r for r in status.requests() if r.kind == "approve"]:
            # 結果文に依頼の対象を入れ、行がどの依頼の結果かを検査できるようにする
            assert status.finish(request.id, True, request.params["scope"], NOW)
    win.refresh()
    lines = win.findChild(QLabel, "op-result").text().splitlines()
    assert len(lines) == len(scopes)
    for scope in scopes:
        assert f"{scope_label(scope)}: 通りました: {scope}" in lines


# {
#   "責務": {"test_result_lines_name_each_state": "依頼の状態ごとの文が、日本語で正しく出る検査"},
#   "戻り値": []
# }
def test_result_lines_name_each_state():
    from fx_trader.status.store import Request

    def req(request_id, status, result="", created=NOW - 100):
        return Request(request_id, "approve", {}, created, status, result, None)

    found = {
        1: req(1, "pending"),
        2: req(2, "claimed"),
        3: req(3, "done", "承認しました"),
        4: req(4, "failed", "判定の条件を満たしません"),
        5: req(5, "pending", created=NOW - 61_000),
    }
    tracked = [(1, "EUR_JPY"), (2, "USD_JPY"), (3, "GBP_JPY"), (4, "AUD_JPY"), (5, "CAD_JPY")]
    assert result_lines(tracked, found, NOW) == [
        "EUR_JPY: 処理中(取引の処理が受け取るのを待っています)",
        "USD_JPY: 処理中(取引の処理が実行しています)",
        "GBP_JPY: 通りました: 承認しました",
        "AUD_JPY: 拒否されました: 判定の条件を満たしません",
        "CAD_JPY: 期限切れのため実行しませんでした",
    ]
    assert result_lines([(9, "NZD_JPY")], found, NOW) == ["NZD_JPY: 依頼の記録が見つかりません"]


# {
#   "責務": {"test_expired_approval_is_not_shown_as_processing": "期限切れを処理中と出さない検査"},
#   "処理": ["承認を1件作り、時計を61秒進めて更新し、期限切れと出ることを見る"],
#   "引数": {"tmp_path": "一時フォルダ"},
#   "戻り値": []
# }
def test_expired_approval_is_not_shown_as_processing(tmp_path):
    clock = {"now": NOW}
    win, _ = result_window(
        tmp_path,
        lambda: clock["now"],
        pick_scopes=lambda scopes: ["EUR_JPY"],
        confirm_approve=lambda items, down, account_id: True,
    )
    win.run_operation("approve")
    assert "処理中" in win.findChild(QLabel, "op-result").text()
    clock["now"] = NOW + 61_000
    win.refresh()
    text = win.findChild(QLabel, "op-result").text()
    assert "期限切れ" in text and "処理中" not in text


# {
#   "責務": {"test_cancel_clears_the_result_panel": "取りやめた時に、前の結果の欄を消す検査"},
#   "処理": ["承認を1件作ってから、次の承認を取りやめ、欄が空になることを見る"],
#   "引数": {"tmp_path": "一時フォルダ"},
#   "戻り値": []
# }
def test_cancel_clears_the_result_panel(tmp_path):
    picks = {"scopes": ["EUR_JPY"]}
    win, _ = result_window(
        tmp_path,
        lambda: NOW,
        pick_scopes=lambda scopes: list(picks["scopes"]),
        confirm_approve=lambda items, down, account_id: True,
    )
    win.run_operation("approve")
    assert "EUR_JPY" in win.findChild(QLabel, "op-result").text()
    picks["scopes"] = []
    assert win.run_operation("approve") is None
    assert win.findChild(QLabel, "op-result").text() == ""


# {
#   "責務": {"検査": "期限切れの判定に読取前の時刻を使う"},
#   "処理": [
#     "読取の前の時刻は60秒以内、読取の後の時刻は60秒を過ぎた状態にする",
#     "結果の欄を描き直し、処理中のまま残ることを見る"
#   ],
#   "引数": {"tmp_path": "一時フォルダ"},
#   "戻り値": []
# }
def test_expiry_uses_the_time_taken_before_reading(tmp_path, monkeypatch):
    clock = {"t": NOW}
    original = StatusStore.requests

    def requests_then_time_passes(self):
        found = original(self)
        clock["t"] = NOW + 61_000  # 読取の最中に時刻が進んだ場合を模す
        return found

    win, _, status_path = window(tmp_path, pick_scopes=lambda s: ["EUR_JPY"])
    monkeypatch.setattr(StatusStore, "requests", requests_then_time_passes)
    win.now_ms = lambda: clock["t"]
    with StatusStore(status_path) as status:
        status.add_request("approve", {"scope": "EUR_JPY"}, NOW - 59_999)
    win._tracked = [(1, "EUR_JPY")]
    win._render_results()
    text = win.findChild(QLabel, "op-result").text()
    assert "処理中" in text and "期限切れ" not in text


# {
#   "責務": {"test_old_result_is_cleared_before_choosing": "押した時点で前の結果が消える検査"},
#   "処理": ["承認の結果を出し、次の承認の対象の選択が開く時点で欄が空なことを見る"],
#   "引数": {"tmp_path": "一時フォルダ"},
#   "戻り値": []
# }
def test_old_result_is_cleared_before_choosing(tmp_path):
    seen = {}
    picks = {"first": True}

    def pick(scopes):
        if picks["first"]:
            picks["first"] = False
            return ["EUR_JPY"]
        seen["panel"] = win.findChild(QLabel, "op-result").text()
        return []

    win, _, _ = window(
        tmp_path, pick_scopes=pick, confirm_approve=lambda items, down, account_id: True
    )
    win.run_operation("approve")
    assert "EUR_JPY" in win.findChild(QLabel, "op-result").text()
    assert win.run_operation("approve") is None
    assert seen["panel"] == ""


# {
#   "責務": {"検査": "途中の保存失敗で保存済みの依頼を出す"},
#   "処理": [
#     "3対象の承認で、2件目の保存だけを失敗させる",
#     "1件目の処理中が欄に出て、お知らせに作れなかった対象が出ることを見る"
#   ],
#   "引数": {"tmp_path": "一時フォルダ", "monkeypatch": "差し替えの道具"},
#   "戻り値": []
# }
def test_partial_save_failure_shows_accepted_and_missing(tmp_path, monkeypatch):
    import fx_trader.status.gui as gui_module

    real = gui_module.submit_operation
    calls = {"n": 0}

    def flaky(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("disk full")
        return real(*args, **kwargs)

    monkeypatch.setattr(gui_module, "submit_operation", flaky)
    win, _, status_path = window(
        tmp_path,
        pick_scopes=lambda s: ["EUR_JPY", "USD_JPY", "AUD_JPY"],
        confirm_approve=lambda items, down, account_id: True,
    )
    message = win.run_operation("approve")
    assert "保存に失敗" in message and "USD_JPY、AUD_JPY" in message
    panel = win.findChild(QLabel, "op-result").text()
    assert panel.startswith("EUR_JPY: 処理中")
    with StatusStore(status_path) as status:
        assert [r.params["scope"] for r in status.requests() if r.kind == "approve"] == ["EUR_JPY"]
