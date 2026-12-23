# {
#   "責務": {"status.gui": "状態の画面をPySide6の標準の部品で作る(設計書とADR-0004の方式)"},
#   "補足": [
#     "取引の処理とは別のプロセスです。閉じても取引と安全対策は動きます",
#     "表示の値は load_view、操作は submit_operation を使います",
#     "部品にはobjectNameとaccessibleNameを付けます。UI AutomationのAutomationIdとNameになります",
#     "キーボードだけで操作できます。ボタンは Tab で移り、Space か Enter で押せます",
#     "表示を作る関数(view_tables など)は、Qtに依存しないので、画面なしで試せます"
#   ]
# }
import time
from collections.abc import Callable
from pathlib import Path

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QCloseEvent
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QGroupBox,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from fx_trader.reports import jst_text
from fx_trader.status.fmt import age_text, clock, number, percent, signed_yen, yen
from fx_trader.status.operations import OPERATIONS, submit_operation, trader_alive
from fx_trader.status.snapshot import PositionView, StatusDataError
from fx_trader.status.store import StatusStore
from fx_trader.status.view import StatusView, judgement_lines, load_view
from fx_trader.storage import Store

_MODES = {"evaluation": "評価", "practice": "実践", "emergency": "緊急停止"}
_SIDES = {1: "買い", -1: "売り"}
_DIRECTIONS = {1: "上昇", -1: "下落", 0: "どちらとも言えない"}
# 売買の方針の内部の語を、利用者の言葉にする(設計書の accounts-and-execution の定義による)
_POLICIES = {"model": "予測モデル", "external": "外部の戦略"}
_LEVELS = {"warning": "警告", "critical": "重大"}
_REFRESH_MS = 1000

Table = tuple[list[str], list[list[str]]]


# {
#   "責務": {"_position_cells": "建玉1件の表のセルを作る"},
#   "処理": ["売買は文字、損切りと決済の予定は、なければ「なし」にする"],
#   "引数": {"position": "建玉"},
#   "戻り値": {"cells": "文字のリスト"}
# }
def _position_cells(position: PositionView) -> list[str]:
    stop = "なし" if position.stop_price is None else number(position.stop_price)
    planned = "なし" if position.planned_exit_ms is None else jst_text(position.planned_exit_ms)
    return [
        position.symbol,
        _SIDES.get(position.side, "-"),
        number(position.units),
        signed_yen(position.unrealized_pnl),
        stop,
        planned,
    ]


# {
#   "責務": {"_fit_columns": "表の各列を、見出しと中身の文字が切れない幅にする"},
#   "処理": ["列ごとに見出しと全行の文字の幅を測り、その幅に余白を足して設定する"],
#   "引数": {"table": "幅を合わせる表"},
#   "戻り値": []
# }
def _fit_columns(table: QTableWidget) -> None:
    metrics = table.fontMetrics()
    for column in range(table.columnCount()):
        texts = [table.horizontalHeaderItem(column).text()]
        texts += [table.item(row, column).text() for row in range(table.rowCount())]
        table.setColumnWidth(column, max(metrics.horizontalAdvance(t) for t in texts) + 24)


# {
#   "責務": {"_repo_root": "設定の置き場所(config/)のあるリポジトリの根を返す"},
#   "処理": [
#     "このファイルの場所から3つ上を見る。設定が無ければ作業フォルダを使う",
#     "作業フォルダが別の場所でも、窓が落ちないようにする"
#   ],
#   "引数": {},
#   "戻り値": {"root": "リポジトリの根"}
# }
def _repo_root() -> Path:
    candidate = Path(__file__).resolve().parents[3]
    if (candidate / "config" / "services.toml").exists():
        return candidate
    return Path.cwd()


# {
#   "責務": {"view_tables": "表示の値を、画面の表の内容にする"},
#   "処理": [
#     "口座の一覧、建玉、銘柄、異常、依頼の結果の5つの表を作る",
#     "古い価格は「古い」、受け取っていなければ「未受信」と文字で表す"
#   ],
#   "引数": {"view": "表示"},
#   "戻り値": {"tables": "表の名前から(見出し, 行)への辞書"}
# }
def view_tables(view: StatusView) -> dict[str, Table]:
    accounts = []
    for panel in view.panels:
        pnl = (
            f"{signed_yen(panel.day_pnl)}(確定 {signed_yen(panel.realized)}、"
            f"含み {signed_yen(panel.unrealized)})"
        )
        evaluation = "動作中" if panel.evaluation_running else "停止中(設定)"
        review = "、見直しが必要" if panel.needs_review else ""
        accounts.append(
            [
                panel.account_id,
                _POLICIES.get(panel.policy, panel.policy),
                _MODES.get(panel.mode, panel.mode),
                pnl,
                signed_yen(panel.total_pnl),
                "不明" if panel.available is None else yen(panel.available),
                f"{len(panel.positions)}件",
                f"{evaluation}{review}",
            ]
        )
    positions = []
    for account in view.accounts:
        if account.used:
            label = "仮想口座" if account.account == "virtual" else "実口座"
            positions += [[label, *_position_cells(p)] for p in account.positions]
    symbols = []
    for row in view.symbols:
        if row.price is None or row.price_ms is None:
            price, fresh = "-", "未受信"
        else:
            price = (
                f"{number(row.price)} {clock(row.price_ms)}({age_text(view.now_ms - row.price_ms)})"
            )
            fresh = "古い" if row.price_stale else "最新"
        made = row.prediction
        predicted = (
            "予測なし"
            if made is None
            else f"{_DIRECTIONS[made.direction]} 自信{percent(made.confidence)}"
            f"({made.horizon_min}分、{clock(made.ts_ms)})"
        )
        resume = (
            "-"
            if row.resume is None
            else f"{row.resume.days_done}/{row.resume.days_needed}取引日、"
            f"{row.resume.trades_done}/{row.resume.trades_needed}件"
        )
        symbols.append(
            [row.symbol, _MODES.get(row.mode, row.mode), price, fresh, predicted, resume]
        )
    alerts = [
        [clock(a.ts_ms), _LEVELS.get(a.level, a.level), a.symbol or "-", a.message]
        for a in view.alerts
    ]
    requests = []
    for request in view.requests:
        op = OPERATIONS.get(request.kind)
        label = op.label if op else request.kind
        scope = request.params.get("scope")
        requests.append(
            [
                clock(request.created_ms),
                label if not scope else f"{label}({scope})",
                request.status,
                request.result or "-",
            ]
        )
    return {
        "accounts": (
            ["口座", "方針", "モード", "当日の損益", "損益の合計", "使える証拠金", "建玉", "評価"],
            accounts,
        ),
        "positions": (
            ["口座", "銘柄", "売買", "数量", "含み損益", "損切りの価格", "決済の予定"],
            positions,
        ),
        "symbols": (
            ["銘柄", "モード", "現在の価格", "価格の状態", "直近の予測と自信", "再開の基準"],
            symbols,
        ),
        "alerts": (["時刻", "重さ", "銘柄", "内容"], alerts),
        "requests": (["依頼の時刻", "操作", "状態", "結果"], requests),
    }


# {
#   "責務": {"overall_lines": "全体と動作の文を作る"},
#   "処理": [
#     "停止中は、業者の画面での確認を促す文にする",
#     "価格が古い場合は「古い」と文字で表す"
#   ],
#   "引数": {"view": "表示"},
#   "戻り値": {"lines": "名前(objectName)から文への辞書"}
# }
def overall_lines(view: StatusView) -> dict[str, str]:
    since = "" if view.overall_since_ms is None else f"(変更: {jst_text(view.overall_since_ms)})"
    evaluation = {True: "動作中", False: "停止中(設定)", None: "-"}[view.evaluation_running]
    if view.trader_alive:
        trader = "動作中"
    else:
        last = "" if view.heartbeat_ms is None else f"(最後の応答: {clock(view.heartbeat_ms)})"
        trader = f"停止中: 取引の処理から応答がありません{last}。業者の画面で建玉を確認してください"
    if view.quote_ms is None:
        quote = "未受信"
    else:
        state = "古い" if view.quote_stale else "最新"
        quote = f"{clock(view.quote_ms)}({age_text(view.now_ms - view.quote_ms)}) {state}"
    return {
        "status-overall-mode": _MODES.get(view.overall_mode, view.overall_mode),
        "status-reason": f"{view.overall_reason}{since}",
        "status-review": "見直しが必要です" if view.needs_review else "見直しは不要です",
        "status-evaluation": evaluation,
        "status-trader": trader,
        "status-quote": quote,
    }


# {
#   "責務": {"StatusWindow": "状態の画面の窓。1秒ごとに表示を更新し、操作を受け付ける"},
#   "フィールド": {
#     "ledger_path": "記録のファイル", "status_path": "状態のファイル",
#     "now_ms": "現在の時刻を返す関数", "confirm": "確認の画面。テストで差し替える"
#   }
# }
class StatusWindow(QMainWindow):
    # {
    #   "責務": {"__init__": "部品を並べ、更新の時計を始める"},
    #   "処理": ["全体、口座、建玉、銘柄、動作、依頼の結果、操作の順に並べる", "最初の表示を作る"],
    #   "引数": {
    #     "ledger_path": "記録のファイル", "status_path": "状態のファイル",
    #     "now_ms": "現在の時刻を返す関数。なければ実時刻",
    #     "confirm": "(操作の名前, 説明, 判定の内容, 停止中か)を受けて実行するかを返す関数",
    #     "pick_scope": "承認の対象を選ぶ関数。候補を受けて選ばれた対象かNoneを返す",
    #     "interval_ms": "更新の間隔", "notify": "お知らせを出す関数。なければ画面内の表示だけ"
    #   },
    #   "戻り値": []
    # }
    def __init__(
        self,
        ledger_path: Path,
        status_path: Path,
        now_ms: Callable[[], int] | None = None,
        confirm: Callable[[str, str, list[tuple[str, str]], bool], bool] | None = None,
        pick_scope: Callable[[list[str]], str | None] | None = None,
        interval_ms: int = _REFRESH_MS,
    ) -> None:
        super().__init__()
        self.ledger_path = Path(ledger_path)
        self.status_path = Path(status_path)
        self.now_ms = now_ms or (lambda: time.time_ns() // 1_000_000)
        self._confirm = confirm or self._ask_confirm
        self._pick_scope = pick_scope or self._ask_scope
        self._scopes: list[str] = ["all"]
        self._lines: dict[str, QLabel] = {}
        self._tables: dict[str, QTableWidget] = {}
        self.setWindowTitle("状態の画面")
        self.setObjectName("status-window")
        self.setAccessibleName("状態の画面")
        self._build()
        self.refresh()
        self._timer = QTimer(self)
        self._timer.setInterval(interval_ms)
        self._timer.timeout.connect(self.refresh)
        self._timer.start()

    # {
    #   "責務": {"_build": "部品を作って並べる"},
    #   "処理": ["objectNameとaccessibleNameを付ける", "表は編集できず、行を選べるだけにする"],
    #   "引数": {},
    #   "戻り値": []
    # }
    def _build(self) -> None:
        root = QWidget()
        layout = QVBoxLayout(root)
        self._banner = QLabel("")
        self._banner.setObjectName("status-banner")
        self._banner.setAccessibleName("お知らせ")
        self._banner.setWordWrap(True)
        layout.addWidget(self._banner)

        overall = QGroupBox("全体と動作")
        form = QVBoxLayout(overall)
        titles = {
            "status-overall-mode": "モード",
            "status-reason": "停止の理由",
            "status-review": "見直し",
            "status-evaluation": "仮想口座の評価",
            "status-trader": "取引の処理",
            "status-quote": "価格を受け取った時刻",
        }
        for name, title in titles.items():
            row = QHBoxLayout()
            head = QLabel(f"{title}:")
            value = QLabel("-")
            value.setObjectName(name)
            value.setAccessibleName(title)
            value.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByKeyboard)
            value.setWordWrap(True)
            row.addWidget(head)
            row.addWidget(value, 1)
            form.addLayout(row)
            self._lines[name] = value
        layout.addWidget(overall)

        sections = [
            ("accounts", "仮想口座の一覧"),
            ("positions", "建玉"),
            ("symbols", "銘柄"),
            ("alerts", "異常の一覧"),
            ("requests", "依頼の結果"),
        ]
        for name, title in sections:
            box = QGroupBox(title)
            inner = QVBoxLayout(box)
            table = QTableWidget(0, 0)
            table.setObjectName(f"table-{name}")
            table.setAccessibleName(title)
            table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
            table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
            table.horizontalHeader().setStretchLastSection(True)
            table.verticalHeader().setVisible(False)
            inner.addWidget(table)
            layout.addWidget(box, 1)
            self._tables[name] = table

        from fx_trader.services.gui import ServicesPanel

        root_dir = _repo_root()
        self.services_panel = ServicesPanel(
            root_dir / "config" / "services.toml", root_dir, self.status_path.parent
        )
        layout.addWidget(self.services_panel, 1)
        self.services_panel.refresh()

        buttons = QHBoxLayout()
        for kind, op in OPERATIONS.items():
            button = QPushButton(op.label)
            button.setObjectName(f"op-{kind}")
            button.setAccessibleName(op.label)
            button.clicked.connect(lambda _checked=False, k=kind: self.run_operation(k))
            buttons.addWidget(button)
        layout.addLayout(buttons)
        self.setCentralWidget(root)

    # {
    #   "責務": {"refresh": "記録と状態を読んで、表示を差し替える"},
    #   "処理": [
    #     "読めない時は、最後の表示を残さず、読めないことだけを表示する",
    #     "読めた時は、全体の文と5つの表を更新する"
    #   ],
    #   "引数": {},
    #   "戻り値": []
    # }
    def refresh(self) -> None:
        try:
            view = load_view(self.ledger_path, self.status_path, self.now_ms())
        except StatusDataError as error:
            for label in self._lines.values():
                label.setText("-")
            for table in self._tables.values():
                table.setRowCount(0)
            self._lines["status-trader"].setText(f"読めません: {error}")
            return
        for name, text in overall_lines(view).items():
            self._lines[name].setText(text)
        self._scopes = ["all", *[row.symbol for row in view.symbols]]
        for name, (header, rows) in view_tables(view).items():
            table = self._tables[name]
            table.setColumnCount(len(header))
            table.setHorizontalHeaderLabels(header)
            table.setRowCount(len(rows))
            for r, row in enumerate(rows):
                for c, cell in enumerate(row):
                    table.setItem(r, c, QTableWidgetItem(cell))
            _fit_columns(table)

    # {
    #   "責務": {"run_operation": "操作1つを、必要なら確認してから実行する"},
    #   "処理": [
    #     "承認は、対象を選び、判定の内容を確認の画面に出す",
    #     "確認が必要な操作は、実行するを選ばれた時だけ依頼を作る",
    #     "結果の文をお知らせに出す"
    #   ],
    #   "引数": {"kind": "操作の名前"},
    #   "戻り値": {"message": "結果の文。取りやめたらNone"},
    #   "副作用": ["依頼とモード変更を書く"]
    # }
    def run_operation(self, kind: str) -> str | None:
        op = OPERATIONS[kind]
        scope = None
        lines: list[tuple[str, str]] = []
        try:
            with Store(self.ledger_path) as ledger, StatusStore(self.status_path) as status:
                alive = trader_alive(status, self.now_ms())
                if kind == "approve":
                    scope = self._pick_scope(self._scopes)
                    if scope is None:
                        return self._cancelled()
                    lines = judgement_lines(ledger, scope)
                if op.confirm and not self._confirm(kind, op.description, lines, not alive):
                    return self._cancelled()
                result = submit_operation(ledger, status, kind, self.now_ms(), scope=scope)
            message = result.message
        except Exception as error:  # 画面は落とさず、読めないことを表示する
            message = f"データベースを読めないため、依頼を作りませんでした({error})"
        self._banner.setText(message)
        self.refresh()
        return message

    # {
    #   "責務": {"_cancelled": "取りやめた時に、前の結果を消して取りやめたことを出す"},
    #   "処理": ["依頼は作っていないことを文で出す。前の『受け付けました』を残さない"],
    #   "引数": {},
    #   "戻り値": {"message": "取りやめたのでNone"}
    # }
    def _cancelled(self) -> None:
        self._banner.setText("取りやめました。依頼は作っていません。")
        return None

    # {
    #   "責務": {"_ask_confirm": "確認の画面を出す"},
    #   "処理": ["説明と判定の内容を出し、キャンセルを既定にする"],
    #   "引数": {
    #     "kind": "操作の名前", "description": "説明", "lines": "判定の内容", "down": "停止中か"
    #   },
    #   "戻り値": {"run": "実行するか"}
    # }
    def _ask_confirm(
        self, kind: str, description: str, lines: list[tuple[str, str]], down: bool
    ) -> bool:
        detail = "\n".join(f"{name}: {value}" for name, value in lines)
        warning = (
            "\n\n停止中: 取引の処理から応答がありません。実行しても依頼は作りません。"
            "業者の画面で建玉を確認してください。"
            if down
            else ""
        )
        box = QMessageBox(self)
        box.setObjectName("confirm-dialog")
        box.setWindowTitle(f"確認: {OPERATIONS[kind].label}")
        box.setText(f"{description}{warning}")
        if detail:
            box.setInformativeText(detail)
        run = box.addButton("実行する", QMessageBox.ButtonRole.AcceptRole)
        cancel = box.addButton("キャンセル", QMessageBox.ButtonRole.RejectRole)
        box.setDefaultButton(cancel)
        box.exec()
        return box.clickedButton() is run

    # {
    #   "責務": {"_ask_scope": "承認の対象を選ばせる"},
    #   "処理": ["全体か銘柄から選ぶ"],
    #   "引数": {"scopes": "候補"},
    #   "戻り値": {"scope": "選んだ対象。取りやめたらNone"}
    # }
    def _ask_scope(self, scopes: list[str]) -> str | None:
        item, ok = QInputDialog.getItem(self, "承認の対象", "対象:", scopes, 0, False)
        return item if ok else None

    # {
    #   "責務": {"closeEvent": "閉じる時に、取引の処理は続くことを表示する"},
    #   "処理": ["お知らせを出して閉じる"],
    #   "引数": {"event": "閉じるイベント"},
    #   "戻り値": []
    # }
    def closeEvent(self, event: QCloseEvent) -> None:
        self._timer.stop()
        if QApplication.platformName() != "offscreen":
            QMessageBox.information(self, "画面を閉じます", "取引の処理と安全対策は動き続けます。")
        super().closeEvent(event)


# {
#   "責務": {"run_gui": "状態の画面を開き、閉じるまで動かす"},
#   "処理": ["アプリを作り、窓を表示して、イベントの処理を回す"],
#   "引数": {"ledger_path": "記録のファイル", "status_path": "状態のファイル"},
#   "戻り値": {"code": "終了の符号"}
# }
def run_gui(ledger_path: Path, status_path: Path) -> int:
    app = QApplication.instance() or QApplication([])
    window = StatusWindow(ledger_path, status_path)
    window.resize(1100, 900)
    window.show()
    return app.exec()
