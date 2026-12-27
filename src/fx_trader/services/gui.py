"""常駐する処理の操作パネル(PySide6)。状態の画面に組み込み、シェルの `fx_trader services` と同じ操作を行う。

操作は services.runner の関数を呼ぶだけで、画面側に判断を持たない。
プロセスの一覧の取得に時間がかかるので、読み込みは別スレッドで行い、画面を止めない。
"""

from collections.abc import Callable
from pathlib import Path

import shiboken6
from PySide6.QtCore import QObject, QRunnable, Qt, QThreadPool, QTimer, Signal
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)

from fx_trader.services import runner
from fx_trader.services.registry import load_registry

HEADERS = ["状態", "名前", "内容", "最後の保存", "プロセス番号"]
ACTIONS = {"start": "起動", "stop": "停止", "restart": "再起動", "watch": "止まった物を直す"}
# 各ボタンの説明(マウスを重ねた時の文)。押すと何が起きるかを書く
# 状態を読んでいる間に出す説明(読み取りは10〜12秒かかるため、待つ時間の目安を書く)
LOADING_TEXT = "読み取り中です(10秒ほどかかります)"
ACTION_HELP = {
    "start": "選んだ常駐する処理を起動します。選んでいなければ、全部が対象です。",
    "stop": "選んだ常駐する処理を止めます。選んでいなければ、全部が対象です。",
    "restart": "選んだ常駐する処理を止めてから起動し直します。選んでいなければ、全部が対象です。",
    "watch": "止まった常駐する処理を起動し直します。全部が対象です。",
    "refresh": "一覧の状態を今の状態に読み直します。",
}


# {
#   "責務": {"_plain": "常駐する処理の例外を、利用者に出せる日本語の文にする。英語の例外の文は出さない"},
#   "処理": [
#     "ファイルのOSErrorは「ファイルを開けません」にする",
#     "設定の形式の例外(ValueError・KeyError・TypeError)は「設定の内容が正しくありません」にする",
#     "それ以外は「想定外の内容のため処理できませんでした」にする"
#   ],
#   "引数": {"error": "発生した例外、または作業の結果の例外"},
#   "戻り値": {"message": "利用者に出す日本語の文"}
# }
def _plain(error: object) -> str:
    if isinstance(error, OSError):
        return "ファイルを開けません"
    if isinstance(error, ValueError | KeyError | TypeError):
        return "設定の内容が正しくありません"
    return "想定外の内容のため処理できませんでした"


# {
#   "責務": {"target_text": "確認の画面に出す、操作の対象の文を作る"},
#   "処理": [
#     "選んだ行があれば、その名前を『、』でつないで返す",
#     "選んでいなければ(全部が対象)、『すべて（件数）』を返す"
#   ],
#   "引数": {"names": "選んだ名前のリスト(空なら全部)", "all_names": "登録されている全部の名前"},
#   "戻り値": {"text": "対象の文"}
# }
def target_text(names: list[str], all_names: list[str]) -> str:
    if names:
        return "、".join(names)
    return f"すべて（{len(all_names)}件）"


class _Done(QObject):
    done = Signal(object)


# {
#   "責務": {"_Job": "別スレッドで関数を実行し、結果をシグナルで返す。受け手が消えていれば結果を捨てる"},
#   "フィールド": {"fn": "実行する関数", "signals": "結果を返すシグナル"}
# }
class _Job(QRunnable):
    def __init__(self, fn: Callable[[], object], signals: _Done) -> None:
        super().__init__()
        self.fn = fn
        self.signals = signals

    def run(self) -> None:
        try:
            result = self.fn()
        except Exception as error:  # noqa: BLE001  画面に出すため、全ての失敗を文字列にする
            result = error
        try:
            self.signals.done.emit(result)
        except RuntimeError:
            # 画面を閉じた後に終わった処理は、受け手がないので結果を捨てる。ほかの失敗は出す
            if shiboken6.isValid(self.signals):
                raise


# {
#   "責務": {"ServicesPanel": "サービスの一覧と、起動・停止・再起動・見張りのボタンを持つ枠"},
#   "フィールド": {
#     "registry": "一覧のTOML", "root": "リポジトリの根", "data": "保存先",
#     "table": "状態の表", "message": "操作の結果の表示",
#     "_confirm": "停止・再起動の前の確認(テストで差し替える)"
#   }
# }
class ServicesPanel(QGroupBox):
    # {
    #   "責務": {"__init__": "一覧・表・ボタン・お知らせを作り、15秒ごとの更新を始める"},
    #   "処理": ["停止と再起動の前に、confirmで確認する(未指定なら確認の画面を出す)"],
    #   "引数": {
    #     "registry": "一覧のTOML", "root": "リポジトリの根", "data": "保存先",
    #     "interval_ms": "更新の間隔(ミリ秒)",
    #     "confirm": "(操作, 選んだ名前, 全部の名前)を受け、実行するかを返す関数"
    #   },
    #   "戻り値": []
    # }
    def __init__(
        self,
        registry: Path,
        root: Path,
        data: Path,
        interval_ms: int = 15000,
        confirm: Callable[[str, list[str], list[str]], bool] | None = None,
    ) -> None:
        super().__init__("常駐する処理(記録・仮想取引)")
        self.registry, self.root, self.data = registry, root, data
        self._confirm = confirm or self._ask_confirm
        self.setObjectName("services-panel")
        self.setAccessibleName("常駐する処理")
        self._pool = QThreadPool.globalInstance()
        self._signals = _Done()
        self._signals.done.connect(self._on_done)
        # 状態の読み取りの結果は、操作の結果と別の受け口で受ける(お知らせを上書きしないため)
        self._read_signals = _Done()
        self._read_signals.done.connect(self._on_read_done)
        layout = QVBoxLayout(self)
        self.loading = QLabel("")
        self.loading.setObjectName("services-loading")
        self.loading.setAccessibleName("読み取りの状態")
        self.loading.setWordWrap(True)
        self.loading.setVisible(False)
        layout.addWidget(self.loading)
        self.table = QTableWidget(0, len(HEADERS))
        self.table.setObjectName("table-services")
        self.table.setAccessibleName("常駐する処理の状態")
        self.table.setHorizontalHeaderLabels(HEADERS)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.verticalHeader().setVisible(False)
        layout.addWidget(self.table)
        buttons = QHBoxLayout()
        for kind, label in ACTIONS.items():
            button = QPushButton(label)
            button.setObjectName(f"service-{kind}")
            button.setAccessibleName(label)
            button.setToolTip(ACTION_HELP[kind])
            button.clicked.connect(lambda _checked=False, k=kind: self.run_action(k))
            buttons.addWidget(button)
        refresh = QPushButton("更新")
        refresh.setObjectName("service-refresh")
        refresh.setAccessibleName("更新")
        refresh.setToolTip(ACTION_HELP["refresh"])
        refresh.clicked.connect(self.refresh)
        buttons.addWidget(refresh)
        layout.addLayout(buttons)
        self.message = QLabel("")
        self.message.setObjectName("services-message")
        self.message.setAccessibleName("操作の結果")
        self.message.setWordWrap(True)
        layout.addWidget(self.message)
        self._timer = QTimer(self)
        self._timer.timeout.connect(self.refresh)
        self._timer.start(interval_ms)

    # {
    #   "責務": {"_say": "操作の結果の文を出し、UI Automationの名前にも文を含める"},
    #   "処理": ["文字を表示に出し、Nameを『操作の結果: 文』にする"],
    #   "引数": {"text": "お知らせの文"},
    #   "戻り値": []
    # }
    def _say(self, text: str) -> None:
        self.message.setText(text)
        self.message.setAccessibleName(f"操作の結果: {text}")

    # {
    #   "責務": {"refresh": "状態を別スレッドで読み、表を更新する"},
    #   "引数": {},
    #   "戻り値": []
    # }
    def refresh(self) -> None:
        try:
            services = load_registry(self.registry)
        except (OSError, ValueError, KeyError, TypeError) as error:
            self.loading.setVisible(False)
            self._say(f"常駐する処理の一覧を読めません。{_plain(error)}")
            return
        self.loading.setText(LOADING_TEXT)
        self.loading.setAccessibleName(f"読み取りの状態: {LOADING_TEXT}")
        self.loading.setVisible(True)
        self._pool.start(_Job(lambda: runner.snapshot(services, self.data)[0], self._read_signals))

    # {
    #   "責務": {"_on_read_done": "状態の読み取りの結果を、表か読み取りの失敗の説明に反映する"},
    #   "処理": [
    #     "失敗(例外)なら、読み取り中の説明を失敗の理由に変えて表示したままにする",
    #     "成功なら、読み取り中の説明を隠し、表を書く"
    #   ],
    #   "引数": {"result": "状態の一覧、または読み取りで起きた例外"},
    #   "戻り値": [],
    #   "副作用": ["説明の表示を変える", "表の行を書き換える"]
    # }
    def _on_read_done(self, result: object) -> None:
        if isinstance(result, Exception):
            text = f"読み取りに失敗しました。{_plain(result)}"
            self.loading.setText(text)
            self.loading.setAccessibleName(f"読み取りの状態: {text}")
            self.loading.setVisible(True)
            return
        self.loading.setVisible(False)
        self.fill(result)

    # {
    #   "責務": {"run_action": "選んだ行(無ければ全部)に操作を行う。見張りは全部が対象"},
    #   "処理": [
    #     "停止と再起動は、対象を出した確認で実行を選ばれた時だけ作業を始める",
    #     "取りやめなら何もせず、お知らせに取りやめを出す",
    #     "起動と見張りは確認なしで始める"
    #   ],
    #   "引数": {"kind": "start・stop・restart・watch"},
    #   "戻り値": [],
    #   "副作用": ["プロセスを起動・終了する(別スレッド)", "確認の画面を出す"]
    # }
    def run_action(self, kind: str) -> None:
        names = [] if kind == "watch" else self.selected_names()
        try:
            services = load_registry(self.registry)
        except (OSError, ValueError, KeyError, TypeError) as error:
            self._say(f"常駐する処理の一覧を読めません。{_plain(error)}")
            return
        if kind in ("stop", "restart") and not self._confirm(
            kind, names, [s.name for s in services]
        ):
            self._say(f"{ACTIONS[kind]}を取りやめました。何も止めていません。")
            return
        self._say(f"{ACTIONS[kind]}を実行中...")
        self._pool.start(
            _Job(lambda: runner.act(kind, names, services, self.root, self.data), self._signals)
        )

    # {
    #   "責務": {"_ask_confirm": "停止・再起動の確認の画面を出す。既定と Enter・Esc はキャンセル"},
    #   "処理": [
    #     "対象の文(選んだ名前、または『すべて（件数）』)と、操作の名前(停止・再起動)を出す",
    #     "既定ボタンとEscボタンをキャンセルにし、実行するを押した時だけTrueを返す",
    #     "画面を閉じた直後の二度押しを、操作ボタンに届かせない"
    #   ],
    #   "引数": {
    #     "kind": "stop か restart",
    #     "names": "選んだ名前のリスト(空なら全部)",
    #     "all_names": "登録されている全部の名前"
    #   },
    #   "戻り値": {"run": "実行するを押したらTrue、それ以外はFalse"}
    # }
    def _ask_confirm(self, kind: str, names: list[str], all_names: list[str]) -> bool:
        label = ACTIONS[kind]
        target = target_text(names, all_names)
        box = QMessageBox(self)
        box.setObjectName("confirm-dialog")
        box.setWindowTitle(f"確認: {label}")
        box.setText(f"{target}を{label}します。よろしいですか。")
        box.setInformativeText("既定はキャンセルです。Enter と Esc では実行しません。")
        run = box.addButton("実行する", QMessageBox.ButtonRole.AcceptRole)
        cancel = box.addButton("キャンセル", QMessageBox.ButtonRole.RejectRole)
        run.setObjectName("confirm-run")
        cancel.setObjectName("confirm-cancel")
        box.setDefaultButton(cancel)
        box.setEscapeButton(cancel)
        box.exec()
        answer = box.clickedButton() is run
        self._hold_buttons()
        return answer

    # {
    #   "責務": {"_hold_buttons": "確認の画面が閉じた直後の二度押しを、操作ボタンに届かせない"},
    #   "処理": ["操作ボタンを二度押しの間隔の間だけ無効にし、その後に有効へ戻す"],
    #   "引数": {},
    #   "戻り値": [],
    #   "副作用": ["操作ボタンを一時的に無効にする"]
    # }
    def _hold_buttons(self) -> None:
        held = [
            button
            for button in self.findChildren(QPushButton)
            if button.objectName().startswith("service-")
            and button.objectName() != "service-refresh"
        ]
        for button in held:
            button.setEnabled(False)
        QTimer.singleShot(
            QApplication.doubleClickInterval(),
            self,
            lambda: [button.setEnabled(True) for button in held],
        )

    # {
    #   "責務": {"selected_names": "表で選ばれている行のサービス名を返す"},
    #   "引数": {},
    #   "戻り値": ["サービス名のリスト(未選択なら空=全部)"]
    # }
    def selected_names(self) -> list[str]:
        rows = {index.row() for index in self.table.selectedIndexes()}
        return [self.table.item(r, 1).text() for r in sorted(rows)]

    # {
    #   "責務": {"_on_done": "別スレッドの作業の結果を、お知らせと表に反映する"},
    #   "処理": ["例外なら、利用者向けの日本語で操作の失敗を出す", "文の一覧なら、操作の結果を出して表を読み直す", "それ以外は表を書く"],
    #   "引数": {"result": "作業の結果(例外、文の一覧、状態の一覧のいずれか)"},
    #   "戻り値": []
    # }
    def _on_done(self, result: object) -> None:
        if isinstance(result, Exception):
            self._say(f"操作に失敗しました。{_plain(result)}")
        elif result and isinstance(result[0], str):
            self._say(" / ".join(result))
            self.refresh()
        else:
            self.fill(result)

    # {
    #   "責務": {"fill": "状態の一覧を表に書く"},
    #   "処理": ["行を書き、列の幅を中身の文字が切れない幅にする"],
    #   "引数": {"rows": "ServiceStatusのリスト"},
    #   "戻り値": []
    # }
    def fill(self, rows) -> None:
        self.table.setRowCount(len(rows))
        for r, row in enumerate(rows):
            age = "-" if row.age_s is None else f"{row.age_s}s"
            for c, text in enumerate(
                [row.state, row.name, row.title, age, ",".join(map(str, row.pids)) or "-"]
            ):
                item = QTableWidgetItem(text)
                if c == 0 and row.state != "稼働":
                    item.setForeground(Qt.GlobalColor.red)
                self.table.setItem(r, c, item)
        self.table.resizeColumnsToContents()
