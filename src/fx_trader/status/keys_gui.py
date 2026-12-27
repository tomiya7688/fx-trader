# {
#   "責務": {"status.keys_gui": "APIキーの登録の画面。伏せ字の入力と保存、削除、有無の表示"},
#   "補足": [
#     "保存先は、開いた時に初めて作ります(窓を作っただけでは資格情報マネージャーに触れません)",
#     "入れた値は、保存の後に欄を空にします。画面、お知らせ、例外の文には出しません",
#     "キーを入れただけでは注文は出ません。業者への接続は、この画面の範囲外です"
#   ]
# }
from collections.abc import Callable

from PySide6.QtGui import QShowEvent
from PySide6.QtWidgets import (
    QDialog,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from fx_trader.status.credentials import (
    FIELDS,
    VENUE_LABELS,
    CredentialStore,
    CredentialStoreError,
    target_name,
    venue_state,
)

_FIELD_NAMES = "、".join(FIELDS.values())


# {
#   "責務": {"keys_state_text": "業者の項目の登録の有無を、文字の状態にする"},
#   "処理": ["全部登録なら登録済み、1つも無ければ未登録、一部だけなら両方を入れるように伝える"],
#   "引数": {"state": "項目の名前から登録の有無への辞書"},
#   "戻り値": {"text": "表示する文"}
# }
def keys_state_text(state: dict[str, bool]) -> str:
    if all(state.values()):
        return f"登録済み({_FIELD_NAMES})"
    if not any(state.values()):
        return "未登録"
    missing = "、".join(FIELDS[field] for field, ok in state.items() if not ok)
    return f"一部だけ登録されています(未登録: {missing})。足りない項目を入れてください"


# {
#   "責務": {"KeysDialog": "APIキーを入れて保存、削除、登録の有無を見るための画面"},
#   "フィールド": {
#     "_factory": "保存先を作る関数。開いた時に初めて呼ぶ", "_store": "作った保存先",
#     "_confirm_delete": "削除の確認を出す関数", "_edits": "(業者, 項目)から入力欄への辞書"
#   }
# }
class KeysDialog(QDialog):
    # {
    #   "責務": {"__init__": "画面の部品を並べる。保存先はまだ作らない"},
    #   "処理": ["業者ごとに、伏せ字の入力欄と状態の表示と削除のボタンを作る"],
    #   "引数": {
    #     "store_factory": "保存先を作る関数", "parent": "親の窓",
    #     "confirm_delete": "業者の名前を受けて削除するかを返す関数。なければ確認の画面を出す"
    #   },
    #   "戻り値": []
    # }
    def __init__(
        self,
        store_factory: Callable[[], CredentialStore],
        parent: QWidget | None = None,
        confirm_delete: Callable[[str], bool] | None = None,
    ) -> None:
        super().__init__(parent)
        self._factory = store_factory
        self._store: CredentialStore | None = None
        self._confirm_delete = confirm_delete or self._ask_delete
        self._edits: dict[tuple[str, str], QLineEdit] = {}
        self._states: dict[str, QLabel] = {}
        self.setObjectName("keys-dialog")
        self.setWindowTitle("APIキーの登録")
        self.setAccessibleName("APIキーの登録")
        self.resize(560, 520)
        self._build()

    # {
    #   "責務": {"_build": "画面の部品を作って並べる"},
    #   "処理": [
    #     "説明の文、業者ごとの枠、保存と閉じるのボタン、お知らせの順に並べる",
    #     "入力欄は伏せ字にし、objectNameとaccessibleNameを付ける",
    #     "どのボタンも既定にしない(キーの欄のEnterで削除が始まらないように)"
    #   ],
    #   "引数": {},
    #   "戻り値": []
    # }
    def _build(self) -> None:
        layout = QVBoxLayout(self)
        intro = QLabel(
            "APIキーは、Windowsの資格情報マネージャーに保存します。"
            "ファイル、ログ、記録には書きません。入れた値は画面に再表示しません。"
            "キーを入れただけでは、注文は出ません。"
        )
        intro.setWordWrap(True)
        layout.addWidget(intro)
        for venue, label in VENUE_LABELS.items():
            box = QGroupBox(label)
            form = QVBoxLayout(box)
            state = QLabel("確認中")
            state.setObjectName(f"keys-state-{venue}")
            state.setAccessibleName(f"{label}の登録の状態")
            state.setWordWrap(True)
            form.addWidget(state)
            self._states[venue] = state
            for field, field_label in FIELDS.items():
                row = QHBoxLayout()
                row.addWidget(QLabel(f"{field_label}:"))
                edit = QLineEdit()
                edit.setEchoMode(QLineEdit.EchoMode.Password)
                edit.setObjectName(f"key-{venue}-{field}")
                edit.setAccessibleName(f"{label} {field_label}")
                row.addWidget(edit, 1)
                form.addLayout(row)
                self._edits[(venue, field)] = edit
            delete = QPushButton(f"{label}のキーを削除")
            delete.setObjectName(f"key-delete-{venue}")
            delete.setAccessibleName(f"{label}のキーを削除")
            delete.setToolTip(
                f"{label}のAPIキーとシークレットを資格情報マネージャーから消します。確認の画面で止められます。"
            )
            # キーの欄のEnterで削除や保存が押されないよう、既定のボタンにしない
            delete.setAutoDefault(False)
            delete.clicked.connect(lambda _checked=False, v=venue: self.delete_venue(v))
            form.addWidget(delete)
            layout.addWidget(box)
        self._message = QLabel("")
        self._message.setObjectName("keys-message")
        self._message.setAccessibleName("お知らせ")
        self._message.setWordWrap(True)
        layout.addWidget(self._message)
        buttons = QHBoxLayout()
        save = QPushButton("入力したキーを保存")
        save.setObjectName("key-save")
        save.setAccessibleName("入力したキーを保存")
        save.setToolTip("入力した値を資格情報マネージャーに保存します。空の項目は保存しません。")
        save.setAutoDefault(False)
        save.clicked.connect(self.save_keys)
        close = QPushButton("閉じる")
        close.setObjectName("key-close")
        close.setAccessibleName("閉じる")
        close.setToolTip("この画面を閉じます。保存していない入力は消えます。")
        close.setAutoDefault(False)
        close.clicked.connect(self.accept)
        buttons.addWidget(save)
        buttons.addWidget(close)
        layout.addLayout(buttons)

    # {
    #   "責務": {"_get_store": "保存先を、初めて使う時に作る"},
    #   "処理": ["まだ無ければ保存先の関数を呼んで覚える"],
    #   "引数": {},
    #   "戻り値": {"store": "保存先"},
    #   "エラー": {"CredentialStoreError": "保存先を作れない"}
    # }
    def _get_store(self) -> CredentialStore:
        if self._store is None:
            self._store = self._factory()
        return self._store

    # {
    #   "責務": {"_show_message": "お知らせの文を出し、UI Automationの名前に文の中身を含める"},
    #   "処理": ["文字を表示に出す", "Nameを『お知らせ: 文』にする(見出しだけでは文が読めない)"],
    #   "引数": {"text": "お知らせの文"},
    #   "戻り値": []
    # }
    def _show_message(self, text: str) -> None:
        self._message.setText(text)
        self._message.setAccessibleName(f"お知らせ: {text}")

    # {
    #   "責務": {"refresh_state": "業者ごとの登録の有無を、表示に反映する"},
    #   "処理": ["保存先を確認する。確認できなければ、その理由を状態の欄に出す"],
    #   "引数": {},
    #   "戻り値": []
    # }
    def refresh_state(self) -> None:
        for venue, label_widget in self._states.items():
            try:
                text = keys_state_text(venue_state(self._get_store(), venue))
            except CredentialStoreError:
                # 例外の文は出さず、見える理由だけを書く(内部の表記を利用者に見せないため)
                text = "確認できません(資格情報マネージャーを読めませんでした)"
            label_widget.setText(text)
            label_widget.setAccessibleName(f"{VENUE_LABELS[venue]}の登録の状態: {text}")

    # {
    #   "責務": {"showEvent": "画面を開いた時に、登録の有無を見る"},
    #   "処理": ["元の表示を行い、登録の有無を更新する"],
    #   "引数": {"event": "表示のイベント"},
    #   "戻り値": []
    # }
    def showEvent(self, event: QShowEvent) -> None:
        super().showEvent(event)
        self.refresh_state()

    # {
    #   "責務": {"save_keys": "入力されたキーを保存し、欄を空にする"},
    #   "処理": [
    #     "入力のある項目だけを保存する。前後の空白を落とし、空白だけなら入っていないとみなす",
    #     "何も入っていなければ、そう伝える",
    #     "保存の成否にかかわらず、入力欄を空にする",
    #     "お知らせには項目の名前だけを出し、値は出さない",
    #     "一部だけ保存できた時は、保存できた項目も出す"
    #   ],
    #   "引数": {},
    #   "戻り値": [],
    #   "副作用": ["資格情報マネージャーに書く", "入力欄を空にする"],
    #   "エラー": {"CredentialStoreError": "保存できない(お知らせに理由を出す)"}
    # }
    def save_keys(self) -> None:
        # 貼り付けの前後の空白と改行を落とし、空白だけの入力は入っていないものとして扱う
        entered = [
            (venue, field, edit.text().strip())
            for (venue, field), edit in self._edits.items()
            if edit.text().strip()
        ]
        if not entered:
            # 空白だけの欄も伏せ字のまま残さないよう、早期に戻る前に欄を空にする
            for edit in self._edits.values():
                edit.clear()
            self._show_message("入力されたキーはありません。")
            return
        saved: list[str] = []
        try:
            store = self._get_store()
            for venue, field, value in entered:
                store.save(target_name(venue, field), value)
                saved.append(f"{VENUE_LABELS[venue]} {FIELDS[field]}")
            text = f"保存しました: {'、'.join(saved)}"
        except CredentialStoreError as error:
            # 一部だけ保存できた時は、保存できた項目も伝える(どこまで書けたかを分かるように)
            done = f"保存できた項目: {'、'.join(saved)}。" if saved else ""
            text = f"{done}保存できませんでした: {error}"
        finally:
            for edit in self._edits.values():
                edit.clear()
        self._show_message(text)
        self.refresh_state()

    # {
    #   "責務": {"delete_venue": "業者の保存したキーを、確認してから削除する"},
    #   "処理": [
    #     "確認で実行しない限り消さない",
    #     "両方の項目を消し、もともと無かったことも伝える"
    #   ],
    #   "引数": {"venue": "業者の名前"},
    #   "戻り値": [],
    #   "副作用": ["資格情報マネージャーから消す"],
    #   "エラー": {"CredentialStoreError": "削除できない(お知らせに理由を出す)"}
    # }
    def delete_venue(self, venue: str) -> None:
        label = VENUE_LABELS[venue]
        if not self._confirm_delete(label):
            self._show_message(f"{label}のキーは削除しませんでした。")
            return
        try:
            store = self._get_store()
            removed = [store.delete(target_name(venue, field)) for field in FIELDS]
            text = (
                f"{label}のキーを削除しました。"
                if any(removed)
                else f"{label}のキーは登録されていませんでした。"
            )
        except CredentialStoreError as error:
            text = f"削除できませんでした: {error}"
        self._show_message(text)
        self.refresh_state()

    # {
    #   "責務": {"_ask_delete": "削除の確認を出す。既定は取りやめ"},
    #   "処理": ["はい以外は削除しない。既定の選択はいいえ"],
    #   "引数": {"label": "業者の画面の名前"},
    #   "戻り値": {"yes": "削除するならTrue"}
    # }
    def _ask_delete(self, label: str) -> bool:
        answer = QMessageBox.question(
            self,
            "削除の確認",
            f"{label}のキーを資格情報マネージャーから削除します。よろしいですか。",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        return answer == QMessageBox.StandardButton.Yes
