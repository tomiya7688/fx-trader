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
    QAbstractScrollArea,
    QApplication,
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from fx_trader.ledger.records import SCOPE_ALL
from fx_trader.modes.status import overall_reasons, row_approval_text, waiting_reasons
from fx_trader.reports import jst_text
from fx_trader.status.credentials import CredentialStore, WindowsCredentialStore
from fx_trader.status.fmt import age_text, clock, number, percent, signed_yen, yen
from fx_trader.status.keys_gui import KeysDialog
from fx_trader.status.operations import (
    NOTICES,
    OPERATIONS,
    OperationResult,
    close_all_preview,
    submit_operation,
    trader_alive,
)
from fx_trader.status.reasons import reason_text, request_state_text
from fx_trader.status.snapshot import PositionView, StatusDataError
from fx_trader.status.store import CLAIMED, DONE, EXPIRED, FAILED, PENDING, Request, StatusStore
from fx_trader.status.view import (
    UNKNOWN_TEXT,
    StatusView,
    approval_states,
    display_account,
    effective_request,
    judgement_lines,
    load_view,
    panel_texts,
    plain_error,
)
from fx_trader.storage import Store

_MODES = {"evaluation": "評価", "practice": "実践", "emergency": "緊急停止"}
_SIDES = {1: "買い", -1: "売り"}
_DIRECTIONS = {1: "上昇", -1: "下落", 0: "どちらとも言えない"}
# 売買の方針の内部の語を、利用者の言葉にする(設計書の accounts-and-execution の定義による)
_POLICIES = {"model": "予測モデル", "external": "外部の戦略"}
_LEVELS = {"warning": "警告", "critical": "重大"}
_REFRESH_MS = 1000
# 操作ボタンを折り返す列の数
_BUTTON_COLUMNS = 5
# 依頼の結果と操作の説明の欄の、最小の高さ(ピクセル)。約3行
_NOTES_MIN_HEIGHT = 56
# 窓の既定の大きさと、タイトルバーの分として残す高さ(ピクセル)
_DEFAULT_SIZE = (1100, 900)
_TITLE_BAR = 40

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
#   "責務": {"_min_table_height": "表の表示域が既定で6行見える高さを返す"},
#   "処理": ["見出しの高さと、6行分の行の高さと、枠の幅を足す"],
#   "引数": {"table": "高さを決める表"},
#   "戻り値": {"height": "表の最小の高さ(ピクセル)"}
# }
def _min_table_height(table: QTableWidget) -> int:
    rows = 6
    header = table.horizontalHeader().sizeHint().height()
    return header + rows * table.verticalHeader().defaultSectionSize() + 2 * table.frameWidth() + 4


# {
#   "責務": {"scope_label": "承認の対象の名前を、画面に出す文字にする"},
#   "処理": ["全体(all)は「全体」、銘柄はそのまま出す"],
#   "引数": {"scope": "承認の対象"},
#   "戻り値": {"label": "画面の文字"}
# }
def scope_label(scope: str) -> str:
    return "全体" if scope == SCOPE_ALL else scope


# {
#   "責務": {"approve_detail_text": "一括承認の確認に出す、承認先の口座と判定の文を作る"},
#   "処理": [
#     "先頭に、承認先の口座を出す(依頼と同じ口座)",
#     "承認は取引してよいという許可で、取引するかは仮想口座の判定が決めることを書く",
#     "対象ごとに、判定の項目と値を全部並べる"
#   ],
#   "引数": {
#     "items": "(対象, 判定の項目と値の一覧)の一覧",
#     "account_id": "承認先の口座(確認を開いた時に固定した口座)"
#   },
#   "戻り値": {"text": "確認の画面の本文"}
# }
def approve_detail_text(items: list[tuple[str, list[tuple[str, str]]]], account_id: str) -> str:
    lines = [
        f"承認先の口座: {account_id}(仮想)",
        "承認は許可の記録です。承認だけでは取引しません。",
        "仮想口座の成績が基準を満たすと、自動で実践になります。実際の注文は業者へ未接続のため出ません。",
        "銘柄を先に、全体(all)は最後に依頼します。",
        "",
    ]
    for scope, pairs in items:
        lines.append(f"■ {scope_label(scope)}")
        lines += [f"  {name}: {value}" for name, value in pairs]
        lines.append("")
    return "\n".join(lines)


# {
#   "責務": {"approve_summary": "一括の依頼の結果を、受け付けた件数と作れなかった対象の文にする"},
#   "処理": ["受け付けた件数を出し、作れなかった対象は理由と一緒に並べる"],
#   "引数": {"results": "(対象, 操作の結果)の一覧", "label": "依頼の名前"},
#   "戻り値": {"text": "お知らせの文"}
# }
def approve_summary(results: list[tuple[str, OperationResult]], label: str = "承認") -> str:
    accepted = sum(1 for _, result in results if result.accepted)
    text = f"{label}の依頼を{accepted}件受け付けました。"
    failed = [f"{scope_label(s)}({r.message})" for s, r in results if not r.accepted]
    if failed:
        text += "作れなかった対象: " + " / ".join(failed)
    # 「依頼の結果」は上のタブにも同じ名前があるため、見える結果の欄は位置で指す
    return text + " 結果は画面の下の欄に出します。"


# {
#   "責務": {"result_lines": "押した依頼ごとの今の状態を、利用者の文の一覧にする"},
#   "処理": [
#     "依頼の番号ごとに、記録の状態を読む。60秒を過ぎた待機中の依頼は期限切れとして扱う",
#     "待機中と実行中は『処理中』、完了は『通りました』、失敗は『拒否されました』と文を付ける",
#     "記録に無い番号は『依頼の記録が見つかりません』とする"
#   ],
#   "引数": {
#     "tracked": "(依頼の番号, 画面に出す名前)の一覧",
#     "found": "依頼の番号から依頼への辞書", "now_ms": "現在の時刻"
#   },
#   "戻り値": {"lines": "名前ごとの1行の文の一覧"},
#   "副作用": [],
#   "補足": ["5件までの表示に頼らず、受け付けた全件を照合するために依頼の番号で引く"]
# }
def result_lines(
    tracked: list[tuple[int, str]], found: dict[int, Request], now_ms: int
) -> list[str]:
    lines: list[str] = []
    for request_id, name in tracked:
        request = found.get(request_id)
        if request is None:
            lines.append(f"{name}: 依頼の記録が見つかりません")
            continue
        request = effective_request(request, now_ms)
        if request.status == PENDING:
            state = "処理中(取引の処理が受け取るのを待っています)"
        elif request.status == CLAIMED:
            state = "処理中(取引の処理が実行しています)"
        elif request.status == DONE:
            state = f"通りました: {request.result}"
        elif request.status == FAILED:
            state = f"拒否されました: {request.result}"
        elif request.status == EXPIRED:
            state = "期限切れのため実行しませんでした"
        else:
            state = f"状態が分かりません({request.status})"
        lines.append(f"{name}: {state}")
    return lines


# {
#   "責務": {"EMPTY_NOTES": "行が無い表に出す、表ごとの空の説明の文"},
#   "処理": ["表の名前から空の説明の文を引けるようにする。読めない時も同じ表の名前を使う"],
#   "引数": {},
#   "戻り値": {"notes": "表の名前から空の説明の文への辞書"}
# }
EMPTY_NOTES: dict[str, str] = {
    "accounts": "仮想口座はまだありません",
    "positions": "建玉はありません",
    "symbols": "銘柄はありません",
    "alerts": "異常はありません",
    "requests": "まだ依頼はありません",
}


# {
#   "責務": {"view_tables": "表示の値を、画面の表の内容にする"},
#   "処理": [
#     "口座の一覧、建玉、銘柄、異常、依頼の結果の5つの表を作る",
#     "古い価格は「古い」、受け取っていなければ「未受信」と文字で表す"
#   ],
#   "引数": {"view": "表示"},
#   "戻り値": {"tables": "表の名前から(見出し, 行)への辞書"}
# }
# {
#   "責務": {"symbol_reasons": "銘柄の行で、取引しない理由の文を全部、一覧にする"},
#   "処理": [
#     "緊急停止なら、その理由だけを返す",
#     "それ以外は、取引の処理が待っている基準の文を全部返す"
#   ],
#   "引数": {"row": "銘柄の状態", "overall_mode": "全体のモード(行の理由が空の時に使う)"},
#   "戻り値": {"reasons": "理由の文の一覧(省かない)"}
# }
def symbol_reasons(row, overall_mode: str = "") -> list[str]:
    reasons = waiting_reasons(row.mode, () if row.resume is None else row.resume.unmet)
    # 行の理由が無い時(評価中の銘柄など)は、全体の評価中・緊急停止の理由を出す
    return reasons or overall_reasons(overall_mode)


# {
#   "責務": {"symbol_approval_short": "銘柄の表の承認欄に出す、短い文を作る"},
#   "処理": [
#     "承認の状態が未承認や取り消しなら、その文をそのまま使う",
#     "承認済みで取引の対象なら「承認済み・取引の対象」にする",
#     "承認済みで基準待ちなら、足りない基準の件数を付ける。0件なら付けない"
#   ],
#   "引数": {
#     "approval": "承認の状態", "trading": "実際のお金の取引の対象か",
#     "reasons": "取引しない理由の文の一覧"
#   },
#   "戻り値": {"text": "表の承認欄の短い文"}
# }
def symbol_approval_short(approval: str | None, trading: bool, reasons: list[str]) -> str:
    if approval != "valid":
        return row_approval_text(approval, trading)
    if trading:
        return "承認済み・取引の対象"
    if reasons:
        return f"承認済み・基準待ち({len(reasons)}件)"
    return "承認済み・基準待ち"


# {
#   "責務": {"symbol_approval_detail": "行を選んだ時に出す、承認の全文を作る"},
#   "処理": [
#     "承認済みで基準待ちなら、取引しないことと、足りない基準を省かず全部つなぐ",
#     "それ以外は、承認欄の全文(取引の対象の注文の理由を含む)を使う"
#   ],
#   "引数": {
#     "approval": "承認の状態", "trading": "実際のお金の取引の対象か",
#     "reasons": "取引しない理由の文の一覧(省かない)"
#   },
#   "戻り値": {"text": "承認の全文"}
# }
def symbol_approval_detail(approval: str | None, trading: bool, reasons: list[str]) -> str:
    if approval == "valid" and not trading:
        text = "承認済み・基準待ち(取引しない)"
        if reasons:
            text += "。足りない基準: " + "、".join(reasons)
        return text
    return row_approval_text(approval, trading)


# {
#   "責務": {"symbol_detail_hint": "どの行も選んでいない時に出す、全文の出し方の1行"},
#   "処理": ["行を選ぶと全文が出ることを、1行で書く"],
#   "引数": {},
#   "戻り値": {"text": "案内の文"}
# }
def symbol_detail_hint() -> str:
    return "行を選ぶと、その銘柄の承認の全文と足りない基準の全部を、ここに出します。"


def view_tables(view: StatusView) -> dict[str, Table]:
    accounts = []
    for panel in view.panels:
        pnl, positions_text, evaluation = panel_texts(panel)
        accounts.append(
            [
                # 仮想口座だと一目で分かるように、識別子に文字を付ける
                f"{panel.account_id}(仮想)",
                _POLICIES.get(panel.policy, panel.policy),
                _MODES.get(panel.mode, panel.mode),
                pnl,
                signed_yen(panel.total_pnl),
                "不明" if panel.available is None else yen(panel.available),
                positions_text,
                evaluation,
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
                f"{number(row.price)}"
                f"({clock(row.price_ms)}、{age_text(view.now_ms - row.price_ms)})"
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
            else f"取引日 {row.resume.days_done}/{row.resume.days_needed}、"
            f"件数 {row.resume.trades_done}/{row.resume.trades_needed}"
        )
        approval = symbol_approval_short(
            row.approval, row.mode == "practice", symbol_reasons(row, view.overall_mode)
        )
        mode = _MODES.get(row.mode, row.mode)
        symbols.append([row.symbol, mode, approval, price, fresh, predicted, resume])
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
                request_state_text(request.status),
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
            [
                "銘柄",
                "モード",
                "承認",
                "現在の価格",
                "価格の状態",
                "直近の予測と自信",
                "再開の基準(取引日、件数)",
            ],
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
    since = (
        ""
        if view.overall_since_ms is None
        else f"（変わった時刻: {jst_text(view.overall_since_ms)}）"
    )
    evaluation = {True: "動作中", False: "停止中(設定)", None: UNKNOWN_TEXT}[
        view.evaluation_running
    ]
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
        "status-reason": f"{reason_text(view.overall_reason)}{since}",
        "status-review": "見直しが必要です" if view.needs_review else "見直しは不要です",
        "status-evaluation": evaluation,
        "status-approval": row_approval_text(
            view.approvals.get(SCOPE_ALL),
            trading=view.overall_mode == "practice",
            reasons=overall_reasons(view.overall_mode),
        ),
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
    #     "pick_scopes": "承認の対象を複数選ぶ関数。候補を受けて選んだ対象の一覧かNoneを返す",
    #     "confirm_approve": "(対象と判定, 停止中か, 承認先の口座)を受けて実行するかを返す関数",
    #     "confirm_revoke": "(対象, 停止中か)を受け、即時決済の有無かNone(取りやめ)を返す関数",
    #     "credential_store": "APIキーの保存先を作る関数。既定はWindowsの資格情報マネージャー",
    #     "interval_ms": "更新の間隔"
    #   },
    #   "戻り値": []
    # }
    def __init__(
        self,
        ledger_path: Path,
        status_path: Path,
        now_ms: Callable[[], int] | None = None,
        confirm: Callable[[str, str, list[tuple[str, str]], bool], bool] | None = None,
        pick_scopes: Callable[[list[str]], list[str] | None] | None = None,
        confirm_approve: Callable[[list[tuple[str, list[tuple[str, str]]]], bool, str], bool]
        | None = None,
        confirm_revoke: Callable[[list[str], bool], bool | None] | None = None,
        credential_store: Callable[[], CredentialStore] | None = None,
        interval_ms: int = _REFRESH_MS,
    ) -> None:
        super().__init__()
        self.ledger_path = Path(ledger_path)
        self.status_path = Path(status_path)
        self.now_ms = now_ms or (lambda: time.time_ns() // 1_000_000)
        self._confirm = confirm or self._ask_confirm
        self._pick_scopes = pick_scopes or self._ask_scopes
        self._confirm_approve = confirm_approve or self._ask_approve
        self._confirm_revoke = confirm_revoke or self._ask_revoke
        self._credential_store = credential_store or WindowsCredentialStore
        self._scopes: list[str] = ["all"]
        self._lines: dict[str, QLabel] = {}
        self._line_titles: dict[str, str] = {}
        self._tables: dict[str, QTableWidget] = {}
        self._empty_notes: dict[str, QLabel] = {}
        # 銘柄ごとの承認の全文と、表で選んでいる銘柄。毎秒の更新で選びを保つ
        self._symbol_details: dict[str, str] = {}
        self._selected_symbol: str | None = None
        # 表を作り直している間は、選びの変化を無視する
        self._refreshing = False
        self._symbol_detail = QLabel(symbol_detail_hint())
        # 押した操作の依頼の番号と名前。結果の欄に、毎秒の更新で今の状態を出す
        self._tracked: list[tuple[int, str]] = []
        # 承認と取り消しの途中で受け付けた依頼を、操作が終わるまで集める
        self._pending_tracked: list[tuple[int, str]] = []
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
    #   "処理": ["objectNameとaccessibleNameを付ける",
    #     "表は編集できず、行を選べるだけにする",
    #     "依頼の結果と操作の説明は、ボタンの下の送れる欄に入れる"],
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
            "status-approval": "全体の承認",
            "status-trader": "取引の処理",
            "status-quote": "価格を受け取った時刻",
        }
        for name, title in titles.items():
            row = QHBoxLayout()
            head = QLabel(f"{title}:")
            value = QLabel("-")
            value.setObjectName(name)
            value.setAccessibleName(f"{title}: -")
            self._line_titles[name] = title
            value.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByKeyboard)
            value.setWordWrap(True)
            row.addWidget(head)
            row.addWidget(value, 1)
            form.addLayout(row)
            self._lines[name] = value
        layout.addWidget(overall)

        tabs = QTabWidget()
        tabs.setObjectName("status-tabs")
        tabs.setAccessibleName("表の切り替え")
        sections = [
            ("accounts", "仮想口座の一覧"),
            ("positions", "建玉"),
            ("symbols", "銘柄"),
            ("alerts", "異常の一覧"),
            ("requests", "依頼の結果"),
        ]
        for name, title in sections:
            table = QTableWidget(0, 0)
            table.setObjectName(f"table-{name}")
            table.setAccessibleName(title)
            table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
            table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
            table.horizontalHeader().setStretchLastSection(True)
            table.verticalHeader().setVisible(False)
            table.setMinimumHeight(_min_table_height(table))
            # 行が無い時は空の説明を出し、表は隠す。行が入ると説明を消して表を出す
            page = QWidget()
            page_layout = QVBoxLayout(page)
            note = QLabel(EMPTY_NOTES[name])
            note.setObjectName(f"empty-{name}")
            note.setAccessibleName(EMPTY_NOTES[name])
            note.setWordWrap(True)
            page_layout.addWidget(note)
            page_layout.addWidget(table, 1)
            if name == "symbols":
                # 銘柄の表は行を1つだけ選べ、選んだ行の承認の全文を表の下に出す
                table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
                table.itemSelectionChanged.connect(self._on_symbol_selected)
                self._symbol_detail.setObjectName("status-symbol-detail")
                self._symbol_detail.setAccessibleName(symbol_detail_hint())
                self._symbol_detail.setWordWrap(True)
                self._symbol_detail.setTextInteractionFlags(
                    Qt.TextInteractionFlag.TextSelectableByKeyboard
                )
                page_layout.addWidget(self._symbol_detail)
            tabs.addTab(page, title)
            self._tables[name] = table
            self._empty_notes[name] = note

        from fx_trader.services.gui import ServicesPanel

        root_dir = _repo_root()
        self.services_panel = ServicesPanel(
            root_dir / "config" / "services.toml", root_dir, self.status_path.parent
        )
        tabs.addTab(self.services_panel, "常駐する処理")
        self.services_panel.refresh()
        layout.addWidget(tabs, 1)

        # 操作ボタンの下に、各ボタンが何をするかを一文ずつ出す
        help_lines = [f"{op.label}: {op.description}" for op in OPERATIONS.values()]
        help_lines.append(
            "APIキーの登録: 業者ごとのAPIキーを保存、削除します。キーを入れても注文は出ません。"
        )
        # 800x600の窓でも切れないように、ボタンは5列で折り返す
        buttons = QGridLayout()
        for kind, op in OPERATIONS.items():
            button = QPushButton(op.label)
            button.setObjectName(f"op-{kind}")
            button.setAccessibleName(op.label)
            button.setToolTip(op.description)
            button.setAccessibleDescription(op.description)
            button.clicked.connect(lambda _checked=False, k=kind: self.run_operation(k))
            index = buttons.count()
            buttons.addWidget(button, index // _BUTTON_COLUMNS, index % _BUTTON_COLUMNS)
        keys = QPushButton("APIキーの登録")
        keys.setObjectName("open-keys")
        keys.setAccessibleName("APIキーの登録")
        keys.setToolTip("業者ごとのAPIキーを保存、削除します。キーを入れても注文は出ません。")
        keys.setAccessibleDescription(keys.toolTip())
        keys.clicked.connect(lambda _checked=False: self.open_keys())
        index = buttons.count()
        buttons.addWidget(keys, index // _BUTTON_COLUMNS, index % _BUTTON_COLUMNS)
        layout.addLayout(buttons)
        # 押した操作の結果は、ボタンの直下に出す(処理中、通った、拒否と理由)
        self._result = QLabel("")
        self._result.setObjectName("op-result")
        self._result.setAccessibleName("依頼の結果: ")
        self._result.setWordWrap(True)
        self._result.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByKeyboard)
        help_label = QLabel("\n".join(help_lines))
        help_label.setObjectName("op-help")
        help_label.setAccessibleName("操作の説明: " + "\n".join(help_lines))
        help_label.setWordWrap(True)
        # 依頼の結果と操作の説明は長くなるので、送れる欄に入れる(窓が画面からはみ出さないように)
        notes = QWidget()
        notes_layout = QVBoxLayout(notes)
        notes_layout.setContentsMargins(0, 0, 0, 0)
        notes_layout.addWidget(self._result)
        notes_layout.addWidget(help_label)
        notes_layout.addStretch(1)
        scroll = QScrollArea()
        scroll.setObjectName("op-scroll")
        scroll.setAccessibleName("依頼の結果と操作の説明")
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setSizeAdjustPolicy(QAbstractScrollArea.SizeAdjustPolicy.AdjustToContents)
        scroll.setMinimumHeight(_NOTES_MIN_HEIGHT)
        scroll.setWidget(notes)
        layout.addWidget(scroll)
        self.setCentralWidget(root)

    # {
    #   "責務": {"open_keys": "APIキーの登録の画面を開き、閉じるまで待つ"},
    #   "処理": ["保存先を作る関数を渡して、登録の画面を開く。保存先は画面が必要になった時に作る"],
    #   "引数": {},
    #   "戻り値": []
    # }
    def open_keys(self) -> None:
        KeysDialog(self._credential_store, self).exec()

    # {
    #   "責務": {"_set_line": "全体と動作の1行の文と、UIAの名前(見出し: 値)を同時に更新する"},
    #   "処理": ["文字を表示に出す", "Nameを見出しと今の値にする。値が読めるようにするため"],
    #   "引数": {"name": "部品の名前(objectName)", "text": "表示する文"},
    #   "戻り値": []
    # }
    def _set_line(self, name: str, text: str) -> None:
        label = self._lines[name]
        label.setText(text)
        label.setAccessibleName(f"{self._line_titles[name]}: {text}")

    # {
    #   "責務": {"refresh": "記録と状態を読んで、表示を差し替える"},
    #   "処理": [
    #     "読めない時は、最後の表示を残さず、読めないことだけを表示する",
    #     "読めた時は、全体の文と5つの表を更新する",
    #     "押した操作の依頼があれば、結果の欄を今の状態に更新する",
    #     "行が無い表は、表の上に空の説明を出す。読めない時は『読めないため表示できません』と出す"
    #   ],
    #   "引数": {},
    #   "戻り値": []
    # }
    def refresh(self) -> None:
        try:
            view = load_view(self.ledger_path, self.status_path, self.now_ms())
        except StatusDataError as error:
            # 空欄の「-」だけでは理由が分からないので、読めないことを各行に書く
            for name in self._lines:
                self._set_line(name, "読めないため表示できません")
            for name, table in self._tables.items():
                table.setRowCount(0)
                # 読めないのに「異常はありません」などと出すと誤解するので、読めないことを出す
                self._empty_notes[name].setText("読めないため表示できません")
                self._empty_notes[name].setAccessibleName("読めないため表示できません")
                self._empty_notes[name].setVisible(True)
            # 例外の文は、状態の例外なら日本語の文。それ以外は plain_error で日本語にする
            self._set_line("status-trader", plain_error(error))
            if self._tracked:
                self._set_result_text("依頼の結果は読めないため表示できません")
            self._symbol_detail.setText("読めないため表示できません")
            self._symbol_detail.setAccessibleName("読めないため表示できません")
            return
        self._render_results()
        for name, text in overall_lines(view).items():
            self._set_line(name, text)
        self._scopes = ["all", *[row.symbol for row in view.symbols]]
        self._symbol_details = {
            row.symbol: symbol_approval_detail(
                row.approval, row.mode == "practice", symbol_reasons(row, view.overall_mode)
            )
            for row in view.symbols
        }
        self._refreshing = True
        try:
            for name, (header, rows) in view_tables(view).items():
                table = self._tables[name]
                table.setColumnCount(len(header))
                table.setHorizontalHeaderLabels(header)
                table.setRowCount(len(rows))
                for r, row in enumerate(rows):
                    for c, cell in enumerate(row):
                        table.setItem(r, c, QTableWidgetItem(cell))
                _fit_columns(table)
                if name == "symbols":
                    self._restore_symbol_selection(rows)
                # 行が無い時だけ空の説明を出す(行が入ったら消す)
                note = self._empty_notes[name]
                note.setText(EMPTY_NOTES[name])
                note.setAccessibleName(EMPTY_NOTES[name])
                note.setVisible(not rows)
        finally:
            self._refreshing = False
        self._show_symbol_detail()

    # {
    #   "責務": {"_restore_symbol_selection": "作り直した銘柄の表で、選んでいた銘柄の行を選び直す"},
    #   "処理": [
    #     "選んでいた銘柄が表にあれば、その行を選ぶ",
    #     "無ければ選んでいた銘柄を忘れる(承認の全文の欄は案内に戻る)"
    #   ],
    #   "引数": {"rows": "銘柄の表の行(先頭の列が銘柄の名前)"},
    #   "戻り値": []
    # }
    def _restore_symbol_selection(self, rows: list[list[str]]) -> None:
        names = [row[0] for row in rows]
        if self._selected_symbol in names:
            self._tables["symbols"].selectRow(names.index(self._selected_symbol))
        else:
            self._selected_symbol = None

    # {
    #   "責務": {"_on_symbol_selected": "表で選んだ行が変わった時に、銘柄を覚えて全文を出す"},
    #   "処理": [
    #     "表を作り直している間は何もしない",
    #     "選んだ行の銘柄の名前を覚え、無ければ選びを外した扱いにする",
    #     "承認の全文の欄を更新する"
    #   ],
    #   "引数": {},
    #   "戻り値": []
    # }
    def _on_symbol_selected(self) -> None:
        if self._refreshing:
            return
        table = self._tables["symbols"]
        selected = table.selectionModel().selectedRows()
        self._selected_symbol = table.item(selected[0].row(), 0).text() if selected else None
        self._show_symbol_detail()

    # {
    #   "責務": {"_show_symbol_detail": "表の下の欄に、選んだ銘柄の承認の全文か案内の文を出す"},
    #   "処理": [
    #     "選んだ銘柄の全文があればそれを、無ければ全文の出し方の案内を出す",
    #     "UI Automationの名前も同じ文にする"
    #   ],
    #   "引数": {},
    #   "戻り値": []
    # }
    def _show_symbol_detail(self) -> None:
        text = self._symbol_details.get(self._selected_symbol or "", symbol_detail_hint())
        self._symbol_detail.setText(text)
        self._symbol_detail.setAccessibleName(text)

    # {
    #   "責務": {"run_operation": "操作1つを、必要なら確認してから実行する"},
    #   "処理": [
    #     "承認は、対象を選び、判定の内容を確認の画面に出す",
    #     "確認が必要な操作は、実行するを選ばれた時だけ依頼を作る",
    #     "結果の文をお知らせに出し、受け付けた依頼を結果の欄に出す"
    #   ],
    #   "引数": {"kind": "操作の名前"},
    #   "戻り値": {"message": "結果の文。取りやめたらNone"},
    #   "副作用": ["依頼とモード変更を書く"]
    # }
    def run_operation(self, kind: str) -> str | None:
        # 対象の選択や確認の前に、前の結果を消す(押した時点で古い結果を残さない)
        self._clear_results()
        op = OPERATIONS[kind]
        if kind == "approve":
            message = self._run_approve()
        elif kind in ("revoke_approval", "confirm_revoked"):
            message = self._run_revoke(kind)
        else:
            message = self._run_simple(kind)
        if op.confirm or kind in ("approve", "revoke_approval", "confirm_revoked"):
            self._hold_buttons()
        return message

    # {
    #   "責務": {"_hold_buttons": "確認の画面が閉じた直後の二度押しを、窓のボタンに届かせない"},
    #   "処理": [
    #     "確認の画面のボタンは操作ボタンに重なるので、二度押しの間隔の間だけ無効にする",
    #     "緊急停止は、いつでも押せるように無効にしない"
    #   ],
    #   "引数": {},
    #   "戻り値": [],
    #   "副作用": ["操作ボタンを一時的に無効にする"]
    # }
    def _hold_buttons(self) -> None:
        held = [
            button
            for button in self.findChildren(QPushButton)
            if button.objectName().startswith(("op-", "open-"))
            and button.objectName() != "op-emergency_stop"
        ]
        for button in held:
            button.setEnabled(False)
        QTimer.singleShot(
            QApplication.doubleClickInterval(),
            self,
            lambda: [button.setEnabled(True) for button in held],
        )

    # {
    #   "責務": {"_run_simple": "対象を選ばない操作を、必要なら確認してから依頼する"},
    #   "処理": [
    #     "確認が必要な操作は、実行するを選ばれた時だけ依頼を作る",
    #     "結果の文をお知らせに出し、受け付けた依頼を結果の欄に出す"
    #   ],
    #   "引数": {"kind": "操作の名前"},
    #   "戻り値": {"message": "結果の文。取りやめたらNone"},
    #   "副作用": ["依頼とモード変更を書く"]
    # }
    def _run_simple(self, kind: str) -> str | None:
        op = OPERATIONS[kind]
        try:
            with Store(self.ledger_path) as ledger, StatusStore(self.status_path) as status:
                alive = trader_alive(status, self.now_ms())
                lines: list[tuple[str, str]] = []
                if kind == "close_all":
                    preview = close_all_preview(status, self.now_ms())
                    if preview.state == "empty":
                        self._show_result(NOTICES["close_all_empty"])
                        self.refresh()
                        return NOTICES["close_all_empty"]
                    lines = list(preview.lines)
                if op.confirm and not self._confirm(kind, op.description, lines, not alive):
                    return self._cancelled()
                result = submit_operation(ledger, status, kind, self.now_ms())
            message = result.message
            tracked = [(result.request_id, op.label)] if result.request_id is not None else []
        except Exception as error:  # 画面は落とさず、読めないことを表示する
            message = f"依頼を作りませんでした。{plain_error(error)}"
            tracked = []
        self._show_result(message, tracked)
        self.refresh()
        return message

    # {
    #   "責務": {"_show_banner": "お知らせの文を出し、UI Automationの名前に文の中身を含める"},
    #   "処理": ["文字を表示に出す", "Nameを『お知らせ: 文』にする(見出しだけでは文が読めない)"],
    #   "引数": {"message": "お知らせの文"},
    #   "戻り値": []
    # }
    def _show_banner(self, message: str) -> None:
        self._banner.setText(message)
        self._banner.setAccessibleName(f"お知らせ: {message}")

    # {
    #   "責務": {"_clear_results": "押した操作の前に、結果の欄と対象を空にする"},
    #   "処理": ["今回の依頼の対象と前の対象を空にし、結果の欄を空にする"],
    #   "引数": {},
    #   "戻り値": [],
    #   "副作用": ["結果の欄の表示を空にする"]
    # }
    def _clear_results(self) -> None:
        self._tracked = []
        self._pending_tracked = []
        self._set_result_text("")

    # {
    #   "責務": {"_show_result": "お知らせを出し、押した操作の依頼を結果の欄の対象に入れ替える"},
    #   "処理": [
    #     "お知らせを出す",
    #     "前の結果の対象を捨て、今回の依頼の対象に入れ替える",
    #     "結果の欄を描き直す"
    #   ],
    #   "引数": {
    #     "message": "お知らせの文",
    #     "tracked": "(依頼の番号, 画面に出す名前)の一覧。依頼を作らなければ空"
    #   },
    #   "戻り値": [],
    #   "副作用": ["結果の欄の表示を変える"]
    # }
    def _show_result(self, message: str, tracked: list[tuple[int, str]] | None = None) -> None:
        self._show_banner(message)
        self._tracked = list(tracked or [])
        self._render_results()

    # {
    #   "責務": {"_render_results": "対象の依頼の今の状態を読み、結果の欄に出す"},
    #   "処理": [
    #     "対象が無ければ欄を空にする",
    #     "時刻は状態を読む前に1回取り、期限切れの判定にその時刻を使う",
    #     "依頼の記録を読んで、対象ごとの状態の文にする。読めなければ読めないことを出す"
    #   ],
    #   "引数": {},
    #   "戻り値": [],
    #   "副作用": ["結果の欄の文を変える"],
    #   "エラー": {"StatusDataError": "読めない時は例外にせず、読めないことを出す"}
    # }
    def _render_results(self) -> None:
        if not self._tracked:
            self._set_result_text("")
            return
        # 状態を読む前に時刻を固定し、読んでいる間に進んだ時刻で期限切れにしないようにする
        now = self.now_ms()
        try:
            with StatusStore(self.status_path) as status:
                found = {request.id: request for request in status.requests()}
            text = "\n".join(result_lines(self._tracked, found, now))
        except Exception as error:  # 画面は落とさず、読めないことを表示する
            text = f"依頼の結果を読めないため表示できません。{plain_error(error)}"
        self._set_result_text(text)

    # {
    #   "責務": {"_set_result_text": "結果の欄の文と、UIAの名前(依頼の結果: 文)を同時に更新する"},
    #   "処理": ["文字を表示に出す", "Nameに文の中身を含める。文が読めるようにするため"],
    #   "引数": {"text": "結果の欄の文。空なら何も出さない"},
    #   "戻り値": []
    # }
    def _set_result_text(self, text: str) -> None:
        self._result.setText(text)
        self._result.setAccessibleName(f"依頼の結果: {text}")

    # {
    #   "責務": {"_cancelled": "取りやめた時に、前の結果を消して取りやめたことを出す"},
    #   "処理": ["依頼は作っていないことを文で出す。前の『受け付けました』を残さない"],
    #   "引数": {},
    #   "戻り値": {"message": "取りやめたのでNone"}
    # }
    def _cancelled(self) -> None:
        self._show_result("取りやめました。依頼は作っていません。")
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
        run.setObjectName("confirm-run")
        cancel.setObjectName("confirm-cancel")
        box.setDefaultButton(cancel)
        box.exec()
        return box.clickedButton() is run

    # {
    #   "責務": {"_run_approve": "一括承認を、選ぶ、確認する、対象ごとに依頼する、の順に行う"},
    #   "処理": [
    #     "停止中なら、選ぶ画面も確認も出さず、依頼は1件も作らない",
    #     "対象を複数選び、判定の内容を全部確認の画面に出す。取りやめなら依頼を作らない",
    #     "銘柄を先に、全体を最後に、対象ごとに承認の依頼を1件ずつ作る。門はrunnerの検査のまま"
    #   ],
    #   "引数": {},
    #   "戻り値": {"message": "お知らせの文。取りやめたらNone"},
    #   "副作用": ["対象ごとに依頼を書く"]
    # }
    def _run_approve(self) -> str | None:
        try:
            with Store(self.ledger_path) as ledger, StatusStore(self.status_path) as status:
                if not trader_alive(status, self.now_ms()):
                    message: str | None = (
                        "取引の処理が停止中のため、依頼は1件も作りませんでした。"
                        "業者の画面で建玉を確認してください。"
                    )
                else:
                    message = self._approve_targets(ledger, status)
        except Exception as error:  # 画面は落とさず、読めないことを表示する
            message = f"依頼を作りませんでした。{plain_error(error)}"
        if message is None:
            return self._cancelled()
        self._show_result(message, self._pending_tracked)
        self.refresh()
        return message

    # {
    #   "責務": {"_approve_targets": "選んだ対象を確認してから、対象ごとに承認の依頼を作る"},
    #   "処理": [
    #     "画面の表示と同じ口座(display_account)を1つ決め、判定と依頼の両方にその口座を使う",
    #     "対象が無ければ取りやめる",
    #     "銘柄を先、全体を最後に並べ、判定の内容を対象ごとに集める",
    #     "確認で実行を選んだ時だけ、対象ごとに、その口座への submit_operation で依頼を作る",
    #     "途中で保存に失敗したら、保存済みの依頼を結果の欄に出し、作れなかった対象を知らせる"
    #   ],
    #   "引数": {"ledger": "記録の保存先", "status": "状態の保存先"},
    #   "戻り値": {"message": "お知らせの文。取りやめたらNone"},
    #   "副作用": ["承認の依頼を対象ごとに書く", "受け付けた依頼を結果の欄の対象に集める"]
    # }
    def _approve_targets(self, ledger: Store, status: StatusStore) -> str | None:
        # 画面の表示と同じ口座を使う(mainが無い時も、表示と判定と依頼の口座を一致させる)
        account_id = display_account(ledger, status)
        chosen = self._pick_scopes(self._scopes) or []
        if not chosen:
            return None
        ordered = [s for s in chosen if s != SCOPE_ALL] + [s for s in chosen if s == SCOPE_ALL]
        items = [(scope, judgement_lines(ledger, scope, account_id)) for scope in ordered]
        # 確認の文と依頼に同じ口座を渡し、確認の後で承認先が変わらないようにする
        if not self._confirm_approve(items, False, account_id):
            return None
        results: list[tuple[str, OperationResult]] = []
        for index, scope in enumerate(ordered):
            try:
                result = submit_operation(
                    ledger, status, "approve", self.now_ms(), scope=scope, account_id=account_id
                )
            except Exception as error:  # 受け付け済みの依頼は残るので、分けて知らせる
                missing = "、".join(scope_label(s) for s in ordered[index:])
                self._collect_tracked(results)
                return (
                    f"{approve_summary(results)} 保存に失敗しました。原因: {plain_error(error)}。"
                    f"依頼を作っていない対象: {missing}"
                )
            results.append((scope, result))
        self._collect_tracked(results)
        return approve_summary(results)

    # {
    #   "責務": {"_collect_tracked": "受け付けた依頼の番号と対象の名前を、結果の欄の対象に集める"},
    #   "処理": ["依頼の番号があるものだけを、対象の名前と一緒に今回の一覧へ足す"],
    #   "引数": {"results": "(対象, 操作の結果)の一覧"},
    #   "戻り値": [],
    #   "副作用": ["今回の依頼の一覧を書き足す"]
    # }
    def _collect_tracked(self, results: list[tuple[str, OperationResult]]) -> None:
        for scope, result in results:
            if result.request_id is not None:
                self._pending_tracked.append((result.request_id, scope_label(scope)))

    # {
    #   "責務": {"_run_revoke": "取り消しか取消失敗の確認を、選ぶ、確認する、依頼する順に行う"},
    #   "処理": [
    #     "停止中か、対象になるものが無ければ、依頼を作らず理由を出す",
    #     "取り消しは承認済みと取消失敗の対象、確認は取消失敗の対象だけを選ばせる",
    #     "選んだ対象ごとに依頼を1件ずつ作る。全体は他の銘柄より先にする"
    #   ],
    #   "引数": {"kind": "revoke_approvalかconfirm_revoked"},
    #   "戻り値": {"message": "お知らせの文。取りやめたらNone"},
    #   "副作用": ["対象ごとに依頼を書く"]
    # }
    def _run_revoke(self, kind: str) -> str | None:
        try:
            message = self._revoke_targets(kind)
        except Exception as error:  # 画面は落とさず、読めないことを表示する
            message = f"依頼を作りませんでした。{plain_error(error)}"
        if message is None:
            return self._cancelled()
        self._show_result(message, self._pending_tracked)
        self.refresh()
        return message

    # {
    #   "責務": {"_revoke_targets": "取り消しの対象を選んで確認し、依頼を作る"},
    #   "処理": [
    #     "停止中と対象なしは、依頼を作らず文を返す",
    #     "画面の表示と同じ口座の承認から対象を選び、確認して、その口座への依頼を対象ごとに作る",
    #     "途中で保存に失敗したら、受け付けた件数と、依頼を作っていない対象を返す"
    #   ],
    #   "引数": {"kind": "revoke_approvalかconfirm_revoked"},
    #   "戻り値": {"message": "お知らせの文。取りやめたらNone"},
    #   "副作用": ["対象ごとに依頼を書く", "受け付けた依頼を結果の欄の対象に集める"]
    # }
    def _revoke_targets(self, kind: str) -> str | None:
        op = OPERATIONS[kind]
        revoking = kind == "revoke_approval"
        with Store(self.ledger_path) as ledger, StatusStore(self.status_path) as status:
            if not trader_alive(status, self.now_ms()):
                return (
                    "取引の処理が停止中のため、依頼は1件も作りませんでした。"
                    "業者の画面で注文と建玉を確認してください。"
                )
            # 取消失敗の対象は、取り消しをもう一度依頼できる(決済を送り直すため)
            wanted = ("valid", "failed") if revoking else ("failed",)
            # 画面の表示と同じ口座の承認を対象にし、依頼もその口座へ向ける
            account_id = display_account(ledger, status)
            states = approval_states(ledger, account_id)
            found = [scope for scope, state in states.items() if state in wanted]
            candidates = sorted(found, key=lambda scope: (scope != SCOPE_ALL, scope))
            if not candidates:
                return f"{op.label}の対象はありません。"
            chosen = self._pick_scopes(candidates) or []
            if not chosen:
                return None
            close_now = False
            if revoking:
                answer = self._confirm_revoke(chosen, False)
                if answer is None:
                    return None
                close_now = answer
            else:
                lines = [("対象", "、".join(scope_label(s) for s in chosen))]
                if not self._confirm(kind, op.description, lines, False):
                    return None
            results: list[tuple[str, OperationResult]] = []
            for index, scope in enumerate(chosen):
                try:
                    result = submit_operation(
                        ledger,
                        status,
                        kind,
                        self.now_ms(),
                        scope=scope,
                        account_id=account_id,
                        close_now=close_now,
                    )
                except Exception as error:  # 受け付け済みの依頼は残るので、分けて知らせる
                    missing = "、".join(scope_label(s) for s in chosen[index:])
                    self._collect_tracked(results)
                    return (
                        f"{approve_summary(results, op.label)} "
                        f"保存に失敗しました。原因: {plain_error(error)}。"
                        f"依頼を作っていない対象: {missing}"
                    )
                results.append((scope, result))
        self._collect_tracked(results)
        return approve_summary(results, op.label)

    # {
    #   "責務": {"_ask_revoke": "承認の取り消しの確認を出す。即時決済は既定で選ばない"},
    #   "処理": [
    #     "対象と、起きることを出す。既定のボタンはキャンセル",
    #     "即時決済のチェックは初めは外しておく"
    #   ],
    #   "引数": {"scopes": "対象の一覧", "down": "停止中か(未使用)"},
    #   "戻り値": {"close_now": "取りやめはNone。実行は即時決済を選んだか"}
    # }
    def _ask_revoke(self, scopes: list[str], down: bool) -> bool | None:
        dialog = QDialog(self)
        dialog.setObjectName("confirm-revoke")
        dialog.setWindowTitle("確認: 承認の取り消し")
        dialog.setAccessibleName("承認の取り消しの確認")
        layout = QVBoxLayout(dialog)
        targets = "、".join(scope_label(scope) for scope in scopes)
        text = QLabel(
            f"対象: {targets}\n{OPERATIONS['revoke_approval'].description}\n"
            "建玉は、選ばなければ決済せず、損切り注文を残します。"
        )
        text.setObjectName("revoke-detail")
        text.setAccessibleName(text.text())
        text.setWordWrap(True)
        layout.addWidget(text)
        close_now = QCheckBox("建玉を即時に成行で決済する")
        close_now.setObjectName("revoke-close-now")
        close_now.setAccessibleName("建玉を即時に成行で決済する")
        layout.addWidget(close_now)
        box = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        box.button(QDialogButtonBox.StandardButton.Ok).setText("取り消す")
        cancel = box.button(QDialogButtonBox.StandardButton.Cancel)
        cancel.setText("キャンセル")
        ok_btn = box.button(QDialogButtonBox.StandardButton.Ok)
        ok_btn.setObjectName("revoke-run")
        cancel.setObjectName("revoke-cancel")
        ok_btn.setDefault(False)
        ok_btn.setAutoDefault(False)
        cancel.setDefault(True)
        box.accepted.connect(dialog.accept)
        box.rejected.connect(dialog.reject)
        layout.addWidget(box)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return None
        return close_now.isChecked()

    # {
    #   "責務": {"_ask_scopes": "対象を複数選ばせる。全部を選ぶボタンつき"},
    #   "処理": [
    #     "複数選択の一覧を出し、選ぶまで確認へ進めないようにする",
    #     "キーボードでも選べるよう、空白で選択を切り替えられる複数選択にする"
    #   ],
    #   "引数": {"scopes": "候補"},
    #   "戻り値": {"scopes": "選んだ対象の一覧(候補の順)。取りやめたらNone"}
    # }
    def _ask_scopes(self, scopes: list[str]) -> list[str] | None:
        dialog = QDialog(self)
        dialog.setObjectName("pick-scopes")
        dialog.setWindowTitle("対象を選ぶ")
        dialog.setAccessibleName("対象を選ぶ")
        dialog.resize(360, 420)
        layout = QVBoxLayout(dialog)
        layout.addWidget(QLabel("対象を選んでください(複数選べます)。"))
        listing = QListWidget()
        listing.setObjectName("approve-scopes")
        listing.setAccessibleName("対象の一覧")
        listing.setSelectionMode(QAbstractItemView.SelectionMode.MultiSelection)
        for scope in scopes:
            listing.addItem(QListWidgetItem(scope_label(scope)))
        layout.addWidget(listing, 1)
        select_all = QPushButton("すべて選ぶ")
        select_all.setObjectName("approve-select-all")
        select_all.setAccessibleName("すべて選ぶ")
        # Enterで「すべて選ぶ」が押されないよう、既定のボタンはキャンセルに固定する
        select_all.setAutoDefault(False)
        select_all.setToolTip("一覧の対象を全部選びます。")
        select_all.clicked.connect(listing.selectAll)
        layout.addWidget(select_all)
        box = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        ok = box.button(QDialogButtonBox.StandardButton.Ok)
        ok.setText("確認へ進む")
        ok.setObjectName("pick-next")
        box.button(QDialogButtonBox.StandardButton.Cancel).setObjectName("pick-cancel")
        ok.setEnabled(False)
        box.button(QDialogButtonBox.StandardButton.Cancel).setText("キャンセル")
        box.button(QDialogButtonBox.StandardButton.Ok).setDefault(False)
        box.button(QDialogButtonBox.StandardButton.Ok).setAutoDefault(False)
        box.button(QDialogButtonBox.StandardButton.Cancel).setDefault(True)
        listing.itemSelectionChanged.connect(lambda: ok.setEnabled(bool(listing.selectedItems())))
        box.accepted.connect(dialog.accept)
        box.rejected.connect(dialog.reject)
        layout.addWidget(box)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return None
        picked = [scopes[row] for row in range(listing.count()) if listing.item(row).isSelected()]
        return picked or None

    # {
    #   "責務": {"_ask_approve": "一括承認の確認を出す。全対象の判定を出し、既定はキャンセル"},
    #   "処理": [
    #     "本文に、対象ごとの判定の内容と、承認が許可にすぎない旨を出す",
    #     "実行するを選んだ時だけ真を返す。既定の選択はキャンセル"
    #   ],
    #   "引数": {
    #     "items": "(対象, 判定の内容)の一覧",
    #     "down": "停止中か(未使用)",
    #     "account_id": "承認先の口座。確認の文の先頭に出す"
    #   },
    #   "戻り値": {"run": "実行するか"}
    # }
    def _ask_approve(
        self, items: list[tuple[str, list[tuple[str, str]]]], down: bool, account_id: str
    ) -> bool:
        dialog = QDialog(self)
        dialog.setObjectName("confirm-approve")
        dialog.setWindowTitle("確認: 銘柄と全体の承認")
        dialog.setAccessibleName("一括承認の確認")
        dialog.resize(640, 480)
        layout = QVBoxLayout(dialog)
        layout.addWidget(
            QLabel(f"{len(items)}件の対象を承認します。下の判定の内容を確認してください。")
        )
        detail = QPlainTextEdit(approve_detail_text(items, account_id))
        detail.setObjectName("approve-detail")
        detail.setAccessibleName("承認の判定の内容")
        detail.setReadOnly(True)
        layout.addWidget(detail, 1)
        box = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        box.button(QDialogButtonBox.StandardButton.Ok).setText("実行する")
        cancel = box.button(QDialogButtonBox.StandardButton.Cancel)
        cancel.setText("キャンセル")
        ok_btn = box.button(QDialogButtonBox.StandardButton.Ok)
        ok_btn.setObjectName("approve-run")
        cancel.setObjectName("approve-cancel")
        ok_btn.setDefault(False)
        ok_btn.setAutoDefault(False)
        cancel.setDefault(True)
        box.accepted.connect(dialog.accept)
        box.rejected.connect(dialog.reject)
        layout.addWidget(box)
        return dialog.exec() == QDialog.DialogCode.Accepted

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
#   "責務": {"initial_size": "画面からはみ出さない、窓の最初の大きさを返す"},
#   "処理": ["既定の大きさと、画面の使える範囲(高さはタイトルバーを引く)の小さい方にする"],
#   "引数": {"width": "画面の使える幅", "height": "画面の使える高さ"},
#   "戻り値": {"size": "(幅, 高さ)"}
# }
def initial_size(width: int, height: int) -> tuple[int, int]:
    return min(_DEFAULT_SIZE[0], width), min(_DEFAULT_SIZE[1], height - _TITLE_BAR)


# {
#   "責務": {"run_gui": "状態の画面を開き、閉じるまで動かす"},
#   "処理": ["アプリを作り、画面の使える範囲に収まる大きさの窓を表示して、イベントの処理を回す"],
#   "引数": {"ledger_path": "記録のファイル", "status_path": "状態のファイル"},
#   "戻り値": {"code": "終了の符号"}
# }
def run_gui(ledger_path: Path, status_path: Path) -> int:
    app = QApplication.instance() or QApplication([])
    window = StatusWindow(ledger_path, status_path)
    available = app.primaryScreen().availableGeometry()
    window.resize(*initial_size(available.width(), available.height()))
    window.show()
    return app.exec()
