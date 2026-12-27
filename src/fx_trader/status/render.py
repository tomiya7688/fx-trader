# {
#   "責務": {"status.render": "画面の表示を、単一のHTMLページと、差し替える部分のHTMLにする"},
#   "補足": [
#     "標準のHTMLの部品(表、見出し、ボタン、フォーム)だけを使い、キーボードだけで操作できます",
#     "状態は必ず文字で表します。色は補助です",
#     "値はすべてHTMLとしてエスケープします。外部の部品は読み込みません",
#     "APIキーと口座の番号は、表示する項目がありません",
#     "更新で差し替えるのは、id=liveの部分だけです。操作の部品は差し替えず、フォーカスを保ちます",
#     "仮想口座は「口座の一覧」の節に、識別子ごとのモード、損益、建玉を並べます"
#   ]
# }
from html import escape

from fx_trader.ledger.records import SCOPE_ALL
from fx_trader.modes.status import overall_reasons, row_approval_text, waiting_reasons
from fx_trader.reports import jst_text
from fx_trader.status.fmt import age_text, clock, number, percent, signed_yen, yen
from fx_trader.status.operations import NOTICES, OPERATIONS, operation
from fx_trader.status.reasons import reason_text, request_state_text
from fx_trader.status.snapshot import PositionView
from fx_trader.status.store import Request
from fx_trader.status.view import (
    UNKNOWN_TEXT,
    AccountPanel,
    AccountStatus,
    StatusView,
    SymbolStatus,
    panel_texts,
)

_MODES = {"evaluation": "評価", "practice": "実践", "emergency": "緊急停止"}
_ACCOUNTS = {"virtual": "仮想口座", "real": "実口座"}
_SIDES = {1: "買い", -1: "売り"}
_DIRECTIONS = {1: "上昇", -1: "下落", 0: "どちらとも言えない"}
_LEVELS = {"warning": "警告", "critical": "重大"}
_STYLE = """
:root { color-scheme: light dark; --ok: #0a6b2d; --bad: #b00020; --warn: #8a5a00; }
@media (prefers-color-scheme: dark) { :root { --ok: #6fdc8c; --bad: #ff8a80; --warn: #ffd166; } }
body { font-family: system-ui, sans-serif; margin: 1rem 1.5rem; line-height: 1.5; }
h1 { font-size: 1.4rem; } h2 { font-size: 1.15rem; margin-top: 1.5rem; } h3 { font-size: 1rem; }
table { border-collapse: collapse; margin-bottom: 1rem; }
caption { text-align: left; font-weight: bold; padding-bottom: 0.25rem; }
th, td { border: 1px solid #888; padding: 0.25rem 0.5rem; text-align: left; }
.scroll { overflow-x: auto; }
.badge {
  border: 2px solid currentColor; border-radius: 0.3rem; padding: 0 0.4rem; font-weight: bold;
}
.ok { color: var(--ok); } .bad { color: var(--bad); } .warn { color: var(--warn); }
.banner { border: 3px solid var(--bad); padding: 0.5rem 0.75rem; font-weight: bold; }
.ops { display: flex; flex-wrap: wrap; gap: 0.75rem; align-items: center; margin: 0.5rem 0; }
button { font: inherit; padding: 0.5rem 1rem; min-height: 2.75rem; cursor: pointer; }
button.danger { border: 3px solid var(--bad); font-weight: bold; }
a:focus-visible, button:focus-visible, select:focus-visible, input:focus-visible
  { outline: 3px solid #1a73e8; outline-offset: 2px; }
.skip { position: absolute; left: -999px; } .skip:focus { left: 0; background: Canvas; }
"""
# 1秒ごとに差し替える部分を取り直す。取り直せない時は、前の表示を残さず、通信できないことを表示する
_SCRIPT = """
const live = document.getElementById('live');
let last = live.innerHTML;
const wasUnreadable = last.includes('id="status-unreadable"');
async function tick() {
  let html;
  try {
    const response = await fetch('/fragment', {cache: 'no-store'});
    if (!response.ok) throw new Error(String(response.status));
    html = await response.text();
  } catch (error) {
    html = '<p id="status-link-error" class="banner" role="alert">画面のサーバーと通信できません。'
      + '表示を更新できません。取引の処理は続いています。</p>';
  }
  if (wasUnreadable && !html.includes('id="status-unreadable"')
      && !html.includes('id="status-link-error"')) { location.reload(); return; }
  if (html !== last) { live.innerHTML = html; last = html; }
}
setInterval(tick, 1000);
"""


# {
#   "責務": {"_e": "値をHTMLの文字列にエスケープする"},
#   "処理": ["文字列にしてエスケープする"],
#   "引数": {"value": "値"},
#   "戻り値": {"text": "エスケープした文字列"}
# }
def _e(value: object) -> str:
    return escape(str(value), quote=True)


# {
#   "責務": {"_badge": "状態を、色と枠と文字で表す部品にする"},
#   "処理": ["文字を枠で囲み、色の種類を付ける"],
#   "引数": {"text": "状態の文字", "tone": "ok、bad、warnのどれか"},
#   "戻り値": {"html": "部品のHTML"}
# }
def _badge(text: str, tone: str) -> str:
    return f'<span class="badge {tone}">{_e(text)}</span>'


# {
#   "責務": {"_section": "見出し付きの節のHTMLを作る"},
#   "処理": ["識別子と見出しを結び付けた節にする"],
#   "引数": {"ident": "節の識別子", "title": "見出し", "body": "中身のHTML"},
#   "戻り値": {"html": "節のHTML"}
# }
def _section(ident: str, title: str, body: str) -> str:
    return (
        f'<section id="{ident}" aria-labelledby="h-{ident}">'
        f'<h2 id="h-{ident}">{_e(title)}</h2>{body}</section>'
    )


# {
#   "責務": {"_id_attr": "行の識別子の属性を作る"},
#   "処理": ["識別子があればid属性、なければ空にする"],
#   "引数": {"ident": "識別子またはNone"},
#   "戻り値": {"text": "属性の文字列"}
# }
def _id_attr(ident: str | None) -> str:
    return "" if ident is None else f' id="{_e(ident)}"'


# {
#   "責務": {"_table": "表のHTMLを作る"},
#   "処理": ["見出しの行と、データの行を並べる。データの行は、行の識別子を付けられる"],
#   "引数": {
#     "caption": "表の題", "header": "列の見出し",
#     "rows": "(行の識別子またはNone, セルのHTMLの一覧)の一覧", "empty": "行がない時の文"
#   },
#   "戻り値": {"html": "表のHTML"}
# }
def _table(
    caption: str, header: list[str], rows: list[tuple[str | None, list[str]]], empty: str
) -> str:
    if not rows:
        return f"<p>{_e(caption)}: {_e(empty)}</p>"
    head = "".join(f'<th scope="col">{_e(name)}</th>' for name in header)
    body = "".join(
        f"<tr{_id_attr(ident)}>" + "".join(f"<td>{cell}</td>" for cell in cells) + "</tr>"
        for ident, cells in rows
    )
    return (
        f'<div class="scroll"><table><caption>{_e(caption)}</caption>'
        f"<thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>"
    )


# {
#   "責務": {"_overall": "全体のモード、停止の理由、見直し、評価の動作の部分を作る"},
#   "処理": ["モードは文字で表す", "見直しが必要かを文字で表す"],
#   "引数": {"view": "表示"},
#   "戻り値": {"html": "部分のHTML"}
# }
def _overall(view: StatusView) -> str:
    since = (
        ""
        if view.overall_since_ms is None
        else f"（変わった時刻: {jst_text(view.overall_since_ms)}）"
    )
    review = "見直しが必要です" if view.needs_review else "見直しは不要です"
    evaluation = {True: "動作中", False: "停止中(設定)", None: UNKNOWN_TEXT}[
        view.evaluation_running
    ]
    return (
        '<section id="overall" aria-labelledby="h-overall"><h2 id="h-overall">全体</h2><dl>'
        f'<dt>モード</dt><dd class="mode mode-{_e(view.overall_mode)}" id="status-overall-mode">'
        f"{_e(_MODES.get(view.overall_mode, view.overall_mode))}</dd>"
        "<dt>停止の理由</dt>"
        f'<dd id="status-reason">{_e(reason_text(view.overall_reason))}{_e(since)}</dd>'
        f'<dt>見直し</dt><dd id="status-review">{review}</dd>'
        f'<dt>仮想口座の評価</dt><dd id="status-evaluation">{evaluation}</dd>'
        f'<dt>全体の承認</dt><dd id="status-approval">{_e(_overall_approval(view))}</dd>'
        "</dl></section>"
    )


# {
#   "責務": {"_loss_text": "建玉の損失の見込みの文を作る"},
#   "処理": ["逆指値のない建玉があれば、不明な建玉があることを添える"],
#   "引数": {"account": "口座の表示"},
#   "戻り値": {"text": "文"}
# }
def _loss_text(account: AccountStatus) -> str:
    text = yen(account.loss_at_stop)
    return f"{text}(一部の建玉は逆指値がなく不明)" if account.loss_unknown else text


# {
#   "責務": {"_money": "仮想と実口座のお金の部分を、別々に作る"},
#   "処理": ["使っていない口座は、使っていないと表す", "当日の損益は確定と含みの内訳を添える"],
#   "引数": {"view": "表示"},
#   "戻り値": {"html": "部分のHTML"}
# }
def _money(view: StatusView) -> str:
    parts = ['<section id="money" aria-labelledby="h-money"><h2 id="h-money">お金</h2>']
    for account in view.accounts:
        name = _ACCOUNTS[account.account]
        if not account.used:
            parts.append(
                f'<h3>{name}</h3><p id="money-{account.account}">'
                f"{name}は使っていません(当日の確定損益: {signed_yen(account.realized)}、"
                f"{account.trade_count}件)</p>"
            )
            continue
        pnl = (
            f"{signed_yen(account.day_pnl)}(確定 {signed_yen(account.realized)}、"
            f"含み {signed_yen(account.unrealized)})"
        )
        available = "不明" if account.available is None else yen(account.available)
        parts.append(
            f'<h3>{name}</h3><dl id="money-{account.account}">'
            f"<dt>当日の損益</dt><dd>{_e(pnl)}</dd>"
            f"<dt>使える証拠金</dt><dd>{_e(available)}</dd>"
            f"<dt>建玉の損失の見込み</dt><dd>{_e(_loss_text(account))}</dd></dl>"
        )
    parts.append("</section>")
    return "".join(parts)


# {
#   "責務": {"_position_row": "建玉1件の表の行を作る"},
#   "処理": ["売買は文字、損切りと決済の予定は、なければ「なし」にする"],
#   "引数": {"position": "建玉", "prefix": "行の識別子の前に付ける文字"},
#   "戻り値": {"row": "(行の識別子, セルのHTML)"}
# }
def _position_row(position: PositionView, prefix: str = "position") -> tuple[str, list[str]]:
    stop = "なし" if position.stop_price is None else number(position.stop_price)
    planned = "なし" if position.planned_exit_ms is None else jst_text(position.planned_exit_ms)
    cells = [
        position.symbol,
        _SIDES.get(position.side, "-"),
        number(position.units),
        signed_yen(position.unrealized_pnl),
        stop,
        planned,
    ]
    return f"{prefix}-{position.position_id}", [_e(cell) for cell in cells]


# {
#   "責務": {"_positions": "建玉の部分を、口座ごとの表で作る"},
#   "処理": ["使っている口座だけ表にする"],
#   "引数": {"view": "表示"},
#   "戻り値": {"html": "部分のHTML"}
# }
def _positions(view: StatusView) -> str:
    header = ["銘柄", "売買", "数量", "含み損益", "損切りの価格", "決済の予定"]
    tables = [
        _table(
            f"{_ACCOUNTS[account.account]}の建玉",
            header,
            [_position_row(position) for position in account.positions],
            "建玉はありません",
        )
        for account in view.accounts
        if account.used
    ]
    body = "".join(tables) or "<p>建玉の情報がありません</p>"
    return _section("positions", "建玉", body)


# {
#   "責務": {"_accounts": "仮想口座の一覧の部分を作る"},
#   "処理": [
#     "口座ごとに、識別子、方針、モード、当日の損益、損益の合計、使える証拠金、建玉の件数を並べる",
#     "口座ごとに、建玉の表を作る(建玉のある口座だけ)"
#   ],
#   "引数": {"view": "表示"},
#   "戻り値": {"html": "部分のHTML"}
# }
def _accounts(view: StatusView) -> str:
    rows = [(f"account-{panel.account_id}", _panel_cells(panel)) for panel in view.panels]
    header = [
        "口座", "方針", "モード", "当日の損益", "損益の合計", "使える証拠金", "建玉", "評価",
    ]  # fmt: skip
    tables = [_table("仮想口座の一覧", header, rows, "口座がありません")]
    position_header = ["銘柄", "売買", "数量", "含み損益", "損切りの価格", "決済の予定"]
    for panel in view.panels:
        if panel.positions:
            tables.append(
                _table(
                    f"{panel.account_id}の建玉",
                    position_header,
                    [
                        _position_row(p, f"account-{panel.account_id}-position")
                        for p in panel.positions
                    ],
                    "建玉はありません",
                )
            )
    return _section("accounts", "口座の一覧", "".join(tables))


# {
#   "責務": {"_panel_cells": "仮想口座1つの一覧の行のセルを作る"},
#   "処理": ["損益は確定と含みの内訳を添える。状態は文字で表す"],
#   "引数": {"panel": "口座の表示"},
#   "戻り値": {"cells": "セルのHTMLの一覧"}
# }
def _panel_cells(panel: AccountPanel) -> list[str]:
    pnl, positions, evaluation = panel_texts(panel)
    available = "不明" if panel.available is None else yen(panel.available)
    cells = [
        panel.account_id,
        panel.policy,
        _MODES.get(panel.mode, panel.mode),
        pnl,
        signed_yen(panel.total_pnl),
        available,
        positions,
        evaluation,
    ]
    return [_e(cell) for cell in cells]


# {
#   "責務": {"_price_cell": "価格と、受信の時刻と、新しさの文字を作る"},
#   "処理": ["10秒以上古い価格は「古い」、受け取っていなければ「未受信」と表す"],
#   "引数": {"row": "銘柄の表示", "now_ms": "表示の時刻"},
#   "戻り値": {"cells": "(価格のHTML, 新しさのHTML)"}
# }
def _price_cells(row: SymbolStatus, now_ms: int) -> tuple[str, str]:
    if row.price is None or row.price_ms is None:
        return _e("-"), _badge("未受信", "warn")
    when = f"{clock(row.price_ms)}({age_text(now_ms - row.price_ms)})"
    state = _badge("古い", "bad") if row.price_stale else _badge("最新", "ok")
    return f"{_e(number(row.price))}<br>{_e(when)}", state


# {
#   "責務": {"_overall_approval": "全体の承認欄の文を、取引の対象かどうかを含めて作る"},
#   "処理": ["承認の状態と全体のモードから、承認欄の文と同じ関数で文を作る"],
#   "引数": {"view": "表示"},
#   "戻り値": {"text": "全体の承認欄の文"}
# }
def _overall_approval(view: StatusView) -> str:
    return row_approval_text(
        view.approvals.get(SCOPE_ALL),
        trading=view.overall_mode == "practice",
        reasons=overall_reasons(view.overall_mode),
    )


# {
#   "責務": {"_symbols": "銘柄の部分の表を作る"},
#   "処理": ["モード、価格、直近の予測と自信、再開の基準の達成状況を並べる"],
#   "引数": {"view": "表示"},
#   "戻り値": {"html": "部分のHTML"}
# }
def _symbols(view: StatusView) -> str:
    rows = []
    for row in view.symbols:
        price, fresh = _price_cells(row, view.now_ms)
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
        approval = row_approval_text(
            row.approval,
            trading=row.mode == "practice",
            reasons=waiting_reasons(row.mode, () if row.resume is None else row.resume.unmet),
        )
        rows.append(
            (
                f"symbol-{row.symbol}",
                [
                    _e(row.symbol),
                    _e(_MODES.get(row.mode, row.mode)),
                    _e(approval),
                    price,
                    fresh,
                    _e(predicted),
                    _e(resume),
                ],
            )
        )
    header = [
        "銘柄",
        "モード",
        "承認",
        "現在の価格",
        "価格の状態",
        "直近の予測と自信",
        "再開の基準(取引日、件数)",
    ]
    body = _table("銘柄の状態", header, rows, "銘柄がありません")
    return _section("symbols", "銘柄", body)


# {
#   "責務": {"_health": "取引の処理の動作、価格を受け取った時刻、異常の一覧の部分を作る"},
#   "処理": [
#     "応答がない場合は「停止中」と表し、業者の画面での確認を促す",
#     "価格を受け取った時刻が古ければ「古い」と表す"
#   ],
#   "引数": {"view": "表示"},
#   "戻り値": {"html": "部分のHTML"}
# }
def _health(view: StatusView) -> str:
    if view.trader_alive:
        trader = _badge("動作中", "ok")
    else:
        last = "" if view.heartbeat_ms is None else f"(最後の応答: {clock(view.heartbeat_ms)})"
        trader = f"{_badge('停止中', 'bad')} 取引の処理から応答がありません{_e(last)}"
    if view.quote_ms is None:
        quote = _badge("未受信", "warn")
    else:
        state = _badge("古い", "bad") if view.quote_stale else _badge("最新", "ok")
        quote = f"{_e(clock(view.quote_ms))}({_e(age_text(view.now_ms - view.quote_ms))}) {state}"
    alerts = "".join(
        f"<li>{_e(clock(alert.ts_ms))} {_e(_LEVELS.get(alert.level, alert.level))}: "
        f"{_e(alert.message)}</li>"
        for alert in view.alerts
    )
    alerts = f"<ul>{alerts}</ul>" if alerts else "<p>異常はありません</p>"
    return (
        '<section id="health" aria-labelledby="h-health"><h2 id="h-health">動作</h2><dl>'
        f'<dt>取引の処理</dt><dd id="status-trader">{trader}</dd>'
        f'<dt>価格を受け取った時刻</dt><dd id="status-quote">{quote}</dd></dl>'
        f'<h3>異常の一覧</h3><div id="status-alerts">{alerts}</div></section>'
    )


# {
#   "責務": {"_requests": "直近の依頼と結果の部分を作る"},
#   "処理": ["期限切れの依頼は、実行しないことを文字で表す"],
#   "引数": {"view": "表示"},
#   "戻り値": {"html": "部分のHTML"}
# }
def _requests(view: StatusView) -> str:
    rows = []
    for request in view.requests:
        label = request_label(request)
        scope = request.params.get("scope")
        rows.append(
            (
                f"request-{request.id}",
                [
                    _e(clock(request.created_ms)),
                    _e(label if not scope else f"{label}({scope})"),
                    _e(request_state_text(request.status)),
                    _e(request.result or "-"),
                ],
            )
        )
    body = _table(
        "依頼の結果", ["依頼の時刻", "操作", "状態", "結果"], rows, "まだ依頼はありません"
    )
    return _section("requests", "依頼の結果", body)


# {
#   "責務": {"render_fragment": "1秒ごとに差し替える、状態の部分のHTMLを作る"},
#   "処理": [
#     "取引の処理が止まっていれば、先頭に停止中の表示を置く",
#     "全体、お金、建玉、銘柄、動作、依頼の結果の順に並べる"
#   ],
#   "引数": {"view": "表示"},
#   "戻り値": {"html": "部分のHTML"}
# }
def render_fragment(view: StatusView) -> str:
    banner = ""
    if not view.trader_alive:
        banner = (
            '<p id="status-trader-down" class="banner" role="alert">停止中: '
            "取引の処理から応答がありません。以下の口座と建玉は古い情報です。"
            "業者の画面で建玉を確認してください。</p>"
        )
    return "".join(
        (
            banner,
            _overall(view),
            _accounts(view),
            _money(view),
            _positions(view),
            _symbols(view),
            _health(view),
            _requests(view),
        )
    )


# {
#   "責務": {"render_unreadable_fragment": "データベースを読めない時の、差し替える部分を作る"},
#   "処理": ["最後の表示を残さず、読めないことと理由だけを表す"],
#   "引数": {"reason": "理由"},
#   "戻り値": {"html": "部分のHTML"}
# }
def render_unreadable_fragment(reason: str) -> str:
    return (
        '<section id="status-unreadable" class="banner" role="alert">'
        f"<p>データベースを読めません。表示できる状態がありません。</p><p>{_e(reason)}</p>"
        "<p>取引の処理が動いているかは分かりません。業者の画面で建玉を確認してください。"
        "コマンド python -m fx_trader status stop でも緊急停止できます。</p></section>"
    )


# {
#   "責務": {"_shell": "ページの全体の枠を作る"},
#   "処理": ["見出し、閉じる時の注意、お知らせ、中身、更新の仕組みを並べる"],
#   "引数": {"notice": "お知らせの文。なければNone", "content": "中身のHTML"},
#   "戻り値": {"html": "ページのHTML"}
# }
def _shell(notice: str | None, live: str, operations: str) -> str:
    banner = "" if notice is None else f'<p id="notice" role="status">{_e(notice)}</p>'
    return (
        '<!doctype html>\n<html lang="ja"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        '<noscript><meta http-equiv="refresh" content="1"></noscript>'
        f"<title>状態の画面</title><style>{_STYLE}</style></head>\n<body>"
        '<a class="skip" href="#operations">操作へ移る</a>'
        "<header><h1>状態の画面</h1>"
        '<p id="close-note">この画面を閉じても取引の処理は続きます。</p></header>'
        f'{banner}<main><div id="live" aria-live="off">{live}</div>{operations}</main>'
        f"<script>{_SCRIPT}</script></body></html>\n"
    )


# {
#   "責務": {"_form": "ボタン1つのフォームを作る"},
#   "処理": [
#     "確認が必要な操作は、確認の画面へ移るフォーム(GET)にする",
#     "確認が不要な操作は、トークンを付けて直接送るフォーム(POST)にする"
#   ],
#   "引数": {
#     "kind": "操作の名前", "token": "操作の保護のトークン", "extra": "ボタンの前に置く部品"
#   },
#   "戻り値": {"html": "フォームのHTML"}
# }
def _form(kind: str, token: str, extra: str = "") -> str:
    op = operation(kind)
    ident = "op-" + kind.replace("_", "-")
    tone = ' class="danger"' if kind == "emergency_stop" else ""
    key = ' accesskey="e"' if kind == "emergency_stop" else ""
    button = f'<button type="submit" id="{ident}"{key}{tone}>{_e(op.label)}</button>'
    hidden = f'<input type="hidden" name="op" value="{kind}">'
    if op.confirm:
        return f'<form action="/confirm" method="get" class="ops">{hidden}{extra}{button}</form>'
    return (
        f'<form action="/do" method="post" class="ops">'
        f'<input type="hidden" name="token" value="{_e(token)}">{hidden}{extra}{button}</form>'
    )


# {
#   "責務": {"render_page": "状態の画面の全体のHTMLを作る"},
#   "処理": [
#     "状態の部分を、差し替える領域に置く",
#     "操作のフォームを、差し替えない領域に置く。承認の対象は選択の部品にする"
#   ],
#   "引数": {
#     "view": "表示", "token": "操作の保護のトークン", "notice_code": "お知らせの名前。なければNone"
#   },
#   "戻り値": {"html": "ページのHTML"}
# }
def render_page(view: StatusView, token: str, notice_code: str | None = None) -> str:
    options = '<option value="all">全体</option>' + "".join(
        f'<option value="{_e(row.symbol)}">{_e(row.symbol)}</option>' for row in view.symbols
    )
    scope = (
        '<label for="approve-scope">承認の対象</label>'
        f'<select id="approve-scope" name="scope">{options}</select>'
    )
    operations = (
        '<section id="operations" aria-labelledby="h-ops"><h2 id="h-ops">操作</h2>'
        + _form("emergency_stop", token)
        + _form("close_all", token)
        + _form("release_emergency", token)
        + _form("approve", token, scope)
        + _form("export_review", token)
        + _form("evaluation_stop", token)
        + _form("evaluation_start", token)
        + "</section>"
    )
    return _shell(NOTICES.get(notice_code or ""), render_fragment(view), operations)


# {
#   "責務": {"render_unreadable": "データベースを読めない時のページを作る"},
#   "処理": ["操作の部品を置かず、読めないことだけを表示する"],
#   "引数": {"reason": "理由", "notice_code": "お知らせの名前。なければNone"},
#   "戻り値": {"html": "ページのHTML"}
# }
def render_unreadable(reason: str, notice_code: str | None = None) -> str:
    return _shell(NOTICES.get(notice_code or ""), render_unreadable_fragment(reason), "")


# {
#   "責務": {"render_confirm": "確認の画面を作る"},
#   "処理": [
#     "操作の内容と対象、判定の内容を表示する",
#     "取引の処理が止まっていれば、依頼を作らないことを表示する",
#     "取り消しを先頭の選択にして、誤って実行しないようにする"
#   ],
#   "引数": {
#     "kind": "操作の名前", "scope": "承認の対象。他の操作は空", "token": "トークン",
#     "lines": "判定の内容。(項目, 値)の一覧", "trader_alive": "取引の処理が動いているか"
#   },
#   "戻り値": {"html": "ページのHTML"}
# }
def render_confirm(
    kind: str, scope: str, token: str, lines: list[tuple[str, str]], *, trader_alive: bool
) -> str:
    op = operation(kind)
    target = ""
    if scope:
        target = f'<p id="confirm-scope">対象: {_e("全体" if scope == "all" else scope)}</p>'
    detail = "".join(f"<dt>{_e(name)}</dt><dd>{_e(value)}</dd>" for name, value in lines)
    detail = f'<h2>判定の内容</h2><dl id="confirm-detail">{detail}</dl>' if detail else ""
    down = (
        ""
        if trader_alive
        else '<p id="confirm-down" class="banner" role="alert">停止中: 取引の処理から応答が'
        "ありません。実行しても依頼は作りません。業者の画面で建玉を確認してください。</p>"
    )
    scope_field = f'<input type="hidden" name="scope" value="{_e(scope)}">' if scope else ""
    return (
        '<!doctype html>\n<html lang="ja"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        f"<title>確認: {_e(op.label)}</title><style>{_STYLE}</style></head>\n<body>"
        f"<main><h1>確認: {_e(op.label)}</h1><p>{_e(op.description)}</p>{target}{detail}{down}"
        '<form action="/do" method="post" class="ops">'
        f'<input type="hidden" name="token" value="{_e(token)}">'
        f'<input type="hidden" name="op" value="{_e(kind)}">{scope_field}'
        '<input type="hidden" name="confirmed" value="1">'
        '<a id="confirm-cancel" href="/" autofocus>キャンセル</a>'
        '<button type="submit" id="confirm-run">実行する</button></form></main></body></html>\n'
    )


# {
#   "責務": {"request_label": "依頼の操作の名前を、画面に出す名前にする"},
#   "処理": ["操作の表から探す。なければ名前をそのまま返す"],
#   "引数": {"request": "依頼"},
#   "戻り値": {"label": "名前"}
# }
def request_label(request: Request) -> str:
    return OPERATIONS[request.kind].label if request.kind in OPERATIONS else request.kind
