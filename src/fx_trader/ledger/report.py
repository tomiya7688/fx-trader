# {
#   "責務": {"ledger.report": "記録した予測と取引から、正解率と損益のHTMLとCSVのレポートを作る"},
#   "補足": [
#     "表の値はすべてHTMLとしてエスケープします。外部の部品は読み込みません",
#     "仮想口座と実口座は別の節に分け、合算しません",
#     "口座の識別子を指定すると、その口座の予測と取引だけで作ります。指定しなければ全口座です",
#     "年間の損益は、FXと暗号資産を分けます。税の区分が異なるためです",
#     "割合は、件数が0なら表示せず、件数0と示します"
#   ]
# }
from collections.abc import Callable, Sequence
from datetime import datetime
from html import escape
from pathlib import Path
from typing import Any

from fx_trader.ledger.analytics import (
    Pair,
    abstain_share,
    account_ids,
    by_account,
    direction_metrics,
    group_metrics,
    join_outcomes,
    period_pnl,
    pnl_by_symbol_day,
    trade_day_pnls,
    trade_metrics,
    traded_day_summary,
)
from fx_trader.ledger.journal import load
from fx_trader.ledger.records import Decision, Outcome, Prediction, Trade
from fx_trader.reports import JST, jst_text, write_csv
from fx_trader.storage import Store

_ZERO = "件数0"
_NONE = "-"
_ACCOUNTS = {"virtual": "仮想", "real": "実際"}
_ASSETS = {"fx": "FX", "crypto": "暗号資産"}
_NOTES = (
    "仮想口座と実際の口座の損益は区別し、合算しません。",
    "取引日は、日本時間の7時から翌日の7時までです。",
    "方向の正解率は、方向を出して実際に値が動いた予測だけで数えます。"
    "大きさがスプレッド以下の値動きは「変化なし」として別に数えます。",
    "取引しなかった予測も含めています。",
    "年間の損益は、FXと暗号資産を分けています。税の区分が異なるためです。",
    "国内の店頭FXには特定口座の源泉徴収がありません。利益は利用者が申告します。",
    "正式な金額は、業者の年間の損益報告書で確認します。このレポートの集計は照合用です。",
)
# 分類の名前と、表とCSVの区分の表示
_GROUPS = (
    ("symbol", "銘柄"),
    ("day", "日"),
    ("hour", "時間帯(日本時間の時)"),
    ("band", "自信の帯"),
)
_DIRECTION_HEADER = (
    "予測を判定した件数",
    "方向を判定した件数",
    "方向の正解率",
    "変化なし",
    "どちらとも言えない",
    "値幅の平均誤差(価格)",
    "値幅の平均誤差(%)",
    "範囲に入った割合",
    "達成率(中央値)",
    "ブライアスコア",
)
_STYLE = """
:root { color-scheme: light dark; }
body { font-family: system-ui, sans-serif; margin: 1.5rem; line-height: 1.5; }
.table { overflow-x: auto; margin-bottom: 1.5rem; }
table { border-collapse: collapse; }
caption { text-align: left; font-weight: bold; padding-bottom: 0.25rem; }
th, td { border: 1px solid #888; padding: 0.25rem 0.5rem; text-align: left; white-space: nowrap; }
"""


# {
#   "責務": {"write_ledger_report": "記録のレポートを、日本時間の日付の名前でHTMLとCSVに出力する"},
#   "処理": [
#     "HTMLを作って書く", "取引、正解率、損益のCSVを書く",
#     "口座の識別子を指定した時は、ファイル名に識別子を入れる(全口座のレポートと混ざらない)"
#   ],
#   "引数": {
#     "store": "保存先", "directory": "出力先のフォルダ", "now_ms": "現在の時刻",
#     "account_id": "口座の識別子。Noneは全口座"
#   },
#   "戻り値": {"path": "HTMLのファイル"},
#   "副作用": {"ファイル": "同じ日のレポートは上書きする"}
# }
def write_ledger_report(
    store: Store, directory: Path, now_ms: int, account_id: str | None = None
) -> Path:
    stamp = datetime.fromtimestamp(now_ms // 1000, JST).strftime("%Y%m%d")
    folder = Path(directory)
    folder.mkdir(parents=True, exist_ok=True)
    tag = "" if account_id is None else f"{account_id}-"
    path = folder / f"ledger-{tag}{stamp}.html"
    path.write_text(render_ledger_report(store, now_ms, account_id), encoding="utf-8")
    pairs, _ = _pairs(store, account_id)
    trades = by_account(load(store, Trade), account_id)
    write_csv(folder / f"ledger-trades-{tag}{stamp}.csv", *_trade_csv(trades))
    write_csv(folder / f"ledger-accuracy-{tag}{stamp}.csv", *_accuracy_csv(pairs))
    write_csv(folder / f"ledger-pnl-{tag}{stamp}.csv", *_pnl_csv(trades))
    return path


# {
#   "責務": {"pnl_summary_text": "口座ごとの円の損益、日数、最悪の日、最大の落ち込みを文字にする"},
#   "処理": [
#     "取引が無ければ、無いと表す",
#     "仮想と実際を分け、口座の識別子ごとに指標を求める",
#     "指標は trade_metrics と traded_day_summary の値をそのまま使い、新しい計算はしない"
#   ],
#   "引数": {"store": "記録の保存先(読むだけ)"},
#   "戻り値": {"text": "口座ごとの行を改行でつないだ文字"},
#   "補足": ["損益は費用を引いた後の円。仮想と実際は合算しない"]
# }
def pnl_summary_text(store: Store) -> str:
    trades = load(store, Trade)
    if not trades:
        return "取引の記録がありません"
    lines: list[str] = []
    for account in ("virtual", "real"):
        shown = [t for t in trades if t.account == account]
        for ident in account_ids(shown):
            group = by_account(shown, ident)
            metrics = trade_metrics(group)
            days = traded_day_summary(trade_day_pnls(group))
            lines += [
                f"{_ACCOUNTS[account]}口座 {ident}",
                f"  取引日数: {metrics['days']}日",
                f"  損益の合計(費用を引いた後): {_signed_yen(metrics['total'])}",
                f"  最悪の日: {_signed_yen(days['worst_day'])}",
                f"  最大の落ち込み: {metrics['max_drawdown']:,.0f}円",
            ]
    return "\n".join(lines)


# {
#   "責務": {"_signed_yen": "円の額を、符号つきの桁区切りの文字にする"},
#   "処理": ["整数の円に丸め、正の数には+を付ける"],
#   "引数": {"value": "円の額"},
#   "戻り値": {"text": "例: +1,000円、-300円"}
# }
def _signed_yen(value: float) -> str:
    return f"{value:+,.0f}円"


# {
#   "責務": {"render_ledger_report": "記録から、レポートのHTMLを作る"},
#   "処理": [
#     "注意と、予測の判定の件数を作る",
#     "予測の指標を、銘柄、日、時間帯、自信の帯ごとに作る",
#     "口座ごとに、損益の指標と、銘柄と日、月、年の損益を作る",
#     "全口座のレポートで識別子が複数あれば、識別子ごとの損益の表を足す"
#   ],
#   "引数": {"store": "保存先", "now_ms": "現在の時刻", "account_id": "口座の識別子。Noneは全口座"},
#   "戻り値": {"html": "レポートの全体"}
# }
def render_ledger_report(store: Store, now_ms: int, account_id: str | None = None) -> str:
    pairs, waiting = _pairs(store, account_id)
    trades = by_account(load(store, Trade), account_id)
    parts = [
        "<h1>記録と成績のレポート</h1>",
        f"<p>作成: {escape(jst_text(now_ms))}(日本時間)</p>",
        "<ul>" + "".join(f"<li>{escape(note)}</li>" for note in _NOTES) + "</ul>",
    ]
    if account_id is not None:
        parts.append(f"<p>口座: {escape(account_id)}</p>")
    parts += [
        "<h2>予測の成績</h2>",
        f"<p>結果が分かった予測: {len(pairs)}件、結果がまだない予測: {waiting}件</p>",
    ]
    if pairs:
        for by, label in _GROUPS:
            rows = group_metrics(pairs, by)
            parts.append(_table(f"{label}ごとの成績", [label, *_DIRECTION_HEADER], _rows(rows)))
        parts.append(_calibration(pairs))
    else:
        parts.append(f"<p>予測の成績: {_ZERO}</p>")
    parts.append(_abstain(by_account(load(store, Decision), account_id)))
    for account, name in (("virtual", "仮想口座の損益"), ("real", "実口座の損益")):
        parts.append(f"<h2>{name}</h2>")
        shown = [t for t in trades if t.account == account]
        parts.append(_account(name, shown))
        if account_id is None and len(account_ids(shown)) > 1:
            parts.append(_by_id(name, shown))
    body = "\n".join(parts)
    return (
        '<!doctype html>\n<html lang="ja"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        f"<title>記録と成績</title><style>{_STYLE}</style></head>\n<body>\n{body}\n</body></html>\n"
    )


# {
#   "責務": {"_abstain": "取引の判定のうち、建てなかった(見送った)割合と、理由別の件数の節を作る"},
#   "引数": {"decisions": "取引の判定の記録"},
#   "戻り値": {"html": "節。判定がなければ件数0の文"}
# }
def _abstain(decisions: Sequence[Decision]) -> str:
    found = abstain_share(decisions)
    if not found["total"]:
        return f"<h2>見送りの割合</h2>\n<p>取引の判定: {_ZERO}</p>"
    rows = [[reason, str(count)] for reason, count in found["by_reason"]]
    return (
        "<h2>見送りの割合</h2>\n"
        f"<p>取引の判定: {found['total']}件、建てた: {found['entered']}件、"
        f"見送り: {found['abstained']}件、見送りの割合: {_percent(found['share'])}</p>\n"
        + _table("見送りの理由", ["理由", "件数"], rows)
    )


# {
#   "責務": {"_by_id": "1つの口座の種類の取引を、口座の識別子ごとの損益の表にする"},
#   "引数": {"name": "節の名前", "trades": "この種類の口座の取引"},
#   "戻り値": {"html": "表"}
# }
def _by_id(name: str, trades: Sequence[Trade]) -> str:
    header = [
        "口座の識別子", "件数", "勝率", "利益合計÷損失合計", "1回あたりの平均損益",
        "損益の正解率", "資産の最大の下落", "平均損益の90%の区間(取引日単位)", "損益の合計",
    ]  # fmt: skip
    rows = [
        _trade_row(name_id, trade_metrics(by_account(trades, name_id)))
        for name_id in account_ids(trades)
    ]
    return _table(f"{name}: 口座の識別子ごとの損益", header, rows)


# {
#   "責務": {"_pairs": "予測と結果を結び付け、結果がまだない予測の件数を数える"},
#   "処理": ["予測を口座の識別子で絞り、結果がある予測を組にする"],
#   "引数": {"store": "保存先", "account_id": "口座の識別子。Noneは全口座"},
#   "戻り値": {"pairs": "(予測, 結果)の一覧", "waiting": "結果がまだない予測の件数"}
# }
def _pairs(store: Store, account_id: str | None = None) -> tuple[list[Pair], int]:
    predictions = by_account(load(store, Prediction), account_id)
    pairs = join_outcomes(predictions, load(store, Outcome))
    return pairs, len(predictions) - len(pairs)


# {
#   "責務": {"_cell": "割合の表示の文字を作る。基準の件数が0なら件数0とする"},
#   "処理": ["値がなければ、基準の件数が0のときは件数0、他は横棒にする", "値があれば整形する"],
#   "引数": {"value": "値", "form": "整形の関数", "base": "値の基準にした件数"},
#   "戻り値": {"text": "表示の文字"}
# }
def _cell(value: float | None, form: Callable[[float], str], base: int) -> str:
    if value is None:
        return _ZERO if base == 0 else _NONE
    return form(value)


# {
#   "責務": {"_percent": "割合を、小数1桁の%にする"},
#   "処理": ["百分率にする"],
#   "引数": {"value": "割合"},
#   "戻り値": {"text": "文字"}
# }
def _percent(value: float) -> str:
    return f"{value:.1%}"


# {
#   "責務": {"_number": "数を、桁区切りの小数にする"},
#   "処理": ["指定の桁数で整形する"],
#   "引数": {"value": "数", "digits": "小数の桁数"},
#   "戻り値": {"text": "文字"}
# }
def _number(value: float, digits: int = 2) -> str:
    return f"{value:,.{digits}f}"


# {
#   "責務": {"_rows": "予測の指標の行を、表の文字にする"},
#   "処理": ["指標ごとに、基準の件数に合わせて文字を作る"],
#   "引数": {"rows": "group_metricsの行"},
#   "戻り値": {"table": "文字の行の一覧"}
# }
def _rows(rows: Sequence[dict[str, Any]]) -> list[list[str]]:
    return [
        [
            str(row["group"]),
            str(row["count"]),
            str(row["directional"]),
            _cell(row["accuracy"], _percent, row["directional"]),
            str(row["no_change"]),
            str(row["abstained"]),
            _cell(row["mae_price"], lambda v: _number(v, 4), row["count"]),
            _cell(row["mae_rate"], lambda v: f"{v:.3%}", row["count"]),
            _cell(row["coverage"], _percent, row["count"]),
            _cell(row["achievement"], _number, row["count"]),
            _cell(row["brier"], lambda v: f"{v:.4f}", row["count"] - row["no_change"]),
        ]
        for row in rows
    ]


# {
#   "責務": {"_calibration": "自信と正解率の対応表を作る"},
#   "処理": ["全体の自信の帯ごとの件数と、自信の平均と、正解率を並べる"],
#   "引数": {"pairs": "(予測, 結果)の一覧"},
#   "戻り値": {"html": "表"}
# }
def _calibration(pairs: Sequence[Pair]) -> str:
    rows = [
        [
            f"{row['low']:.0%}-{row['high']:.0%}",
            str(row["count"]),
            _cell(row["mean_confidence"], _percent, row["count"]),
            _cell(row["accuracy"], _percent, row["count"]),
        ]
        for row in direction_metrics(pairs)["calibration"]
    ]
    return _table(
        "自信と正解率の対応表(方向を判定した件数)",
        ["自信の帯", "件数", "自信の平均", "正解率"],
        rows,
    )


# {
#   "責務": {"_account": "1つの口座の損益の節を作る"},
#   "処理": [
#     "全銘柄と銘柄ごとの損益の指標の表と、日の勝率の表を作る",
#     "銘柄と日ごと、月ごと、年ごとの損益の表を作る"
#   ],
#   "引数": {"name": "節の名前", "trades": "この口座の取引"},
#   "戻り値": {"html": "節の中身"}
# }
def _account(name: str, trades: Sequence[Trade]) -> str:
    if not trades:
        return f"<p>{escape(name)}: {_ZERO}</p>"
    symbols = sorted({trade.symbol for trade in trades})
    groups = [("全銘柄", list(trades))] + [
        (symbol, [t for t in trades if t.symbol == symbol]) for symbol in symbols
    ]
    metrics_rows = [_trade_row(label, trade_metrics(group)) for label, group in groups]
    header = [
        "銘柄",
        "件数",
        "勝率",
        "利益合計÷損失合計",
        "1回あたりの平均損益",
        "損益の正解率",
        "資産の最大の下落",
        "平均損益の90%の区間(取引日単位)",
        "損益の合計",
    ]
    parts = [_table(f"{name}の指標", header, metrics_rows)]
    wins = traded_day_summary(trade_day_pnls(trades))
    rate = _NONE if wins["win_rate"] is None else _percent(wins["win_rate"])
    parts.append(
        _table(
            f"{name}: 日の勝率(取引日は日本時間7時区切り。取引のない日は数えません)",
            [
                "取引日数",
                "勝ち",
                "負け",
                "引き分け",
                "日の勝率",
                "最悪の日の損益",
                "負けの連続の最大",
            ],
            [
                [
                    str(wins["days"]),
                    str(wins["win_days"]),
                    str(wins["loss_days"]),
                    str(wins["flat_days"]),
                    rate,
                    _number(wins["worst_day"], 0),
                    str(wins["max_loss_streak"]),
                ]
            ],
        )
    )
    days = [
        [r["symbol"], r["day"], str(r["count"]), _number(r["pnl"], 0)]
        for r in pnl_by_symbol_day(trades)
    ]
    parts.append(_table(f"{name}: 銘柄と日ごとの損益", ["銘柄", "取引日", "件数", "損益"], days))
    for period, label in (("month", "月"), ("year", "年")):
        rows = [
            [_ASSETS[r["asset"]], r["period"], str(r["count"]), _number(r["pnl"], 0)]
            for r in period_pnl(trades, period)
        ]
        parts.append(_table(f"{name}: {label}ごとの損益", ["種類", "期間", "件数", "損益"], rows))
    return "\n".join(parts)


# {
#   "責務": {"_trade_row": "損益の指標を、表の1行の文字にする"},
#   "処理": ["割合は件数が0なら件数0、利益合計÷損失合計は損失なしを示す"],
#   "引数": {"label": "行の名前", "metrics": "trade_metricsの値"},
#   "戻り値": {"row": "文字の行"}
# }
def _trade_row(label: str, metrics: dict[str, Any]) -> list[str]:
    count = metrics["count"]
    factor = "損失なし" if metrics["no_loss"] else _cell(metrics["profit_factor"], _number, count)
    interval = metrics["interval"]
    return [
        label,
        str(count),
        _cell(metrics["win_rate"], _percent, count),
        factor,
        _cell(metrics["mean_pnl"], lambda v: _number(v, 0), count),
        _cell(metrics["pnl_accuracy"], _percent, count),
        _number(metrics["max_drawdown"], 0),
        _NONE if interval is None else f"{_number(interval[0], 0)}から{_number(interval[1], 0)}",
        _number(metrics["total"], 0),
    ]


# {
#   "責務": {"_table": "見出しと文字の行から、HTMLの表を作る"},
#   "処理": ["行がなければ件数0の文を返す", "全部の文字をエスケープして表にする"],
#   "引数": {"caption": "表の見出し", "header": "列の見出し", "rows": "文字の行"},
#   "戻り値": {"html": "表"}
# }
def _table(caption: str, header: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    if not rows:
        return f"<p>{escape(caption)}: {_ZERO}</p>"
    head = "".join(f'<th scope="col">{escape(name)}</th>' for name in header)
    body = "".join(
        "<tr>" + "".join(f"<td>{escape(cell)}</td>" for cell in row) + "</tr>\n" for row in rows
    )
    return (
        f'<div class="table"><table>\n<caption>{escape(caption)}</caption>\n'
        f"<thead><tr>{head}</tr></thead>\n<tbody>\n{body}</tbody>\n</table></div>"
    )


# {
#   "責務": {"_raw": "CSVの値を作る。値がなければ空にする"},
#   "処理": ["Noneは空の文字にする"],
#   "引数": {"value": "値"},
#   "戻り値": {"cell": "CSVの値"}
# }
def _raw(value: Any) -> Any:
    return "" if value is None else value


# {
#   "責務": {"_trade_csv": "取引の一覧のCSVの見出しと行を作る"},
#   "処理": ["取引ごとに、口座の表示と日本時間の時刻を付けた行にする"],
#   "引数": {"trades": "取引"},
#   "戻り値": {"header": "見出し", "rows": "行"}
# }
def _trade_csv(trades: Sequence[Trade]) -> tuple[list[str], list[list]]:
    header = [
        "口座", "銘柄", "取引番号", "種類", "売買", "数量", "レバレッジ", "建てた時刻",
        "決済した時刻", "建値", "決済の価格", "費用", "損益", "決済の理由", "予測の鍵",
        "口座の識別子",
    ]  # fmt: skip
    rows = [
        [
            _ACCOUNTS[t.account],
            t.symbol,
            t.trade_id,
            _ASSETS[t.asset],
            t.side,
            t.qty,
            t.leverage,
            jst_text(t.entry_ms),
            jst_text(t.exit_ms),
            t.entry_price,
            t.exit_price,
            t.cost,
            t.pnl,
            t.exit_reason,
            _raw(t.prediction_key),
            t.account_id,
        ]  # fmt: skip
        for t in trades
    ]
    return header, rows


# {
#   "責務": {"_accuracy_csv": "予測の指標のCSVの見出しと行を作る"},
#   "処理": ["分類ごとの指標を、割合は数値のまま並べる"],
#   "引数": {"pairs": "(予測, 結果)の一覧"},
#   "戻り値": {"header": "見出し", "rows": "行"}
# }
def _accuracy_csv(pairs: Sequence[Pair]) -> tuple[list[str], list[list]]:
    header = ["区分", "分類", *_DIRECTION_HEADER]
    rows = []
    for by, label in _GROUPS:
        for row in group_metrics(pairs, by):
            rows.append(
                [
                    label,
                    row["group"],
                    row["count"],
                    row["directional"],
                    _raw(row["accuracy"]),
                    row["no_change"],
                    row["abstained"],
                    _raw(row["mae_price"]),
                    _raw(row["mae_rate"]),
                    _raw(row["coverage"]),
                    _raw(row["achievement"]),
                    _raw(row["brier"]),
                ]  # fmt: skip
            )
    return header, rows


# {
#   "責務": {"_pnl_csv": "損益のCSVの見出しと行を作る"},
#   "処理": ["日、月、年ごとの損益を、口座別に並べる"],
#   "引数": {"trades": "取引"},
#   "戻り値": {"header": "見出し", "rows": "行"}
# }
def _pnl_csv(trades: Sequence[Trade]) -> tuple[list[str], list[list]]:
    header = ["口座", "区分", "期間", "銘柄の種類", "銘柄", "件数", "損益"]
    rows: list[list] = [
        [_ACCOUNTS[r["account"]], "日", r["day"], "", r["symbol"], r["count"], r["pnl"]]
        for r in pnl_by_symbol_day(trades)
    ]
    for period, label in (("month", "月"), ("year", "年")):
        rows += [
            [
                _ACCOUNTS[r["account"]],
                label,
                r["period"],
                _ASSETS[r["asset"]],
                "",
                r["count"],
                r["pnl"],
            ]
            for r in period_pnl(trades, period)
        ]
    return header, rows
