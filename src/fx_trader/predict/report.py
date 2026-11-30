# {
#   "責務": {
#     "predict.report": "記録した予測の試行を、全体の判定と銘柄の段階、失敗も含めて1つのHTMLにする"
#   },
#   "補足": [
#     "表の値はすべてHTMLとしてエスケープします",
#     "外部の部品を読み込まないので、ファイルだけで表示できます",
#     "記録にない値は、横棒で表示します"
#   ]
# }
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from datetime import date, datetime, timedelta
from html import escape
from pathlib import Path
from typing import Any

from fx_trader.predict.backtest import Trade
from fx_trader.predict.config import OVER_MAX_CANDIDATES, win_day_z
from fx_trader.predict.metrics import daily_performance
from fx_trader.predict.sessions import EOD_HORIZON
from fx_trader.reports import JST, jst_text
from fx_trader.storage import Store

_NONE = "-"
# 値が動いた行だけで計算する列の、見出しに付ける言葉
_MOVED = "(値が動いた行のみ)"
_KINDS = {
    "train": "学習",
    "final_check": "最終確認",
    "portfolio": "組み合わせ",
    "compare": "前と後の比較",
}
_STATUSES = {"ok": "成功", "failed": "失敗"}
# 基準の値を記録していない古い組み合わせの試行の、勝ちの日の割合の下限
_OLD_WIN_TARGET = 0.8
# 足りない値の判定に必要な、期間の成績の項目
_SHORT_KEYS = ("win_day_ratio", "trades", "e", "trades_per_day", "needed_trades_per_day")
# 組み合わせの試行の期間の(キー, 表示, 期間の開始のキー, 終了のキー)
_PERIODS = (
    ("select", "選ぶ期間", "start_ms", "split_ms"),
    ("confirm", "確かめる期間", "split_ms", "end_ms"),
)
_ENTRIES = {"market": "成行", "limit": "指値"}
# 版の候補の条件の(候補の行のキー, 満たさない時の理由)
_CONDITIONS = (
    ("positive", "選ぶ期間の平均損益がプラスでない"),
    ("beats_baseline", "多数決を上回らない"),
)
# 条件の近さのうち、組み合わせに選ばれた版の値
_CHOSEN_RANK = 5
_NOTES = (
    "ここに示す成績は過去データでの模擬の売買です。注文は送りません。"
    "予測が利益になる保証はありません。",
    "暗号資産の約定価格を中値とみなすのは近似です。"
    "スプレッドは、記録した気配の時間帯別の値で仮定した部分があります。",
    "学習と最終確認の損益は、手数料、スプレッド、すべりを引いた、"
    "建値に対する割合の合計です。全体の判定と銘柄の段階の損益は、円です。",
    "「取引日あたりの平均損益の90%の区間」と「多数決の90%の区間」の列は、"
    "取引があった日の損益だけを再抽出して求めた区間です。取引のない日を含みません。",
    "「日の平均損益の90%の区間」の列は、市場が開いた日の全部を使い、"
    "取引がない日の損益を0にした区間です。採用の基準は、この区間を使います。",
    "基準の欄が横棒の行の「採用」は、以前の基準による結果です。",
    "試行を重ねるほど、偶然に良い成績が出やすくなります。試行の回数と合わせて見てください。",
)
_STYLE = """
:root { color-scheme: light dark; }
body { font-family: system-ui, sans-serif; margin: 1.5rem; line-height: 1.5; }
.table { overflow-x: auto; margin-bottom: 1.5rem; }
table { border-collapse: collapse; }
caption { text-align: left; font-weight: bold; padding-bottom: 0.25rem; }
th, td { border: 1px solid #888; padding: 0.25rem 0.5rem; text-align: left; white-space: nowrap; }
"""

# 列は(見出し, 試行の内容から表示する文字を作る関数)
type _Column = tuple[str, Callable[[Mapping[str, Any]], str]]


# {
#   "責務": {"write_report": "全部の試行のレポートを、日付の名前のHTMLに出力する"},
#   "処理": ["試行を読む", "HTMLを作る", "日本時間の日付の名前で保存する"],
#   "引数": {"store": "保存先", "directory": "出力先のフォルダ", "now_ms": "現在の時刻"},
#   "戻り値": {"path": "出力したファイル"},
#   "副作用": {"ファイル": "同じ日のレポートは上書きする"}
# }
def write_report(store: Store, directory: Path, now_ms: int) -> Path:
    text = render_report(store.trials())
    stamp = datetime.fromtimestamp(now_ms // 1000, JST).strftime("%Y%m%d")
    path = Path(directory) / f"predict-{stamp}.html"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


# {
#   "責務": {"horizon_text": "時間幅の表示の文字を返す"},
#   "処理": ["当日の終わりまでを表す1440は、言葉にする。他は分の数にする"],
#   "引数": {"horizon_min": "予想の時間幅(分)"},
#   "戻り値": {"text": "表示の文字"}
# }
def horizon_text(horizon_min: int) -> str:
    return "当日の終わり" if horizon_min == EOD_HORIZON else str(horizon_min)


# {
#   "責務": {"render_report": "試行の一覧から、レポートのHTMLを作る"},
#   "処理": [
#     "注意を作る",
#     "最新の組み合わせの試行から、全体の判定と、銘柄の段階の表を作る",
#     "試行の回数と試行の一覧を作る",
#     "検証の成績がある学習の表と、採用した版を合わせた日ごとの成績の表を作る",
#     "最終確認の成績の表を作る",
#     "自信の区分、除いた行、変化なしの合図、取得元の差の表を作る"
#   ],
#   "引数": {"records": "記録した順の試行の内容"},
#   "戻り値": {"html": "レポートの全体"}
# }
def render_report(records: Sequence[Mapping[str, Any]]) -> str:
    trained = [r for r in records if r.get("kind") == "train" and r.get("results")]
    checked = [r for r in records if r.get("kind") == "final_check"]
    scored = [r for r in records if r.get("results")]
    latest = next((r for r in reversed(records) if r.get("kind") == "portfolio"), None)
    parts = [
        "<h1>予測の試行のレポート</h1>",
        "<ul>" + "".join(f"<li>{escape(note)}</li>" for note in _NOTES) + "</ul>",
        "<h2>全体の判定</h2>",
        _overall(latest),
        "<h2>銘柄の段階と理由</h2>",
        _stages(records, latest),
        "<h2>試行の回数</h2>",
        f"<p>試行の回数: {len(records)}回(失敗を含みます)</p>",
        _count_table(
            "種類と状態ごとの試行の回数",
            records,
            (("種類", _kind), ("状態", _status)),
        ),
        _count_table(
            "銘柄と時間幅ごとの試行の回数",
            records,
            (("銘柄", _field("symbol")), _HORIZON_COLUMN),
            (("手法と方式の組の数", _pair_count),),
        ),
        "<h2>試行の一覧</h2>",
        _table("試行の一覧", _LIST_COLUMNS, records),
        "<h2>学習の検証の成績</h2>",
        _table(
            "学習の検証の成績",
            (
                *_ID_COLUMNS,
                ("状態", _status),
                *_DAILY_COLUMNS,
                *_RESULT_COLUMNS,
                ("取引先の費用", _venue_cost),
                (
                    "仮定のスプレッドの表",
                    _flag(
                        "spread_table_includes_holdout",
                        "最終確認の期間の気配を含み得る",
                        "境目より前の気配だけ",
                    ),
                ),
                ("採用", _flag("adopted", "する", "しない")),
            ),
            trained,
        ),
        "<h2>採用した版を合わせた日ごとの成績</h2>",
        _portfolio(trained),
        "<h2>前と後の比較</h2>",
        _compare(records),
        "<h2>最終確認の結果</h2>",
        _table(
            "最終確認の結果",
            (
                *_ID_COLUMNS,
                ("状態", _status),
                ("版", _field("version")),
                ("期間(日本時間)", _period),
                ("買値と売値がそろう割合", _value(_share, "quote_coverage")),
                *_DAILY_COLUMNS,
                *_RESULT_COLUMNS,
                ("理由", _field("reason")),
            ),
            checked,
        ),
        "<h2>自信の区分ごとの的中率</h2>",
        _table("自信の区分ごとの的中率", _BAND_COLUMNS, _bands(scored)),
        "<h2>欠けで除いた行</h2>",
        "<p>特徴が作れない割合は、予測の時刻にあたる足がある時刻に対する割合です。"
        "足そのものがない時刻と、時間幅の予想しない時刻は数えません。</p>",
        _table(
            "欠けで除いた行",
            _EXCLUDED_COLUMNS,
            [r for r in records if r.get("excluded")],
        ),
        "<h2>実績が変化なしだった合図</h2>",
        "<p>合図の数と変化なしの割合は、正解がある合図だけを数えます。"
        "時間幅の中に足の欠けがある合図は、正解がない合図として別に数えます。</p>",
        _table("実績が変化なしだった合図", _NO_CHANGE_COLUMNS, scored),
        "<h2>取得元の差</h2>",
        "<p>学習の取得元と予測の入力の取得元が違う試行の、同じ分の終値(中値)の差です。</p>",
        _table(
            "取得元の差",
            _DIFFERENCE_COLUMNS,
            [r for r in records if r.get("source_difference")],
        ),
    ]
    return (
        '<!doctype html>\n<html lang="ja">\n<head>\n<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        f"<title>予測の試行のレポート</title>\n<style>{_STYLE}</style>\n</head>\n<body>\n"
        + "\n".join(parts)
        + "\n</body>\n</html>\n"
    )


# {
#   "責務": {"_compare": "最新の前と後の比較を、組ごとの表にする"},
#   "処理": ["最新の比較の試行を選ぶ", "組ごとに、前、後、差の1日の平均損益と取引の数を並べる"],
#   "引数": {"records": "試行の一覧"},
#   "戻り値": {"html": "説明と表。比較の試行がなければ、ないことの文"}
# }
def _compare(records: Sequence[Mapping[str, Any]]) -> str:
    latest = next((r for r in reversed(records) if r.get("kind") == "compare"), None)
    if latest is None:
        return "<p>前と後の比較の試行がありません</p>"
    rows = [
        {
            **pair,
            "before_mean": pair["before"]["mean"],
            "after_mean": pair["after"]["mean"],
            "before_trades": pair["before"]["trades"],
            "after_trades": pair["after"]["trades"],
        }
        for pair in latest.get("pairs", [])
    ]
    columns: tuple[_Column, ...] = (
        ("銘柄", _field("symbol")),
        _HORIZON_COLUMN,
        ("手法", _field("method")),
        ("方式", _field("decision")),
        ("前の1日の平均", _value(_rate, "before_mean")),
        ("後の1日の平均", _value(_rate, "after_mean")),
        ("差", _value(_rate, "difference")),
        ("前の取引", _field("before_trades")),
        ("後の取引", _field("after_trades")),
    )
    count = latest.get("pair_count", len(rows))
    note = f"<p>試した組の数: {count}。検証の期間の重なりだけで比べました</p>"
    return note + "\n" + _table("前と後の比較", columns, rows)


# {
#   "責務": {"_table": "見出しを持つ表を作る"},
#   "処理": ["行がなければ、記録がないと表示する", "列の関数で欄を作り、エスケープする"],
#   "引数": {"caption": "表の見出し", "columns": "列の定義", "rows": "行の元の内容"},
#   "戻り値": {"html": "表"}
# }
def _table(caption: str, columns: Sequence[_Column], rows: Sequence[Mapping[str, Any]]) -> str:
    if not rows:
        return f"<p>{escape(caption)}: 記録がありません</p>"
    head = "".join(f'<th scope="col">{escape(name)}</th>' for name, _ in columns)
    body = "".join(
        "<tr>" + "".join(f"<td>{escape(cell(row))}</td>" for _, cell in columns) + "</tr>\n"
        for row in rows
    )
    return (
        f'<div class="table"><table>\n<caption>{escape(caption)}</caption>\n'
        f"<thead><tr>{head}</tr></thead>\n<tbody>\n{body}</tbody>\n</table></div>"
    )


# {
#   "責務": {"_count_table": "指定の項目の組ごとの試行の回数の表を作る"},
#   "処理": [
#     "組ごとに試行を分けて、最初に現れた順に並べる",
#     "組ごとの回数と、追加の列の値を求める"
#   ],
#   "引数": {
#     "caption": "表の見出し", "records": "試行", "columns": "組にする列の定義",
#     "totals": "回数の後に加える列の(見出し, 組の試行の一覧から値を作る関数)。値がなければNone"
#   },
#   "戻り値": {"html": "表"}
# }
def _count_table(
    caption: str,
    records: Sequence[Mapping[str, Any]],
    columns: Sequence[_Column],
    totals: Sequence[tuple[str, Callable[[Sequence[Mapping[str, Any]]], Any]]] = (),
) -> str:
    groups: dict[tuple[str, ...], list[Mapping[str, Any]]] = {}
    for record in records:
        groups.setdefault(tuple(cell(record) for _, cell in columns), []).append(record)
    names = [name for name, _ in columns]
    rows = [
        dict(zip(names, key, strict=True))
        | {"回数": len(group)}
        | {name: total(group) for name, total in totals}
        for key, group in groups.items()
    ]
    shown_names = (*names, "回数", *(name for name, _ in totals))
    return _table(caption, tuple((name, _field(name)) for name in shown_names), rows)


# {
#   "責務": {"_pair_count": "試行にある、手法と方式の組の種類を数える"},
#   "処理": ["手法と方式の両方がある試行の組を、重複を除いて数える"],
#   "引数": {"records": "試行の一覧"},
#   "戻り値": {"count": "組の数。両方がある試行がなければNone"},
#   "補足": ["失敗した学習と、方式がない古い記録は、組に数えません"]
# }
def _pair_count(records: Sequence[Mapping[str, Any]]) -> int | None:
    pairs = {
        (str(record["method"]), str(record["decision"]))
        for record in records
        if record.get("method") and record.get("decision")
    }
    return len(pairs) or None


# {
#   "責務": {"_portfolio": "採用した版を合わせた日ごとの成績の、説明と表を作る"},
#   "処理": [
#     "銘柄と時間幅ごとに版を1つ選ぶ。版がなければ、ないことを表示する",
#     "選んだ版の日ごとの損益を日ごとに足して、版の成績と同じ計算で指標を求める",
#     "合わせた成績の表と、版ごとの評価の期間を持つ合わせた版の表を作る"
#   ],
#   "引数": {"records": "成績がある学習の試行"},
#   "戻り値": {"html": "説明と表"},
#   "補足": [
#     "日は選んだ版の日の和集合です。版にない日の、その版の損益は0です",
#     "1回の取引の金額は全部同じとして、損益の割合を足します"
#   ]
# }
def _portfolio(records: Sequence[Mapping[str, Any]]) -> str:
    chosen = _best_versions(records)
    if not chosen:
        return "<p>採用した版がありません</p>"
    # 版の1日の損益を1件の取引とみなすと、日ごとの合計と指標を版の成績と同じ計算で求められる
    entries = [
        Trade(day, day, 0, 0.0, 0.0, pnl, "daily")
        for record in chosen
        for day, pnl in record["results"]["daily"]["daily"]
    ]
    # 取引した日の割合は、日ごとの損益からは分からないので表示しない
    performance = daily_performance(entries, lambda day: day, (entry.exit_ms for entry in entries))
    total = {"versions": len(chosen), "results": {"daily": performance}}
    return "\n".join(
        (
            "<p>銘柄と時間幅ごとに、採用した学習の版から、勝ちの日の割合が最も高い版"
            "(同じ場合は日の平均損益が高い版)を1つ選び、日ごとの損益を足します。"
            "版にない日の、その版の損益は0です。1回の取引の金額は、全部同じとします。</p>",
            "<p>合わせた成績の損益は、取引1回の金額に対する割合の和であり、"
            "資金に対する収益率ではありません。同じ銘柄の違う時間幅も足します。"
            "評価の期間が違う版は、重ならない日を0として足します。</p>",
            "<p>検証の結果を見て版を選んでいるため、成績は実際より良く出やすくなります。</p>",
            _table("採用した版を合わせた日ごとの成績", _PORTFOLIO_COLUMNS, [total]),
            _table("合わせた版", _CHOSEN_COLUMNS, chosen),
        )
    )


# {
#   "責務": {"_best_versions": "銘柄と時間幅ごとに、合わせる版を1つ選ぶ"},
#   "処理": [
#     "採用の印と版の名前と日ごとの損益がある学習を残す",
#     "銘柄と時間幅ごとに、勝ちの日の割合、日の平均損益の順で大きい版を残す",
#     "両方が同じ場合は、後に記録した版を残す"
#   ],
#   "引数": {"records": "記録した順の、成績がある学習の試行"},
#   "戻り値": {"chosen": "選んだ試行。銘柄と時間幅が最初に現れた順"},
#   "補足": ["日ごとの損益がない古い記録は、採用の印があっても選びません"]
# }
def _best_versions(records: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    best: dict[tuple[Any, Any], tuple[tuple[float, float], Mapping[str, Any]]] = {}
    for record in records:
        daily = _get(record, "results", "daily")
        if not (record.get("adopted") and record.get("version") and _get(daily, "daily")):
            continue
        pair = (record.get("symbol"), record.get("horizon_min"))
        rank = (daily["win_day_ratio"], daily["mean"])
        if pair not in best or rank >= best[pair][0]:
            best[pair] = (rank, record)
    return [record for _, record in best.values()]


# {
#   "責務": {"_bands": "全部の試行の自信の区分を、1行ずつにする"},
#   "処理": ["区分ごとに、試行の番号を付けた行にする"],
#   "引数": {"records": "成績がある試行"},
#   "戻り値": {"rows": "区分の行"}
# }
def _bands(records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    return [
        {"id": record.get("id"), "kind": record.get("kind"), "band": band}
        for record in records
        for band in record["results"].get("calibration", [])
    ]


# {
#   "責務": {"_get": "入れ子の表から値を取り出す"},
#   "処理": ["キーを順にたどる。途中がなければNoneにする"],
#   "引数": {"record": "試行の内容", "keys": "キーの順"},
#   "戻り値": {"value": "値かNone"}
# }
def _get(record: Mapping[str, Any], *keys: str) -> Any:
    value: Any = record
    for key in keys:
        if not isinstance(value, Mapping):
            return None
        value = value.get(key)
    return value


# {
#   "責務": {"_value": "指定の値を整形して表示する列の関数を作る"},
#   "処理": ["値がなければ横棒、あれば整形する"],
#   "引数": {"form": "値を文字にする関数", "keys": "値までのキーの順"},
#   "戻り値": {"cell": "試行の内容から表示の文字を作る関数"}
# }
def _value(form: Callable[[Any], str], *keys: str) -> Callable[[Mapping[str, Any]], str]:
    # {
    #   "責務": {"cell": "1つの欄の文字を作る"},
    #   "処理": ["値を取り出して整形する"],
    #   "引数": {"record": "試行の内容"},
    #   "戻り値": {"text": "表示の文字"}
    # }
    def cell(record: Mapping[str, Any]) -> str:
        value = _get(record, *keys)
        return _NONE if value is None else form(value)

    return cell


# {
#   "責務": {"_field": "指定の値をそのまま表示する列の関数を作る"},
#   "処理": ["文字にする関数を指定して列の関数を作る"],
#   "引数": {"keys": "値までのキーの順"},
#   "戻り値": {"cell": "列の関数"}
# }
def _field(*keys: str) -> Callable[[Mapping[str, Any]], str]:
    return _value(str, *keys)


# {
#   "責務": {"_flag": "真偽の値を指定の言葉で表示する列の関数を作る"},
#   "処理": ["値に応じて言葉を選ぶ"],
#   "引数": {"key": "値のキー", "yes": "真の言葉", "no": "偽の言葉"},
#   "戻り値": {"cell": "列の関数"}
# }
def _flag(key: str, yes: str, no: str) -> Callable[[Mapping[str, Any]], str]:
    return _value(lambda value: yes if value else no, key)


# {
#   "責務": {"_listed": "1つの名前か、名前の一覧を表示する列の関数を作る"},
#   "処理": [
#     "1つの名前があれば表示する",
#     "なければ一覧をつないで表示する。一覧もなければ横棒にする"
#   ],
#   "引数": {"key": "1つの名前のキー", "many": "名前の一覧のキー"},
#   "戻り値": {"cell": "列の関数"},
#   "補足": ["失敗した学習の試行は、手法と版を一覧で持ちます"]
# }
def _listed(key: str, many: str) -> Callable[[Mapping[str, Any]], str]:
    # {
    #   "責務": {"cell": "1つの欄の文字を作る"},
    #   "処理": ["1つの名前を優先して、文字にする"],
    #   "引数": {"record": "試行の内容"},
    #   "戻り値": {"text": "表示の文字"}
    # }
    def cell(record: Mapping[str, Any]) -> str:
        value = record.get(key)
        if value is not None:
            return str(value)
        return ", ".join(str(name) for name in record.get(many) or ()) or _NONE

    return cell


# {
#   "責務": {"_venue_cost": "模擬の売買の費用に、取引先のスプレッドを反映したかを表示する"},
#   "処理": [
#     "欠けた時の記録がなければ横棒にする",
#     "欠けがなければ反映と表示し、あれば反映していない時を表示する"
#   ],
#   "引数": {"record": "試行の内容"},
#   "戻り値": {"text": "表示の文字"}
# }
def _venue_cost(record: Mapping[str, Any]) -> str:
    missing = record.get("venue_cost_missing_hours")
    if missing is None:
        return _NONE
    if not missing:
        return "反映"
    hours = ", ".join(str(hour) for hour in missing)
    return f"取引先の費用を反映していない(日本時間の時: {hours})"


# {
#   "責務": {"_overall": "最新の組み合わせの試行から、全体の判定の説明と表を作る"},
#   "処理": [
#     "試行がなければ、ないことを表示する",
#     "試行が失敗していれば、理由と試行の概要だけを表示する",
#     "判定の記録がないか、確かめる期間が短ければ、判定できないと表示する",
#     "判定の近くに、仮定のスプレッドの表の印と、価格の足がない合図の件数を表示する",
#     "判定、全体の基準、判定の口座と研究の口座の成績を作る",
#     "研究の口座の失敗した期間は、理由を表示する",
#     "足りない値と、組み合わせの中身を加える"
#   ],
#   "引数": {"record": "最新の組み合わせの試行。なければNone"},
#   "戻り値": {"html": "説明と表"},
#   "補足": ["最新の試行が失敗した場合に、前の試行の成績は表示しません"]
# }
def _overall(record: Mapping[str, Any] | None) -> str:
    if record is None:
        return "<p>組み合わせの試行がありません</p>"
    latest = _table("組み合わせの最新の試行", _LATEST_COLUMNS, [record])
    marks = _marks(record)
    if record.get("status") != "ok":
        reason = escape(str(record.get("reason") or _NONE))
        verdict = f"<p><strong>判定: できません。</strong>理由: {reason}</p>"
        # 印の記録がない失敗の試行は、印の欄を出さない
        recorded = "spread_table_includes_confirm" in record
        return "\n".join((verdict, marks, latest) if recorded else (verdict, latest))
    adopted = record.get("adopted")
    unjudged = record.get("unjudged")
    if unjudged:
        verdict = (
            "<p><strong>判定: できません。</strong>"
            f"{escape(str(unjudged.get('reason') or _NONE))}ため、判定できません"
            f"({_short_days(unjudged)})。実践に進みません。</p>"
        )
    elif adopted is None or _get(record, "confirm", "criteria") is None:
        verdict = (
            "<p><strong>判定: できません。</strong>全体の基準の判定の記録がありません。"
            "実践に進みません。</p>"
        )
    elif adopted:
        verdict = (
            "<p><strong>判定: 合格。</strong>確かめる期間で、全体の基準を全部満たしました。"
            "ただし、最終確認と仮想口座の条件を通るまで、実践に進みません。</p>"
        )
    else:
        verdict = (
            "<p><strong>判定: 不合格。</strong>確かめる期間で全体の基準を満たさないため、"
            "実践に進みません。基準は下げません。</p>"
        )
    judge = (record.get("select"), record.get("confirm"))
    research = (_get(record, "research", "select"), _get(record, "research", "confirm"))
    return "\n".join(
        (
            verdict,
            marks,
            "<p>この節の損益は円です。選ぶ期間は版と条件を選ぶのに使うため、成績が実際より"
            "良く出やすくなります。判定は、確かめる期間の値だけで行います。</p>",
            latest,
            _table("全体の基準(確かめる期間)", _RULE_COLUMNS, _rules(record)),
            _account_table("判定の口座の成績", record, judge, "budget_yen"),
            "<p>研究の口座は、予算とレバレッジを大きくした場合の損益と最悪の日を見るための"
            "ものです。版は判定の口座で選んだものをそのまま使います。大きな注文ほど不利な値で"
            "約定する影響は、含みません。</p>",
            _account_table(
                "研究の口座の成績(判定には使いません)", record, research, "research_budget_yen"
            ),
            *_research_failures(research),
            _shortfall(record),
            _contents(record),
        )
    )


# {
#   "責務": {"_marks": "成績が実際より良く見え得る点の、印と件数の表示を作る"},
#   "処理": [
#     "仮定のスプレッドの表が確かめる期間の気配を含み得るかを、あり、なし、記録なしにする",
#     "候補の行の、価格の足がない合図の件数を合計する。件数の記録がなければ記録なしにする"
#   ],
#   "引数": {"record": "組み合わせの試行"},
#   "戻り値": {"html": "箇条書き"}
# }
def _marks(record: Mapping[str, Any]) -> str:
    included = record.get("spread_table_includes_confirm")
    if included is None:
        spread = "記録なし"
    elif included:
        spread = "あり(仮定のスプレッドの表が、確かめる期間の気配を含み得ます)"
    else:
        spread = "なし"
    counts = [
        row["missing_price_signals"]
        for row in record.get("candidates") or ()
        if row.get("missing_price_signals") is not None
    ]
    missing = _count(sum(counts)) + "件" if counts else "記録なし"
    return (
        f"<ul><li>spread_table_includes_confirm: {spread}</li>"
        f"<li>missing_price_signals の合計: {missing}"
        "(合図の足が価格になく、模擬から除いた合図。両方の期間の全部の版の合計)</li></ul>"
    )


# {
#   "責務": {"_short_days": "確かめる期間の日数と、必要な日数を文にする"},
#   "処理": ["記録した日数と下限を表示する"],
#   "引数": {"unjudged": "判定しなかった理由の記録"},
#   "戻り値": {"text": "表示の文字"}
# }
def _short_days(unjudged: Mapping[str, Any]) -> str:
    days = _value(_count, "days")(unjudged)
    minimum = _value(_count, "min_days")(unjudged)
    return f"確かめる期間の市場が開いた日は{days}日で、{minimum}日が必要です"


# {
#   "責務": {"_research_failures": "研究の口座の失敗した期間の、理由の表示を作る"},
#   "処理": ["理由の記録がある期間ごとに、段落を作る"],
#   "引数": {"research": "(選ぶ期間, 確かめる期間)の研究の口座の成績"},
#   "戻り値": {"paragraphs": "段落の一覧。失敗がなければ空"}
# }
def _research_failures(research: Sequence[Any]) -> list[str]:
    return [
        f"<p>研究の口座の模擬に失敗しました({escape(period[1])}): "
        f"{escape(str(summary['reason']))}</p>"
        for period, summary in zip(_PERIODS, research, strict=True)
        if summary and summary.get("reason")
    ]


# {
#   "責務": {"_rules": "確かめる期間の全体の基準を、1つずつの行にする"},
#   "処理": [
#     "勝ちの日の割合、90%の区間の下限、最悪の日の、必要な値と実際の値と結果を作る",
#     "勝ちの日の割合の下限と最悪の日の上限は、記録した基準の値を使う",
#     "上限の記録がない古い試行は、記録した予算と日の損失の上限の割合から求める"
#   ],
#   "引数": {"record": "組み合わせの試行"},
#   "戻り値": {"rows": "基準の行"}
# }
def _rules(record: Mapping[str, Any]) -> list[dict[str, str]]:
    amount = _get(record, "criteria_values", "daily_loss_limit_yen")
    budget = _get(record, "config", "budget_yen")
    share = _get(record, "config", "daily_loss_share")
    if amount is None and budget is not None and share is not None:
        amount = budget * share
    limit = _NONE if amount is None else f"損失が{_amount(amount)}以内"
    values = (
        (
            "勝ちの日の割合",
            f"{_percent(_target(record))}以上",
            _value(_share, "confirm", "win_day_ratio"),
            "win_days",
        ),
        (
            "1日の平均損益の90%の区間の下限",
            "0円より大きい",
            _value(lambda value: _yen(value[0]), "confirm", "interval"),
            "interval_low_positive",
        ),
        ("最悪の日", limit, _value(_yen, "confirm", "worst"), "worst_within_limit"),
    )
    return [
        {
            "基準": name,
            "必要な値": needed,
            "確かめる期間の値": actual(record),
            "結果": _value(_passed, "confirm", "criteria", key)(record),
        }
        for name, needed, actual, key in values
    ]


# {
#   "責務": {"_account_table": "1つの口座の成績を、選ぶ期間と確かめる期間を並べた表にする"},
#   "処理": [
#     "予算と期間の行を作る",
#     "成績の項目ごとに、2つの期間の値を並べる"
#   ],
#   "引数": {
#     "caption": "表の見出し", "record": "組み合わせの試行",
#     "summaries": "(選ぶ期間, 確かめる期間)の成績", "budget_key": "設定の予算のキー"
#   },
#   "戻り値": {"html": "表"}
# }
def _account_table(
    caption: str, record: Mapping[str, Any], summaries: Sequence[Any], budget_key: str
) -> str:
    budget = _value(_amount, "config", budget_key)(record)
    spans = {name: _span(record, start, end) for _, name, start, end in _PERIODS}
    rows = [{"項目": "予算"} | dict.fromkeys(spans, budget), {"項目": "期間(日本時間)"} | spans]
    rows += _item_rows(_ACCOUNT_ROWS, summaries)
    return _table(caption, _ITEM_COLUMNS, rows)


# {
#   "責務": {"_item_rows": "項目ごとに、2つの期間の値を並べた行を作る"},
#   "処理": ["項目の関数を、期間ごとの成績に使う。成績がない期間は空の成績とみなす"],
#   "引数": {
#     "items": "(項目の名前, 成績から表示の文字を作る関数)の一覧",
#     "summaries": "(選ぶ期間, 確かめる期間)の成績"
#   },
#   "戻り値": {"rows": "項目の行"}
# }
def _item_rows(items: Sequence[_Column], summaries: Sequence[Any]) -> list[dict[str, str]]:
    return [
        {"項目": label}
        | {
            period[1]: cell(summary or {})
            for period, summary in zip(_PERIODS, summaries, strict=True)
        }
        for label, cell in items
    ]


# {
#   "責務": {"_span": "組み合わせの試行の1つの期間を、日本時間で表示する"},
#   "処理": ["両端がそろえば、日本時間の文字にする"],
#   "引数": {"record": "組み合わせの試行", "start": "開始のキー", "end": "終了のキー"},
#   "戻り値": {"text": "表示の文字"}
# }
def _span(record: Mapping[str, Any], start: str, end: str) -> str:
    low, high = _get(record, "periods", start), _get(record, "periods", end)
    if low is None or high is None:
        return _NONE
    return f"{jst_text(low)} から {jst_text(high)}"


# {
#   "責務": {"_target": "組み合わせの試行の、勝ちの日の割合の下限を返す"},
#   "処理": ["記録した値を使い、記録がない古い試行は80%にする"],
#   "引数": {"record": "組み合わせの試行"},
#   "戻り値": {"target": "下限の割合"}
# }
def _target(record: Mapping[str, Any]) -> float:
    value = _get(record, "criteria_values", "adopt_win_day_ratio")
    return _OLD_WIN_TARGET if value is None else value


# {
#   "責務": {"_percent": "下限の割合を、余分な0のない百分率にする"},
#   "処理": ["100倍して短い表記にする"],
#   "引数": {"value": "割合"},
#   "戻り値": {"text": "文字"}
# }
def _percent(value: float) -> str:
    return f"{value * 100:g}%"


# {
#   "責務": {"_reached": "期間の勝ちの日の割合が下限に届いたか調べる"},
#   "処理": ["割合があって下限以上ならTrue"],
#   "引数": {"summary": "期間の成績", "target": "下限の割合"},
#   "戻り値": {"reached": "届いた場合はTrue"}
# }
def _reached(summary: Mapping[str, Any], target: float) -> bool:
    ratio = summary.get("win_day_ratio")
    return ratio is not None and ratio >= target


# {
#   "責務": {"_shortfall": "勝ちの日の割合が下限に届かない場合に、足りない値の説明と表を作る"},
#   "処理": [
#     "両方の期間が下限以上なら、届いていることだけを表示する",
#     "期間ごとに、何が足りないかの文を作る",
#     "取引ごとの平均とぶれ、1日の取引数と必要な数の表を作る"
#   ],
#   "引数": {"record": "組み合わせの試行"},
#   "戻り値": {"html": "説明と表"}
# }
def _shortfall(record: Mapping[str, Any]) -> str:
    target = _target(record)
    percent = _percent(target)
    summaries = [record.get(key) or {} for key, *_ in _PERIODS]
    if all(_reached(summary, target) for summary in summaries):
        return f"<p>勝ちの日の割合は、両方の期間で{percent}以上です。</p>"
    sentences = "".join(
        f"<li>{escape(period[1])}: {escape(_shortfall_text(summary, target))}</li>"
        for period, summary in zip(_PERIODS, summaries, strict=True)
    )
    z = win_day_z(target)
    needed = "" if z is None else f"勝ちの日{percent}には、e×√N÷s が約{z:.2f}必要です。"
    return "\n".join(
        (
            "<p>1日の勝ち負けは、取引ごとの平均の利益 e、ぶれ s、1日の取引数 N でおおよそ"
            f"決まります。{needed}"
            "必要な N は正規分布の近似による目安で、取引数が届いても、勝ちの日の割合が"
            "届くとは限りません。</p>",
            f"<ul>{sentences}</ul>",
            _table(
                "足りない値(判定の口座)",
                _ITEM_COLUMNS,
                _item_rows(_short_rows(target), summaries),
            ),
        )
    )


# {
#   "責務": {"_shortfall_text": "1つの期間で、下限に何が足りないかを文にする"},
#   "処理": [
#     "下限以上なら届いていると書く",
#     "値の記録がなければ、判定できないと書く",
#     "取引がない、平均が0以下、ぶれが計算できない場合は、その理由を書く",
#     "1日の取引数が目安より少なければ不足する数を、届いていれば割合が届かないことを書く",
#     "不足が表示の桁より小さい場合は、差が0.01件未満と書く"
#   ],
#   "引数": {"summary": "期間の成績", "target": "下限の割合"},
#   "戻り値": {"text": "文"}
# }
def _shortfall_text(summary: Mapping[str, Any], target: float) -> str:
    percent = _percent(target)
    if _reached(summary, target):
        return f"勝ちの日の割合は{percent}以上です。"
    if any(key not in summary for key in _SHORT_KEYS):
        return "値の記録がないため、判定できません。"
    e = summary.get("e")
    if summary.get("trades") == 0:
        return "取引がないため、足りない値を計算できません。"
    if e is not None and e <= 0:
        return (
            f"取引ごとの平均が0以下のため、取引数を増やしても{percent}に届きません。"
            "先に取引ごとの平均を上げる必要があります。"
        )
    if win_day_z(target) is None:
        return "この下限では、必要な取引数の目安を計算できません。"
    per_day, needed = summary.get("trades_per_day"), summary.get("needed_trades_per_day")
    if per_day is None or needed is None:
        return "取引が少ないため、ぶれと必要な取引数を計算できません。"
    if per_day < needed:
        shown = f"1日の取引数は {_per_day(per_day)}で、目安の {_per_day(needed)}"
        if _looks_same(per_day, needed):
            return f"{shown}との差は0.01件未満です。"
        return f"{shown}に {_per_day(needed - per_day)}足りません。"
    return (
        f"1日の取引数は目安の {_per_day(needed)}に届いていますが、勝ちの日の割合は届いていません。"
    )


# {
#   "責務": {"_looks_same": "現在と必要な取引数の差が、表示では分からないか調べる"},
#   "処理": ["2つの表示が同じか、差の表示が0ならTrue"],
#   "引数": {"per_day": "現在の数", "needed": "必要な数"},
#   "戻り値": {"same": "分からない場合はTrue"}
# }
def _looks_same(per_day: float, needed: float) -> bool:
    return _per_day(per_day) == _per_day(needed) or _per_day(needed - per_day) == _per_day(0)


# {
#   "責務": {"_gap": "勝ちの日の割合の、下限までの不足を表示する列の関数を作る"},
#   "処理": ["下限を指定して列の関数を作る"],
#   "引数": {"target": "下限の割合"},
#   "戻り値": {"cell": "成績から表示の文字を作る関数"}
# }
def _gap(target: float) -> Callable[[Mapping[str, Any]], str]:
    # {
    #   "責務": {"cell": "1つの欄の文字を作る"},
    #   "処理": ["割合がなければ横棒、下限以上なら不足なし、他は差をポイントで表示する"],
    #   "引数": {"summary": "期間の成績"},
    #   "戻り値": {"text": "表示の文字"}
    # }
    def cell(summary: Mapping[str, Any]) -> str:
        ratio = summary.get("win_day_ratio")
        if ratio is None:
            return _NONE
        if _reached(summary, target):
            return "不足なし"
        return f"{(target - ratio) * 100:.2f}ポイント"

    return cell


# {
#   "責務": {"_needed": "下限に必要な1日の取引数の目安を表示する列の関数を作る"},
#   "処理": ["下限を指定して列の関数を作る"],
#   "引数": {"target": "下限の割合"},
#   "戻り値": {"cell": "成績から表示の文字を作る関数"}
# }
def _needed(target: float) -> Callable[[Mapping[str, Any]], str]:
    # {
    #   "責務": {"cell": "1つの欄の文字を作る"},
    #   "処理": [
    #     "下限に届いた期間は不足なしにする",
    #     "値があれば表示する",
    #     "値がなく取引ごとの平均が0以下なら、届かないと表示する。他は横棒にする"
    #   ],
    #   "引数": {"summary": "期間の成績"},
    #   "戻り値": {"text": "表示の文字"}
    # }
    def cell(summary: Mapping[str, Any]) -> str:
        if _reached(summary, target):
            return "不足なし"
        needed, e = summary.get("needed_trades_per_day"), summary.get("e")
        if needed is not None:
            return _per_day(needed)
        return "取引数を増やしても届きません" if e is not None and e <= 0 else _NONE

    return cell


# {
#   "責務": {"_lacking": "目安に足りない1日の取引数を表示する列の関数を作る"},
#   "処理": ["下限を指定して列の関数を作る"],
#   "引数": {"target": "下限の割合"},
#   "戻り値": {"cell": "成績から表示の文字を作る関数"}
# }
def _lacking(target: float) -> Callable[[Mapping[str, Any]], str]:
    # {
    #   "責務": {"cell": "1つの欄の文字を作る"},
    #   "処理": [
    #     "下限に届いた期間は不足なしにする",
    #     "値がそろわなければ横棒、目安以上なら不足なし、他は差を表示する",
    #     "差が表示の桁より小さい場合は、0.01件未満にする"
    #   ],
    #   "引数": {"summary": "期間の成績"},
    #   "戻り値": {"text": "表示の文字"}
    # }
    def cell(summary: Mapping[str, Any]) -> str:
        if _reached(summary, target):
            return "不足なし"
        per_day, needed = summary.get("trades_per_day"), summary.get("needed_trades_per_day")
        if per_day is None or needed is None:
            return _NONE
        if per_day >= needed:
            return "不足なし"
        if _looks_same(per_day, needed):
            return "0.01件未満"
        return _per_day(needed - per_day)

    return cell


# {
#   "責務": {"_short_rows": "足りない値の表の項目を作る"},
#   "処理": ["下限の割合を見出しと列の関数に使う"],
#   "引数": {"target": "下限の割合"},
#   "戻り値": {"items": "(項目の名前, 成績から表示の文字を作る関数)の一覧"}
# }
def _short_rows(target: float) -> tuple[_Column, ...]:
    percent = _percent(target)
    return (
        ("勝ちの日の割合", _value(_share, "win_day_ratio")),
        (f"{percent}までの不足", _gap(target)),
        ("取引ごとの平均 e", _value(_yen, "e")),
        ("取引ごとのぶれ s", _value(_size, "s")),
        ("1日の取引数 N", _value(_per_day, "trades_per_day")),
        (f"{percent}に必要な N の目安", _needed(target)),
        ("1日に足りない取引数の目安", _lacking(target)),
    )


# {
#   "責務": {"_limit_fill": "指値の約定の割合を、約定した数と置いた数と合わせて表示する"},
#   "処理": ["置いていなければ指値なし、記録がなければ横棒、他は割合と数を表示する"],
#   "引数": {"summary": "期間の成績"},
#   "戻り値": {"text": "表示の文字"}
# }
def _limit_fill(summary: Mapping[str, Any]) -> str:
    placed, filled = summary.get("placed_limits"), summary.get("filled_limits")
    ratio = summary.get("limit_fill_ratio")
    if placed == 0:
        return "指値なし"
    if placed is None or filled is None or ratio is None:
        return _NONE
    return f"{_share(ratio)}(約定{_count(filled)} / 置いた数{_count(placed)})"


# {
#   "責務": {"_sized": "取引額が指定の決め方で決まった割合を表示する列の関数を作る"},
#   "処理": ["決め方を指定して、列の関数を作る"],
#   "引数": {"key": "riskかlimits"},
#   "戻り値": {"cell": "成績から表示の文字を作る関数"},
#   "補足": ["約定しなかった指値の注文も数えます"]
# }
def _sized(key: str) -> Callable[[Mapping[str, Any]], str]:
    # {
    #   "責務": {"cell": "1つの欄の文字を作る"},
    #   "処理": [
    #     "損失の見込みと上限の件数の合計に対する割合と、件数を表示する。件数がなければ横棒"
    #   ],
    #   "引数": {"summary": "期間の成績"},
    #   "戻り値": {"text": "表示の文字"}
    # }
    def cell(summary: Mapping[str, Any]) -> str:
        count = _get(summary, "sized_by", key)
        total = sum(_get(summary, "sized_by", name) or 0 for name in ("risk", "limits"))
        if count is None or not total:
            return _NONE
        return f"{_share(count / total)}({_count(count)}件)"

    return cell


# {
#   "責務": {"_contents": "選んだ版ごとの条件と、取引数と損益への寄与の表を作る"},
#   "処理": [
#     "選んだ版がなければ、ないことを表示する",
#     "版ごとに、期間ごとの寄与を加える。寄与の記録に版がない期間は、取引なしにする"
#   ],
#   "引数": {"record": "組み合わせの試行"},
#   "戻り値": {"html": "表"}
# }
def _contents(record: Mapping[str, Any]) -> str:
    chosen = record.get("chosen")
    if not chosen:
        return "<p>組み合わせの中身: 選んだ版がありません</p>"
    rows = []
    for item in chosen:
        parts = {}
        for key, *_ in _PERIODS:
            contribution = _get(record, key, "contribution")
            if contribution is not None:
                empty = {"trades": 0, "pnl_yen": 0.0}
                parts[key] = contribution.get(item.get("version"), empty)
        rows.append(dict(item) | {"parts": parts})
    return _table("組み合わせの中身", _CONTENT_COLUMNS, rows)


# {
#   "責務": {"_take_profit": "利益確定の幅を表示する"},
#   "処理": ["0はなし、他はATRの倍率にする"],
#   "引数": {"value": "ATRの倍率"},
#   "戻り値": {"text": "表示の文字"}
# }
def _take_profit(value: float) -> str:
    return f"ATRの{value:g}倍" if value else "なし"


# {
#   "責務": {"_stages": "学習した銘柄、時間幅、取得元ごとの、段階と理由の表を作る"},
#   "処理": [
#     "学習の試行を、銘柄、時間幅、取得元ごとに分ける",
#     "最新の組み合わせの試行の候補の行を、同じ組に分ける",
#     "組ごとに1行を作り、取引の段階の行を先に並べる"
#   ],
#   "引数": {"records": "記録した順の試行", "latest": "最新の組み合わせの試行。なければNone"},
#   "戻り値": {"html": "説明と表"}
# }
def _stages(records: Sequence[Mapping[str, Any]], latest: Mapping[str, Any] | None) -> str:
    trained: dict[tuple, list[Mapping[str, Any]]] = {}
    for record in records:
        if record.get("kind") == "train":
            trained.setdefault(_stage_key(record), []).append(record)
    judged: dict[tuple, list[Mapping[str, Any]]] = {}
    for row in (latest or {}).get("candidates") or ():
        judged.setdefault(_stage_key(row), []).append(row)
    rows = [_stage_row(trials, judged.get(key, []), latest) for key, trials in trained.items()]
    rows.sort(key=lambda row: row["段階"] != "取引")
    return "\n".join(
        (
            "<p>「取引」は、組み合わせの最新の試行が確かめる期間の全体の基準に合格した場合の、"
            "選ばれた版がある行です。不合格か判定がない場合は、全部「研究」です。"
            "「研究」は記録と予想を続けます。実際の注文は送りません。</p>",
            "<p>理由と版の値は、行の中で条件に最も近い版のものです。版の取引数と1件の平均損益は、"
            "選ぶ期間を、成行、利益確定なし、取引額の割合が上限の同じ条件で模擬した値です。</p>",
            _table("銘柄の段階と理由", _STAGE_COLUMNS, rows),
        )
    )


# {
#   "責務": {"_stage_key": "試行か候補の行の、銘柄、時間幅、取得元の組を返す"},
#   "処理": ["3つの値を取り出す"],
#   "引数": {"item": "試行か候補の行"},
#   "戻り値": {"key": "(銘柄, 時間幅, 取得元)"}
# }
def _stage_key(item: Mapping[str, Any]) -> tuple[Any, Any, Any]:
    return item.get("symbol"), item.get("horizon_min"), item.get("source")


# {
#   "責務": {"_stage_row": "1つの銘柄、時間幅、取得元の、段階と理由の行を作る"},
#   "処理": [
#     "候補の版がなければ、研究にして、判定していない理由を書く",
#     "版ごとに理由を調べ、条件に最も近い版を代表にする",
#     "条件の近さが同じ版は、1件の平均損益が大きい版を代表にする",
#     "全体の基準に合格した試行で代表が選ばれた版なら取引、他は研究にする",
#     "条件に近い順に、同じ理由の版の数を数える"
#   ],
#   "引数": {
#     "trials": "組の学習の試行", "rows": "組の候補の行",
#     "latest": "最新の組み合わせの試行。なければNone"
#   },
#   "戻り値": {"row": "表の行。値がない欄は含めない"}
# }
def _stage_row(
    trials: Sequence[Mapping[str, Any]],
    rows: Sequence[Mapping[str, Any]],
    latest: Mapping[str, Any] | None,
) -> dict[str, Any]:
    symbol, horizon, source = _stage_key(trials[0])
    shown: dict[str, Any] = {
        "銘柄": symbol,
        "時間幅(分)": None if horizon is None else horizon_text(horizon),
        "取得元": source,
        "段階": "研究",
        "調べた版の数": len(rows),
    }
    if not rows:
        return shown | {"理由": _unjudged(trials, latest)}
    # 候補の行がある場合は、最新の組み合わせの試行がある
    judged = [(_judge(row, latest or {}), row) for row in rows]
    (rank, reason, _), best = max(judged, key=lambda item: (item[0][0], _mean_yen(item[1])))
    ordered = sorted(judged, key=lambda item: item[0][0], reverse=True)
    counts = Counter(label for (_, _, label), _ in ordered)
    trading = rank == _CHOSEN_RANK and (latest or {}).get("adopted") is True
    return shown | {
        "段階": "取引" if trading else "研究",
        "理由": reason,
        "版": best.get("version"),
        "版の取引数(選ぶ期間)": _value(_count, "select_trades")(best),
        "1件の平均損益(選ぶ期間)": _value(_yen, "mean_trade_yen")(best),
        "版ごとの理由の内訳": " / ".join(f"{label}: {count}版" for label, count in counts.items()),
    }


# {
#   "責務": {"_judge": "候補の版の行から、条件の近さと、段階の理由を決める"},
#   "処理": [
#     "候補にできなかった版は、その理由にする",
#     "組み合わせの試行が失敗していれば、失敗の理由にする",
#     "選ばれた版は、確かめる期間の全体の基準の合格、未達、判定なし、期間が短いことを添える",
#     "他は、満たさない版の条件、候補の版の数の上限、組み合わせで目的を良くしない、",
#     "取引額が0の順で調べる"
#   ],
#   "引数": {"row": "候補の行", "latest": "最新の組み合わせの試行"},
#   "戻り値": ["条件の近さ。大きいほど取引に近い", "理由", "内訳に使う短い理由"]
# }
def _judge(row: Mapping[str, Any], latest: Mapping[str, Any]) -> tuple[int, str, str]:
    if row.get("status") == "rejected":
        label = "候補にできない"
        return 0, f"{label}: {row.get('reason') or _NONE}", label
    if row.get("status") == "excluded":
        # 費用が高い株は、統計と記録は取るが、取引の対象にしない
        label = row.get("reason") or "除外"
        return 0, f"{label}。学習の統計と記録は続けます", label
    if latest.get("status") != "ok":
        label = "最新の組み合わせの試行が失敗しました"
        return 0, f"{label}: {latest.get('reason') or _NONE}", label
    if row.get("chosen"):
        adopted = latest.get("adopted")
        unjudged = latest.get("unjudged")
        if unjudged:
            reason = (
                "組み合わせに選ばれましたが、確かめる期間が短いため、判定できません"
                f"({_short_days(unjudged)})"
            )
        elif adopted is None:
            reason = "組み合わせに選ばれましたが、全体の基準の記録がないため、判定できません"
        elif adopted:
            reason = (
                "組み合わせに選ばれました。確かめる期間の基準は合格です。"
                "最終確認と仮想口座の条件が残っています"
            )
        else:
            reason = "全体の基準に未達のため、実践には進みません(組み合わせに選ばれた版です)"
        return _CHOSEN_RANK, reason, "選ばれた"
    failed = [text for key, text in _CONDITIONS if row.get(key) is False]
    if failed:
        reason = "、".join(failed)
        # 満たさない条件が少ないほど近い
        return len(_CONDITIONS) + 1 - len(failed), reason, reason
    if row.get("reason") == OVER_MAX_CANDIDATES:
        reason = "組み合わせの候補の版の数の上限を超えた"
        return 4, reason, reason
    if row.get("eligible"):
        reason = "組み合わせで目的を良くしない"
        return 4, reason, reason
    if row.get("risk_share") == 0:
        label = "取引額が0"
        return 3, f"{label}(時間帯を除いた取引の平均が0以下か、ぶれを計算できない)", label
    return 0, _NONE, _NONE


# {
#   "責務": {"_unjudged": "候補の版がない組の、判定していない理由を決める"},
#   "処理": [
#     "成功した学習がなければ、最新の失敗の理由にする",
#     "組み合わせの試行がないか失敗していれば、そのことを書く",
#     "他は、最新の組み合わせの試行の対象にないと書く"
#   ],
#   "引数": {"trials": "組の学習の試行", "latest": "最新の組み合わせの試行。なければNone"},
#   "戻り値": {"reason": "理由"}
# }
def _unjudged(trials: Sequence[Mapping[str, Any]], latest: Mapping[str, Any] | None) -> str:
    if not any(trial.get("status") == "ok" for trial in trials):
        return f"学習に成功した試行がありません: {trials[-1].get('reason') or _NONE}"
    if latest is None:
        return "組み合わせの試行がありません"
    if latest.get("status") != "ok":
        return f"最新の組み合わせの試行が失敗しました: {latest.get('reason') or _NONE}"
    return "最新の組み合わせの試行の対象にありません"


# {
#   "責務": {"_mean_yen": "代表の版を比べるための、1件の平均損益を返す"},
#   "処理": ["値がなければ、最も小さい値にする"],
#   "引数": {"row": "候補の行"},
#   "戻り値": {"value": "円"}
# }
def _mean_yen(row: Mapping[str, Any]) -> float:
    value = row.get("mean_trade_yen")
    return float("-inf") if value is None else value


# {
#   "責務": {"_yen": "損益を、符号付きの円の文字にする"},
#   "処理": ["桁の区切りを付けた小数1桁にする"],
#   "引数": {"value": "円"},
#   "戻り値": {"text": "文字"}
# }
def _yen(value: float) -> str:
    return f"{value:+,.1f}円"


# {
#   "責務": {"_size": "ぶれや下落のような、符号のない値を円の文字にする"},
#   "処理": ["桁の区切りを付けた小数1桁にする"],
#   "引数": {"value": "円"},
#   "戻り値": {"text": "文字"}
# }
def _size(value: float) -> str:
    return f"{value:,.1f}円"


# {
#   "責務": {"_amount": "予算や上限の金額を、円の文字にする"},
#   "処理": ["桁の区切りを付けた整数にする"],
#   "引数": {"value": "円"},
#   "戻り値": {"text": "文字"}
# }
def _amount(value: float) -> str:
    return f"{value:,.0f}円"


# {
#   "責務": {"_per_day": "1日の取引数を文字にする"},
#   "処理": ["桁の区切りを付けた小数2桁にする"],
#   "引数": {"value": "件数"},
#   "戻り値": {"text": "文字"}
# }
def _per_day(value: float) -> str:
    return f"{value:,.2f}件"


# {
#   "責務": {"_count": "件数を、桁の区切りを付けた文字にする"},
#   "処理": ["整形する"],
#   "引数": {"value": "件数"},
#   "戻り値": {"text": "文字"}
# }
def _count(value: int) -> str:
    return f"{value:,}"


# {
#   "責務": {"_share": "割合を百分率の文字にする"},
#   "処理": ["小数2桁の百分率にする"],
#   "引数": {"value": "0から1の割合"},
#   "戻り値": {"text": "文字"}
# }
def _share(value: float) -> str:
    return f"{value:.2%}"


# {
#   "責務": {"_rate": "損益の割合を、符号付きの百分率の文字にする"},
#   "処理": ["小数4桁の百分率にする"],
#   "引数": {"value": "損益の割合"},
#   "戻り値": {"text": "文字"}
# }
def _rate(value: float) -> str:
    return f"{value:+.4%}"


# {
#   "責務": {"_interval": "区間の両端を文字にする"},
#   "処理": ["両端を損益の割合の形にしてつなぐ"],
#   "引数": {"value": "(下側, 上側)"},
#   "戻り値": {"text": "文字"}
# }
def _interval(value: Sequence[float]) -> str:
    low, high = value
    return f"{_rate(low)} から {_rate(high)}"


# {
#   "責務": {"_passed": "採用の基準を満たしたかを文字にする"},
#   "処理": ["真偽に応じて言葉を選ぶ"],
#   "引数": {"value": "満たした場合はTrue"},
#   "戻り値": {"text": "文字"}
# }
def _passed(value: bool) -> str:
    return "合格" if value else "不合格"


# {
#   "責務": {"_end_day": "版の日ごとの損益の、端の取引日の日付を表示する列の関数を作る"},
#   "処理": ["指定の位置の取引日の番号を、1970年1月1日からの日数として日付にする"],
#   "引数": {"position": "日ごとの損益の位置。0は最初、-1は最後"},
#   "戻り値": {"cell": "列の関数"},
#   "補足": ["取引日は日本時間7時で区切るので、番号の日付は日本時間の取引日の日付です"]
# }
def _end_day(position: int) -> Callable[[Mapping[str, Any]], str]:
    return _value(
        lambda daily: (date(1970, 1, 1) + timedelta(days=daily[position][0])).isoformat(),
        "results",
        "daily",
        "daily",
    )


# {
#   "責務": {"_kind": "試行の種類の表示を返す"},
#   "処理": ["知っている種類は日本語にする"],
#   "引数": {"record": "試行の内容"},
#   "戻り値": {"text": "表示の文字"}
# }
def _kind(record: Mapping[str, Any]) -> str:
    kind = record.get("kind")
    return _NONE if kind is None else _KINDS.get(kind, str(kind))


# {
#   "責務": {"_status": "試行の状態の表示を返す"},
#   "処理": ["知っている状態は日本語にする"],
#   "引数": {"record": "試行の内容"},
#   "戻り値": {"text": "表示の文字"}
# }
def _status(record: Mapping[str, Any]) -> str:
    status = record.get("status")
    return _NONE if status is None else _STATUSES.get(status, str(status))


# {
#   "責務": {"_period": "評価した期間を日本時間で表示する"},
#   "処理": ["両端がそろえば、日本時間の文字にする"],
#   "引数": {"record": "試行の内容"},
#   "戻り値": {"text": "表示の文字"}
# }
def _period(record: Mapping[str, Any]) -> str:
    start, end = _get(record, "periods", "start_ms"), _get(record, "periods", "end_ms")
    if start is None or end is None:
        return _NONE
    return f"{jst_text(start)} から {jst_text(end)}"


_HORIZON_COLUMN: _Column = ("時間幅(分)", _value(horizon_text, "horizon_min"))
_ID_COLUMNS: tuple[_Column, ...] = (
    ("番号", _field("id")),
    ("銘柄", _field("symbol")),
    _HORIZON_COLUMN,
    ("取得元", _field("source")),
    ("手法", _listed("method", "methods")),
    ("方式", _field("decision")),
    ("品質", _value(lambda value: "参考(基準未満)" if value else "基準内", "reference")),
)
_VERSION_COLUMN: _Column = ("版", _listed("version", "versions"))
_LIST_COLUMNS: tuple[_Column, ...] = (
    ("番号", _field("id")),
    ("記録の日時(UTC)", _field("logged_at")),
    ("種類", _kind),
    ("状態", _status),
    *_ID_COLUMNS[1:],
    ("入力の取得元", _field("input", "source")),
    ("入力の銘柄", _field("input", "symbol")),
    _VERSION_COLUMN,
    ("理由", _field("reason")),
)
# 日ごとの成績のうち、版を合わせた成績にも表示する列
_PERFORMANCE_COLUMNS: tuple[_Column, ...] = (
    ("市場が開いた日の数", _value(_count, "results", "daily", "days")),
    ("勝ちの日の割合", _value(_share, "results", "daily", "win_day_ratio")),
    ("日の平均損益", _value(_rate, "results", "daily", "mean")),
    (
        "日の平均損益の90%の区間(取引がない日を含む)",
        _value(_interval, "results", "daily", "interval"),
    ),
    ("最悪の日", _value(_rate, "results", "daily", "worst")),
    ("損失の日の最長の連続", _value(_count, "results", "daily", "longest_losing_streak")),
)
_DAILY_COLUMNS: tuple[_Column, ...] = (
    *_PERFORMANCE_COLUMNS,
    ("取引した日の割合", _value(_share, "results", "daily", "traded_day_ratio")),
    (
        "基準1: 区間の下限が0より上",
        _value(_passed, "results", "criteria", "interval_low_positive"),
    ),
    ("基準2: 勝ちの日の割合が必要な値以上", _value(_passed, "results", "criteria", "win_days")),
    (
        "基準3: 損益の合計が多数決より上",
        _value(_passed, "results", "criteria", "beats_baseline"),
    ),
    ("関門: 試行数", _value(_count, "results", "guard", "trial_count")),
    (
        "関門1: 試行数で補正した下限が0より上",
        _value(_passed, "results", "criteria", "interval_low_corrected"),
    ),
    ("関門1の値: 補正した下限", _value(_rate, "results", "guard", "values", "corrected_lower")),
    (
        "関門2: 乱数売買の補正した上位を超えた",
        _value(_passed, "results", "criteria", "beats_random"),
    ),
    (
        "関門2の値: 乱数の補正した点",
        _value(_rate, "results", "guard", "values", "random_threshold"),
    ),
    (
        "関門3: プラスの区間が過半数",
        _value(_passed, "results", "criteria", "positive_segments"),
    ),
    (
        "関門3の値: プラスの区間の割合",
        _value(_share, "results", "guard", "values", "positive_segment_share"),
    ),
    ("関門3: 最悪の区間の損失が範囲内", _value(_passed, "results", "criteria", "segment_loss")),
    ("関門3の値: 最悪の区間", _value(_rate, "results", "guard", "values", "worst_segment")),
    (
        "関門3: 上位の日への偏りが範囲内",
        _value(_passed, "results", "criteria", "no_concentration"),
    ),
    (
        "関門3の値: 上位の日の割合",
        _value(_share, "results", "guard", "values", "top_day_share"),
    ),
    (
        "関門4: シャッフル検定を超えた",
        _value(_passed, "results", "criteria", "beats_shuffle"),
    ),
)
_PORTFOLIO_COLUMNS: tuple[_Column, ...] = (
    ("版の数", _value(_count, "versions")),
    *_PERFORMANCE_COLUMNS,
    ("日の損益の累計の最大の下落", _value(_rate, "results", "daily", "max_drawdown")),
    ("費用後の損益の合計", _value(_rate, "results", "daily", "total")),
)
_CHOSEN_COLUMNS: tuple[_Column, ...] = (
    *_ID_COLUMNS,
    _VERSION_COLUMN,
    ("評価の最初の日", _end_day(0)),
    ("評価の最後の日", _end_day(-1)),
    *_PERFORMANCE_COLUMNS,
)
_RESULT_COLUMNS: tuple[_Column, ...] = (
    ("検証の行", _value(_count, "results", "rows")),
    ("方向を出した件数", _value(_count, "results", "direction_count")),
    (f"正解率{_MOVED}", _value(_share, "results", "accuracy")),
    ("取引件数", _value(_count, "results", "trades", "count")),
    ("費用後の損益の合計", _value(_rate, "results", "trades", "total_pnl_rate")),
    (
        "取引日あたりの平均損益の90%の区間",
        _value(_interval, "results", "trades", "daily_interval"),
    ),
    ("取引があった日の数", _value(_count, "results", "trades", "trading_days")),
    ("多数決の取引件数", _value(_count, "results", "baseline", "count")),
    ("多数決の費用後の損益の合計", _value(_rate, "results", "baseline", "total_pnl_rate")),
    (
        "多数決の90%の区間",
        _value(_interval, "results", "baseline", "daily_interval"),
    ),
    (f"多数決の正解率{_MOVED}", _value(_share, "results", "baseline", "accuracy")),
    ("多数決との差", _value(_rate, "results", "difference")),
    # 何もしない場合の損益は0なので、差は模型の合計と同じ
    ("何もしないとの差", _value(_rate, "results", "trades", "total_pnl_rate")),
    ("値幅の範囲に入った割合", _value(_share, "results", "range_coverage")),
    (f"Brier{_MOVED}", _value(lambda value: f"{value:.4f}", "results", "brier")),
    ("勝った取引の割合", _value(_share, "results", "trades", "win_rate")),
    ("取引1件の平均損益", _value(_rate, "results", "trades", "mean_pnl_rate")),
    ("利益と損失の比", _value(lambda v: f"{v:.2f}", "results", "trades", "profit_factor")),
    ("最大の下落", _value(_rate, "results", "trades", "max_drawdown")),
)
_BAND_COLUMNS: tuple[_Column, ...] = (
    ("番号", _field("id")),
    ("種類", _kind),
    ("自信の下端", _value(_share, "band", "low")),
    ("自信の上端", _value(_share, "band", "high")),
    (f"件数{_MOVED}", _value(_count, "band", "count")),
    (f"自信の平均{_MOVED}", _value(_share, "band", "mean_confidence")),
    (f"的中率{_MOVED}", _value(_share, "band", "accuracy")),
)
_EXCLUDED_COLUMNS: tuple[_Column, ...] = (
    ("番号", _field("id")),
    ("種類", _kind),
    ("予測の時刻の数", _value(_count, "excluded", "prediction_times")),
    ("特徴が作れない数", _value(_count, "excluded", "no_features")),
    ("特徴が作れない割合", _value(_share, "excluded", "no_features_ratio")),
    ("特徴の行の数", _value(_count, "excluded", "feature_rows")),
    ("正解が無効な行の数", _value(_count, "excluded", "invalid_labels")),
    ("正解が無効な割合", _value(_share, "excluded", "invalid_labels_ratio")),
    ("分割の数", _value(_count, "folds")),
    ("飛ばした分割", _value(_count, "folds_skipped")),
    (
        "足がなく除いた他の銘柄",
        _value(lambda names: ", ".join(names) or "なし", "excluded_others"),
    ),
)
_NO_CHANGE_COLUMNS: tuple[_Column, ...] = (
    ("番号", _field("id")),
    ("種類", _kind),
    ("合図の数", _value(_count, "results", "no_change", "signals")),
    ("変化なしの数", _value(_count, "results", "no_change", "count")),
    ("変化なしの割合", _value(_share, "results", "no_change", "ratio")),
    ("変化なしの合図の取引件数", _value(_count, "results", "no_change", "trades")),
    ("その費用後の損益の合計", _value(_rate, "results", "no_change", "total_pnl_rate")),
    ("その1件の平均損益", _value(_rate, "results", "no_change", "mean_pnl_rate")),
    ("正解がない合図の数", _value(_count, "results", "no_change", "unlabelled_signals")),
    ("正解がない合図の取引件数", _value(_count, "results", "no_change", "unlabelled_trades")),
    (
        "正解がない合図の費用後の損益の合計",
        _value(_rate, "results", "no_change", "unlabelled_total_pnl_rate"),
    ),
)
_DIFFERENCE_COLUMNS: tuple[_Column, ...] = (
    ("番号", _field("id")),
    ("銘柄", _field("symbol")),
    ("学習の取得元", _field("source")),
    ("入力の取得元", _field("input", "source")),
    ("入力の銘柄", _field("input", "symbol")),
    (
        "終値の差の割合の平均",
        _value(lambda value: f"{value:.4%}", "source_difference", "mean_abs_ratio"),
    ),
    ("重なる分の数", _value(_count, "source_difference", "overlap_minutes")),
)
_LATEST_COLUMNS: tuple[_Column, ...] = (
    ("番号", _field("id")),
    ("記録の日時(UTC)", _field("logged_at")),
    ("状態", _status),
    ("取得元", _value(", ".join, "sources")),
    ("調べた版の数(除いた版を含む)", _value(lambda rows: _count(len(rows)), "candidates")),
    ("選んだ版の数", _value(lambda rows: _count(len(rows)), "chosen")),
    ("試した条件の数", _value(_count, "tried_conditions")),
)
_RULE_COLUMNS: tuple[_Column, ...] = tuple(
    (name, _field(name)) for name in ("基準", "必要な値", "確かめる期間の値", "結果")
)
# 項目を行、期間を列にする表の列
_ITEM_COLUMNS: tuple[_Column, ...] = tuple(
    (name, _field(name)) for name in ("項目", *(period[1] for period in _PERIODS))
)
# 口座の成績の項目
_ACCOUNT_ROWS: tuple[_Column, ...] = (
    ("市場が開いた日の数", _value(_count, "days")),
    ("勝ちの日の割合", _value(_share, "win_day_ratio")),
    ("1日の平均損益", _value(_yen, "mean")),
    (
        "1日の平均損益の90%の区間",
        _value(lambda value: f"{_yen(value[0])} から {_yen(value[1])}", "interval"),
    ),
    ("最悪の日", _value(_yen, "worst")),
    ("負けた日の平均", _value(_yen, "mean_loss_day")),
    ("勝った日の平均", _value(_yen, "mean_win_day")),
    ("損失の日の最長の連続", _value(_count, "longest_losing_streak")),
    ("最大の下落", _value(_size, "max_drawdown")),
    ("損益の合計", _value(_yen, "total")),
    ("取引数", _value(_count, "trades")),
    ("1日の平均の取引数", _value(_per_day, "trades_per_day")),
    ("指値の約定の割合", _limit_fill),
    ("損失の見込みで取引額が決まった割合", _sized("risk")),
    ("上限で取引額が決まった割合", _sized("limits")),
)
_CONTENT_COLUMNS: tuple[_Column, ...] = (
    ("版", _field("version")),
    ("銘柄", _field("symbol")),
    _HORIZON_COLUMN,
    ("取得元", _field("source")),
    ("取引先", _field("venue")),
    ("取引先の銘柄", _field("venue_symbol")),
    ("手法", _field("method")),
    ("方式", _field("decision")),
    ("約定の方式", _value(lambda value: _ENTRIES.get(value, str(value)), "entry")),
    ("利益確定の幅", _value(_take_profit, "take_profit_atr")),
    (
        "除いた時間帯(日本時間の時)",
        _value(lambda hours: ", ".join(str(hour) for hour in hours) or "なし", "excluded_hours"),
    ),
    ("1回の損失の見込みの割合", _value(_share, "risk_share")),
    *(
        column
        for key, name, *_ in _PERIODS
        for column in (
            (f"取引数({name})", _value(_count, "parts", key, "trades")),
            (f"損益への寄与({name})", _value(_yen, "parts", key, "pnl_yen")),
        )
    ),
)
_STAGE_COLUMNS: tuple[_Column, ...] = tuple(
    (name, _field(name))
    for name in (
        "銘柄",
        "時間幅(分)",
        "取得元",
        "段階",
        "理由",
        "版",
        "版の取引数(選ぶ期間)",
        "1件の平均損益(選ぶ期間)",
        "調べた版の数",
        "版ごとの理由の内訳",
    )
)
