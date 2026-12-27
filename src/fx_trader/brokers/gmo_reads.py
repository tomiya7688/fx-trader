# {
#   "責務": {"gmo_reads": "GMOコインの残高、建玉、有効注文を読み、日本語の表示の行にする"},
#   "補足": [
#     "項目と応答の形は二次情報で、実応答では未確認です(docs/features/gmo-fx-adapter.md)",
#     "欠落、型違い、形の違いは「読めない」にし、推測しません。0件は空の一覧がある時だけです",
#     "Balance などの記録の型には変換しません。実口座の運転の門は未実装のままにします"
#   ]
# }
import re
from collections.abc import Mapping, Sequence
from decimal import Decimal, InvalidOperation

from fx_trader.brokers.gmo_fx import GmoFxClient
from fx_trader.trading.broker import BrokerError

UNREADABLE = "読めない"
# 1回の一覧の上限(公式の既定と最大)。ここまで返ったら続きがあり得る
PAGE_LIMIT = 100
# 通信の失敗がこの回数続いたら、残りの銘柄は照会しない
_MAX_FAILURES = 3
# 表示してよい文字列の形。改行や制御文字を画面に出さない
_TEXT_FORM = re.compile(r"[A-Za-z0-9_.:+\-]{1,64}")

# 項目は(応答の名前, 表示の名前, 種類)。種類の末尾の?は、応答になくてよい項目
type Fields = tuple[tuple[str, str, str], ...]

_POSITION_HEAD: Fields = (
    ("positionId", "建玉ID", "int"),
    ("symbol", "銘柄", "text"),
    ("side", "売買", "text"),
    ("size", "数量", "amount"),
)
_POSITION_TAIL: Fields = (
    ("price", "建値", "amount"),
    ("lossGain", "評価損益", "amount"),
)
_ORDER_HEAD: Fields = (
    ("rootOrderId", "親注文ID", "int"),
    ("orderId", "注文ID", "int"),
    ("clientOrderId", "客側の番号", "text?"),
    ("symbol", "銘柄", "text"),
    ("side", "売買", "text"),
    ("orderType", "注文の区分", "text"),
    ("executionType", "執行の種類", "text"),
    ("settleType", "新規か決済", "text"),
    ("size", "数量", "amount"),
)

FX_ASSET: Fields = (
    ("equity", "純資産額", "amount"),
    ("availableAmount", "取引余力", "amount"),
    ("balance", "現金残高", "amount"),
    ("estimatedTradeFee", "見込みの手数料", "amount"),
    ("margin", "拘束証拠金", "amount"),
    ("marginRatio", "証拠金維持率", "amount"),
    ("positionLossGain", "評価損益", "amount"),
    ("totalSwap", "未実現スワップ", "amount"),
    ("transferableAmount", "振替可能額", "amount"),
)
FX_POSITION: Fields = (
    *_POSITION_HEAD,
    ("orderedSize", "発注中の数量", "amount"),
    *_POSITION_TAIL,
    ("totalSwap", "累計スワップ", "amount"),
    ("timestamp", "約定日時", "text"),
)
FX_ORDER: Fields = (
    *_ORDER_HEAD,
    ("price", "価格", "amount"),
    ("status", "状態", "text"),
    ("expiry", "有効期限", "text"),
    ("timestamp", "注文日時", "text"),
)
CRYPTO_MARGIN: Fields = (
    ("actualProfitLoss", "時価評価総額", "amount"),
    ("availableAmount", "取引余力", "amount"),
    ("availableAmountForSpot", "現物の取引余力", "amount"),
    ("cryptoShortfallStatus", "不足の状態", "text"),
    ("margin", "拘束証拠金", "amount"),
    ("marginCallStatus", "追証の状態", "text"),
    ("marginRatio", "証拠金維持率", "amount"),
    ("profitLoss", "評価損益", "amount"),
    ("transferableAmount", "振替可能額", "amount"),
)
CRYPTO_ASSET: Fields = (
    ("symbol", "通貨", "text"),
    ("amount", "残高", "amount"),
    ("available", "利用可能", "amount"),
    # 公式の応答例では、日本円の行にこの項目がない
    ("withdrawable", "出金可能", "amount?"),
    ("conversionRate", "円の換算レート", "amount"),
)
# 暗号資産の公式の項目名は orderdSize (eがない)
CRYPTO_POSITION: Fields = (
    *_POSITION_HEAD,
    ("orderdSize", "発注中の数量", "amount"),
    *_POSITION_TAIL,
    ("leverage", "レバレッジ", "amount"),
    ("losscutPrice", "ロスカット価格", "amount"),
    ("timestamp", "約定日時", "text"),
)
CRYPTO_ORDER: Fields = (
    *_ORDER_HEAD,
    ("executedSize", "約定済みの数量", "amount"),
    ("price", "価格", "amount"),
    ("losscutPrice", "ロスカット価格", "amount"),
    ("status", "状態", "text"),
    ("timeInForce", "執行数量の条件", "text"),
    ("timestamp", "注文日時", "text"),
)


# {
#   "責務": {"Report": "表示の行と、全部読めたかを集める"},
#   "フィールド": {"lines": "表示の行", "complete": "読めないものがなければTrue"}
# }
class Report:
    # {
    #   "責務": {"__init__": "空の表示を作る"},
    #   "処理": ["行と印を初期化する"],
    #   "引数": {},
    #   "戻り値": []
    # }
    def __init__(self) -> None:
        self.lines: list[str] = []
        self.complete = True

    # {
    #   "責務": {"fail": "読めない行を足して、全部読めていない印を付ける"},
    #   "処理": ["行を足し、印を下ろす"],
    #   "引数": {"line": "表示の行"},
    #   "戻り値": []
    # }
    def fail(self, line: str) -> None:
        self.lines.append(line)
        self.complete = False


# {
#   "責務": {"_value": "1つの項目を、種類に合えば文字列にする"},
#   "処理": ["整数はint、金額は有限の数の文字列、他は決めた形の文字列だけを通す"],
#   "引数": {"value": "応答の値", "kind": "int、amount、text"},
#   "戻り値": {"text": "表示する値。合わなければNone"}
# }
def _value(value: object, kind: str) -> str | None:
    if kind == "int":
        return str(value) if type(value) is int else None
    if not isinstance(value, str) or not _TEXT_FORM.fullmatch(value):
        return None
    if kind == "amount":
        try:
            number = Decimal(value)
        except InvalidOperation:
            return None
        return value if number.is_finite() else None
    return value


# {
#   "責務": {"_cells": "1件の応答を、項目ごとの(表示の名前, 値)にする"},
#   "処理": ["ない項目と合わない項目は読めないにする。任意の項目がない場合は応答にないにする"],
#   "引数": {"report": "読めない印を付ける先", "row": "応答の1件", "fields": "項目の表"},
#   "戻り値": {"cells": "組の一覧"}
# }
def _cells(report: Report, row: Mapping[str, object], fields: Fields) -> list[tuple[str, str]]:
    cells = []
    for name, label, kind in fields:
        optional = kind.endswith("?")
        if name not in row and optional:
            cells.append((label, "応答にない"))
            continue
        text = _value(row.get(name), kind.rstrip("?"))
        if text is None:
            report.complete = False
            text = UNREADABLE
        cells.append((label, text))
    return cells


# {
#   "責務": {"_single": "1件だけの応答(残高、余力)を表示する"},
#   "処理": ["読み、形を調べ、項目を1行ずつ足す"],
#   "引数": {
#     "report": "表示の先", "title": "見出し", "client": "接続", "path": "パス",
#     "fields": "項目の表", "in_array": "dataが1件だけの配列ならTrue"
#   },
#   "戻り値": []
# }
def _single(
    report: Report, title: str, client: GmoFxClient, path: str, fields: Fields, in_array: bool
) -> None:
    try:
        data = client.read(path)
    except (BrokerError, ValueError) as error:
        report.fail(f"{title}: {UNREADABLE}({error})")
        return
    if in_array:
        data = data[0] if isinstance(data, list) and len(data) == 1 else None
    if not isinstance(data, dict):
        report.fail(f"{title}: {UNREADABLE}(応答の形が違います)")
        return
    report.lines.append(f"{title}:")
    report.lines.extend(f"  {label}: {text}" for label, text in _cells(report, data, fields))


# {
#   "責務": {"_rows": "一覧の表示の行を足す"},
#   "処理": ["1件を1行にする。辞書でない件は読めないにする"],
#   "引数": {"report": "表示の先", "rows": "応答の一覧", "fields": "項目の表"},
#   "戻り値": []
# }
def _rows(report: Report, rows: Sequence[object], fields: Fields) -> None:
    for row in rows:
        if not isinstance(row, dict):
            report.fail(f"  - {UNREADABLE}(1件の形が違います)")
            continue
        cells = " / ".join(f"{label} {text}" for label, text in _cells(report, row, fields))
        report.lines.append(f"  - {cells}")


# {
#   "責務": {"_list_of": "応答の data.list を取り出す"},
#   "処理": ["dataが辞書で、listが配列の時だけ返す"],
#   "引数": {"data": "応答のdata"},
#   "戻り値": {"rows": "一覧。なければNone"}
# }
def _list_of(data: object) -> list[object] | None:
    rows = data.get("list") if isinstance(data, dict) else None
    return rows if isinstance(rows, list) else None


_NO_LIST = "応答に一覧がありません。0件の形は未確認なので、0件とは断定しません"


# {
#   "責務": {"_fx_list": "FXの建玉か有効注文の一覧を表示する"},
#   "処理": ["読み、件数と各件を足す。上限まで返ったら続きの可能性を示す"],
#   "引数": {
#     "report": "表示の先", "title": "見出し", "client": "接続", "path": "パス",
#     "fields": "項目の表"
#   },
#   "戻り値": []
# }
def _fx_list(report: Report, title: str, client: GmoFxClient, path: str, fields: Fields) -> None:
    try:
        data = client.read(path)
    except (BrokerError, ValueError) as error:
        report.fail(f"{title}: {UNREADABLE}({error})")
        return
    rows = _list_of(data)
    if rows is None:
        report.fail(f"{title}: {UNREADABLE}({_NO_LIST})")
        return
    report.lines.append(f"{title}: {len(rows)}件")
    _rows(report, rows, fields)
    if len(rows) >= PAGE_LIMIT:
        report.lines.append(f"  {PAGE_LIMIT}件以上の可能性があります。続きは読んでいません。")


# {
#   "責務": {"_crypto_list": "銘柄ごとの照会が必要な暗号資産の一覧をまとめて表示する"},
#   "処理": [
#     "銘柄ごとに読む。通信の失敗が続いたら残りは照会しない",
#     "読めた件と、読めない銘柄、照会していない銘柄を表示する"
#   ],
#   "引数": {
#     "report": "表示の先", "title": "見出し", "client": "接続", "path": "パス",
#     "fields": "項目の表", "symbols": "照会する銘柄"
#   },
#   "戻り値": []
# }
def _crypto_list(
    report: Report,
    title: str,
    client: GmoFxClient,
    path: str,
    fields: Fields,
    symbols: Sequence[str],
) -> None:
    found: list[object] = []
    notes: list[str] = []
    no_list: list[str] = []
    full: list[str] = []
    skipped: Sequence[str] = ()
    answered = 0
    failures = 0
    for index, symbol in enumerate(symbols):
        try:
            data = client.read(path, {"symbol": symbol})
        except (BrokerError, ValueError) as error:
            notes.append(f"  {symbol}: {UNREADABLE}({error})")
            failures += 1
            if failures >= _MAX_FAILURES:
                skipped = symbols[index + 1 :]
                break
            continue
        failures = 0
        rows = _list_of(data)
        if rows is None:
            no_list.append(symbol)
            continue
        answered += 1
        found.extend(rows)
        if len(rows) >= PAGE_LIMIT:
            full.append(symbol)
    complete = answered == len(symbols) and answered > 0
    if complete:
        report.lines.append(f"{title}: {len(found)}件(照会した銘柄 {answered}個)")
    else:
        report.fail(f"{title}: 一部か全部が{UNREADABLE}(読めた分 {len(found)}件)")
    _rows(report, found, fields)
    report.lines.extend(notes)
    if no_list:
        report.lines.append(f"  {'、'.join(no_list)}: {UNREADABLE}({_NO_LIST})")
    if skipped:
        report.lines.append(f"  失敗が続いたため、照会していない銘柄: {'、'.join(skipped)}")
    if full:
        report.lines.append(f"  {'、'.join(full)}: {PAGE_LIMIT}件以上の可能性があります。")


# {
#   "責務": {"read_fx": "FXの残高、建玉、有効注文を読んで表示の行にする"},
#   "処理": ["3つの読み取りを順に行う"],
#   "引数": {"client": "FXの接続"},
#   "戻り値": {"report": "表示の行と、全部読めたか"}
# }
def read_fx(client: GmoFxClient) -> Report:
    report = Report()
    _single(report, "残高", client, "/v1/account/assets", FX_ASSET, in_array=True)
    _fx_list(report, "建玉", client, "/v1/openPositions", FX_POSITION)
    _fx_list(report, "注文一覧", client, "/v1/activeOrders", FX_ORDER)
    return report


# {
#   "責務": {"read_crypto": "暗号資産の余力、残高、建玉、有効注文を読んで表示の行にする"},
#   "処理": [
#     "余力と残高を読む",
#     "建玉はレバレッジ取引(_JPY)の銘柄、注文は全銘柄を照会する"
#   ],
#   "引数": {"client": "暗号資産の接続", "symbols": "照会する銘柄"},
#   "戻り値": {"report": "表示の行と、全部読めたか"}
# }
def read_crypto(client: GmoFxClient, symbols: Sequence[str]) -> Report:
    report = Report()
    _single(report, "資産余力", client, "/v1/account/margin", CRYPTO_MARGIN, in_array=False)
    title = "資産残高"
    try:
        data = client.read("/v1/account/assets")
    except (BrokerError, ValueError) as error:
        report.fail(f"{title}: {UNREADABLE}({error})")
    else:
        if isinstance(data, list):
            report.lines.append(f"{title}: {len(data)}件")
            _rows(report, data, CRYPTO_ASSET)
        else:
            report.fail(f"{title}: {UNREADABLE}(応答の形が違います)")
    margin_symbols = [s for s in symbols if s.endswith("_JPY")]
    _crypto_list(report, "建玉", client, "/v1/openPositions", CRYPTO_POSITION, margin_symbols)
    _crypto_list(report, "注文一覧", client, "/v1/activeOrders", CRYPTO_ORDER, symbols)
    return report
