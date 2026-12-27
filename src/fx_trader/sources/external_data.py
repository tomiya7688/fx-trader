# {
#   "責務": {"external_data": "為替・金利・リスク・暗号資産の予想の材料になる外部の公開データ(FRED・ECB・CFTC建玉・恐怖と強欲指数・暗号資産・予定表)を取り込み、data/external.sqlite3に保存する"},
#   "補足": [
#     "個人利用で再配布しない前提。正直なUser-Agentを付け、1リクエストごとに0.5秒以上あける",
#     "取り込みは続きから再開できる(保存済みの最終日の次から取る)",
#     "ネットワークを使うのはfetch_textだけ。解析関数は文字列や辞書を受けるので、ネットワークなしで試せる"
#   ]
# }
import argparse
import csv
import http.client
import io
import json
import sqlite3
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Iterable, Sequence
from datetime import UTC, date, datetime, timedelta, timezone
from datetime import time as dtime
from pathlib import Path

USER_AGENT = "fx-trader-research"
# FREDは自前のUser-Agentへ応答が返らず時間切れになる(2026-12-26に再現: 両系列とも60秒×3回の後に失敗)。
# 同じ要求で既定のUser-Agent(urllibの値)は応答するため、FREDへだけこの値を使う。
FRED_USER_AGENT = urllib.request.build_opener().addheaders[0][1]
DEFAULT_DB = Path("data") / "external.sqlite3"
# 1リクエストごとの最小間隔(秒)
MIN_INTERVAL_S = 0.5
_TIMEOUT_S = 60
# 再試行は最大3回(初回を含む)。間隔は2秒、4秒と増やし、上限は10秒
_RETRIES = 3
_RETRY_WAIT_MAX_S = 10.0

# FREDの系列。系列ID: 説明
FRED_SERIES: dict[str, str] = {
    "DFF": "米政策金利(実効FF, 日次)",
    "DFEDTARU": "FF目標金利の上限",
    "DFEDTARL": "FF目標金利の下限",
    "SOFR": "担保付き翌日物金利",
    "DGS3MO": "米国債3か月",
    "DGS2": "米国債2年",
    "DGS5": "米国債5年",
    "DGS10": "米国債10年",
    "DGS30": "米国債30年",
    "T10Y2Y": "米10年-2年のスプレッド",
    "T10Y3M": "米10年-3か月のスプレッド",
    "T5YIE": "米5年の期待インフレ(BEI)",
    "T10YIE": "米10年の期待インフレ(BEI)",
    "T5YIFR": "米5年先5年の期待インフレ",
    "DFII10": "米10年の実質金利(TIPS)",
    "BAMLH0A0HYM2": "米ハイイールド社債のスプレッド",
    "BAMLC0A0CM": "米投資適格社債のスプレッド",
    "DTWEXBGS": "ドル指数(広義, 貿易加重)",
    "VIXCLS": "VIX(株の恐怖指数)",
    "OVXCLS": "原油のボラティリティ指数",
    "STLFSI4": "セントルイス連銀の金融ストレス指数(週次)",
    "NFCI": "シカゴ連銀の金融環境指数(週次)",
    "DEXJPUS": "円ドル(1ドルの円)",
    "DEXUSEU": "ユーロドル",
    "DEXUSUK": "ポンドドル",
    "IRLTLT01JPM156N": "日本の長期金利(月次)",
    "IRSTCI01JPM156N": "日本の短期金利(月次)",
    "IR3TIB01JPM156N": "日本の3か月の金利(月次, ペソ円キャリー)",
    "IR3TIB01MXM156N": "メキシコの3か月の金利(月次, ペソ円キャリー)",
    "IRLTLT01DEM156N": "ドイツの長期金利(月次)",
    "JPNCPIALLMINMEI": "日本の消費者物価(月次)",
    "SP500": "S&P500",
    "NIKKEI225": "日経平均(日次)",
    "WALCL": "FRBの総資産(週次)",
    "DCOILWTICO": "WTI原油",
}

# ECBの為替の参照レート(ユーロ建て)で保存する通貨
ECB_CURRENCIES = ("USD", "JPY", "GBP", "AUD", "CAD", "CHF", "NZD", "CNY")
ECB_FX_URL = "https://www.ecb.europa.eu/stats/eurofxref/eurofxref-hist.csv"
ECB_DATA_API = "https://data-api.ecb.europa.eu/service/data/"
# ECBの政策金利。系列名: データAPIのキー
ECB_RATE_KEYS = {
    "ECB_MRO": "FM/D.U2.EUR.4F.KR.MRR_FR.LEV",
    "ECB_DFR": "FM/D.U2.EUR.4F.KR.DFR.LEV",
    "ECB_MLF": "FM/D.U2.EUR.4F.KR.MLFR.LEV",
}

CFTC_URL = "https://publicreporting.cftc.gov/resource/gpe5-46if.json"
# 建玉を取る先物。コード: 名前
COT_CONTRACTS: dict[str, str] = {
    "097741": "JPY",
    "099741": "EUR",
    "096742": "GBP",
    "232741": "AUD",
    "090741": "CAD",
    "112741": "NZD",
    "092741": "CHF",
    "095741": "MXN",
    "098662": "USD_INDEX",
    "133741": "BTC",
    "133742": "MICRO_BTC",
    "146021": "ETH",
    "240741": "NIKKEI_USD",
}
# CFTCの列名と、保存する列名の対応(主体別の買い・売り・両建て)
_COT_FIELDS = (
    ("open_interest_all", "oi"),
    ("dealer_positions_long_all", "dealer_long"),
    ("dealer_positions_short_all", "dealer_short"),
    ("dealer_positions_spread_all", "dealer_spread"),
    ("asset_mgr_positions_long", "asset_long"),
    ("asset_mgr_positions_short", "asset_short"),
    ("asset_mgr_positions_spread", "asset_spread"),
    ("lev_money_positions_long", "lev_long"),
    ("lev_money_positions_short", "lev_short"),
    ("lev_money_positions_spread", "lev_spread"),
    ("other_rept_positions_long", "other_long"),
    ("other_rept_positions_short", "other_short"),
    ("other_rept_positions_spread", "other_spread"),
    ("nonrept_positions_long_all", "nonrept_long"),
    ("nonrept_positions_short_all", "nonrept_short"),
)
COT_COLUMNS = tuple(name for _, name in _COT_FIELDS)

FNG_URL = "https://api.alternative.me/fng/"
COINBASE_URL = "https://api.exchange.coinbase.com/products/{product}/candles"
COINBASE_PRODUCTS = {"BTC-USD": "2015-07-20", "ETH-USD": "2016-05-18"}
LLAMA_STABLE_URL = "https://stablecoins.llama.fi/stablecoincharts/all"

SOURCES = ("fred", "ecb", "cot", "fng", "events", "crypto")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS series(
  source TEXT NOT NULL, series_id TEXT NOT NULL, date TEXT NOT NULL, value REAL NOT NULL,
  PRIMARY KEY(source, series_id, date));
CREATE TABLE IF NOT EXISTS events(
  kind TEXT NOT NULL, ts_ms INTEGER NOT NULL, label TEXT NOT NULL, source TEXT NOT NULL,
  forecast REAL, actual REAL, previous REAL,
  PRIMARY KEY(kind, ts_ms));
CREATE TABLE IF NOT EXISTS cot(
  code TEXT NOT NULL, name TEXT NOT NULL, date TEXT NOT NULL,
  oi REAL, dealer_long REAL, dealer_short REAL, dealer_spread REAL,
  asset_long REAL, asset_short REAL, asset_spread REAL,
  lev_long REAL, lev_short REAL, lev_spread REAL,
  other_long REAL, other_short REAL, other_spread REAL,
  nonrept_long REAL, nonrept_short REAL,
  PRIMARY KEY(code, date));
"""

_last_request_s = 0.0


# {
#   "責務": {"open_db": "外部データのSQLiteを開き、無ければ表を作る"},
#   "処理": ["親フォルダを作る", "接続して表を作る"],
#   "引数": {"path": "データベースのパス"},
#   "戻り値": {"conn": "接続"},
#   "副作用": {"ファイル": "無ければ作る"}
# }
def open_db(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.executescript(_SCHEMA)
    return conn


# {
#   "責務": {"fetch_text": "URLを取得して本文を返す。間隔を空け、失敗は数回やり直す"},
#   "処理": ["前回の要求から0.5秒あける", "取得先に応じたUser-Agentで取得する(FREDだけ既定のUser-Agent)", "429と5xxと通信の失敗と本文の途中切れは待って再試行する", "UTF-8として読めない本文は再試行せず失敗にする"],
#   "引数": {"url": "取得先", "params": "クエリ"},
#   "戻り値": {"text": "本文(UTF-8)"},
#   "エラー": {"RuntimeError": "再試行しても取れない時、またはUTF-8として読めない時"},
#   "副作用": {"ネットワーク": "1回以上の要求"}
# }
def fetch_text(url: str, params: dict[str, str] | None = None) -> str:
    global _last_request_s
    full = url + ("?" + urllib.parse.urlencode(params) if params else "")
    last_error = "unknown"
    for attempt in range(_RETRIES):
        wait = MIN_INTERVAL_S - (time.monotonic() - _last_request_s)
        if wait > 0:
            time.sleep(wait)
        _last_request_s = time.monotonic()
        agent = (
            FRED_USER_AGENT
            if urllib.parse.urlsplit(url).hostname == "fred.stlouisfed.org"
            else USER_AGENT
        )
        request = urllib.request.Request(full, headers={"User-Agent": agent})
        try:
            with urllib.request.urlopen(request, timeout=_TIMEOUT_S) as response:
                body = response.read()
        except urllib.error.HTTPError as error:
            last_error = f"HTTP {error.code}"
            if error.code not in (429, 500, 502, 503, 504):
                break
        except TimeoutError as error:  # 読み取りの時間切れ(socket.timeout を含む)
            last_error = f"時間切れ({_TIMEOUT_S}秒): {error}"
        except (urllib.error.URLError, OSError, http.client.HTTPException) as error:
            # 本文の途中切れ(IncompleteRead等)もHTTPExceptionで、再試行の対象
            last_error = str(error)
        else:
            try:
                return body.decode("utf-8-sig")
            except UnicodeDecodeError as error:
                # 本文が壊れている時は、同じ要求を繰り返さず失敗にする
                last_error = f"本文がUTF-8ではありません: {error}"
                break
        if attempt + 1 < _RETRIES:  # 最後の回の後は待たない
            time.sleep(min(2.0 * (attempt + 1), _RETRY_WAIT_MAX_S))
    raise RuntimeError(f"取得できません: {url} ({last_error})")


# {
#   "責務": {"_float": "文字列を数値にする。空・欠測・不正はNoneにする"},
#   "引数": {"text": "文字列"},
#   "戻り値": {"value": "数値かNone"}
# }
def _float(text: object) -> float | None:
    try:
        value = float(str(text).strip())
    except ValueError:
        return None
    return value if value == value else None


# {
#   "責務": {"parse_fred_csv": "FREDのCSV(日付,値)を(日付,値)の並びにする。欠測の'.'は除く"},
#   "処理": ["先頭の見出し行を読み飛ばす", "日付が日付の形で値が数の行だけ残す"],
#   "引数": {"text": "CSV本文"},
#   "戻り値": {"rows": "(YYYY-MM-DD, 値)の並び"}
# }
def parse_fred_csv(text: str) -> list[tuple[str, float]]:
    rows: list[tuple[str, float]] = []
    for record in list(csv.reader(io.StringIO(text)))[1:]:
        if len(record) < 2:
            continue
        value = _float(record[1])
        try:
            date.fromisoformat(record[0])
        except ValueError:
            continue
        if value is not None:
            rows.append((record[0], value))
    return rows


# {
#   "責務": {"parse_ecb_fx_csv": "ECBの為替の履歴CSVを(通貨, 日付, 値)にする。壊れた行は除く"},
#   "処理": ["見出しから列を決める", "USDが0.5〜2.5、JPYが50〜250の外の行は壊れた行として除く", "対象通貨の数値だけ残す"],
#   "引数": {"text": "CSV本文", "currencies": "保存する通貨"},
#   "戻り値": {"rows": "(通貨名EURxxx, 日付, 1ユーロの相手通貨)の並び"},
#   "補足": ["取得した実ファイルの先頭に、週末日付の明らかな異常行があったため"]
# }
def parse_ecb_fx_csv(
    text: str, currencies: Sequence[str] = ECB_CURRENCIES
) -> list[tuple[str, str, float]]:
    reader = csv.DictReader(io.StringIO(text))
    rows: list[tuple[str, str, float]] = []
    for record in reader:
        day = (record.get("Date") or "").strip()
        try:
            date.fromisoformat(day)
        except ValueError:
            continue
        usd = _float(record.get("USD", ""))
        jpy = _float(record.get("JPY", ""))
        if usd is not None and not 0.5 <= usd <= 2.5:
            continue
        if jpy is not None and not 50 <= jpy <= 250:
            continue
        for currency in currencies:
            value = _float(record.get(currency, ""))
            if value is not None:
                rows.append((f"EUR{currency}", day, value))
    return rows


# {
#   "責務": {"parse_ecb_api_csv": "ECBデータAPIのCSV(csvdata形式)を(日付, 値)にする"},
#   "処理": ["TIME_PERIODとOBS_VALUEの列を読む", "月次などの日付はその月の1日にする"],
#   "引数": {"text": "CSV本文"},
#   "戻り値": {"rows": "(YYYY-MM-DD, 値)の並び"}
# }
def parse_ecb_api_csv(text: str) -> list[tuple[str, float]]:
    rows: list[tuple[str, float]] = []
    for record in csv.DictReader(io.StringIO(text)):
        period = (record.get("TIME_PERIOD") or "").strip()
        value = _float(record.get("OBS_VALUE", ""))
        if value is None or not period:
            continue
        if len(period) == 7:
            period += "-01"
        try:
            date.fromisoformat(period)
        except ValueError:
            continue
        rows.append((period, value))
    return rows


# {
#   "責務": {"parse_cot_rows": "CFTCのTFF報告のJSON行を、保存する形(コード, 名前, 日付, 各列)にする"},
#   "処理": ["対象コードの行だけ残す", "日付を日部分にする", "主体別の買い・売り・両建てを数値にする"],
#   "引数": {"records": "SocrataのJSON行の並び", "contracts": "コードと名前"},
#   "戻り値": {"rows": "(code, name, date, *COT_COLUMNS)のタプルの並び"}
# }
def parse_cot_rows(
    records: Iterable[dict], contracts: dict[str, str] = COT_CONTRACTS
) -> list[tuple]:
    rows: list[tuple] = []
    for record in records:
        code = str(record.get("cftc_contract_market_code", "")).strip()
        stamp = str(record.get("report_date_as_yyyy_mm_dd", ""))[:10]
        if code not in contracts or len(stamp) != 10:
            continue
        values = tuple(_float(record.get(source, "")) for source, _ in _COT_FIELDS)
        rows.append((code, contracts[code], stamp, *values))
    return rows


# {
#   "責務": {"parse_fng": "恐怖と強欲指数のJSONを(日付, 値)にする"},
#   "処理": ["dataの各要素のtimestamp(UTC秒)を日付にする", "値を数値にする"],
#   "引数": {"payload": "応答のJSON"},
#   "戻り値": {"rows": "(YYYY-MM-DD, 0〜100の値)の並び"}
# }
def parse_fng(payload: dict) -> list[tuple[str, float]]:
    rows: list[tuple[str, float]] = []
    for item in payload.get("data", []) or []:
        value = _float(item.get("value", ""))
        stamp = _float(item.get("timestamp", ""))
        if value is None or stamp is None:
            continue
        rows.append((datetime.fromtimestamp(int(stamp), UTC).date().isoformat(), value))
    return rows


# {
#   "責務": {"parse_coinbase_candles": "Coinbaseの日足[時刻,安値,高値,始値,終値,出来高]を系列の行にする"},
#   "処理": ["時刻(UTC秒)を日付にする", "終値と出来高を別の系列にする"],
#   "引数": {"payload": "応答の配列", "product": "BTC-USDなど"},
#   "戻り値": {"rows": "(系列ID, 日付, 値)の並び"}
# }
def parse_coinbase_candles(payload: list, product: str) -> list[tuple[str, str, float]]:
    rows: list[tuple[str, str, float]] = []
    for candle in payload:
        if not isinstance(candle, list) or len(candle) < 6:
            continue
        day = datetime.fromtimestamp(int(candle[0]), UTC).date().isoformat()
        close = _float(candle[4])
        volume = _float(candle[5])
        if close is not None:
            rows.append((f"{product}_close", day, close))
        if volume is not None:
            rows.append((f"{product}_volume", day, volume))
    return rows


# {
#   "責務": {"parse_llama_stablecoins": "DefiLlamaのステーブルコイン総供給(USD)を(日付, 値)にする"},
#   "引数": {"payload": "応答の配列"},
#   "戻り値": {"rows": "(YYYY-MM-DD, 総供給USD)の並び"}
# }
def parse_llama_stablecoins(payload: list) -> list[tuple[str, float]]:
    rows: list[tuple[str, float]] = []
    for item in payload:
        stamp = _float(item.get("date", ""))
        total = (item.get("totalCirculatingUSD") or {}).get("peggedUSD")
        value = _float(total) if total is not None else None
        if stamp is None or value is None:
            continue
        rows.append((datetime.fromtimestamp(int(stamp), UTC).date().isoformat(), value))
    return rows


# ---- 予定表 ----
# 米雇用統計の公表日(BLS公式のアーカイブのファイル名から読んだ日付)。
# 参照年: 1月〜12月の公表日のMMDD(12月分は翌年)。"-"は公表なし
_NFP = """
2012 0203 0309 0406 0504 0601 0706 0803 0907 1005 1102 1207 0104
2013 0201 0308 0405 0503 0607 0705 0802 0906 1022 1108 1206 0110
2014 0207 0307 0404 0502 0606 0703 0801 0905 1003 1107 1205 0109
2015 0206 0306 0403 0508 0605 0702 0807 0904 1002 1106 1204 0108
2016 0205 0304 0401 0506 0603 0708 0805 0902 1007 1104 1202 0106
2017 0203 0310 0407 0505 0602 0707 0804 0901 1006 1103 1208 0105
2018 0202 0309 0406 0504 0601 0706 0803 0907 1005 1102 1207 0104
2019 0201 0308 0405 0503 0607 0705 0802 0906 1004 1101 1206 0110
2020 0207 0306 0403 0508 0605 0702 0807 0904 1002 1106 1204 0108
2021 0205 0305 0402 0507 0604 0702 0806 0903 1008 1105 1203 0107
2022 0204 0304 0401 0506 0603 0708 0805 0902 1007 1104 1202 0106
2023 0203 0310 0407 0505 0602 0707 0804 0901 1006 1103 1208 0105
2024 0202 0308 0405 0503 0607 0705 0802 0906 1004 1101 1206 0110
2025 0207 0307 0404 0502 0606 0703 0801 0905 1120 - 1216 0109
2026 0211 0306 0403 0508 0605 0702 0807 0904 1002 1106 1204 0108
2027 0205 0305 0402 0507 0604 0702 0806 0903 1008 1105 1203 -
"""
# 米CPIの公表日(同じ形式)
_CPI = """
2012 0217 0316 0413 0515 0614 0717 0815 0914 1016 1115 1214 0116
2013 0221 0315 0416 0516 0618 0716 0815 0917 1030 1120 1217 0116
2014 0220 0318 0415 0515 0617 0722 0819 0917 1022 1120 1217 0116
2015 0226 0324 0417 0522 0618 0717 0819 0916 1015 1117 1215 0120
2016 0219 0316 0414 0517 0616 0715 0816 0916 1018 1117 1215 0118
2017 0215 0315 0414 0512 0614 0714 0811 0914 1013 1115 1213 0112
2018 0214 0313 0411 0510 0612 0712 0810 0913 1011 1114 1212 0111
2019 0213 0312 0410 0510 0612 0711 0813 0912 1010 1113 1211 0114
2020 0213 0311 0410 0512 0610 0714 0812 0911 1013 1112 1210 0113
2021 0210 0310 0413 0512 0610 0713 0811 0914 1013 1110 1210 0112
2022 0210 0310 0412 0511 0610 0713 0810 0913 1013 1110 1213 0112
2023 0214 0314 0412 0510 0613 0712 0810 0913 1012 1114 1212 0111
2024 0213 0312 0410 0515 0612 0711 0814 0911 1010 1113 1211 0115
2025 0212 0312 0410 0513 0611 0715 0812 0911 1024 - 1218 0113
2026 0213 0311 0410 0512 0610 0714 0812 0911 1014 1110 1210 0113
2027 0211 0310 0413 0512 0610 0714 0811 0914 1014 1110 1210 -
"""
# FOMCの決定日(会合の最終日)MMDD。臨時会合と書面投票は含めない。
# 公式: federalreserve.gov の fomccalendars.htm(2021〜) と fomchistorical{年}.htm(2012〜2020)
_FOMC = {
    2012: "0125 0313 0425 0620 0801 0913 1024 1212",
    2013: "0130 0320 0501 0619 0731 0918 1030 1218",
    2014: "0129 0319 0430 0618 0730 0917 1029 1217",
    2015: "0128 0318 0429 0617 0729 0917 1028 1216",
    2016: "0127 0316 0427 0615 0727 0921 1102 1214",
    2017: "0201 0315 0503 0614 0726 0920 1101 1213",
    2018: "0131 0321 0502 0613 0801 0926 1108 1219",
    2019: "0130 0320 0501 0619 0731 0918 1030 1211",
    2020: "0129 0429 0610 0729 0916 1105 1216",
    2021: "0127 0317 0428 0616 0728 0922 1103 1215",
    2022: "0126 0316 0504 0615 0727 0921 1102 1214",
    2023: "0201 0322 0503 0614 0726 0920 1101 1213",
    2024: "0131 0320 0501 0612 0731 0918 1107 1218",
    2025: "0129 0319 0507 0618 0730 0917 1029 1210",
    2026: "0128 0318 0429 0617 0729 0916 1028 1209",
    2027: "0127 0317 0428 0609 0728 0915 1027 1117",
}
# 日銀の金融政策決定会合の決定日(最終日)MMDD。公式: boj.or.jp の会合日程(過去分と2026〜2027年)
# 2027年は公式ページで決定日の明記がなく、2日目を決定日とみなした
_BOJ = {
    2012: "0124 0214 0313 0410 0427 0523 0615 0712 0809 0919 1005 1030 1120 1220",
    2013: "0122 0214 0307 0404 0426 0522 0611 0711 0808 0905 1004 1031 1121 1220",
    2014: "0122 0218 0311 0408 0430 0521 0613 0715 0808 0904 1007 1031 1119 1219",
    2015: "0121 0218 0317 0408 0430 0522 0619 0715 0807 0915 1007 1030 1119 1218",
    2016: "0129 0315 0428 0616 0729 0921 1101 1220",
    2017: "0131 0316 0427 0616 0720 0921 1031 1221",
    2018: "0123 0309 0427 0615 0731 0919 1031 1220",
    2019: "0123 0315 0425 0620 0730 0919 1031 1219",
    2020: "0121 0316 0427 0522 0616 0715 0917 1029 1218",
    2021: "0121 0319 0427 0618 0716 0922 1028 1217",
    2022: "0118 0318 0428 0617 0721 0922 1028 1220",
    2023: "0118 0310 0428 0616 0728 0922 1031 1219",
    2024: "0123 0319 0426 0614 0731 0920 1031 1219",
    2025: "0124 0319 0501 0617 0731 0919 1030 1219",
    2026: "0123 0319 0428 0616 0731 0918 1030 1218",
    2027: "0122 0318 0428 0611 0722 0922 1029 1217",
}
# ECB政策理事会の金融政策の決定日(公式のカレンダーで確認できた分だけ)
_ECB = {
    2015: "0122 0305 0415 0603 0716 0903 1022 1203",
    2026: "1029 1217",
    2027: "0204 0318 0429 0610 0722 0909 1028 1216",
    2028: "0203 0323 0504 0608 0720 0907 1012 1207",
}
# BoEの金融政策委員会の発表日(公式ページで確認できた分だけ)
_BOE = {
    2026: "0205 0319 0430 0618 0730 0917 1105 1217",
    2027: "0204 0318 0429 0617 0729 0916 1104 1216",
}


# {
#   "責務": {"_nth_sunday": "月の中の日曜の日付を返す"},
#   "引数": {"year": "年", "month": "月", "index": "0始まりの番号。-1は最後の日曜"},
#   "戻り値": {"day": "日付"}
# }
def _nth_sunday(year: int, month: int, index: int) -> date:
    first = date(year, month, 1)
    first_sunday = first + timedelta(days=(6 - first.weekday()) % 7)
    sundays = [first_sunday + timedelta(weeks=week) for week in range(5)]
    return [day for day in sundays if day.month == month][index]


# {
#   "責務": {"_us_summer": "米国東部の夏時間の日かを返す"},
#   "処理": ["3月の第2日曜から、11月の第1日曜の前日まで(2007年からの規則)"],
#   "引数": {"day": "現地の日付"},
#   "戻り値": {"summer": "夏時間ならTrue"},
#   "補足": ["切り替えは日曜の未明で、発表の時刻はそれより後なので、日付で判定できます"]
# }
def _us_summer(day: date) -> bool:
    return _nth_sunday(day.year, 3, 1) <= day < _nth_sunday(day.year, 11, 0)


# {
#   "責務": {"_eu_summer": "欧州と英国の夏時間の日かを返す"},
#   "処理": ["3月の最後の日曜から、10月の最後の日曜の前日まで"],
#   "引数": {"day": "現地の日付"},
#   "戻り値": {"summer": "夏時間ならTrue"},
#   "補足": ["切り替えは日曜の未明で、発表の時刻はそれより後なので、日付で判定できます"]
# }
def _eu_summer(day: date) -> bool:
    return _nth_sunday(day.year, 3, -1) <= day < _nth_sunday(day.year, 10, -1)


# 時刻の基準は、(標準時のUTCとの差(時間), 夏時間の判定)。
# Windowsには時差のデータがないため、zoneinfoを使わない
_Zone = tuple[int, Callable[[date], bool] | None]
_NY: _Zone = (-5, _us_summer)
_TOKYO: _Zone = (9, None)
_FRANKFURT: _Zone = (1, _eu_summer)
_LONDON: _Zone = (0, _eu_summer)


# {
#   "責務": {"_ts_ms": "現地の日付と時刻をUTCのエポックミリ秒にする"},
#   "処理": ["夏時間の日は差に1時間を足す"],
#   "引数": {"day": "現地の日付", "at": "現地の時刻", "zone": "時刻の基準"},
#   "戻り値": {"ts_ms": "UTCのエポックミリ秒"}
# }
def _ts_ms(day: date, at: dtime, zone: _Zone) -> int:
    standard, summer = zone
    hours = standard + (1 if summer is not None and summer(day) else 0)
    local = datetime.combine(day, at, tzinfo=timezone(timedelta(hours=hours)))
    return int(local.timestamp() * 1000)


# {
#   "責務": {"_release_dates": "参照年ごとの12個のMMDDの表を、公表日の並びにする"},
#   "処理": ["12月分は翌年にする", "'-'は公表なしとして除く"],
#   "引数": {"table": "表の文字列"},
#   "戻り値": {"dates": "(参照年, 参照月, 公表日)の並び"}
# }
def _release_dates(table: str) -> list[tuple[int, int, date]]:
    result: list[tuple[int, int, date]] = []
    for line in table.strip().splitlines():
        year_text, *tokens = line.split()
        year = int(year_text)
        for month, token in enumerate(tokens, start=1):
            if token == "-":
                continue
            release_year = year + 1 if month == 12 else year
            result.append((year, month, date(release_year, int(token[:2]), int(token[2:]))))
    return result


# {
#   "責務": {"build_events": "公式の日程から、予定表の行(kind, ts_ms, label, source)を作る"},
#   "処理": [
#     "米雇用統計とCPIは8:30 ET",
#     "FOMCは決定日の14:00 ET(声明の公表時刻は年により14:00/14:15/12:30と異なるため名目の時刻)",
#     "日銀は決定日の正午JST(公表は不定で、時刻は名目)",
#     "ECBは14:15(ドイツ時間)、BoEは12:00(ロンドン時間)",
#     "今日より後の行はsourceに予定と付ける"
#   ],
#   "引数": {"today": "今日の日付(予定か実績かの区別に使う)"},
#   "戻り値": {"rows": "(kind, ts_ms, label, source)の並び"},
#   "補足": ["確認できない日付は作らない。ECB・BoEは公式ページで確認できた年だけ。2012年以降の欠けは報告で示す"]
# }
def build_events(today: date | None = None) -> list[tuple[str, int, str, str]]:
    today = today or datetime.now(UTC).date()
    rows: list[tuple[str, int, str, str]] = []

    def tag(day: date, base: str) -> str:
        return base if day <= today else base + " (予定)"

    for kind, table, name, page in (
        (
            "nfp",
            _NFP,
            "米雇用統計",
            "bls.gov/bls/news-release/empsit.htm のアーカイブ(公表日のファイル名)",
        ),
        (
            "us_cpi",
            _CPI,
            "米CPI",
            "bls.gov/bls/news-release/cpi.htm のアーカイブ(公表日のファイル名)",
        ),
    ):
        for year, month, day in _release_dates(table):
            rows.append(
                (
                    kind,
                    _ts_ms(day, dtime(8, 30), _NY),
                    f"{name} {year}-{month:02d}分",
                    tag(day, f"{page}; 8:30 ET"),
                )
            )
    plans = (
        (
            "fomc",
            _FOMC,
            dtime(14, 0),
            _NY,
            "FOMC 決定日",
            "federalreserve.gov fomccalendars.htm / fomchistorical{年}.htm; 声明14:00 ET(名目)",
        ),
        (
            "boj",
            _BOJ,
            dtime(12, 0),
            _TOKYO,
            "日銀 金融政策決定会合 決定日",
            "boj.or.jp 金融政策決定会合の日程ページ; 公表時刻は不定で正午JSTは名目",
        ),
        (
            "ecb",
            _ECB,
            dtime(14, 15),
            _FRANKFURT,
            "ECB 政策理事会 金融政策の決定",
            "ecb.europa.eu 会合カレンダー/報道発表; 14:15 CET/CEST",
        ),
        (
            "boe",
            _BOE,
            dtime(12, 0),
            _LONDON,
            "BoE MPC 発表日",
            "bankofengland.co.uk upcoming-mpc-dates; 12:00 ロンドン時間",
        ),
    )
    for kind, table, at, zone, label, source in plans:
        for year, days in table.items():
            for token in days.split():
                day = date(year, int(token[:2]), int(token[2:]))
                rows.append((kind, _ts_ms(day, at, zone), label, tag(day, source)))
    rows.sort(key=lambda row: (row[1], row[0]))
    return rows


# ---- 保存と取り込み ----


# {
#   "責務": {"_last_date": "系列の保存済みの最終日を返す(続きからの取り込み用)"},
#   "引数": {"conn": "接続", "source": "取得元", "series_id": "系列ID。Noneなら取得元全体"},
#   "戻り値": {"last": "YYYY-MM-DDかNone"}
# }
# {
#   "責務": {"_stale_note": "取得に失敗した系列について、保存済みの最終日と今日からの日数を一行で作る"},
#   "処理": ["保存済みの最終日を読む", "無ければ無しと書く", "今日(UTC)との差の日数を付ける"],
#   "引数": {"conn": "接続", "series_id": "系列ID"},
#   "戻り値": {"note": "表示用の一行"},
#   "補足": ["値は取得に失敗した時点の保存内容。新しい値として扱わないための表示"]
# }
def _stale_note(conn: sqlite3.Connection, series_id: str) -> str:
    last = _last_date(conn, "fred", series_id)
    if not last:
        return "保存済みの値なし"
    age = (datetime.now(UTC).date() - date.fromisoformat(last)).days
    return f"最終日 {last}、今日から{age}日前"


def _last_date(conn: sqlite3.Connection, source: str, series_id: str | None) -> str | None:
    if series_id is None:
        row = conn.execute("SELECT MAX(date) FROM series WHERE source=?", (source,)).fetchone()
    else:
        row = conn.execute(
            "SELECT MAX(date) FROM series WHERE source=? AND series_id=?", (source, series_id)
        ).fetchone()
    return row[0]


# {
#   "責務": {"_save_series": "系列の行を保存する(同じ日は上書き)"},
#   "引数": {"conn": "接続", "source": "取得元", "series_id": "系列ID", "rows": "(日付, 値)の並び"},
#   "戻り値": {"count": "書いた行数"},
#   "副作用": {"DB": "seriesへ書く"}
# }
def _save_series(
    conn: sqlite3.Connection, source: str, series_id: str, rows: Iterable[tuple[str, float]]
) -> int:
    data = [(source, series_id, day, value) for day, value in rows]
    conn.executemany("INSERT OR REPLACE INTO series VALUES (?,?,?,?)", data)
    conn.commit()
    return len(data)


# {
#   "責務": {"ingest_fred": "FREDの系列を続きから取り込む"},
#   "処理": ["系列ごとに保存済みの最終日をcosdにして取得", "解析して保存", "失敗した系列は記録して続ける"],
#   "引数": {"conn": "接続", "series": "取得する系列ID(省略で全部)", "log": "進捗の出力先"},
#   "戻り値": {"failed": "失敗した系列IDの並び"},
#   "副作用": {"ネットワーク": "系列ごとに1要求", "DB": "seriesへ書く"}
# }
def ingest_fred(conn, series: Sequence[str] | None = None, log=print) -> list[str]:
    failed: list[str] = []
    for series_id in series or FRED_SERIES:
        params = {"id": series_id}
        last = _last_date(conn, "fred", series_id)
        if last:
            params["cosd"] = last
        try:
            text = fetch_text("https://fred.stlouisfed.org/graph/fredgraph.csv", params)
            count = _save_series(conn, "fred", series_id, parse_fred_csv(text))
            log(f"fred {series_id}: {count}行")
        except RuntimeError as error:
            failed.append(series_id)
            log(f"fred {series_id}: 失敗 {error}")
            # 失敗した系列は保存済みの値をそのまま使う。最終日を書き、古い値だと分かるようにする
            log(f"fred {series_id}: 前回の値を使います({_stale_note(conn, series_id)})")
    return failed


# {
#   "責務": {"ingest_ecb": "ECBの為替(日次)と政策金利を取り込む"},
#   "処理": ["eurofxref-histを解析して通貨ごとに保存", "政策金利3本と為替の続きをデータAPIから取る"],
#   "引数": {"conn": "接続", "log": "進捗の出力先"},
#   "戻り値": {"failed": "失敗した対象の並び"},
#   "副作用": {"ネットワーク": "12要求", "DB": "seriesへ書く"}
# }
def ingest_ecb(conn, log=print) -> list[str]:
    failed: list[str] = []
    try:
        rows = parse_ecb_fx_csv(fetch_text(ECB_FX_URL))
        grouped: dict[str, list[tuple[str, float]]] = {}
        for series_id, day, value in rows:
            grouped.setdefault(series_id, []).append((day, value))
        for series_id, items in grouped.items():
            _save_series(conn, "ecb", series_id, items)
        log(f"ecb fx: {len(rows)}行 最終日{max((r[1] for r in rows), default='-')}")
    except RuntimeError as error:
        failed.append("fx")
        log(f"ecb fx: 失敗 {error}")
    # 履歴CSVが古いまま配られることがあるため、為替もデータAPIで続きを取る
    rate_keys = dict(ECB_RATE_KEYS)
    for currency in ECB_CURRENCIES:
        rate_keys[f"EUR{currency}"] = f"EXR/D.{currency}.EUR.SP00.A"
    for series_id, key in rate_keys.items():
        params = {"format": "csvdata"}
        last = _last_date(conn, "ecb", series_id)
        if last:
            params["startPeriod"] = last
        try:
            text = fetch_text(ECB_DATA_API + key, params)
            count = _save_series(conn, "ecb", series_id, parse_ecb_api_csv(text))
            log(f"ecb {series_id}: {count}行")
        except RuntimeError as error:
            failed.append(series_id)
            log(f"ecb {series_id}: 失敗 {error}")
    return failed


# {
#   "責務": {"ingest_cot": "CFTCのTFF報告(通貨先物とBTC先物の主体別建玉)を続きから取り込む"},
#   "処理": ["保存済みの最終日より後をSocrataで取得(ページ送り)", "解析してcotへ保存"],
#   "引数": {"conn": "接続", "log": "進捗の出力先"},
#   "戻り値": {"failed": "失敗した対象の並び"},
#   "副作用": {"ネットワーク": "ページごとに1要求", "DB": "cotへ書く"}
# }
def ingest_cot(conn, log=print) -> list[str]:
    codes = ",".join(f"'{code}'" for code in COT_CONTRACTS)
    where = f"cftc_contract_market_code in ({codes})"
    last = conn.execute("SELECT MAX(date) FROM cot").fetchone()[0]
    if last:
        where += f" and report_date_as_yyyy_mm_dd > '{last}T00:00:00.000'"
    offset, total = 0, 0
    marks = ",".join("?" * (3 + len(COT_COLUMNS)))
    try:
        while True:
            text = fetch_text(
                CFTC_URL,
                {
                    "$where": where,
                    "$order": "report_date_as_yyyy_mm_dd,cftc_contract_market_code",
                    "$limit": "5000",
                    "$offset": str(offset),
                },
            )
            records = json.loads(text)
            rows = parse_cot_rows(records)
            conn.executemany(f"INSERT OR REPLACE INTO cot VALUES ({marks})", rows)
            conn.commit()
            total += len(rows)
            if len(records) < 5000:
                break
            offset += 5000
        log(f"cot: {total}行")
        return []
    except (RuntimeError, ValueError) as error:
        log(f"cot: 失敗 {error}")
        return ["cot"]


# {
#   "責務": {"ingest_fng": "暗号資産の恐怖と強欲指数(日次、履歴全部)を取り込む"},
#   "引数": {"conn": "接続", "log": "進捗の出力先"},
#   "戻り値": {"failed": "失敗した対象の並び"},
#   "副作用": {"ネットワーク": "1要求", "DB": "seriesへ書く"}
# }
def ingest_fng(conn, log=print) -> list[str]:
    try:
        payload = json.loads(fetch_text(FNG_URL, {"limit": "0", "format": "json"}))
        count = _save_series(conn, "fng", "crypto_fng", parse_fng(payload))
        log(f"fng: {count}行")
        return []
    except (RuntimeError, ValueError) as error:
        log(f"fng: 失敗 {error}")
        return ["fng"]


# {
#   "責務": {"ingest_crypto": "暗号資産の日足(Coinbase)とステーブルコイン総供給(DefiLlama)を取り込む"},
#   "処理": ["Coinbaseは300本ずつ過去へ向かって取り、保存済みの最終日の手前で止める", "DefiLlamaは全履歴を取る"],
#   "引数": {"conn": "接続", "log": "進捗の出力先"},
#   "戻り値": {"failed": "失敗した対象の並び"},
#   "副作用": {"ネットワーク": "多数", "DB": "seriesへ書く"}
# }
def ingest_crypto(conn, log=print) -> list[str]:
    failed: list[str] = []
    today = datetime.now(UTC).date()
    for product, first in COINBASE_PRODUCTS.items():
        last = _last_date(conn, "coinbase", f"{product}_close")
        floor = date.fromisoformat(last) - timedelta(days=2) if last else date.fromisoformat(first)
        end = today + timedelta(days=1)
        count = 0
        try:
            while end > floor:
                start = max(floor, end - timedelta(days=300))
                text = fetch_text(
                    COINBASE_URL.format(product=product),
                    {
                        "granularity": "86400",
                        "start": f"{start.isoformat()}T00:00:00Z",
                        "end": f"{end.isoformat()}T00:00:00Z",
                    },
                )
                for series_id, day, value in parse_coinbase_candles(json.loads(text), product):
                    count += _save_series(conn, "coinbase", series_id, [(day, value)])
                end = start
            log(f"coinbase {product}: {count}行")
        except (RuntimeError, ValueError) as error:
            failed.append(product)
            log(f"coinbase {product}: 失敗 {error}")
    try:
        # 引数なしは全ステーブルコインの合計
        rows = parse_llama_stablecoins(json.loads(fetch_text(LLAMA_STABLE_URL)))
        log(
            f"llama stablecoin総供給: {_save_series(conn, 'defillama', 'stablecoin_total_usd', rows)}行"
        )
    except (RuntimeError, ValueError) as error:
        failed.append("llama")
        log(f"llama: 失敗 {error}")
    return failed


# {
#   "責務": {"ingest_events": "予定表をeventsへ保存する(予想・実績・前回の列は既存の値を残す)"},
#   "引数": {"conn": "接続", "log": "進捗の出力先"},
#   "戻り値": {"failed": "常に空"},
#   "副作用": {"DB": "eventsへ書く"}
# }
def ingest_events(conn, log=print) -> list[str]:
    rows = build_events()
    conn.executemany(
        "INSERT INTO events(kind, ts_ms, label, source) VALUES (?,?,?,?) "
        "ON CONFLICT(kind, ts_ms) DO UPDATE SET label=excluded.label, source=excluded.source",
        rows,
    )
    conn.commit()
    log(f"events: {len(rows)}行")
    return []


# {
#   "責務": {"main": "コマンドラインから取り込みを実行する"},
#   "処理": ["引数を読む", "指定の取得元を順に取り込む(同時に1件)", "失敗があれば1を返す"],
#   "引数": {"argv": "引数の並び(省略でsys.argv)"},
#   "戻り値": {"code": "終了コード(0成功, 1失敗あり)"},
#   "副作用": {"DB": "data/external.sqlite3へ書く"}
# }
def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m fx_trader.sources.external_data",
        description="外部の公開データ(金利・建玉・予定表など)を取り込みます。続きから再開できます。",
    )
    parser.add_argument(
        "--source",
        action="append",
        choices=(*SOURCES, "all"),
        help="取得元(fred|ecb|cot|fng|events|crypto)。複数指定可。省略でall",
    )
    parser.add_argument(
        "--db", type=Path, default=DEFAULT_DB, help="保存先(既定 data/external.sqlite3)"
    )
    parser.add_argument("--series", help="fredだけ: 系列IDをカンマ区切りで限定")
    args = parser.parse_args(argv)
    chosen = args.source or ["all"]
    names = SOURCES if "all" in chosen else tuple(dict.fromkeys(chosen))
    conn = open_db(args.db)
    failed: list[str] = []
    for name in names:
        if name == "fred":
            only = args.series.split(",") if args.series else None
            failed += ingest_fred(conn, only)
        else:
            failed += {
                "ecb": ingest_ecb,
                "cot": ingest_cot,
                "fng": ingest_fng,
                "events": ingest_events,
                "crypto": ingest_crypto,
            }[name](conn)
    conn.close()
    if failed:
        print("失敗: " + ", ".join(failed), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
