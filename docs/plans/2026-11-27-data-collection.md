# 実装計画1: データ収集と保存

## 要約

- 目的: 現在の価格の記録を始め、2年分の過去データをそろえて品質を確認します。
- 状態: 実施中（コードは実装済み。取り込みの完了と2日以上の記録は確認中）
- 最終確認日: 2026-11-27
- 親ページ: [設計書の目次](../README.md)
- 関連機能・ADR: [データ収集](../features/data-collection.md)、[開発の進め方](../roadmap.md)

実行する担当は、`superpowers:subagent-driven-development` か `superpowers:executing-plans` を使います。進み具合はチェック欄に記録します。

**構成:** 取得元ごとの読み取り部品が、共通のデータ型へ変換します。保存はSQLiteの1ファイルです。常駐の記録と、過去データの取り込みは、同じ保存部品を使います。

**使う技術:** Python 3.14、標準ライブラリ、websockets 17.4、pytest 9.2.0、ruff 0.17.6です。

**仕様:** [データ収集](../features/data-collection.md)と[業者とデータの調査](../architecture/research.md)です。

## 範囲

- 対象: 取得、取り込み、保存、品質の確認、基本の統計です。
- 対象外: 予測、仮想口座、状態の画面、注文、非公開API、APIキーです。次の計画で扱います。

## 全体の条件

- 認証が不要な公開APIだけを使います。User-Agentは `fx-trader` です。個人の情報は送りません。
- 価格と数量は `Decimal` で扱い、SQLiteには文字列で保存します。`float` を経由しません。
- 日時は、UTCのエポックミリ秒の整数で保存します。日本時間は `timezone(timedelta(hours=9))` です。
- 時刻の基準が確認できないデータは、取り込みません。
- 欠けた期間は、推測で埋めません。
- 足は、終了した分（`start_ms + 60000 <= now_ms`）だけを保存します。全部の取得元で同じです。
- 迷った場合は、保存や取り込みをせず、理由を記録します。
- 呼び出し間隔は、GMOコインが1秒以上、bitFlyerの履歴が1.5秒以上、現在価格が取得元と銘柄の組ごとに5秒です。
- 作るクラスと関数には、コメントルール（`E:/projects/templates/comment-rules/COMMENT_RULES.md`、リポジトリの外）の日本語JSONコメントを付けます。
- 依存ライブラリとキャッシュは、Eドライブに置きます。
- Gitは使っていないため、commitはしません。各作業の区切りは `pwsh scripts/check.ps1` の終了コード0です。

## 公式資料の確認状況

2026-11-27にCodexで調べました。主担当は一次ページを直接確認していません。次の項目は未確認のため、作業7の `probe` で実データから確かめます。

| 未確認の項目 | 確かめ方 |
| --- | --- |
| `GBP_JPY`、`AUD_JPY`、`EUR_USD` の銘柄名 | FXの現在価格に含まれるか |
| GMOコインの暗号資産4銘柄の足と現在価格の応答 | 前の営業日の足と現在価格が返るか |
| bitFlyerの約定時刻がUTCか | 最新の約定と現在時刻の差が600秒以内か |
| bitFlyerの約定の1回の最大件数 | 返った最小の番号で次を取り、件数に頼らない |
| GMOコインのREST公開APIの呼び出し上限 | 1秒以上の間隔を守り、429なら待つ |
| FXの週末の開始と終了の時刻 | 品質レポートの欠けの一覧で見直す |

実装中に変えた内容は、[データ収集](../features/data-collection.md)の操作の説明と、コードを正とします。

## 確認したい入力と失敗

1. 取得した足に、まだ終わっていない1分が含まれる場合は保存しません（作業5）。
2. 取り込みが途中で止まっても、再開後に抜けができません（作業4と5）。
3. 通信が切れる、または無言になる場合は、接続し直します。欠けは埋めません（作業6）。
4. 約定の時刻が日本時間で届くなど、基準が違う場合は取り込みません（作業4）。
5. 壊れた応答やファイルは、一部だけ保存せず、理由を記録します（作業4、5、9）。

## ファイルの構成

| ファイル | 責務 |
| --- | --- |
| `pyproject.toml`、`scripts/check.ps1`、`scripts/setup.ps1` | 依存、整形、テスト |
| `config/default.toml`、`src/fx_trader/config.py` | 設定の読み込み |
| `src/fx_trader/models.py` | 共通のデータ型 |
| `src/fx_trader/storage.py` | SQLiteへの保存 |
| `src/fx_trader/http.py` | 呼び出し間隔と再試行 |
| `src/fx_trader/sources/bitflyer.py`、`sources/gmo.py`、`sources/histdata.py` | 取得元ごとの変換 |
| `src/fx_trader/backfill.py` | 過去データの取り込み |
| `src/fx_trader/bars.py`、`recorder.py` | 1分足の作成と常駐の記録 |
| `src/fx_trader/market_hours.py`、`quality.py`、`stats.py` | 品質と統計 |
| `src/fx_trader/probe.py`、`reconcile.py`、`cli.py` | 実データの確認、毎日の照合、操作 |

テストは `tests/test_<部品名>.py` に置きます。

## 作業1: 土台と設定

**Files:**

- Create: `pyproject.toml`、`.gitignore`、`config/default.toml`
- Create: `scripts/setup.ps1`、`scripts/check.ps1`
- Create: `src/fx_trader/__init__.py`、`src/fx_trader/config.py`
- Modify: `AGENTS.md`
- Test: `tests/test_config.py`

**Produces:** `load_config(path: Path) -> Config` と `ConfigError(Exception)` です。`Config` は凍結したdataclassで、項目名は次の設定と同じです。

```toml
db_path = "data/fx_trader.sqlite3"
gmo_fx_symbols = ["USD_JPY", "EUR_JPY", "GBP_JPY", "AUD_JPY", "EUR_USD"]
gmo_crypto_symbols = ["BTC", "ETH", "BTC_JPY", "ETH_JPY"]  # 前の2つは現物、後の2つは証拠金取引
bitflyer_products = ["BTC_JPY", "ETH_JPY", "FX_BTC_JPY"]
gmo_crypto_poll_s = 5.0
bitflyer_poll_s = 5.0
quote_min_interval_ms = 1000
history_days = 800
required_days = 730
max_missing_ratio = 0.01
jump_ratio = 0.05
fx_holidays = ["01-01", "12-25"]
```

- [ ] `test_loads_default` を書きます。`db_path == Path("data/fx_trader.sqlite3")`、`"BTC" in gmo_crypto_symbols`、`required_days == 730` を確認します。
- [ ] `test_rejects_invalid` を書きます。項目の欠け、`bitflyer_poll_s = 1.0`、`gmo_crypto_poll_s = 1.0`、`max_missing_ratio = 1.5` で `ConfigError` になることを確認します。5秒未満の間隔は拒否します。
- [ ] `setup.ps1` は `.venv` を作り、`PIP_CACHE_DIR=.cache/pip-cache` で `pip install -e .[dev]` を実行します。依存は全体の条件の版に固定します。
- [ ] `check.ps1` は `ruff format --check .`、`ruff check .`、`python -m pytest -q` を順に実行し、最初の失敗の終了コードで終わります。
- [ ] `.gitignore` には `.venv/` と `data/` を書きます。`AGENTS.md` の整形とテストの行を、2つのスクリプトへのリンクにします。
- [ ] 設定の読み込みを `tomllib` で実装し、`pwsh scripts/setup.ps1` と `pwsh scripts/check.ps1` が終了コード0になることを確認します。

## 作業2: データ型と保存

**Files:** Create `src/fx_trader/models.py`、`src/fx_trader/storage.py`。Test `tests/test_storage.py`。

**Produces:**

```python
ORIGIN_RANK = {"quote": 1, "file": 2, "execution": 3, "broker": 4}
Quote(source: str, symbol: str, ts_ms: int, bid: Decimal, ask: Decimal)
Bar(source: str, symbol: str, start_ms: int, price_type: str,
    open: Decimal, high: Decimal, low: Decimal, close: Decimal,
    origin: str, volume: Decimal | None = None)
Execution(source: str, symbol: str, exec_id: int, ts_ms: int, price: Decimal, size: Decimal)
to_ms(value: datetime) -> int          # タイムゾーンなしは ValueError

class Store:                           # 引数は path: Path。with文で閉じる
    insert_quotes(quotes: list[Quote]) -> int
    upsert_bars(bars: list[Bar]) -> int
    save_executions(rows: list[Execution], checkpoint_key: str, state: dict) -> int
    bars(source, symbol, price_type, start_ms, end_ms) -> list[Bar]
    iter_bars(source, symbol, price_type, start_ms, end_ms) -> Iterator[Bar]   # 開始日時の昇順
    executions(source, symbol, start_ms, end_ms) -> list[Execution]
    load_checkpoint(key: str) -> dict | None
    save_checkpoint(key: str, state: dict) -> None
    log_import(source, symbol, period: str, count: int, result: str) -> None
```

型は作成時に検査し、違反は `ValueError` です。価格は有限の正の数、`bid <= ask`、`high` は4値の最大、`low` は最小です。範囲の指定は `start_ms` 以上 `end_ms` 未満です。

- [ ] `test_same_bar_is_stored_once` は、同じ足を2回入れて1件になることを確認します。
- [ ] `test_origin_priority` は、`broker` の足を `quote` の足で上書きできず、逆はできることを確認します。
- [ ] `test_decimal_round_trip` は、`Decimal("137.644")` が同じ値で読めることを確認します。
- [ ] `test_invalid_values` は、`bid > ask`、価格0、`NaN`、`high < close`、タイムゾーンなしの日時が `ValueError` になることを確認します。
- [ ] `test_executions_and_checkpoint_are_atomic` は、保存の途中で例外を起こし、約定と状態の両方が残らないことを確認します。
- [ ] 主キーは、足が（取得元、銘柄、足の長さ、開始日時、価格の種類）、気配が（取得元、銘柄、日時）、約定が（取得元、銘柄、番号）です。足の長さは `1m` です。主キーが同じ気配と約定は無視します。足は、優先が同じか高い場合に上書きします。
- [ ] 実装します。接続時に `journal_mode=WAL` と `busy_timeout=5000` を設定します。`pwsh scripts/check.ps1` を通します。

## 作業3: 呼び出し間隔と再試行

**Files:** Create `src/fx_trader/http.py`。Test `tests/test_http.py`。

**Produces:**

```python
class RateLimiter:   # RateLimiter(min_interval_s, clock=time.monotonic, sleep=time.sleep)
    wait() -> None
class HttpStatusError(Exception):   # status: int
class FetchError(Exception)
get_json(url: str, params: dict[str, str], *, limiter: RateLimiter,
         opener=urllib.request.urlopen, retries: int = 3, sleep=time.sleep) -> object
```

- [ ] `test_limiter_waits` は、偽の時計で2回呼び、2回目の待ちが `min_interval_s` になることを確認します。
- [ ] `test_retries_then_succeeds` は、`URLError` と429の後に成功し、待ちが2秒、4秒であることを確認します。
- [ ] `test_gives_up` は、500が続くと `FetchError`、400は再試行せず `HttpStatusError` になることを確認します。
- [ ] `test_broken_json_and_decimal` は、壊れたJSONが `FetchError`、`31690.5` が `Decimal` になることを確認します。送るUser-Agentは `fx-trader` です。
- [ ] 実装します。時間切れは10秒です。接続の失敗、429、500番台は、2秒、4秒、8秒の順で再試行します。確認を通します。

## 作業4: bitFlyerの価格と約定履歴

**Files:** Create `src/fx_trader/sources/__init__.py`、`sources/bitflyer.py`、`src/fx_trader/backfill.py`。Test `tests/test_bitflyer.py`。

**Consumes:** 作業2のデータ型と `Store`、作業3の `get_json` です。

**Produces:**

```python
class SourceError(Exception)       # sources/__init__.py
parse_utc(text: str) -> int        # ゾーンなしはUTC
parse_ticker(payload: object) -> Quote | None        # state が RUNNING 以外は None
parse_executions(payload: object, symbol: str) -> list[Execution]
fetch_ticker(product: str, limiter) -> Quote | None
fetch_executions(product: str, before: int | None, limiter) -> list[Execution]   # count=500
executions_to_bars(rows: list[Execution]) -> list[Bar]   # price_type="trade", origin="execution"
class TimeBasisError(Exception)    # backfill.py
backfill_executions(fetch_page: Callable[[str, int | None], list[Execution]],
                    store: Store, symbol: str, now_ms: int) -> int
rebuild_execution_bars(store: Store, symbol: str, now_ms: int) -> int
```

取得元の名前は `bitflyer`、基準のURLは `https://api.bitflyer.com/v1/` です。

見本1は、公式の掲載値から必要な項目を抜き出したものです。

```json
{"product_code":"BTC_JPY","state":"RUNNING","timestamp":"2015-07-08T02:50:59.97","best_bid":30000,"best_ask":36640}
```

- [ ] `test_parse_ticker` は、下の見本1から `bid == Decimal("30000")` とUTCの時刻を確認します。
- [ ] `test_parse_executions` は、公式の見本 `{"id":39287,"price":31690,"size":27.04,"exec_date":"2015-07-08T02:43:34.823"}` を確認します。項目の欠けた要素が混ざると、全体が `SourceError` です。
- [ ] `test_time_basis` は、最新の約定が現在から9時間ずれる場合に `TimeBasisError` となり、何も保存されないことを確認します。
- [ ] `test_resume_after_failure` は、3ページ目で例外を起こして再実行し、全番号が1件ずつそろうことを確認します。
- [ ] `test_catch_up_new_rows` は、完了後に増えた約定が、抜けなく追加されることを確認します。
- [ ] `test_stops_at_31_days` は、31日より古い約定を保存せず終了し、400の応答でも正常に終わることを確認します。
- [ ] `test_bars` は、同じ分の3約定から始値、高値、安値、終値、数量を確認します。作り直しでは、最も古い分と現在の分を除きます。未完了の区間がある間は作りません。
- [ ] 足の作り直しは、メモリを抑えるため、約定をUTCの0時で区切って1日分ずつ読み込みます。
- [ ] 除くのは、日の区切りに関係なく、全体で最も古い分と現在の分だけです。
- [ ] 取り込みは次の手順で実装します。確認を通します。

```text
key = "bitflyer_exec:" + symbol
state = 保存した状態、なければ {"top": null, "segments": []}
head = fetch_page(symbol, None)。空なら終了
head の最新の時刻と now_ms の差が600秒を超えれば TimeBasisError
top がなければ segments に {"before": head の最小番号, "stop": 0} を追加
head の最小番号が top より大きければ {"before": head の最小番号, "stop": top} を追加
top = head の最新番号。head と state を save_executions で同時に保存
segments を順に処理:
  page = fetch_page(symbol, before)。HttpStatusError の 400 は空とみなす
  keep = 31日以内で、番号が stop より大きい要素
  page が空、または keep が page より少なければ、この区間は完了
  before = page の最小番号。完了した区間は削除
  keep と state を save_executions で同時に保存
```

## 作業5: GMOコインの価格と足

**Files:** Create `src/fx_trader/sources/gmo.py`。Modify `src/fx_trader/backfill.py`。Test `tests/test_gmo.py`。

**Produces:**

```python
FX_BASE = "https://forex-api.coin.z.com/public"
CRYPTO_BASE = "https://api.coin.z.com/public"
FX_WS_URL = "wss://forex-api.coin.z.com/ws/public/v1"
FX_FIRST_DATE = date(2023, 10, 28); CRYPTO_FIRST_DATE = date(2021, 4, 15)
business_date(ts_ms: int) -> date       # 日本時間6時で切り替わる日付
parse_klines(payload, *, source: str, symbol: str, price_type: str) -> list[Bar]
parse_ws_ticker(message: str) -> Quote | None
fetch_fx_klines(symbol: str, price_type: str, day: date, limiter) -> list[Bar]       # BID か ASK
fetch_crypto_klines(symbol: str, day: date, limiter) -> list[Bar]   # price_type="trade"
parse_crypto_tickers(payload: object, symbols: Sequence[str]) -> list[Quote]
fetch_crypto_tickers(symbols: Sequence[str], limiter) -> list[Quote]   # 1回の呼び出しで全銘柄
KlineBackfillResult(days: int, bars: int, errors: list[str])
backfill_klines(fetch_day: Callable[[date], list[Bar]], store: Store, *, key: str,
                start: date, end: date, now_ms: int, force: bool = False) -> KlineBackfillResult
```

取得元の名前は `gmo_fx` と `gmo_crypto` です。query は `symbol`、`interval=1min`、`date=YYYYMMDD` で、FXだけ `priceType` を加えます。

見本2は公式の掲載値、見本3は項目の構成を示す例です。

```json
{"status":0,"data":[{"openTime":"1618588800000","open":"141.365","high":"141.368","low":"141.360","close":"141.362"}]}
{"channel":"ticker","ask":"150.01","bid":"150.00","symbol":"USD_JPY","timestamp":"2023-10-28T12:34:56.789Z","status":"OPEN"}
```

- [ ] `test_business_date` は、UTCの2026-11-26 20:59:59が11月26日、21:00:00が11月27日になることを確認します。
- [ ] `test_parse_klines` は、下の見本2の値を確認します。
- [ ] `test_error_responses` は、`status` が0以外、`data` が配列でない、値の欠けで `SourceError` になることを確認します。
- [ ] `test_ws_ticker` は、下の見本3を確認します。`status` が `CLOSE` なら `None` です。
- [ ] `test_crypto_tickers` は、`symbol`、`ask`、`bid`、`timestamp` を持つ `BTC` と `BTC_JPY` が別の銘柄になることを確認します。
- [ ] 暗号資産の現在価格は `GET /v1/ticker` です。応答の形は未確認のため、作業7の `probe` で確かめます。
- [ ] `test_skips_unfinished_minute` は、`start_ms + 60000 > now_ms` の足が保存されないことを確認します。
- [ ] `test_resume` は、完了した日を再取得せず、失敗した日と当日の営業日は次回も取得することを確認します。空の応答の日は完了です。
- [ ] `test_stops_after_errors` は、10日続けて失敗すると中断することを確認します。開始日は、各取得元の最初の日より前にしません。
- [ ] 実装します。完了した日は `Store` の状態に記録し、日ごとの結果は `log_import` に残します。確認を通します。

## 作業6: 1分足の作成と常駐の記録

**Files:** Create `src/fx_trader/bars.py`、`src/fx_trader/recorder.py`。Test `tests/test_recorder.py`。

**Produces:**

```python
class MinuteBarBuilder:
    add(quote: Quote) -> list[Bar]     # 分が進んだ時に、前の分の bid と ask の足を返す
class QuoteSink:                       # QuoteSink(store, min_interval_ms)
    accept(quote: Quote) -> None
async record_stream(connect, symbols: Sequence[str], sink: QuoteSink, stop: asyncio.Event, *,
                    recv_timeout_s: float = 60.0, subscribe_interval_s: float = 1.1,
                    sleep=asyncio.sleep) -> None
async poll_tickers(fetch: Callable[[], list[Quote]], sink: QuoteSink, stop: asyncio.Event, *,
                   interval_s: float, sleep=asyncio.sleep) -> None   # 取得元ごとに1つ動かす
```

`connect()` は非同期のcontext managerを返し、接続は `send(str)` と `recv() -> str` を持ちます。

- [ ] `test_minute_bars` は、00:00:10、00:00:50、00:01:05の気配で、00:00の2本の足が1回だけ返ることを確認します。
- [ ] `test_late_quote` は、前の分の気配が足を変えないことを確認します。同じ分の古い気配は、高値と安値だけに反映します。
- [ ] `test_sink_thins_quotes` は、1秒に3件届いても気配の保存が1件で、足には3件とも反映することを確認します。
- [ ] `test_reconnects` は、切断と無言の時間切れで接続し直し、購読を送り直すことを確認します。待ちは1秒から倍にし、60秒を上限にします。受信できたら1秒へ戻します。
- [ ] `test_bad_message_continues` は、壊れた1件を記録して続けることを確認します。保存の失敗は、例外のまま終了します。
- [ ] `test_gap_not_filled` は、5分空いた後に、間の足を作らないことを確認します。
- [ ] `test_poll_continues` は、1回の取得が失敗しても、次の回で記録を続けることを確認します。
- [ ] bitFlyerの `fetch` は銘柄ごとに取得し、1銘柄の失敗を記録して残りを返します。
- [ ] 購読は `{"command":"subscribe","channel":"ticker","symbol":...}` です。pingへの応答は websockets の既定の動作を使います。実装し、確認を通します。

## 作業7: 実データの確認と記録の開始

**Files:** Create `src/fx_trader/probe.py`、`src/fx_trader/cli.py`、`src/fx_trader/__main__.py`、`scripts/start-recorder.ps1`。Modify `docs/architecture/research.md`。Test `tests/test_cli.py`。

**Produces:** `python -m fx_trader [--config PATH] <command>` です。この作業では `probe`、`record`、`backfill-bitflyer` を作ります。`probe --json` は `ProbeResult(name: str, ok: bool, detail: str)` の一覧を出します。

- [ ] `test_probe_reports_missing_symbol` は、応答に `GBP_JPY` がない偽の取得で、その項目が `ok=False`、終了コード1になることを確認します。
- [ ] `test_backfill_lock` は、約定の取り込みが実行中なら、2つ目が終了コード2になることを確認します。`data/backfill.lock` を使います。
- [ ] 毎日の照合は、このロックを取れない場合、約定の取り込みだけを飛ばして記録します。
- [ ] `run_probe(config: Config, get, now_ms: int) -> list[ProbeResult]` を作ります。`get` は `url` と `params` を受ける関数です。
- [ ] `test_single_recorder` は、記録を2つ同時に起動すると、2つ目が終了コード2になることを確認します。`data/recorder.lock` を `msvcrt.locking` で排他します。
- [ ] `probe` は、公式資料の確認状況の表にある銘柄名と時刻を実データで確かめ、応答の見本を `data/samples/` に保存します。
- [ ] `record` は、FXの受信、bitFlyerの取得、GMOコインの暗号資産の取得を同時に動かします。
- [ ] 60秒以上届かない銘柄は、`data/logs/` の日ごとのログに記録します。
- [ ] `probe` を実データで実行します。失敗した項目は、公式の仕様を調べて設定か変換を直します。結果を調査資料に記録します。
- [ ] `start-recorder.ps1` で記録を開始し、10分後に全銘柄の気配と1分足があることを確認します。市場が閉じる時間は、開いた後に確認します。
- [ ] `backfill-bitflyer` を実行し、3銘柄の31日分を取り込みます。時間がかかるため、バックグラウンドで実行します。
- [ ] Windowsの自動起動の登録と、スリープの設定は、利用者に確認してから行います。確認を通します。

## 作業8: 市場の時間と品質の確認

**Files:** Create `src/fx_trader/market_hours.py`、`src/fx_trader/quality.py`。Modify `cli.py`。Test `tests/test_quality.py`。

**Produces:**

```python
is_open(source: str, ts_ms: int, fx_holidays: Sequence[str]) -> bool
QualityReport(expected: int, present: int, missing_ratio: float,
              gaps: list[tuple[int, int]], jumps: list[int],
              eligible: bool, reasons: list[str])
assess(bars: Iterable[Bar], *, source: str, end_ms: int, required_days: int,
       max_missing_ratio: float, jump_ratio: float,
       fx_holidays: Sequence[str]) -> QualityReport
```

休みは日本時間で次のとおりです。`gmo_fx` と `histdata` は土曜5時から月曜7時までと、指定の休日です（未確認の初期値）。`gmo_crypto` は土曜9時から11時、`bitflyer` は毎日4時から4時10分です。

- [ ] `test_market_hours` は、金曜2026-11-27の23時が開、土曜5時が閉、月曜7時が開であることを確認します。`bitflyer` は4時5分が閉、4時10分が開です。
- [ ] `test_missing_ratio` は、`required_days=1` の開場1440分で、15分の欠けが対象外、14分の欠けが対象になることを確認します。
- [ ] `test_short_history` は、最も古い足が期間の開始より7日を超えて遅い場合に、期間不足の理由が出ることを確認します。足が0件でも例外にしません。
- [ ] `test_jumps` は、終値が前の足から5%を超えて動いた時刻を列挙することを確認します。
- [ ] 判定の期間は、終了の時刻から `required_days` 日前までです。FXは買値と売値の両方が対象の場合だけ、銘柄を対象にします。
- [ ] `quality` コマンドを実装します。銘柄ごとの結果と理由、欠けの一覧、売値が買値を下回る足を、`data/reports/` にCSVで出します。確認を通します。

## 作業9: 過去データの取り込み

**Files:** Create `src/fx_trader/sources/histdata.py`。Modify `cli.py`。Test `tests/test_histdata.py`。

**Produces:** `parse_m1_line(line: str, symbol: str) -> Bar` と `import_file(store: Store, path: Path) -> int` です。取得元は `histdata`、価格の種類は `bid`、`origin` は `file` です。

- [ ] `test_parse_line` は、`20120201 000000;1.30630;1.30640;1.30617;1.30622;0` がUTCの2012-02-01 05:00になることを確認します。時刻はUTC-5で固定です。
- [ ] `test_symbol_from_name` は、`DAT_ASCII_EURUSD_M1_201202.csv` が `EUR_USD` になることを確認します。名前の形が違うと `SourceError` です。
- [ ] `test_broken_file` は、壊れた行があると、行番号を含む `SourceError` で1件も保存しないことを確認します。
- [ ] `backfill` コマンドを実装します。`history_days` 日前からのGMOコインの足を取り込みます。`import-histdata PATH` コマンドも実装し、確認を通します。
- [ ] `backfill` をバックグラウンドで実行します。FXは約1万回の呼び出しで、3時間以上かかる見込みです。完了後に `quality` で対象の銘柄を確認します。
- [ ] 2年分はGMOコインでそろうため、HistData.comのファイルの入手は急ぎません。入手は利用者が行います。

## 作業10: 統計、毎日の照合、仕上げ

**Files:** Create `src/fx_trader/stats.py`、`src/fx_trader/reconcile.py`。Modify `cli.py`、`docs/features/data-collection.md`、`docs/roadmap.md`。Test `tests/test_stats.py`。

**Produces:**

```python
HourlyStat(hour_jst: int, count: int, mean_abs_change: Decimal,
           spread_median: Decimal | None, spread_p90: Decimal | None)
hourly_stats(bid: Iterable[Bar], ask: Iterable[Bar]) -> list[HourlyStat]   # 昇順で渡す
next_reconcile_ms(now_ms: int) -> int      # 次の日本時間7時10分
reconcile(config: Config, store: Store, get, now_ms: int, days: int = 3) -> list[str]   # 失敗の一覧
```

- [ ] `test_hourly_stats` は、同じ時の差が1から10の10件で、中央値が5、90%の値が9になることを確認します（順位による方法）。
- [ ] `test_trade_only` は、買値と売値がない銘柄で `ask=[]` を渡し、スプレッドが `None` になることを確認します。時刻が合わない足は、差の計算に使いません。
- [ ] `test_next_reconcile` は、日本時間7時9分なら当日、7時10分なら翌日になることを確認します。
- [ ] `test_reconcile_continues` は、1銘柄の失敗があっても残りを照合し、失敗の一覧に入ることを確認します。
- [ ] 照合は、直近3日の足を `force=True` で取り直し、bitFlyerの約定を追加して足を作り直します。`record` は毎日1回、別のスレッドと別の接続で実行します。
- [ ] 照合の後に、品質のレポートと統計を `data/reports/` に出します。
- [ ] `stats` と `reconcile` コマンドを実装します。設計書とコードの違いを直し、操作の一覧を設計書に追記します。
- [ ] `pwsh scripts/check.ps1` と設計書の検査を通します。レビュー手順（`E:/projects/REVIEW_OPERATIONS.md`、リポジトリの外）に従ってレビューし、指摘の対応を記録します。

## 完了の確認

- 記録が2日以上続き、再起動の後も再開できます。
- 銘柄ごとに、対象か、対象外の理由が `quality` で分かります。
- 注文を送るコードと、非公開APIの呼び出しはありません。
