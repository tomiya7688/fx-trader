# 板と約定の記録の実装計画

> **実装担当向け:** `superpowers:subagent-driven-development` で、作業を順に実装します。各作業はテストを先に書きます。

## 要約

- 目的: GMOコインの暗号資産とbitFlyerの全銘柄の板と約定を、10秒ごとの1行にして保存します。
- 状態: 完了（2026-11-28）
- 最終確認日: 2026-11-28
- 設計: [板と約定の記録](../features/market-microstructure.md)

**構成:** `sources/book_feeds.py` が配信の通知を共通の出来事にします。`book.py` が板の状態と10秒の集計を持ちます。`book_storage.py` が別のSQLiteに保存します。`book_recorder.py` が接続を受け持ち、コマンド `record-book` が起動します。

**使う技術:** Python 3.14、asyncio、websockets、sqlite3、pytest、ruff。部品は追加しません。

## 全体の条件

- 区切りは、自分の受信した時刻(UTC)の10秒です。
  - 行の時刻は区切りの終わりです。取引所の時刻では区切りません。区切りの時点で手元になかった情報を、混ぜないためです。
- 板がそろわない銘柄、区切りの終わりで板が30秒以上古い銘柄、最良の買値が最良の売値以上の板は、行を作りません。
- 接続が切れた時の区切りは捨てます。接続し直した後は、新しい板を受け取るまで行を作りません。
- 終わった区切りの行を保存するのは、区切りの終わり以後も同じ取得元から受信できた場合です。
  - 後の受信がない区切りは捨てます。
- 推測で埋めません。
- 注文は送りません。鍵は使いません。利用者名などを送りません(User-Agentは `fx-trader`)。
- テストはネットワークと `data/` を使いません。
- コメントは日本語のJSON風コメントを宣言の直前に書きます(`../templates/comment-rules/COMMENT_RULES.md`)。
- gitのリポジトリではないため、コミットはしません。
- 確認は、次の3つを `.venv/Scripts/python.exe` で実行します。`pwsh scripts/check.ps1` は実行しません。
  - `-m ruff format --check .`
  - `-m ruff check .`
  - `-m pytest --basetemp=.pytest-tmp/fx_pytest_book -p no:cacheprovider`

## 実際の配信の形(2026-11-28に受信して確認)

GMOコイン `wss://api.coin.z.com/ws/public/v1`

```json
{"command": "subscribe", "channel": "orderbooks", "symbol": "BTC"}
{"command": "subscribe", "channel": "trades", "symbol": "BTC", "option": "TAKER_ONLY"}
{"channel": "orderbooks", "symbol": "BTC", "timestamp": "2026-11-28T02:19:20.486Z", "grouping": "1", "asks": [{"price": "9618306", "size": "0.00104"}], "bids": [{"price": "9616160", "size": "0.01"}]}
{"channel": "trades", "symbol": "BTC", "price": "9613881", "side": "BUY", "size": "0.01", "timestamp": "2026-11-28T02:19:30.679Z"}
```

- 板は毎回全体(上位30段)です。売りは安い順、買いは高い順です。並びは信じず、値で選びます。
- `TAKER_ONLY` を指定しないと、同じ約定が買いと売りの2回届きます。必ず指定します。
- 購読は1件ずつ、送る前に1.1秒空けます。失敗の応答は `{"error": "..."}` の形です。

bitFlyer `wss://ws.lightstream.bitflyer.com/json-rpc`

```json
{"method": "subscribe", "params": {"channel": "lightning_board_snapshot_BTC_JPY"}}
{"jsonrpc": "2.0", "method": "channelMessage", "params": {"channel": "lightning_board_snapshot_BTC_JPY", "message": {"mid_price": 9606642.0, "bids": [{"price": 9604756.0, "size": 0.00503165}], "asks": [{"price": 9608528.0, "size": 0.001377}]}}}
{"jsonrpc": "2.0", "method": "channelMessage", "params": {"channel": "lightning_board_BTC_JPY", "message": {"mid_price": 9606325.0, "bids": [], "asks": [{"price": 9627768.0, "size": 0.0}]}}}
{"jsonrpc": "2.0", "method": "channelMessage", "params": {"channel": "lightning_executions_BTC_JPY", "message": [{"id": 2657621001, "side": "BUY", "price": 9609646.0, "size": 0.00127637, "exec_date": "2026-11-28T02:20:08.0862071Z"}]}}
```

- `board_snapshot` は板の全体(数秒ごと)、`board` は差分です。数量0の段は消します。全体を受け取る前の差分は使いません。
- 約定は配列です。`side` は成立させた注文の側です。空の場合(板寄せ)は、件数と平均の価格に入れ、買いと売りの数量には入れません。
- 3つのチャンネル `lightning_board_snapshot_`、`lightning_board_`、`lightning_executions_` を銘柄ごとに購読します。

## 設定(`config/default.toml` に追加)

| 項目 | 値 | 内容 |
| --- | --- | --- |
| `book_db_path` | `"data/book.sqlite3"` | 板の保存先 |
| `book_interval_s` | 10 | 1行の区切り(秒)。1以上の整数 |
| `book_stale_s` | 30 | これより古い板は行にしない(秒)。区切り以上 |

銘柄は `gmo_crypto_symbols` と `bitflyer_products` を使います。

## 作業1: 板の状態、集計、保存

作るものは次のとおりです。

- `src/fx_trader/sources/book_feeds.py`
- `src/fx_trader/book.py`
- `src/fx_trader/book_storage.py`
- テスト `tests/test_book.py`
- 設定の3項目と検査

呼び出し口は次のとおりです。

```python
# sources/book_feeds.py。数値はfloat。想定外の形はSourceError
@dataclass(frozen=True)
class BoardUpdate: source: str; symbol: str; bids: tuple[tuple[float, float], ...]; asks: tuple[...]; snapshot: bool
@dataclass(frozen=True)
class Trade: source: str; symbol: str; side: str; price: float; size: float  # side は "BUY" "SELL" ""
def gmo_subscriptions(symbols) -> list[dict]
def bitflyer_subscriptions(products) -> list[dict]
def parse_gmo_book(message: str) -> list[BoardUpdate | Trade]
def parse_bitflyer_book(message: str) -> list[BoardUpdate | Trade]

# book.py
@dataclass(frozen=True)
class BookRow: source, symbol, ts_ms, bid, ask, bid_size, ask_size, bid_depth5, ask_depth5, bid_depth10, ask_depth10, buy_volume, sell_volume, trades, vwap (約定がなければNone)
class BookAggregator:
    def __init__(self, interval_s: int, stale_s: int)
    def accept(self, event, now_ms: int) -> None            # 区切りを越えていれば、先に前の区切りを閉じる
    def flush(self, now_ms: int) -> None                    # now_msまでに終わった区切りを閉じて、行を保留する
    def confirm(self, source: str, now_ms: int) -> list[BookRow]  # 受信を確かめた取得元の行を返す
    def reset(self, source: str) -> None                    # その取得元の板、未確定の約定、保留した行を捨てる
    received: dict[tuple[str, str], float]                  # time.monotonic()。未受信の監視に使う

# book_storage.py
class BookStore:  # 文脈管理子。WAL。表 book_rows、主キー (source, symbol, ts_ms)、WITHOUT ROWID
    def insert(self, rows: list[BookRow]) -> int            # 同じキーは1件だけ残す
    def rows(self, source, symbol, start_ms, end_ms) -> list[BookRow]
```

最低限のテストは次のとおりです。

- 区切りの合計が、その区切りに受信した約定だけになること。境目ちょうどの受信は次の区切りに入ること。
- 長く受信が空いた後に、空いた区切りの行を作り続けないこと(古い板は行にしない)。
- GMOの板は全体の置き換え、bitFlyerは全体と差分の反映が正しいこと。数量0の段が消えること。
- 全体の板を受け取る前の差分と、`reset` の後の差分を使わないこと。
- 交差した板、片側が空の板は行にしないこと。
- 上位5段と10段の合計が、値の良い順の段の合計であること。
- 空の `side` の約定が、件数と平均価格に入り、買いと売りの数量に入らないこと。
- 壊れた通知がSourceErrorになること。失敗の応答もSourceErrorになること。

## 作業2: 接続、コマンド、起動

作るものは次のとおりです。

- `src/fx_trader/book_recorder.py`
- コマンド `record-book`(`cli.py`)
- `scripts/start-book-recorder.ps1`
- `scripts/register-autostart.ps1` の2件目の登録
- テスト `tests/test_book_recorder.py`
- 設計書の「操作」の記述

- 取得元ごとに接続を1つ持ち、2つを並行して動かします。`record_stream`(`recorder.py`)と同じ形で、購読は受信と並行して送り、切れたら待ちを倍にしながら接続し直します。無言の時間切れは60秒です。
- 接続し直す時は、`BookAggregator.reset(source)` を呼びます。
- 購読の送信の間隔は、GMOは1.1秒、bitFlyerは0.05秒です。
- 受信がなくても、1秒ごとに `flush` して区切りを閉じます。保存は、その取得元の次の受信の時です。
- 壊れた通知は件数をまとめて記録して続けます。保存の失敗はそのまま送出し、`record` と同じ形で再開します。
- 排他ロックは `data/book.lock`、ログは `data/logs/book.log`、処理番号は `data/book.pid` です。
- 60秒以上板が届かない銘柄は、`watch_stale` でログに残します。
- `start-book-recorder.ps1` は `start-recorder.ps1` と同じ形です(別プロセス、5秒で終われば失敗を表示、標準エラーは `data/logs/book.err.log`)。
- `register-autostart.ps1` は `fx_trader-recorder` と `fx_trader-book` の2件を登録し、`-Remove` は両方を解除します。実装担当はこのスクリプトを実行しません。

最低限のテストは次のとおりです。

- 偽の接続で、通知が行になって保存されること。
- 切断の後に接続し直し、前の板を使わないこと。
- 購読の送信が失敗したら接続し直すこと。停止の指示で終わること。
- 受信がない間の区切りが閉じられ、次の受信で保存されること。後の受信がなければ保存しないこと。
