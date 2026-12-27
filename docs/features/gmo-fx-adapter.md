# GMOコインの接続部品（外国為替FXと暗号資産の読み取り）

## 要約

- 目的: APIキーを登録するだけで実口座を読めるようにする部品です。
- 状態: FXと暗号資産の残高、建玉、有効注文の読み取り（GETだけ）と `check-key` を実装（運転本体には未接続）。仕様は二次情報で、実応答では未確認です。注文は送れず、有効にする経路はありません。
- 最終確認日: 2026-12-27
- 親ページ: [設計書の目次](../README.md)
- 関連: [実際の業者への接続](live-broker.md)、[口座と注文](accounts-and-execution.md)、[公式API仕様の調査](../research/broker-api-spec.md)

## 範囲

- 対象: 署名、呼び出し制限、HTTPSのGET、応答の解析と日本語の表示、メンテナンスのエラー、二重発注の防止、呼び出し口 `Broker` の形をしたFXの部品です。
- 対象外: 注文の送信、約定の照会、読み取った値の `Balance`・`Position`・`Order` への変換、運転本体への組み立てです。POST、PUT、DELETEを送るコードはありません。

## 構成

| 部品 | 場所 | 責務 |
| --- | --- | --- |
| 例外 | `src/fx_trader/brokers/errors.py` | 仕様の未確認、メンテナンスを表す |
| 接続部品 | `src/fx_trader/brokers/gmo_fx.py` | 署名、FXと暗号資産の読み取りの接続、応答の外枠の解析、`GmoFxBroker` |
| 通信 | `src/fx_trader/brokers/gmo_https.py` | 固定した2ホストへのHTTPSのGETを1回送る |
| 読み取りと表示 | `src/fx_trader/brokers/gmo_reads.py` | 応答の項目を調べ、日本語の行にする |
| 二重発注の防止 | `src/fx_trader/brokers/dedup.py` | 同じ注文の番号を2回送らない |
| キーの確認 | `src/fx_trader/brokers/check_key.py` | `check-key` コマンド |

## キーの確認（`check-key`）

状態の画面でキーを保存した後に、`python -m fx_trader check-key` を実行します。保存の読み出しを確かめ、次の読み取りを行って日本語で表示します。

| 対象 | ホスト | 読むもの |
| --- | --- | --- |
| 外国為替FX | `forex-api.coin.z.com` | `/v1/account/assets`、`/v1/openPositions`、`/v1/activeOrders` |
| 暗号資産 | `api.coin.z.com` | `/v1/account/margin`、`/v1/account/assets`、`/v1/openPositions`、`/v1/activeOrders` |

- URLは `https://ホスト/private` と上のパスをつないだものです。
- 暗号資産の建玉と注文は `symbol` が必須です。設定の `gmo_crypto_symbols` を使い、建玉は `_JPY`（レバレッジ取引）だけ、注文は全銘柄を照会します。設定にない銘柄は照会しません。失敗（通信の失敗と失敗の応答）が3回続いたら、残りは照会しません。
- 項目の欠落、型違い、形の違い、失敗の応答は「読めない」と表示します。一覧の項目がない応答は、0件とは断定しません。0件の時の形が公式で未確認のためです。実際に建玉や注文がない口座では「読めない」になる可能性があります。
- 一覧はページ送りをしません。100件返った時は「100件以上の可能性」と表示します。
- 終了コードは、0が全部読めた、1がキーの未登録か読み出しの失敗、3が読めないものがある、です。
- キーは保存名 `gmo` の1組を、FXと暗号資産の両方に使います。共通で使えるかは未確認です。片方が失敗しても、もう片方は照会します。bitFlyerは対象外です。

## 使う仕様と根拠

出典は公式ページ <https://api.coin.z.com/fxdocs/> と <https://api.coin.z.com/docs/> です。Claudeは直接読んでおらず、Codex経由で調べた二次情報です。**実応答では未確認**です（[検証記録](../verification/20261227-gmo-readonly-spec.md)）。

| 項目 | 値 |
| --- | --- |
| ヘッダー | `API-KEY`、`API-TIMESTAMP`（ミリ秒）、`API-SIGN` |
| 署名 | タイムスタンプ、メソッド、パス（`/v1` から。`/private` とクエリは含めない）をつないだHMAC-SHA256の16進 |
| 呼び出し制限 | FXはGETが1秒6回。暗号資産は1秒20〜50回（取引高で決まる）で、この部品は1秒10回にします |
| 応答の外枠 | `status`（0が成功）、`data`、`messages[].message_code` |
| `data` の形 | FXの残高は1件の配列。余力はオブジェクト。暗号資産の残高は配列。建玉と注文は `data.list` |
| 値の型 | 金額と数量は文字列、IDは整数 |
| メンテナンス | `ERR-5201`（定期）、`ERR-5202`（緊急）。FXでは未確認 |

- 項目名は、暗号資産の建玉の「発注中の数量」が `orderdSize`、FXが `orderedSize` です。
- 暗号資産の残高の `withdrawable` は、応答例の日本円の行にないため、なくてもよい項目にします。注文の `clientOrderId` も同じです。
- 通信は `http.client` で1回だけ送ります。転送は追わず、再試行もしません。宛先は上の2ホストだけで、メソッドはGETだけです。
- クエリは `symbol` と `count` だけを、決めた形の値で付けます。
- 呼び出し制限は、1つのプロセスの中だけで守ります。複数のプロセスは調整しません。暗号資産の枠はPOSTと共通です。
- 順序は「制限の待ち → 時刻の取得 → 署名 → 送信」です（テスト `test_wait_is_last_before_send`）。
- キーは `VenueSecret` で受け取ります。例外の文には、キー、署名、ヘッダー、応答の本文を入れません。

## 止める操作（`GmoFxBroker`）

次の操作は `SpecUnconfirmed` を起こし、通信しません。`SpecUnconfirmed` は `BrokerError` の子にしません。送っていないので、「結果が不明な注文」と記録させないためです。`Trader` は、これを送っていない拒否（`reason=unconfirmed`）として記録し、警告 `spec_unconfirmed` を出します。決済の拒否は緊急停止にし、逆指値の取消が送れなかった時は `cancel_unsent` の緊急停止にして、建玉が守られていることを利用者に知らせます。

読み取りの3操作は、`check-key` の表示だけを作り、ここは止めたままにします。状態の値の対応が未確認で、実口座の運転（`runtime/live.py`）はこの例外を「運転しない」門にしているためです。

| 操作 | 残っている項目 |
| --- | --- |
| `list_orders`、`list_positions`、`get_balance` | 記録の型への変換、状態の値の意味、実応答での確認 |
| `list_fills`（約定の照会） | GETのパス、ページ送り、応答の項目名 |
| `place_order`（建て） | 注文の種類、本文の項目、客側の注文番号 |
| `place_stop`（逆指値） | 注文の種類、有効期限、同時指定 |
| `close_position`（決済） | `/v1/closeOrder` と `positionId`、`size` は抜粋にあります。他の必須の項目と応答は未確認です |
| `cancel_order`（取消） | パスと本文の項目 |

## 実注文の無効化

- 注文の4操作は、常に送らずに止めます。引数、環境変数、設定で有効にする経路はありません。
- `GuardedBroker` で包むと、門が既定（無効）の建ては、拒否の `Order` になります。

## 二重発注の防止

- `SubmissionGuard.submit` は、送る前に注文の番号を「不明」で記録します。
- 同じ番号の2回目は、送らずに記録した注文を返します。結果が不明な番号も送り直しません。
- 同じ番号で内容（銘柄、向き、数量、目的、建玉）が違う依頼は、`ValueError` にします。
- 内容の比較は、送る前の依頼の内容で行います。業者の応答で記録を置き換えても、比べる相手は変わりません。
- 記録はメモリだけで、再起動すると消えます。再起動をまたぐ記録と照合は `Trader` の役割です。
- 今は送信の経路がないため、接続部品からは呼びません。送信を実装する時に必ず通します。

## 失敗の扱い

| 失敗 | 例外 |
| --- | --- |
| 時間切れ | `BrokerTimeout` |
| 通信の失敗、HTTPの失敗、壊れた応答、`status` が0以外 | `BrokerError`（文に入れる番号は英字2〜6字・任意の`-`・数字1〜6桁の形だけ。他は「省略」） |
| メンテナンス | `BrokerMaintenance`（`BrokerError` の子） |

将来の送信では、業者が拒否と確定できる応答（`status` が0以外でメンテナンス以外）を、拒否の `Order` にする必要があります（`Broker` の決まり）。

## 検証

- `.venv` で `pytest tests/brokers`。偽の保存先、偽のキー、偽の通信だけを使います。実通信、実キー、実注文はしていません。
- `tests/brokers/test_check_key.py`: 宛先とGET、読めない場合、秘密が出ないこと、書き込みの語がないこと。
- `tests/brokers/test_gmo_https.py`: GET以外と別の宛先を拒否すること、転送を追わないこと、署名にクエリを含めないこと。
- `tests/brokers/test_gmo_fx.py`: 署名、制限、外枠の解析、未確認の操作。

## 未決事項

- 利用者が自分の鍵で `check-key` を実行し、表示を取引所の画面と見比べること。特に、0件の時の応答の形、FXと暗号資産のキーの共通性です。
- `scripts/ops/gmo_order_latency.py` は署名を `gmo_fx.sign` に任せ、署名のパスを `/v1/...`（送信先は `/private` + そのパス）に直しました（テスト `tests/ops/test_gmo_order_latency.py`）。POSTは接続部品に持たせず、道具の中に残しています。
