# 検証記録: APIキーを入れるだけで動くまでの段ごとの結線

## 要約

- 目的: 利用者の目標「口座のAPIキーとトークンを入れるだけで、このアプリが動く」について、各段が起動の経路から呼ばれているかを確かめます。
- 状態: コードの読み取りによる確認です。コードは直していません。実際の鍵の入力、実注文、外部への接続はしていません。
- 最終確認日: 2026-12-27
- 親ページ: [検証のポータル](README.md)
- 関連: [口座と注文](../features/accounts-and-execution.md)、[状態の画面](../features/status-screen.md)、[運用モード](../features/modes.md)、[統合システムの全体図](../features/system-map.md)

## 結論

- 結論: 鍵の保存と、データの記録、予想までは起動の経路につながっています。注文を出す段はつながっていません。
- 「鍵を入れると注文が出る」状態にはなりません。鍵の読み出し、業者への接続、注文の経路がどれもつながっていないためです。
- 承認（銘柄ごとの許可）は、手動で起動する `run-virtual` だけが処理します。常駐の一覧（`config/services.toml`）には入っていません。

## 確認の方法

- 対象: `docs/features/accounts-and-execution.md`、`status-screen.md`、`modes.md`、`system-map.md` の記述と、`src/fx_trader` の起動経路です。
- 方法: 各段の関数について、`rg` で呼び出し元を最後まで追いました。定義だけがあるものは「未接続」と判定しました。
- 使ったデータ: ソースコードと設定ファイルだけです。市場データは使っていません（2026-08-29以降のデータは分析に使っていません）。
- 判定の区分: 「つながっている」は起動の経路から呼ばれていること。「人の操作が要る」は利用者の操作が前提であること。「未接続」は呼び出し元がないか、呼ばれても必ず止まること。

## 段ごとの判定

| 段 | 判定 | 根拠（ファイルと行） |
| --- | --- | --- |
| 1. 鍵の入力 | 人の操作が要る（画面は接続済み） | `src/fx_trader/status/gui.py:555` の「APIキーの登録」ボタン。`gui.py:585` で `KeysDialog` を開く |
| 2. 鍵の保存 | つながっている | `src/fx_trader/status/keys_gui.py:208` `save_keys` → `:225` `store.save(target_name(...))`。保存先は `status/credentials.py:231`（資格情報マネージャー）。名前は `credentials.py:75` の `fx-trader:業者:項目` |
| 3. 鍵の読み出し | 未接続 | `src/fx_trader/brokers/gmo_fx.py:195` `load_client` の呼び出し元が `src` にない（テストのみ）。`credentials.py:364` `read_venue_secret` も `load_client` からしか呼ばれない。bitFlyerの読み出しはない |
| 4. データ取り込み（価格・板・先行遅行） | つながっている（稼働は未確認） | `config/services.toml` の `price`、`book`、`leadlag` が `record`、`record-book`、`record-leadlag` を起動。`cli.py:289` `_record`。過去の取り込みは `cli.py:2331` `backfill`。公開APIの読み取り（`sources/gmo.py`、`sources/bitflyer.py`）だけで、キーは使わない |
| 5. 予想 | つながっている（版の選び方は未確認） | `services.toml` の `paper` → `cli.py:319` `_paper` → `paper/runner.py:1429` `run_paper` → `:895` `_predict_one` → `:919` `predict_from_series`。`run-virtual` 側は `runtime/app.py:98` `predict_from_registry` |
| 6. 仮想口座の取引判断 | つながっている（2系統あり・片方は手動起動） | 常駐の `paper` は `paper/` の口座を使います（`services.toml`）。`run-virtual` は `runtime/runtime.py:176` で `VirtualAccount`、`:189` で `Trader` を作ります。`run-virtual` は `cli.py:2604` にだけあり、`services.toml` には入っていません |
| 7. 銘柄ごとの承認 | 人の操作が要る（処理は `run-virtual` だけ） | 画面の承認 → `status/operations.py:279` `submit_operation` → `status/store.py:187` `claim`。処理は `runtime/runtime.py:1267` と `:1328`、`:1353` `_approve`。`modes/manager.py:549` `approve_symbol`。`paper/modes.py` は承認を読みません |
| 8. 本番の可否の判定（実の注文の門） | 未接続 | `trading/broker.py:172` `GuardedBroker` と `:181` の既定の `LiveGate` は、`src` では作られていません（テストのみ）。`runtime.py:189` の `Trader` は `VirtualAccount` だけを渡します |
| 9. 注文 | 未接続 | `brokers/gmo_fx.py:221` `GmoFxBroker` の `place_order` などは `_unconfirmed` で必ず例外になります（仕様が未確認のため）。`brokers/` に bitFlyer の接続はありません。`trading/trader.py:157` と `:288` は「GuardedBrokerで包む」と書いていますが、包む経路がありません |

## 所見

- 段1と2は、利用者が入力して保存するところまで動く見込みです（保存の実機確認は未実施）。鍵の項目名（`api_key`、`api_secret`）は業者の仕様で未確認です。
- 段6は、2つの仮想口座の系統が並んでいます（`paper/` と `runtime/`）。段7の承認を処理するのは `runtime/` だけで、常駐の `paper` は処理しません。どちらを本線にするかを決める必要があります。
- 段8と9は、接続の部品（`GuardedBroker`、`GmoFxBroker`）が、テストだけで使われています。`system-map.md` の「未接続」と一致します。
- 仕様の記録が無いため、段3と9の実装は今は進められません（[GMOコインの公式API仕様の調査](../research/broker-api-spec.md)の未確認項目）。
- `accounts-and-execution.md` の「キーを読んで業者へ接続する部分は未実装」は、このコード確認と一致します。

## 次に直す順（3件）

1. GMOコインの暗号資産の仕様を記録し、読み取りのGET（残高、建玉、注文の照会）を実装する。暗号資産用の接続はFXと別に作ります。今の `load_client` が返すのはFX用の接続（宛先は forex-api.coin.z.com に固定）なので、暗号資産には使えません。FX用の `load_client` の結線は別の項目として扱います。仕様は公式の文書か配布ライブラリで確認し、出典と確認日を書く。
2. 実際の業者の接続を `GuardedBroker` で包み、`Trader` へ渡す経路を作る。無効の間は建てを拒否する試験を先に書く（既存の `tests/trading/test_trading_broker.py` の形を使う）。
3. 承認の受け口を1つにする。`run-virtual` を常駐の一覧に入れるか、`paper` が承認を読むようにして、2系統の仮想口座を統一する。どちらにするかは `system-map.md` の「つながっていない所」の1番と合わせて決める。

## 限界

- 読み取りだけの確認です。起動して動かしていないため、実行時の挙動と稼働状況は未確認です。
- 段4の稼働（`record` などが今動いているか）は確認していません。`system-map.md` は2026-12-02に価格の記録が止まったと書いています。今の状態は未確認です。
- 業者の仕様（鍵の項目名、注文の応答、呼び出し制限）は未確認です。
- 7者のAIレビューは、この作業が文書だけの変更のため、今回は実施していません（ソースの変更はありません）。
