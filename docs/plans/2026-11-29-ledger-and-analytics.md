# 記録と分析の実装計画

> **実装担当向け:** `superpowers:subagent-driven-development` で、作業を順に実装します。各作業はテストを先に書きます。

## 要約

- 目的: 予測、判定、結果、注文、約定、取引、モードの変更を追記だけで保存し、正解率と損益の指標とレポートを作ります。
- 状態: 完了（2026-11-29）。口座側の書き込みと、業者の一覧の取得と通知は、口座の実装で行います。
- 最終確認日: 2026-11-29
- 設計: [記録と分析](../features/ledger-and-analytics.md)

**構成:** 新しいパッケージ `ledger/` を置きます。`storage.py` はテーブル定義と薄い入出力（`append_ledger`、`ledger_rows`）だけです。

| 部品 | 責務 |
| --- | --- |
| `ledger/records.py` | 記録の型（`Prediction`、`Decision`、`Outcome`、`Order`、`Fill`、`Trade`、`ModeChange`）、検査、鍵、`judge_outcome` |
| `ledger/journal.py` | `save`（追記）、`load`（読み出し）、`LedgerWriteError` |
| `ledger/analytics.py` | 方向と値幅の指標、取引の損益の指標、銘柄と日、月、年の損益 |
| `ledger/report.py` | HTMLとCSVのレポート |
| `ledger/reconcile.py` | 実口座の約定と業者の一覧の照合（差を返すだけ） |
| `ledger/backup.py` | 記録のファイルの日ごとの複製 |
| `cli.py` の `ledger-report` | レポートとバックアップを1回実行する |

**使う技術:** Python 3.14、sqlite3、numpy、pytest、ruff。部品は追加しません。指標の式は `predict/metrics.py` を使い、予測の検証と同じ定義にそろえます。

## 全体の条件

- 口座の実装（`src/fx_trader/trading/`）に依存しません。口座側は `ledger.records` の型を作り、`ledger.journal.save` で保存します。
- 保存先は、足と同じSQLiteのファイルの表 `ledger` です。1つの表に、種類（kind）、同じ記録を表す鍵（key）、追記の日時、JSONの内容を持ちます。
- 表は追記だけです。更新と削除は、トリガーで拒否します。
- 時刻はUTCのエポックミリ秒です。取引日は日本時間7時から翌日7時で、`predict/sessions.trading_day` を使います。
- 金額は円です。価格と値幅は銘柄の価格の単位です。口座側が円にそろえて渡します。
- テストは `data/` とネットワークを使いません。
- コメントは日本語のJSON風コメントを宣言の直前に書きます。
- 確認は、`.venv/bin/python` で `-m ruff format --check .`、`-m ruff check .`、`-m pytest -p no:cacheprovider` を実行し、どれも終了コード0にします。

## 口座側が使う呼び出し口

```python
from fx_trader.ledger.records import (
    Prediction, Decision, Outcome, Order, Fill, Trade, ModeChange,
    prediction_key, judge_outcome,
)
from fx_trader.ledger.journal import save, load, LedgerWriteError
from fx_trader.ledger.reconcile import BrokerFill, compare_fills

ids = save(store, [prediction, decision])   # 1回のトランザクション。失敗は LedgerWriteError
load(store, Trade)                          # 訂正後の最新の記録。history=True で訂正前も返す
```

- `LedgerWriteError` を受けたら、呼ぶ側は新規注文を止めます（設計の「失敗時」）。型の検査の失敗は `ValueError`、記録でない値は `TypeError` で、どちらも何も保存しません。
- 実際の注文は、送る前に `Order(state="unsent")` を保存し、状態が変わるたびに同じ注文番号で追記します。
- 予測は、取引の有無に関係なく保存します。取引した場合は、`Trade.prediction_key` に予測の鍵を入れます。

## 判断した点（曖昧な点の最小の解釈）

1. **訂正の方法:** 同じ鍵の記録を追記すると、後の行が前の行を訂正します。前の行は消さず、`load(history=True)` で読めます。注文の状態とモードの変更は履歴なので、置き換えず全部を返します。
2. **鍵:** 予測は時刻、銘柄、時間幅、版。判定は予測の鍵と口座。結果は予測の鍵。約定と取引は番号です。
3. **方向と自信:** 予測は上がる見込み（`prob_up`）と方向（1、-1、0）を持ちます。方向の自信は `max(prob_up, 1 - prob_up)` です。方向が0（どちらとも言えない）の予測は、自信の帯に入れません。
4. **結果の向き:** 予測の中値との差の大きさがスプレッド以下なら「変化なし」です。予測にスプレッドを持たせ、判定の時点と同じ値で決めます。
5. **指標の対象:**
   - 方向の正解率は、方向を出して値が動いた予測だけです。変化なしと、方向を出さなかった予測は別に数えます。
   - 平均誤差、範囲に入った割合は、結果が出た全部の予測です。達成率は `|実際|÷|予想|` の中央値で、予想値幅が0の予測を除きます。
   - ブライアスコアは、変化なしを除き、方向を出さなかった予測を含みます。
   - 自信の帯の境目は予測の検証と同じ（55%、60%、65%、70%、75%、100%）です。
6. **取引の指標:**
   - 勝率は損益が0より大きい取引の割合、利益合計÷損失合計は損失が0なら求めず「損失なし」と表示します。
   - 損益の正解率は、予想した利益がある取引の損益の合計÷予想した利益の合計です。予想の合計が0以下なら求めません。
   - 最大の下落と平均損益の90%の区間は、決済の取引日ごとの損益で求めます。区間は取引があった日の再標本化で、乱数の種は固定です。
7. **仮想と実際:** 取引の指標は1つの口座の取引だけを受け付けます。混ざっていれば `ValueError` です。レポートは口座ごとの節に分けます。
8. **期間の区切り:** 日、月、年は、決済の取引日で決めます。日本時間1月1日の7時前の決済は、前の年に入ります。年間はFXと暗号資産を分けます。
9. **件数が0:** 割合は計算せず、レポートに「件数0」と示します。他の理由で値がない場合は横棒です。
10. **バックアップ:** `ledger-YYYYMMDD.sqlite3`（日本時間の日付）を、SQLiteの複製の機能で作ります。同じ日は上書きします。`ledger-report` のコマンドが、レポートと一緒に実行します。
11. **約定の照合:** 業者の番号で組にし、片方だけにある約定、内容が違う約定、業者の番号がない実口座の約定を差にします。時刻は比べません。仮想の約定は対象外です。

## 検証（設計書の「検証」との対応）

| 設計書の検証 | テスト |
| --- | --- |
| 正常系: 手計算の例と全指標が一致 | `test_ledger_analytics.py` の `test_direction_metrics_match_hand_calculation`、`test_trade_metrics_match_hand_calculation`、`test_pnl_by_symbol_and_day_separates_accounts`、`test_periods_split_by_account_and_asset`、`test_ledger_report.py` の `test_report_separates_accounts_and_shows_counts` |
| 異常系: 件数0は割合を出さず件数0 | `test_zero_rows_show_a_count_and_no_rates`、`test_empty_trades_show_a_count_only`、`test_empty_ledger_says_no_records`、`test_zero_directional_rows_show_count_zero` |
| 完了条件: 仮想と実際を銘柄と日ごとに取り出せる | `test_pnl_by_symbol_and_day_separates_accounts`、`test_virtual_and_real_are_never_combined` |
| 取引しなかった予測も記録 | `test_predictions_without_a_trade_are_kept` |
| 記録は追記だけ、訂正は別の行 | `test_rows_cannot_be_updated_or_deleted`、`test_correction_is_a_new_row_and_history_keeps_both` |
| 記録の失敗は注文を止める（通知できる） | `test_failure_raises_a_ledger_error_and_saves_nothing` |
| バックアップ、業者との照合 | `test_ledger_operations.py` |

## 未実装

- 口座側からの書き込みの呼び出し（口座の実装で行います）。
- 業者の約定の一覧の取得と、差の通知（`compare_fills` は差を返すだけです）。
- 取引日の終わりの自動の起動。コマンド `ledger-report` を手動か、タスクスケジューラから実行します。
- 予測の結果を作る処理（時間幅が経過した時点の中値を取り出して `judge_outcome` を呼ぶ部分）。予測の作成側で行います。
- 税額の計算と申告書の作成（設計の対象外）。
