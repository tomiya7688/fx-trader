# 状態の画面の実装計画

> **実装担当向け:** `superpowers:subagent-driven-development` で、作業を順に実装します。各作業はテストを先に書きます。

## 要約

- 目的: 現在の状態をパソコンの画面で確認し、緊急停止などの操作を依頼できるようにします。
- 状態: 完了（2026-11-29）。取引の処理側の接続（スナップショットの公開と依頼の実行）は、口座と運用モードの実装で行います。
- 最終確認日: 2026-11-29
- 設計: [状態の画面](../features/status-screen.md)

**構成:** 新しいパッケージ `status/` を置きます。標準ライブラリだけで動く、`127.0.0.1` だけで待ち受ける小さなHTTPサーバが、単一のHTMLページを配ります。ページは1秒ごとに状態の部分を取り直して差し替えます。新しい依存は足しません。

| 部品 | 責務 |
| --- | --- |
| `status/snapshot.py` | 取引の処理が公開する状態の型（`Snapshot`ほか）、辞書との変換、`account_from_trading` |
| `status/store.py` | 別のSQLite（`data/status.sqlite3`）に、スナップショットと操作の依頼を保存する（`StatusStore`） |
| `status/view.py` | 記録（ledger）とスナップショットから表示の値を作る（`build_view`、`load_view`、`latest_modes`、`judgement_lines`） |
| `status/operations.py` | 操作の表（`OPERATIONS`）、`submit_operation`、`emergency_stop_from_command` |
| `status/render.py` | 状態のHTML（`render_page`、`render_fragment`、`render_confirm`、`render_unreadable`） |
| `status/server.py` | `StatusApp`（リクエストの処理）、`make_server`、`serve`、`run_stop` |
| `cli.py` の `status` | `status`（画面を配る）と `status stop`（緊急停止）の1コマンド |

**使う技術:** Python 3.14、`http.server`、sqlite3、pytest、ruff。部品は追加しません。

## 全体の条件

- 画面は読み取り専用です。書くのは、操作の依頼（`status.sqlite3`）と、緊急停止とその解除のモード変更（`ledger` の `ModeChange`）だけです。
- 運用モードの実装（`src/fx_trader/modes/`）に依存しません。モードは `ledger` の `ModeChange` の最新の行から読みます。記録がなければ評価として扱います。
- 画面は取引の処理とは別のプロセスです。画面を止めても、取引と安全対策は動きます。
- テストは `data/` と外部ネットワークを使いません。サーバのテストはポート0で起動し、`127.0.0.1` だけに接続します。
- コメントは日本語のJSON風コメントを宣言の直前に書きます。
- 確認は、`.venv/bin/python` で `-m ruff format --check .`、`-m ruff check .`、`-m pytest -p no:cacheprovider` を実行し、どれも終了コード0にします。

## 取引の処理側が使う呼び出し口

```python
from fx_trader.status.snapshot import Snapshot, account_from_trading
from fx_trader.status.store import StatusStore

status = StatusStore(data_dir / "status.sqlite3")
status.publish(snapshot, now_ms)           # 一定の間隔で公開する。10秒以上途切れると、画面は「停止中」
for request in status.claim(now_ms):       # 有効な依頼だけが返る。60秒を過ぎた依頼は返らない
    ...                                    # 実行して、結果を書く
    status.finish(request.id, ok, "結果の文", now_ms)
```

- 依頼の種類は `emergency_stop`、`close_all`、`release_emergency`、`approve`（`params["scope"]` は `all` か銘柄）、`export_review`、`evaluation_stop`、`evaluation_start` です。
- `claim` は一度返した依頼を二度返しません。期限切れの依頼は `expired` にし、`finish` も受け付けません。

## 判断した点（曖昧な点の最小の解釈）

1. **画面の方式（2026-11-30に解消。PySide6の `status serve` を実装し、以下のHTML版は補助の `status web` になりました）:** 設計書と[ADR-0004](../decisions/0004-status-screen.md)はPySide6とWindows UI Automationを求めます。今回は利用者の指定により、依存を足さずに、標準ライブラリのHTTPサーバとHTMLにします。標準のHTMLの部品（表、見出し、ボタン、フォーム、選択）に名前とidを付け、キーボードだけで操作できるようにします。UI Automationでの読み取りは、ブラウザの表示を通して行う前提で、実機では確認していません（未実装）。設計書の更新は、利用者の判断の後に行います。
2. **保存先:** 状態は、記録（`ledger`）と別のファイル `data/status.sqlite3` に置きます。設定項目は増やさず、`db_path` と同じフォルダに置きます。`storage.py` と `config.py` は変えません。
3. **取引の処理が公開するもの:** 記録にない値（建玉、残高、損切りの価格、決済の予定、現在の価格、異常、見直しの要否、再開の基準の達成状況）は、取引の処理が `Snapshot` として公開します。当日の損益の確定分と、モード、直近の予測は、記録から読みます。
4. **取引の処理の応答:** スナップショットの公開から10秒以上たつか、まだ公開がなければ「停止中」とします。10秒ちょうどは停止中、9.999秒は動作中です。価格の受信も同じ基準で「古い」と表示します。
5. **当日の損益:** 確定損益（日本時間7時区切りの取引日に決済した取引）と、スナップショットの含み損益の合計です。仮想と実は別々に表示し、合算しません。実口座を使っていない場合は、使っていないと表示します。
6. **建玉の損失の見込み:** 逆指値のある建玉の、逆指値になった時の損失の合計です。逆指値のない建玉があれば「一部の建玉は逆指値がなく不明」と添えます。
7. **依頼の有効期限:** 60秒を過ぎた依頼は実行しません。60秒ちょうどは有効です。画面は、待機中のまま過ぎた依頼を「期限切れ（実行しません）」と表示します。
8. **取引の処理が止まっている時:** 依頼を作りません。「業者の画面で建玉を確認してください」と表示します。例外は緊急停止です。依頼は作りませんが、`ModeChange`（全体、緊急停止、理由は利用者の操作）を追記します。取引の処理が再開した時に、停止の状態で始められるようにするためです。
9. **解除:** 緊急停止中だけ受け付けます。評価へのモード変更（理由は利用者が解除）を追記し、依頼を作ります。緊急停止から実践へは直接戻しません。
10. **承認:** 依頼を作るだけで、モードは変えません。モードを変えるのは、承認を実行する運用モードの側です。確認の画面には、対象の仮想口座の取引の件数、勝率、利益合計÷損失合計、平均損益、損益の合計、90%の区間を表示します（`ledger.analytics.trade_metrics` を使います）。
11. **確認の画面:** 設計書の表のとおりです。確認が必要な操作は、`GET /confirm` の画面を通った送信（`confirmed=1`）だけを受け付けます。確認の画面では、取り消しを先頭の選択（`autofocus`）にします。緊急停止と、調査用の資料の出力と、評価の再開は、確認なしで送信します。
12. **操作の保護:** 他のサイトのページから操作されないように、Hostが `127.0.0.1:<ポート>` か `localhost:<ポート>` であること、Originがあれば同じ場所であること、起動のたびに作るトークンを検査します。応答には `Content-Security-Policy`、`X-Frame-Options: DENY`、`Cache-Control: no-store` を付けます。
13. **更新:** 1秒ごとに `/fragment` を取り直し、状態の部分だけを差し替えます。操作の部品は差し替えないため、キーボードのフォーカスは動きません。取り直せない時は、前の表示を残さず「画面のサーバーと通信できません」を表示します。スクリプトが使えない場合は、1秒ごとにページを読み込み直します。
14. **読めない場合:** 記録のファイルがない、壊れている、記録の内容が不正な場合は、最後の表示を残さず「データベースを読めません」だけを表示します。
15. **画面を閉じる時:** ブラウザは閉じる時の文を指定できないため、ページの先頭に常に「この画面を閉じても取引の処理は続きます」と表示します。サーバを止めた時は、同じことを端末に表示します。
16. **コマンド:** `status` は画面を配り、`status stop` は画面と同じ仕組みで緊急停止します。`--port` の既定は8765です。待ち受ける場所は127.0.0.1で、変えられません。
17. **秘密:** `Snapshot` に、APIキーと口座の番号を入れる項目はありません。保存内容に他の項目があっても、読み捨てて表示しません。異常の文は、取引の処理が秘密を含めない前提です。
18. **色:** 状態は、必ず文字（動作中、停止中、最新、古い、未受信など）で表します。色と枠は補助です。

## 検証（設計書の「検証」との対応）

| 設計書の検証 | テスト |
| --- | --- |
| 正常系: 見本のデータで、表示と値が一致する | `test_status_view.py` の `test_view_matches_the_sample_data`、`test_symbols_show_mode_price_prediction_and_resume`、`test_status_render.py` の `test_fragment_shows_the_sample_values` |
| 異常系: 処理の停止が分かる | `test_trader_is_down_after_ten_seconds_without_a_response`、`test_trader_is_down_when_no_snapshot_exists`、`test_down_trader_is_stated_with_guidance` |
| 異常系: 古いデータが分かる | `test_price_age_boundary_marks_stale`、`test_quote_time_staleness`、`test_old_data_is_labelled_in_words` |
| 異常系: 期限切れの依頼が実行されない | `test_status_store.py` の `test_stale_request_is_never_claimed`、`test_expired_request_cannot_be_finished_as_done`、`test_expired_request_is_shown_as_not_executed` |
| 取引の処理が止まっている場合は依頼を作らない | `test_no_request_is_made_while_the_trader_is_down`、`test_trader_down_creates_no_request_and_says_so` |
| 操作の確認の有無（設計書の表） | `test_confirmation_table_matches_the_design`、`test_operations_with_confirmation_cannot_skip_it`、`test_confirm_page_shows_judgement_and_a_safe_default` |
| 緊急停止は確認なしで受け付ける | `test_emergency_stop_is_accepted_without_confirmation`、`test_emergency_stop_makes_a_request_and_records_the_mode` |
| コマンドでも緊急停止できる | `test_stop_command_records_the_emergency_stop`、`test_emergency_stop_is_recorded_even_when_the_trader_is_down` |
| 読めない場合は最後の表示を残さない | `test_unreadable_database_shows_no_last_display`、`test_unreadable_page_keeps_no_previous_values`、`test_corrupt_snapshot_row_is_reported_as_unreadable` |
| APIキーと口座の番号を表示しない | `test_secrets_and_unknown_fields_are_never_shown` |
| 色だけで状態を伝えない、標準の部品、キーボード | `test_every_state_badge_has_text`、`test_page_has_operations_for_keyboard_use` |
| 画面を閉じても取引は続くことの表示 | `test_page_has_operations_for_keyboard_use` |
| ローカルホスト限定、他のサイトからの操作の拒否 | `test_server_listens_on_localhost_only`、`test_foreign_host_and_origin_are_refused`、`test_post_without_the_token_does_nothing` |
| モードは緊急停止から実践へ直接戻らない | `test_release_requires_emergency_and_records_evaluation` |

## 未実装

- 完了条件のUI Automationでの読み取りと緊急停止の操作の確認（実機のWindowsで行います）。ブラウザの表示を通して読める見込みですが、確認していません。
- 取引の処理側の接続（スナップショットの公開と、依頼の実行と結果の書き込み）は、[常駐の運転](2026-11-29-runtime.md)で実装しました。`export_review` の中身だけが未実装です。
- 調査用の資料の出力の中身（依頼を作るだけです）。
- 承認の判定の内容のうち、昇格の条件の達成状況。運用モードの実装の後に、確認の画面へ足します。
- 画面の起動の自動化（サインイン時の起動）。
