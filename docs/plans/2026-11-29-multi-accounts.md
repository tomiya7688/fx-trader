# 複数の仮想口座の実装計画

> **実装担当向け:** `superpowers:subagent-driven-development` で、作業を順に実装します。各作業はテストを先に書きます。

## 要約

- 目的: 1つの運転（runtime）に仮想口座を複数持たせ、戦略ごと・用途ごとの口座を分けて走らせ、成績を口座別に取り出せるようにします（利用者の指定、2026-11-29）。
- 状態: 完了（2026-11-29）。記録の識別子、複数口座の運転、方針の差し替え、口座別の集計と画面、実口座へ流さない安全、設定ファイルを実装しました。未実装の範囲は[未実装と制約](#未実装と制約)にあります。
- 最終確認日: 2026-11-29
- 設計: [口座と注文](../features/accounts-and-execution.md#複数の仮想口座)、[記録と分析](../features/ledger-and-analytics.md#口座の識別子)、[運用モード](../features/modes.md#口座ごとのモード)、[状態の画面](../features/status-screen.md#口座の一覧)、[予算とリスク](../features/risk-and-allocation.md#順位と割合の見直し)

これまで `run-virtual` は仮想口座を1つだけ作り、記録の口座の区別は `virtual` と `real` の2値だけでした。口座の識別子（`account_id`。例: `main`、`random-01`、`trend-01`）を足し、口座ごとに資金、建玉、損益、注文の状態、取引の窓口（`Trader`）、運用モード、リスクの上限を分けます。予測の取得と価格の読み込みは共有します。

**構成:** 新しいファイルは `src/fx_trader/runtime/accounts.py` と `config/accounts.toml` だけです。他は既存のファイルに足します。

| ファイル | 変更 |
| --- | --- |
| `ledger/records.py` | `Prediction`、`Decision`、`Order`、`Fill`、`Trade`、`ModeChange` に `account_id`（既定 `main`）を足す。`ACCOUNT_MAIN`、`valid_account_id`。`key_of` と `prediction_key` は `main` 以外の識別子を鍵に含める。`from_dict` は識別子のない行を `main` として読む |
| `ledger/analytics.py` | `by_account`（記録を識別子で絞る）、`trade_metrics` などは絞った後の記録を渡す |
| `ledger/report.py` | `render_ledger_report`、`write_ledger_report` に `account_id` を足す。省略は全口座 |
| `allocation/` | `AllocationConfig.account_id`。商品の信頼度の計算を識別子で絞る。省略は絞らない |
| `modes/manager.py`、`modes/gate.py` | `ModeManager.open` に口座の識別子を渡し、その口座の `ModeChange` だけで状態を復元する。`guarded_submit` は `main` 以外の仮想口座の識別子が実口座へ流れる指定を拒否する |
| `modes/state.py` | `changes_for`（口座の識別子で `ModeChange` を絞る） |
| `runtime/accounts.py` | `AccountSpec`、`load_accounts_config`、`ExternalStrategy`、`StrategyView` |
| `runtime/runtime.py` | `Runtime` が口座ごとの状態（`AccountSlot`）を持つ。`account`、`trader`、`manager` は `main` の口座を返す（既存の呼び出しの互換） |
| `runtime/entry.py` | 口座ごとの `RuntimeConfig`（リスクの上限）で判定する。外部の戦略の候補は、自信と期待値の検査を省く |
| `trading/risk.py` | `EntryInput.check_edge`（既定 True）。外部の戦略の候補だけ False にして、自信と期待値の検査を省く |
| `status/snapshot.py` | `AccountDetail`、`Snapshot.accounts`。古いスナップショットは `accounts` が空 |
| `status/view.py`、`status/render.py`、`status/operations.py`、`status/server.py` | 口座の一覧（`AccountPanel`、「口座の一覧」の節）、口座ごとの損益・建玉・モード、口座を指定した操作（`submit_operation(account_id=...)`、`known_accounts`） |
| `runtime/app.py`、`cli.py` | `run_virtual(accounts=...)`、`run-virtual --accounts <ファイル>` |

**使う技術:** Python 3.14、sqlite3、tomllib、pytest、ruff。部品は追加しません。

## 全体の条件

- 実際の業者へは注文を送りません。口座はすべて `VirtualAccount` です。
- 識別子が `main` 以外の仮想口座は、実口座の注文に流れません。`guarded_submit` が拒否します。
- 既存の動作とテストを変えません。口座の指定がなければ、識別子 `main` の1口座で、今と同じに動きます。
- 追記専用の表（`ledger`）の列は変えません。識別子は記録の中身（JSON）に足します。
- 時刻と価格と予測は差し替えられます。テストは `data/` とネットワークを使いません。
- コメントは日本語のJSON風コメントを宣言の直前に書きます。
- 確認は、`.venv/bin/python` で `-m ruff format --check .`、`-m ruff check .`、`-m pytest -p no:cacheprovider` を実行し、どれも終了コード0にします。

## 判断の記録

設計書に書いていない点は、最小の解釈を選びました。

| 番号 | 論点 | 判断 |
| --- | --- | --- |
| 1 | 識別子の形 | 小文字の英数字で始まり、英数字、`-`、`_` からなる32文字までの名前。`valid_account_id` が検査し、不正なら記録を作れない。既定は `main` |
| 2 | 既存の記録 | 識別子のない行は `main` として読む（`from_dict` が欄の既定値を使う）。保存済みの行は書き換えない |
| 3 | 記録の鍵 | `Fill`、`Trade`、`Prediction` と `Decision` の鍵は、`main` なら今と同じ。他は識別子を前に付ける。口座ごとに建玉や注文の連番が1から始まっても、別の口座の記録を訂正しないため。`Order` と `ModeChange` は鍵を持たない履歴のままで、全部を残す |
| 4 | 口座ごとの予測の記録 | 予測の取得は共有（同じ対象と時刻は1回だけ呼ぶ）。記録は口座ごとに、その口座の識別子を付けて書く。口座ごとの正解率と、口座ごとの `Outcome` の結び付きが、それだけで分かるため。`Outcome` は予測の鍵で結ぶので、識別子の欄は足さない |
| 5 | 同じ銘柄の建玉 | 「同じ銘柄に建玉1つ」の制限は `Trader` ごと（口座の中）だけ。別の口座は同じ銘柄に別々に建てられる。同じ時刻の候補の選別（自信の高い1つ）も口座の中だけ |
| 6 | 資金とリスクの上限 | 口座ごとの `initial_cash`。省略は `risk.budget_yen`。口座のリスクの設定は、全体のリスクの設定の `budget_yen` を `initial_cash` に置き換え、`risk` の表の指定で割合を上書きしたもの。`usable_margin`、`risk_base`、配分、損切りの数量は、口座の値で求める |
| 7 | 運用モード | 口座ごとに `ModeManager` を持つ。`ModeChange` の `account_id` で状態を分け、復元もその口座の行だけで行う。口座のモードの停止ルールの判定は、口座の取引と予測の結果だけを読む。再開と承認も口座ごと |
| 8 | 全体の異常 | 記録の保存の失敗（`ledger_failed`）と運転の失敗（`runtime_error`）は、全口座の `Trader` を緊急停止にし、全口座のモードに記録する。価格の停止は、気配が共有なので各口座が同じ条件で判定する。口座の緊急停止（画面の依頼、`Trader` の異常）は、その口座だけに及ぶ |
| 9 | 画面の依頼 | 依頼の引数に `account_id` を足せる。ないものは全口座。`emergency_stop` と `close_all`、`release_emergency`、`evaluation_stop`、`evaluation_start`、`approve` が対象。口座の指定は `main` と新しい口座の識別子 |
| 10 | 画面の操作と記録 | 画面の緊急停止は、記録の `ModeChange` を口座の識別子ごとに追記する。識別子を指定しなければ、記録とスナップショットに現れる全口座に追記する。取引の処理が止まっていても、全口座の緊急停止を記録できる |
| 11 | 方針 `model` | 今の動作。採用した版で予測し、建てる判定（`plan_entries`）を通して建てる |
| 12 | 方針 `external` | 戦略のオブジェクト（`ExternalStrategy`）が、対象ごとに予測の時刻に建てる向き（1、-1、0）を返す。口座は、その向きで建てる判定を通す（スプレッド、時間帯、メンテナンス、停止、重複、損切りと数量、リスクの上限は省かない）。自信と期待値の検査（`check_edge`）だけ省く。戦略は値幅の予想を持たないため。予測の記録は、向きと自信0.5（どちらとも言えない値）、予想値幅0で残す |
| 13 | 戦略の渡し方 | 設定ファイルは方針の名前までを書く。戦略のオブジェクトは `Runtime(strategies={識別子: 戦略})` か `run_virtual(strategies=...)` で渡す。`external` の口座に戦略がなければ起動時に `ValueError` |
| 14 | 口座の対象 | `AccountSpec.versions` が空なら、起動で渡した全部の対象。指定すれば、その版の対象だけを使う。銘柄の取得元は1回の起動で1つ、という条件はそのまま |
| 15 | 再起動の復元 | 建玉は口座ごとに、前回公開したスナップショットの `accounts`（なければ `main` は `virtual`）から読んで照合する。結果待ちの予測、処理済みの鍵、取引、モードは、記録を識別子で絞って戻す |
| 16 | 古いスナップショット | `accounts` を持たない保存内容は `accounts` が空として読む。画面は、空なら `virtual` から `main` の1口座を作る。従来の「仮想口座」の表は `main` の値で、`Snapshot.virtual` も `main`（なければ最初の口座）の値 |
| 17 | 集計 | `ledger/analytics` の関数は、記録の一覧を受け取るので、`by_account`（`(予測, 結果)` の組も受ける）で絞って渡す。レポート、`allocation`、画面は識別子を引数に持つ。省略は全口座（レポートと画面）か絞らない（`allocation`）。同じ識別子でも `virtual` と `real` は合算しない |
| 18 | 配分の見直しの保存 | 見直しの履歴は1つだけ（口座を分けない）。口座ごとに見直したい時は、別のデータベースで動かす。今回は口座で絞った信頼度の計算までです |

## 作業の順

- [x] 設計書と計画書、目次を更新する。
- [x] 作業1: 記録の型。`test_ledger_records.py` に、識別子の既定、不正な識別子、識別子のない行の読み込み、鍵の分離、保存と読み出しを足す。
- [x] 作業2: 運用モードの口座別の復元と `guarded_submit` の拒否。`test_modes_gate.py`、`test_modes_manager.py`。
- [x] 作業3: 口座の設定。`test_runtime_accounts.py`（`load_accounts_config`、省略は `main` 1口座、範囲外）。
- [x] 作業4: 複数口座の運転。`test_runtime_multi.py`（下の検証との対応）。
- [x] 作業5: 集計と画面。`test_ledger_analytics.py`、`test_ledger_report.py`、`test_allocation_scoring.py`、`test_status_*.py`。
- [x] 作業6: コマンド `run-virtual --accounts`。`test_runtime_cli.py`。
- [x] 作業7: 整形、検査、全テスト。

## 公開する関数と型

- 記録（`ledger/records.py`）: `ACCOUNT_MAIN`、`valid_account_id`、`prediction_key(..., account_id="main")`。各記録の `account_id`
- 集計（`ledger/analytics.py`）: `by_account`
- 運用モード（`modes/`）: `ModeManager.open(store, config, symbols, account_id="main")`、`changes_for`、`guarded_submit(..., account_id="main")`、`ModeManager.may_enter(account, symbol, account_id="main")`
- 口座（`runtime/accounts.py`）: `AccountSpec`、`load_accounts_config`、`ExternalStrategy`、`StrategyView`
- 運転（`runtime/runtime.py`）: `Runtime(..., accounts=None, strategies=None)`、`Runtime.slots`（口座の識別子から `AccountSlot`）、`Runtime.account_ids`。`AccountSlot` は `account`、`trader`、`manager`、`risk`、`trades` を持つ
- 画面（`status/`）: `AccountDetail`、`Snapshot.accounts`、`AccountPanel`、`StatusView.panels`、`submit_operation(..., account_id=None)`、`known_accounts`、`latest_modes(ledger, account_id)`
- コマンド: `run-virtual --accounts <ファイル>`（`run_virtual(accounts=..., strategies=...)`）（既定は `config/accounts.toml`。なければ `main` 1口座）

設定の例（`config/accounts.toml`）:

```toml
[[account]]
id = "main"
initial_cash = 100000

[[account]]
id = "trend-01"
policy = "external"
initial_cash = 50000
```

戦略を差し替える例:

```python
class Trend:
    name = "trend-01"
    def entry_direction(self, view: StrategyView) -> int:
        return 1 if view.ask > view.last_mid else -1

runtime = Runtime(ledger, status, config, targets, providers, accounts=specs,
                  strategies={"trend-01": Trend()})
```

## 設計書の検証との対応

| 検証 | テスト |
| --- | --- |
| 2口座が同じ銘柄に、別々の建玉を持てる | `test_runtime_multi.py` の `test_two_accounts_hold_separate_positions_in_the_same_symbol` |
| 損益と記録が口座ごとに分かれる。資金が別 | `test_pnl_and_records_are_separate_per_account` |
| 一方の緊急停止とモード停止が他方に影響しない | `test_emergency_of_one_account_does_not_stop_the_other`、`test_mode_stop_of_one_account_is_separate` |
| 全体の異常（記録の失敗、運転の失敗）は全口座を止める | `test_a_ledger_failure_stops_every_account` |
| 再起動で口座ごとの状態を復元できる | `test_restart_restores_each_account_state` |
| 外部の戦略の口座が、戦略の向きで建てる。戦略がなければ起動しない | `test_an_external_strategy_decides_the_direction`、`test_an_external_account_needs_a_strategy` |
| 識別子のない既存の記録が `main` で読める。鍵が口座ごとに分かれる | `test_ledger_records.py` |
| `main` 以外の仮想口座が実口座へ流れない | `test_modes_gate.py` の `test_a_non_main_account_never_reaches_the_real_account` |
| 口座の指定がなければ今と同じ（既存のテスト） | `test_runtime_loop.py` ほか、既存のテスト全体 |
| 集計とレポートと画面が識別子で絞れる | `test_ledger_analytics.py`、`test_ledger_report.py`、`test_allocation_scoring.py`、`test_status_view.py`、`test_status_render.py` |

## 未実装と制約

- `external` の戦略の実装は、別の作業（`src/fx_trader/strategies/`）です。ここは差し込み口の Protocol までを持ちます。
- 設定ファイルから戦略の名前でオブジェクトを作る仕組みは、[生成戦略の仮想口座への結線](2026-11-29-generated-accounts.md)で実装しました。
- 配分の見直し（`allocation`）の保存は口座を分けません（判断18）。
- 口座ごとの `evaluation_stop` は画面の依頼の引数で指定できますが、画面の操作の部品には口座の選択を足していません（口座を選ぶ画面は一覧の表示までです）。
- 1回の起動は取得元1つ、実口座なし、は[常駐の運転](2026-11-29-runtime.md)のままです。

## 追加の判断

| 番号 | 論点 | 判断 |
| --- | --- | --- |
| 19 | 運用モードの上限 | 口座の資金が全体の基準予算と違う時、口座の `ModesConfig` の `budget_yen` も口座の資金にする（日の損失の割合の判定が口座の資金に比例するため）。円で指定した値（`g1_loss_yen` など）は全口座で同じ |
| 20 | 口座のモードと実口座 | `ModeManager.can_trade_real`、`may_enter("real", ...)`、`live_gate` は、識別子が `main` 以外なら常に偽・空。`guarded_submit` は、実口座の注文で識別子が `main` 以外（モードの管理の識別子か、引数の `account_id`）なら理由 `account` で拒否する |
| 21 | 結果の取得 | 同じ回の同じ範囲の結果用の気配は、口座が複数でも1回だけ取得する |
| 22 | 外部の戦略の呼び出し | 対象の予測の間隔に切り下げた時刻ごとに1回。同じ時刻は処理済みとして重ねない。戦略が例外を投げるか、`int` の 1、-1、0 以外を返した回は、通知 `strategy_failed` を出して、その回の予測を記録しない |
