# 生成戦略の仮想口座への結線の実装計画

> **実装担当向け:** 各作業はテストを先に書きます。

## 要約

- 目的: 生成戦略(乱数売買と定石の軽い戦略)を、複数の仮想口座(方針 `external`)として走らせ、口座ごとの記録と損益を過去データの模擬と並べて見られるようにします。
- 状態: 完了（2026-11-29）。
- 最終確認日: 2026-11-29
- 設計: [データ生成用の戦略](../features/generated-strategies.md#仮想口座への結線)、[複数の仮想口座](2026-11-29-multi-accounts.md)、[データ生成用の戦略の計画](2026-11-29-generated-strategies.md)

## 構成

| ファイル | 変更 |
| --- | --- |
| `runtime/accounts.py` | `AccountSpec` に `strategy`(戦略の名前)、`seed`(乱数の種)、`strategy_settings`(`StrategySettings` の項目の上書き)を足す。`StrategyView` に `step_min`(省略は15)を足す。TOMLの `strategy`、`seed`、`[account.strategy_settings]` を読む |
| `runtime/runtime.py` | 戦略に `step_min` を渡す(1行) |
| `strategies/external.py`(新規) | `GeneratedStrategy`(`ExternalStrategy` を満たし、`direction_now` を包む)、`make_strategy`(名前から作るファクトリ)、`build_strategies`(口座の設定の一覧から辞書を作る)、`series_from_store`(保存した足から確定した足を読む) |
| `runtime/app.py` | `run_virtual` が設定の戦略の名前から戦略を作る。呼ぶ側が渡した戦略が優先 |
| `strategies/records.py` | `StrategyTrade.account_id` を口座の識別子の形で検査する。`trades_from_ledger`(仮想口座の取引を `StrategyTrade` にする)、`load_trades` に `account_id` の絞り込み |
| `strategies/tables.py` | `scene_table`、`trailing_table` に `by_account`(口座の識別子でも分ける) |
| `strategies/command.py`、`cli.py` | `strategies --from-ledger`: 仮想運用の口座別の成績表を、過去データの結果の後に並べて出す |
| `config/accounts.toml`、`config/accounts.example.toml` | 設定の説明と、戦略の口座の例 |

## 判断の記録

| 番号 | 論点 | 判断 |
| --- | --- | --- |
| 1 | 設定の形 | `policy = "external"`、`strategy = "<名前>"`、`seed = <整数>`、`[account.strategy_settings]` に `StrategySettings` の項目。`strategy` は `external` の口座だけ。名前と項目の名前は読み込みで検査する。戦略の名前のない `external` の口座は今まで通り、呼ぶ側が戦略を渡す |
| 2 | 予測の時間幅 | 戦略の足は、設定に `step_min` がなければ対象の予測の間隔(`StrategyView.step_min`)にする |
| 3 | 戦略に渡す足 | 予測の時刻より前に始まった1分足だけ(`ts < view.ts_ms`)。直近の `lookback_days`(既定4日)を読む。足がなければ向きは0 |
| 4 | 乱数の再現 | `random` は、口座の種、予測の時刻、銘柄から作った乱数で、直近1回分の足だけを渡す。起動のしなおしや読む長さに依らず、同じ価格と種なら同じ向き。口座ごとに種が違えば別の列になる |
| 5 | 識別子の整合 | 仮想運用の記録は、口座の識別子(`random-01`)で分け、予測の版は戦略の名前(`random`)。過去データの模擬の `StrategyTrade` は、`account_id` が戦略の名前(`random`)のまま。どちらも `valid_account_id` を満たす。`load_trades` は、`account_id` がない古い行を戦略の名前として読む |
| 6 | 成績表の元 | `trades_from_ledger` は、仮想口座の `Trade` を、予測の鍵で結んだ `Prediction`(版、時刻、時間幅)で `StrategyTrade` にする。損益の割合は `pnl ÷ (建値 × 数量)`、値動きの欄(`move_stops`)は0。場面は予測の時刻の場面。実口座の取引は読まない |
| 7 | 場面の元の価格 | 運用の取引の場面を付けるため、`--from-ledger` は予測の時刻までの価格を読む。取引のラベル付けだけで、戦略の選択にも採用にも使わない |
| 8 | 通常の運用への影響 | 運用モードは口座ごとに状態を持つ(判断7)。戦略の口座の取引、予測の結果、緊急停止は、`main` のモードの判定に入らない。`main` だけで回した時と、戦略の口座を足して回した時で、`main` の記録が同じになることをテストで確かめる |

## 作業の順

- [x] 設計書と計画書、目次を更新する。
- [x] 作業1: `test_strategies_external.py`(ファクトリ、再現、将来の足を読まない、設定の検査)と `test_runtime_accounts.py` の設定の読み込み。
- [x] 作業2: `test_strategies_records.py`、`test_strategies_tables.py`(`by_account`、`trades_from_ledger`)。
- [x] 作業3: `test_runtime_generated.py`(3口座を数日分回す統合、実口座に流れない、`main` に影響しない)。
- [x] 作業4: コマンド `strategies --from-ledger`(`test_strategies_command.py`、`test_strategies_cli.py`)。
- [x] 作業5: 設定の例、整形、検査、テスト。

## 公開する関数と型

- `strategies/external.py`: `GeneratedStrategy`、`make_strategy(name, series_of, *, settings, seed, rule)`、`build_strategies(specs, series_of, rule)`、`series_from_store(store, lookback_days)`
- `runtime/accounts.py`: `AccountSpec(strategy, seed, strategy_settings)`、`StrategyView.step_min`
- `strategies/records.py`: `trades_from_ledger`、`load_trades(store, strategy, account_id)`
- `strategies/tables.py`: `scene_table(trades, by_account)`、`trailing_table(trades, asof_ms, by_account)`
- `strategies/command.py`: `run_strategies(..., from_ledger=False)`

## 残した範囲

- 配分の見直しの保存は、口座を分けません(判断18のまま)。
- 夏時間を考えた欧州と米国の開始は、日本時間の固定時刻の近似のままです。
- 画面の口座の一覧に、戦略の名前を出すことは未実装です。
