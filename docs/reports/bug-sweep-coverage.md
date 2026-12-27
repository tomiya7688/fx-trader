# バグ探索の網羅表

## 要約

- 目的: アプリ全体のパッケージごとに、バグ探索をどこまで確認したかを記録します。
- 状態: 有効（承認と昇格の経路を2026-12-24に確認。見つかった件数は0）
- 最終確認日: 2026-12-28
- 親ページ: [バグハンターの作業手順](../workflow/bug-hunt.md)
- 関連: [バグ報告の一覧](README.md)

## 使い方

- 列: 状態（未確認・確認済み・一部）、確認日、見つかった件数（Issue番号か否定の数）、未確認の理由。
- 1回の「次」で1つ以上のパッケージを進め、状態と日付を更新します。
- 「確認済み」は、読みと再現（テストまたはスクリプト）まで終えたものだけにします。

## パッケージ一覧

| パッケージ | 状態 | 確認日 | 見つかった件数 | 備考（未確認の理由など） |
| --- | --- | --- | --- | --- |
| `__init__（モジュール）` | 未確認 | - | - | - |
| `__main__（モジュール）` | 未確認 | - | - | - |
| `allocation` | 確認済み | 2026-12-26 | 2件（Issue #167・#168、修正済み、回帰テストあり） | 9モジュールを原文で確認。詳細は [バグ報告 2026-12-26](bug-report-2026-12-26.md) |
| `analysis` | 一部 | 2026-12-26 | 1件（修正済み: `new_methods_c.deflated_sharpe` の試行数1の割引、回帰テストあり。本番の呼出はなし） | `inference_overfit.py` 全体を式・不変条件・モンテカルロで確認し否定（誤り率・検出力・PBO・BH/BY/Holm）。未確認: `hansen_spa` の lower の中心化の原典照合、`audit`・`data`・`importance`・`inference_forecast`・`leadlag_estimators`・`methods`・`pnl`・`portfolio_stats`・`report`・`robust`・`timeseries`・`token_basis` など。詳細は [バグ報告 2026-12-26（analysis）](bug-report-2026-12-26-analysis.md) |
| `backfill（モジュール）` | 一部 | 2026-12-26 | 0 | 4モジュールを全行読み、約定の増分の作り直しを再現（増分と全体が一致）。未確認: 未完成の足の混入と保存の重複（読みのみ）、`backfill_klines` の飛ばし日付、`backfill_fxcm` の週の定義、`backfill_executions` の400判定。詳細は [バグ報告 2026-12-26（storage）](bug-report-2026-12-26-storage.md) |
| `bars（モジュール）` | 一部 | 2026-12-26 | 0 | 全行を読み、既存テスト（test_recorder・test_live_bars）を確認。保留: 同じ分で古い気配が後から届いた時の始値（既存テストが仕様として記述）。詳細は [バグ報告 2026-12-26（storage）](bug-report-2026-12-26-storage.md) |
| `book（モジュール）` | 未確認 | - | - | - |
| `book_recorder（モジュール）` | 未確認 | - | - | - |
| `book_storage（モジュール）` | 未確認 | - | - | - |
| `cli（モジュール）` | 未確認 | - | - | - |
| `config（モジュール）` | 未確認 | - | - | - |
| `costs` | 一部 | 2026-12-25 | 0 | `costs/canonical.py` の往復費用（手数料・価格差・滑り・持ち越し・仮定の印）を、既存テスト29件（通過）と模型の境界値の確認で見た。取引側の経路は `trading` の行と bug-report-2026-12-25-trading-cost.md で確認済み。未確認: 遅れの分（delay_bp）の実際の入力。詳細は bug-report-2026-12-25.md |
| `dbcheck（モジュール）` | 未確認 | - | - | - |
| `discovery` | 未確認 | - | - | - |
| `engine` | 一部 | 2026-12-26 | 0 | `engine/retests.py` の `run_trades`（約定の遅延1分、先読みなし、損切りと利確の添字）を読み、既存テスト（tests/engine）で確認。未確認: `catalog.py`・`features.py`・`registry.py`・`screen.py`・`validate.py` などの他モジュール。 |
| `equities（モジュール）` | 未確認 | - | - | - |
| `events` | 未確認 | - | - | - |
| `evolve` | 未確認 | - | - | - |
| `external` | 一部 | 2026-12-26 | 0 | 4モジュールを読み、予想役の鮮度（bar終わり<=予測時刻のみ）、範囲抜けの因果（同日の範囲のみ）、コマンドの境界を原文で確認。tests/external 50件通過。未確認: `evaluate.py` の統計部、`signals.py` の各パターンの式 |
| `flows` | 一部 | 2026-12-26 | 0（潜在1件を直した。既存結果への影響なし） | 潜在1: forced._direction の窓の基準（ref）は、設定 config/forced_flows.toml の monday_JP（月曜のみ）でしか使われない。月曜の結果は従来どおり（回帰テスト test_friday_reference_is_last_friday_for_any_weekday、既存の test_weekend_gap_fade_and_threshold）。火〜木の前の金曜は、直近の金曜を引くように一般化した。否定（読みと必要箇所の確認）: 先読み（forward の信号時点の気配、features の1分前、xlag の合図後の最初の約定、windows の5分前まで）、時差（fx_clock の zoneinfo、calendar.local_ms の夏時間、expiry の UTC 指定）、費用（trend_venue.pnl_table の往復の半分、forward の価格差と滑り）、約定の時点（xlag.fill の遅れ後の最初の約定、forced の入りと出の分の買値・売値）、欠けた足（prices.asof_index の古さ、features の60分未満は欠け）、重複（bars の主キー (source, symbol, timeframe, price_type, start_ms) で同じ分の重複行は入らない）。未確認（再現なし）: rollover.premium、settle_sizing、carry_gates、settlement_null、forward の target_days。 |
| `freshness（モジュール）` | 一部 | 2026-12-26 | 0 | 全行を読み、tests/test_freshness.py を通過。未確認: 保存時刻が現在より未来の行（経過が負になり、止まりに出ない）の扱いは設計判断のため未修正、再現テストなし |
| `fxclock（モジュール）` | 未確認 | - | - | - |
| `groups` | 未確認 | - | - | - |
| `http（モジュール）` | 一部 | 2026-12-26 | 0 | 全行を読み、再試行（2・4・8秒、429、5xx、通信・本文の途中切れ）と時間切れを確認。tests/test_http.py 通過。未確認: 新規の再現テストは未作成 |
| `integration` | 未確認 | - | - | - |
| `leadlag` | 未確認 | - | - | - |
| `ledger` | 一部 | 2026-12-26 | 1件（修正済み: 同じ業者の約定が記録に2回ある、または業者の一覧に同じ番号が2回ある時、照合で隠れていた。`duplicate_in_ledger`・`duplicate_at_broker` を追加し、回帰テストあり `tests/ledger/test_ledger_operations.py`） | `ledger/` の6モジュール（records・journal・reconcile・analytics・report・backup）を全行読み、既存テスト71件は通過。未確認: 仮想と実際の口座が同じ口座の識別子を持つ時、取引と約定の鍵（`_scoped`）が重ならないか（ID生成の元を未確認）。損益の集計は手計算の再現をしていない。 |
| `live_bars（モジュール）` | 未確認 | - | - | - |
| `live_check（モジュール）` | 未確認 | - | - | - |
| `locks（モジュール）` | 未確認 | - | - | - |
| `macro（モジュール）` | 一部 | 2026-12-26 | 0 | `macro.py` の全行と `predict/macro.py` を読み、夏時間の切替日（2026-03-08・11-01前後）と日本の確定時刻を実測で確認（手計算と一致）。未確認: `load_macro` の1系列欠けで全体が止まる設計（仕様として記述）、保存済みの日足の確定前の値（データの版は未検証）|
| `macro_context` | 一部 | 2026-12-26 | 1件（修正済み: `features._aligned_level` が、記号Bの観測が始まる前の日に先頭の未来の値を使う。回帰テスト `tests/macro_context/test_aligned_level.py`） | `timing`・`_aligned` を読み、同じ日付の規則を確認。未確認: `features.py` の残りの式、`walkforward`・`country`・`breadth`・`universe` の各規則。関連の設計上の注意: `fx_factors.monthly_usable` は月次金利を翌月1日から使うが、公表の遅れは2026-12-27に訂正（[記録](../verification/20261227-rate-publication-lag.md)。FX6とZARは測り直し前） |
| `market_hours（モジュール）` | 未確認 | - | - | - |
| `models（モジュール）` | 未確認 | - | - | - |
| `modes` | 一部 | 2026-12-26 | 1件（修正済み: 本番の即時決済を選んだ取消が業者なしで取消済みになる。回帰テストあり `tests/modes/test_modes_bughunt.py`） | 2026-12-26: 承認の取り消しはコードにある（`gate.py`・`state.py`）ので、取消の段階・業者なしの経路を読み、再現テストで確認。 承認（approve_symbol・approve_global）、確認期間の使用、台帳の読み書き、C1〜C10を確認。詳細は下の節。承認の取り消しは未実装（設計書どおり） 2026-12-25に緊急停止後の自動再開の不具合2件を直した（PR155と後続）。詳細は [運用モードの報告](bug-report-2026-12-25-modes.md) |
| `paper` | 一部 | 2026-12-26 | 0 | `account.py` の損益（手数料・持ち越し・評価の行とdayごとの按分）、数量（予算・リスク・口座の上限、ロット丸め）、約定と決済の経路、再起動後の復元（`__init__`・`_restored`・`store.open_state`）を読み、保存側の集計と突き合わせた。2026-12-26の再確認（作業コピー fix/paper-trading-sweep、tests/paper 217件通過）: `account.py` は主要部分を読んだ（未読: 行102〜211の定義、`on_signals` の前半 487〜540行の合図の振り分けと版の枠の数え方、`observe`・`watched`・`on_signals` 以外の補助の細部）。口座の初期化と復元（`__init__`・`_restored`・`_restored_booked`）、数量と枠（`on_signals` の損益の上限・ロット丸め・`lever`の換算）、約定（`_fill_waiting`・`_advance`・`_hold`・`_trail`）、評価と費用（`_book`・`_amounts`・`_close`・`_unrealized`・`_expected_pnl`）、日の締め（`mark_day`・`end_day`）を、`carry_days`・`InstrumentCarry.total`・`store.day_pnls`・`day_parts`・`closed_pnl`・`_closed_row` と突き合わせた。費用の二重計上と漏れ、建玉の円の換算、再起動後の復元、閉じる時刻の未来の値は見つからなかった（再現テストは書かず、件数0）。(版, 予測時刻)の一意性はDBの UNIQUE で担保されると読んだ（再現テストなし）。2026-12-26の追加: `store.py` の復元（`open_state`・`_add_signals`・`open_accounts`）、日の損益（`day_pnls`・`day_parts`・`trade_groups`・`mark_groups`）、取引日の状態（`runner._day_status`・`_end_day`・`_close_all`・`_close_stale`・`_cancel_missing`）、`signals._refresh`、`modes._trade`（`ledger.records.Trade` の引数順と一致）、`analysis._expected_yen`（`(|ev|−cost)×数量×rate` は価格差単位の損益式と一致し、analysis の仕様表記どおり）、`analysis._period` の損失上限（符号は正）を読んだ。除外した仮説: 予想の利益の符号・単位、日次損失の符号、8日の復元窓（保有は最長1440分で強制決済）。いずれも再現テストは書かず、不具合は見つからなかった（件数0）。未確認: `runner.py` の `process_minute`・`_close_all`・`_close_stale`・`_end_day`・`_closed_row` と `_day_status` の一部だけを読み、他の大部分は未読（`_predict`・`_check_reconcile`・`_plan` の中身・口座の組み立てなど）、`signals.py` の大部分（`judge_portfolio` ほか）、`analysis.py` の大部分、`modes.py` の残り。reconcile の印は `_check_reconcile` で価格の保持を作り直すだけで、誤った数字は出ないと読んだ（再現テストなし）。2026-12-26の別作業（fix/paper-runner-sweep）: `runner.py` の `recover`・`prepare_step`・`_check_reconcile`・`process_minute`・`_feed_bars`・`_cancel_missing`・`_close_all`・`_close_stale`・`_end_day`・`_plan`・`_predict`・`_predict_one`・`_held_versions` を読み、`signals.py` の `day_plan`・`_unsupported`・`judge_portfolio`・`_own_pnl`・`_promotes`・`SeriesCache.load`・`_refresh`・`_refresh_live` を読んだ。未来の値（`load` は終わりが指定時刻以前の足だけを返す）、同じ足の二重処理（進み位置と progress 行を同じ書込みに入れる）、再起動の重複と取りこぼし、欠けた足と古い足の扱い（`_cancel_missing` と `_close_all` の失敗分の次回回し）、例外で止まる経路（`on_signals` の費用は `_usable` の `cost > 0` で守られる）を検討した。不具合は見つからず、失敗テストが書けなかったため修正は0件。未読（この作業の範囲外の細部）: `signals.py` の `_read`・`_read_live` の細部・`ModelCache`・`LiveRates`・`combined_input`、`account.py` の `on_signals` の 596行以降と定義 102〜211。不具合1件（修正済み）: `signals.day_plan` の版の検査の表 `checked` が版の名前だけで覚えていたため、最初の行の銘柄の結果が同じ版の後の行に流用された（対象外の銘柄の行が先だと有効な行まで除かれ、手数料の設定のない取引先の行が通る）。`_planned_version` に分け、銘柄と手数料は行ごとに毎回調べ、版の情報と除外の理由だけを版の名前で覚えるよう直した。再現テストは `tests/paper/test_signals.py::test_planned_checks_each_key_and_keeps_reasons`（修正前に失敗を確認）。 2026-12-26の追加（fix/paper-account-sweep、tests/paper 218件通過）: 上で未読とした部分のうち、`account.py` の定義部（行102〜211）と `on_signals` の判定の流れ、`_expected_exit`・`_restore_exit`、`signals.py` の `_read`・`_read_live`・`_complete_minutes`・`ModelCache`・`LiveRates`・`combined_input`、`analysis.py` の `_Ledger`・`_trade_interval`・`_outcome`・`_expected_yen` を読み、新規の不具合は見つからなかった（件数0）。2026-12-27の再点検（fix/paper-account-sweep-3）: `_fill_waiting`・`_advance`・`_hold`・`_trail` と `analysis.py` の `_period`・`build_report` を読み、指摘なし（件数0、コードは変更せず）。約定・損切り・追いかけ決済・利益確定の方向と符号、指値の通り抜け判定、`step_exit` の水準が戻らない性質を原文で確認した。既存テスト `tests/paper/test_account.py`・`tests/paper/test_analysis.py` の98件は通過。未決事項（修正せず）: `BarRow.spread` は「足の終わりのスプレッド」だが、`_fill_waiting`・`_advance` は同じ足の始値の約定にそれを使う（先読みの疑い）。`predict/backtest.py` の「約定する足のスプレッド」と同じ規約のため、規約の変更は仕様判断として残す。改善の候補: `storage.latest_quote_close` は買値と売値がそろう最新の足を返し、古さの上限がないため、気配の取得が止まると古い値で円に直す。 |
| `predict` | 一部 | 2026-12-25 | 1件（修正済み: ECEの非有限行、回帰テストあり） | 確認: `decision.py`、`expected_value.py`、`calibration.py`、`eligibility.py`。未確認: 他の約100モジュール（大規模な `compare.py`、`evaluate.py`、`portfolio.py`、`report.py`、`scoreboard.py`、`carry_forward.py`、`cot.py`、`config.py` は今回の範囲外） 。2026-12-26（fix/predict-evaluate-sweep、evaluate.py と compare.py を読んだ）: 修正1件。比較（compare.py の `_compare_pair`）の模擬売買の片道費用が、為替費用（fx_conversion_rates）を含まず、最終確認の `rate_of` より安かった。`rate_of` と同じ式に直し、回帰テストは `tests/predict/test_compare_costs.py::test_pair_costs_match_final_check`（修正前に失敗を確認）。過去の採否への影響: 為替費用のある取引先の前後比較の成績（比較の記録の費用が安く出た分）が変わる。未修正の候補: 比較の取引日の数え方が、株式の版でも為替の規則と既定の閾値(360分)を使う（evaluate の `_daily_results` は規則の閾値を使う）。株式の比較の採否に影響しうるので、設計を決めてから直す。未確認: evaluate.py の `_run_training`・`_shuffled` の大部分。|
| `probe（モジュール）` | 未確認 | - | - | - |
| `quality（モジュール）` | 一部 | 2026-12-26 | 0 | 全行を読み、呼出元（reports・predict/evaluate）の入力を確認。未確認: 休場・時間外の境界、`known_first_ms`。既存テスト test_quality は通過。詳細は [バグ報告 2026-12-26（storage）](bug-report-2026-12-26-storage.md) |
| `reconcile（モジュール）` | 一部 | 2026-12-26 | 0 | 全行を読み、既存テストと呼出元（cli・paper/runner）を確認。足の取り直しをロックで飛ばしても印を書く件は、読み手の `paper/runner._check_reconcile` が価格の保持を作り直すだけで、誤った数字は出ないと読んだ（再現テストなし）。未確認: 足の取り直しが期限切れの銘柄の印の書き方。 |
| `recorder（モジュール）` | 未確認 | - | - | - |
| `relative` | 未確認 | - | - | - |
| `reports（モジュール）` | 未確認 | - | - | - |
| `respawn（モジュール）` | 未確認 | - | - | - |
| `runtime` | 一部 | 2026-12-24 | 0 | 承認の依頼の処理（_approve）と台帳の読み込み（_promotion_data）のみ。他の経路は未確認 |
| `services` | 未確認 | - | - | - |
| `sources` | 一部 | 2026-12-28 | 2件（修正済み1件: `sources/__init__.py` の `decimal_value` が NaN と無限大を通していた、Issue [#245](https://github.com/tomiya7688/fx-trader/issues/245)、回帰テスト `tests/sources/test_decimal_value.py`。未修正の再現1件（`gmo_trades.parse_trades`・`gmo_swaps.parse_calendar` が `nan` を通す。次の候補）。2026-12-26の修正1件: `sources/external_data.py` の `fetch_text`、回帰テスト3件） | 2026-12-26は `fetch_text` のみ。2026-12-28は `decimal_value` の呼出元と `gmo_trades`・`gmo_swaps`・`bitflyer`・`gmo` の変換を読み、再現。未確認: `dukascopy`・`binance_stream`・`binance_vision` の大半・`yahoo`・`yahoo_daily`・`fxcm`・`histdata`。詳細は [バグ報告 2026-12-28（sources・ledger・storage）](bug-report-2026-12-28-sources.md) |
| `stats（モジュール）` | 未確認 | - | - | - |
| `status` | 一部 | 2026-12-26 | 1 | 一括承認の対象選び・判定の文・依頼の作成・期限切れ（60秒）を確認。Web版の承認は未確認。2026-12-26に、承認していない銘柄が実践と表示される欠陥を1件直した（[記録](../verification/20261226-gui-check.md)） |
| `storage（モジュール）` | 一部 | 2026-12-28 | 0 | 2026-12-26に全行を読んだ。2026-12-28は気配・足・約定・状態の読み書き（150〜400行）を読み、誤りなし。未確認: 保存の重複、ホールドアウトの境目（`claim_holdout`・`advance_holdout_boundary` の `BEGIN IMMEDIATE`）、約定の保存（読みのみ）。詳細は [バグ報告 2026-12-26（storage）](bug-report-2026-12-26-storage.md)、[バグ報告 2026-12-28（sources・ledger・storage）](bug-report-2026-12-28-sources.md) |
| `strategies` | 未確認 | - | - | - |
| `streams（モジュール）` | 未確認 | - | - | - |
| `trading` | 一部 | 2026-12-25 | 0 | 費用を呼ぶ経路（段階Aの取引器と費用の関門、発見期間の往復費用、仮想口座の手数料、判断の費用ゲート）を実行順に確認。既存テスト（tests/trading と tests/costs の265件）通過。未確認: 取引器の全機能、為替の円換算（注意点1）。詳細は [費用経路の報告](bug-report-2026-12-25-trading-cost.md)。2026-12-25に建ての注文の記録失敗を直した（[取引の報告](bug-report-2026-12-25-trading.md)）。未確認: 注文の入口 `modes/gate.py` が倍率の上限を通るか（実取引の接続の前に確かめる） |

## 承認と昇格の確認（2026-12-24）

- 対象: 銘柄の承認（一括承認を含む）、確認期間の使用、台帳（登録台帳）の読み書き、C1〜C10、依頼の作成と期限切れ。
- 確認の方法: 既存のテスト（`tests/modes`、`tests/status`）を実行して346件が通過。加えて、次の境界を一時的な検査で確かめた。検査のファイルは残していない。
  - 取引の損益にNaNを入れると、取引の作成で拒否される（昇格の判定に届かない）。
  - 全体の緊急停止の最中に銘柄の承認を試すと、「無い」の判定（緊急停止の日が窓に入る）で条件を満たさず拒否される。
- 読んで確かめた範囲: 承認の依頼（`submit_operation`）、依頼の期限切れ（`StatusStore.expire`、60秒）、一括承認の画面（`_approve_targets`）、確認期間の使用（`claim_holdout`）、台帳の壊れた行（`LedgerBroken`を`build_mode_data`で警告して欠損にする）、版ごとの列の検査、C8の分母、C10の比べ方、日の番号と暦（2時間のずれの向き）。
- 見つかった件数: 2026-12-25の確認は0。2026-12-26の確認は1件（上の追加確認の箇所で修正）。
- 2026-12-26の追加確認（`src/fx_trader/modes` の状態・承認・取消・ゲート）: 見つかった1件は、即時決済を選んだ本番の取消が業者（trader）なしで取消済みになる不具合。`advance_revocations` と `confirm_revoked` が業者なしでも取消済みにしていた。直した内容: 本番の口座で即時決済の取消は、業者がない間は進めず、確認も断る。仮想の口座は従来どおり。既存の取消のテストは変えていない。再現テスト2件（修正前は失敗、修正後は通過）。
- 未確認・未実装（バグとして扱わない）: 取消の経路を読んだだけで、再現していない疑い: 業者なし（trader None）で即時決済を選ばない取消は、注文と建玉を確かめずに取消済みにする（既存テストが仕様として記述）。`confirm_revoked` は建玉が残ったままでも確認を受け付ける（業者の一覧が取れた場合）。取引日の欠損（C10）は未検出。画面からの台帳登録は未実装。
- 設計どおりで、変更していない挙動: 確認期間は承認の判定の時点で消費する（不合格でも消費する）。仮想口座の複数の取引を1つにまとめて昇格の判定に数える。

## GMOコインFXの接続部品（`brokers/gmo_fx.py`・`brokers/dedup.py`・`brokers/errors.py`）

- 対象: PR187で追加したGMOコインFXの接続部品。署名、読み取りのGET、応答の解析、送信の二重防止（`SubmissionGuard`）、実注文の門（`LiveGate` と `GuardedBroker`）。
- 確認の方法: 偽の通信と偽のキーだけで試験（`tests/brokers/test_gmo_fx.py`）。実通信・実注文・本物のキーは使っていない。
- 見つかった件数: 2件（修正済み、回帰テストあり）。
  - 深く入れ子になった応答（`[` が10万個）は、JSON解析の再帰の上限で `RecursionError` になり、`BrokerError` にならなかった。`parse_response` で壊れた応答と同じく `BrokerError` にする。
  - urllibのタイムアウトは `URLError` に包まれて届くため、`BrokerTimeout` ではなく `BrokerError` になっていた。理由がタイムアウトなら `BrokerTimeout` にする（未確認の注文の扱いを、通信の失敗と分けるため）。
- 確かめた項目（問題なし）: 初期の門は無効（`LiveGate()` の `enabled` は False で、設定から有効にする経路は未実装）。無効か銘柄が未承認なら業者を呼ばずに拒否する。GETは宛先・クエリ・署名のパスを通信前に検査する。秘密は `VenueSecret` の表示で伏せ字になり、例外の文には入らない。送信の二重防止は、応答で記録を置き換えても元の依頼で比べる。
- 未確認・対象外: 数量と価格の丸め、注文の送信（POST）の署名と時刻は、このモジュールに送信の経路がない（建て・逆指値・決済・取消は仕様未確認のため例外で止まる）ので、送信の実装時に試験する。実際の通信部品（urlopen相当の関数）はまだ無いため、実通信での時間切れの形は未確認。
