# バグ探索の報告（2026-12-25、予想 predict の一部）

## 要約

- 目的: `src/fx_trader/predict` の未確認の経路を、先読み・非有限値・単位の観点で確かめた結果を記録します。
- 状態: 有効
- 最終確認日: 2026-12-25
- 親ページ: [バグハンターの作業手順](../workflow/bug-hunt.md)
- 関連: [バグ探索の網羅表](bug-sweep-coverage.md)、[バグ報告の一覧](README.md)

## 方法

- 対象の4モジュール: `decision.py`、`expected_value.py`、`calibration.py`、`eligibility.py`（約540行）。
- 読み: 各関数の入出力と、呼出元（`evaluate.py`、`registry.py`、`frozen_check.py`、`execution.py`、`portfolio.py`、`models.py`）を rg で確認しました。
- 再現: 非有限値（nan）と境界値を入れる探針スクリプトを、リポジトリの外（`E:/program_files/soft/claude/tmp/bugsweep-predict/probe.py`）で実行しました。
- 費用の式: `entry_cost` の式（スプレッド×(1+2×すべり)＋2×手数料率×価格）を、`backtest.py` の往復の費用（手数料は約定価格ごと、すべりは片道ごとにスプレッドの倍数）と照合しました。一致しました。
- 未来の値: 呼出元で費用・期待値に使う値は、予測の時刻の最後の足です（`registry.py`、`evaluate.py`、`frozen_check.py`）。先読みは見つかりませんでした。2026-08-29以降のデータは読んでいません。

## 確認済み（Issue番号）

- 修正: `calibration.ece` の非有限値の扱い。予測確率または結果が nan の行を区画から落としても、分母の件数には数えたままでした。そのためECEが過小に出ていました。
  - 再現（修正前）: `ece([0.5, 0.5, 0.9, 0.1, nan], [1, 0, 1, 0, 1])` の結果が、nan の行を除いた `ece([0.5, 0.5, 0.9, 0.1], [1, 0, 1, 0])` と一致しませんでした（回帰テストで失敗を確認）。
  - 修正後: 非有限の行を除き、残りの件数で正規化します。有限の行が無ければ nan を返します。
  - 影響: `evaluate.py`（較正の評価）と `integration/expected_profit_eval.py`（ECE）で使われます。有限の入力では結果は変わりません。
  - 重要度: 中（評価の数値が過小に出るが、取引の判定には直接使われない）。
  - Issue: 未作成（作業の中で再現・修正・検証まで済ませたため、PRの説明に記載する）。
- 回帰テスト: `tests/predict/test_calibration_ece.py`（2件）。

## 否定（理由）

- `decision.entry_cost` と `backtest` の往復の費用: 式が一致（上の方法を参照）。
- `decision.method_expected_value`（一致の方式）: nan の行は nan になり、建てない側へ進みます。探針で確認しました。
- `decision.decide` / `beyond_cost`: nan と費用の nan は建てない（0）になります。探針で確認しました。
- `decision.entry_weight`: 費用が0で純期待値が正の行は w_max、費用の nan は0になります。探針で確認しました。
- `eligibility.judge`: 予算・1回の損失・粒度の判定順と、許容誤差（1e-9）による切り下げを確認しました。`portfolio.py` の呼出しの単位（円換算）も原文で確認しました。
- `calibration.Calibrator.fit/apply`（platt と isotonic）: 0と1の確率を入れても有限の値で返ることを探針で確認しました（platt: 1e-6・0.999999、isotonic: 0.01・0.99）。
- `expected_value.ExpectedValueModel.fit`: 特徴に nan が含まれる時は ValueError で止まります（欠けは呼ぶ側で埋める設計どおり）。探針で確認しました。

## 未確認（何が分からないか）

- `predict` の他の約100モジュール。特に `compare.py`（2309行）、`evaluate.py`（2591行）、`portfolio.py`（2740行）、`report.py`（2476行）、`scoreboard.py`、`carry_forward.py`、`cot.py`、`config.py` は今回の範囲外です（`scoreboard` 関連・`carry_forward.py`・`cot.py`・`config` は別の作業中のため触っていません）。
- `ExpectedValueModel.fit` で `ret_bp == 0` の行を「下がった」と数えること（`up = ret > 0`）は、仕様どおりかを設計書で確かめていません。影響の大きさは測っていません。

## テストの状態

- 回帰テスト: `tests/predict/test_calibration_ece.py` 2件。修正前は失敗、修正後は合格（`pytest -q` 終了コード0）。
- 関連テスト: `tests/predict/test_calibration_wiring.py`、`tests/predict/test_method_improvements.py` の結果は、本文の末尾の「検証結果」を参照してください。
- 整形と検査: `ruff format`（変えたファイル）、`ruff check` 合格。`scripts/ops/check_code_doc_map.py`（終了コード0）、`scripts/ops/check_parts_ledger.py`（終了コード0）、`tools/check_docs.py`（結果: 問題なし。警告は既存の依頼ファイルの目次の件のみ）。

## 改善案

- 非有限値を含む入力は、各関数で早めに検査して明示的なエラーにする方針を、`predict` 全体の規則として書く（今回は ECE だけ直しました）。
- `predict` の残りの大きなモジュールを、経路ごとに分けて次回以降の一巡で確認する。
