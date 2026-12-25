# バグ報告 2026-12-26（analysis）

## 要約

- 目的: `src/fx_trader/analysis` のバグ探索を一巡し、結果を記録します。採否に使う統計（`inference_overfit` など）を優先しました。
- 状態: 有効（1件を確認し、修正と回帰テストを追加。`inference_overfit` は式・不変条件・シミュレーションで否定）
- 最終確認日: 2026-12-26
- 親ページ: [バグ探索の網羅表](bug-sweep-coverage.md)、[バグハンターの作業手順](../workflow/bug-hunt.md)
- 関連: [バグ報告の一覧](README.md)

## 方法

- 原文を読む: `inference_overfit.py` の全関数（PSR・DSR・MinTRL・CSCV・定常ブートストラップ・SPA・Reality Check・Romano-Wolf・BH/BY/Holm・HLZ・CPCV・パージ）と、`capital_metrics.py`、`daily.py`、`new_methods.py`（`stream_metrics`）、`new_methods_c.py`（`deflated_sharpe`）。
- 再現: リポジトリ外の作業用スクリプトで、合成データ（乱数の種を固定）に対して式の不変条件と、モンテカルロの大きさ（第1種の誤り率）・検出力を測りました。
- 呼出元: `grep` で `src`・`tests`・`scripts` を確認しました。
- 2026-08-29 以降のデータは読んでいません。実注文・外部送信もしていません。

## 確認済み（修正済み）

1. `new_methods_c.deflated_sharpe`: 試行数 `n_trials` が1のとき、`max(n_trials, 2)` のため2本分の最大の期待値（SR0 > 0）で割り引いていました。試行が1つなら割引は無く、`PSR(0)` と一致するはずです。
   - 再現: `x ~ N(0.3, 1)`・標本300・`sr_var=0.001` で、`deflated_sharpe(x, 1, 0.001)` は PSR(0) と一致しませんでした（回帰テストが失敗することを確認してから修正）。
   - 修正: `n_trials <= 1` のとき SR0 = 0。2以上の式は変えていません。
   - 回帰テスト: `tests/analysis/test_new_methods_c.py::test_deflated_sharpe_single_trial_equals_psr_against_zero`。
   - 影響: 本番の呼出元はありません（`src`・`scripts` に呼出なし。テストからのみ呼ばれる）。過去の研究の合否には影響しません。

## 否定（確認して問題なし）

- `hansen_spa`・`whites_reality_check`・`romano_wolf`: 帰無（平均0）で第1種の誤り率が約0.10（α=0.05、100〜200回、確認は粗い）。対立（全列の平均+0.1）で検出力が約0.7。`p_lower ≤ p_consistent ≤ p_upper` を満たしました。
- `romano_wolf` と `sharpe_diff_family`: 調整後p値が素のp値以上であることを確認しました。
- `cscv_pbo`: 純粋な雑音で PBO の12回の平均は0.547（期待は約0.5）。独立な直接計算（組合せを全部回す実装）と一致（0.605 = 0.605）しました。
- `hac_tstat`: AR(1)（φ=0.5）の帰無で誤り率0.108（400回）。
- `stationary_bootstrap_indices`: 継続する確率は0.91（期待は1−1/10=0.90）。
- `_step_up`（BH・BY）・`holm`・`bonferroni`: 手計算と一致。BH ≤ BY を確認。
- `dsr`・`dsr_breakeven_trials`・`min_track_record_length`（手計算と一致）・`psr`（SR=SR*で0.5）。
- `hlz_haircut`・`cpcv_n_paths`（C(6,2)×2/6=5）。
- `sharpe_diff_test`: 差が正なら片側p値が小さく、負なら1に近い。
- `purged_train_mask`・`purged_kfold`・`combinatorial_purged_cv`: 読みで確認（重なるラベルの除去とエンバーゴの向き）。
- `capital_metrics.max_drawdown`・`scale_to_vol`: 読みで確認。

## 未確認（理由つき）

- `hansen_spa` の `lower` の中心化（`min(X̄, 0)`）: Hansen (2005) の原典と照合していません（`arch` は未導入。Web調査は今回の手順外）。ただし順序の関係と第1種の誤り率は上の確認どおりです。
- `sharpe_diff_family` と `hansen_spa`・`romano_wolf` の最大統計量: 標準化していない差を使っています。分散の違う列どうしでは検出力が偏る可能性がありますが、設計上の制限として扱い、今回は直していません。
- `criteria.c6_status`（`modes/criteria.py`）: 日シャープの標準偏差に `ddof=0` を使い、`sharpe_ratio`（`ddof=1`）と不一致です。影響は約 1/(2n)（n=250 で約0.2%）と小さいため、直していません。
- `new_methods.stream_metrics` の `span` 引数: 説明文は「日数の分母」ですが、本体で使われていません。呼出元（`engine/retests.py`）は渡していません。仕様を決めてから直す必要があるため、直していません。
- `analysis` の残りのモジュール（`audit`・`data`・`importance`・`inference_forecast`・`leadlag_estimators`・`methods`・`pnl`・`portfolio_stats`・`report`・`robust`・`timeseries`・`token_basis` など）: 今回は読んでいません（網羅表では「一部」）。

## テストの状態

- 修正後: `tests/analysis/test_new_methods_c.py` ほか関連4ファイル、34件 合格（終了コード0）。
- 修正前の `tests/analysis` 全体: 210件 合格、1件 飛ばし（終了コード0）。
- ruff format（変更した2ファイル）と ruff check: 合格。

## 改善案

- `inference_overfit` の `hansen_spa` の `lower` の中心化を、原典（Hansen 2005）または `arch` の実装と照合する回帰テストを追加する。
- `criteria.c6_status` の標準偏差の `ddof` を `sharpe_ratio` と揃える（決めてから直す）。
- `stream_metrics` の `span` を削除するか、使い方を決めて実装する。
