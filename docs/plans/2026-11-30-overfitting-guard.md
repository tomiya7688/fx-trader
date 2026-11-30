# 過学習の防止の実装計画

> **実装担当向け:** 各作業はテストを先に書きます。

## 要約

- 目的: 試行を重ねても偶然の勝ちを採用しない関門を、採用の判定に必須として加えます。
- 状態: 実施中（コードとテストは実装）
- 最終確認日: 2026-11-30
- 設計: [過学習の防止](../features/overfitting-guard.md)

**構成:**

| ファイル | 内容 |
| --- | --- |
| `predict/guard.py`（新規） | 試行数 `count_trials`、補正 `required_z`、補正した下限 `corrected_lower`、安定性 `stability`、乱数基準 `random_check`、シャッフル `shuffle_change`、`shuffle_check`、まとめ `assess_guard`、乱数の分布 `random_baseline` |
| `predict/config.py` | `GuardConfig`、`PredictConfig.guard`、`[guard]` 表の読み込みと検査 |
| `predict/evaluate.py` | `train` の採用判定に結線、`final_check` に結線、`--shuffle-runs` の引数 |
| `predict/compare.py` | 前後の差の乱数と試行数の補正 |
| `predict/report.py`、`cli.py` | 表示と引数 |
| `config/predict.toml` | `[guard]` の既定 |

## 全体の条件

- 関門は新しいモジュールに置き、既存のファイルは結線の最小の変更にします。`features.py`、`sources/yahoo.py`、`decision.py`、`backtest.py`、`portfolio.py`、`registry.py` は変えません。
- 既存の判定を厳しくするだけです。緩めません。
- 最終確認の期間の価格は、実装とテストで読みません。
- テストは合成データで、`data/` とネットワークを使いません。
- 確認は `ruff format --check .`、`ruff check .`、`pytest -p no:cacheprovider` です。

## 既存のテストの期待値

- 学習の試行の `config` に `guard` の表が加わります。
- `test_pipeline_on_synthetic_data`: 採用の基準のキーの集合に、関門の5つの基準が加わります（理由: 関門の基準を `results.criteria` に足す設計のため）。採用を期待するテストは、見つかっていません。

## 残した範囲

- `portfolio` と `orchestrate` の選択の試行数への算入（他の作業が `portfolio.py` を変更中）。
- 試行数を、版の記録に別に持つこと。今は試行の記録から数えます。
- 日ごとの損益の自己相関の補正。
