# 適応的な重み付けの強化の実装計画

> **実装担当向け:** 各作業はテストを先に書きます。

## 要約

- 目的: 階層的な縮め、ハイパーパラメータの内側の前向き検証、見送りの状態、証拠金の持ち越し費用、従来との比較コマンドを足します。
- 状態: 実施中
- 最終確認日: 2026-11-30
- 設計: [適応的な重み付けの強化](../features/adaptive-weighting.md)

**構成:**

| ファイル | 内容 |
| --- | --- |
| `predict/adaptive.py`（新規） | `AdaptiveSettings`、`Panel`、`run_adaptive`、`AdaptiveResult`、状態の定数と説明、`shrink_levels`、`effective_count`、`margin_carry_bp`、`adaptive_blend` |
| `predict/adaptive_command.py`（新規） | `compare_adaptive`（銘柄ごとの行と前向きの予測から、従来と新しい適応を比べる）、`run_compare_adaptive`、表の整形 |
| `predict/config.py`、`config/predict.toml` | `[adaptive]`（`AdaptiveConfig`）。省略は既定 |
| `ledger/analytics.py`、`ledger/report.py` | `abstain_share`。レポートに「建てた/見送り」と割合 |
| `cli.py` | コマンド `compare-adaptive` |

## 全体の条件

- 既存の `orchestrate.py`、`meta.py`、`orchestrate_blend.py`、`blend.py`、`diagnose_stages.py` は変えません。
- 既存の費用（FX、株式）は変えません。持ち越し費用は暗号資産の取引先だけで、新しいコマンドの中だけで引きます。
- テストは合成データで、`data/` とネットワークを使いません。
- 実データの確認は最後に1回だけ。重い処理は同時に1件、`OMP_NUM_THREADS=4`。
- 確認は `ruff format --check .`、`ruff check .`、`pytest -p no:cacheprovider`。

## 作業

1. 設計書、この計画書、目次の表、作業の宣言を書く。
2. テストを書く（失敗を確認する）: 縮めの式、有効な件数、持ち越し費用、偽陽性、追随、未来を使わない、見送りの状態、設定、台帳のレポート、コマンドの引数。
3. `adaptive.py`、`adaptive_command.py`、設定、台帳、コマンドを書く。
4. 整形、検査、全テスト。
5. 実データの比較を1回。

## 残す範囲

- `orchestrate_blend.compare_blends` への `adaptive_blend` の結線（部品のみ）。
- 段階のオーバーラップ（時間幅÷間隔）を考えた標準誤差の補正。今は従来と同じ扱いです。
- 銘柄間の相関を、日の損益ではなくリターンで近似していること。

## 実データの確認

（実行後に記入）
