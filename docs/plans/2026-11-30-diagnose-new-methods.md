# diagnoseの新手法の実装計画

> **実装担当向け:** 各作業はテストを先に書きます。

## 要約

- 目的: `diagnose` に、トレンド日を避ける反転、銘柄をプールした学習、並びの特徴、暗号資産の特徴の5手法を足し、実データで基準と比べます。
- 状態: 完了（手法、テスト、実データの評価。合格する手法はなし）
- 最終確認日: 2026-11-30
- 設計: [diagnoseの新手法](../features/diagnose-methods.md)

**構成:**

| ファイル | 内容 |
| --- | --- |
| `predict/diagnose_extra.py`（新規） | `lags`、時間帯と曜日、`range_change` の列（足から作る） |
| `predict/diagnose_methods.py` | `calm_reversal`、`reversal_tail`、`pooled_ridge`、`ridge_lags`、`ridge_crypto` の作り方と登録 |
| `predict/diagnose_frame.py` | `Frame` に `atr_bp` と `peers`（他の銘柄の行）の欄を足す |
| `predict/diagnose_command.py` | `pooled_ridge` の指定の時だけ、他の銘柄の行を作って渡す |
| `tests/predict/test_diagnose_new_methods.py`（新規） | 合成データのテスト |

## 全体の条件

- `DEFAULT_METHODS`、本番の `features.py` と特徴の版は変えません。
- 既存の手法の結果と試した数の鍵は変えません。
- テストは合成データで、`data/` とネットワークを使いません。
- 実データの評価は同時に1件だけ、`OMP_NUM_THREADS=4`、DBは読み取りだけです。
- 確認は `ruff format --check .`、`ruff check .`、`pytest -p no:cacheprovider` です。

## 作業

1. テスト: トレンド日の合成データで、`calm_reversal` が反転より両端の平均を改善する。
2. テスト: `reversal_tail` が、尾の大きい区画を見送る。
3. テスト: 学習の行だけで閾値を決める（後の行を変えても学習の結果が変わらない）。
4. テスト: `pooled_ridge` が、他の銘柄の行を、確定時刻の条件で絞る。ない時は理由つきで飛ばす。
5. テスト: `lags`、`range_change` が、後の足を変えても前の行で変わらない。
6. テスト: 乱数の系列で、新手法を含めて優位なしと出る。
7. 実装、実データの評価（BTC、ETHの先60分と240分。足りれば他の銘柄）、設計書への追記。

## 残した範囲

- DOGE、LTCの取り込み後の再評価。
- 本番の予測への結線。
