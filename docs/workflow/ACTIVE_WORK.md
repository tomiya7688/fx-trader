# 作業の宣言

> 2026-12-03から、宣言と引き継ぎは [実装者間の作業共有](worklog.md)（`scripts/worklog.py`）が正本です。この表は過去の記録として残します。

作業を始める前に、自分の側に領域を書いてコミットします。終わったら「完了」に移します。相手の側の領域には、分担を決めずに手を入れません。ルールは [クラウドとローカルの同期](cloud-local-sync.md) です。14日を過ぎた宣言は、無効とみなします。

## ローカル（main）

| 領域 | 目的 | 開始日 | 状態 |
| --- | --- | --- | --- |
| 特徴の発見と全体の部品（`discovery/`、`integration/`、`predict/gpu_*`、`predict/light_forest.py`） | 時系列の手法で特徴を探して手法を作る。本番の学習を速くする | 2026-12-01 | 作業中 |

## クラウド（ccr-*）

| 領域 | 目的 | 開始日 | 状態 |
| --- | --- | --- | --- |
| 診断と分析（`predict/diagnose*`、`strategies/`、`external/`） | 手法の予測力を、銘柄・時間幅・場面ごとに測る | 2026-11-30 | 作業中 |
| 統合システムの強化（`predict/blend.py` 系、`allocation/`、新規 `predict/adaptive.py`、`predict/adaptive_command.py`） | 手法と場面の重み付けの適応、銘柄をまたぐ階層的な縮め、内側の前向き検証、見送りの状態 | 2026-11-30 | 作業中 |
| 暗号資産の取り込みと診断（`gmo_crypto`） | 過去データの取り込み、費用の前提の確認 | 2026-11-30 | 作業中 |
| 勝ち筋の優先順（`leadlag/`、`predict/frozen_*`、`predict/carry*`、`docs/roadmap.md`） | 先行遅行の記録と模擬、固定した版の確かめ、スワップの調べ | 2026-12-01 | 作業中 |
| 実務家の点検の土台（`fxclock.py`、`events/`、`predict/features.py` の fixings・event_clock 群、費用のD3・D6・D8、正解のD4、休日のD9、気配の集計のFX9） | [為替の実務家の目での点検](../features/fx-pro-review.md)の1段目 | 2026-12-02 | 作業中 |

## 完了

| 領域 | 完了日 | 備考 |
| --- | --- | --- |
| `main` とクラウドの統合 | 2026-11-30 | 二重の実装は `docs/roadmap.md` に一覧 |
| 手元の修正と結合した枝の `main` への反映 | 2026-12-01 | 手元の修正と費用の訂正を含みます。以後は `origin/main` を取り込んでください |
| クラウドの追加分の取り込み（状態の画面、外部データ、二重の実装の統合） | 2026-12-01 | `sources/binance_vision.py` と `sources/external_data.py` はWindowsで読み込めるよう直し、`scripts/research` は整形しました。以後は `origin/main` を取り込んでください。Windowsにない部品（`fcntl`、時差のデータ）は使わないでください |
| クラウドの2本の枝の取り込みと `main` への反映 | 2026-12-01 | `origin/main` を取り込んでください。確率の補正は platt（既定）、isotonic、sigmoid にまとめました。ランダムフォレストは、LightGBMがあれば速い版が既定です。`ruff format` と `ruff check` を通してからpushしてください（今は指摘が残っています） |
| 研究の基準、全部の流れの束ね直し、main の再取り込み | 2026-12-01 | クラウドへの依頼: numba を任意の依存に足してください（今は手元で該当テストを飛ばしています）。`literature_26plus` の 1306.T に2026-04-01の-235%があります。分割の扱いを直してください |
| diagnoseの新手法（`predict/diagnose_extra.py` ほか） | 2026-11-30 | 5手法を追加。実データの評価は合格なし（docs/features/diagnose-methods.md） |
