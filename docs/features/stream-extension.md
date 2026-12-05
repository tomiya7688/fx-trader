# 流れの延長: 打ち切られた流れを後ろへ延ばして確かめる

## 要約

- 目的: 記録が2025-12-01で終わる流れを手元の価格で延ばし、元の期間より後で稼げるかを測ります。
- 方式: 同じ台本を終わりの日だけ変えて実行し、元の期間を再現した流れだけを後の期間の確認に使います。
- 状態: 実装と測定は完了（対象は `method_flows_run.py` の群）。再現した460本は後の期間も赤字で、前向きの候補はありません。費用の前の符号も後の期間に続きません
- 最終確認日: 2026-12-05
- 親ページ: [流れの台帳](stream-admissibility.md)
- 関連: [検証記録](../verification/20261205-flow-extension.md)、[局面別の配分](regime-allocation.md)

## 問題

strictの台帳の流れの多くは、2025-12-01で記録が終わります。続きがない流れは前向きに使えず、後の期間で稼げるかも分かりません。

## 目標としないこと

- 流れの規則や設定の変更はしません。変えるのは、価格の置き場、終わりの日、出力先だけです。
- 再現しない流れを、近いという理由で使うことはしません。

## 構成と処理の流れ

```mermaid
flowchart LR
  A[手元の1分足] --> B[同じ台本 終わりを2026-08-28に]
  B --> C[延ばした版 results/streams_ext]
  D[元の流れ results/streams] --> E[元の期間の照合]
  C --> E
  E -->|全部の日が一致| F[後の期間で測る]
  E -->|違う| G[使わない]
```

- 台本: `scripts/research/method_flows_run.py` の `--db`、`--aux-db`、`--end-day`、`--out`。価格と外部の日足は、終わりの日の境より後を読みません。
- 照合: `src/fx_trader/integration/stream_extension.py` の `reproduced`。
- 測定: `scripts/research/flow_extension_run.py`。
- 費用の分解: `--charge-scale 0` で費用の前の版を作り、`scripts/research/flow_extension_cost_run.py` で分けます。
- 価格がない銘柄（手元のFXCMにNZD/JPYとCAD/JPYはありません）は、欠けとして扱います。その銘柄に依存する流れは、照合で落ちます。

## テスト

`tests/integration/test_stream_extension.py` が照合の合否を、`tests/integration/test_method_flows.py` が足のない銘柄の扱いを確かめます。

## 制約

- 元の台本は、クラウドの価格で実行されました。手元の価格と違えば、照合で落ちます。落ちた流れは、後の期間の値が分かりません。
- 照合に通る流れは、価格の一致する銘柄と群に偏ります（strictが通す754本のうち460本）。
- 手元に日足がない外部の系列（`^TNX`、`DX-Y.NYB`）の流れは、作りません。
