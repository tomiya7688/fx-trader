# 統合システムの全体図（部品と文書の対応）

## 要約

- 目的: 統合システムの部品が、どの文書に書かれ、どこまで結線されているかを1枚で示します。設計の意図を、文書をまたいで追えるようにします。
- 状態: 実装の調査で確認した範囲です。「未確認」は、コードを実行して確かめていません。
- 最終確認日: 2026-12-02
- 親ページ: [設計書の目次](../README.md)
- 関連: [統合の再設計](integration-redesign.md)、[評価の梯子](evaluation-ladder.md)、[運用モード](modes.md)、[仮想取引](virtual-trading.md)

細かい設計は各文書にあります。この文書は、つながりと、つながっていない所だけを書きます。

## 全体の流れ

```mermaid
flowchart LR
  D[データ収集<br/>価格・板・先行遅行・指標] --> F[流れ・取引の表]
  F --> E[期待値<br/>成績+値動き+外部要因]
  E --> X[統合<br/>選ぶ・量を決める]
  X --> L[評価の梯子<br/>研究→審査中→判定→実践]
  L --> P[仮想口座<br/>research・candidate・judge]
  L --> R[実口座 main]
  M[運用モード<br/>G1-G8・S1-S3・昇格] --> L
  P --> A[成績の記録・分析]
  A --> E
```

## 部品と結線の状態

| 部品 | 場所 | 設計書 | 結線の状態 |
| --- | --- | --- | --- |
| データ収集（価格・板・先行遅行） | `recorder.py`・`book_recorder.py`・`leadlag/` | [データ収集](data-collection.md) | 板は稼働中。価格と先行遅行の記録は2026-12-02に停止中（利用者の再起動待ち） |
| 流れの表（手法×銘柄の日損益） | `integration/streams.py` | [流れの統合](stream-integration.md) | 結線済み（研究用） |
| 取引ごとの表（合図ごとの費用後の値幅と特徴量） | `scripts/research/xlag_trades_run.py` | [統合の再設計](integration-redesign.md) | 新規。統合・モードへは未結線 |
| 期待損益の層（流れ×日の過去の平均） | `integration/expected_profit.py` | [期待損益の層](expected-profit.md) | 研究用。費用の表は5銘柄に固定 |
| 取引ごとの期待値モデル | `flows/ev_model.py` | [統合の再設計](integration-redesign.md) | 新規。測定中 |
| 統合器（選択・重み・見送り） | `integration/combiner.py` | [流れの統合](stream-integration.md)、[統合の選び方の分解](integration-selection.md) | 研究用。外部要因の部品（`market_context`・`day_prob`・`gating`）は既定に未結線 |
| 配分（商品ごとの信頼度） | `allocation/` | [予算とリスク](risk-and-allocation.md) | 部品あり。`wiring.allocate_by_state` を通じて接続（実行は未確認） |
| 運用モード（評価・実践・緊急停止、G・S規則、昇格） | `modes/` | [運用モード](modes.md) | 仮想口座へ接続（`paper/modes.py`）。取引ごとの期待値モデルとは未接続 |
| 仮想取引（judge・research・candidate・銘柄別） | `paper/` | [仮想取引](virtual-trading.md) | 稼働の設計あり。先行遅行の新しい取引の表は未接続 |
| 予想（向き・値幅） | `predict/` | [予測](prediction.md)、[予想の物差し](prediction-scoreboard.md) | 物差しで測定中。統合の期待値には未接続 |

## つながっていない所（優先順）

1. **取引ごとの期待値モデルと運用モード**。期待値で建てる取引が、評価・審査中・実践のどれに入るかのルールがありません（[評価の梯子](evaluation-ladder.md)で定義）。
2. **日単位の判断**。停止は事後（G1〜G8）だけで、日の始めに「今日は勝ちにくい」と見て建てない仕組みがありません。
3. **銘柄の全体**。費用の表と銘柄の判定が5銘柄に固定されています（[統合の再設計](integration-redesign.md)のD1）。
4. **外部要因**。部品はありますが、期待値に入っていません。

## 文書の置き方

- 1つの文書に1つの目的を書きます。長くなったら子文書に分けます。
- 判断の理由と、ユーザーの繰り返しの指示は、[目標と恒常の指示](../requirements.md)と、利用者の作業メモ（記憶）に残します。
