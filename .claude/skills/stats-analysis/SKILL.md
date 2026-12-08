---
name: stats-analysis
description: 価格・外部データを分析する時に使う。分析の手順、手法×局面の表、4層の指標(予想・取引・日・稼ぐ力)、多重検定の補正、技法の辞書への道案内。単調な使い方(1つの数字への依存、局面を分けない使い方)を防ぐ。
---

# 統計分析スキル

## 使う時

仮説の検定、関係の探索、手法の採否、成績の解釈を行う時。実装の前に問いと技法を決める。

毎回の順番は [統計分析の作業手順](../../../docs/workflow/statistician.md)（skill `statistician-workflow`）に従う。この文書は技法の道案内です。

## 必須の手順

1. 問いを「どの量が、どの条件で、どれだけ変わるか」の1文にする。
2. 4層(L1予想の力、L2取引の勝ち、L3日の勝ち、L4稼ぐ力)を同じ行で出す。
3. 期間を発見・確認・直近に分け、試した数をすべて数える。2026-08-29以降は使わない。
4. 記述(分布・欠損・定常性・自己相関)→検定→補正(BH、DSR、PBO)の順。
5. 手法×局面の表を作り、強い局面だけで使う。弱い局面では使わない。
6. 報告に必ず書く: 何を問うたか / どの技法か / 何が分かったか / 何が分からないか / 使う局面・使わない局面・根拠。
7. 偶然か本物かは、数の多さを理由に狭めず分析で判定する（要件24）: 仕組み、期間・銘柄・局面の再現、帰無分布での位置、周辺設定、費用・遅れを変えた時の残り方。1手法を1つの建て方で終えない（建て方違いを全部測る）。
8. 結果は検証記録（skill `verification-record`）に書き、検証のポータル・設計書・コード対応表へ反映する。書き方は skill `doc-writing-ja`。

## 問いから技法を選ぶ

| 問い | 技法(辞書の場所) |
| --- | --- |
| 手順・調査・考え方 | `references/analysis-craft.md` 1〜3 |
| データの癖 | `references/analysis-craft.md` 4、`finance-eda.md` |
| 指標が複数ある | `references/analysis-craft.md` 5 |
| 特徴を作る | `references/analysis-craft.md` 6〜8 |
| 条件付け・局面 | `references/analysis-craft.md` 9 |
| 時系列(単位根、共和分、ボラ、状態) | `references/timeseries-econometrics.md` |
| 学習・検証・過学習・推測 | `references/statistical-learning-inference.md`、`analysis-craft.md` 10 |
| 高頻度・バー・約定 | `references/finance-eda.md` |

## 既存の道具

- `fx_trader.analysis.inference_overfit`: HAC t値、BH、DSR、PBO、SPA。自作の簡易な指標を作る前に使う。
- `scripts/research/layers_regime.py`: 手法×局面×4層。
- `scripts/research/xasset_map.py`、`macro_map.py`: 通貨間・外部要因の関係の地図。

## 辞書の信頼度

辞書3ファイル+実践編は、標準的な教科書の知識からの要約で、原典の本文は未確認の項目が多い。式と閾値は使う前に自分のデータで再計算する。
