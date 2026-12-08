---
name: statistician-workflow
description: fx_traderで統計分析・検定・手法の採否・前向きの判定をする時と、統計の担当として「次」を受けた時に、最初に使う毎回の手順。参照、結果を見る前の固定、固定のコミット、先読みの検査、測定、偶然か本物かの判定、記録、反映を順に行い、順番と記入の抜けは scripts/research/stats_gate.py で検査する。
---

# 統計分析の毎回の手順

正本は [統計分析の作業手順](../../../docs/workflow/statistician.md) です。開いて、各段の完了条件を満たしながら進めます。技法は [stats-analysis](../stats-analysis/SKILL.md)、研究の決まりは [quant-research](../quant-research/SKILL.md) にあります。

1. 開始: `lifecycle.py start`、`knowledge.py brief` と `find`、`check_recorders.py`、日付が来た判定の確認、担当の宣言。
2. 結果を見る前に、問い、仕組みと反証、期間、指標と合否、費用、試す数、判定の回数、検出力を固定します。
3. 決まりだけをコミットし、`python scripts/research/stats_gate.py order --prereg <決まり> --result <結果>` を通します。
4. 欠けと先読みのテストを、実装の前に書きます。
5. 測定は `fx_trader.analysis.inference_overfit` を使い、4層の指標、手法×局面、元手10万円の円を出します。
6. 偶然か本物かを7項目で判定し、否なら分解して次の手を測ります。
7. 検証記録を書き、`python scripts/research/stats_gate.py record <記録>` を通します。
8. 整形、テスト、文書の検査、レビュー、次の仕事、作業ログ、反映、`lifecycle.py finish`。

書き始める前に、手順書の「このリポジトリで実際に起きた誤り」の表を読みます。
