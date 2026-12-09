# 判断記録の一覧

## 要約

- 目的: 重要な判断の記録を一覧にします。
- 状態: 最新
- 最終確認日: 2026-12-09
- 親ページ: [設計書の目次](../README.md)
- 関連機能・ADR: 下の表

| 番号 | 判断 | 状態 |
| --- | --- | --- |
| [ADR-0001](0001-structure.md) | Pythonの1つのアプリにする | 承認 |
| [ADR-0002](0002-brokers.md) | 接続先の業者 | 承認 |
| [ADR-0003](0003-virtual-account.md) | 仮想口座をソフト内に作る | 承認 |
| [ADR-0004](0004-status-screen.md) | 状態の画面はPySide6で作る | 採用 |
| [ADR-0005](0005-two-implementations.md) | 2つの実装はmainを正本にして機能ごとに移す | 取り下げ |
| [ADR-0006](0006-research-bots.md) | Grok botの3案は、定期の担当としては今は作らない | 採用 |
| [ADR-0007](0007-daily-graph.md) | 手順のグラフは標準ライブラリで作る | 承認 |
| [ADR-0008](0008-canonical-cost-and-risk-budget.md) | 費用は1つの正本から引き、建玉はリスク予算で決める | 提案 |
| [ADR-0009](0009-shared-queue-contract.md) | 共通キューとの接点は起動スクリプトと環境変数だけにする | 採用 |
