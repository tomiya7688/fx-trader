# fx-trader

FX・暗号資産・株の自動売買を研究するシステムです。元手10万円・年100万円は目標で、投資助言ではありません。実注文と送金は行いません。最終の判断は、前向きのペーパー取引で行います。

## 読む順番

1. [目標と恒常の指示](docs/requirements.md)
2. [次の仕事](docs/workflow/next.md)
3. [目標との差（円と複利の逆算）](docs/features/goal-arithmetic.md)
4. [設計書の目次](docs/README.md)、[開発の進め方](docs/roadmap.md)

今の優先は Issue #53（子 #48〜#52）です。

## 作業の前

```
python scripts/knowledge.py brief
python scripts/knowledge.py find <語>
```

## 記録の確認

```
python scripts/ops/check_recorders.py
```

記録は利用者のパソコンで動きます。クラウドには保存先がないため、止まって見えるのは正常です。

## 前向きの確認

- 決済日の流れ: `scripts/research/flow_forward_run.py`
- 取引所間の価格差: `scripts/research/flow_xlag_forward_run.py`
- 先行遅行の取得: `scripts/collect/xlag_ticks.py`

## 結果の場所

- `results/`（`results/flows/`、`results/analysis/` など）
- [取引所間の遅れ](docs/features/cross-venue-lag.md)

秘密情報は置きません。データは `data/` に置き、リポジトリには入れません（`.gitignore` で除外）。
