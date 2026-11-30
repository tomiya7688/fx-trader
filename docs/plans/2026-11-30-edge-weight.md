# 建玉の重み付けの実装計画

> **実装担当向け:** `superpowers:subagent-driven-development` で、作業を順に実装します。各作業はテストを先に書きます。

## 要約

- 目的: 「取引を絞るのではなく、重み付けを入れる」（利用者の指定、2026-11-30）を実装します。純期待値（期待値の大きさ−費用）に応じて建玉の大きさを連続的に変えます。
- 状態: 実施中
- 最終確認日: 2026-11-30
- 設計: [建てる判定](../features/prediction-entry.md#建玉の重み付け提案)、[予算とリスク](../features/risk-and-allocation.md#損切りと注文数量)

**構成:** 既存の部品に最小の追加をします。新しいパッケージはありません。

| 部品 | 追加するもの |
| --- | --- |
| `predict/backtest.py` | `EdgeWeight`（設定の型）、`Costs.edge_weight`、`Trade.weight`、`simulate` の `weight`（足の位置ごとの重み） |
| `predict/decision.py` | `entry_weight`。decideと同じ期待値と費用で重みを返す |
| `predict/config.py`、`config/predict.toml` | `[edge_weight]`（`enabled`、`scale_costs`、`w_max`、`w_min`）。省略は無効 |
| `predict/evaluate.py`、`predict/registry.py` | 合図の `weight` 列の作成と保存。`predict_latest` の `Prediction.weight`。旧い合図は重み1で読む |
| `predict/portfolio.py` | `_Table.weight`、`_usable` で重み0を除く、`_run_account` の数量に `min(w, 1)` を掛ける、多数決の基準は重み1 |
| `trading/risk.py`、`runtime/entry.py` | `SizeInput.weight`。数量に `min(w, 1)` を掛けて切り下げる |
| `predict/metrics.py`、`predict/compare.py`、`cli.py` | `weight_comparison`。`compare` の前後に、重みを使う側と使わない側を選べる引数 |

## 全体の条件

- 重み付けは既定で無効です。無効の時は、全部の重みが1で、今までと完全に同じ結果です（既存のテストが全部通る）。
- 重みは、予測の時刻に分かる値（期待値、費用）だけで決めます。
- テストは `data/` とネットワークを使いません。
- `features.py` と `sources/yahoo.py` は変えません。`cli.py` と `storage.py` の変更は最小にします。
- 確認は、`ruff format --check .`、`ruff check .`、`pytest -p no:cacheprovider` を実行し、どれも終了コード0にします。

## 作業

1. テストを先に書く: `entry_weight`（単調、上限、下限、decideが建てない行は0、有限でない値は0、無効は1）、設定の読み込み、`simulate` の重み（損益に掛かる、重み0は建てない、重みなしは同じ）、合図の保存と旧い合図の読み込み、口座の模擬の数量、`size_order`、`metrics.weight_comparison`、`compare`。
2. `EdgeWeight`、`entry_weight`、設定を実装する。
3. `simulate`、評価（`_score`、合図の保存）、`predict_latest` を実装する。
4. 口座の模擬（`_run_account`）と運用（`size_order`、`runtime/entry`）を実装する。
5. `metrics`、`compare`、`cli` の引数を足す。設計書と目次を更新する。

## 判断の記録

設計書に書いていない点は、最小の解釈を選びました。値は提案で、利用者の承認はまだです。

| 番号 | 論点 | 判断 |
| --- | --- | --- |
| 1 | 費用 | decideに渡す値（`費用×edge_margin`）と同じ値を使う。decideが建てない行の重みが必ず0になり、向きと整合する |
| 2 | 重みの上限と口座 | 模擬の売買の損益には重みをそのまま掛ける（`w_max` まで）。口座の模擬と運用は、損失と証拠金の上限が先なので `min(w, 1)` を掛ける。重みを掛けた数量は上限を超えない |
| 3 | 切り下げ | 重みを掛けた後で最小数量の単位に切り下げる。満たなければ今までと同じ `lot` で建てない |
| 4 | 多数決の基準 | 重み付けの対象外とし、重み1で比べる。模型の合図だけを重み付けの効果として見る |
| 5 | 有無の比較 | 重みなしは、向きのある合図を全部重み1で建てる再模擬。重みありの取引を割り戻さない（建てる取引の集合が違うため） |

## 未実装

- 重みの値（`scale_costs` などの初期値）の、過去データでの選び直し。
- 状態の画面と記録（ledger）への重みの表示。
