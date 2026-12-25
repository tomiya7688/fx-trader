# バグ報告 2026-12-26（allocation）

## 要約

- 目的: `src/fx_trader/allocation` のバグ探索を一巡し、結果を記録します。
- 状態: 有効（2件を確認し、修正と回帰テストを追加）
- 最終確認日: 2026-12-26
- 親ページ: [バグ探索の網羅表](bug-sweep-coverage.md)、[バグハンターの作業手順](../workflow/bug-hunt.md)
- 関連: [バグ報告の一覧](README.md)

## 方法

- 対象: `allocation` の9モジュール（`budget`、`cards`、`config`、`review`、`scoring`、`state`、`status`、`wiring`、`__init__`）を原文で読みました。
- 再現: 候補ごとに、リポジトリ外の作業用スクリプトで実際に呼び、例外の種類を確かめました。
- 2026-08-29 以降のデータは読んでいません。実注文・外部送信もしていません。

## 確認済み

1. `config.load_allocation_config`: `kind_caps` の値が数でない（`"abc"`）と `ValueError`、`kinds` が表でない（`3`）と `AttributeError` になり、宣言の `ConfigError` を上げない。修正済み（変換部を `try` の中へ移し、`ValueError`・`AttributeError` も `ConfigError` にした）。回帰テストは `tests/allocation/test_allocation_config.py`。
2. `budget.past_adverse`: `min_rows=0` で、前の行がない最初の行の空の分位を求め `IndexError` になる。修正済み（最初の行は NaN のまま）。回帰テストは `tests/allocation/test_budget.py`。

## 否定（確認して問題なし）

- `cards.day_cluster_se`: 日ごとの和の長期分散の式を確認。`newey_west_variance` は平均の分散ではなく長期分散を返すため、`sqrt(T·LRV)/N` は正しい。
- `budget.run` の日の止め・予算・証拠金の順序と、`open_notional` の決済の扱いは、`run` と一致することを確認。

- `budget.run` で `adverse` が0になる経路: `cards` の不利な動きは `adverse_floor_bp`（`config/risk_budget.toml` の既定 10.0bp）以上に下限があるため、既定の設定では0になりません（読みで確認）。

## 未確認

- `scoring` と `review` で、NaNの記録が入った時の扱いは、読みのみで再現していません。

## テストの状態

- `tests/allocation`: 98件合格（終了コード0）。
- `ruff format` と `ruff check`（変更ファイル）: 通過。

## Issue

- 1件目: 設定の型の誤り（[#167](https://github.com/tomiya7688/fx-trader/issues/167)）。
- 2件目: `past_adverse` の min_rows=0（[#168](https://github.com/tomiya7688/fx-trader/issues/168)）。
- 修正の commit は `6940c7de`（枝 `fix/bughunt-allocation`）です。
