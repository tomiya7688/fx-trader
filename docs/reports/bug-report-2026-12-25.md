# バグ探索の報告（2026-12-25）

## 要約

- 目的: バグ探索の一巡として、費用の正本（`src/fx_trader/costs/canonical.py`）を実際の操作順で確かめた結果を記録します。
- 状態: 有効
- 最終確認日: 2026-12-25
- 親ページ: [バグハンターの作業手順](../workflow/bug-hunt.md)
- 関連: [バグ探索の網羅表](bug-sweep-coverage.md)、[バグ報告の一覧](README.md)

## 方法

- 対象の流れ: `roundtrip_cost_bp`（費用の1件）→ `CostModel.table` → `_spread`（価格差）・`_slip`（滑り）・`margin_carry_bp`（持ち越し）。設定は `load_cost_model` と `load_fx_cost_model` が読む。
- 確かめた方法:
  1. 既存テスト `tests/costs`（29件）を実行。結果: 29件通過（終了コード0）。
  2. 一時スクリプト（リポジトリの外、`E:/program_files/soft/claude/tmp/bugsweep/probe_costs.py`）で、銘柄（BTC・ETH・未知の銘柄）と建玉（1千円〜10億円）を変えて費用を計算。未知の銘柄は保守側の値（手数料の最大、価格差の最大、仮定の印）になることを確認。
  3. FX（`gmo_fx`）の模型で1件の費用を計算。滑りは設定の `slip_roundtrip_bp = 0.0`（`config/cost_model.toml` の `[fx]`）どおり。
  4. 手数料0の銘柄（BTC・ETH・BCH・LTC・XRP）は `config/gmo_symbols.toml` のコメントどおり（設計の意図）。
- 確認の範囲外: 一時スクリプトは残していません（`E:/program_files/soft/claude/tmp/bugsweep/` の下にだけある）。

## 確認済み（Issue番号）

- 該当なし。再現した不具合はありません。

## 否定（理由）

- 未知の銘柄の費用が0になる、建玉が大きいほど費用が下がる、といった疑いは、probeの値（例: BTC 1千円→1億円の滑り 0.0→25.4bp、未知の銘柄の手数料 6.0bp）で否定しました。滑りは建玉とともに単調に増えています。
- 手数料0の銘柄は、設定ファイルの説明と一致しています（不具合ではない）。
- FXの滑り0は設定の値どおりです。設計の意図（滑りは呼び出し側が測る）と合っています。

## 未確認（何が分からないか）

- 費用の表を呼び出す側（取引・予想）の経路は、この作業では確かめていません（網羅表の `trading`・`predict` の担当）。
- 遅れの分（`delay_bp`）が実際の入力でどの値になるかは確かめていません。

## テストの状態

- `tests/costs`: 29件通過。
- `ruff check`（`src/fx_trader/costs`、`tests/costs`）: 合格。
- `ruff format --check`（`src/fx_trader/costs`）: 合格（2ファイル整形済み）。
- `scripts/ops/check_code_doc_map.py`、`scripts/ops/check_parts_ledger.py`、`tools/check_docs.py`: いずれも終了コード0。

## 改善案

- `costs` の表を呼び出す経路（取引・予想）を、次の一巡で網羅表に沿って確かめる。
- 費用の境界値（建玉の下限・上限の外、保有が長い時の持ち越し）を、回帰テストとして固定するかは、次の作業で判断する。
