# バグ探索の報告（2026-12-25、取引の費用の経路）

## 要約

- 目的: `src/fx_trader/trading` で費用（`roundtrip_cost_bp`・`CostModel`・`Costs`）を呼ぶ経路を、実行順に確かめた結果を記録します。
- 状態: 有効（注意点1・2は修正済み。注意点3は未修正で記録）
- 最終確認日: 2026-12-25
- 親ページ: [バグハンターの作業手順](../workflow/bug-hunt.md)
- 関連: [バグ探索の網羅表](bug-sweep-coverage.md)、[費用の正本の報告](bug-report-2026-12-25.md)、[バグ報告の一覧](README.md)

## 方法

- 基点: `origin/main`（bf7f9741）の作業コピー `E:/projects/worktrees/trading-cost-path/fx_trader`。
- 確かめた経路（実行順）:
  1. 段階A: `stage_a_run.run_stage_a` → `run_trader_range` → `run_trader`（`stage_a_trader.py`）。費用は `default_cost` → `roundtrip_cost_bp`（`costs/canonical.py`）。損益は `notional × bp / 1e4` で円にし、`pnl = gross − cost`。
  2. 費用の関門: `run_trader` の `edge_bp = (2p−1)·σ·1e4 − edge_margin·total_bp`。
  3. 発見期間: `stage_a_rows.joined_rows_to_discovery` → `stage_a_discovery.score_and_count_on_discovery`、`stage_a_run_discovery.evaluate_on_confirm`、`stage_a_discovery_trade.run_discovery_trade`（費用はbpで引き、`k = notional/1e4` で円に換算）。
  4. 仮想口座: `virtual.py` の `_fill_entry`・`_settle`（手数料・建値の手数料の配分・現金の増減）。
  5. 判断の入口: `risk.decide_entry` の `entry_cost`（`predict/decision.py`、価格の単位）。
- 実行した確認:
  - 既存テスト `tests/trading` と `tests/costs`: 265件通過（終了コード0）。
  - 一時スクリプト（リポジトリの外の scratchpad）で、費用の数字を確認。
    - FX（USD_JPY）の価格差: JST 5時 6.149bp、JST 0時 0.204bp（設定の表と一致）。
    - 持ち越し: JST 5時→7時は1回（4bp）、6時30分→7時30分は0、JST 5時→翌7時は2回（8bp）。
    - 合計 = 手数料 + 価格差 + 滑り + 持ち越し + 遅れ（全銘柄で一致）。
    - 手数料: DOT 往復6bp、USD_JPY 往復0.4bp（片道の2倍）。
    - 滑り: BTC 10万円0.5bp、20万円1.64bp、1億円18.69bp（最後の区間の傾きで延長、仮定の印あり）。
    - `spread_in_price=True` で価格差0、仮定の印なし。
    - 誤った取引所（BTCをgmo_fx）は `ValueError`。
  - 取引器の一件（ETH_JPY、空売り、価格1%下落）: 粗損益 +1000円（向きは正）、費用 110円（価格差48・滑り22・持ち越し40・手数料0）、`default_cost` と `roundtrip_cost_bp("ETH")` の合計が一致。
  - 最小注文: 暗号資産 ETH_JPY は 0.01、為替 USD_JPY は 100。

## 確認済み（Issue番号）

- 該当なし。再現テストが失敗する不具合はありませんでした。直したものはありません。

## 否定（理由）

- 費用の二重計上: `run_trader` は費用を1回だけ引きます。始値に足す処理はなく、`delay_bp` は0です（`DELAY_BARS = 0`）。発見期間の `DiscoveryRow.cost_bp` も1回だけ引かれます。
- bpと円の取り違え: 段階Aは `notional × bp / 1e4`、発見期間は `k = notional/1e4` で換算しており、どちらも正しい単位です。
- 向き（建て/決済）: 空売りの損切りは高値、ロングは安値で判定し、ギャップは始値で決済します。空売りの粗損益の符号は正しいことを確認しました。
- 仮想口座: 建て時の手数料は現金から引き、決済時は決済の手数料と建値の手数料の残りの按分（`entry_fee_left × share`）だけを引きます。二重計上はありません。
- 銘柄の取り違え: `default_cost` は暗号資産の `_JPY` を外してから費用表を引きます。手数料・価格差・滑り・最小注文の表で、同じ銘柄名が使われることを確認しました。

## 注意点（未修正。再現テストで決まるものではない）

1. 為替の最小注文と円の換算（`stage_a_trader.run_trader`）【修正済み】
   - 事実: 最小注文の単位を `unit_jpy = rule.min_units × r["c0"]` で作っていました。`c0` は見ている通貨の価格です。
   - 事実: `config/scoreboard.toml` の為替の銘柄に `EUR_USD` があります。EUR_USD の `c0` はUSDの価格なので、単位が「円」になっていません。損益も、円の建玉に対する価格比で計算します（%は通貨によらず正しい）。
   - 影響: 円建ての最小注文の切り下げが、EUR_USD では実際の最小注文（100通貨 × USD/JPY）とずれます。
   - 対応: 修正。`unit_jpy = min_units × c0 × quote_jpy` とし、`quote_jpy` は判断時刻以前の最後のUSD_JPY等の終値（`attach_quote_jpy`、1足分より古ければ無し）。無ければ建てず `no_rate` と数えます。損益の円（建玉 × 価格比と費用の bp）は建玉が円のため誤りはありませんでした。発見期間（`stage_a_discovery_trade`）は bp と建玉の円だけを使うため対象外です。
2. 設計書と既定値のずれ（`stage_a_trader.py` と `docs/features/stage-a-trader.md`）【修正済み】
   - 事実: `TradeRule` の説明文は `share` の既定が2.0、`max_leverage` の既定が2.0、`min_units` の既定が「為替の1000」と書いています。コードの既定は `POSITION_SHARE = 1.0`、`MAX_LEVERAGE = 1.0`、`FX_MIN_UNITS = 100.0` です。
   - 影響: 数字の解釈の誤り（費用の計算ではない）。
   - 対応: 修正。既定値（share 1.0、max_leverage 1.0、min_units 100）は変えず、説明文だけを今の値に合わせました。
3. `DiscoveryRow.cost_bp` の既定値が0.0（`stage_a_discovery.py`）
   - 事実: 費用を渡し忘れても黙って0になります。現在の呼び出し元（`stage_a_rows.py`）は必ず渡しています。
   - 対応: 未修正。既定値を必須にすると呼び出し側の変更が要るため、次の作業で判断します。

## 未確認（何が分からないか）

- 取引器の全機能（条件の組み合わせ、損切りの窓あき以外の順序、日次の集計）は、既存テストの範囲でだけ確認しました。
- 仮想口座の為替レートの換算（決済時のレートを損益に使う扱い）が意図どおりかは、この作業では判断していません。
- `EUR_USD` が実際に取引器へ入る経路（どの実行が為替の全銘柄を渡すか）は、この作業では確かめていません。上の注意点1は、入ることを前提にした指摘です。

## テストの状態

- `tests/trading` と `tests/costs`: 265件通過（終了コード0）。
- 一時スクリプト2本はリポジトリの外（scratchpad）にあり、コミットしていません。

## 改善案

- 注意点1は、為替の銘柄を取引器へ通す前に、円換算の設計を `docs/features/stage-a-trader.md` に書いてから直します。
- 注意点2は、既定値を変えず説明文だけを今の値に合わせます。
- 費用の境界値（建玉の下限・上限の外、保有の長い時の持ち越し、JST 5時〜7時の価格差）を回帰テストとして固定します。
