## 監査結果（2026-12-03）

要求を6項目に分けて、リポジトリの現状で確かめました。済 2 / 部分 3 / 未 1 / 不能 0。

**クローズ可否: 不可（全項目が済になるまで閉じません）**

### 残っている項目

- [部分] 以前の測定の訂正(甘く出た測定の再測定一覧) → 残り: 影響範囲の一覧
- [未] 残る問題: スプレッド・最小注文の円換算は5銘柄だけ実測 → 残り: 残り9銘柄の実測
- [部分] 残る問題: FX21組の費用 → 残り: FXスプレッド。Issue本文の「未整備」は古い
- [部分] 改善案: 14銘柄スプレッドの測定方法(板の記録から集計) → 残り: 実行

### 済と確認した項目

- 手数料0はBTC・ETH・BCH・LTC・XRP、他9銘柄は片道3bp（根拠: `config/gmo_symbols.toml [fee_oneway_bp]`(checked 2026-12-02)）
- 14銘柄の判定と費用の層が表を読む（根拠: `src/fx_trader/integration/expected_profit.py:25-34`。`tests/integration/test_expected_profit.py:290 test_gmo_fee_table_covers_all_14_leverage_symbols` を実行し2 passed(LINK往復7.0bp、LTC 1.0bp を含む)）

監査の詳細: `docs/features/issue-audit.md`、原表 `results/issues/audit_g*.md`。
