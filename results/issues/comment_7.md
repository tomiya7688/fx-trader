## 監査結果（2026-12-03）

要求を9項目に分けて、リポジトリの現状で確かめました。済 2 / 部分 5 / 未 2 / 不能 0。

**クローズ可否: 不可（全項目が済になるまで閉じません）**

### 残っている項目

- [部分] BCH/LTC現物の確認 → 残り: 現物の根拠
- [部分] 一部FX最小数量の不一致 → 残り: 21組の公式最小数量との照合
- [未] predict/backtest.py・portfolio.pyとpaperの浮動小数/10進数差を同一取引列で測定 → 残り: 同一取引列での差
- [部分] 業者の丸め・数量刻み・費用計上規則の統一 → 残り: 統一と境界値テスト
- [未] money_groupsの追加円ペア漏れと上限適用 → 残り: 確認と修正
- [部分] 完了: 修正前後の損益差 → 残り: 数値
- [部分] 完了: 境界値テスト、仮想口座とバックテストの照合 → 残り: 境界値(最小数量・刻み)テスト

### 済と確認した項目

- 暗号レバレッジ手数料(適用日・商品・口座種別付き)（根拠: config/gmo_symbols.toml(14銘柄 fee_oneway_bp、checked=2026-12-02、BTC/ETH/BCH/LTC/XRP=0、他3bp)、docs/reports/r8-fee-correction.md）
- FX手数料の公式一致（根拠: gmo_symbols.toml fx_fee_oneway_bp(21組0.2bp)、fx-pro-review.md D7「対応済み」、テストあり）

監査の詳細: `docs/features/issue-audit.md`、原表 `results/issues/audit_g*.md`。
