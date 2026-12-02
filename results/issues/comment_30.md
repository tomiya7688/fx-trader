## 監査結果（2026-12-03）

要求を16項目に分けて、リポジトリの現状で確かめました。済 5 / 部分 9 / 未 2 / 不能 0。

**クローズ可否: 不可（全項目が済になるまで閉じません）**

### 残っている項目

- [部分] 候補ごとに版ID・親版・変更点・仮説ID・データ/コード版・作成/凍結時刻・学習範囲を保持 → 残り: 系譜の項目
- [部分] 異なる戦略/商品も独立した仮想台帳を持ち、同じ市場時刻・資金・費用・制約で対照比較 → 残り: 一般化
- [部分] 採用前に費用後期待値・日勝率と区間・総円損益・稼働率・最大DD/CVaR・最悪日・較正・費用/遅延耐性を同一条件で比較 → 残り: 指標の追加
- [部分] 日勝率だけの向上・取引日削減だけの向上・試行数の増加による偶然を排除 → 残り: 接続
- [部分] 複数候補は選択バイアスを補正し新しい前向き期間で評価 → 残り: 補正
- [部分] 既存の仮想口座内で採用/却下/保留/再研究/停止/復元を自動判断 → 残り: 3状態
- [未] 現行版の悪化時に安全に仮想判定から外し、旧版復元または見送り → 残り: 実装
- [部分] 研究口座は負の期待値・未採用でも仮定を明示して評価、判定口座は現実の条件。実取引の承認・リスク・発注権限は変更しない → 残り: 仮定の記録
- [未] 完了: 悪化検出後の復元 → 残り: 実装
- [部分] 完了: 仮想から実注文不可をE2Eで検証 → 残り: E2E
- [部分] 完了: 判定理由と版系譜を既存台帳に残す → 残り: 記録

### 済と確認した項目

- 現行の昇格条件を下げない。標本不足なら保留（根拠: `judge_portfolio` は `promotion_min_days` に達するまで判定せず(`test_new_portfolio_waits_as_candidate`)、`promotion_max_days` で落とす(`test_promotion_after_min_days`)）
- 既存建玉は当初の規則で扱う。旧版・不採用版の記録を失わない（根拠: `tests/paper/test_promotion.py::test_open_position_keeps_its_conditions`、`test_previous_positions_not_compared`(`signals.py::_own_pnl`)）
- 完了: 同一期間の新旧比較、改善版の仮想昇格、標本不足の保留（根拠: `tests/paper/test_promotion.py::test_promotion_after_min_days`、`test_new_portfolio_waits_as_candidate`）
- 完了: 悪化版の却下（根拠: `test_rejected_candidate_not_retried`、`test_promotion_boundaries`）
- 完了: 再起動時の重複なし（根拠: `test_restart_same_choice`(状態を保存せず毎回再計算する設計)）

監査の詳細: `docs/features/issue-audit.md`、原表 `results/issues/audit_g*.md`。
