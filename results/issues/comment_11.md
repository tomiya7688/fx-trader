## 監査結果（2026-12-03）

要求を9項目に分けて、リポジトリの現状で確かめました。済 5 / 部分 2 / 未 2 / 不能 0。

**クローズ可否: 不可（全項目が済になるまで閉じません）**

### 残っている項目

- [部分] paper/run-virtualの生死監視 → 残り: 監視・通知
- [部分] late/no_bar/quote_tail/model_errorの日次分率、欠け日検知 → 残り: model_errorの分率
- [未] 記録容量とバックアップの実測・保持方針(10GB/年・68GBは要確認) → 残り: 実測と方針
- [未] 完了: 連続運転の記録 → 残り: 全部

### 済と確認した項目

- 建玉・台帳の再起動復元と照合（根拠: tests/paper/test_store.py:test_open_state_is_rebuilt_from_appended_rows,test_open_state_keeps_old_day_positions、test_runner.py:test_restart_settles_positions_from_bars,test_restart_keeps_the_exit_method）
- 重複建玉防止（根拠: test_runner.py:test_restart_resumes_without_duplicates、test_store.py:test_replay_is_idempotent）
- 障害注入・復元（根拠: test_runner.py:test_ledger_failure_stops_entries,test_broken_model_does_not_stop_other_versions,test_busy_market_gives_no_bar_and_continues、test_store.py:test_append_is_atomic）
- 価格/板記録の生死監視（根拠: scripts/ops/check_recorders.py(停止があれば終了コード1)、freshness.py）
- 保留(paper大規模移行・状態画面)を維持し、触る場合は設計判断を先に記録（根拠: roadmap.md/ADR-0005）

監査の詳細: `docs/features/issue-audit.md`、原表 `results/issues/audit_g*.md`。
