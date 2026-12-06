名前: exit-crash
担当: 研究
目的: 全テストが全部合格の後に pytest のプロセスが 0xC0000409 で落ちる原因を特定する(終了時だけ監視して落ちた場所を記録する道具)
場所: scripts/ops/exit_crash_probe.py tests/ops/test_exit_crash_probe.py tests/conftest.py scripts/check.ps1 docs/ENGINEERING.md
枝: settle-early
合意: 検査の合否は変えず、診断の記録を足すだけ
開始: 2026-12-06
更新: 2026-12-06 02:11:56
状態: 完了 2026-12-06
