日時: 2026-12-27 16:08 UTC
領域: src/fx_trader/sources, tests/sources
やった: decimal_value の NaN・無限大を SourceError にする（Issue #245、回帰テスト8件）。報告 docs/reports/bug-report-2026-12-28-sources.md、網羅表を更新
次: gmo_trades.parse_trades と gmo_swaps.parse_calendar の float() の nan を同じ方法で直す（再現済み）
注意: main への反映は未実施（依頼で PR・マージ・main への push はしない）
