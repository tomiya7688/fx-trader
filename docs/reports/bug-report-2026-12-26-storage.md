# バグ報告 2026-12-26（bars・backfill・storage・quality）

## 要約

- 対象: `src/fx_trader/bars.py`、`backfill.py`、`storage.py`、`quality.py` の4モジュール。
- 状態: 有効。確認済みの不具合は0件。直したものはなし。
- 最終確認日: 2026-12-26
- 関連: [バグ探索の網羅表](bug-sweep-coverage.md)、[バグハンターの作業手順](../workflow/bug-hunt.md)

## 方法

- 4モジュールを全行読んだ。重視した経路は、足の時刻、未完成の足の混入、重複と欠けの扱い、未来の値が過去の足に入る経路。
- 既存テスト（`tests/test_bitflyer.py`、`test_storage.py`、`test_quality.py`、`test_recorder.py`、`test_live_bars.py`、`test_yahoo.py`、`test_gmo.py`、`test_fxcm.py`、`test_histdata.py`）を実行した。結果は169件合格、終了コード0。
- 再現スクリプトはリポジトリの外の一時フォルダに置いた（リポジトリには含めない）。約定から作る1分足について、増分の作り直しと全体の作り直しを比べた。結果は一致（5本、差なし）。
- 作業は `fix/bughunt-bars`（origin/main から作成）で行った。データベースへの書込みと通信はしていない。2026-08-29より後のデータは読んでいない。

## 確認済みの不具合

- なし。

## 否定した候補（再現で確かめたもの）

- 約定の増分の作り直し（`rebuild_execution_bars`）: 最初の分と最後の分（または現在の分）を除き、前回より後の約定がある分から作り直す。増分と全体が一致することを再現で確認。

## 読んだだけの候補（再現していないため未確認）

[作業手順](../workflow/bug-hunt.md)の決まりにより、コードを読んで問題なしと見ただけのものは否定にしません。

- 未完成の足の混入（`backfill_klines`、`backfill_fxcm`、`backfill_yahoo`）: 読みでは、足の終わり（開始+長さ）が現在時刻以下のものだけを保存し、当日の営業日は完了として記録しない。
- 保存の重複（`storage.upsert_bars`、`save_executions`）: 読みでは、主キーと `INSERT OR IGNORE` で同じ足・約定は1件になり、上書きは優先順位（`origin_rank`）が同じか高い場合だけ。
- 期間の境目（`advance_holdout_boundary`、`claim_holdout`）: 読みでは、使用の記録と重なる期間は拒否し、境目は後ろに戻らない。
- `quality.assess` の重複入力: 読みでは、呼出元（`reports.py`、`predict/evaluate.py`）は `Store` の1つの価格種別を渡し、主キーにより重複しない。

## 保留（設計の判断。直していない）

- `bars.MinuteBarBuilder`: 同じ分で、時刻が古い気配が後から届いた場合、始値は変えず高値と安値だけを更新する。既存テスト `test_late_quote` の注釈がこの仕様を明示している。時刻順の始値にする場合は、仕様の変更として設計書と合わせて決める。
- `Store.latest_quote_close`: 呼出元は `paper/signals.py` の `LiveRates.at`（仮想口座の円換算）。`<=` で比べるため、呼出元は `ts_ms - MINUTE_MS` を渡し、作りかけの足を使わないようにしている。直すものはない。

## 未確認（理由つき）

- `backfill_klines` の失敗の連続と飛ばし（`skipped` の日付計算）: 完了していない日が途中に挟まる場合の振る舞いを、再現していない。読みだけ。
- `backfill_fxcm` の週の開始日の近似（1月1日から週数で求める）: 取得元の週の定義を原文で確かめていない。
- `backfill_executions` の400の判定と時刻の基準（`TimeBasisError`）: 既存テストの範囲で見たが、新しい再現は作っていない。
- `quality.assess` の境界（休場、時間外、`known_first_ms`）: 読みのみ。

## テストの状態

- 既存テスト 169件 合格（終了コード0、2026-12-26、`tests/test_bitflyer.py` ほか9ファイル）。
- `ruff format --check` 4ファイル整形済み（終了コード0）。`ruff check` 通過（終了コード0）。
- 修正はないため、回帰テストは追加していない。

## 改善案

- `backfill_klines` の飛ばし日付と、完了していない日が挟まる場合の再現テストを作る。
- `MinuteBarBuilder` の始値の扱いを、設計書で決める（時刻順にするかどうか）。
