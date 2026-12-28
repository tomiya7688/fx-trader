# バグ報告 2026-12-28（sources・ledger・storage）

## 要約

- 目的: 収集と記録の置き場で、数値の有限性の検査の欠落を直し、非有限の値が記録や控えを誤らせないようにする。
- 対象: 収集（`src/fx_trader/sources`）と記録の置き場（`src/fx_trader/ledger`、`src/fx_trader/storage.py`）。
- 状態: 確認済みの不具合3件はすべて修正済み（Issue #245の1件と、本作業の2件）。確認済みの未修正はなし。
- 最終確認日: 2026-12-28
- 関連: [バグ探索の網羅表](bug-sweep-coverage.md)、[バグハンターの作業手順](../workflow/bug-hunt.md)、[バグ報告の一覧](README.md)

## 方法

- 読みで候補を挙げ、テストで再現した。通信はせず、テスト内の固定の応答だけを使った。
- 直すのは、再現する失敗テストを先に書き、失敗を確認した不具合だけにした。
- 同じ根（数値の有限性の検査の欠落）の3件を、同じ方法で直した。非有限の値は `NonFiniteValue`（`SourceError` の子）で拒否する。行単位で除くのは Yahoo の `parse_chart` と、使わない日の行だけの `gmo_swaps.parse_calendar`（`wanted` を渡した時。買い・売り・付与日数の非有限を含む）。

## 確認済み（修正済み）

- 不具合: `sources/__init__.py` の `decimal_value` が、NaN と無限大を数値として返していた（Issue [#245](https://github.com/tomiya7688/fx-trader/issues/245)）。
  - 再現: 修正前は `"NaN"`・`"nan"`・`"sNaN"`・`"Infinity"`・`"-Infinity"`、`Decimal("NaN")`・`Decimal("-Infinity")` の7件が `SourceError` にならなかった（`tests/sources/test_decimal_value.py`、失敗7件を確認）。
  - 期待: 有限でない値は弾く。形の違い（数値でない文字列など）と区別するため、`NonFiniteValue`（`SourceError` の子）を送出する。
  - 影響: 下流の `Quote`・`Bar`・`Execution` の検査（有限の正の値）で最終的に弾かれるため、確認した経路では誤った金額は出なかった。検査を通らない経路では NaN が入りうる。重要度は低〜中。
  - 修正: 変換後に `is_finite()` を調べ、有限でなければ `NonFiniteValue` を送出する（`src/fx_trader/sources/__init__.py`）。
  - 審査で見つかった退行と直した経緯: 最初の修正（コミット `35c6d1d1`）は有限でない値を `SourceError` にしたため、Yahoo の `parse_chart` が出来高・終値・始値の1項目だけの非有限値で応答全体を失敗させた。変更前は `Bar` の `ValueError` で、その1行だけが除かれていた。コミット `69b2eb87` で `NonFiniteValue` を追加し、`parse_chart` は `NonFiniteValue` を1行の欠けとして数えて残りの足を保存するように直した。
  - 同じ修正で、始値が `Infinity` の時に `InvalidOperation` で止まっていた落ちも解消した（今回から、その1行だけ除く）。
  - 退行の扱い: 数値として読めない形の違い（例: `"abc"`）は、従来どおり応答全体を失敗にする。gmo（klines・レート）・histdata・fxcm・bitflyer は、非有限の値も `SourceError`（応答全体の失敗）になり、挙動は変わらない。行単位で除く処理は、Yahoo の `parse_chart` と、`gmo_swaps.parse_calendar` の使わない日だけである。`decimal_value` と `finite_float` の全呼出元（bitflyer・fxcm・gmo・gmo_swaps・gmo_trades・histdata・yahoo）を読んで確かめた。
  - 件数の出典: 修正前に失敗したテストは、`test_decimal_value.py` で7件（`35c6d1d1`）、`test_yahoo.py` と合わせて5件（`69b2eb87`）と各コミットに記録した。

## 修正済み（本作業）

- 不具合: `sources/gmo_trades.py` の `parse_trades` が、約定の価格と数量を `float()` で読み、`nan` や `inf` を通していた。
  - 再現: 価格 `nan` の行を含むファイルで `price` に `nan` が入った。テスト（`tests/sources/test_gmo_trades.py`）で、価格・数量の `nan`・`inf`・`-Infinity`・`1e400` が `SourceError` にならないことを、修正前に失敗として確認した。
  - 修正: 共通の `finite_float`（`sources/__init__.py`）で読み、有限でなければ `NonFiniteValue` にする。ファイル全体の失敗になり、1行だけの除外はしない（`gmo_trades` は行単位の除外を持たないため、`"abc"` と同じ扱い）。
  - 控えの扱い（CodeRabbit の指摘への対応）: 非有限の値を含む控えは削除せず残す。取り直しが成功すれば、完成したファイルで置き換える。取り直しが失敗しても、共有の控えは非有限のまま残るため、他の読み手は拒否できる（削除すると欠けとして誤読されていた）。切れた控え（`FetchError`）は従来どおり捨てる。
  - 取り直しが404の時（2026-12-28、CodeRabbitの2回目の指摘を受けた修正）: 非有限の控えが残ったまま取り直しが404になると、従来は `None` を返し、`fetch_days` がその日を黙って除外していた。この場合は `SourceError` にする。控えが無い404は従来どおり `None`（その日はファイルがない）。
  - 検証: `tests/sources/test_gmo_trades.py::test_cached_non_finite_survives_failed_refetch` を修正前に失敗として確認した。`tests/sources/test_gmo_trades.py::test_cached_non_finite_with_404_refetch_is_source_error` を修正前に失敗（`None` が返った）として確認した。
- 不具合: `sources/gmo_swaps.py` の `parse_calendar` が、`swapBuy`・`swapSell` の `NaN`・`Infinity`・文字列の `"nan"` を通していた。
  - 再現: テスト（`tests/sources/test_gmo_swaps.py`）で4件、修正前に失敗として確認した。
  - 修正: `finite_float` で読み、有限でなければ `NonFiniteValue` にする。
  - 範囲外の扱い（CodeRabbit の指摘への対応）: `fetch_history` と `parse_calendar` に `wanted`（使う日かを返す関数）を足した。`carry_forward` は前の日の行から今日の前までを `wanted` に渡す。使わない日の非有限な行だけをその1行で飛ばし、月全体は拒否しない。使う日の非有限な値は従来どおり拒否し、`carry_forward` は記録しない。
  - 検証: `tests/sources/test_gmo_swaps.py::test_non_finite_outside_wanted_days_is_skipped` と `tests/predict/test_carry_forward.py::test_run_forward_ignores_non_finite_outside_used_days` を修正前に失敗として確認した。
- 不具合（2026-12-28、CodeRabbitの2回目の指摘）: ペソ円キャリー台帳は買いと付与日数しか使わないのに、対象日の売りが非有限だけで `run_forward` が失敗し（終了コード1）、記録と配分器が止まっていた。
  - 修正: `parse_calendar` と `fetch_history` に `sell_needed`（既定は真）を足した。台帳の経路（`carry_forward`）だけ偽を渡す。偽の時は使う日の売りの非有限を許し、その売りは有限の0として `SwapRow` に持つ（台帳は売りを書かないため、0が保存や損益に混ざらない）。買いと付与日数の検査は両方の経路で保つ。`wanted` なしの全履歴の経路は、従来どおり両側を検査する。
  - 検証: `tests/sources/test_gmo_swaps.py::test_sell_not_needed_skips_only_unused_sell` と `tests/predict/test_carry_forward.py::test_run_forward_accepts_non_finite_sell_on_used_day` を、修正前（台帳の経路で `sell_needed=False` を渡さない状態）に失敗として確認した。
- 不具合（2026-12-28、CodeRabbitの3回目の指摘）: 台帳の経路（`sell_needed=False`）で、使わない日の付与日数が NaN・無限大だと、売りを0にした後の `int(item["swapDays"])` が `ValueError`・`OverflowError` を送出し、使わない日の行を飛ばす前に止まっていた。その日の記録が止まっていた。
  - 再現: 使わない日の行を `swapSell: "nan"`・`swapDays` を `"nan"`・`"Infinity"`・`NaN`・`Infinity` にした表を読む。修正前は4件とも失敗（`tests/sources/test_gmo_swaps.py::test_unused_day_non_finite_swap_days_is_skipped`、終了コード1）。
  - 修正: 付与日数を `int()` の前に `finite_float` で検査する。使わない日の行は非有限の付与日数でも1行だけ飛ばし、使う日（`wanted` が真）と `wanted` なしの全履歴では `NonFiniteValue`（`SourceError`）で拒否する（`src/fx_trader/sources/gmo_swaps.py`）。付与日数が `"2.5"` などの形の違いは従来どおり `ValueError`。
  - 検証: 修正後、`tests/sources/test_gmo_swaps.py` 12件・`pytest tests/sources tests/predict/test_carry_forward.py tests/ledger` 188件が通過（終了コード0）。
  - 研究用スクリプト（`SourceError` を日単位に閉じ込めない指摘）は直さない。壊れた控えは大きく失敗させる方針のため、研究用スクリプトは非有限を含む控えに当たると `SourceError` で停止する。
- 不具合（2026-12-28、CodeRabbitの「有限な入力からの計算結果が無限大になって台帳に残る懸念」）: 有限でも極端な入力では、`carry_forward.update` の計算結果が非有限になり、台帳へ書かれていた。
  - 再現: 前の日の価格を `1e-310`（正の有限値）にすると、建玉の数 = 元手×倍率÷前の価格 が無限大になり、損益の円が `inf`（0×無限大を経て `nan` も出得る）になった。今の価格が `inf` の場合も、`inf > 0` が真のため通っていた。テスト `tests/predict/test_carry_forward.py::test_update_refuses_non_finite_result` の2件は、修正前に「例外が出ない」で失敗した。
  - 修正: `update` は、台帳へ書く4つの値（価格、スワップ、損益の割合、損益の円）がすべて有限でなければ、書かずに `ValueError` を送出する。台帳ファイルは変わらない。この `ValueError` は、既存の「価格が正でない」と同じ経路で送出され、呼出し元では捕まえないため、プロセスは未処理の例外で止まる（`src/fx_trader/predict/carry_forward.py`）。
  - 検証: 修正後、`pytest tests/predict/test_carry_forward.py` 22件が通過（終了コード0）。`ruff check` と `ruff format` は終了コード0。`update` を直接呼ぶ再現スクリプト（前の価格 `1e-310`）の終了コードは1で、標準エラーに `ValueError: 台帳へ書けない非有限の値です` が出た。
- 補足: 数値でない文字列（`abc` など）の扱いは変えていない。従来どおり `ValueError`（約定は `FetchError`）になる。

## 否定（読みで問題なしと判断した）

- `ledger/journal.py` の `save` と `load`: 同じ鍵の後の行が前の行を訂正する順序（行番号の順）と、注文とモードの全件返却を読んで確かめた。既存の `tests/ledger` は通過。
- `storage.py` の気配・足・約定の読み書き（150〜400行）: `upsert_bars` の `origin_rank` による上書き条件（同じ順位は後の行で上書き、仕様どおり）、`latest_quote` の買値と売値がそろう足の選び方、`iter_quotes`・`iter_bars`・`executions` の範囲の条件（開始以上、終了未満）を読んだ。誤りは見つからなかった。
- `sources/binance_vision.py` の `_to_ms`: 1e14 以上をマイクロ秒とみなす閾値は、2026年の ms（約1.8e12）とマイクロ秒（約1.8e15）を分けられる。
- `sources/gmo.py` の `business_date`: UTC の3時間の繰り上げで、業務日の境目（UTC 21時）を作る。読みの範囲では誤りなし。

## 未確認

- `sources/` の大部分（`dukascopy.py`、`binance_stream.py`、`binance_vision.py` の大半、`yahoo.py`、`yahoo_daily.py`、`fxcm.py`、`histdata.py`、`external_data.py` の `fetch_text` 以外）は、今回は読んでいない。
- `ledger/records.py`、`ledger/report.py`、`ledger/analytics.py` は読んでいない（`tests/ledger` は通過）。
- `storage.py` の `claim_holdout`・`claim_selection_period`・`advance_holdout_boundary`（`BEGIN IMMEDIATE` の並行の扱い）は未読。
- `gmo_swaps.annual_rates` の円の価値の割り方（EUR_USD など円のクロスでない銘柄で、先の通貨の円の価値で割る仕様）は、設計書と照らしていない。

## テストの状態

- 修正前: `tests/sources/test_gmo_trades.py` と `tests/sources/test_gmo_swaps.py` の新規テスト10件、`tests/sources/test_decimal_value.py` の `finite_float` のテストを先に書き、修正前に失敗を確認した。
- 関連テスト（修正後、終了コード0）: `pytest tests/sources tests/test_yahoo.py tests/test_gmo.py tests/test_bitflyer.py tests/test_storage.py tests/ledger tests/predict/test_carry_forward.py tests/strategies/test_leadlag.py` で 276件が通過。
  - 内訳: `tests/sources/test_decimal_value.py` 9件、`tests/sources/test_gmo_trades.py` と `tests/sources/test_gmo_swaps.py` の計17件（新規10件を含む）。
- 全テストは、この報告の範囲外（未実行）。
- 整形と検査: 変えた8ファイル（`src/fx_trader/sources/` の `__init__.py`・`yahoo.py`・`gmo_trades.py`・`gmo_swaps.py`、`tests/test_yahoo.py`、`tests/sources/test_decimal_value.py`・`test_gmo_trades.py`・`test_gmo_swaps.py`）に `ruff format --check` と `ruff check` を実行し、どちらも終了コード0。
- 2026-12-28の2回目の修正の検証: `pytest tests/sources tests/predict/test_carry_forward.py tests/ledger` は終了コード0で184件が通過（`.venv/Scripts/python.exe -m pytest -q -p no:cacheprovider ...`）。`tests/predict` 全体・`tests/ops/test_allocator_forward.py`・`tests/allocation` は別に実行した（結果は完了報告に記録）。
- 整形と検査（2回目）: 変えた6ファイル（`src/fx_trader/sources/gmo_swaps.py`・`gmo_trades.py`、`src/fx_trader/predict/carry_forward.py`、`tests/sources/test_gmo_swaps.py`・`test_gmo_trades.py`、`tests/predict/test_carry_forward.py`）に `ruff format --check` と `ruff check` を実行し、どちらも終了コード0。
- 文書の検査: `python tools/check_docs.py docs` は終了コード0（結果: 問題なし）。

## 改善案

- 数値を受け取る共通の関数（`decimal_value`・`finite_float`）を、全取得元で使う。残る `float()` の直接の呼出しは、次の作業で洗い出す。
