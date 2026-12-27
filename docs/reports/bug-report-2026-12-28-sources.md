# バグ報告 2026-12-28（sources・ledger・storage）

## 要約

- 対象: 収集（`src/fx_trader/sources`）と記録の置き場（`src/fx_trader/ledger`、`src/fx_trader/storage.py`）。
- 状態: 確認済みの不具合3件はすべて修正済み（Issue #245の1件と、本作業の2件）。確認済みの未修正はなし。
- 最終確認日: 2026-12-28
- 関連: [バグ探索の網羅表](bug-sweep-coverage.md)、[バグハンターの作業手順](../workflow/bug-hunt.md)、[バグ報告の一覧](README.md)

## 方法

- 読みで候補を挙げ、テストで再現した。通信はせず、テスト内の固定の応答だけを使った。
- 直すのは、再現する失敗テストを先に書き、失敗を確認した不具合だけにした。
- 同じ根（数値の有限性の検査の欠落）の3件を、同じ方法（有限性の検査と既存のSourceError）で直した。

## 確認済み（修正済み）

- 不具合: `sources/__init__.py` の `decimal_value` が、NaN と無限大を数値として返していた（Issue [#245](https://github.com/tomiya7688/fx-trader/issues/245)）。
  - 再現: 修正前は `"NaN"`・`"nan"`・`"sNaN"`・`"Infinity"`・`"-Infinity"`、`Decimal("NaN")`・`Decimal("-Infinity")` の7件が `SourceError` にならなかった（`tests/sources/test_decimal_value.py`、失敗7件を確認）。
  - 期待: 有限でない値は `SourceError`。関数の説明（数値でない値は SourceError）と一致させる。
  - 影響: 下流の `Quote`・`Bar`・`Execution` の検査（有限の正の値）で最終的に弾かれるため、確認した経路では誤った金額は出なかった。検査を通らない経路では NaN が入りうる。重要度は低〜中。
  - 修正: 変換後に `is_finite()` を調べ、有限でなければ `SourceError` にした。

## 修正済み（本作業）

- 不具合: `sources/gmo_trades.py` の `parse_trades` が、約定の価格と数量を `float()` で読み、`nan` や `inf` を通していた。
  - 再現: 価格 `nan` の行を含むファイルで `price` に `nan` が入った。テスト（`tests/sources/test_gmo_trades.py`）で、価格・数量の `nan`・`inf`・`-Infinity`・`1e400` が `SourceError` にならないことを、修正前に失敗として確認した。
  - 修正: 共通の `finite_float`（`sources/__init__.py`）で読み、有限でなければ `SourceError` にする。控えのファイルに非有限の値があれば `fetch_day` が捨てて取り直す（既存の切れた控えと同じ扱い）。
- 不具合: `sources/gmo_swaps.py` の `parse_calendar` が、`swapBuy`・`swapSell` の `NaN`・`Infinity`・文字列の `"nan"` を通していた。
  - 再現: テスト（`tests/sources/test_gmo_swaps.py`）で4件、修正前に失敗として確認した。
  - 修正: `finite_float` で読み、有限でなければ `SourceError` にする。`carry_forward` は取得の失敗を広く捕まえて記録しないため、影響の経路は塞がれる。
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

- 修正前: `tests/sources/test_gmo_trades.py` と `tests/sources/test_gmo_swaps.py` の新規テスト14件（`test_gmo_trades` 6件、`test_gmo_swaps` 4件、`test_decimal_value` 1件の `finite_float` 含む）を先に書き、修正前に失敗を確認した。
- 修正後: `tests/sources`（82件）と、関係する `tests/predict/test_carry_forward.py`・`tests/strategies/test_leadlag.py` を含めて105件が通過（終了コード0）。
- 全テストは今回実行していない。
- 整形と検査: `ruff format` を、変えた6ファイルだけに実行した（`ruff format --check` 通過）。`ruff check src tests` は通過。

## 改善案

- 数値を受け取る共通の関数（`decimal_value`・`finite_float`）を、全取得元で使う。残る `float()` の直接の呼出しは、次の作業で洗い出す。
