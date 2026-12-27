# バグ報告 2026-12-28（sources・ledger・storage）

## 要約

- 対象: 収集（`src/fx_trader/sources`）と記録の置き場（`src/fx_trader/ledger`、`src/fx_trader/storage.py`）。
- 状態: 有効。確認済みの不具合は1件（修正済み、Issue #245）。同じ種類の未修正の再現が2件ある（次の候補）。
- 最終確認日: 2026-12-28
- 関連: [バグ探索の網羅表](bug-sweep-coverage.md)、[バグハンターの作業手順](../workflow/bug-hunt.md)、[バグ報告の一覧](README.md)

## 方法

- 読みで候補を挙げ、テストで再現した。通信はせず、テスト内の固定の応答だけを使った。
- 直すのは、再現する失敗テストを先に書き、失敗を確認した不具合だけにした。
- 1回の作業は1問題に絞った。同じ種類の別の箇所は、再現まで行って次の候補として残した。

## 確認済み（修正済み）

- 不具合: `sources/__init__.py` の `decimal_value` が、NaN と無限大を数値として返していた（Issue [#245](https://github.com/tomiya7688/fx-trader/issues/245)）。
  - 再現: 修正前は `"NaN"`・`"nan"`・`"sNaN"`・`"Infinity"`・`"-Infinity"`、`Decimal("NaN")`・`Decimal("-Infinity")` の7件が `SourceError` にならなかった（`tests/sources/test_decimal_value.py`、失敗7件を確認）。
  - 期待: 有限でない値は弾く。形の違い（数値でない文字列など）と区別するため、`NonFiniteValue`（`SourceError` の子）を送出する。
  - 影響: 下流の `Quote`・`Bar`・`Execution` の検査（有限の正の値）で最終的に弾かれるため、確認した経路では誤った金額は出なかった。検査を通らない経路では NaN が入りうる。重要度は低〜中。
  - 修正: 変換後に `is_finite()` を調べ、有限でなければ `NonFiniteValue` を送出する（`src/fx_trader/sources/__init__.py`）。
  - 審査で見つかった退行と直した経緯: 最初の修正（コミット `35c6d1d1`）は有限でない値を `SourceError` にしたため、Yahoo の `parse_chart` が出来高・終値・始値の1項目だけの非有限値で応答全体を失敗させた。変更前は `Bar` の `ValueError` で、その1行だけが除かれていた。コミット `69b2eb87` で `NonFiniteValue` を追加し、`parse_chart` は `NonFiniteValue` を1行の欠けとして数えて残りの足を保存するように直した。
  - 同じ修正で、始値が `Infinity` の時に `InvalidOperation` で止まっていた落ちも解消した（今回から、その1行だけ除く）。
  - 退行の扱い: 数値として読めない形の違い（例: `"abc"`）は、従来どおり応答全体を失敗にする。gmo・histdata・fxcm・bitflyer は変更前後とも `SourceError` で応答全体を失敗にし、挙動は変わらない。
  - 件数の出典: 修正前に失敗したテストは、`test_decimal_value.py` で7件（`35c6d1d1`）、`test_yahoo.py` と合わせて5件（`69b2eb87`）と各コミットに記録した。

## 確認済み（未修正・次の候補）

- `sources/gmo_trades.py` の `parse_trades`: 約定の価格と数量を `float()` で読むため、`nan` が通る。再現: 価格 `nan` の行を含むファイルで `price = [nan, 100.0]` が返る。NaN の約定がそのまま `Trades` に入るため、下流の集計が静かに壊れる。
- `sources/gmo_swaps.py` の `parse_calendar`: スワップを `float()` で読むため、`nan` が通る。再現: `swapBuy` が `nan` の行で、`annual_rates` が `(nan, -0.0024…)` を返す。
- 見送りの理由: 1回の作業は1問題に絞る規則のため。次の作業で、2件をまとめて同じ方法（有限性の検査）で直す。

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

- 関連テスト（終了コード0）: `pytest tests/sources tests/test_yahoo.py tests/test_bitflyer.py tests/test_gmo.py tests/test_storage.py tests/ledger` で 242件が通過。
  - 内訳: `tests/sources/test_decimal_value.py` 8件、`tests/test_yahoo.py` 29件（非有限値の1行除外と、形の違いの応答全体失敗を含む）。
- 全テストは、この報告の範囲外（未実行）。
- 整形と検査: 変えた4ファイル（`src/fx_trader/sources/__init__.py`、`src/fx_trader/sources/yahoo.py`、`tests/test_yahoo.py`、`tests/sources/test_decimal_value.py`）に `ruff check` と `ruff format --check` を実行し、どちらも終了コード0。
- 文書の検査: `python tools/check_docs.py docs` は終了コード0（結果: 問題なし）。

## 改善案

- 数値を受け取る共通の関数（`decimal_value`・`float()` の直接の呼出し）を1か所にまとめ、有限性の検査を全取得元で同じにする。
- `gmo_trades` と `gmo_swaps` の `float()` を、有限性を検査する関数へ置き換える（次の候補）。
