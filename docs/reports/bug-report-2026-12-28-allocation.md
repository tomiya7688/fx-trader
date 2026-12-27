# バグ報告 2026-12-28（allocation・持ち高の大きさ）

## 要約

- 目的: 資金配分・持ち高の大きさ・束ねの金額計算を探索し、結果を記録します。
- 状態: 有効（1件を確認し、再現テストを先に書いて失敗を確かめてから修正）
- 最終確認日: 2026-12-28
- 親ページ: [バグ探索の網羅表](bug-sweep-coverage.md)、[バグハンターの作業手順](../workflow/bug-hunt.md)
- 関連: [バグ報告の一覧](README.md)、[バグ報告 2026-12-26（allocation）](bug-report-2026-12-26.md)

## 方法

- 対象: `allocation/budget.py`（配分器の `run`・`fixed`・`reprice`・`past_adverse`・`floor_quantity`）、`integration/sizing.py`、`flows/settle_sizing.py`、`integration/allocation_growth.py`、`predict/stream_sizing.py` を原文で読みました。
- 再現: 作業用の実行で、NaN と 0 の不利な動きを与えて `budget.run` の建玉を確かめました（円換算は元手10万円、倍率2、日の予算5,000円、価格100）。
- 2026-08-29 以降のデータは読んでいません。実通信・実注文もしていません。

## 確認済み

1. `budget.run`: 不利な動き（`adverse`）が NaN か 0 の取引で、日の予算の上限が外れる。`min()` は NaN を無視し、0 では除算が無限大になるため、建玉が `min(最適点, 証拠金の空き)` まで膨らむ。
   - 再現（修正前）: 不利な動きが `[nan, 0.2, 0.0]` の3件で、NaN と 0 の件がそれぞれ建玉 99,900円 になった（予算÷不利な動き = 25,000円 を超える）。
   - 修正: 不利な動きが有限で0より大きくない取引は、「日の予算」の理由で見送る（安全側の既定値）。`run` の処理の説明も更新。
   - 回帰テスト: `tests/allocation/test_budget.py::test_missing_or_zero_adverse_is_skipped_and_budget_still_binds`。修正前は失敗、修正後は成功。

## 否定・未確認（この作業では不具合としない）

- `floor_quantity` と `simulate_trades` の切り下げ: `+1e-9` の有無の差は、刻みの1単位分だけ小さく建てる差です。上限を超えないため、金額の危険は増えません。修正しない。
- `walk_fill_bp` の「約定なしで滑り0」: 入りの約定 `k` 自身が同じ側に含まれるため、数量が0の約定を除けば約定なしの経路は起きません。修正しない。
- `stream_sizing.vol_target` の全期間の中央値: docstring の「直前の窓」と食い違う未来参照の疑いがあります。ただし、このファイルの説明で意図した設計かを確かめていません。未確認として網羅表に残します。
- `integration/limit_fill.py` とドル建て銘柄の数量換算、`simulate_daily` の NaN の伝播: 呼出元の入力範囲を未確認です。
- `predict/portfolio.py` の同じ版の二重計上: 別作業コピー（portfolio-dedupe）の未コミット変更と同じ範囲のため、読むだけにして触っていません。
