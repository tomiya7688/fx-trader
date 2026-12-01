# クラウド側とローカル側(main)の統合計画

> **実装担当向け:** 統合は1回のマージで行いました。この文書は、重なった機能の扱い、衝突の解決の規則、テストの食い違いの判断を残します。

## 要約

- 目的: ローカルの開発者がクラウド側と連携せずに `main` へ実装した約3.7万行（116ファイル）と、クラウド側のブランチ（28コミット）を、1つのコードにします。重なる機能が多いため、削除せず、どちらも残せる形に整理します。
- 状態: 完了（マージ済み。未解決は[未決事項](../roadmap.md#未決事項)の「二重の実装」）
- 最終確認日: 2026-11-30
- 設計: [設計書の目次](../README.md)

## 統合の規則

1. 同じファイルで同じ関数が衝突する場合は、main側の実装を基準にして、クラウド側の追加（引数、列、設定）を足します。利用者がローカルで実際に動かしており、運用のスクリプトとテストがmain側に依存しているためです。
2. 別のパッケージやモジュールで重なる場合は、両方を残します。名前が衝突する場合だけ、クラウド側の名前を変えます。
3. どうしても二重になる機能は、削除せず、[未決事項](../roadmap.md#未決事項)に「二重の実装」として一覧にします。どちらを使うかは利用者が決めます。
4. 特徴の版（`FEATURE_VERSION`）は、すべての群の列を含む1つの定義にして、両側（main側3、クラウド側4）より大きい5にしました。古い版の模型は読めません。
5. 設定は両側の項目を残します。目次は両側の行を残します。

## ファイルごとの解決

| ファイル | 解決 |
| --- | --- |
| `predict/sessions.py` | main側（1日後の時間幅、市場の種類を引数にするモジュール関数）を基準にしました。クラウド側の `SessionRule`（株式の取引日、全決済、建てない時間帯）を足し、`prediction_window`、`label_end_ms` に `market` を、`stop_scale` を足しました。株式の規則に1日後の時間幅を渡すと `ValueError` にします（株式の1日後の建玉は設計にありません） |
| `predict/features.py` | 両側が同じ群（trend、levels、round、session、events）を同じ列名で独立に実装していました。main側の実装（予測に読み込む期間の制限で、学習と予測の行を同じにする）を基準にして、`rule`（取引日の規則）と、クラウド側の群 `macro` を足しました。`ordered_groups` と `calendar_flags` はmain側の公開関数のまま残します |
| `predict/labels.py`、`backtest.py`、`execution.py` | `rule` と `market` の両方を通します。`Trade` は、`day_parts`（main側）の後に `weight`（クラウド側）を持ちます。重みを掛ける場合は、`day_parts` にも同じ重みを掛けます |
| `predict/evaluate.py`、`registry.py`、`portfolio.py` | main側（持ち越しの費用、予想し直す決済、倍率の段階、建玉の数え方）を基準にして、クラウド側の `rule`、取引先名の費用（`trade_venue`）、株式の読み込み、適格性、重み、品質の印、`macro`、関門を足しました。1日後は株式で使えません。`_market` は株式でNoneを返します |
| `predict/config.py`、`config.py` | 両側の項目を残しました。`feature_groups` と `orchestration` は必須、`edge_margin`、`edge_weight`、`sessions`、`guard` などクラウド側の項目は省略できます。paper関係の項目は省略できます（main側） |
| `reports.py` | main側の `quality_series`、`symbol_quality` に、株式（yahoo）を足しました |
| `scripts/train-all.ps1` | main側（`-FeatureGroups` を配列で受け、`train` の引数と記録の名前に使う）を採用しました |
| `predict/compare.py`、`predict/orchestrate.py` | main側を基準に残し、クラウド側は `predict/compare_guard.py`、`predict/orchestrate_blend.py` へ移しました（下の二重の実装）。コマンドは、クラウド側の `compare` を `compare-guard` に変え、試行の種類は `compare_guard` にしました。`orchestrate` はそのままです |
| `paper/account.py` | `portfolio` の部品が参照する `trade_venue` を、版の代わりの値に足しました |
| `cli.py`、`predict/report.py` | 両側のコマンドとレポートの節を残しました |
| `config/default.toml`、`config/predict.toml` | 両側の項目を残しました。表（`[macro.*]`）の後ろに最上位の項目を置かないようにしました |
| `pyproject.toml` | 共通ルールの `.claude/` と `tools/` を、ruffの対象から外しました（共通ルールの配布物で、このアプリの書式と別の書き方をしているため） |

## 二重の実装

| 機能 | main側 | クラウド側 | どちらを使うか |
| --- | --- | --- | --- |
| 仮想取引の運転 | `paper/`、コマンド `paper`、`scripts/start-paper.ps1` | `trading/`、`runtime/`、`modes/`、`ledger/`、`status/`、コマンド `run-virtual`、`config/accounts.toml` | 決定済み(2026-11-30): 運用の正は `paper/`。クラウド側は互換の層。移行は[ロードマップ](../roadmap.md#二重の実装の決定2026-11-30)の残り |
| 前と後の比較 | `predict/compare.py`（`compare`、`compare-exits`、`compare-positions`、`compare-orchestration`） | `predict/compare_guard.py`（`compare-guard`。乱数基準と試行数の補正、重みの有無） | 決定済み(2026-11-30): `compare` に統合。`compare-guard` は別名 |
| 予想役の合算 | `predict/orchestrate.py`、`predict/meta.py`、`predict/rating.py`、`predict/analog.py`、`predict/cot.py` | `predict/orchestrate_blend.py`、`predict/blend.py`、`predict/experts.py`、`strategies/` | 決定済み(2026-11-30): main側が正。生成戦略の移行が残り |
| 過学習の防止 | `predict/overfit.py`（偶然の確率） | `predict/guard.py`（試行数の補正、乱数基準、安定性、シャッフル検定） | 決定済み(2026-11-30): 役割が別で両方残す。合算の採用は両方を満たす場合だけ |
| 建玉の数え方と1日後 | `position_mode`、`DAY_HORIZON`（11440） | 当日の終わり（1440）のみ | 重ならない（別の時間幅）。株式は1日後を持たない |
| 外部の予想役 | `predict/analog.py`、`predict/rating.py`、`predict/cot.py` | `strategies/external.py`、`strategies/experts.py` | 決定済み(2026-11-30): 入力の元が違うので両方残す |

## 判断の記録

テストの期待値が両側で食い違った場合の判断です。

| 食い違い | 判断と理由 |
| --- | --- |
| 設定の既定の `feature_groups` に `session` を含めるか（クラウド側は含める、main側は外す） | 外す。main側が2026-11-29の実データの比較で、採用の条件（10組中6組以上）に届かないことを確かめている。設定を読むクラウド側のテストは、既定の値の文字列をmain側に合わせた |
| `FEATURE_VERSION` | 5。版3と4は、統合前の別の系統。どちらの版の模型も読めなくなるが、利用者が了解している |
| クラウド側の `compare` の名前 | `compare-guard` に変えた。main側の `compare` が、main側の設計書とテスト(`test_predict_cli`、`test_compare`)に使われているため |
| 設定の `feature_groups` を省略できるか(クラウド側は省略を空として許す、main側は項目の過不足として断る) | 断る(必須)。省略を許すと、設定の書き忘れで学習の列が黙って変わるため。クラウド側のテストは、空の一覧(`feature_groups = []`)だけを許す形に直した。`edge_margin`、`edge_weight`、`sessions`、`guard` などクラウド側が足した項目は、省略できるままにした |
| 重みの項目(`Trade.weight`、組み合わせの建玉の記録の `weight`)が増えた結果の固定値(`test_untiered_unchanged` の要約) | 値を作り直さず、重み1の項目を除いて要約する。重み付けなしの結果が、項目の追加前と同じであることを、同じ要約で確かめ続けるため |
| `tests/predict/test_features.py`、`test_registry.py` の全群の試験 | `macro` は外部市場の系列が要るので、全群から外す。`macro` は `tests/predict/test_macro_features.py` が確かめる |
| `tests/test_quality.py`、`tests/predict/test_report.py` の銘柄の一覧 | 既定の設定に株式の銘柄(クラウド側)が入ったので、これらの試験は株式の銘柄を空にして、FXと暗号資産だけを数える |
| 株式の取得元の間隔の表(`periods_for` の試験) | 取得元の表にない時間幅(1日後の11440)は、元の間隔(60分)のままであることを期待値に足した |

## 手元での結合と確認（2026-11-30）

クラウドの枝（`a28e29e`）に、手元の枝 `feat/operations` を結合しました。実行先はWindowsです。

- 衝突は `docs/README.md` と `docs/features/ledger-and-analytics.md` の2つで、両方の内容を残しました。
- 最初のテストの失敗は2種類でした。テストの保存先の名前 `aux.sqlite3` は、Windowsの予約名のため開けません。名前を変えました。学習スクリプトのテストは、実行する側の `PYTHONPATH` の指定が原因でした。作業コピー専用の `.venv` で実行すると、指定は不要です。
- 結合で動きの食い違う点を直しました。対象は次の5つです。読めない版の組み合わせの残り続け、扱わない取得元、外部市場の日足の受け渡し、建玉の重み、版の比較の設定の違いです。
- 特徴の版は3から5に上がります。`main` へ入れると、前に学んだ模型は読めません。学び直しが必要です。
- 実データでの動作、学習、状態の画面の表示は、確認していません。
