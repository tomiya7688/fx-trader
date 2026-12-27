# 学習と組み合わせの選び直しの手順

## 要約

- 目的: 費用の直し（12-02）と `v3_pooled` の結線（12-03）の後に、学習と組み合わせの選定を回し直すための手順と、確認した事実をまとめます。
- 状態: 調査のみ（コードは変えていません）。実行はしていません。2026-12-27に確認しました。
- 最終確認日: 2026-12-27
- 関連: [全体の判定と組み合わせ](../features/portfolio-selection.md)、[過学習の防止](../features/overfitting-guard.md)、[週1回の学習し直し](../features/virtual-trading.md#週1回の学習し直し)、共通キューの利用ルール（E:/projects/small_projects/shared-queue/USAGE_RULES.md）

## 入口（台本と引数）

1. 週1回の学習し直しの台本は [scripts/retrain-weekly.ps1](../../scripts/retrain-weekly.ps1) です。
   - 引数: `-Source`（例: `gmo_fx`）、`-Symbol`（例: `USD_JPY,EUR_JPY`）、`-Horizon`（分。例: `60,240`）、`-Method`（既定 `all`）、`-Priority`（省略可）。
   - 中で [scripts/train-queued.ps1](../../scripts/train-queued.ps1) を呼び、銘柄ごとに学習を共通キュー `gpu-training` へ登録して終わるまで待ちます。学習が全部成功した場合だけ、`fx_trader portfolio --source <取得元>` を同じキューへ1回登録します。
2. 学習の本体は [scripts/train-all.ps1](../../scripts/train-all.ps1) で、`python -m fx_trader train --symbol --horizon --source --method` を時間幅ごとに実行します。
3. 組み合わせの選定は `python -m fx_trader portfolio --source <取得元>` です（[cli.py](../../src/fx_trader/cli.py) の `portfolio` 登録）。
4. 登録の実行形式（次の節を参照）:
   - 命令は `pwsh -NoProfile -File scripts/retrain-weekly.ps1 -Source gmo_fx -Symbol USD_JPY,EUR_JPY -Horizon 60,240` の形で、`run_in_background` で1回だけ起動します。
   - 学習と選定の各段は、台本が共通キュー `gpu-training` へ自分で登録します。そのため台本を共通キューの中へ包まないでください。包むと、親のジョブが枠を持ったまま子の登録を待ち、待ち時間の上限（既定720分）まで止まります（確認済み: `Invoke-SharedQueue.ps1` に入れ子を検出する処理はありません）。
   - 状況の確認は `python E:/projects/small_projects/shared-queue/queue_ctl.py list` を1回です。

## 読むデータの期間

- 学習の既定の終わりは「今から1分前」です（[evaluate.py](../../src/fx_trader/predict/evaluate.py) の `end_ms = now_ms - MINUTE_MS + 1`、約659行）。学習コマンドに終わりを指定する引数はありません。
- 最終確認の期間の境目は、市場と時間幅ごとに DB（`data/fx_trader.sqlite3` の `checkpoints`）へ保存されます。キーは `holdout_start:<市場>:<分>` です。確認時点の値は次のとおりです。
  - USD_JPY 15分: 2026-08-29 17:06（JST 2026-08-30 02:06）
  - 他の多くの組: 2026-08-29 20:59 UTC（JST 2026-08-30 05:59）
- 境目の候補は「最後の足の時刻から `holdout_days`（[predict.toml](../../config/predict.toml) の 90日）を引いた値」です（[trials.py](../../src/fx_trader/predict/trials.py) の `holdout_start`）。境目は後ろへ動かせるだけで、戻りません。
- 境目の動きの規則（[storage.py](../../src/fx_trader/storage.py) の `advance_holdout_boundary`）: 使用の記録（`holdout_uses`）が無く、候補が境目より30日を超えて新しい時だけ、候補へ進めます。`holdout_uses` は現在 0件です。
- 指定の扱い（事実）:
  - 学習の入力から保留データを除く処理は、境目を基準に行います。`evaluate.py` の学習の行は境目より前だけを使います（1019行付近）。
  - ただし、足の読み込みは境目の前では止めていません。`evaluate.py` の `load_series(store, source, symbol, 0, end_ms)`（668行付近）と、`bar_time_range(... end_ms)`（671行付近）は今の時刻までを読みます。トレーニングの行は境目で切られますが、読み込みの段階では2026-08-29以降を読みます。
  - [config/accumulate.toml](../../config/accumulate.toml) などの `end = "2026-08-29"` は収集の設定で、学習の経路には掛かっていません。
- 読み込みは止めません。[恒常の指示](../requirements.md)の6（利用者の決定、2026-12-01）が、研究と学習に全期間のデータ（最後の90日を含む）を使うことを認めています。条件は、成績の表に未来を使わない逐次の成績を並べることと、最終判断を前向きの成績で行うことです。

## 所要時間の根拠

- 組み合わせの選定: 12-01の実行で約1時間45分（[portfolio-selection.md](../features/portfolio-selection.md)の「実データの結果」）。
- 予想の物差し（学習を含む別の実行）: 12-06の実行で約3時間（[prediction-scoreboard.md](../features/prediction-scoreboard.md)）。
- 学習1回の時間: 未確認です。`data/logs/train-*.out.log` が今は残っていないため、数字がありません。最初の1回の実行の時刻を `scripts/train-all.ps1` の出力（秒と最大メモリ）で記録してください。

## 確認の期間を追加で1回使う数え方

- 確認の期間（最終確認）は、版ごとに1回だけ使えます。`use_holdout`（[trials.py](../../src/fx_trader/predict/trials.py)）が `holdout_uses` へ版と期間を記録し、2回目は拒否します。学習の確認（[evaluate.py](../../src/fx_trader/predict/evaluate.py) の550行付近）がこれを呼びます。
- 組み合わせの選定（`portfolio`）は、確かめる期間の模擬の前に `Store.claim_selection_period` で使用を記録します（2026-12-27実装）。同じ組み合わせが同じ期間をもう一度使うと、失敗の試行になります。
- 数え方（実装済み、2026-12-27）: 組み合わせの確かめる期間は、模擬の前に `holdout_uses` へ組み合わせの鍵（`portfolio:` 付き）と期間を1件記録します。同じ鍵で期間が重なる2回目は、成績を計算せず失敗の試行にします（終わりは実行で1分単位にずれ得るため、名前ではなく重なりで判定）。市場の境目の計算には入らないため、境目は動きません。

## 合否の基準の場所（基準は変えない）

- 組み合わせの全体の基準: [portfolio-selection.md](../features/portfolio-selection.md)「全体の基準」。勝ちの日の割合 80%以上、1日の平均損益の90%区間の下限が0より大きい、最悪の日の損失が10,000円以内。
- 数値の出どころ: [predict.toml](../../config/predict.toml) の `adopt_win_day_ratio = 0.8`、`confirm_min_days = 60`、`daily_loss_share = 0.1`（予算100,000円の10%）。
- 版の採用の判定: [guard.py](../../src/fx_trader/predict/guard.py) と [overfitting-guard.md](../features/overfitting-guard.md)（試した数で補正します）。
- 基準は変えません。確認の期間は1回だけ使い、結果を見てから基準を動かしません。

## 未確認・未決

- 学習1回の所要時間（上の節）。
- 違う版の組み合わせで同じ期間を使い直す場合の扱い（未決）。今は組み合わせの鍵が変われば、同じ期間でも使えます。
- 境目は90日の窓を今の日付まで進めるため、今後の実行で候補が30日の差を超えると、境目が2026-08-29から動きます（`trials.py` の規則どおりの挙動であり、動くこと自体は未確認の計算です）。
