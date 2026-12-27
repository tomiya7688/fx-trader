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
- 直す必要があるもの（未実施。読むことを禁じるなら）: 学習と選定の読み込みの終わりを、境目（市場と時間幅ごとの保存値）で止める修正が要ります。対象は `evaluate.py` の 659・668・671行、`_load_assumed` へ渡す `end_ms`、`portfolio.py` の境目の読み込み（676行付近）の4か所です。境目の決め方（候補の計算）は変えません。直す場合は、同じ入力で採否が変わらないことをテストで確かめます。

## 所要時間の根拠

- 組み合わせの選定: 12-01の実行で約1時間45分（[portfolio-selection.md](../features/portfolio-selection.md)の「実データの結果」）。
- 予想の物差し（学習を含む別の実行）: 12-06の実行で約3時間（[prediction-scoreboard.md](../features/prediction-scoreboard.md)）。
- 学習1回の時間: 未確認です。`data/logs/train-*.out.log` が今は残っていないため、数字がありません。最初の1回の実行の時刻を `scripts/train-all.ps1` の出力（秒と最大メモリ）で記録してください。

## 確認の期間を追加で1回使う数え方

- 確認の期間（最終確認）は、版ごとに1回だけ使えます。`use_holdout`（[trials.py](../../src/fx_trader/predict/trials.py)）が `holdout_uses` へ版と期間を記録し、2回目は拒否します。学習の確認（[evaluate.py](../../src/fx_trader/predict/evaluate.py) の550行付近）がこれを呼びます。
- 組み合わせの選定（`portfolio`）は、確認の期間の結果を `trials` に書きますが、`claim_holdout` を呼んでいません（`rg claim_holdout` の結果、呼び出しは学習と `runtime` の経路だけです）。つまり、組み合わせの確認は今の仕組みでは使用の記録が残りません。
- 数え方（提案。実装は未確認）: 追加で1回使うとは、`holdout_uses` に組み合わせの版と期間を1件足すことです。境目より後の期間を使うため、期間は `holdout_start` 以降、かつ `used_until` 以降にします。記録の無い今の状態では、同じ期間を2回使っても拒否されないため、組み合わせの確認にも記録を足す修正が要ります。

## 合否の基準の場所（基準は変えない）

- 組み合わせの全体の基準: [portfolio-selection.md](../features/portfolio-selection.md)「全体の基準」。勝ちの日の割合 80%以上、1日の平均損益の90%区間の下限が0より大きい、最悪の日の損失が10,000円以内。
- 数値の出どころ: [predict.toml](../../config/predict.toml) の `adopt_win_day_ratio = 0.8`、`confirm_min_days = 60`、`daily_loss_share = 0.1`（予算100,000円の10%）。
- 版の採用の判定: [guard.py](../../src/fx_trader/predict/guard.py) と [overfitting-guard.md](../features/overfitting-guard.md)（試した数で補正します）。
- 基準は変えません。確認の期間は1回だけ使い、結果を見てから基準を動かしません。

## 未確認・未決

- 学習1回の所要時間（上の節）。
- 組み合わせの確認に `holdout_uses` の記録を足すかどうか（未決）。
- 読み込みを境目で止める修正の実施（未決。保留データを読まない指定を満たすには必要）。
- 境目は90日の窓を今の日付まで進めるため、今後の実行で候補が30日の差を超えると、境目が2026-08-29から動きます（`trials.py` の規則どおりの挙動であり、動くこと自体は未確認の計算です）。
