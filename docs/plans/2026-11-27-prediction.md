# 実装計画2: 予測と過去データでの検証

## 要約

- 目的: 保存した価格から方向と値幅を予想し、費用を引いた成績を基準と比べて報告します。
- 状態: 実施中
- 最終確認日: 2026-11-27
- 親ページ: [設計書の目次](../README.md)
- 関連機能・ADR: [予測](../features/prediction.md)、[予算とリスク](../features/risk-and-allocation.md)

実行する担当は、`superpowers:subagent-driven-development` か `superpowers:executing-plans` を使います。

**構成:** 足を数値の配列にし、指標、特徴、正解の順に作ります。時間をずらした検証で模型を学習し、模擬の売買で成績を出します。

**使う技術:** numpy 2.5.5、scikit-learn 1.9.1です。保存は今のSQLiteと、版ごとのフォルダです。

**仕様:** [予測](../features/prediction.md)と[予算とリスク](../features/risk-and-allocation.md)です。

## 範囲

- 対象: 指標、特徴、正解、検証、模擬の売買、成績、模型、版の保存、レポートです。
- 対象外: 仮想口座の常時運用、予算の配分、運用モード、状態の画面、注文です。次の計画で扱います。

## 全体の条件

- 予測の時刻は、使う最後の足が終わった時刻です。それより後の値は、特徴に使いません。
- まとめた足は、全部の分がそろって終わったものだけを使います。
- 時間幅は15分と1時間です。予測の時刻は、15分幅では5分ごと、1時間幅では15分ごとです。
- 変化は中値の差です。大きさが予測の時のスプレッド以下なら「変化なし」です。
- 上がる見込みと下がる見込みの高い方が0.55未満なら「どちらとも言えない」です。
- 値幅の範囲は、下側10%、中央、上側90%の予想です。
- 取得元の違う足は混ぜません。使った取得元を版と試行に記録します。
- 必要な足が欠けている時刻では、特徴と予測を作りません。
- 最後の3か月は最終確認用です。調整に使いません。銘柄、時間幅、期間の組ごとに1回だけ使います。
- 次の版の最終確認には、まだ使っていない新しい期間が必要です。事前に選んだ1つの版だけを確認します。
- 学習は `pwsh ../small_projects/shared-queue/Invoke-TrainingQueue.ps1` 経由で、同時に1件だけ動かします。
- 特徴は `float32` で持ち、銘柄と時間幅を1組ずつ処理します。
- 模型の読み込みは、`data/models/` に自分で保存したファイルだけです。
- クラスと関数には、日本語のJSONコメントを付けます。区切りは `pwsh scripts/check.ps1` の終了コード0です。

## この計画で決める初期値（新提案）

| 項目 | 値 | 理由 |
| --- | --- | --- |
| 損切りの幅 | 時間幅の足のATR（14本）の2倍 | 通常の揺れでは切れにくくするため |
| すべり | 片道でスプレッドの半分 | 不利な側に見積もるため |
| 約定の遅れ | 予測の時刻の1分後の始値 | 計算と注文の時間を見込むため |
| FXの手数料 | 1回の約定ごとに約定金額の0.002% | GMOコインのAPIの条件 |
| 暗号資産の手数料 | 1回の約定ごとに、bitFlyerは0.15%、GMOコインは0.05% | 成行の調査の値 |
| 学習と検証の長さ | 学習365日、検証30日、30日ずつ移動 | 件数と時代の変化の両立 |
| 学習と検証の空き | 時間幅以上 | 正解の期間の重なりを防ぐため |
| FXの学習の取得元 | `gmo_fx` と `fxcm` を別の試行にする | 混ぜずに比べるため |

値は設定ファイル `config/predict.toml` に置きます。

## 実行の前に決まっていること

- 過去データの取り込みと `quality` の実行が済んでいること。
- 暗号資産の現物は、取引のない分が欠けになります。欠けた分を含む時刻は特徴を作りません。対象外にする基準は、結果を見て利用者が決めます。
- GMOコインの暗号資産の足は約定価格だけです。スプレッドは、記録した気配の時間帯別の上位10%の値を使います。
- 約定価格を中値とみなすのは近似です。レポートにそのことを表示します。

実装の時に条件を追加しました。追加した条件は[予測の設計書](../features/prediction.md#実装で決めた条件)が正本で、この計画の記述より優先します。

## 確認したい入力と失敗

1. 未来の足を追加しても、過去の時刻の特徴と予測が変わりません（作業3）。
2. 週末や欠けをまたぐ時刻では、特徴と正解を作りません（作業1と3）。
3. 値動きがない期間（価格が一定）でも、0での割り算や非数が出ません（作業2）。
4. 検証の件数が0や片側だけの場合は、例外にせず「判定できない」と報告します（作業6と7）。
5. 版の違う特徴の一覧で予測しようとした場合は、拒否します（作業8）。

## ファイルの構成

| ファイル | 責務 |
| --- | --- |
| `src/fx_trader/predict/series.py` | 足の読み込みと欠けの扱い |
| `predict/indicators.py`、`features.py`、`labels.py` | 指標、特徴、正解 |
| `predict/splits.py`、`predict/trials.py` | 期間の分割、試行の記録 |
| `predict/backtest.py`、`predict/metrics.py` | 模擬の売買と成績 |
| `predict/models.py`、`predict/registry.py` | 模型、自信の補正、版の保存 |
| `predict/evaluate.py`、`predict/report.py` | 検証の実行とレポート |
| `config/predict.toml` | 初期値 |

テストは `tests/predict/test_<部品名>.py` に置きます。

## 作業1: 依存と足の読み込み

**Files:** Modify `pyproject.toml`、`src/fx_trader/config.py`。Create `config/predict.toml`、`predict/__init__.py`、`predict/series.py`。

**Produces:**

```python
Series(ts_ms: np.ndarray, open, high, low, close, spread: np.ndarray)   # 中値。すべて同じ長さ
load_series(store: Store, source: str, symbol: str, start_ms: int, end_ms: int,
            assumed_spread: Callable[[int], float] | None = None) -> Series
contiguous(series: Series, end_index: int, minutes: int) -> bool
resample(series: Series, minutes: int) -> Series   # 全部の分がそろう区間だけ
spread_profile(store: Store, source: str, symbol: str) -> Callable[[int], float]
PredictConfig, load_predict_config(path: Path) -> PredictConfig   # ConfigError
```

- [ ] `numpy==2.5.5` と `scikit-learn==1.9.1` を依存に追加し、`setup.ps1` を実行します。
- [ ] `test_mid_and_spread` は、買値100と売値102の足から、中値101とスプレッド2を確認します。片方しかない分は含めません。
- [ ] `test_trade_only_needs_spread` は、約定だけの足で `assumed_spread` がないと `ValueError` になることを確認します。
- [ ] `test_bid_only` は、`histdata` のように買値だけの場合、中値が「買値＋仮定の半分」になることを確認します。
- [ ] `test_spread_profile` は、記録した気配の日本時間の時ごとに、90%の値を返すことを確認します。記録がない時は `ValueError` です。
- [ ] `test_resample` は、15分の始値、高値、安値、終値と、抜けのある区間を除くことを確認します。
- [ ] `test_contiguous` は、分が1つ抜けた区間で `False`、足りない先頭でも `False` を確認します。
- [ ] 読み込みは `Store.iter_bars` を使い、配列に直接入れます。実装して確認を通します。

## 作業2: 指標

**Files:** Create `predict/indicators.py`。

**Produces:** どれも同じ長さの配列を返し、計算に必要な本数がない先頭は `nan` です。

```python
sma(x, n); ema(x, n)                 # emaの初期値は最初のn本の単純平均
rsi(close, n)                        # Wilderの平滑化。値動きがなければ50
atr(high, low, close, n)             # Wilderの平滑化
macd(close, 12, 26, 9) -> (line, signal, histogram)
stochastic(high, low, close, n)      # 高値と安値が同じなら50
bollinger_position(close, n)         # (close - sma) / (2 * 標準偏差)。偏差0なら0
donchian_position(high, low, close, n)   # 0から1。幅0なら0.5
adx(high, low, close, n)             # 値動きがなければ0
```

- [ ] `ema` の係数は `2 / (n + 1)` で、`次の値 = 係数 * x + (1 - 係数) * 前の値` です。
- [ ] `test_sma_ema` は、`[1,2,3,4,5]` と `n=3` で、`sma` が `[nan,nan,2,3,4]`、`ema` が `[nan,nan,2,3,4]` になることを確認します。
- [ ] `test_rsi` は、上がり続ける列で100、下がり続ける列で0、一定の列で50を確認します。
- [ ] `test_atr` は、高値と安値の差が毎回2で終値が中央の列で、`atr` が2になることを確認します。
- [ ] `test_positions` は、一定の列で `stochastic` が50、`bollinger_position` が0、`donchian_position` が0.5を確認します。
- [ ] `test_flat_series_has_no_nan_after_warmup` は、一定の価格で全指標の準備後の値が有限であることを確認します。
- [ ] `test_causal` は、末尾に値を足しても、前の位置の値が変わらないことを全指標で確認します。

## 作業3: 特徴と正解

**Files:** Create `predict/features.py`、`predict/labels.py`。

**Produces:**

```python
Features(ts_ms: np.ndarray, matrix: np.ndarray, names: tuple[str, ...], index: np.ndarray)
build_features(series: Series, *, step_min: int, others: dict[str, Series]) -> Features
Labels(direction: np.ndarray, change: np.ndarray, spread: np.ndarray, valid: np.ndarray)
make_labels(series: Series, index: np.ndarray, horizon_min: int) -> Labels
```

他の銘柄の特徴は、同じ取得元の銘柄の直近15分の変化率です。1つでも足がなければ、その行を作りません。`direction` は上が1、下が-1、変化なしが0です。特徴は、価格の大きさに左右されないように、ATRか価格で割った値にします。時間帯と曜日は日本時間で作ります。

- [ ] `test_no_future` は、系列の後ろを変えても、前の行の特徴が同じであることを確認します。
- [ ] `test_features` の欠けのテストは、[特徴を作る条件](../features/prediction.md#特徴を作る条件)を満たさない時刻の行がないことを確認します。
- [ ] `test_other_symbols` は、他の銘柄の同じ時刻の足がない場合に、その行を作らないことを確認します。
- [ ] `test_label_values` は、中値の差が+3でスプレッド2なら1、-3なら-1、+2なら0を確認します。
- [ ] `test_label_needs_exact_end` は、時間幅の経過した分の足がない場合に `valid=False` を確認します。
- [ ] `test_scale_free` は、全価格を100倍しても特徴がほぼ同じであることを確認します。

## 作業4: 期間の分割と試行の記録

**Files:** Create `predict/splits.py`、`predict/trials.py`。Modify `storage.py`。

**Produces:**

```python
Fold(train: np.ndarray, calibrate: np.ndarray, test: np.ndarray)   # 行の番号
walk_forward(ts_ms, *, train_days: int, calibrate_days: int, test_days: int,
             embargo_min: int, holdout_start_ms: int) -> list[Fold]
holdout_rows(ts_ms, holdout_start_ms: int) -> np.ndarray
holdout_start(store, symbol, horizon_min, ...) -> int
Store.save_trial(record: dict) -> int; Store.trials() -> list[dict]
use_holdout(store, version, symbol, horizon_min, period_start_ms, period_end_ms) -> None  # 2回目はHoldoutUsed
```

- [ ] `test_order_and_embargo` は、学習、補正、検証の順で、境目の間隔が `embargo_min` 以上であることを確認します。
- [ ] `embargo_min` は時間幅と約定の遅れの合計以上です。正解の終了が次の区間の開始に届く行は除きます。
- [ ] `test_label_does_not_cross` は、どの区間の正解の終了も、次の区間の開始より前であることを確認します。
- [ ] `test_holdout_excluded` は、どの分割にも最後の期間の行がないことを確認します。
- [ ] `test_short_data` は、期間が足りない場合に空の一覧を返すことを確認します。
- [ ] `test_holdout_once` は、同じ版の2回目の `use_holdout` が失敗することを確認します。別の版でも、同じ期間は失敗です。
- [ ] `test_trial_record` は、銘柄、時間幅、取得元、特徴、手法、設定、結果、日時が読み戻せることを確認します。

## 作業5: 費用を引いた模擬の売買

**Files:** Create `predict/backtest.py`。

**Produces:**

```python
Costs(fee_rate: float, slippage_spreads: float)
Trade(entry_ms, exit_ms, direction, entry_price, exit_price, pnl_rate, reason)
simulate(series: Series, signals: list[tuple[int, int]], *, horizon_min: int,
         stop: np.ndarray, costs: Costs) -> list[Trade]   # signals は (足の位置, 方向)
```

約定は予測の時刻の1分後の始値です。手数料は建てる時と決済の時の両方で引きます。欠けや時刻による決済にも、スプレッド、すべり、手数料を適用します。買いは中値に半分のスプレッドとすべりを足します。建玉は1つだけです。日本時間3時以降は新しく建てず、3時30分に決済します。

- [ ] `test_costs` は値動きがない系列で、損益が費用の分だけ負になることを確認します。費用は往復のスプレッド、すべり、手数料です。
- [ ] `test_stop` は、損切りの価格に届いた次の分で、不利な価格で決済することを確認します。理由は `stop` です。
- [ ] `test_horizon_exit` は、時間幅の経過で決済し、理由が `horizon` であることを確認します。
- [ ] `test_trading_hours` は、3時の合図で建てないことと、3時30分に `close_all` で決済することを確認します。
- [ ] `test_one_position` は、保有中の合図を無視することを確認します。
- [ ] `test_stop_gap` は、始値が損切りの価格を飛び越えた場合、始値の側の不利な価格で決済することを確認します。
- [ ] `test_end_of_segment` は、区間の最後の足で決済し、区間の外の価格を使わないことを確認します。
- [ ] `test_gap_during_position` は、保有中に足が抜けた場合、再開後の最初の始値で決済することを確認します。

## 作業6: 成績と基準

**Files:** Create `predict/metrics.py`。

**Produces:**

```python
accuracy(pred, direction) -> tuple[int, float | None]       # 変化なしは除く
brier(prob_up, direction) -> float | None
calibration_table(confidence, correct, edges=(0.55,0.60,0.65,0.70,0.75,1.0)) -> list[dict]
coverage(low, high, change) -> float | None
trade_summary(trades, day_of) -> dict   # 件数、勝率、利益÷損失、平均、最大の下落
bootstrap_interval(daily_pnl, *, samples=2000, level=0.9, seed=0) -> tuple[float, float] | None
vote_signals(features) -> np.ndarray    # 指標の単純な多数決（-1、0、1）
```

- [ ] `test_accuracy` は、予想 `[1,1,-1,0]` と正解 `[1,-1,-1,1]` で、件数3、割合が2/3を確認します。
- [ ] `test_empty` は、件数0で `None` になり、利益÷損失は損失0で `None` になることを確認します。
- [ ] `test_drawdown` は、日ごとの損益 `[+2,-3,-1,+5]` で最大の下落が4を確認します。
- [ ] `test_bootstrap` は、同じ種で同じ区間になり、全部同じ値なら区間の幅が0を確認します。
- [ ] `test_vote` は、上向きの指標が多い行で1、同数で0を確認します。

## 作業7: 模型、自信の補正、値幅

**Files:** Create `predict/models.py`。

**Produces:**

```python
class DirectionModel:   # kind は "logistic" か "boosting"
    fit(x, direction, x_calibrate, direction_calibrate) -> None   # NotEnoughData
    probability_up(x) -> np.ndarray      # 変化なしでない場合の確率。補正後
class RangeModel:
    fit(x, change) -> None
    predict(x) -> tuple[np.ndarray, np.ndarray, np.ndarray]   # 10%、中央、90%
range_confidence(median, change_calibrate, median_calibrate) -> np.ndarray
Prediction(ts_ms, direction, confidence, expected, low, high, range_confidence)
combine(ts_ms, prob_up, low, mid, high, rconf, threshold=0.55) -> list[Prediction]
```

補正は、学習に使っていない補正の期間で、単調回帰（isotonic）を使います。値幅は3つの分位点を別々に学習し、順序が逆なら並べ替えます。

- [ ] `test_learns_a_clear_rule` は、1つの特徴の符号で方向が決まる合成データで、正解率が0.9を超えることを確認します。
- [ ] `test_flat_rows_are_not_trained` は、変化なしの行を学習と補正に使わないことを確認します。
- [ ] `test_one_class_only` は、片側だけのデータで `NotEnoughData` になることを確認します。
- [ ] `test_quantiles_are_ordered` は、全行で下側、中央、上側の順であることを確認します。
- [ ] `test_combine` は、確率0.54で方向0、0.63で上と自信0.63、0.40で下と自信0.60を確認します。
- [ ] `test_deterministic` は、同じ入力と種で同じ予測になることを確認します。

## 作業8: 版の保存と予測

**Files:** Create `predict/registry.py`。

**Produces:**

```python
save_model(root: Path, models, meta: dict) -> str     # 版の名前。上書きしない
load_model(root: Path, version: str) -> tuple[models, dict]
predict_latest(store: Store, root: Path, version: str, now_ms: int) -> Prediction | None
```

`meta` には、銘柄、時間幅、取得元、学習の期間、特徴の一覧、設定、成績、ライブラリの版を入れます。

- [ ] `test_round_trip` は、保存した版を読み込み、同じ予測になることを確認します。
- [ ] `test_no_overwrite` は、同じ版の名前がある場合に別の名前になることを確認します。
- [ ] `test_feature_mismatch` は、特徴の一覧かライブラリの版が違うと `ModelMismatch` になることを確認します。
- [ ] `test_input_source` は、版の入力の取得元（暗号資産は取引先の価格）で予測することを確認します。
- [ ] `test_stale_data` は、最新の足が2分より古い場合に `None` を返すことを確認します。
- [ ] `test_outside_root` は、`data/models/` の外を指す版の名前を拒否することを確認します。

## 作業9: 検証の実行とレポート

**Files:** Create `predict/evaluate.py`、`predict/report.py`。Modify `cli.py`。

**Produces:** `python -m fx_trader` の次のコマンドです。

- `train --symbol --horizon --source --method`
- `report`
- `final-check --version`
- `predict --version`

- [ ] `test_pipeline_on_synthetic_data` は、合成の足で学習から版の保存まで通り、試行が1件増えることを確認します。
- [ ] `test_adoption_rule` は、多数決と「何もしない」の両方を費用の後で上回る場合だけ `adopted=True` を確認します。
- [ ] `test_report` は、HTMLに見出しと表があり、件数、費用後の損益、90%の区間、基準との差を載せることを確認します。
- [ ] `test_report_trials` は、試行の回数と、取得元の違う2社の価格の差を載せることを確認します。
- [ ] `test_report_excluded` は、欠けで除いた行の数と割合、合図のうち変化なしだった割合とその損益を載せることを確認します。
- [ ] `test_final_check_needs_both_prices` は、買値と売値がそろわない期間の最終確認を拒否することを確認します。
- [ ] `test_final_check_once` は、2回目の `final-check` が終了コード1になることを確認します。
- [ ] `train` は進み具合を表示し、途中で失敗した試行も理由と一緒に記録します。実装して確認を通します。

## 作業10: 実データでの検証

**Files:** Modify `docs/features/prediction.md`、`docs/roadmap.md`。

- [ ] `quality` を実行し、対象の銘柄を確認します。
- [ ] USD/JPYの15分幅を `gmo_fx` で学習します。共通キューを使い、時間とメモリを記録します。
- [ ] 問題がなければ、全銘柄と両方の時間幅、`fxcm` の試行を順に実行します。
- [ ] レポートで基準を上回った版を選びます。上回る版がなければ、その結果を報告して実践へ進めません。
- [ ] 選んだ版だけ、`final-check` を1回実行します。
- [ ] 設計書を実態に合わせ、検査してレビューします。

予測が利益になる保証はありません。基準を上回らない場合は、次の段階へ進みません。
