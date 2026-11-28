# 建てる判定と手法の追加の実装計画

> **実装担当向け:** `superpowers:subagent-driven-development` で、作業を1つずつ実装します。各作業はテストを先に書きます。

## 要約

- 目的: 費用を超える見込みがある時だけ建て、日ごとの成績で版を選べるようにします。
- 状態: 実施中
- 最終確認日: 2026-11-28
- 設計: [建てる判定と日ごとの採用基準](../features/prediction-entry.md)

**構成:** 期待値と費用の計算を新しい部品 `predict/decision.py` に分けます。1回の学習で全部の手法を同じ分割に適用し、手法と方式の組ごとに版と試行を作ります。

**使う技術:** Python 3.14、numpy 2.5.5、scikit-learn 1.9.1、PyTorch 2.14.1（CUDA 12.6、作業7だけ）、pytest、ruff。

## 全体の条件

- 型と名前: 手法は `logistic`、`boosting`、`random_forest`、`extra_trees`、`mlp`、`ensemble`、`tcn`（作業7）。方式は `direction_size`、`change`、`agree`。
- 費用: `spread * (1 + 2 * slippage_spreads) + 2 * fee_rate * price`。スプレッドと価格は、予測で使う最後の足の値です。
- 建てる: 期待値の大きさが費用を超える時だけ、期待値の符号の向きです。等しい場合は建てません。
- 採用: 日の平均損益の90%の区間の下限が0より大きい、勝ちの日の割合が0.8以上、損益の合計が多数決より大きい、の全部。
- 取引日は日本時間7時区切りです。取引がない日の損益は0で、勝ちに数えません。
- 先読みをしません。最終確認の期間の決まり、約定の時刻、損切り、取引の時間帯は変えません。
- 注文は送りません。`data/` の保存データをテストで使いません。ネットワークを使いません。
- コメントは、日本語のJSON風コメントを宣言の直前に書きます。
- 確認: `pwsh scripts/check.ps1` が終了コード0になること。gitのリポジトリではないため、コミットはしません。

## 重点的に見る失敗

1. 期待値の判定に、予測の時刻より後の価格が混ざること。後ろの足を変えても判定が同じこと（作業4）。
2. 費用の式が模擬の売買の費用とずれ、費用を超えない取引が出ること（作業1）。
3. 取引のない日を日ごとの指標から落とし、勝ちの日の割合を高く出すこと（作業3）。
4. 古い形式の版や古い試行の記録で、読み込みやレポートが壊れること（作業2、作業5）。
5. 手法の1つが学習できない分割で、手法ごとに違う行を比べること（作業4）。

## 作業1: 費用、期待値、建てる判定

**ファイル:** 作成 `src/fx_trader/predict/decision.py`、`tests/predict/test_decision.py`

**呼び出し口:**

```python
DECISIONS: tuple[str, ...] = ("direction_size", "change", "agree")

def entry_cost(price: ArrayLike, spread: ArrayLike, costs: Costs) -> np.ndarray
def expected_values(prob_up, magnitude, change) -> tuple[np.ndarray, np.ndarray]
    # (2 * prob_up - 1) * magnitude と change
def decide(decision: str, prob_up, magnitude, change, cost) -> np.ndarray  # int8の -1、0、1
```

- [ ] `test_cost_matches_simulated_round_trip`: 値が一定の足で `simulate` した1件の `-pnl_rate * entry_price` が、`entry_cost` と相対誤差0.1%以内で一致すること。`spread=0.02`、`price=150`、`fee_rate=0.00002`、`slippage_spreads=0.5` では費用が `0.046`。
- [ ] `test_direction_size_enters_only_beyond_cost`: `prob_up=[0.55, 0.45, 0.55, 0.5]`、`magnitude=[1.0, 1.0, 0.4, 1.0]`、`cost=0.05`。
  結果は `[1, -1, 0, 0]` です。
- [ ] `test_equal_to_cost_does_not_enter`: 期待値が費用と等しい場合は0。
- [ ] `test_change_uses_regression`: `change=[0.06, -0.06, 0.04]`、`cost=0.05` で `[1, -1, 0]`。
- [ ] `test_agree_requires_both_beyond_cost_in_same_direction`: 片方だけ超える、向きが違う、は0。
- [ ] `test_non_finite_does_not_enter`: 期待値か費用が有限でない行は0。知らない方式は `ValueError`。

## 作業2: 手法、大きさの模型、版の形式、予測の出力

**ファイル:** 変更 `predict/models.py`、`predict/registry.py`、`tests/predict/test_models.py`、`tests/predict/test_registry.py`

**呼び出し口:**

```python
BASE_METHODS = ("logistic", "boosting", "random_forest", "extra_trees", "mlp")
METHODS = (*BASE_METHODS, "ensemble")

class DirectionModel:  # fit と probability_up は今のまま。kind は BASE_METHODS
class MoveModel:
    def __init__(self, kind: str, seed: int = 0)
    def fit(self, x, change) -> None      # change は有限の値
    def predict(self, x) -> tuple[np.ndarray, np.ndarray]  # (大きさ(0以上), 変化)
class EnsembleDirection:  # members: DirectionModelの組。kind="ensemble"。probability_up は平均
class EnsembleMove:       # members: MoveModelの組。predict は平均
ModelBundle(direction, range, change_calibrate, median_calibrate, move)
```

模型の値は次のとおりです。

| 手法 | 向き | 回帰（大きさと変化） |
| --- | --- | --- |
| logistic | 今のまま | `StandardScaler` と `Ridge(alpha=1.0)` |
| boosting | 今のまま | `HistGradientBoostingRegressor(early_stopping=False)` |
| random_forest | `RandomForestClassifier(n_estimators=100, max_depth=10, min_samples_leaf=100, n_jobs=4)` | 回帰の同じ値。`max_features=1/3` |
| extra_trees | `ExtraTreesClassifier`、同じ値 | `ExtraTreesRegressor`、回帰の同じ値 |
| mlp | `StandardScaler` と `MLPClassifier(hidden_layer_sizes=(32, 16), alpha=1e-3, batch_size=min(512, 行数), max_iter=50, early_stopping=False)` | 同じ構成の回帰。目標も標準化する |

全部に `random_state=seed` を渡します。回帰の学習の目標は、学習の行の0.5%点と99.5%点で切ります。大きさの目標は変化の絶対値です。mlpの収束の警告は表示しません。

- [ ] `test_each_method_fits_and_predicts`: 5手法で、上がる行の確率が下がる行より高いこと。大きさが0以上で、同じ種では同じ値になること。
- [ ] `test_move_model_separates_large_and_small_moves`: 変化が大きい特徴の行の大きさが、小さい行より大きいこと（logisticとboosting）。
- [ ] `test_move_targets_are_clipped`: 学習の目標に極端な値を1件入れても、定数の特徴の予測が上下0.5%点の範囲に収まること。
- [ ] `test_ensemble_is_mean_of_members`: 確率、大きさ、変化が、部品の平均と一致すること。部品がない場合は `ValueError`。
- [ ] 版: `MODEL_FORMAT = 2` を `meta.json` の `model_format` に保存し、違う場合とない場合は読み込み前に `ModelMismatch`。`meta` の必須の項目に `decision`（`DECISIONS` のどれか）を加えます。
- [ ] `predict_latest`: `Prediction` に次の項目を追加して埋めます。
  `decision: str = ""`、`ev_direction_size: float = nan`、`ev_change: float = nan`。
  `cost: float = nan`、`entry: int = 0`。
  費用は版の `config` の手数料（入力の取得元）とすべり、最後の足の終値とスプレッドから `entry_cost` で求めます。テストは、スプレッドを大きくした気配では `entry == 0` になることを確認します。

## 作業3: 日ごとの成績と採用の基準

変更するファイルは次のとおりです。

- `predict/metrics.py`、`predict/config.py`、`config/predict.toml`
- `tests/predict/test_metrics.py`、`tests/predict/test_predict_config.py`

**呼び出し口:**

```python
def daily_performance(trades, day_of, open_days: Iterable[int]) -> dict
    # days, win_day_ratio, mean, interval, worst, longest_losing_streak,
    # max_drawdown, traded_day_ratio, total, daily([[日, 損益], ...])
def meets_criteria(performance: Mapping, baseline_total: float, win_day_ratio: float) -> dict
    # {"interval_low_positive": bool, "win_days": bool, "beats_baseline": bool, "adopted": bool}
```

`open_days` と取引の決済日の和集合を、市場が開いた日にします。`total` は取引の損益の合計です。設定は `entry_confidence` を削除し、`adopt_win_day_ratio = 0.8`（0より大きく1以下）を追加します。

- [ ] `test_days_without_trades_count_as_zero`: 開いた日が5日、勝ちの取引が2日分なら `win_day_ratio == 0.4`、`traded_day_ratio == 0.4`、日の件数が5。
- [ ] `test_daily_metrics`: 日の損益 `[1, -2, -1, 0, -1, 3]` で、`worst == -2`、`longest_losing_streak == 2`、`max_drawdown == 4`。0の日は損失の連続を切ります。
- [ ] `test_exit_day_outside_open_days_is_counted`。
- [ ] `test_no_open_days`: 値は `None` と0件で、`adopted` は `False`。
- [ ] `test_each_criterion_blocks_adoption`: 3条件を1つずつ満たさない例と、全部満たす例。割合0.8ちょうどは満たします。区間の下限0は満たしません。

## 作業4: 学習、検証、最終確認、コマンド

変更するファイルは次のとおりです。

- `predict/evaluate.py`、`cli.py`
- `scripts/train-all.ps1`、`scripts/train-queued.ps1`
- `tests/predict/test_evaluate.py`、`test_final_check.py`、`test_predict_cli.py`

**呼び出し口:**

```python
def train(store, config, root, *, symbol, horizon_min, source, methods: Sequence[str],
          now_ms, progress=print) -> list[dict]
```

- 分割ごとに、値幅の模型は1回だけ学習し、全手法で共有します。向きと回帰は手法ごとに学習します。`ensemble` を指定した場合は、5手法を全部学習して平均します。
- 向きの学習と補正には、`np.sign(labels.change)` を渡します（変化が0の行だけを除きます）。回帰は正解がある全部の行です。
- どれかの手法が `NotEnoughData` になる分割は、全手法で飛ばします。
- 合図は `decide(...)` です。価格とスプレッドは、取引先の費用の下限を適用した区間の、合図の足の値です。
- 成績の `results` に次の項目を加えます。
  `daily`（`daily_performance` の結果）と `criteria`（`meets_criteria` の結果）。
  `signals_beyond_cost` と `mean_cost_rate`（行の費用÷価格の平均）。
  市場が開いた日は、評価の行が6時間分以上ある取引日と決済日です（最終レビューで更新）。的中率などの採点は今のままです。`adopted` は `criteria["adopted"]` です。
- 手法と方式の組ごとに、版を1つ保存し、試行を1件記録します。試行と版の `meta` に `method` と `decision` を入れます。失敗した学習は、`methods` を持つ試行を1件記録します。保存に失敗した場合は、まだ保存していない試行を全部 `ResultNotSaved` に持たせます。
- `final_check` は版の `decision` で合図を作り、`criteria` を記録します。`beats_baseline` の項目は `criteria` に置き換えます。
- コマンドの `--method` は、カンマ区切りか `all`（省略時）です。知らない名前はエラーです。結果は組ごとに1行表示します（手法、方式、取引数、損益の合計、勝ちの日の割合、採用）。
- `train-all.ps1` は銘柄と時間幅ごとに `train` を1回呼びます。`-Method` の初期値は `all` です。

テストは次のとおりです。既存のテストは、新しい呼び出し方に直して残します。

- [ ] `test_trials_per_method_and_decision`: 2手法で版が6件、試行が6件。各版を読み込めること。
- [ ] `test_ensemble_trains_all_members_once`: `ensemble` だけを指定しても、向きの学習の回数が「5手法×（分割数＋1）」。
- [ ] `test_signals_do_not_use_later_prices`: 境目より後の足を変えても、検証の成績と日ごとの値が同じ。
- [ ] `test_wide_spread_blocks_entries`: スプレッドを値動きより大きくした合成データでは、取引が0件で、勝ちの日の割合が0、採用しない。
- [ ] `test_direction_training_includes_small_moves`: 向きの学習の行は、スプレッド以下でも0でない変化を含むこと。
- [ ] `test_skipped_fold_is_skipped_for_all_methods`。
- [ ] `test_unsaved_records_are_kept`。
- [ ] コマンドの `--method` の解析と表示。

## 作業5: レポート

**ファイル:** 変更 `predict/report.py`、`tests/predict/test_report.py`

- 学習と最終確認の表に、方式、勝ちの日の割合、日の平均損益、90%の区間（取引がない日を含む）、最悪の日、損失の日の最長の連続、取引した日の割合、3つの基準の合否を追加します。
- 「採用した版を合わせた日ごとの成績」の表を追加します。銘柄と時間幅ごとに、採用した学習の版から、勝ちの日の割合が最も高い版（同じ場合は日の平均が高い版）を1つ選び、日ごとの損益を足します。日は、選んだ版の日の和集合です。版がない場合は「採用した版がありません」と表示します。
- 試行の数に、銘柄と時間幅ごとの手法と方式の組の数を含めます。
- 説明文の「90%の区間は…取引のない日を含みません」は、古い列の説明だと分かる文にします。
- 値はHTMLエスケープします。`daily` などの項目がない古い記録は、`-` を表示します。

テストは次のとおりです。

- [ ] `test_daily_columns_and_criteria`。
- [ ] `test_portfolio_sums_best_adopted_version_per_pair`: 同じ組の2版から1版を選び、2銘柄の同じ日の損益を足すこと。
- [ ] `test_portfolio_without_adopted_versions`。
- [ ] `test_old_records_render`。

## 作業7: 時系列の深層学習（作業6より先に実行）

変更するファイルは次のとおりです。

- 作成 `predict/sequence.py`、`tests/predict/test_sequence.py`
- 変更 `predict/models.py`、`predict/evaluate.py`、`predict/registry.py`、`cli.py`、`pyproject.toml` と関係するテスト

呼び出し口と値は次のとおりです。

- 手法の名前は `tcn` です。`METHODS` に加え、`all` に含めます。`ensemble` の部品には含めません。
- `SEQUENCE_LENGTH = 128`。予測で使う最後の足を含む、対象の銘柄の直近128本です。足りない分は0で埋めます。
- 1本ごとの値は、終値の変化率、高値と安値の幅、スプレッドの割合、始値から終値の変化率です。
- さらに、前の足との間隔（分の `log1p`）と、他の銘柄の終値の変化率（同じ時刻。ない場合は0）を使います。
- 1分ごとの値の行列を1つだけ作り、学習の時に行の位置から窓を取り出します。行数×128の配列を作り置きしません。
- 値の標準化は、学習の行の期間だけで求めます。表の特徴も同じ模型に渡します。
- 模型は、後ろの値を見ない畳み込みの残差の段を6つ重ねます。幅32、カーネル3、間隔1、2、4、8、16、32です。
- 出力は、上がる確率、変化の大きさ（0以上）、変化です。損失は、変化が0でない行の交差エントロピーと、目標を標準化した二乗誤差の和です。
- 回帰の目標は他の手法と同じ分位点で切ります。8周、1回512行、AdamW、学習率0.001、種を固定します。
- 確率の補正は、補正の行の単調回帰です。
- 学習はGPUがあればGPU、なければCPUで、単精度です。使った装置を試行に記録します。
- PyTorchは、`tcn` を使う時だけ読み込みます。ない場合は理由を示して失敗します。版には `torch` の版を記録し、違う場合は `ModelMismatch` です。
- 保存した版は、GPUのない環境でも読み込めること。
- `pyproject.toml` の追加の依存に `deep = ["torch==2.14.1+cu126"]` を加え、入手元をコメントに書きます。

テストは次のとおりです。テストはCPUで、小さい設定にします。

- [ ] `test_windows_use_only_past_bars`: 予測の足より後の足を変えても、窓の値が同じ。
- [ ] `test_short_history_is_padded`。
- [ ] `test_missing_other_symbol_is_zero`。
- [ ] `test_scaling_uses_training_period_only`。
- [ ] `test_model_is_causal`: 窓の後ろ側の値だけが、より後の出力に影響すること。
- [ ] `test_tcn_learns_simple_pattern`: 直前の変化の向きで決まる合成データに対し、確率の向きが分かれる。
- [ ] `test_save_and_load_gives_same_prediction`。
- [ ] `test_train_with_tcn_records_trials`: 方式ごとの版と試行。`predict_latest` が値を返す。
- [ ] `test_missing_torch_is_reported`。

## 作業6: 実データでの検証

- [ ] USD/JPYの15分幅を、全手法で学習します。共通キューを使い、時間とメモリを記録します。
- [ ] 問題がなければ、`gmo_fx` のFXの全銘柄と両方の時間幅を学習します。
- [ ] `report` で結果をまとめます。基準を満たす版がなければ、そのまま報告し、実践に進みません。
- [ ] 最終確認は、利用者の了解を得てから、選んだ版に1回だけ実行します。
- [ ] 設計書と台帳を実際の状態に直し、検査します。
