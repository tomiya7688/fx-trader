# 予想役と合算の実装計画

> **実装担当向け:** 各作業はテストを先に書きます。

## 要約

- 目的: 予想役を作り、均等、成績で重み付け、学習で重み付けの3方式を、選ぶ期間で同じ条件で比べます。
- 状態: 実施中（コードとテストは実装済み。実データでの比較は未実施）
- 最終確認日: 2026-11-29
- 設計: [場面に応じた合算と特徴の追加](../features/signal-orchestration.md)（作業の順序の3だけです。4の全銘柄への展開は対象外です）

**構成:** 新しい部品を3つ置きます。`predict/blend.py` は場面と3方式の合算、`predict/experts.py` は指標の予想役、`predict/orchestrate.py` は予想役の集め方、比較、試行の記録です。コマンド `orchestrate` を足します。既存の `portfolio`（候補の版、価格の読み込み、口座の模擬、成績の要約）と `evaluate`（読み込み、分割）、`decision`、`sessions`、`splits` を呼びます。

**使う技術:** Python 3.14、numpy、pytest、ruff。部品は追加しません。

## 全体の条件

- 全銘柄への展開（設計の作業の順序の4）、板と約定の予想役、予定表は、この計画の対象外です。
- 比べる期間は、`portfolio` と同じ「選ぶ期間」だけです。確かめる期間と最終確認の期間の足、合図、結果は読みません。
  - 選ぶ期間は `portfolio.periods(版, select_share)` の開始から境目の前までです。
  - 試行に `confirm_used: false`、`holdout_used: false` を記録し、最終確認の使用の記録を作りません。
- 重みと学習は、結果が確定した成績だけを使います。行 `j` の結果は、`j` の正解の終わりの時刻に確定します。予測の時刻 `t` の判断に入れるのは、確定の時刻が `t` 以前の行だけです。
- 正解がない行の結果は、確定しない行として扱います。重みにも学習にも入れません。
- 予想は価格差の期待値です。建てる向きと条件は、既存の `decision.decide`（期待値の大きさが往復の費用を超える向きに建てる）を使います。
- 模擬は、既存の版の合図と同じ形の配列にして `portfolio.simulate_account` で行います。成行、利益確定なし、取引額は `trade_risk_share` です。
- 価格は `portfolio.load_prices` で、選ぶ期間の終わりで切って読みます。
- 注文は送りません。テストで `data/` とネットワークを使いません。
- コメントは日本語のJSON風コメントを宣言の直前に書きます（`../templates/comment-rules/COMMENT_RULES.md`）。
- 確認は、次の3つを `.venv/bin/python` で実行し、どれも終了コード0にします。
  - `-m ruff format --check .`
  - `-m ruff check .`
  - `-m pytest -p no:cacheprovider`

## 重点的に見る失敗

1. 結果が確定する前の行の成績が、重みや学習に入ること。
2. 成績のある予想役がないのに、建てること。
3. 確かめる期間と最終確認の期間の価格や結果が、比較に入ること。
4. 予想役ごとの行がずれたまま合算すること。

## 作業1: 場面と3方式の合算

ファイルは `predict/blend.py` と `tests/predict/test_blend.py` です。

```python
METHODS = ("equal", "performance", "learned")
SCENE_COUNT = 16                       # 時間帯4 × 値動き2 × 流れの強さ2
NEVER_KNOWN_MS = 2**62                 # 結果が確定しない行の確定の時刻
class BlendSettings                    # half_life_days, shrink_count, adx_min, vol_window_days, refit_days, min_fit_rows, ridge
class Blended                          # ev, weights
def scene_codes(ts_ms, high_vol, strong_trend) -> np.ndarray
def trailing_mean(ts_ms, values, window_ms) -> np.ndarray
def expert_net(forecasts, cost, outcome) -> np.ndarray
def equal_blend(forecasts) -> Blended
def performance_blend(*, ts_ms, forecasts, cost, outcome, known_ms, scene, settings) -> Blended
def learned_blend(*, ts_ms, forecasts, atr, outcome, known_ms, scene, settings) -> np.ndarray
```

- 場面は3つの軸の組です。設計の軸と値（20日、25、100件）をそのまま初期値にします。
  - 時間帯: 日本時間の3時から9時が早朝、9時から16時が東京、16時から22時が欧州、22時から3時が米国です。
  - 値動き: 特徴 `atr_rate` が、直近20日（時刻で数える）の `atr_rate` の平均を超えるか。
  - 流れの強さ: 特徴 `adx`（ADX÷100）が0.25以上か。
- 予想役の1行の損益は、`符号(期待値) × 実際の変化 − 費用` です。期待値が0か欠けの行と、結果がない行は成績に入れません。
- 成績で重み付けは、設計の1から5の順です。
  - 予想役ごと、場面ごと、全場面ごとに、確定した行の損益の重み付きの平均÷標準偏差を求めます。
  - 重みは、確定の時刻が古いほど小さくします。半減期は20日です。
  - 場面の件数が2件以上なら、場面の成績に `件数 ÷ (件数 + 100)` を掛け、全場面の成績に残りを掛けます。2件未満は全場面の成績だけです。
  - 全場面の件数が2件未満の予想役と、成績が0以下の予想役の重みは0です。残りは成績に比例させ、予想がある予想役だけで合計を1にします。
  - 重みが全部0の行は、期待値を `nan`（建てない）にします。
- 均等は、予想がある予想役を同じ重みで平均します。
- 学習で重み付けは、リッジ回帰です。
  - 入力は、予想役の期待値÷ATRと、それに場面の軸（時間帯4、値動き2、流れの強さ2）のワンホットを掛けた値です。目標は実際の変化÷ATRです。
  - 7日ごとの区間の開始時刻より前に結果が確定した行だけで学習し、その区間の行を予測します。学習の行が200行未満の区間は出しません。

テストは次のとおりです。

- [x] `test_weights_do_not_use_outcomes_before_they_are_known`: 切り目より後に確定する結果を変えても、切り目までの行の重みと期待値が同じになる。
- [x] `test_a_result_known_exactly_at_the_decision_time_is_used`: 確定の時刻が予測の時刻と同じ結果は使う。
- [x] `test_no_trade_before_any_result_is_known`: 確定した結果がないうちは建てない。
- [x] `test_no_trade_when_no_expert_has_a_positive_score`: 全部の予想役の成績が0以下なら建てない。
- [x] `test_expert_without_a_record_gets_no_weight`、`test_unknown_outcomes_never_count`: 成績のない予想役は重み0、結果が確定しなければ建てない。
- [x] `test_weights_are_proportional_to_positive_scores`、`test_two_positive_experts_split_by_score`: 負の成績は重み0、正の成績は比例する。
- [x] `test_small_scene_is_pulled_toward_the_all_scene_score`: 件数の少ない場面は全場面の成績に近づく。
- [x] `test_recent_results_weigh_more_with_a_short_half_life`: 古い成績ほど軽い。
- [x] `test_learned_blend_uses_only_known_outcomes`、`test_learned_blend_waits_for_enough_rows_and_then_follows_the_good_expert`、`test_learned_blend_without_atr_gives_no_output`: 学習で重み付けの確定前の結果の不使用、待ち、当たる予想役への追従、ATRなしで出さない。
- [x] `test_scene_*`、`test_trailing_mean_uses_only_the_past_and_the_window`: 場面の区切りと、過去だけの平均。

## 作業2: 指標の予想役

ファイルは `predict/experts.py` と `tests/predict/test_experts.py` です。

```python
INDICATOR_EXPERTS: tuple[ExpertSpec, ...]   # name, group, kind(binned か category)
def expert_inputs(features: Features) -> dict[str, np.ndarray]
def fit_map(kind, x, y, bins=10) -> ExpertMap
def fit_indicator_experts(inputs, rows, target, bins=10) -> dict[str, ExpertMap]
def forecast_indicators(maps, inputs, rows, atr) -> np.ndarray      # 行 × 予想役、価格差
```

| 群 | 予想役 | 入力 |
| --- | --- | --- |
| 順張り | `ma_cross`、`macd`、`adx` | 特徴の `ma_cross`、`macd_hist`、`adx`×(`ma_cross`の符号) |
| 逆張り | `rsi`、`stoch`、`bollinger` | 特徴の同名の列 |
| 節目抜け | `donchian` | 特徴の `donchian` |
| 時間の癖 | `calendar_hour`、`calendar_weekday`、`calendar_fixing` | 日本時間の時、曜日、9時から9時55分未満か |

- 対応は、学習の行だけで作ります。`binned` は値を分位点で10区間に分けた区間ごとの平均、`category` は区分ごとの平均です。区間と区分が空なら0です。
- 目標は、実際の変化÷ATRです。予想は、対応の値にその行のATRを掛けた価格差です。ATRがない行は `nan` です。
- 対応は、学習と同じ分割で、分割ごとに学習の行（`fold.train`）だけで作り直します。補正の行と検証の行は使いません。

テストは `test_experts.py` に書きました。入力が特徴の列から作られること、時間の癖が日本時間で作られること、対応が区間の平均を再現して範囲の外を端の区間にすること、知らない区分が0になること、学習に使わない行の目標を変えても予想が同じことを確かめます。

## 作業3: 集め方、比較、記録、コマンド

ファイルは `predict/orchestrate.py`、`tests/predict/test_orchestrate.py`、`cli.py` です。

```python
class BlendData            # 選ぶ期間の行ごとの予想役の期待値と、合算と成績に使う値
def compare_blends(base, data, prices, start_ms, split_ms, config, settings) -> dict
def indicator_rows(store, meta, settings, start_ms, split_ms) -> IndicatorRows
def run_orchestration(store, root, config, source, now_ms, *, decision, settings, progress) -> list[dict]
```

- 予想役は、保存した版の合図の `ev`（学習の手法）と、指標の予想役です。
  - 版は `portfolio.candidates` で集め、建てる判定の方式が `decision`（既定は `direction_size`）のものだけを使います。
  - 学習の取得元、銘柄、時間幅ごとに1つのまとまりにし、1試行にします。まとまりの中で、最終確認の境目か予測の間隔が最初の版と違う版は使わず、理由を試行に残します。
- 指標の予想役の行は、版の情報の条件（取得元、他の銘柄、`step_min`、ATRの倍率、分割の日数）で足と特徴を作り直して作ります。特徴の名前が版と違えば失敗にします。
  - 学習の `_run_training` と同じ関数（`walk_forward`、`_period_end`）で、同じ分割と検証の行を求めます。
  - 学習が飛ばした分割は、版の合図に行がないので、共通の時刻の行に絞って除きます。
- 共通の行は、全部の版の合図の時刻と、指標の予想役の時刻の共通部分のうち、選ぶ期間に入る行です。
- 比べる対象は、3方式と、予想役の単独（1つの予想役だけで建てる）です。単独は、設計の「単独の指標の規則」「手法を1つだけ使う版」に当たります。
- 採用の印は、成績で重み付けと学習で重み付けに付けます。取引があり、選ぶ期間の1日の平均損益が均等より大きい場合だけです。均等は基準で印はありません。
- 試行は `kind="orchestrate"` で、まとまりごとに1件記録します。`methods`（1日の平均などの要約、重み、建てなかった行の数）、`experts`、`adopted`、`tried`（方式と予想役の単独の数）、`periods`、`versions`、`rejected_versions`、`settings` を持ちます。失敗は `status="failed"` と理由を記録して続けます。
- コマンドは `orchestrate --source <取得元,...> [--decision <方式>]` です。方式ごとの1日の平均、取引、採用の印を表示します。版がなければ終了コード1です。

テストは次のとおりです。

- [x] `test_compare_runs_three_methods_and_each_expert_alone`: 3方式と予想役の単独が揃い、試した数が合う。
- [x] `test_weighting_by_results_beats_the_equal_weights_and_is_adopted`: 当たる予想役と外れる予想役の組で、成績の重み付けが均等より良く、重みが当たる予想役に寄る。
- [x] `test_no_adoption_and_no_trade_when_no_expert_has_a_good_record`: 成績のある予想役がなければ、建てず、採用しない。
- [x] `test_rows_outside_the_select_period_are_rejected`: 選ぶ期間の外の行は受け付けない。
- [x] `test_prices_after_the_split_never_change_the_comparison`: 境目より後の価格を変えても結果が同じになる。
- [x] `test_run_records_one_trial_with_model_and_indicator_experts`: 合成の学習の結果から、試行が1件記録され、予想役と期間が入る。
- [x] `test_run_does_not_use_the_holdout_or_the_confirm_period`: 境目以後の足を書き換えても結果が同じで、最終確認の使用の記録が増えない。
- [x] `test_run_without_versions_records_nothing`、`test_run_failure_is_recorded_with_a_reason`、`test_orchestrate_cli_*`: 版がなければ記録せず、失敗は理由を記録し、コマンドが試行を記録する。

## 判断

- 予想役の期待値は価格差にします。版の合図の `ev` と同じ単位で、費用との比較がそのまま使えるためです。
- 成績の損益は、予想役が建てる条件（期待値の大きさが費用を超えること）を付けず、予想の向きがある全部の行で求めます。期待値の大きさの違いに左右されず、向きの当たりと費用の関係を測れるためです。
- 古い成績の重みは、確定の時刻の差で付けます。同じ時刻の判断で使う重みの比だけが成績に効くので、基準の時刻に左右されません。
- 場面の成績の件数が2件未満の場合は、全場面の成績だけを使います。ばらつきが求められないためです。
- 場面の時間帯は、早朝、東京、欧州、米国が重ならないように、日本時間の固定の時刻で区切ります。設計の特徴の時間帯（重なりあり）とは別です。
- 値動きの場面は、直近20日の平均を、予測の行の時刻で数えます。週末と休日の行がないため、日数ではなく時刻の幅にします。
- 学習で重み付けは、勾配ブースティングではなくリッジ回帰にします。入力が少なく、偶然に合わせる危険を設計が指摘しているためです。正則化は強め（入力の二乗の平均に等しい強さ）です。
- 指標の予想役の対応は、学習の行（`fold.train`）だけで作ります。設計の「学習の期間だけ」に合わせ、補正の期間は使いません。
- 比較は、選ぶ期間だけです。確かめる期間は、4で全銘柄へ広げる時に、選んだ組み合わせを1回だけ判定する場所で使います。
- 取引のない方式は、均等が負けていても採用しません。何もしないことは、設計の基準「何もしないこと」と同じで、方式の良さを示さないためです。
- 採用の比べ方は、1日の平均損益だけにします。設計が「均等より良い」としか決めておらず、勝ちの日の割合などの基準は、全体の判定（確かめる期間）に残すためです。
- 試した数は、方式と予想役の単独の数を記録します。偶然の確認（設計の取り入れの順の5）は、この計画の対象外です。
- 設定は `BlendSettings` の既定値と関数の引数に置き、設定ファイルへは移していません。設定ファイルの形が別の機能と重ならないようにするためです。
- 合算した合図は、版として保存しません。保存は、全銘柄へ広げる作業で、採用した組み合わせに対して行います。

## 制約と未決事項

- 追加の特徴（設計の作業の順序の2）は、このコードに入っていません。特徴は版2（今の特徴）です。追加の特徴が入った後は、特徴の群を予想役の入力に足せます。
- 節目抜けの予想役は、ドンチャンだけです。前日の高値・安値は、追加の特徴の群 `levels` が入ってから足します。
- 板と約定の予想役、経済指標の予定は未実装です。
- 時間の癖の予想役の、5と10の付く日と月末は、特徴の追加の後に足します。
- 成績で重み付けの最初の期間は、確定した成績がないので建てません。検証の行より前の成績は使えません。選ぶ期間が短いと、予想役の差が出にくくなります。
- 実データでの比較は未実施です。実行は `train` で版を作った後に `orchestrate --source <取得元>` です。
- 場面の軸の値（20日、25、100件、半減期20日、7日ごとの学習、200行）は初期値です。結果を見て見直します。
- 試した数が増えるほど、偶然に良い方式を選ぶ危険が増えます。結果は選ぶ期間だけの値です。
