# 時間幅と特徴の追加の実装計画

> **実装担当向け:** `superpowers:subagent-driven-development` で、作業を順に実装します。各作業はテストを先に書きます。

## 要約

- 目的: 240分と当日の終わりまでの時間幅を足し、特徴を足して、FXの5銘柄で前と後を同じ期間で比べます。
- 状態: 実施中
- 最終確認日: 2026-11-28
- 設計: [場面に応じた合算と特徴の追加](../features/signal-orchestration.md)（作業の順序の1と2だけです）

**構成:** 新しい部品 `predict/sessions.py` が取引日と全決済の時刻を持ちます。`labels.py` と `features.py` が時間幅と特徴を足します。新しい部品 `predict/compare.py` とコマンド `compare` が前後を比べます。

**使う技術:** Python 3.14、numpy、pytest、ruff。部品は追加しません。

## 全体の条件

- 予想役、重み付け、全銘柄への展開（設計の作業の順序の3と4）は、この計画の対象外です。
- 時刻はUTCのエポックミリ秒です。予測の時刻 `t` は、使う最後の足 `i` の開始の1分後です。
- 取引日は日本時間7時で区切ります。新しく建てないのは日本時間3時から7時です。全決済は3時30分です。
  - どれも今の `backtest.py` と `evaluate._trading_day` の定義と同じ値です。
- 特徴と正解は、`t` より後の足を使いません。正解だけが `t` より後の足を使います。
- 値が作れない行は、今と同じく、特徴に `nan` を入れて行ごと除きます。推測で埋めません。
- 最終確認の期間の価格と試行を、比べる作業に使いません。
- 注文は送りません。テストで `data/` とネットワークを使いません。
- コメントは日本語のJSON風コメントを宣言の直前に書きます（`../templates/comment-rules/COMMENT_RULES.md`）。
- gitのリポジトリではないため、コミットはしません。
- 確認は、次の3つを `.venv/Scripts/python.exe` で実行し、どれも終了コード0にします。`scripts/check.ps1` は実行しません。
  - `-m ruff format --check .`
  - `-m ruff check .`
  - `-m pytest --basetemp=.pytest-tmp/fx_pytest_hf -p no:cacheprovider`

## 重点的に見る失敗

1. 前日の値に、まだ終わっていない取引日の足が入ること（作業2）。
2. 当日の終わりまでの正解が、全決済の時刻をまたぐこと（作業1）。
3. 正解の長さが変わる時間幅で、学習の正解が次の区間に入ること（作業1）。
4. 比べる作業が、最終確認の期間の価格を読むこと（作業3）。

## 作業1: 240分と当日の終わりまでの時間幅

ファイルは `predict/sessions.py` と `tests/predict/test_sessions.py` を作ります。
`labels.py`、`backtest.py`、`evaluate.py`、`registry.py`、`config.py`、`report.py` を直します。
`config/predict.toml` と `scripts/train-all.ps1`、`tests/predict/test_labels.py` と `test_evaluate.py` も直します。

```python
EOD_HORIZON = 1440                    # 当日の終わりまでを表す時間幅(分)
EOD_MIN_REMAINING_MIN = 120           # 全決済までの残りがこれ未満の時刻は予想しない
TRADING_DAY_SHIFT_MS = 2 * 3_600_000  # 日本時間7時で区切るためのずれ
def trading_day(ts_ms: np.ndarray) -> np.ndarray            # 取引日の番号(int64)
def next_close_all(ts_ms: np.ndarray) -> np.ndarray         # 時刻より後の最初の3時30分
def no_entry(ts_ms: np.ndarray) -> np.ndarray               # 3時から7時の前ならTrue
def prediction_window(ts_ms: np.ndarray, horizon_min: int) -> np.ndarray  # 予想する時刻ならTrue
def label_end_ms(ts_ms: np.ndarray, horizon_min: int) -> np.ndarray       # 正解の終わりの時刻
def stop_basis_min(horizon_min: int) -> int                 # 損切りのATRに使う足の分
```

- 設定は `horizons = [15, 60, 240, 1440]`、`step_minutes` は `"240" = 30`、`"1440" = 60` にします。
- `config.py` は、1から1200までの時間幅と1440だけを受け付けます。1440は当日の終わりまでを表します。
- `prediction_window` の定義は次のとおりです。残り `r = next_close_all(t) − t` です。
  - 15分と60分: 全部の時刻でTrueです。今と同じ行を作ります。
  - 240分: `no_entry(t)` でなく、`r ≥ 240分` の時刻です。日本時間7時から23時30分になります。
  - 1440: `no_entry(t)` でなく、`r ≥ 120分` の時刻です。日本時間7時から1時30分になります。
- `label_end_ms` は、固定の時間幅では `t + 時間幅`、1440では `next_close_all(t)` です。
- `make_labels` の呼び出し口は変えません。正解の足は、開始が `label_end_ms − 1分` の足です。
  - その足があり、`i` との位置の差が分の差と同じ場合だけ有効です。欠けが1分でもあれば無効です。
  - 変化は、その足の終値 − `close[i]` です。向きの決め方（スプレッド以下は0）は今と同じです。
  - 固定の時間幅の値は、今の `index + horizon_min` と同じになります。
- `evaluate._run_training`、`_prepare_check`、`registry` の予測は、特徴を作った直後に `prediction_window` の行だけにします。
  - `features.subset(features, mask) -> Features` を足して使います。予測の時刻が外なら、予測は `None` です。
  - `_excluded` は、窓の外の時刻を欠けとして数えません。引数に `horizon_min` を足します。
- 空ける分は今の式 `horizon_min + delay_min + 1` のままです。1440では1442分になります。
  - 当日の終わりまでの正解は最長1230分（7時から翌3時30分）なので、学習の正解が次の区間に届きません。
- 損切りの幅は `stop_widths(series, stop_basis_min(h), 倍率)` にします。1440だけ240分の足を使い、他は今と同じです。
- 模擬の売買は変えません。1440の建玉は、時間で決済する前に必ず3時30分の全決済で閉じます。
  - `backtest._next_close_all` と `_no_entry` は `sessions` を呼ぶ形にし、値は変えません。
- 1銘柄に建玉1つ、建てない時間帯、`signals.npz` の項目、口座の模擬は変えません。
- レポートは時間幅が1440の行を「当日の終わり」と表示します。`report.horizon_text(h) -> str` を足します。
- `train-all.ps1` は `-Horizon 240,1440` をそのまま受け付けます。説明の行に1440の意味を書きます。

テストは次のとおりです。

- [ ] `test_next_close_all_matches_backtest`: 1日の全部の分で、`backtest._next_close_all` と同じ値になる。
- [ ] `test_window_240`: 日本時間23時30分はTrue、23時45分と3時から7時の前はFalseになる。
- [ ] `test_window_eod`: 1時はTrue、1時30分を過ぎた時刻と3時から7時の前はFalseになる。
- [ ] `test_eod_label_ends_at_close_all`: 正解の終わりが次の3時30分で、全決済の時刻をまたがない。
- [ ] `test_eod_label_invalid_with_gap`: 途中の1分の欠けと、週末で3時30分の足がない場合は無効になる。
- [ ] `test_fixed_labels_unchanged`: 15分と60分の正解が、変更前の式と同じ値になる。
- [ ] `test_eod_embargo`: 学習の行の正解の終わりが、すべて補正の最初の時刻以前になる。
- [ ] `test_eod_trade_closes_at_close_all`: 1440の取引は理由が `close_all` で、時刻が3時30分になる。
- [ ] `test_eod_stop_uses_240_bars`: 1440の損切りの幅が、240分の足のATRと同じになる。
- [ ] `test_config_rejects_long_horizon`: 1201と1441は設定の誤りになる。
- [ ] `test_train_eod_saves_signals`: 合成のデータで1440を学習し、合図の時刻がすべて窓の中になる。

### 判断（作業1）

- 当日の終わりまでは時間幅1440で表します。表、版の名前、境目の鍵が整数のまま使え、模擬の売買も変えずに済むためです。
- 240分にも時刻の窓を付けます。全決済によって途中で閉じる取引を学習の正解と食い違わせないためです。
- 15分と60分には窓を付けません。前の版と同じ行で比べられるようにするためです。
- 当日の終わりまでの損切りの幅は240分の足で求めます。1440分の足はUTCの0時で区切られ、全部の分がそろわないためです。
- 正解の途中の欠けは、今と同じく無効にします。模擬の売買が欠けで決済するので、正解と合わせるためです。
- 空ける分は1442分のままにします。正解の最長の1230分より長く、式を変えずに済むためです。

## 作業2: 特徴の追加と特徴の版の更新

ファイルは `predict/features.py`、`config.py`、`evaluate.py`、`registry.py`、`cli.py` を直します。
`config/predict.toml`、`tests/predict/test_features.py` を直し、`tests/predict/fixtures/features_v2.npz` を作ります。

```python
FEATURE_VERSION = 3
HISTORY_MS = 40 * _DAY_MS
FEATURE_GROUPS: dict[str, tuple[str, ...]]   # 群の名前から列の名前へ。下の表の順
def feature_names(others: Iterable[str], groups: Iterable[str] = ()) -> tuple[str, ...]
def build_features(series: Series, *, step_min: int, others: dict[str, Series],
                   groups: Iterable[str] = ()) -> Features
def subset(features: Features, mask: np.ndarray) -> Features
```

- 列の順は、今の基本の列、他の銘柄の列、群の列（`FEATURE_GROUPS` の順）です。群が空なら版2と同じ列です。
- 設定に `feature_groups = ["trend", "levels", "round", "session", "events"]` を足します。空の一覧も受け付けます。
- コマンド `train` に `--feature-groups <カンマ区切りかnone>` を足します。指定すると設定の値より優先します。
- 版の情報に `feature_groups` を保存します。読み込みと予測は、版の群で列を作って名前を照合します。
- 記号は、`i` が最後の足の位置、`c = close[i]`、`d = trading_day(ts[i])` です。
- `a` は60分の足（`resample(series, 60)`）のATR(14本)で、`t` までに終わった最後の足の値です。
  - 足がなければ `nan`、`a ≤ 1e-9 × c` なら `a` で割る列は0にします。

| 群 | 列 | 定義 |
| --- | --- | --- |
| trend | `ret_240`、`ret_1440` | `c / close[i−n] − 1`。nは足の本数。`i < n` なら `nan` |
| trend | `vol_ratio` | 直近60本と28800本の1分の対数変化の二乗平均の平方根の比。分母0は0 |
| levels | `prev_high`、`prev_low`、`prev_close` | `(c − 値) / a`。値は前の取引日の高値、安値、最後の終値 |
| levels | `day_open`、`day_high`、`day_low` | `(c − 値) / a`。値は取引日 `d` の最初の始値、`i` までの高値と安値 |
| round | `round_gap` | `(c − s × round(c / s)) / a`。`s = 0.5 × 10^(floor(log10(2c)) − 2)` |
| session | `sess_tokyo`、`sess_europe`、`sess_us` | `t` の日本時間が9時から15時、16時から1時、22時から6時なら1 |
| session | `to_fixing` | `((9時55分 − tの日本時間の分) mod 1440) / 1440` |
| session | `gotobi`、`month_end` | 取引日の日付が5と10の付く日か、その月の最後の平日なら1 |
| events | `nfp_day` | 取引日の日付が、その月の最初の金曜日なら1 |

- 前の取引日は、`d` より前で、足が360本以上ある最後の取引日です。週末、休日、短い日は飛ばします。
  - 前の取引日は、`d` の開始（日本時間7時）より前に終わっています。`t` より後の足は入りません。
  - 40日の中に見つからなければ `nan` です。
- 取引日 `d` の高値と安値は、`d` の最初の足から `i` までの累積です。`i` より後の足は使いません。
- `t` が7時ちょうどの行は、最後の足（6時59分）の取引日を当日とします。
- 取引日の日付は、`d` の開始の日本時間の日付です。平日の判定は暦だけで行い、日本の祝日は見ません。
  - 5と10の付く日が土日なら、直前の金曜日を1にします。月の日数が30日未満の月は最後の日も含めます。
- `round_gap` の区切りは、USD/JPYの150円で0.5円、EUR/USDの1.08で0.005、BTC_JPYの1500万円で5万円です。
- 列は1本ずつfloat32の行列に入れ、float64の作業の配列は1分足の長さで5本までにします。
- 版2の版は、版の番号の違いで読み込みと予測の対象から外れます。`signals.npz` と試行の記録は残ります。

メモリと時間の見込みは次のとおりです。実測は `train-all.ps1` の最大メモリの表示で記録します。

| 項目 | 3年の1分足の1銘柄あたりの見込み |
| --- | --- |
| 1分足の行 | FX約108万行（平日783日×約1380分）、暗号資産約158万行 |
| 1分足の表 | 6列×8バイトで、FX約52MB、暗号資産約76MB。他の4銘柄の時刻と終値で約69MB |
| 特徴の行列 | 15分先は約21.6万行×38列×4バイトで約33MB。240分は約2.7万行、1440は約1.5万行 |
| 新しい列の作業の配列 | 1分足の長さのfloat64が5本で約43MB |
| tcnの入力 | 足の表が108万行×9列×4バイトで約39MB。GPUは1回512行×128分×9列で約2.4MBです |
| 1回の学習の最大 | 約1.5GB以下の見込みです（未計測）。32GBのPCで1件ずつ動かすので収まります |
| 時間 | 木の手法は列の数に比例し、約1.8倍の見込みです。240分と1440は行が少なく短くなります |
| 予測の読み込み | 40日×5銘柄で約29万行、約14MBです。今の14日の約3倍ですが、1回0.1秒程度の見込みです |

テストは次のとおりです。

- [ ] `test_v2_columns_unchanged`: 群が空なら、変更前に保存した `features_v2.npz` と名前、値、行が同じになる。
- [ ] `test_new_features_ignore_future_bars`: `i` より後の足を変えても、全部の新しい列が同じになる。
- [ ] `test_previous_day_is_finished`: 取引日の途中の行の前日の値が、その前の取引日の値になる。
- [ ] `test_previous_day_skips_weekend_and_short_day`: 月曜の前日は金曜で、足が360本未満の日は飛ばす。
- [ ] `test_day_levels_are_cumulative`: 当日の高値と安値が、`i` までの足だけから求まる。
- [ ] `test_seven_oclock_row`: 7時ちょうどの行は、6時59分の足の取引日を当日とする。
- [ ] `test_round_step`: 上の3つの価格で区切りが表の値になる。
- [ ] `test_calendar_flags`: 5と10の付く日、土日の振替、月末の平日、最初の金曜日が正しく1になる。
- [ ] `test_vol_ratio_needs_history`: 28800本に満たない行は除かれる。
- [ ] `test_feature_groups_round_trip`: 版に保存した群で、予測の列と名前が学習と同じになる。
- [ ] `test_v2_version_is_rejected`: 特徴の版2の版は、読み込みで `ModelMismatch` になる。

### 実装の状況（作業2）

- 2026-11-29に実装しました。特徴の版は3、読み込む期間は40日です。群は `features.py` の `FEATURE_GROUPS` です。
- `train --feature-groups`、設定の `feature_groups`、版の情報の `feature_groups`、`train-all.ps1 -FeatureGroups` を足しました。
- 設定の `feature_groups` を省くと、群なしと同じです。版の情報に群がなければ、群なしとして扱います。
- 統合テストの合成の価格は6日分で、長い期間の特徴に足りません。`small_config` は群なしにしています。
- 作業3の `compare` は、次の状況です。

### 判断（作業2）

- 「直近1440分」と「28800本」は足の本数で数えます。週末と休日で行が消えないようにするためです。
- 20日は28800本（24時間×20日）とします。40日の読み込みでFXの平日が約28日あり、足ります。
- 節目の価格は60分の足のATRで割ります。時間幅ごとに値が変わらないようにするためです。
- 区切りの価格は価格の桁から決めます。銘柄ごとの設定が要らず、BTCのように値が大きく動く銘柄にも使えるためです。
- 時間帯は日本時間の固定の時刻にします。夏時間の1時間のずれは、時刻の周期の列で補えるためです。
- 日本の祝日と、雇用統計の日の例外は扱いません。取得元が未決で、設計も第1金曜の規則としているためです。
- 群を設定と引数で選べるようにします。群ごとの前後の比較と、効かない群を外すことに使うためです。

## 作業3: 前と後の比較

ファイルは `predict/compare.py`、`tests/predict/test_compare.py`、`cli.py`、`report.py`、`scripts/train-all.ps1` を直すか作ります。

```python
def compare_versions(store: Store, root: Path, config: PredictConfig,
                     before: Sequence[str], after: Sequence[str]) -> dict[str, Any]
def run_compare(store: Store, root: Path, config: PredictConfig,
                before: Sequence[str], after: Sequence[str], now_ms: int) -> dict[str, Any]
```

- コマンドは `compare --before <版,...> --after <版,...>` です。試行を `kind="compare"` で1件記録します。
- 前と後の版は、銘柄、時間幅、取得元、手法、方式、`holdout_start` がすべて同じ組にします。違えば誤りです。
- 版は `load_meta` と `load_signals` だけで読みます。模型は読まないので、特徴の版が違っても比べられます。
- 比べる期間は、両方の検証の期間の重なり（最初の時刻の遅い方から、最後の時刻の早い方まで）です。
- 価格は `holdout_start` より前に始まる足だけを読みます。`use_holdout` は呼びません。
- 各版の重なりの中の合図を `backtest.simulate` で模擬します。損切りの幅は合図の `stop_width` を使います。
- 成績は `metrics.daily_performance` で、1日の平均損益、勝ちの日の割合、取引の数、最悪の日です。
- 群の採用は、240分と1440の各銘柄で、全部の群の版と1つの群を外した版を比べて決めます。
  - 外した版より、方式と手法の中央値の1日の平均損益で上回る組が、10組中6組以上なら採用します。
  - 試した組と群の数を、試行に記録します。採用した群は `config/predict.toml` の `feature_groups` に残します。
- `train-all.ps1` に `-FeatureGroups` を足し、`train --feature-groups` に渡します。
- レポートに「前と後の比較」の節を足し、組ごとの前、後、差を表示します。

テストは次のとおりです。

- [ ] `test_compare_uses_common_period`: 検証の期間がずれた2つの版を、重なりの期間だけで比べる。
- [ ] `test_compare_ignores_holdout_prices`: 境目以後の価格を変えても、結果が同じになる。
- [ ] `test_compare_does_not_use_holdout`: 実行後も最終確認の使用の記録が増えない。
- [ ] `test_compare_reads_v2_signals`: 特徴の版2の版の合図を読み、模型を読まずに比べられる。
- [ ] `test_compare_rejects_mismatched_pairs`: 銘柄、時間幅、境目が違う組は誤りになる。
- [ ] `test_compare_cli_records_trial`: 試行が1件記録され、試した組の数が入る。
- [ ] `test_compare_section`: レポートに比較の節が出る。

### 実データでの手順

- [ ] 作業1と2の後に、共通キュー（`gpu-training`）で学習します。手法は `logistic,boosting` です。
  - 前: FXの5銘柄×4つの時間幅を `-FeatureGroups none` で学習します。列は版2と同じです。
  - 後: 同じ組を全部の群で学習します。前と同じ日に実行し、境目を同じにします。
  - 群を1つ外した版: 240分と1440で、5銘柄×5群を学習します。
- [ ] `compare` を実行し、レポートで群ごとの結果を確かめます。所要時間と最大メモリも記録します。
- [ ] 最終確認は実行しません。前の版2の版の合図も、参考として同じ期間で比べます。

### 実装の状況（作業3）

- 2026-11-29に、`predict/compare.py`、`compare --before --after`、レポートの「前と後の比較」の節、テストを実装しました。
- 群の採用の自動判定（10組中6組以上）は未実装です。実データの学習の後に、試行の結果を見て作ります。
- `train-all.ps1 -FeatureGroups` は実装済みです。実データでの学習と比較は未実施です。

### 判断（作業3）

- 前の成績は、群を空にした今のコードで作り直します。版2の版は読めませんが、列と値が同じだからです。
- 版2の版の合図と試行は消しません。作り直した前の版と合うかを確かめる材料にします。
- 比べるのは検証の期間だけです。組み合わせの選択も同じ期間を使うので、偶然の危険は試行の数で示します。
- 前と後は同じ日に学習します。境目は30日を超えないと進まないので、同じ日なら同じ境目になるためです。

## 制約と未決事項

- 1440は1日に1銘柄1回しか建たないため、勝ちの日80%には多くの銘柄が要ります。
- FXの欠けは少なく、2026-11-28の測定では、当日の終わりまでの99.9%の時刻が欠けなしでした（直近90日を除く1年、USD/JPYとEUR/USD）。
- GMOコインの現物BTCは取引のない分が多く、欠けなしは60分で7.8%、240分で1.6%、当日の終わりで0.3%でした。
- 暗号資産へ広げる前に、取引のない分と、取れなかった分を分けて扱う決まりを設計します。この計画（FXの5銘柄）では変えません。
- 40日の読み込みでも、年末年始などで28800本に届かない時刻は予測しません。
- 時間帯の境目、区切りの価格の式、採用の6組の値は初期値で、比べた結果で見直します。
