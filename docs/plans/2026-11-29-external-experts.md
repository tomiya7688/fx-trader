# 外部の考え方を取り入れた予想役の実装計画

## 要約

- 目的: 類似チャート、テクニカル総合、建玉の偏りの3つの予想役を、合算に足します。
- 状態: 完了（実データでの確認は2026-11-29に実施。[結果](../features/external-experts.md#実データの結果)）
- 最終確認日: 2026-11-29
- 親ページ: [設計書の目次](../README.md)
- 設計: [外部の考え方を取り入れた予想役](../features/external-experts.md)
- 実行の方式: 作業ごとに実装の担当と確認の担当を分けます（superpowers:subagent-driven-development）

## 全体の制約

- Python 3.14。追加の依存は入れません。GPUの計算は、導入済みの`torch`を使います。
- 予測の時刻`t`の値は、`t`までに終わった足と、`t`までに利用できる建玉の行だけから作ります。
- 最終確認の期間の足は読み込んで使いません（境目で切ります）。
- テストは合成データだけです。外部に接続しません。公開リポジトリのため、実データと絶対パスを入れません。
- クラスと関数には、日本語のJSON風コメントを付けます。整形は`ruff format`、確認は`ruff check`です。
- 学習の実行中は、本体の作業フォルダを変更しません。実装は作業用のworktreeで行います。

## 重点の確認

1. 未来の足や、公表前の建玉の行が値に混じる（作業1、3、4）。
2. 長い価格がない銘柄や、建玉のファイルがない場合に、比較の全体が失敗する（作業4）。値なしと理由にします。
3. 長い価格の読み込みでメモリが増え続ける（作業4）。銘柄ごとに作って捨てます。
4. 追加の予想役を空にしても、今までと結果が変わる（作業4）。同じ結果になることをテストします。
5. 確かめる期間の価格で予想役の組が選ばれる（作業4）。

## 作業1: 建玉の取得と値

**ファイル:** 新規`src/fx_trader/predict/cot.py`、`tests/predict/test_cot.py`。変更`src/fx_trader/cli.py`、`src/fx_trader/predict/config.py`、`config/predict.toml`。`.gitignore`も確認します。

**インターフェース:**

- `CURRENCIES = {"JPY": "097741", "EUR": "099741", "GBP": "096742", "AUD": "232741"}`
- `CotRow(report_date: date, currency: str, long: int, short: int, open_interest: int)`
- `fetch_cot(read: Callable[[str], bytes], since: date) -> list[CotRow]`（1回の応答が上限件数なら次を`$offset`で読みます）
- `save_cot(path: Path, rows, fetched_ms: int) -> None`（一時ファイルから置き換えます）
- `load_cot(path: Path) -> list[CotRow]`（壊れていれば`ValueError`）
- `available_ms(report_date: date, delays) -> int`: 報告日の7日後の0時（UTC）。`delays`の範囲の報告日は、その日付と通常の遅い方
- `pair_values(rows, symbol: str, ts_ms: np.ndarray, delays, weeks: int = 52, min_weeks: int = 26) -> np.ndarray`: 偏差。値がなければ`nan`
- 設定`[orchestration]`の`cot_path`は`"data/external/cot.csv"`です。
- 設定`[orchestration]`の`cot_delays`は、次の4行です（始め、終わり、利用できる日）。
  - `["2013-10-01", "2013-11-05", "2013-11-12"]`
  - `["2018-12-18", "2019-03-05", "2019-03-12"]`
  - `["2023-01-31", "2023-03-14", "2023-03-28"]`
  - `["2025-09-30", "2025-12-16", "2025-12-30"]`
- 設定`[orchestration]`の`cot_max_age_days`は21です。
- コマンド`fetch-cot [--since 2011-01-01]`。取得先は`https://publicreporting.cftc.gov/resource/6dca-aqww.json`、利用者の情報を含まない`User-Agent: fx-trader`、時間切れ30秒

**テストの例:**

- `test_fetch_cot_reads_pages_and_checks_fields`: 仮の応答2回分が1つの一覧になる。項目の欠けと負の値は`ValueError`
- `test_available_ms_default_and_delay`: 2026-03-03（火）は2026-03-10の0時。2025-10-07は2025-12-30の0時
- `test_pair_values_ignore_unreleased_rows`: 利用できる時刻より前の`t`は、前の行までの値。後の行を変えても変わらない
- `test_pair_values_signs`: `USD_JPY`は円の偏りの符号が逆、`EUR_JPY`はユーロ−円、`EUR_USD`はユーロ
- `test_fetch_cot_command_keeps_old_file_on_failure`: 取得の失敗で終了コード1、前のファイルは同じ

## 作業2: テクニカル総合の値

**ファイル:** 新規`src/fx_trader/predict/rating.py`、`tests/predict/test_rating.py`。変更`predict/config.py`、`config/predict.toml`

**インターフェース:**

- `rating_values(series: Series, ts_ms: np.ndarray, timeframe_min: int) -> np.ndarray`: マイナス1から1。足が200本に満たない時刻は`nan`
- `ma_votes(bars) -> np.ndarray`、`oscillator_votes(bars) -> np.ndarray`: 行×指標の`-1/0/1`。指標の値が作れない所は`nan`
- 足は、`timeframe_min`分の区切りの高値、安値、終値（足がある区切りだけ。区切りが終わってから使います）
- 移動平均の指標と引数: SMAとEMA（10・20・30・50・100・200）、HullのMA(9)、一目均衡表(9,26,52)
- オシレーターの指標と引数:
  - RSI(14)、ストキャスティクス(14,3,3)、CCI(20)、ADX(14,14)
  - オーサム、モメンタム(10)、MACD(12,26,9)、ストキャスティクスRSI(3,3,14,14)
  - ウィリアムズ%R(14)、ブルベアパワー(13)、UO(7,14,28)
- 条件は、設計の参考元の公開ヘルプの要約に合わせます。移動平均は価格が上なら買い。RSIは30未満で上昇中なら買い、70超で下降中なら売り。CCIはマイナス100と100、ウィリアムズはマイナス80とマイナス20で同じ形。ストキャスティクスは20未満でK>Dなら買い、80超でK<Dなら売り。ADXは20超で上昇中の時の+DIと-DIの大小。オーサムは0の交差か、同じ側で2本続いた後の反転。モメンタムは前の足より上昇なら買い。MACDは信号線との大小。UOは70超で買い、30未満で売り。ストキャスティクスRSIとブルベアパワーは、EMA(50)より価格が上なら上昇の流れとします
- 設定`[orchestration.rating_timeframe_min]`: `"15" = 5`、`"60" = 15`、`"240" = 60`、`"1440" = 60`、`"11440" = 60`

**テストの例:**

- `test_rating_is_positive_in_a_steady_rise`と`..._negative_in_a_steady_fall`（移動平均の組は1とマイナス1）
- `test_rating_needs_200_bars`
- `test_rating_ignores_later_bars`と、区切りの途中の足を使わないこと
- 指標ごとに、条件の境目の合成の系列で票が決まること

## 作業3: 類似チャートの値

**ファイル:** 新規`src/fx_trader/predict/analog.py`、`tests/predict/test_analog.py`。変更`predict/config.py`、`config/predict.toml`

**インターフェース:**

- `Library(shapes: np.ndarray, outcome: np.ndarray, label_ms: np.ndarray)`（`float32`の`n×window`、`float32`、`int64`の昇順）
- `build_library(series, horizon_min, step_min, *, market, window, library_step_min) -> Library`
  - 行は`library_step_min`ごとで、正解が作れる行だけです。
  - `outcome`は、正解の中値の変化÷形の期間の1本の変化の標準偏差です。
- `analog_values(library, series, ts_ms, step_min, *, window, neighbors, refit_days, device=None) -> np.ndarray`
  - 作り直しの時刻は、UTCの1970年1月1日からの`refit_days`日ごとです。
  - その時刻までに正解が確定した行から、内積の大きい順の`neighbors`件の`outcome`を平均します。
  - 件数が足りないか、形が作れなければ`nan`です。
  - `device`がNoneで、CUDAが使える場合はCUDAで計算します。
- 形: `step_min`分の区切りの終値（足がある区切りだけ）の直近`window+1`本の対数の変化。平均0、長さ1。長さ0は作れないとします
- GPUのメモリ不足は、まとめる件数を半分にしてやり直し、1件でも足りなければCPUにします
- 設定: `analog_source = "fxcm"`、`analog_window = 40`、`analog_neighbors = 100`、`analog_library_step_min = 30`

**テストの例:**

- `test_library_rows_are_sorted_and_finished`
- `test_analog_finds_the_repeated_pattern`: 同じ形の後に上がる系列を混ぜ、値が正になる
- `test_analog_uses_only_rows_confirmed_by_refit`
- `test_analog_ignores_later_bars`
- `test_analog_not_enough_rows_is_nan`
- `test_analog_gpu_matches_cpu`（CUDAがなければ対象外）

## 作業4: 合算への組み込み

**ファイル:** 次を変更します。

- `predict/orchestrate.py`、`predict/compare.py`、`predict/report.py`、`predict/config.py`、`cli.py`
- `config/predict.toml`と、対応するテスト
- 文書`docs/features/signal-orchestration.md`、`external-experts.md`

**インターフェース:**

- 設定`extra_experts = ["analog", "rating", "cot"]`（知らない名前と重複は誤り。空は今までと同じ）
- `orchestrate.binned_ev(values, change, label_ms, targets, ts_ms, config) -> np.ndarray`: `indicator_ev`の区分の平均の部分を分けます。`indicator_ev`の結果は変えません
- `ExtraData(long_series: Series | None, cot_rows: list[CotRow] | None, reasons: dict[str, str])`
- `build_panel(versions, series, config, extra: ExtraData | None = None) -> ExpertPanel`: 追加の列は、指標の後に設定の順。`ExpertPanel`に`extra: tuple[str, ...]`と`unavailable: dict[str, str]`を足します
- 対応の元: `analog`と`rating`は版の入力の価格の予測の行、`cot`は長い価格の予測の行
- `select_experts(panel, names) -> ExpertPanel`: 列を選んだ表
- 合算の比較: 条件は方式×しきい値×予想役の組（`base`と`ext`）。追加を含む候補の名前は、末尾に`_ext`を足します。偶然の確率の列、試行の数（`condition_count`、`option_trials`、`tried_conditions`）に両方を含めます。基準の`equal`は、選ばれた組の予想役を使います
- 長い価格は、銘柄ごとに`analog_source`から版の最終確認の境目より前だけを読み、形と対応を作った後に捨てます

**テストの例:**

- `test_binned_ev_keeps_indicator_ev`（今の値と同じ）
- `test_empty_extra_experts_keeps_results`
- `test_missing_cot_file_marks_unavailable`と`test_missing_long_prices_marks_unavailable`
- `test_expert_sets_are_selected_on_the_select_period`: 確かめる期間の価格を変えても、選ぶ組が同じ
- `test_extra_experts_ignore_holdout`: 境目より後の足と建玉を変えても同じ
- `test_all_variants_counted_with_expert_sets`
- レポートに、選んだ組、追加の予想役の値なしの理由が出ること

## 実データでの確認（実装の後、1回）

1. `fetch-cot`で建玉を取得します。
2. 当日の版の全部を渡して、合算の比較を共通キューで1回実行します。時間の上限は設定の値です。超えた場合は記録して、勝手に再投入しません。
3. 選んだ組、追加の予想役の値がある行の割合、時間とメモリを記録します。
