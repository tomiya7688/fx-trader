# 予想役の合算、二段目の判定、倍率の段階の実装計画

> **実装担当向け:** `superpowers:subagent-driven-development` で、作業を順に実装します。各作業はテストを先に書きます。

## 要約

- 目的: 予想役（学習の版と指標の規則）を、各回の判断で最近当たっているものほど重くして合算します。二段目の判定、倍率の段階、基準との比較、偶然の確率の表示を足し、同じ期間で比べます。
- 状態: 実施中（作業1から5は実装済み。実データでの比較は1回実施し、不採用）
- 最終確認日: 2026-11-29
- 設計: [場面に応じた合算](../features/signal-orchestration.md)、[予算とリスクのレバレッジ](../features/risk-and-allocation.md#レバレッジ)、[全体の判定](../features/portfolio-selection.md)

**構成:** 新しい `predict/orchestrate.py` が予想役の表と3つの合算の方式を持ち、`predict/meta.py` が二段目の判定を持ちます。
`predict/overfit.py` が偶然の確率を求めます。合算の結果は今の `Candidate.signals` と同じ形にし、`portfolio.py` の模擬と選び方をそのまま使います。

## 全体の条件

- 時刻はUTCのエポックミリ秒です。予測の時刻 `t` は、使う最後の足の開始の1分後です。約定は `t + 1分` の足です。
- 判断の時刻 `t` で使える結果は「確定した結果」だけです。取引の結果は `exit_ms + 1分 ≤ t`、正解の変化は `label_end_ms(行の時刻) ≤ t` の行です。
- 重み、指標の対応、学習で重み付けする模型、二段目の模型は、この確定した結果だけで作ります。
  - 成績による重みは、判断のたびに、その時刻までに確定した全部の結果で更新します（設計の「各回の判断」）。
  - 指標の対応と2つの模型の作り直しは7日ごとです。設計の週1回の学習し直しに合わせます。
- 方式、閾値、倍率の使用は、選ぶ期間で決めます。確かめる期間は、選んだものの判定に1回だけ使います。
  - 確かめる期間でも、模型は確定した結果で作り直します。これは選び直しではなく、実際の運用と同じ動きです。
- 最終確認の期間の価格と合図は読みません。版の境目の最小値で切る `compare._method_data` を使います。
- 比べた条件は、全部を試行の数に数えます（基準、方式、閾値、倍率、`choose_options` の条件）。
- 全体の基準（勝ちの日80%以上、1日の平均の90%の区間の下限が正、最悪の日10,000円以内、60日以上）は変えません。
- 1日数千円から2万円の目標は約束できません。届かない場合も基準を下げず、足りない値を表示します。
- 注文は送りません。テストで `data/` とネットワークを使いません。コメントは日本語のJSON風コメントを宣言の直前に書きます。
- 確認は `.venv/Scripts/python.exe` で次の3つを実行し、どれも終了コード0にします。
  - `-m ruff format --check .`、`-m ruff check .`、`-m pytest --basetemp=.pytest-tmp/fx_pytest_so -p no:cacheprovider`

## 重点的に見る失敗

1. 重みか模型が、判断の時刻にまだ決済していない取引や、正解の終わりが来ていない行を使うこと（作業1から3）。
2. 指標の対応を、検証の期間の全体で作ること（作業1）。
3. 二段目の閾値か倍率の段階を、確かめる期間の結果で決めること（作業3と4）。
4. 倍率で1回の損失の上限（2%）や日の損失の上限を超えること、8倍を確認なしで使うこと（作業4）。
5. 試した条件を数え漏らし、偶然の確率を小さく見せること（作業5）。

## 作業1: 予想役の表と確定した結果

ファイルは `predict/orchestrate.py`（新規）、`predict/config.py`、`config/predict.toml`、`predict/portfolio.py` です。
テストは `tests/predict/test_orchestrate.py` です。

```python
INDICATOR_EXPERTS = ("ma_cross", "macd_hist", "rsi", "stoch", "bollinger", "donchian", "hour")
SESSIONS = ("early", "tokyo", "europe", "us")   # 日本時間 3-9時、9-16時、16-22時、22-3時
class OrchestrationConfig:   # [orchestration] の値
    half_life_days: float = 20.0; shrink_rows: int = 100; min_expert_rows: int = 30
    adx_trend: float = 25.0; vol_days: int = 20; refit_days: int = 7; indicator_bins: int = 5
    history_days: int = 100; pbo_max: float = 0.5
    learned_min_rows: int = 500; ridge_alpha: float = 10.0
    meta_min_rows: int = 300; meta_thresholds: tuple[float, ...] = (0.5, 0.55, 0.6)
    tier_edges: tuple[float, ...] = (1.0, 1.5, 2.0, 3.0); tier_z: float = 1.645
    max_tier_backtest: int = 4; pbo_blocks: int = 16; pbo_min_days: int = 64
    max_cells: int = 20_000_000; time_limit_minutes: int = 240
class ExpertPanel:   # 1つの(取引先, 銘柄, 時間幅)の行ごとの予想役の値
    ts_ms: np.ndarray; names: tuple[str, ...]; ev: np.ndarray        # 行×予想役。値がない所はnan
    pnl: np.ndarray; settle_ms: np.ndarray        # 行×予想役の取引のR(費用込み)と確定の時刻
    change: np.ndarray; label_ms: np.ndarray      # 行ごとの正解の変化と、その確定の時刻
    context: np.ndarray                           # 行ごとの場面の番号 0..15
    base: dict[str, np.ndarray]                   # cost, stop_width, atr, hour(合図と同じ値)
def context_of(features: Features, ts_ms: np.ndarray, config: OrchestrationConfig) -> np.ndarray
def indicator_ev(name: str, features: Features, change: np.ndarray, label_ms: np.ndarray,
                 ts_ms: np.ndarray, config: OrchestrationConfig) -> np.ndarray
def build_panel(versions: Sequence[Candidate], series: Series, config: PredictConfig) -> ExpertPanel
def settled(settle_ms: np.ndarray, now_ms: int) -> np.ndarray   # settle_ms ≤ now_ms
```

- 予想役は、同じ取引先、銘柄、時間幅の学習の版（`signals.npz` の `ev`）と、7つの指標の予想役です。行は版の合図の時刻の和集合です。
- `load_prices` に `history_days: int = 0` を足し、読み始めを最初の合図より前へずらします。既定の0で今と同じ値です。
- 指標の値は `build_features(series, step_min=..., others={})` の列を使います。`hour` は日本時間の時と曜日（月から木、金）の組です。
- `indicator_ev` は、値を確定した行の分位で `indicator_bins` 個に分け、区分ごとの正解の変化の平均を期待値にします。
  - 区分の境目と平均は、7日ごとの作り直しの時点で確定した行だけで作ります。確定した行が200未満の間はnanです。
- 予想役ごとの取引の結果は、`portfolio._trade_table` を成行、利益確定なし（`Options("market", 0.0)`）で呼んで作ります。
  - 予想役の向きは、期待値の大きさが費用を超える行の符号です。Rは `pnl_unit ÷ risk_unit`、確定の時刻は `exit_ms + 1分` です。
- 正解の変化は `make_labels(...).change`、確定の時刻は `label_end_ms(t)` です。
- 場面は、時間帯4つ × 値動き2つ × 流れの強さ2つの16です。
  - 値動きは、`atr_rate` が直前 `vol_days` 日の行の平均を超えるかです。流れの強さは、`adx × 100 ≥ adx_trend` かです。
- 行の数 × 予想役の数が `max_cells` を超えたら `MemoryError` でなく `ValueError` にし、試行を失敗にします。

テストは次のとおりです。

- [x] `test_panel_future_bars_ignored`: 行の時刻より後の足を変えても、その行の予想役の期待値と場面が同じになる。
- [x] `test_indicator_ev_uses_settled_only`: 正解の終わりが判断の時刻より後の行の変化を変えても、期待値が同じになる。
- [x] `test_indicator_ev_needs_rows`: 確定した行が200未満の間はnanになる。
- [x] `test_settle_time_is_exit_plus_minute`: 確定の時刻が決済の足の1分後になる。
- [x] `test_context_codes`: 作った例の16の場面の番号が、時間帯、値動き、ADXの組と一致する。
- [x] `test_load_prices_history_default`: `history_days = 0` の読み込みが変更前と同じになる。
- [x] `test_panel_cell_limit`: 上限を超える表が `ValueError` になる。

### 判断（作業1）

- 予想役の成績は、損切りまで含めた取引の結果（R）で測ります。設計の「費用を引いた損益」で、模擬と同じ数え方にするためです。
- 指標の対応と学習の模型の目的は、正解の変化にします。予想役の向きに関係なく全部の行で作れるためです。
- ADXは場面の軸だけに使い、予想役にしません。向きを持たないためです。設計の順張りの予想役は、移動平均の交差とMACDで表します。
- 節目抜けの前日の高値と安値、板と約定は、この計画では足しません。前者は特徴の群 `levels` の採用の比較の後、後者は記録がたまってからです。
- 外れた場合の損失: 指標の区分が粗いと指標の予想役が弱くなります。重みが0になるだけで、建てる回数が減る方向の誤りです。
- 1日後の版の予想役の取引の結果は、日の初めに限らず全部の行で作ります。日の初めだけでは件数が足りないためです。外れた場合は、重なる取引の分だけ件数が多く見えます。
- 価格が途切れて終わった取引は、結果にしません。決済していないためです。
- 前へ延ばして読む場合の足の種類は、合図の期間の足で選びます。追加の期間の足で、合図の期間の価格が変わらないようにするためです。

## 作業2: 3つの合算の方式

ファイルは `predict/orchestrate.py` と `tests/predict/test_orchestrate.py` です。

```python
METHODS = ("equal", "performance", "learned")
def performance_weights(panel: ExpertPanel, row: int, config: OrchestrationConfig) -> np.ndarray
def combine(panel: ExpertPanel, method: str, config: OrchestrationConfig) -> dict[str, np.ndarray]
def as_candidate(anchor: Candidate, signals: Mapping[str, np.ndarray], name: str) -> Candidate
# 表はholdout_ms(版の境目の最小値)を持ち、combineの結果にも入れる
```

- `combine` は `signals.npz` と同じ項目（`ts_ms`、`direction`、`ev`、`cost`、`stop_width`、`atr`、`hour`、`vote`）と、`weights`（行×予想役）を返します。
  - 向きは、合算した期待値の大きさが費用を超える行の符号です。`vote` は向きと同じ値にします。
- `equal` は、値がある予想役の期待値の平均です。
- `performance` は設計の手順のとおりです。
  - 予想役ごとに、確定した結果のRを、確定の時刻からの経過で `0.5 ** (経過日数 / half_life_days)` の重みにします。重み付きの平均 ÷ 重み付きの標準偏差を成績にします。
  - 場面の成績と全場面の成績を、`n ÷ (n + shrink_rows)` で混ぜます。`n` は場面の確定した件数です。
  - 全場面の件数が `min_expert_rows` 未満の予想役と、成績が0以下の予想役は重み0です。残りは成績に比例させ、合計を1にします。
  - 全部が0なら、その行は建てません（向き0、期待値0）。
- `learned` は、`Ridge(alpha=ridge_alpha)` で「予想役の期待値÷費用、場面の8つの印」から「正解の変化÷費用」を学習します。
  - 7日ごとに確定した行で作り直し、確定した行が `learned_min_rows` 未満の間は建てません。予測×費用を期待値にします。
- `as_candidate` の版の名前は `orch:<方式>:<取引先>:<銘柄>_<時間幅>m_step<間隔>m` です。最終確認の境目は、元の版と表の版の最小値にします。
- 成績は、有効な件数が `min_effective_rows`（10）未満なら作らず、標準偏差は `std_floor_r`（0.25）以上にします。
- `learned` で値がある予想役に正の係数がない行は、建てません。

テストは次のとおりです。

- [x] `test_weights_use_settled_only`: 判断の時刻より後に確定する取引のRを変えても、その行の重みが同じになる。
- [x] `test_weights_update_after_settle`: 2つの行の間に確定した結果が、後の行の重みだけを変える。
- [x] `test_weights_half_life`: 20日前に確定した結果の重みが、今日の結果の半分になる。
- [x] `test_weights_shrink_to_all`: 場面の件数が100の時、場面と全場面の成績が半分ずつになる。
- [x] `test_no_positive_expert_no_trade`: 成績のある予想役がない行の向きが0になる。
- [x] `test_equal_mean`: 均等の期待値が、値がある予想役の平均になる。
- [x] `test_learned_refit_past_only`: 作り直しの時点より後の正解を変えても、それまでの予測が同じになる。
- [x] `test_combined_signals_shape`: 返す項目と型が `registry._check_signals` を通る。

### 判断（作業2）

- 合算の結果を版の合図と同じ形にします。指値、決済の方式、時間帯の絞り込み、口座の模擬を作り直さずに使えるためです。
- 学習で重み付けする模型は、正則化の強い線形の模型にします。予想役が10前後で、偶然に合わせる危険を小さくするためです。外れた場合は組み合わせの効果を見逃しますが、比較で `performance` が残ります。
- 場面の軸の値（20日、25、100件）は設計の初期値のままにします。軸の変更は試行の数を増やすためです。
- 判断の行に値がない予想役は重み0にし、残りで合計を1にします。期待値が0へ薄まらないようにするためです。
- 場面の成績にばらつきがない場合は全場面の成績だけにし、全場面でもない場合は重み0にします。分散が1e-12以下の成績は作れないためです。外れた場合は、建てる回数が減ります。
- `learned` の値がない予想役の入力は0にします。優位がない値と同じ扱いにするためです。
- `learned` の重みは、正の係数から作り、合計を1にします。作業3の二段目が重みを使うためです。外れた場合は、二段目の特徴の2列の意味が弱くなります。
- `as_candidate` の `name` は方式の名前です。境目は渡した版の値と表の境目の早い方です。渡し方の誤りで、他の版の最終確認の期間を読まないためです。
- 版の名前に取引先と予測の間隔を入れます。同じ銘柄と時間幅が2つの取引先にあるためです。
- 成績に有効な件数と標準偏差の下限を足します。ほぼ同じ値の2件や、長い空きの後の1件の成績が非常に大きくなり、重みをほぼ全部取るためです。件数30と、場面の混ぜ方は変えません。外れた場合は、予想役が重みを得るまでが長くなります。
- `learned` の正の係数がない行を建てないのは、`performance` と同じ扱いにするためです。外れた場合は、建てる回数が減ります。

## 作業3: 二段目の判定

ファイルは `predict/meta.py`（新規）と `tests/predict/test_meta.py` です。

```python
META_COLUMNS = ("rank", "top_weight", "agreement", "atr_rate", "adx", "hour_sin", "hour_cos")
def meta_features(combined: Mapping[str, np.ndarray], panel: ExpertPanel, features: Features) -> np.ndarray
def meta_probability(x: np.ndarray, outcome: np.ndarray, settle_ms: np.ndarray, ts_ms: np.ndarray,
                     config: OrchestrationConfig) -> np.ndarray
def gate(combined: Mapping[str, np.ndarray], probability: np.ndarray, threshold: float) -> dict[str, np.ndarray]
def meta_outcomes(candidate: Candidate, series: Series, config: PredictConfig)
    -> tuple[np.ndarray, np.ndarray]   # 行ごとの結果(1、0、nan)と確定の時刻
```

- 対象は、合算の向きが0でない行だけです。結果は、合算の合図で建てた取引のRが正なら1です。確定の時刻は作業1と同じです。
- `meta_probability` の模型は、`models.py` と同じく `StandardScaler` の後に `LogisticRegression(max_iter=1000, random_state=0)` を置きます。
  - 7日ごとに確定した行で作り直します。確定した行が `meta_min_rows` 未満か、片方の結果しかない間はnanです。
- `gate` は、確率がnanか閾値以上の行を残し、他の行の向きと `vote` を0にします。期待値は残します。
  - 予想し直して決済する方式が期待値を使うためです。0にすると、含み益の建玉を早く閉じます。
  - 暗号資産の現物の売りは、`meta_features` が表の `market_class` を見て入力を値なしにし、絞りません。
  - nanを残すのは、二段目がない場合と同じ動きにするためです。閾値は選ぶ期間で `meta_thresholds` と「なし」から選びます。
- `agreement` は、重みが正の予想役のうち、合算と同じ向きの重みの合計です。`top_weight` は最大の重みです。

テストは次のとおりです。

- [x] `test_meta_settled_only`: 判断の時刻より後に確定する結果を変えても、確率が同じになる。
- [x] `test_meta_needs_rows`: 確定した行が300未満の間は確率がnanになり、行が残る。
- [x] `test_gate_threshold`: 閾値未満の行だけ向きと `vote` が0になり、期待値は変わらない。
- [x] `test_gate_keeps_repredict_exits`: 残した取引の予想し直しの決済が変わらない。
- [x] `test_spot_sells_are_never_gated`: 暗号資産の現物の売りは見込みがなく、絞られない。
- [x] `test_meta_single_class`: 結果が1種類だけの時は、例外を出さずnanを返す。

### 判断（作業3）

- 二段目は、合算の合図を減らすだけにし、向きを変えません。設計の「採るかを判定」に合わせ、失敗した時の損を建てる回数の減少に限るためです。
- 模型は1つ（ロジスティック回帰）にします。閾値の3つと「なし」で試行が4倍になるため、手法を増やすと偶然の危険が大きくなるためです。
- 合図の結果を作る `meta_outcomes` を足します。予想役の取引の結果と同じ関数（`orchestrate.trade_results`）で、成行、利益確定なしで模擬します。数え方をそろえるためです。外れた場合は、指値や利益確定の条件で建てる時と、勝ち負けが少し違います。
- `agreement` の予想役の向きは、作業1と同じく、期待値の大きさが費用を超える場合の符号です。外れた場合（符号だけを数える意味だった場合）は、値が小さく出ます。
- 向きが0の行と、特徴の行がない行は、見込みを値なしにします。入力に値なしがある行は学習にも使いません。外れた場合は、学習の件数が少し減ります。
- `gate` は `vote` も向きと同じ値にします。合算の合図の決まりを保つためです。
- 暗号資産の現物の売りの行は絞りません。結果がなく、買いの結果だけで学んだ模型の見込みは使えないためです。売りの合図は向きの対立の判定に使います。外れた場合は、対立で建てない時刻が、二段目がない場合と同じだけ残ります。
- 合図を絞った結果、同じ銘柄の反対の向きの合図を建てる場合は、受け入れます。口座全体で判定するためです。

## 作業4: 倍率の段階

ファイルは `predict/portfolio.py`、`predict/config.py`、`config/predict.toml` と、`tests/predict/test_portfolio.py` です。

```python
TIERS = {"fx": (1, 2, 4, 8), "crypto_margin": (1, 2), "crypto_spot": (1,)}
TIER_MIN_ROWS = {1: 50, 2: 100, 4: 200, 8: 300}
def leverage_tiers(rank: np.ndarray, r: np.ndarray, market_class: str,
                   config: OrchestrationConfig, *, shrink_trades: int,
                   paper_confirmed: bool = False) -> dict[str, Any]
def tier_of(rank: np.ndarray, table: Mapping[str, Any]) -> np.ndarray   # 行ごとの倍率。0は建てない
def select_tiers(item: Chosen, series: Series, start_ms: int, split_ms: int,
                 config: PredictConfig, *, cache: dict | None = None) -> dict[str, Any]
class Chosen:   # 足す項目: tiers: dict | None = None
class _Account:   # 足す項目: tiered: bool = False
class _Table:     # 足す項目: tier: np.ndarray(既定は全部1)
```

- `leverage_tiers` は、選ぶ期間の確定した取引の「期待値÷費用」を `tier_edges` の区分に分け、設計の表で区分ごとの倍率を決めます。
  - 縮めた平均は `平均 × n ÷ (n + kelly_shrink_trades)` です。90%の区間の下限は `平均 − tier_z × 標準偏差 ÷ √n` です。
  - 4倍は、下の区分より平均が悪くない場合だけです。8倍は `paper_confirmed` が真の場合だけです。この計画では常に偽です。
  - 区分の倍率は、区分の銘柄の区分の `TIERS` の最大以下にします。
- `simulate_account` に `tiered: bool = False` を足します。真の時、`_run_account` の `lever = leverage[number]` を行の倍率に置き換えます。
  - 倍率は `min(行の倍率, max_tier_backtest)` 以下の最大の段階です。0の行は建てず、理由 `tier` を数えます。
  - 1回の損失（`risk`）、同時の損失、日の損失の上限は今の計算のままで、倍率を掛けません。
- 判定の口座（100,000円）に倍率を使う版を「段階の口座」として足します。研究の口座は変えません。
- `research_leverage` の `fx = 3` は段階にない値です。`2` に直します（下の判断）。

テストは次のとおりです。

- [x] `test_tiers_table`: 件数と平均の作った例で、建てない、1倍、2倍、4倍が設計の表のとおりになる。
- [x] `test_tier_never_8_without_paper`: 条件を満たしても `paper_confirmed` が偽なら4倍までになる。
- [x] `test_tier_market_caps`: 暗号資産の証拠金は2倍まで、現物は1倍になる。
- [x] `test_tiered_risk_cap_unchanged`: 倍率を上げても、1回の損失の見込みが基準予算の2%を超えない。
- [x] `test_untiered_unchanged`: `tiered = False` の結果が変更前と同じになる。
- [x] `test_tiers_from_select_only`: 確かめる期間の取引を変えても、段階の表が同じになる。

### 判断（作業4）

- 8倍は使いません。設計の条件の「仮想の口座で60日の確認」がまだないためです。条件を満たすと、表示だけします。
- 研究の口座のFXの3倍は、2倍へ下げます。3倍は段階にない値です。利用者の指定（段階は1、2、4、8倍だけ）と合わせ、迷う場合は安全な方を選ぶためです。外れた場合は、研究の口座の金額が小さく出るだけで、選択と判定は変わりません。
- 採用には、1倍の判定の口座と段階の口座の両方が全体の基準を満たすことを求めます。倍率は的中率を上げず、損も増やすためです。
- `leverage_tiers` に `shrink_trades` を足します。件数で縮める値は組み合わせの設定にあり、`OrchestrationConfig` にないためです。外れた場合は、呼び出し方が変わるだけです。
- 版から段階の表を作る `select_tiers` を足し、表は `Chosen.tiers` で渡します。選ぶ期間の確定した取引だけを使うことを、呼び出し側の記憶に任せないためです。
- 段階の取引は、版が建玉を1つずつ持つ場合の取引だけにします。時間の重なる取引を全部数えると、件数が多く出て段階が上がるためです。外れた場合は、段階が低く出て、建てない合図が増えます。
- 段階の取引では、条件の除く時間帯を除きません。除く時間帯は同じ選ぶ期間の悪い時間なので、除くと成績が高く出るためです。外れた場合は、段階が低く出ます。
- 平均の下限の標準偏差は、件数-1で割ります。下限が小さくなる側です。
- 4倍は、すぐ下の区分の件数が50以上で、件数が50以上の下の区分の全部より平均が小さくない場合だけにします。下の区分がないか少ない場合は、条件を確かめられないためです。外れた場合は、2倍で止まる区分が増えます。
- 損失の見込みの上限が先に効く取引は、段階を下げず、取引額を上限にします。取引額は上限以下なので、1回の損失は2%を超えません。外れた場合（段階を1つ下げる意味だった場合）は、取引額が上限と下の段階の差だけ大きく出ます。
- 段階の口座は、研究の指定と一緒に使えません。段階の表のない版を含む場合は失敗にします。1倍に置き換えると、段階の成績と違う値が出るためです。

## 作業5: 基準との比較、偶然の確率、記録と画面

ファイルは `predict/overfit.py`（新規）、`predict/compare.py`、`predict/report.py`、`cli.py` です。
テストは `tests/predict/test_overfit.py` と `tests/predict/test_compare.py` です。

```python
BASELINES = ("none", "rule_ma_cross", "rule_rsi", "rule_donchian", "single_model")  # 均等は合算のequal・二段目なし
def pbo(daily: np.ndarray, blocks: int) -> dict[str, Any]   # 行が日、列が条件。CSCV
def compare_orchestration(store: Store, root: Path, config: PredictConfig,
                          versions: Sequence[str]) -> dict[str, Any]
def run_compare_orchestration(store: Store, root: Path, config: PredictConfig,
                              versions: Sequence[str], now_ms: int) -> dict[str, Any]
```

- 版を `(取引先, 銘柄, 時間幅)` の組に分け、組ごとに表を作ります。1つの条件は、全部の組へ同じ方式を使い、1つの口座で模擬します。
- 条件は次の全部です。どれも選ぶ期間で `choose_options` を通し、`simulate_account` で模擬します。
  - 基準: 何もしない、単独の規則3つ（`_voter` と同じく期待値0で向きだけ）、手法1つの版（選ぶ期間で最良の版。版の数だけ試行に数えます）。
  - 均等の基準は、合算の `equal` の二段目なしです。
  - 合算: `equal`、`performance`、`learned` × 二段目（なし、0.5、0.55、0.6）の12。最良の1つに段階の口座を足します。
- 選ぶのは今の `objective` です。最良の条件だけを、確かめる期間で1回模擬し、`confirm_criteria` を判定します。
  - 採用は、全体の基準を満たし、確かめる期間の1日の平均が全部の基準以上の場合だけです。基準も確かめる期間で1回ずつ模擬します。
- `pbo` は、選ぶ期間の開いた日 × 全部の条件の日ごとの損益を `blocks` 個に分け、半分ずつの全部の組（16なら12,870）を数えます。
  - 前半で最良の条件の、後半の順位の割合を `ω` とし、`ln(ω ÷ (1 − ω)) ≤ 0` の割合を確率にします。
  - 日が `pbo_min_days` 未満か、条件が2未満なら「判定できません」です。
- 試行は `kind = "compare_orchestration"` で1件記録します。条件の数、`choose_options` の条件の数の合計、偶然の確率、所要時間を入れます。
- 時間が `time_limit_minutes` を超えたら止め、試行を失敗にします。
- レポートに「合算の比較」の節を足します。条件ごとの成績、基準との差、勝った日と負けた日の平均の比、倍率ありと1倍、偶然の確率を出します。
  - 確率が0.5以上なら「偶然の疑いが高い」と表示します。
- コマンドは `compare-orchestration --versions` です。設定ファイルは書き換えません。

テストは次のとおりです。

- [ ] `test_pbo_known_cases`: 全部の条件が同じ損益の列なら判定が決まった値になり、1つだけ常に良い列なら確率が0になる。
- [ ] `test_pbo_too_short`: 日が64未満なら判定できない印になる。
- [ ] `test_orchestration_ignores_holdout`: 最終確認の境目以後の価格と合図を変えても結果が同じで、最終確認の記録が増えない。
- [ ] `test_confirm_used_once`: 確かめる期間の模擬が、選んだ条件と基準の1回ずつだけになる。
- [ ] `test_all_variants_counted`: 試行の条件の数が、基準4、手法1つの版の数、合算12、段階1と `choose_options` の数の合計になる。
- [ ] `test_baselines_required`: 確かめる期間で基準のどれかより1日の平均が低い場合は、採用されない。
- [ ] `test_high_pbo_blocks_adoption`: 偶然の確率が `pbo_max` 以上か判定できない場合は、他の基準を満たしても採用されない。

### 判断（作業5）

- 偶然の確率が `pbo_max`（0.5）以上か判定できない組み合わせは、採用しません。安全な側の条件で、他の基準は変えません。設計も同じ作業で直します。外れた場合は、採用を1回見送ります。
- 比較の単位を口座全体にします。勝ちの日80%は、全部の取引の1日の合計で決まるためです。
- 採用は、確かめる期間の1日の平均が基準の全部より大きい場合だけにし、同じ値は不採用にします。均等の二段目なしを選んだ場合は採用しません。安全な側です。外れた場合は、採用を1回見送ります。
- 段階の口座の平均も、全部の基準より大きいことを求めます。安全な側です。外れた場合は、倍率で平均が下がる組み合わせの採用を見送ります。
- 確かめる期間の日数の下限（`confirm_min_days`）を、両方の口座に求めます。全体の判定の基準を下げないためです。
- 偶然の確率は、1日の平均の順と目的の順の大きい方にします。選び方は目的の順で、`pbo` の引数の形だけでは決まらないためです。外れた場合は、確率が大きめに出て採用を見送ります。
- `pbo` に `min_days` と `goal` の指定を足し、順位の割合は順位÷（条件の数+1）、前半の一番が複数の場合は、後半の低い順位を使います。
- 単独の規則の向きは、版の比較の多数決の1つの指標の票と同じにします。新しい閾値を足さないためです。
- 手法1つの版は、組ごとに版を1つだけ使う口座の目的の順で選びます。手法の名前をそろえる意味だった場合は、基準の成績は強めに出ます。
- 版の仮定のスプレッドの表は使わず、境目より前の気配がそろわない銘柄は外します。
- 組の中で間隔が違う版は、設定の間隔の版を残します。
- 単独の規則は、指標の対応を使わない向きだけの規則にします。既存のソフトの見本の戦略に近いためです。
- 偶然の確率は、全部の条件と合算の12件だけの2通りで求め、大きい方で判定します（レビューの指摘）。弱い条件で確率が薄まり、判定がほぼ働かないためです。外れた場合は、確率が大きめに出て採用を見送ります。
- 時間の上限は90分から240分にします（レビューの指摘）。見積もりが1時間から3時間のためです。外れた場合は、長く待ってから失敗します。
- 条件を決める時は、日の平均の区間の再抽出を省きます。同じ時刻の合図が1件なら、取引先の順の並べ替えも省きます。結果は同じです。
- 確かめる期間の使用は、試行の `confirm_started` に残し、レポートで前の使用を示します。使用の回数の制限はしません。
- 学習の仮定のスプレッドの表が最終確認の期間の気配を含み得る版は、合算の比較から外します。境目より前の気配だけの表でも、確かめる期間の気配は含み得ます。これは設計に書き、外しません。

## 実データでの手順

- [x] FXの5銘柄の60分、240分、当日の終わり、1日後の版（`logistic,boosting`）があることを確かめます。足りない版の学習は共通キュー（`gpu-training`）で行います。
- [x] `compare-orchestration --versions ...` を共通キュー（`gpu-training`）で1回実行します。最終確認は実行しません。
  - 上限は、最大メモリ6GB、所要時間240分です。メモリはキューのログと `Get-Process` の `PeakWorkingSet64` で記録します。
  - 超えた場合は止め、組の数を減らす前に記録します。無断で再投入しません。

## 判断

- 合算の結果を版の合図の形にし、今の約定、決済、口座の模擬、選び方を使います。新しい模擬を作ると、過去の比較と数え方がずれるためです。
- 自信は模型の数値でなく、確定した成績で測ります。重み、二段目、倍率の全部に同じ考えを使います。
- 指標は単独で採用せず、合算の材料と比べる基準にだけ使います。利用者の指定です。

## 制約と未決事項

- 利益は保証できません。条件を増やすほど、偶然の良い結果を選ぶ危険が増えます。そのため条件の数を上の17、版の数、`choose_options` の分に限ります。
- 偶然の確率の上限は、利用者の指示があれば `pbo_max` で変えます。
- 8倍の確認（仮想の口座で60日）は、仮想取引の計画で扱います。それまで8倍は使いません。
- 仮想取引（`paper/`）への合算の組み込みは、この計画の対象外です。比較で採用された後に別の計画にします。
- 指標の予想役の1時間ごとの行は重なり、標本の数ほど独立ではありません。偶然の危険は試行の数と確率で示します。
