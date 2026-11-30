# 時間幅ごとの建玉と1日後の予想の実装計画

> **実装担当向け:** `superpowers:subagent-driven-development` で、作業を順に実装します。各作業はテストを先に書きます。

## 要約

- 目的: 日の初めに建てて24時間後に決済する予想を足し、早めの換金と建玉の数え方を過去データで比べます。
- 状態: 実施中（作業1から4を実装済み。実データの学習と比較は実施）
- 最終確認日: 2026-11-29
- 設計: [時間幅ごとの建玉と1日後の予想](../features/holding-horizons.md)

**構成:** `sessions.py` が1日後の時刻の決まりを持ちます。`execution.py` が決済の方式を1足ずつ判定します。
`backtest.py` と `portfolio.py` が日をまたぐ損益と持ち越しの費用を数えます。`compare.py` が方式を比べます。

## 全体の条件

- 時刻はUTCのエポックミリ秒です。予測の時刻 `t` は、使う最後の足の開始の1分後です。約定は `t + 1分` の足です。
- 取引日の区切り（日本時間7時）、建てない時間帯（3時から7時の前）、全決済（3時30分）は変えません。
- 既存の時間幅1440は「当日の終わり（3時30分）まで」のままです。学習済みの1440の版は、そのまま読めます。
- 判断は、その時点までに終わった足と、その時点までに出た合図だけで行います。後の足は正解だけが使います。
- 実験の対象はFXの5銘柄です。暗号資産の時刻の決まりは作りますが、学習は欠けの決まりの設計の後にします。
- 最終確認の期間の価格と試行を、比べる作業に使いません。注文は送らず、テストで `data/` とネットワークを使いません。
- コメントは日本語のJSON風コメントを宣言の直前に書きます（`../templates/comment-rules/COMMENT_RULES.md`）。
- 確認は `.venv/Scripts/python.exe` で次の3つを実行し、どれも終了コード0にします。
  - `-m ruff format --check .`、`-m ruff check .`、`-m pytest --basetemp=.pytest-tmp/fx_pytest_hh -p no:cacheprovider`

## 重点的に見る失敗

1. 利益を追いかける決済が、同じ足の高値と安値の順を仮定すること（作業2）。
2. 予想し直す決済が、まだ出ていない合図か、学習に使った期間の予測を読むこと（作業2）。
3. 1日後の正解が週末をまたぐか、学習の正解が空ける期間を越えること（作業1）。
4. 1日後の建玉が、3時30分の全決済で閉じること（作業1と4）。
5. 日をまたぐ取引の損益が、決済した日だけに入ること（作業2）。

## 作業1: 1日後の時間幅の表し方、正解、学習

ファイルは `sessions.py`、`labels.py`、`config.py`、`evaluate.py`、`registry.py`、`report.py` を直します。
`backtest.py` の時刻の部分、`config/predict.toml`、`scripts/train-all.ps1` と、対応するテストも直します。

```python
DAY_HORIZON = 11440           # 1日後。10000 + 持つ分で「日の初めに建てる」を表す
DAY_HOLD_MIN = 1440           # 1日後の建玉を持つ最長の分
DAY_START_JST_MIN = {"fx": 540, "crypto": 420}   # 日の初め(日本時間の0時からの分)
DAY_MIN_REMAINING_MIN = 120   # 決済までの残りがこれ未満の時刻は予想しない
def is_day_horizon(horizon_min: int) -> bool
def hold_minutes(horizon_min: int) -> int        # 11440は1440、他はそのまま
def market_kind(market_class: str) -> str        # "fx" か "crypto"
def day_start(ts_ms: np.ndarray, market: str) -> np.ndarray      # 予測の時刻が日の初めならTrue
def day_exit_ms(ts_ms: np.ndarray, market: str) -> np.ndarray    # 1日後の決済の時刻
def forced_exit_ms(entry_ms: int, horizon_min: int, market: str) -> int  # 時間で閉じる最初の時刻
def stop_scale(horizon_min: int) -> float        # 損切りの幅に掛ける倍率
def prediction_window(ts_ms, horizon_min, *, market: str | None = None) -> np.ndarray
def label_end_ms(ts_ms, horizon_min, *, market: str | None = None) -> np.ndarray
def make_labels(series, index, horizon_min, *, market: str | None = None) -> Labels
```

- 設定の `horizons` は、1から1200、1440、11440を受け付けます。`step_minutes` は `"11440" = 60` です。
- 行は日本時間の正時に置き、FXの9時と暗号資産の7時の行を必ず作ります。
- `prediction_window` と `label_end_ms` は、11440で `market` がなければ `ValueError` にします。
- `day_exit_ms(t)` は `t + 24時間` です。FXで、その日本時間が土曜か日曜なら、週末の前の最後の全決済より後にしません。
  - 最後の全決済は `next_close_all(t)` で、それが金曜の場合は次の土曜の3時30分です。
  - 金曜9時の予想は土曜3時30分に決済します（設計の「閉じる前の最後の全決済」）。暗号資産は曜日で変えません。
- 11440の窓は、`no_entry(t)` でなく `day_exit_ms(t) − t ≥ 120分` の時刻です。日の初め以外の行も作ります。
  - 学習は窓の全部の行を使います。日の初めだけに建てるかは作業3で選びます。
- 正解の終わりは `day_exit_ms(t)` です。正解の足と、欠けが1分でもあれば無効にする決まりは今と同じです。
- 空ける分は `hold_minutes(h) + delay_min + 1`、11440では1442分です。正解は時刻で最長1440分です。
  - 週末をはさんでも学習の正解は次の区間に届きません。11440のままだと約8日を空け、検証の行が減ります。
- 損切りの幅は `stop_widths(series, stop_basis_min(h), 倍率) × stop_scale(h)` です。
  - 11440は240分の足のATRに `sqrt(1440 / 240)` を掛けます。他の時間幅の倍率は1で、値は変わりません。
- `forced_exit_ms` は、11440で `day_exit_ms(entry − 1分)`、他は `min(next_close_all(entry), entry + h分)` です。
  - `backtest._trade` は、11440では全決済の時刻を使わず、決済の理由を `horizon` にします。
- `signals.npz` の項目は変えません。版の情報の `horizon_min` に11440を入れます。
- レポートの `horizon_text(11440)` は「1日後」です。`train-all.ps1` は `-Horizon 11440` を受け付けます。
- FXの9時から翌9時の欠けを、学習の前に1回測ります。欠けなしが95%未満なら止め、設計を見直します。
  - 測定済みです（2026-11-28）。直近90日を除く1年、月曜から木曜の9時の206回で、欠けなしはFXの5銘柄とも98.5%でした。基準を満たします。

テストは次のとおりです。

- [x] `test_eod_1440_unchanged`: 1440の窓、正解、損切りの幅、取引が変更前と同じ値になる。
- [x] `test_old_1440_version_loads`: 変更前に保存した1440の版を読み、予測できる。
- [x] `test_day_exit_regular`: 月曜から木曜の9時の予想は翌日9時で決済し、暗号資産は曜日と関係なく24時間後で決済する。
- [x] `test_day_exit_friday`: 金曜の9時と23時の予想は、土曜3時30分に決済する。
- [x] `test_day_window`: 3時から7時の前と、決済までの残りが120分未満の時刻は窓の外になる。
- [x] `test_day_label_requires_market`: 11440で市場の種類がなければ `ValueError` になる。
- [x] `test_day_embargo_weekend`: 金曜をまたぐ境目で、学習の正解の終わりが補正の最初の時刻以前になる。
- [x] `test_day_trade_ignores_close_all`: 11440の取引は3時30分で閉じず、理由が `horizon` になる。
- [x] `test_day_stop_scale`: 11440の損切りの幅が、240分のATR×倍率×√6になる。
- [x] `test_config_day_horizon`: 11440は受け付け、1441と11441は誤りになる。
- [x] `test_day_start_rows`: 1時間ごとの行に、FXの9時と暗号資産の7時の行がある。

### 判断（作業1）

- 1日後は11440で表します。1440の意味を変えずに、表、版の名前、境目の鍵を整数のまま使えるためです。
- 10000を足す形にします。後で「日の初めに建てる4時間」を足す時も同じ決まりで表せるためです。
- 学習は全部の窓の行を使います。日の初めだけでは1銘柄3年で約780行しかなく、学習に足りないためです。
- 損切りは時間の平方根で広げます。1440分の足はUTCの0時で区切られ、全部の分がそろわないためです。
- 欠けの決まりは変えません。FXの日をまたぐ欠けのない窓が98.5%あり、例外が要らないためです。
- 金曜の3時30分より前の予測は、金曜3時30分に決済しません。市場は土曜の朝まで開いていて、3時30分の全決済では閉じない設計のためです。

## 作業2: 決済の方式、日ごとの損益、持ち越しの費用

ファイルは `execution.py`、`backtest.py`、`metrics.py`、`config.py`、`config/predict.toml` と、対応するテストを直します。

```python
class Plan:   # 既定値つきの項目を足す: trail_start_atr=0.0、trail_gap_atr=0.0、repredict=False
class ExitState:   # best_quote: 前の足までの決済する側の最も有利な気配、trail_level: 追いかける水準
class Carry:       # pay_rate: (銘柄, 向き)ごとの1日の費用の割合、triple_weekday、verified
def step_exit(state: ExitState, series: Series, bar: int, direction: int,
              entry_price: float, atr: float, plan: Plan,
              costs: Costs) -> tuple[ExitState, float | None]
def repredict_exit(pnl_quote: float, edge: float, remaining_min: int, hold_min: int,
                   cost: float) -> bool   # hold_minは合図が表す分(τから正解の終わりまで)
def day_parts(trade: Trade, series: Series, carry_cost: Sequence[float]) -> tuple[tuple[int, float], ...]
def carry_days(entry_ms: int, exit_ms: int, triple_weekday: int | None) -> list[tuple[int, int]]
```

- `Trade` に `day_parts: tuple[tuple[int, float], ...] = ()` を最後に足します。空なら決済した日に全部を入れます。
- 方式は `hold`、`take_profit`、`trail`、`repredict` の4つです。`take_profit` は今の利益確定の指値のままです。
  - `hold` は損切りと時間だけです。`take_profit_atr = 0`、追いかけなし、`repredict = False` です。
- `trail` は、足 `b` で、足 `b − 1` までで求めた水準だけを使って判定します。
  - `best_quote` は足が終わった後に、決済する側の高値（買い）か安値（売り）の気配で更新します。
  - `best_quote` で決済した場合の、手数料と決済のすべりを引いた利益が `trail_start_atr × atr` を超えた後、水準を `best_quote − 向き × trail_gap_atr × atr` にします。
  - 水準は損切りと同じ扱いで、次の足の始値との不利な方で決済します。水準を上げた足では判定しません。
  - 候補は `trail_start_atr = [1.0, 2.0]`、`trail_gap_atr = [0.5, 1.0]` です（初期値）。
- `repredict` は、同じ版の合図の行 `τ`（建てた後で決済より前の予測の時刻）の `direction` と `ev` だけを使います。
  - 検証の区間の外の行は判定しません。`edge` は建玉の向きに直した期待値で、合図の向きが逆なら負です。
  - 利益は、`τ − 1分` に始まる足の終値の、決済する側の気配と費用から求めます。
  - 利益が正で `edge × min(残りの分 / (label_end_ms(τ) − τ), 1) ≤ cost(τ)` なら、`τ + 1分` の足の始値で決済します。理由は `repredict` です。
  - 1日後の利益は、`τ` までに越えた区切りの持ち越しの費用を引きます。
- 日ごとの損益は7時の区切りで分けます。区切りの値は、区切り以前に始まる最後の足の終値の中値です。
  - 建てた日は区切りの値 − 建値、決済した日は決済の価格 − 前の区切りの値です。
  - 手数料は建てた日と決済した日、持ち越しの費用は区切りの前の日に入れます。合計は損益と1e-12以内で一致させます。
  - `metrics.daily_totals` は、`day_parts` があれば日ごとに分けて足します。
- 持ち越しの費用は、建玉が7時の区切りを越えた回数だけ引きます。3日分の曜日は3回と数えます。
- 設定は `[portfolio.carry]` に置き、`verified = false` にします。初期値は次のとおりで、どれも未確認です。
  - FXの支払いの側は1日0.0003（建値に対する割合、全銘柄で同じ仮置き）、受け取りの側は0です。
  - 暗号資産の証拠金は両方の向きで1日0.0004、現物は0です。3日分の曜日は木曜7時の区切りです。
- `verified = false` の間は、レポートの成績の横に「持ち越しの費用は未確認」と表示します。

テストは次のとおりです。

- [x] `test_trail_uses_closed_bars`: 足 `b` 以後の高値と安値を変えても、`b` 以前の判定が同じになる。
- [x] `test_trail_no_same_bar_exit`: 水準を上げた足では、その水準で決済しない。
- [x] `test_trail_gap_price`: 始値が水準を越えて開いた足は、始値と水準の不利な方で決済する。
- [x] `test_repredict_future_signals_ignored`: `τ` より後の合図を変えても、`τ` までの判定が同じになる。
- [x] `test_repredict_needs_profit`: 利益がなければ、期待値が負でも決済しない。
- [x] `test_hold_matches_old`: `hold` と `take_profit` が、変更前の `execute` と同じ取引になる。
- [x] `test_day_parts_sum`: 日に分けた値の合計が取引の損益と一致し、区切りの値が7時以前の最後の中値になる。
- [x] `test_daily_totals_uses_parts`: 2日にまたがる取引が、両方の日の損益に入る。
- [x] `test_carry_counts_crossings`: 区切りを越えた回数だけ費用を引き、木曜は3回分になる。
- [x] `test_carry_receive_side_zero`: FXの受け取りの側は費用が0になる。

### 判断（作業2）

- 決済の判定は `step_exit` 1つにします。過去データと仮想取引で同じ判定にするためです。
- 区切りの値は中値にします。7時台のスプレッドは日中の20倍前後で、気配を使うと偽の損が出るためです。
- 予想し直す決済では、版の合図を、合図が表す時間に対する残りの時間の割合で縮めます。残りの時間の模型がないためです。当日の終わりと1日後の合図は、決まった時刻までの期待値です。
- 受け取りのスワップは数えません。設計の指定で、損益を良く見せないためです。
- 区切りの時刻まで持った建玉は、越えたと数えます。暗号資産の24時間の建玉を費用0にしないためです。
- 日ごとの損益の分割と持ち越しの費用は、1日後だけに使います。他の時間幅の結果を変えないためです。
- 3日分の曜日はFXだけに使います。暗号資産は毎日の費用のためです。
- 費用の表は、銘柄と向きの入れ子の表にします。試行と版にJSONで残すためです。表にないFXの銘柄は両方の向きを支払いにします。
- 休日の決済は、休日の前の最後の全決済にします。予測より後に全決済がなければ、予想しません。閉じた時間に決済しないためです。
- 指値で建てた足は、追いかける水準の計算に使いません。足の中の高値と安値の順が分からないためです。
- `carry_days` と `day_parts` は `backtest.py` に置きます。`backtest.py` と `execution.py` が互いに読み込まないためです。
- 学習の検証、最終確認、前と後の比較は、作業2で費用を引きます。組み合わせの模擬は作業3で扱います。

## 作業3: 建玉の数え方と、方式の比較

ファイルは `portfolio.py`、`compare.py`、`report.py`、`cli.py`、`config.py` と、対応するテストを直します。

```python
class Options:   # 足す項目: exit_rule="hold"、trail_start_atr=0.0、trail_gap_atr=0.0、day_entry="start"
POSITION_MODES = ("symbol", "horizon")
def simulate_account(..., position_mode: str = "symbol") -> AccountResult
def compare_exits(store: Store, root: Path, config: PredictConfig, versions: Sequence[str]) -> dict[str, Any]
def compare_positions(store: Store, root: Path, config: PredictConfig, versions: Sequence[str]) -> dict[str, Any]
```

- `symbol` は今の方式です。`horizon` は、銘柄と時間幅の組ごとに1つまで持ち、反対の向きも持ちます。
  - `busy` と向きの衝突の判定の鍵を、`horizon` では `(銘柄, 時間幅)` にします。
  - 上限の `symbol` は、同じ銘柄の証拠金の合計を引いた残りにします。`risk` は、版の取引額の割合と、1回の上限（`trade_risk_share`）から同じ銘柄の損失の見込みを引いた残りの、小さい方にします。上限の値は変えません。
- 日の損失の上限は、確定した損益、区切りで分けた損益、持っている建玉の評価損益の合計で判定します。
  - 評価損益は、判定の時刻以前に始まる最後の足の終値の中値で求めます。
- `day_entry = "start"` は、予測の時刻が `day_start` の行だけで建てます。`any` は窓の全部の行で建てます。
- 方式は `choose_options` の選ぶ期間で版ごとに選び、確かめる期間で1回だけ判定します。今の期間の分け方を使います。
- `compare_exits` は、版ごとに4つの方式を同じ選ぶ期間で並べ、試した方式と幅の組の数を記録します。
  - 成績は日の平均損益、勝ちの日の割合、損益の合計、最悪の日、取引の数です。選ぶのは今の `objective` です。
- `compare_positions` は、同じ版と選んだ方式で、2つの数え方を同じ期間で模擬します。
  - 反対の向きの割合は、建てた時点で、同じ銘柄の反対の向きの建玉があった割合です。
  - `objective` で上回る方を採用し、`config/predict.toml` の `position_mode` に残します。
- コマンド `compare-exits --versions` と `compare-positions --versions` は、試行を1件ずつ記録します。
- レポートに「早めの換金の比較」と「建玉の数え方の比較」の節を足します。

テストは次のとおりです。

- [x] `test_symbol_mode_unchanged`: `symbol` の結果が、変更前と同じになる。
- [x] `test_horizon_mode_two_positions`: 同じ銘柄で15分と1日後の建玉を同時に持つ。
- [x] `test_horizon_mode_limits_sum`: 同じ銘柄の証拠金と損失の見込みの合計が上限を超えない。
- [x] `test_day_loss_includes_unrealized`: 持ち越した建玉の評価損で、新しく建てるのが止まる。
- [x] `test_unrealized_uses_past_bar`: 判定の時刻より後の足を変えても、評価損益が同じになる。
- [x] `test_day_entry_start_only`: `start` では、FXの9時以外の合図で建てない。
- [x] `test_compare_exits_ignores_holdout`: 境目以後の価格を変えても結果が同じで、最終確認の記録が増えない。
- [x] `test_compare_positions_opposite_share`: 反対の向きの割合が、作った例の値になる。

### 判断（作業3）

- 方式は版ごとに選びます。時間幅で良い方式が違うと設計が見込んでいるためです。
- 建玉の数え方は口座全体で1つ選びます。上限が銘柄の合計に掛かり、版ごとに分けられないためです。
- 組み合わせの版の条件を決める処理で、決済の方式と1日後の建てる時刻も比べます。基準は今の1日の平均損益で、同じなら今の条件にします。`compare-exits` は目的の順で選ぶ見比べ用です。
- `horizon` の損失の見込みの上限は、版の取引額の割合と「1回の上限−同じ銘柄の分」の小さい方です。銘柄の合計を1回の上限までにしたまま、割合の小さい版を締め出さないためです（レビューの指摘）。
- 使える予算から引くのは確定した損だけです。含み益で予算を大きくしない設計のためです。
- 日の損失の評価損益は1日後の建玉だけを数えます。今の結果を変えないためです。
- 評価の値は、判定の時刻までに終わった最後の足の終値です。判定の時刻に始まる足の終値は後の値のためです。
- 比較の結果の版の一覧は `compared` に入れます。試行の `versions` は指定した版の名前です。
- 比較のコマンドは設定ファイルを書き換えず、`position_mode` に残す値を表示します。

## 作業4: 仮想取引の変更

ファイルは `paper/account.py`、`paper/runner.py`、`paper/signals.py` と、そのテストを直します。
今、別の担当が `paper/` と `docs/features/virtual-trading.md` を直しています。その変更が入った後に始めます。

- `_Order.close_all_ms` は `forced_exit_ms` を使います。11440の建玉は `_close_all` の対象から外します。
- 11440は `day_entry` に従い、`start` ならFXは9時、暗号資産は7時の予測だけで注文を作ります。
- 決済の方式は `step_exit` と `repredict_exit` を1分ごとに呼びます。`ExitState` を記録し、再起動で戻します。
- 建玉の数え方は設定の `position_mode` に従います。損失の上限は評価損益も含めて判定します。
- 日の締めでは、建玉ごとに区切りの値で評価損益の行（`kind = "mark"`）を追記します。
- 区切りを越えるたびに持ち越しの費用の行（`kind = "carry"`）を追記し、日のレポートで確定、評価、費用を分けます。
- 設計 `virtual-trading.md` を同じ作業で更新します。

テストは次のとおりです。

- [x] `test_paper_day_order_survives_close_all`: 11440の建玉が3時30分の後も残り、翌日9時に決済する。
- [x] `test_paper_day_order_friday`: 金曜の建玉が、土曜3時30分に決済する。
- [x] `test_paper_exit_matches_backtest`: 同じ足で、仮想取引と過去データの決済の時刻と価格が同じになる。
- [x] `test_paper_restart_keeps_exit_state`: 再起動の前後で、追いかける水準が同じになる。
- [x] `test_paper_mark_and_carry_rows`: 日の締めで評価と費用の行が1件ずつ追記される。

### 判断（作業4）

- 判定の口座と研究の口座の建玉の数え方は、組み合わせの試行の記録に従います。選んだ時と同じ数え方で動かすためです。銘柄ごとの台帳は今の設定です。
- 対応していない条件の組み合わせは、判定の口座と研究の口座だけを止め、日の記録に理由を残します。持ち切りに置き換えると、選んだ条件と違う成績になるためです。
- 日の締めの評価の値は、区切りの前に終わった最後の足の終値です。締めの時点で分かる値を使うためです。過去データの模擬は区切りに始まる足を使うため、日への分け方が1分違います。
- 決済した取引の損益は、過去データの模擬と同じく、持ち越しの費用の全部を引いて決済の時の円の値にします。
- 決済の時刻から4日が過ぎても足がない建玉は、最後の足で決済します。終わらない建玉を残さないためです。
- 予想し直して決済する建玉がある版は、版の一覧になくても予測します。1日後の建玉は版の一覧が変わる取引日をまたぐためです。

## 実データでの手順

- [x] FXの5銘柄の欠けを測った後、共通キュー（`gpu-training`）で11440を `logistic,boosting` で学習します。
- [x] `compare-exits` と `compare-positions` を実行し、所要時間と最大メモリも記録します。最終確認は実行しません。

## 判断

- 1日後は新しい値11440で表し、1440は当日の終わりまでのままにします。学習済みの版が有効なままです。
- 全決済の対象かは時間幅で決めます。1日後だけが3時30分で閉じません。
- 週末は決済の時刻で切ります。金曜に建てない決まりより、取引の機会を残せるためです。
- 勝ちの日は、区切りごとに分けた損益を使って数えます。決済した日だけに入れると、勝ちの日80%の判定がずれるためです。
- 持ち越しの費用は、未確認の仮の値で引いて表示します。0にすると1日後の成績を良く見せるためです。

## 制約と未決事項

- 暗号資産の7時は設計で決まっていますが、欠けの決まりが未設計です。学習はFXだけにします。
- 年末年始などの休日は暦で扱いません。休日をはさむ建玉は、欠けとして再開の始値で決済します。
- 寝ている間の急な値動きでは、損切りの幅より大きく損する場合があります。損切りは始値の不利な方で数えます。
- 1時間ごとの行の24時間の正解は重なり、標本の数ほど独立ではありません。偶然の危険は試行の数で示します。
- 持ち越しの費用の値、付与の時刻、3日分の曜日は未確認です。確かめるまで成績は参考の値です。
