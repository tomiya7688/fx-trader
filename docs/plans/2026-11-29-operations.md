# 仮想取引の運用と判断材料の実装計画

> **実装担当向け:** `superpowers:subagent-driven-development` で、作業を順に実装します。各作業はテストを先に書きます。

## 要約

- 目的: 仮想取引を続けて動かし、実際の取引が正当と言えるかを判断する材料を作ります。
- 状態: 実施中（作業1から5は実装済み。週1回の学習し直しの実際の実行とタスクの登録は未確認。実際の起動と登録、費用を直した実データの合算の比較、実データの分析のレポートは未確認）
- 最終確認日: 2026-11-30
- 設計: [仮想取引の常駐](../features/virtual-trading.md)、[記録と分析](../features/ledger-and-analytics.md)、[板と約定の記録](../features/market-microstructure.md)、[場面に応じた合算](../features/signal-orchestration.md)、[口座と注文](../features/accounts-and-execution.md)
- 順序は価値の順です。作業1は止まった時間の記録を取り戻せないため先にします。作業4と5は同じ関数を使うので、この順にします。

## 全体の条件

- 注文は送りません。業者の接続、APIキー、注文を送る呼び出し口は足しません。
- 対象外は、状態が「提案」の設計（運用モード、状態の画面）、30日以上の板の記録が要る特徴、経済指標の予定表です。
- 時刻はUTCのエポックミリ秒、取引日は日本時間7時の区切りです。
- `paper.sqlite` の列は変えません。今の記録を使い続けるためです。書き込みは追記だけです。
- 学習の入力（保存先の足）に、記録中の約定の足を混ぜません。
- 利益は約束できません。全体の基準は下げず、足りない値を表示します。
- テストで `data/` とネットワークを使いません。コメントは日本語のJSON風コメントを宣言の直前に書きます。
- 確認は `.venv/Scripts/python.exe` の次の3つで、どれも終了コード0にします。
  - `-m ruff format --check .`、`-m ruff check .`、`-m pytest --basetemp=.pytest-tmp/fx_pytest_ops -p no:cacheprovider`
- 各作業で、挙げた設計書を実装と合わせ、最終確認日を直します。

## 重点的に見る失敗

1. 欠けた分を「約定がない分」と数え、学習と違う入力で判定の口座が建てること（作業2）。
2. 確かめる期間の気配で作った費用が、選ぶ期間の条件に残ること（作業3）。
3. 約定していない日や使えない日を除いて、成績を良く見せること（作業4）。
4. 再起動の前後で、判定の口座の組み合わせが変わること（作業5）。
5. 停止のスクリプトが、別の処理を止めること（作業1）。

## 作業1: 仮想取引の開始、停止、自動起動

ファイルは `scripts/start-paper.ps1`（新規）、`scripts/stop-paper.ps1`（新規）、`scripts/register-autostart.ps1` です。テストは `tests/test_paper_scripts.py`（新規）です。

```text
start-paper.ps1 [-Foreground]   # python -m fx_trader paper。標準エラーは data/logs/paper.err.log
stop-paper.ps1                  # data/paper.pid。一致の条件は -m\s+fx_trader\s+paper\s*$
register-autostart.ps1 [-Remove]  # タスク fx_trader-paper（Command = 'paper'）を足す
```

- `start-paper.ps1` は板の記録の開始と同じ作りです。5秒以内に終わった場合は、同じ終了コードで終わります。
- 停止は、処理番号と実行内容の両方が一致する場合だけ行います。
- 設計書は仮想取引の「操作」、データ収集の自動起動の説明、[開発の進め方](../roadmap.md)の未決事項です。

テストは次のとおりです。

- [x] `test_start_paper_script_runs_paper_hidden`: `paper` を画面なしで起動し、標準エラーの行き先がある。
- [x] `test_stop_paper_script_matches_only_paper`: `record`、`record-book`、`paper-report` の行に一致しない。
- [x] `test_autostart_registers_three_tasks`: 記録、板の記録、仮想取引の3つを登録し、`-Remove` が同じ一覧を使う。

### 判断（作業1）

- 自動起動は、今の `register-autostart.ps1` に足します。解除の操作を1つにするためです。外れた場合は、仮想取引だけを外したい時にタスクを手で無効にします。
- 停止は処理の終了です。記録は分の単位でそろうためです。外れた場合は、途中の1分を再起動でやり直します。

## 作業2: 記録中の約定の1分足と、判定の口座の制限の解除

新しいファイルは `live_bars.py` と `live_check.py` です。
変更は `sources/book_feeds.py`、`book_recorder.py`、`reconcile.py`、`dbcheck.py`、`cli.py` です。
設定は `config.py` と `config/default.toml`、仮想取引は `paper/signals.py` と `paper/runner.py` です。
テストは `tests/test_live_bars.py`、`tests/test_live_check.py`、`tests/paper/` の合図と口座です。

```python
class Trade:  # 追加: ts_ms: int | None = None, trade_id: str = ""
LIVE_GRACE_MS = 3_000
class LiveMinute:  # source, symbol, start_ms, complete: bool, trades: int, open, high, low, close, volume
class LiveBarBuilder:
    def accept(self, trade: Trade, now_ms: int) -> None
    def confirm(self, source: str, now_ms: int) -> list[LiveMinute]
    def reset(self, source: str) -> None
class LiveBarStore:
    def __init__(self, path: Path, busy_timeout_s: float = 5.0)
    @classmethod
    def read_only(cls, path: Path, busy_timeout_s: float = 5.0) -> "LiveBarStore"
    def upsert(self, rows: Sequence[LiveMinute]) -> int       # complete=False は True に戻さない
    def minutes(self, source: str, symbol: str, start_ms: int, end_ms: int) -> list[LiveMinute]
LIVE_CHECK_DAYS = 7; LIVE_CHECK_LAG_MS = 3_600_000; LIVE_VALID_MS = 172_800_000
LIVE_MIN_COVERED = 4_320; LIVE_MIN_BAR_MINUTES = 300; LIVE_MIN_RATIO = 0.995; LIVE_PRICE_TOLERANCE = 1e-4
class LiveCheck:  # source, symbol, covered_minutes, bar_minutes, matched, ratio, passed
def check_live_bars(market: Store, live: LiveBarStore, symbols, now_ms: int) -> list[LiveCheck]
def write_live_check(path: Path, checks: Sequence[LiveCheck], now_ms: int) -> None
def read_live_check(path: Path, now_ms: int) -> frozenset[tuple[str, str]]     # 合格した銘柄
# 設定: live_bar_db_path = "data/live_bars.sqlite3"。コマンド: check-live-bars
LIVE_REREAD_MS = 300_000
SeriesCache(store, max_bytes, live: LiveBarStore | None = None, verified: Callable[[], frozenset] = frozenset)
```

作り方は次のとおりです。

- 約定の時刻は取引先の値です（GMOコインは `timestamp`、bitFlyerは `exec_date` と `id`）。同じ `id` は1回だけ数えます。
- 分の行は、分の終わりから3秒以後に同じ取引先を受信した時に確定します。
- 「そろった分」は、接続の後の最初の約定が分の開始より前に届き、切断がない分です。約定0件の行も残します。
- 確定の後に届いた約定と、時刻がない約定の分は、そろっていない分にします。
- 約定の足の保存に失敗しても、板の記録は続けます。失敗はログに残します。
- `check-db` は、このファイルも調べます。

仮想取引の読み方は次のとおりです。対象は約定の足がある取得元です。

1. 保存先の約定の足（照合で確定した足）を使います。
2. その後は、そろった分の記録中の足を使います。約定0件の分は、学習と同じく足を作りません。
3. そろっていない分は、気配の中値で埋めます。直近5分は毎回読み直します。
4. `quote_tail` は「学習と同じと確かめていない入力」の印にします。次のどちらかで1です。
   - 最後の確定した足より後に、そろっていない分がある。気配の足がない分も数えます。
   - 記録中の足を使い、その銘柄が照合の合格の一覧にない。

- 照合の確認は、`reconcile` が印を書く前に実行して `data/live_bars_check.json` に書きます。失敗しても照合は続けます。
- 比べる分は、直近7日のそろった分のうち、最後の確定した足より60分以上前の分です。
- 一致は、足の有無が同じで、四本値の相対の差が全部0.0001以下です。
- 合格は、そろった分4,320以上、どちらかに足がある分300以上、その中の一致が99.5%以上です。
- 確認の結果が48時間より古いか読めない場合は、合格の銘柄を空にします。

テストは次のとおりです。

- [x] `test_live_minute_matches_execution_bars`: 同じ約定から、`executions_to_bars` と同じ四本値になる。
- [x] `test_live_minute_incomplete_before_first_trade`: 最初の約定の分と、その前の分はそろわない。
- [x] `test_live_minute_incomplete_after_reset`: 切断をまたぐ分はそろわない。
- [x] `test_late_trade_marks_incomplete`: 遅れた約定の分が、そろっていない分に変わり、戻らない。
- [x] `test_live_write_failure_keeps_book_recording`: 足の保存の失敗で、板の行が止まらない。
- [x] `test_series_prefers_confirmed_then_live_then_quote`: 3つの順で読み、遅れて確定した分に置き換わる。
- [x] `test_quote_tail_on_gap_or_unverified`: 欠けと未合格で1、そろって合格なら0になる。
- [x] `test_live_check_thresholds`: 件数と一致の割合の境目で、合否が決まる。
- [x] `test_training_ignores_live_bars`: 記録中の足があっても、`load_series` の結果が同じになる。

### 判断（作業2）

- 保存先は別のファイルにします。学習の入力を汚さず、足の保存先の書き込みと競合しないためです。外れた場合は、ファイルが1つ増えるだけです（42銘柄で1年に約2GBの見込み、未実測）。
- 制限の解除は、銘柄ごとの照合の合格で自動にします。利用者の毎日の確認に頼らないためです。基準が緩い場合は、判定の口座が学習と少し違う入力で建てます。厳しい場合は、今と同じく建ちません。
- 欠けが1分でもあれば、次の照合まで1にします。指標は長い期間を使うためです。外れた場合は、再接続の多い日に取引が減ります。
- 取引の少ない銘柄は合格しません。約定のない分の予測は、学習と同じく `no_bar` です。
- 実装での判断: 「接続の後の最初の約定」は銘柄ごとに数えます。購読の送信は銘柄ごとに遅れ（GMOコインは全銘柄で約73秒）、断られる銘柄もあるため、取得元の最初の約定で数えると、まだ購読していない銘柄の分を約定0件のそろった分にするためです。外れた場合は、取引の少ない銘柄で、そろった分の開始が遅くなるだけです（その銘柄は合格しにくくなります）。
- 確認での追加の判断: 約定のない分が10分（`LIVE_QUIET_MINUTES`）を超えて続いた後の分は、そろっていない分にします。1銘柄の購読だけが黙って止まった時に、照合の確認まで最大48時間、約定0件のそろった分を使わないためです。外れた場合は、取引の少ない銘柄が合格しにくく、`quote_tail` が1の時間が増えます。最初の約定の分は、受信の時刻と約定の時刻の遅い方で決めます。
- 実装での判断: `trade_ms` は、記録中の足を使う場合も、照合で確定した最後の約定の足の開始のままにします。照合の遅れを見る列の意味を変えないためです。外れた場合は、記録中の足の新しさを列から読めません。

## 作業3: 合算の比較の費用を、選ぶ期間の表で作り直す

ファイルは `predict/compare.py`、`predict/decision.py`、`predict/report.py` です。テストは `tests/predict/test_compare.py` です。

```python
def beyond_cost(expected: ArrayLike, cost: ArrayLike) -> np.ndarray      # 今の _beyond を公開する
def with_split_cost(candidate: Candidate, series: Series, floor: Mapping[int, float],
                    config: PredictConfig) -> Candidate
```

- `_orchestration_data` が価格を読んだ後に、全部の版へ1回適用します。表の予想役と、版を1つだけ使う口座の両方に効きます。
- 下限の表は `venue_spread_table(store, venue, venue_symbol, split_ms)` です。
- 費用は `entry_cost(終値, floor_spreadの後の差, Costs(config.fee_rates[venue], config.slippage_spreads))` です。使う足は、予測の時刻の1分前に始まる足です。
- 向きは `beyond_cost(ev, 新しい費用)` です。足がない行は、費用を値なし、向きを0にします。
- 試行に `cost_source: "split"` と、向きが変わった行の数を残し、レポートに表示します。
- 学習の表の印がある版を外す決まりは変えません。模型の特徴がその表を使うためです。

テストは次のとおりです。

- [x] `test_split_cost_ignores_confirm_quotes`: 選ぶ期間の後の気配を変えても、全部の行の費用と向きが同じになる。
- [x] `test_split_cost_matches_saved_when_tables_equal`: 表が同じなら、保存した費用と向きと一致する。
- [x] `test_split_cost_missing_bar_no_entry`: 足がない行は建てない。
- [x] `test_orchestration_uses_split_cost`: 暗号資産（約定の足だけ）の合算と版1つの口座が、新しい費用を使う。

### 判断（作業3）

- 引き継ぎの案は `build_panel` の中でした。版の読み込みの直後に直します。版1つの基準も保存した費用を使うためです。
- FXにも適用します。下限の表が確かめる期間の気配を含むためです。外れた場合は、前の試行と費用が少し変わります。
- 学習の取得元と取引先が同じ版にも、下限の表を当てます。学習の時は当てないので、下限の表が学習と同じでない版は、費用が保存した値より高くなることがあります。違いは[場面に応じた合算](../features/signal-orchestration.md#費用と向きの作り直し)です。

## 作業4: 仮想取引の分析と、判断の材料のレポート

ファイルは `paper/analysis.py`（新規）、`paper/store.py`、`paper/runner.py`、`paper/signals.py`、`cli.py` です。テストは `tests/paper/test_analysis.py`（新規）です。

```python
CONFIDENCE_EDGES = (0.5, 0.55, 0.6, 0.65, 0.7)
class PaperStore:  # read_only(path) と day_pnl(account, day) -> Decimal を足す（runnerの計算を移す）
def judge_portfolio(trials: Sequence[Mapping], day: int) -> Mapping | None      # 今の選び方を公開する
def prediction_outcomes(paper, market, first_day: int, last_day: int) -> Iterator[dict]
def accuracy_rows(outcomes: Iterable[dict]) -> list[dict]
def trade_rows(paper, first_day: int, last_day: int) -> list[dict]
def judge_evidence(paper, trials: Sequence[Mapping], config: PredictConfig, last_day: int) -> dict
def write_analysis(report: Mapping, directory: Path) -> list[Path]
# コマンド: paper-report [--from YYYY-MM-DD] [--to YYYY-MM-DD]
# 出力: data/reports/paper/analysis-<to>/ の accuracy.csv、confidence.csv、trades.csv、monthly.csv、
#       evidence.csv、report.html
```

レポートの内容は次のとおりです。予測の結果はレポートの時に計算し、記録には足しません。

- 実際の変化は、予測の1分前に始まる足と、正解の終わりの1分前に始まる足の、気配の中値の差です。どちらかがなければ「未確定」です。
- 変化の大きさが最初の足のスプレッド以下なら「変化なし」で、別に数えます。
- 正解率は、`direction` が0でなく変化なしでもない予測で数えます。ブライアスコアは `(confidence − 正解)²` の平均です。
- 値幅の誤差は `ev` と実際の変化の差、達成率は `|実際| ÷ |ev|` の中央値です。`ev` が0の行は除きます。
- 分け方は、銘柄と時間幅、取引日、日本時間の時、自信の帯です。全部に件数を付けます。
- 取引の損益は、勝率、利益合計÷損失合計（損失0は「損失なし」）、平均、損益の正解率、最大の下落、90%の区間です。
- 損益の正解率は、実際の合計 ÷ 予想の利益の合計 `(|ev| − cost) × 数量 × 円の換算` です。
- 月と年の合計は、FXと暗号資産を分けます。気配の足を含む取引と含まない取引も分けます。
- 判断の材料は、判定の口座の日の状態が `ok` の取引日の日の損益です。取引のない日は0で数えます。
- 除いた日は、状態ごとの数と日付を出します。
- 基準は `confirm_criteria` の3つと、`confirm_min_days`（60）日以上です。結果は「満たす」「満たさない」「日数不足」で、値と不足を出します。
- 判定の口座の全期間を主の結果にし、今の組み合わせの期間を併記します。組み合わせの試行の確かめる期間の成績も並べます。
- 画面と表の全部に「仮想」と書きます。満たしても、注文や設定の変更はしません。

テストは次のとおりです。

- [x] `test_metrics_match_hand_example`: 手計算の例と、全部の指標が一致する。
- [x] `test_zero_counts_shown_without_ratio`: 件数0は割合を出さない。
- [x] `test_flat_and_unresolved_counted_separately`: 変化なしと未確定を、正解率に入れない。
- [x] `test_evidence_counts_no_trade_days`: 取引のない `ok` の日を0で数え、除いた日を一覧にする。
- [x] `test_evidence_needs_sixty_days`: 59日は「日数不足」になる。
- [x] `test_report_reads_only`: 保存先と記録のファイルが変わらない。
- [x] `test_monthly_split_by_market`: FXと暗号資産を合算しない。

### 判断（作業4）

- 主の結果は、入れ替えを含む判定の口座の全期間です。実際の取引は同じ手順で動かすためです。版ごとに分けると、60日に届かない可能性があります。外れた場合は、良い新しい版が、前の版の悪い日で不合格になります。
- 予測の結果は保存しません。後から直った足で計算し直せるためです。外れた場合は、レポートの時で値が変わります。
- 80%の範囲に入った割合は出しません。範囲を記録していないためです。レポートに「未記録」と書きます。
- 1日の損益は足を読みながら順に集計し、全部の予測をメモリに持ちません。
- 実装での判断: 予測と足は取引日と銘柄ごとに読みます。達成率の中央値のために、比の値は分け方ごとに持ちます。外れた場合は、長い期間でメモリが増えます。実測していません。比の値の計算で365日は約330MBで、約0.5GBになり得るという確認の指摘があります。
- 実装での判断: `day_pnl` の確定損益は、日の記録でなく取引の行から合計します。締めた後の決済と、日の記録がない日も数えるためです。外れた場合は、まれに日の記録の確定損益と違います。
- 実装での判断: 日の記録がない日は `no_record` の除いた日です。日数が足りない場合は、各基準の結果も「日数不足」です。外れた場合は、どの基準が未達かを不足の大きさで読みます。
- 実装での判断: 値幅の誤差は絶対値の平均です。価格の差は銘柄と時間幅の行だけで、他は割合です。外れた場合は、予想が大き過ぎるか小さ過ぎるかを誤差から読めません（達成率で読みます）。
- 実装での判断: 取引の90%の区間は1回あたりの平均で、取引のある日が2日未満なら出しません。最大の下落は決済の日ごとです。外れた場合は、取引の表で日の平均の区間と持ち越し中の下落を読めません。
- 確認の後の直し: `paper.sqlite` に日の索引を足し、`day_pnls` で期間の損益をまとめて読みます。列は変えません。外れた場合は、大きいファイルで最初の起動が遅くなります（未測定）。
- 確認の後の直し: 銘柄と時間幅の正解率は版ごとに分けます。外れた場合は、版が多いと1行の件数が少なくなります。
- 確認の後の直し: 除いた日の負けは、判定を変えずに結果の横の注意にします。外れた場合は、注意を読まないと「満たす」を良く受け取ります。
- ほかの決まりは[記録と分析](../features/ledger-and-analytics.md#仮想取引の分析のレポート)です。

## 作業5: 週1回の学習し直しと、仮想の取引を経た入れ替え

新しいファイルは `scripts/retrain-weekly.ps1` と `scripts/register-retrain.ps1` です。
変更は `paper/` の `signals.py`、`account.py`、`runner.py`、`analysis.py` です。
設定は `predict/config.py` と `config/predict.toml` です。
テストは `tests/paper/test_promotion.py` と `tests/test_train_script.py` です。

```python
CANDIDATE = "candidate"                          # 判定の口座と同じ予算、1倍、quote_tail の制限
promotion_min_days: int = 10; promotion_max_days: int = 20     # [portfolio]
class JudgeChoice:  # incumbent: Mapping | None, candidate: Mapping | None, switches: tuple
def judge_portfolio(trials, daily: Sequence[Mapping], day: int, config: PredictConfig) -> JudgeChoice
# 日の状態に "no_candidate" を足す
```

```text
retrain-weekly.ps1 -Source gmo_fx -Symbol USD_JPY,EUR_JPY -Horizon 60,240 [-Method all] [-Priority 7]
register-retrain.ps1 -Source ... -Symbol ... -Horizon ... [-Remove]   # fx_trader-retrain、土曜12時
```

入れ替えと学習し直しの決まりは次のとおりです。

- 取引日の版の一覧は、日の始めより前の試行と、前の取引日までの日の記録だけから、最初から順に計算し直します。
- 最初の採用された組み合わせは、そのまま判定の口座で使います。研究の口座は判定の口座と同じです。
- 次の採用された組み合わせは候補にし、`candidate` の口座で動かします。判定が出るまで候補は替えません。
- 両方の口座で `ok` の日が10日そろった時点で、1回だけ判定します。
- 入れ替える条件は、候補の合計が正、合計が今の口座より大きい、最悪の日が日の損失の上限以内、の全部です。
- 不合格の候補と、記録のある20取引日で10日がそろわない候補は落とします。次の候補は、より新しい試行のうち最新です。
- 今の組み合わせが `unsupported_portfolio` の場合は、候補をすぐに使います。
- 入れ替えても、持っている建玉は建てた時の条件で決済します。
- `retrain-weekly.ps1` は `train-queued.ps1` を呼び、成功した場合だけ `portfolio --source` を共通キュー（`gpu-training`）に1回登録します。
- 失敗と待ちの期限切れ（124）は、終了コードを返して終わります。再投入しません。今の版を使い続けます。

テストは次のとおりです。

- [x] `test_first_portfolio_goes_to_judge`: 最初の組み合わせは候補にならない。
- [x] `test_new_portfolio_waits_as_candidate`: 次の組み合わせは判定の口座に入らない。
- [x] `test_promotion_after_min_days`: 3条件を満たすと10日目の後に入れ替わる。
- [x] `test_rejected_candidate_not_retried`: 落とした候補を、もう一度候補にしない。
- [x] `test_candidate_pinned_until_decision`: 判定の前の新しい試行で、候補が替わらない。
- [x] `test_restart_same_choice`: 日の途中の再起動で、同じ組み合わせになる。
- [x] `test_candidate_account_rules_match_judge`: 倍率と `quote_tail` の扱いが同じになる。
- [x] `test_retrain_script_stops_on_failure`: 学習の失敗で `portfolio` を登録しない。

### 判断（作業5）

- 比較は10取引日（約2週間）です。週1回の学習し直しに近く、候補がたまり過ぎないためです。外れた場合は、偶然で入れ替わります。作業4の基準が最後の判断です。
- 選び直しの状態は表に保存せず、記録から計算します。列を変えずに、再起動で同じになるためです。
- 入れ替えの単位は組み合わせです。銘柄ごとの台帳は、今と同じく最新の版を使います。
- 定期の学習の登録は別のスクリプトです。GPUを長く使うので、利用者が対象を決めてから登録します。
- 実装での判断: 候補の口座の記録がまだない日は、以前と同じく最新の採用を判定の口座に使い、記録が始まった日から順に進めます。今の `paper.sqlite` で判定の口座の組み合わせを急に変えないためです。外れた場合は、候補の口座が動き始めた日に届いていた試行が、比べずに判定の口座に入ります。
- 実装での判断: 比べる日の損益は `day_pnl` の建玉ごとの内訳で、日を締めた時にメモリの値から求めます。起動の時は記録の `day_parts` から読みます。作業4の判断の材料と同じ数え方にするためです。
- 確認の後の直し: 締めた後に締めた日の時刻の決済が来た場合は、締めていない最初の日に数えます（口座が締めた最後の日を持ち、起動し直すと日の記録の最大の日から戻す）。締めた日の評価と費用の行も後から足しません。常駐を続けた場合、起動し直した場合、分析の `day_pnls` で日の損益をそろえるためです。外れた場合は、遅れた決済の損益が実際の時刻の日でなく後の日に入り、その日の日の損失の上限の判定に入ります。
- 確認の後の直し: 比べる日の損益は、判定の口座は今の組み合わせ、候補の口座は候補の組み合わせの版の建玉で、使い始めた日以後に建てたものだけで数えます。前の組み合わせや落とした候補の持ち越しの建玉で判定が変わらないためです。外れた場合は、使い始めた日より前に同じ版で建てた建玉の損益も数えません。建玉の枠と証拠金の占有の影響は残ります。
- 確認の後の直し: `register-retrain.ps1` は優先度を受け取らず、タスクは共通キューの標準の優先度を使います。`retrain-weekly.ps1` の `-Priority` は手で一時的に指定する場合のために残します。
- 実装での判断: 「記録のある取引日」は、判定か候補の口座に日の記録がある日です。止まっていた日は数えません。10日目が20日目にそろった場合は判定します。外れた場合は、止まる日が多いと候補を比べる期間が長くなります。
- 実装での判断: 対応していない試行は候補にせず落とします。候補の口座で動かせず、20日待っても `ok` がそろわないためです。外れた場合は、対応していない今の組み合わせを、対応していない新しい試行で入れ替えません（どちらも建てません）。
- 実装での判断: `train-queued.ps1` は、待ちの期限切れを1でなく124で返します。学習し直しが期限切れを見分けるためです。外れた場合は、124を失敗として扱う他の呼び出し元の表示が変わります（今は他にありません）。
- 実装での判断: 常駐は起動の時に、`judge` と `candidate` の日の記録を1回読みます。以後は締めるたびにメモリへ足します。日ごとの計算で記録の全体を読み直さないためです。

## 利用者の手動の手順

実装の後に、利用者が行います。

1. `scripts/register-autostart.ps1` を実行します（この計画の実装では実行しません）。記録、板の記録、仮想取引が次のサインインから始まります。
2. 価格の記録と板の記録を停止して開始します。照合の確認と約定の足は、新しいコードの処理だけが作ります。
3. 7日ほど後に `check-live-bars` で合格の銘柄を確かめます。
4. 定期の学習を使う場合は、取得元、銘柄、時間幅を決めて `register-retrain.ps1` を実行します。
5. 週に1回、`paper-report` を実行します。

## この計画に入れないもの

| 項目 | 入れない理由 |
| --- | --- |
| 業者の接続、注文の状態、逆指値、照合、残高の確認 | 利用者の口座とAPIキーが要ります |
| 停止ルール、緊急停止、通知、昇格、状態の画面 | 設計が提案の状態です |
| 板と約定の特徴、指値の値付け | 30日以上の板の記録が要ります |
| 経済指標の予定と発表前後の停止 | 取得元が未決です |
| 合算と段階の口座の仮想取引、8倍の確認 | 実データの合算の比較で採用が出てから設計します |
| 前日の高値と安値の予想役 | 特徴の群 `levels` の採用の比較の後です |
| 80%の範囲の指標 | 記録の列の追加が要り、今の記録が使えなくなります |
| 広いスプレッドのすべり、メンテナンス前後の停止 | 大きさと前後の幅が未決です |
| 記録の本体の分離と写しの方式 | 実データの増え方を測ってから決めます |
| 締め後の持ち越し決済の直し、`compare` 系の版の除外、実データの測定 | まれか、運用の手順です |

## 制約と未決事項

- GMOコインの足と、配信の約定から作る足が一致するかは未測定です。合格しない銘柄は建ちません。
- 照合の基準（4,320分、300分、99.5%）、入れ替えの日数、週ごとの所要時間は初期値か未測定です。
- 通常の `portfolio` の選び方は、保存した費用を使います。確かめる期間の気配を含み得る点は、作業3の後も残ります。
- 週ごとの学習し直しは、確かめる期間が重なります。偶然の良い組み合わせを選ぶ危険は、仮想の比較と作業4の基準で抑えます。
- 学習し直しは最終確認の境目より前の価格を使います。直近の価格は模型にすぐ反映されません。
- 判断の材料を版ごとにするか手順全体にするかは、利用者の指示があれば作業4の主の結果を替えます。
