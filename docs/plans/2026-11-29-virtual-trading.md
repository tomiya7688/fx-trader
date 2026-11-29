# 仮想取引の常駐と記録の実装計画

> **実装担当向け:** `superpowers:subagent-driven-development` で、作業を1つずつ実装します。各作業はテストを先に書きます。

## 要約

- 目的: 記録中の価格で全銘柄の仮想取引を続け、毎日円に戻した損益を追記だけの記録に残します。
- 状態: 実施中（作業1から4は実装とテストが済み。全体の確認とレビューは未実施）
- 最終確認日: 2026-11-28
- 設計: [口座と注文](../features/accounts-and-execution.md)、[記録](../features/ledger-and-analytics.md)、[組み合わせ](../features/portfolio-selection.md)。
- 設計: [予算とリスク](../features/risk-and-allocation.md)、[全体設計の実行時の流れ](../architecture/overview.md#実行時の流れ)、[予測](../features/prediction.md)、[建てる判定](../features/prediction-entry.md)。

**構成:** 新しい部品 `paper/` を作ります。保存（作業1）、1件ずつ進める口座（作業2）、版と予測（作業3）、常駐と日の締め（作業4）です。

## 全体の条件

- 注文は送りません。業者への接続、APIキー、停止モード、通知、画面、レバレッジの段階は対象外です。
- 対象はGMOコインとbitFlyerの設定にある全銘柄です。版がない銘柄も、日の記録には状態を残します。
- 口座は3種類です。判定の口座、研究の口座、銘柄ごとの台帳です（下の表）。
- 判定の口座のレバレッジは1倍に固定します。段階の決まりを実装するまで変えません。
- 建玉は日本時間3時30分の全決済で必ず円に戻します。取引日は日本時間7時で区切ります。
- 価格の読み込みは、主のデータベースを読み取り専用で開きます。主のデータベースに書きません。
- 仮想取引の記録は、別のファイル `data/paper.sqlite` に書きます。書くのは常駐の処理1つだけです。
- 金額（円）は `Decimal` で計算し、文字列で保存します。価格は `Decimal(str(値))` で直します。
- コメントは、日本語のJSON風コメントを宣言の直前に書きます。テストで `data/` の保存データとネットワークを使いません。
- 確認: `pwsh scripts/check.ps1` が終了コード0になること。コミットは利用者の指示を待ちます。

| 口座 | 予算とレバレッジ | 使う版と条件 |
| --- | --- | --- |
| `judge` | 100,000円、1倍 | 最新の採用された組み合わせの試行の `chosen` と、その条件 |
| `research` | 1,000,000円、設定の `research_leverage` | `judge` と同じ版と条件 |
| `symbol:<取得元>:<銘柄>` | 100,000円、1倍、その銘柄だけ | 下の「銘柄ごとの版」 |

## 先読みをしない決まり

1. 予測の時刻 `pred_ms` の判断には、終わりが `pred_ms` 以前の足だけを使います。
2. 成行は `pred_ms` の1分後に始まる足の始値、指値はその足以後の通り抜けで約定します（`execution.py` と同じ）。
3. 足が終わってから2分（`_STALE_MS`）を過ぎた時刻の予測は作りません。遅れは `late` と記録します。
4. 使う版の一覧は取引日の始め（7時）に決め、その日の間は変えません。新しい版は翌日から使います。
5. 円への換算は、その時刻以前に終わった `gmo_fx` の対円の足の終値だけを使います。

## 作業1: 仮想取引の記録の保存先

ファイルは `src/fx_trader/paper/store.py`、`tests/paper/test_store.py`、`config.py`（`paper_db_path` を追加）です。

```python
class PaperStore:
    def __init__(self, path: Path, busy_timeout_s: float = 5.0) -> None
    def start_run(self, started_ms: int, code_version: str, settings: dict) -> int
    def append(self, run_id: int, rows: Sequence[Row]) -> None   # 1つのトランザクション
    def open_state(self, account: str) -> AccountState              # 追記から組み立て直す
    def last_progress(self) -> int | None
    def daily(self, account: str, first_day: int, last_day: int) -> list[dict]
    def backup(self, directory: Path, day: int) -> Path             # sqlite3のbackup
def open_market_readonly(path: Path) -> Store                      # file:...?mode=ro
```

表は全部が追記だけです。更新と削除の文を持ちません。訂正は `corrections` に別の行で残します。

| 表 | 主な列 | 一意の組 |
| --- | --- | --- |
| `runs` | `id`、開始時刻、コードの版、設定の要約 | `id` |
| `predictions` | 版、取得元、銘柄、時間幅、`pred_ms`、向き、自信、期待値、費用、`entry`、損切りの幅、ATR、状態 | 版と `pred_ms` |
| `orders` | 口座、予測の番号、建てか決済、向き、成行か指値、指値の価格、数量、期限 | 口座、版、`pred_ms`、種類 |
| `order_events` | 注文の番号、時刻、状態、価格、理由 | 注文と状態 |
| `trades` | 口座、建てと決済の注文、数量、建値、決済の価格、手数料、損益（円）、決済の理由 | 決済の注文 |
| `daily` | 口座、取引日、状態、始めの残高、確定損益、取引数、全決済の時刻 | 口座と取引日 |
| `progress` | 処理を終えた分の時刻 | 時刻 |
| `corrections` | 対象の表と行、理由、新しい値 | `id` |

- 予測の状態は `ok`、`no_entry`（建てない）、`late`、`no_bar`、`model_error` です。取引しない予測も残します。
- 日の状態は `ok`、`no_portfolio`、`no_model`、`no_price`、`market_closed` です。
- 1分の処理の結果は、`progress` の行と一緒に1回で書きます。途中で落ちても半分だけ残りません。
- 一意の組に当たる行は書き直さず、同じ内容なら無視し、違えば例外にします。

テストは次のとおりです。

- [ ] `test_tables_have_no_update_or_delete`: 保存の部品のSQLに更新と削除がない。
- [ ] `test_append_is_atomic`: 途中で例外が出ると、その分の行と `progress` が両方ない。
- [ ] `test_replay_is_idempotent`: 同じ行を2回書いても件数が変わらず、違う内容なら例外。
- [ ] `test_money_roundtrip_is_exact`: 円の値が文字列から同じ `Decimal` に戻る。
- [ ] `test_market_store_is_readonly`: 読み取り専用で開いた主のデータベースに書くと失敗する。

## 作業2: 1分ずつ進める仮想口座

ファイルは `src/fx_trader/paper/account.py`、`tests/paper/test_account.py` です。

```python
@dataclass
class AccountSpec:
    name: str; budget_yen: Decimal; leverage: Mapping[str, Decimal]; symbols: frozenset | None
class PaperAccount:
    def __init__(self, spec: AccountSpec, config: PredictConfig, state: AccountState) -> None
    def on_signal(self, signal: LiveSignal, options: Options) -> list[Row]
    def on_bar(self, key: str, bar: BarRow, rates: Rates) -> list[Row]
    def on_gap(self, key: str, start_ms: int, end_ms: int) -> list[Row]
    def close_all(self, ts_ms: int, rates: Rates) -> list[Row]
    def end_day(self, day: int) -> list[Row]
```

注文の状態は次のとおりです。

```mermaid
stateDiagram-v2
    [*] --> 待ち: 合図
    待ち --> 建玉: 成行の次の足、指値の通り抜け
    待ち --> 取消: 期限、足の欠け、建てない時間帯、全決済
    建玉 --> 決済: 損切り、時間、利益確定、全決済、足の欠け
    取消 --> [*]
    決済 --> [*]
```

- 約定と決済の判定は `execution.execute` と同じ式にします。共通の関数を `execution.py` から切り出します。
- 枠、証拠金、損失の見込み、日の損失の上限は `portfolio._run_account` と同じ決まりです。
- 銘柄ごとの台帳は、その銘柄だけの口座です。同じ時刻の版の向きが分かれた場合は建てません。
- 現物の売りは建てません。最小数量に届かない取引は、理由を `orders` に残して建てません。
- 欠けの間に損切りを越えた場合は、不利な価格（逆指値と復旧後の最初の価格の悪い方）で決済します。
- `close_all` は3時30分に全部の建玉を成行で決済し、待ちの指値を取り消します。
- `end_day` は、建玉が残っていないことを確かめて `daily` の行を作ります。残っていれば例外です。

テストは次のとおりです。

- [ ] `test_bar_by_bar_matches_execute`: 同じ系列を1分ずつ渡した結果が `execute` の取引と同じ。
- [ ] `test_bar_by_bar_matches_run_account`: 2銘柄の合図で、`_run_account` と同じ円の損益になる。
- [ ] `test_entry_never_uses_signal_bar`: 合図の足の価格では約定しない。
- [ ] `test_gap_closes_at_worse_price`: 欠けの後の最初の価格が逆指値より悪ければその価格。
- [ ] `test_close_all_returns_to_yen`: 3時30分の後に建玉と待ちの指値が0件。
- [ ] `test_judge_leverage_is_one`: 判定の口座は設定に関係なく1倍。
- [ ] `test_daily_loss_limit_stops_new_entries`: 10,000円の損失で、その日は建てない。
- [ ] `test_symbol_ledgers_do_not_share_budget`: 1つの台帳の損失が他の台帳の数量を変えない。

## 作業3: 使う版の決定と、記録中の価格での予測

ファイルは `src/fx_trader/paper/signals.py`、`predict/registry.py`（切り出し）、`tests/paper/test_signals.py` です。

```python
@dataclass(frozen=True)
class LiveSignal:
    version: str; source: str; symbol: str; horizon_min: int; pred_ms: int
    direction: int; ev: float; cost: float; stop_width: float; atr: float; prediction: Prediction
def day_plan(store: Store, root: Path, config: PredictConfig, symbols: Sequence[tuple[str, str]],
             day: int) -> DayPlan
def predict_from_series(models: ModelBundle, meta: dict, series: Series,
                        others: Mapping[str, Series], now_ms: int) -> LiveSignal | None
class SeriesCache:
    def __init__(self, store: Store, max_bytes: int) -> None
    def update(self, source: str, symbol: str, now_ms: int) -> Series
class ModelCache:
    def __init__(self, root: Path, max_models: int) -> None
    def get(self, version: str) -> tuple[ModelBundle, dict]
```

- `predict_latest` の中身を `predict_from_series` に切り出します。損切りの幅とATRも同じ足から求めます。
- 組み合わせの版: 最新の `kind` が組み合わせの試行で、`status: ok` かつ `adopted: true` のものです。
- 採用された組み合わせがない場合、`judge` と `research` は建てず、`daily` を `no_portfolio` にします。
- 銘柄ごとの版: 銘柄と時間幅ごとに、最新の `kind: train`、`status: ok` の版を使います。
- 銘柄ごとの台帳の条件は、成行、利益確定なし、取引額の割合2%です。版の候補の判定と同じ条件です。
- 版がない、読み込めない、`ModelMismatch` の銘柄は建てず、`daily` を `no_model` にして理由を残します。1つの版の失敗は、その版だけを外し、他の版と銘柄の処理を続けます。
- `SeriesCache` は起動時に40日分（`HISTORY_MS`）を1回だけ読み、その後は新しい分だけを足します。足の作り方は `load_series` と同じです。
- `ModelCache` は使う版を保持し、上限を超えたら最も古く使った版を捨てます。
- `tcn` の版はCPUの1スレッドで推論します。1行だけの推論のため、GPUの予約は使いません。

テストは次のとおりです。

- [ ] `test_predict_latest_unchanged`: 切り出しの前後で同じ予測になる。
- [ ] `test_cache_series_equals_full_load`: 1分ずつ足した系列が、まとめて読んだ系列と同じ。
- [ ] `test_future_bars_do_not_change_signal`: `now_ms` より後の足を足しても合図が同じ。
- [ ] `test_stale_bar_gives_late`: 足が2分を超えて古ければ合図を作らない。
- [ ] `test_no_adopted_portfolio`: 採用がなければ判定と研究の口座の一覧が空になる。
- [ ] `test_symbol_without_model_is_recorded`: 版のない銘柄が `no_model` で日の記録に入る。
- [ ] `test_plan_is_fixed_for_the_day`: 日の途中で版が増えても、その日の一覧は変わらない。

## 作業4: 常駐、再起動、日の締め

ファイルは `src/fx_trader/paper/runner.py`、`cli.py`（コマンド `paper`）、`tests/paper/test_runner.py` です。

```python
async def run_paper(context: Context, config: PredictConfig, stop: asyncio.Event,
                    clock: Callable[[], int] = now_ms) -> None
def process_minute(state: RunnerState, minute_ms: int) -> list[Row]
def recover(paper: PaperStore, market: Store, now_ms: int) -> RunnerState
def write_daily_report(paper: PaperStore, day: int, directory: Path) -> Path   # CSV
```

- 起動は `_keep_recording` と同じ形です。ロック `paper.lock`、ログ `logs/paper.log`、処理番号 `paper.pid` です。
- 毎分、分の境目の10秒後に、終わった足を読みます。記録の処理の書き込みの遅れを待つためです。
- 予測は版の `step_min` の境目だけで作ります。1分の処理が40秒を超えたら、残りを `late` にします。
- 処理の優先度は「通常以下」にし、numpyとtorchのスレッドは1にします。
- メモリの目安は合計1.5GBです。`SeriesCache` は1GB、`ModelCache` は既定20版を上限にします。使う量は1時間ごとにログへ書きます。
- 再起動: `recover` が `last_progress` の次の分から再開し、建玉と待ちの指値を追記から組み立て直します。
- 止まっていた間の足は主のデータベースから読み、建玉と指値の決済と取消だけを進めます。
- 止まっていた間の分の予測は後から作りません。`progress` より前の分は処理し直しません。
- 足が欠けた分は `on_gap` で扱います。全決済の時刻をまたいだ場合は、その時刻の規則で決済します。
- 日の締め: 3時30分に `close_all`、7時に全部の口座の `end_day` を書き、CSVのレポートとバックアップを作ります。
- 記録に失敗した場合は、新しく建てるのを止め、待ちを倍にしながら書き直します。成功したら再開します。
- 主のデータベースが使用中で読めない場合は、その分を `no_bar` にして次の分へ進みます。

テストは次のとおりです。

- [ ] `test_restart_resumes_without_duplicates`: 途中で止めて再開しても、行が重複しない。
- [ ] `test_restart_does_not_backfill_predictions`: 止まっていた間の予測が作られない。
- [ ] `test_restart_settles_positions_from_bars`: 止まっていた間の足で損切りと全決済が進む。
- [ ] `test_day_ends_in_yen_for_all_accounts`: 7時の `daily` が全口座にあり、建玉が0件。
- [ ] `test_overrun_marks_late`: 時計を進めて40秒を超えると、残りの合図が `late` で記録される。
- [ ] `test_ledger_failure_stops_entries`: 書き込みの失敗の間は新しい建てがない。
- [ ] `test_runner_never_writes_market_db`: 主のデータベースの最終更新が変わらない。
- [ ] `test_memory_budget`: 合成の200銘柄で、キャッシュの合計が上限を超えない。

## 判断

- 記録は別のファイル `paper.sqlite` にします。記録の処理と書き込みを奪い合わないためです。全体設計の図では記録は主のデータベースに入ります。この計画では別ファイルとし、図の更新を残します。
- 約定は1分足の模擬（`execution.py`）に合わせます。学習の模擬と結果をそろえるためです。
- 口座と注文の設計の「次に届いた価格で約定」とは粒度が違うため、その設計の更新を残します。
- 銘柄ごとの台帳の予算は、設計に値がないため、100,000円、1倍としました。
- 銘柄ごとの台帳は採用されていない版でも動かします。銘柄の段階2で、全銘柄の仮想取引が必要なためです。
- 研究の口座のレバレッジは設定の固定値です。段階の決まりではないため、対象外の範囲に入りません。
- 予測の履歴（40日分）は、USBのドライブを毎分読まないようにメモリに保持します。
- 停止モードの代わりに、日の損失の上限（10,000円）だけを口座の模擬の中で使います。
- 毎日のレポートはCSVだけにします。HTMLと指標の集計は、記録と成績の分析の別の計画にします。

## 実装との違い（2026-11-28）

計画と実装の違いです。現在の動作は[仮想取引の常駐と記録](../features/virtual-trading.md)が正本です。

| 項目 | 実装 | 理由 |
| --- | --- | --- |
| 予測の遅れ | 最初の約定の足の始まりの2秒前までに終わらない判断は建てずに `late`。足の終わりから2分の期限は使わない。注文に判断の時刻を残す | 約定の価格が分かる時刻の判断を、その価格の約定として記録しないため（レビューの指摘） |
| 模型の保持 | 20版でなく、設定の `paper_model_cache_mb`（2000MB）まで。当日の版を空き時間に先に読み、追い出さない。遅れた版を次に先に処理する | 毎回同じ順で使うため、古い順に捨てると読み直しばかりになる |
| 価格の読み方と作り直し | 約定の足がある取得元は学習と同じ約定の足と仮定のスプレッド（後ろの足のない期間は気配）。照合の後に1日1回作り直す | 学習と同じ入力にし、直した足を使うため |
| 日のレポート | 銘柄ごとの足がない予測の割合のCSVを追加 | 足の保存の遅れで建てない銘柄を見えるようにするため |
| 成行の約定の足 | `pred_ms` の1分後に始まる足（先読みをしない決まりの2を直した） | 計画の記述が `execution.py` と違ったため。判断の後に始まる足になる |
| 注文の参照 | 番号でなく、口座、版、`pred_ms`、種類の組 | 1回の書き込みで番号を引かずに追記でき、書き直しても同じになる |
| 表の列 | 注文に数量以外の建玉の条件、予測と日の記録に理由、進み具合に起動後かどうかと足の位置を追加 | 再起動で状態を組み立て直し、欠けを作らないため |
| `LiveSignal` | 合図の足の終値、スプレッド、学習の銘柄を追加し、`registry.py` に置いた | 指値と取引額の計算に必要。`predict` が `paper` を読み込まないため |
| 口座の呼び出し口 | `on_signals`（同じ時刻の合図をまとめる）と円の値の引数。`end_day` に状態と理由 | 向きの対立と順位は同じ時刻の合図が必要なため |
| 共通の関数 | 決済の判定は `backtest.py`、建ての判定は `execution.py` に切り出した | 決済の式が `backtest.py` にあるため |
| 円への換算 | 暗号資産の取引先は同じ取引先の足 | 過去データの口座の模擬と同じにするため |
| `recover` と `process_minute` | 設定などの引数を追加 | 引数の定義だけでは状態を作れないため |
| 全決済の実行 | 3時35分に、3時30分の時刻で残りを決済 | 3時30分の足の書き込みの遅れを、決済の価格の違いにしないため |
| 足の欠け | 5分待ってから、待ちの注文を取り消す | 書き込みの遅れを欠けとみなさないため |
| 丸ごと止まった取引日 | 日の記録を作らない | 起きていない日の記録を作らないため |
| 記録の写し | 新しい7個だけを残す | 毎日の全部の写しでドライブが埋まるため |
