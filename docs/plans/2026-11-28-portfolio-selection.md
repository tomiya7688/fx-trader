# 全体の判定と組み合わせの実装計画

> **実装担当向け:** `superpowers:subagent-driven-development` で、作業を1つずつ実装します。各作業はテストを先に書きます。

## 要約

- 目的: 全銘柄・全時間幅の合図を1つの口座で模擬し、勝ちの日80%以上を目指す組み合わせを選べるようにします。
- 状態: 実施中
- 最終確認日: 2026-11-28
- 設計: [全体の判定と組み合わせ](../features/portfolio-selection.md)

**構成:** 学習は、検証の期間の合図を版のフォルダに保存します。新しい部品 `predict/execution.py` が指値と利益確定を含む1件の取引を模擬し、`predict/portfolio.py` が口座を模擬して組み合わせを選びます。コマンド `portfolio` が結果を試行として記録し、レポートに表示します。

**使う技術:** Python 3.14、numpy、pytest、ruff。部品は追加しません。

## 全体の条件

- 価格は中値とスプレッドの1分足(`Series`)です。買値は中値−スプレッド/2、売値は中値＋スプレッド/2 です。
- 指値の約定は、価格が指値を通り抜けた時だけです。同じ価格では約定しません。
- 同じ足で損切りと利益確定の両方に届く場合は、損切りを先にします。
- 予測の時刻より後の価格を、建てる判断に使いません。確かめる期間の値を、選ぶ作業に使いません。
- 予算とリスクの値は `config/predict.toml` に置きます(下の値)。
- 注文は送りません。テストで `data/` の保存データを使いません。ネットワークを使いません。
- コメントは日本語のJSON風コメントを宣言の直前に書きます。
- 確認: `pwsh scripts/check.ps1` が終了コード0。gitのリポジトリではないため、コミットはしません。

設定に追加する値は次のとおりです。

| 項目 | 値 |
| --- | --- |
| `budget_yen` | 100000 |
| `trade_risk_share` | 0.02 |
| `open_risk_share` | 0.06 |
| `symbol_share` | 0.4 |
| `group_share` | 0.6 |
| `daily_loss_share` | 0.1 |
| `limit_minutes` | 5 |
| `take_profit_atr` | [0, 1.5, 3.0]。0は利益確定なし |
| `hour_min_trades` | 20 |
| `select_share` | 0.667 |
| `money_groups` | [["USD_JPY","EUR_JPY","GBP_JPY","AUD_JPY"], ["BTC","ETH","BTC_JPY","ETH_JPY"]] |

## 重点的に見る失敗

1. 指値が同じ価格で約定し、成績が良く出ること(作業1)。
2. 確かめる期間の値が、選ぶ作業や版の候補の判定に入ること(作業3)。
3. 予算、損失の見込み、日の損失の上限、建玉の数の制約が守られないこと(作業3)。
4. EUR/USDの損益を円に直さないこと。直す時に将来の価格を使うこと(作業3)。
5. 版の合図と価格の時刻がずれること(作業2、作業3)。

## 作業1: 1件の取引の模擬(指値、利益確定)

ファイルは `src/fx_trader/predict/execution.py` と `tests/predict/test_execution.py` を作ります。

```python
@dataclass(frozen=True)
class Plan:
    entry: str            # "market" か "limit"
    take_profit_atr: float  # 0は利益確定なし
    limit_minutes: int

def execute(series, position: int, direction: int, stop_width: float, atr: float,
            horizon_min: int, plan: Plan, costs: Costs) -> Trade | None
```

- `position` は合図の足(予測で使う最後の足)。成行は今の `backtest` と同じく、予測の時刻の1分後の足の始値で約定します。今の `backtest._trade` の決済と同じ結果になること。
- 指値は、予測の時刻の買い/売り側の有利な気配(買いは `close-spread/2`、売りは `close+spread/2`)に置きます。予測の時刻の1分後の足から `limit_minutes` 本のうち、買いは売値の安値 `low+spread/2` が指値より低い足、売りは買値の高値 `high-spread/2` が指値より高い足で約定します。約定しなければ `None` です。
- 指値の建ては、すべりなしで手数料だけを引きます。
- 利益確定は、建値から向きに `take_profit_atr × atr` 離れた指値です。約定の条件は建ての指値と同じで、届いた足で指値の価格で決済し、理由は `take_profit` です。
- 損切り、時間、全決済、欠け、系列の終わりは今の `backtest` と同じです。建てない時間帯も同じです。

テストは次のとおりです。

- [ ] `test_market_matches_backtest`: 同じ合図で `backtest.simulate` の1件と同じ値。
- [ ] `test_limit_needs_price_through`: 気配がちょうど指値の足では約定せず、1銭下を通った足で約定する。
- [ ] `test_limit_expires`: `limit_minutes` 本で通らなければ `None`。
- [ ] `test_limit_entry_has_no_spread_cost`: 値が戻って時間で決済した場合の損益が、成行より半スプレッド×2とすべりの分だけ良い。
- [ ] `test_take_profit_fills_at_limit`。
- [ ] `test_stop_wins_when_both_touched`。

## 作業2: 版に合図を保存する

学習(`predict/evaluate.py`)で、組ごとの版のフォルダに `signals.npz` を保存します。`registry.py` に `save_signals(root, version, arrays)` と `load_signals(root, version) -> dict[str, np.ndarray]` を置きます。

- 中身は、検証の期間の全部の行の次の値です。
  `ts_ms`(予測の時刻)、`direction`(-1、0、1。方式の判定の結果)、`ev`(方式の期待値)。
  `cost`(費用)、`stop_width`(損切りの幅)、`atr`(損切りの幅÷atr_multiple)、`hour`(日本時間の時)。
- 版の `meta` に `signals: true` と、検証の期間の最初と最後の時刻を加えます。
- 版の形式の番号は変えません。`signals.npz` がない版は、組み合わせの候補になりません。

テストは次のとおりです。

- [ ] `test_signals_are_saved_per_version`: 方式ごとの版に、方式の判定と同じ向きが保存される。
- [ ] `test_signal_times_match_features`: `ts_ms` が検証の行の予測の時刻と一致し、境目より前。
- [ ] `test_load_signals_rejects_outside_root`。

## 作業3: 口座の模擬と組み合わせの選択

ファイルは `src/fx_trader/predict/portfolio.py`、`tests/predict/test_portfolio.py`、`cli.py`(コマンド `portfolio --source <取得元のカンマ区切り>`)です。

```python
def candidates(store, root, source) -> list[Candidate]
    # 銘柄、時間幅、手法、方式ごとに最新の学習の、signalsを持つ版
def choose_options(candidate, series, select_mask, config) -> Options
    # 約定の方式、利益確定の幅、除く時間帯を選ぶ期間だけで決める
def simulate_account(chosen: Sequence[Chosen], prices: Mapping[str, Series],
                     start_ms, end_ms, config) -> AccountResult
def select(candidates, prices, config) -> dict   # 選ぶ期間で組み合わせを足していく
def run_portfolio(store, root, config, source, now_ms) -> dict  # 試行を1件記録する
```

- 価格は、取得元(`gmo_fx`)の買値と売値の1分足を読みます。期間は候補の検証の期間の和です。
- 選ぶ期間は、全候補の検証の期間の和の、前から `select_share` の時刻までです。残りが確かめる期間です。
- 版の候補: 選ぶ期間で、成行の決まった方式で模擬した1日の平均損益がプラスで、多数決の合計を上回る版。多数決の合図は学習の試行の値を使わず、保存した合図と同じ費用で計算できない場合は「多数決を上回る」を学習の試行の `criteria.beats_baseline` で代えます。
- 選択肢: 約定2通り×利益確定3通り。選ぶ期間の1日の平均損益が最大のもの。時間帯は、その選択肢で `hour_min_trades` 件以上かつ平均がマイナスの時を除く。
- 口座: 合図を時刻の順に処理します。数量は `min(予算×trade_risk_share ÷ (stop_width+cost), 予算×symbol_share ÷ price)` 相当の円の額です。同時の損失の見込みの合計は `open_risk_share`、グループの証拠金は `group_share`、使う証拠金の合計は予算までです。1銘柄に建玉1つ、反対の向きの合図は両方建てません。同じ時刻は `ev/cost` の大きい順です。日の確定損益が `-予算×daily_loss_share` 以下になったら、その日は新しく建てません。
- EUR/USDの損益は、決済の時刻以前の最新のUSD/JPYの終値で円に直します。
- 日ごとの成績は `metrics.daily_performance` を使い、日は取引日(日本時間7時)です。市場が開いた日の定義は今の学習と同じ(行が6時間分以上の日と決済日)にします。
- 選択: 候補の条件を満たす版から、目的(設計書の「目的の順序」)が最も良くなる版を1つずつ足し、良くならなければ止めます。
- 確かめる期間で1回模擬し、全体の基準(勝ちの日80%以上、区間の下限>0、最悪の日≥−予算×daily_loss_share)を判定します。
- 試行は `kind="portfolio"` で、選んだ版と選択肢、選ぶ期間と確かめる期間の成績、e、s、1日の取引数N、80%に必要なNの目安(`(0.84×s/e)^2`、eが0以下ならNone)、指値の約定の割合、試した条件の数を記録します。

テストは次のとおりです。

- [ ] `test_confirm_period_is_not_used_for_selection`: 確かめる期間の価格を変えても、選んだ版と選択肢が同じ。
- [ ] `test_daily_loss_stop`: 日の損失が上限に達した後は建てない。
- [ ] `test_one_position_per_symbol_and_opposites_skipped`。
- [ ] `test_risk_and_margin_limits`。
- [ ] `test_eur_usd_converted_with_past_rate`。
- [ ] `test_greedy_adds_until_no_improvement`。
- [ ] `test_criteria_on_confirm_period`。
- [ ] `test_portfolio_cli_records_trial`。

## 作業4: レポート

`predict/report.py` に「全体の判定」の節を加えます。設計書の「レポート」の項目を、選ぶ期間と確かめる期間に分けて表示します。80%に届かない場合は、足りない値(取引ごとの平均、ぶれ、1日の取引数と必要な取引数)を表示します。

- [ ] 銘柄ごとの段階（記録、研究、取引）と、次に進めない理由の表を表示します。
- [ ] `test_portfolio_section`、`test_portfolio_without_trials`、`test_symbol_stage_table`。

## 作業5: 銘柄の追加と取り込み

- [ ] コマンド `markets` を追加します。GMOコイン（FXと暗号資産）とbitFlyerの公開APIから、取り扱いの全銘柄を取得して表示します。
- [ ] 全銘柄を設定に加え、現在の価格の記録を始めます。bitFlyerの約定の履歴は直近31日だけのため、先に始めます。
- [ ] 過去の足を取り込み、`quality` で判定します。所要時間と保存容量を記録します。
- [ ] 通った銘柄を `config/predict.toml` の組に加えます。

## 作業6: 実データでの検証

- [ ] `gmo_fx` のFX 5銘柄、15分と60分を、全手法で学習します(共通キュー)。
- [ ] `portfolio --source gmo_fx` を実行し、レポートを確認します。
- [ ] 80%に届かない場合は、足りない値を利用者に報告し、基準は下げません。
- [ ] 最終確認は、利用者の了解を得てから、採用した組み合わせに1回だけ実行します。
