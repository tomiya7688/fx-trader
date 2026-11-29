# 株式の予測への接続の実装計画

> **実装担当向け:** `superpowers:subagent-driven-development` で、作業を順に実装します。各作業はテストを先に書きます。

## 要約

- 目的: 株式とETF（取得元 `yahoo`）を、予測の流れ（学習、検証、合図の保存、仮想口座の模擬）に接続します。[株式とETFの実装計画](2026-11-29-equities.md)の「残す範囲」が元です。
- 状態: 実施中。予測の流れへの接続、品質の基準の取得元別の設定、参考の学習、円換算、費用の取引先名、取引の適格性は実装済みです。常駐の運転（`runtime`）と仮想取引の注文は残しです。
- 最終確認日: 2026-11-29
- 設計: [株式とETF](../features/equities.md)、[データ収集](../features/data-collection.md#必要なデータ提案)

利用者の指示（2026-11-29）は次のとおりです。

- (a) 1分足は730日そろっていなくても、参考として使ってよい。分足は量が多いので、日数が短くても足りる。
- (b) 暴落でもない限り、1分ごとには取引しない。株式は15分以上の時間幅、予測の間隔は5分以上で扱う。
- (c) 費用が高すぎる株は、統計と記録は取るが、取引の対象からは除外する。除外の理由は、予算、1回の損失、粒度で表示する。除外の判定は、見直しの周期ごとにやり直す。

## できる範囲と残す範囲

| 項目 | 状態 | 内容 |
| --- | --- | --- |
| 品質の基準の取得元別の設定 | 完了 | `config.quality`、`quality_standard`。yahooは20日、欠け3% |
| 参考の学習 | 完了 | 基準未満でも学習し、試行の `reference` と `quality` に残す。版の情報にも残す。レポートの試行の表に「品質」の列 |
| 規則を `SessionRule` にする | 完了 | features、labels、evaluate、backtest、execution、portfolio、registry、orchestrate、compare。FXと暗号資産の結果は同じ |
| 取引先名と費用 | 完了 | `trading_venue`、`one_way_cost_rate`、`rate_of`。evaluate、registry、portfolio、compareの手数料の引き方 |
| 最小数量 | 完了 | portfolioの `lot_for` を取引先名で引く。日本100株、米国1株 |
| 米国株の円換算 | 完了 | `gmo_fx` のUSD/JPYの中値。為替費用は手数料に足す |
| 取引の適格性 | 完了 | `predict.eligibility.judge`、`portfolio.equity_eligibility`。組み合わせの候補から除く。配分の見直しは `ineligible_of` で受ける。`trading/risk` の `size_order` に `min_units` |
| 合成の株式の価格の統合テスト | 完了 | `tests/predict/test_equity_pipeline.py`。学習、合図の保存、予測、組み合わせの試行、除外 |
| 実データの読み込みの確認 | 完了 | 下の「実データの確認」 |
| 5分足を使った補助 | 残す | 日足と5分足は、取得と保存までです |
| 常駐の運転への接続 | 残す | `runtime` と `trading/virtual`、`trading/risk` の `no_entry`、`next_close_all`、`trading_day` は、FXと暗号資産の規則のままです。株式の仮想取引の注文は、この計画の外です |
| 配分の見直しの呼び出し | 残す | `review_if_due` が受ける `ineligible_of` を、常駐側と `allocation` コマンドが現在の価格で呼ぶ結線は、常駐側の実装で行います |
| 最終確認（`final-check`）の株式での実運用 | 一部 | 版の情報から規則と費用を作り、約定の足を全部そろっているものとして確認します。実データでの確認は、期間が貯まってから行います |

## 構成

| 部品 | 責務 |
| --- | --- |
| `equities.trading_venue` | 取得元と銘柄から、費用、最小数量、規則を決める取引先名を返す（yahooは `venue_of`） |
| `predict/sessions.rule_of` | 取得元と銘柄から `SessionRule` を返す。FXと暗号資産は `FX_CRYPTO_RULE` |
| `SessionRule` | `stop_basis_min`、`min_day_bars`、`open_day_min` を足した |
| `predict/series.load_equity_series` | 約定の足に、価格に対する割合のスプレッドを付けて読む |
| `predict/config` | `periods`、`assumed_spread_rates`、`min_units`、`rate_of`、`periods_for` |
| `config.quality`、`quality_standard` | 取得元別の品質の基準 |
| `quality.assess` | `known_first_ms`（途中からの足で、期間の不足を判定する） |
| `predict/eligibility` | `judge`、`exclusion_text` |
| `predict/portfolio` | `Candidate.rule`、`Candidate.reference`、`Candidate.trade_venue`、`equity_eligibility`、状態 `excluded` の行 |
| `allocation` | `Entry.reason`、`decide_review` の `ineligible`、`review_if_due` の `ineligible_of` |
| `trading/risk` | `SizeInput.min_units`、理由 `granularity`、株の区分 `equity` |

## 判断の記録

| 番号 | 論点 | 判断 |
| --- | --- | --- |
| 1 | 規則の渡し方 | `rule: SessionRule = FX_CRYPTO_RULE` を、関数の最後の引数に足す。既定が従来のFXと暗号資産の規則なので、既存の呼び出しと結果は変わらない。株式は、取引所の表（`exchanges`）を、データ側の設定から作って渡す。ないのに株式の版を使うと、`取引所の指定がありません` で失敗する |
| 2 | 参考の判定の基準 | 取得元自身の基準（yahooは20日と3%）に届かなければ参考。FXと暗号資産は従来の基準（730日と1%）で判定し、届かなければ同じく参考の印が付く（学習は従来も止めていなかった）。判定できない取得元（`fxcm`）は印をNoneにする |
| 3 | 日数の置き換え | yahooは `[periods.yahoo]` で学習、補正、検証、最終確認の日数を置き換える。20日の基準に収まる合計18日 |
| 4 | スプレッド | 買値と売値の記録がないため、割合を設定に置く。実データが貯まったら、約定の値動きから見直す |
| 5 | 米国株の円換算 | 案A（`gmo_fx` のUSD/JPY）。案Bは取得先が増える。案Cは為替の損益を落とす |
| 6 | 口座の日 | 口座の模擬の日は、FXと同じ日本時間7時の区切りにする。日本と米国の立会は、1日に収まる。学習の日ごとの成績は、市場の日（現地の日付）を使う |
| 7 | 昼休みをまたぐ建玉 | 足の欠け（`gap`）として、昼休み明けの最初の足の始値で決済する。保守的です |
| 8 | 損切りの足 | 株式は、時間幅と60分の小さい方。240分の足は、全部の分がそろわない |
| 9 | 取引の適格性 | 株（取引所のある版）だけに適用する。判定は、1単位が予算（証拠金の上限）に収まるか、1単位の損失が1回の損失の上限に収まるか、建てられる単位数が `min_units` 以上かの順 |
| 10 | 適格性の判定の時点 | 組み合わせの試行は、読み込んだ価格の最後。見直しは、呼び出し側の現在の価格。判定を保存せず、毎回やり直す |
| 11 | 株の区分 | `_market_class` に `equity` を足した。現物でレバレッジ1、売りは建てない。設定の `research_leverage` に区分は足さず、ないものは1として扱う |

## 作業

1. 設計書と計画書を書き、目次を更新する。
2. テストを先に書く（FXと暗号資産の同じ値、株式の規則、設定、品質と参考、適格性、統合）。
3. `sessions`、`config`、`quality`、`series` を実装する。
4. features、labels、backtest、execution、evaluate、registry、orchestrate、compare、portfolio を、規則を使う形にする。
5. 取引の適格性と、配分の見直し、レポートを実装する。
6. 実データの読み込みを1回だけ確認する。

## 全体の条件

- テストは `data/` とネットワークを使いません。実データの確認だけ、`data/` を読み取り専用で開きます。
- FXと暗号資産の挙動は変えません。置き換えの前の値を、`tests/predict/test_session_wiring.py` に残し、置き換えた後の値と比べます。
- コメントは日本語のJSON風コメントを宣言の直前に書きます。
- 確認は、`.venv/bin/python` で `-m ruff format --check .`、`-m ruff check .`、`-m pytest -p no:cacheprovider` を実行し、どれも終了コード0にします。

## 実データの確認

2026-11-29に、`data/fx_trader.sqlite3` を読み取り専用（`mode=ro`）で開き、読み込みだけを確認しました。書き込みと、`Store` の初期化（スキーマの作成）は行っていません。

- 取得元 `yahoo` の足は、0件でした。この保存先には、まだ株式の1分足が記録されていません（`distinct source` は `fxcm` と `gmo_fx` だけ）。そのため、実データでの品質の判定と特徴の作成は確認できていません。
- 空の保存先に対して `load_equity_series` を呼ぶと、長さ0の系列を返し、例外になりません。
- 米国株の円換算に使う `gmo_fx` のUSD/JPYは、読み込めました（直近の1時間で61本、最後は日本時間2026-11-28 05:59、終値159.5655）。
- 株式の1分足が貯まったら、`python -m fx_trader quality` で、20日の基準と欠け3%の判定を確かめます。そのうえで、`train --source yahoo` を実行します。

## 見つかった制約

| 制約 | 内容 | 対処 |
| --- | --- | --- |
| 時間幅240分 | 立会が短く、特徴がそろう午後の時刻には、全決済まで4時間が残らない。日本、米国とも予想する時刻がない | 学習は「特徴を作れる予測の時刻がありません」で失敗として記録する。株式の標準の時間幅は15、60、当日の終わり |
| 15分の間隔 | 指標に、全部の分がそろった15分の足が34本必要。1日の足が26本（米国）、23本（日本）なので、間隔15分では特徴を作れない | 設定 `[source_step_minutes.yahoo]` で、60分、240分、当日の終わりの間隔を5分にする（株式の間隔は5分以上） |
| 昼休み | 昼休みをまたぐ60分と、正解の区間は抜けのある区間として作らない | 日本株の午後の13時半以降の時刻が、特徴の中心になる。建玉が昼休みをまたぐ場合は `gap` で決済する |
| 日数 | 参考の学習は、日数が短く、分割が少ない | `[periods.yahoo]` を、貯まった日数に応じて見直す |
