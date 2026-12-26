# ソースコードと文書の対応表

## 要約

- 目的: どのコードが、どの設計書・検証記録・テストに対応するかを1か所で引けるようにします。コードから設計を、設計からコードを、たどれます。
- 状態: 運用開始（2026-12-03）。`src/fx_trader` の最上位は、設計書で言及されたパスから自動で推定した行です（設計書が無い行は空欄で、触る作業のたびに埋めます）。`scripts` は今回の作業の分だけを載せています。
- 最終確認日: 2026-12-26
- 親ページ: [設計書の目次](README.md)
- 関連: [検証のポータル](verification/README.md)、[手法の信頼の軸](features/method-reliability-axes.md)

## 使い方

- コードを足したら、同じ作業で表に行を足します。設計書の「範囲と構成」にはコードのパスを、コードの先頭には設計書のパスを1行書きます。
- 検査: `.venv/Scripts/python.exe scripts/ops/check_code_doc_map.py`（表のパスの実在と、載っていない最上位を確かめる。`--strict` で載っていない最上位も失敗にする）。
- 行の候補の生成: 同じスクリプトに `--generate` を付けます。出力は目で見て貼ります。手で直した行を上書きしません。

## 対応表

| ソース | 役割 | 設計書 | 検証記録 | テスト |
| --- | --- | --- | --- | --- |
| `src/fx_trader/modes/criteria.py` | 昇格の基準C1〜C10の統計（HAC下限、年ごとの安定、破産確率、DSR、費用率、全体への効き目）と版ID。口座や登録台帳は読まない | [銘柄の昇格](features/symbol-promotion.md) | - | `tests/modes/test_modes_criteria.py` |
| `src/fx_trader/modes/promotion.py` | 銘柄の昇格と再開の判定。strict=Trueで設計書のC1〜C10を加える（承認の門）。再開は従来の条件 | [銘柄の昇格](features/symbol-promotion.md)、[運用モード](features/modes.md) | - | `tests/modes/test_modes_promotion.py`、`tests/modes/test_modes_manager.py` |
| `src/fx_trader/modes/promotion_ledger.py` | 昇格の登録台帳（1ファイル、JSON Lines）。版ID、試行の記録（C6）、確認期間の登録と一度だけの消費（C9）、版の日次の列（C3、SPA）の一度だけの登録。台帳が読めない時は欠損にする | [銘柄の昇格](features/symbol-promotion.md) | `runtime/runtime.py`（判定の元と確認期間の消費）、`runtime/app.py`（台帳の場所） | `tests/modes/test_promotion_ledger.py`、`tests/modes/test_frozen_series.py` |
| `src/fx_trader/trading/stage_a_discovery.py` | 集約方法を発見期間(CONFIRM_START前)だけで採点する。確認・保留の行は拒否 | [段階A 取引器](features/stage-a-trader.md) | - | `tests/trading/test_stage_a_discovery.py` |
| `src/fx_trader/trading/stage_a_trader.py`、`src/fx_trader/predict/accuracy_stage_a_store.py` | 段階Aの予想の保存（JSONL）と、保存した予想だけを受ける取引器。精度の表と円の表を分ける | [段階A 取引器](features/stage-a-trader.md) | [予想の精度の事前登録](verification/20261215-prediction-accuracy-preregistration.md) | `tests/trading/test_stage_a_trader.py`、`tests/predict/test_accuracy_stage_a_store.py` |
| `src/fx_trader/allocation/` |  | [2026-11-29-allocation](plans/2026-11-29-allocation.md) | | |
| `src/fx_trader/analysis/` | 手法の結果を、勝敗だけでなくあらゆる角度から分析する再利用部品。純粋関数とnumpyだけで作る | [analysis-toolkit](features/analysis-toolkit.md)、[commodity-tokens](features/commodity-tokens.md) | | |
| `src/fx_trader/backfill.py` | 過去データを、途中で止まっても抜けなく取り込む | [2026-11-27-data-collection](plans/2026-11-27-data-collection.md) | | |
| `src/fx_trader/bars.py` | 届いた気配から、買値と売値の1分足を作る | [2026-11-27-data-collection](plans/2026-11-27-data-collection.md) | | |
| `src/fx_trader/book.py` | 板の状態を保ち、板と約定を区切りごとの1行にまとめる | [market-microstructure](features/market-microstructure.md)、[2026-11-28-book-recording](plans/2026-11-28-book-recording.md) | | |
| `src/fx_trader/book_recorder.py` | 板と約定の配信を受け取り続け、区切りの行を保存する | [market-microstructure](features/market-microstructure.md)、[2026-11-28-book-recording](plans/2026-11-28-book-recording.md) | | |
| `src/fx_trader/book_storage.py` | 板と約定のまとめを、足とは別のSQLiteに保存する | [market-microstructure](features/market-microstructure.md)、[2026-11-28-book-recording](plans/2026-11-28-book-recording.md) | | |
| `src/fx_trader/cli.py` | コマンドの引数を読み、各処理を実行する | [analysis-toolkit](features/analysis-toolkit.md)、[2026-11-27-data-collection](plans/2026-11-27-data-collection.md) | | |
| `src/fx_trader/config.py` | 設定ファイル(TOML)を読み込み、値を検査する | [2026-11-27-data-collection](plans/2026-11-27-data-collection.md)、[2026-11-27-prediction](plans/2026-11-27-prediction.md) | | |
| `src/fx_trader/dbcheck.py` | 保存先のSQLiteが壊れていないか、読み取り専用で調べる |  | | |
| `src/fx_trader/discovery/` | 自動探索の規則と、3規則の判断・損益・強さ・保有中の経路 | [3規則の仮想取引](features/discovery-forward.md)、[自動探索の記録](features/discovery-log.md) | [再計算](verification/20261203-disc3-recompute.md)、[建て方](verification/20261203-disc3-variants.md)、[強さ](verification/20261203-disc3-strength.md) | `tests/discovery/` |
| `src/fx_trader/engine/` | 手元の全系列を横断して、関連と特徴を自動で大量に分析する『エンジン』。目録→特徴→走査→組み合わせ→検証の順に走る | [engine-design](features/engine-design.md) | | |
| `src/fx_trader/equities.py` | 株式とETFの銘柄、市場の取引所、取引先の名前を、設定から決める |  | | |
| `src/fx_trader/events/` |  | [event-calendar](features/event-calendar.md) | | |
| `src/fx_trader/external/` |  |  | | |
| `src/fx_trader/flows/` | 実需の時刻の流れ(時刻を決めて建てて閉じる取引)と、勝ち負けの分解です。""" | [requirements](requirements.md)、[fx-stage2-flows](features/fx-stage2-flows.md) | | |
| `src/fx_trader/freshness.py` | 記録が止まっていないかを、保存先の最後の時刻で調べる |  | | |
| `src/fx_trader/fxclock.py` | 為替の主要な市場の現地の時刻を、夏時間を入れて配列で速く求める |  | | |
| `src/fx_trader/groups/` | 資産のグループ分け(静的な分類・動的な分類・季節性・グループ特徴・階層の信頼度の貸し借り)の部品群 | [asset-groups](features/asset-groups.md) | | |
| `src/fx_trader/http.py` | 公開APIを、呼び出し間隔と再試行を守って取得する | [2026-11-27-data-collection](plans/2026-11-27-data-collection.md) | | |
| `src/fx_trader/integration/` | 手法×銘柄の流れの統合（重み・配分・信頼の軸） | [手法の信頼の軸](features/method-reliability-axes.md)、[統合の再設計](features/integration-redesign.md) | [3規則の配分](verification/20261203-disc3-integration.md)、[3,724流れの配分](verification/20261203-streams-integration.md) | `tests/integration/` |
| `src/fx_trader/leadlag/` | 海外の約定からGMOコインの証拠金の気配への先行遅行を、記録して模擬する | [lead-lag](features/lead-lag.md)、[20261202-173858-先行遅行](workflow/log/20261202-173858-先行遅行.md) | | |
| `src/fx_trader/ledger/` | 予測、取引、損益の記録と、正解率と損益の分析、レポートをまとめる |  | | |
| `src/fx_trader/live_bars.py` | 板の記録の処理が受信した約定から、記録中の約定の1分足を作って保存する | [market-microstructure](features/market-microstructure.md) | | |
| `src/fx_trader/live_check.py` | 1つの銘柄の、記録中の約定の足の確認の結果を表す |  | | |
| `src/fx_trader/locks.py` | 同じ処理が同時に2つ動かないようにする |  | | |
| `src/fx_trader/macro.py` | 外部市場の日足の系列の設定と、日足の確定の時刻を扱う |  | | |
| `src/fx_trader/macro_context/` |  |  | | |
| `src/fx_trader/market_hours.py` | 取得元ごとに、市場が開いている時刻かを判定する | [fx-pro-review](features/fx-pro-review.md)、[2026-11-27-data-collection](plans/2026-11-27-data-collection.md) | | |
| `src/fx_trader/models.py` | 取得元に依存しない共通のデータ型と、値の検査を定義する | [2026-11-27-data-collection](plans/2026-11-27-data-collection.md) | | |
| `src/fx_trader/modes/` |  | [2026-11-29-modes](plans/2026-11-29-modes.md)、[2026-11-29-status-screen](plans/2026-11-29-status-screen.md) | | |
| `src/fx_trader/paper/` | 記録中の価格で仮想取引を続ける部品。注文は送らない | [2026-11-29-virtual-trading](plans/2026-11-29-virtual-trading.md) | | |
| `src/fx_trader/predict/` | 価格の方向と値幅の予測と、過去データでの検証をまとめる | [carry-research](features/carry-research.md)、[fx-factors](features/fx-factors.md) | | |
| `src/fx_trader/probe.py` | 公開APIの銘柄名、応答の形、時刻の基準を実データで確かめる | [2026-11-27-data-collection](plans/2026-11-27-data-collection.md) | | |
| `src/fx_trader/quality.py` | 足の欠け、期間の不足、異常な値動きを調べる | [2026-11-27-data-collection](plans/2026-11-27-data-collection.md) | | |
| `src/fx_trader/reconcile.py` | 毎日の照合として、直近の足と約定を取り直し、レポートを作る | [2026-11-27-data-collection](plans/2026-11-27-data-collection.md) | | |
| `src/fx_trader/recorder.py` | 現在の気配を受け取り続け、気配と1分足を保存する | [2026-11-27-data-collection](plans/2026-11-27-data-collection.md) | | |
| `src/fx_trader/relative/` | 通貨・資産の相対値(強弱)を時間ごとに出す純粋関数の部品。通貨強弱の分解、三角の乖離、横断面(市場因子と固有の動き)、資 | [adoption-log](features/adoption-log.md)、[relative-value](features/relative-value.md) | | |
| `src/fx_trader/predict/cot.py` | CFTCの建玉の取得と組の値。物差しの版8では為替の行の列にする（不採用） | [予想の物差し](features/prediction-scoreboard.md) | `tests/predict/test_cot.py`、`tests/predict/test_scoreboard_cot.py` | [版8の記録](verification/20261225-predictor-cot.md) |
| `src/fx_trader/predict/context.py` | 他の通貨との関係と局面の列(物差しの版5)と、為替の行に足すBTCの列(版7)を、60分格子から作る | [予想の物差し](features/prediction-scoreboard.md) | `tests/predict/test_scoreboard_context.py`、`tests/predict/test_scoreboard_btc.py` | [版5の記録](verification/20261223-predictor-context.md)、[版7の記録](verification/20261224-predictor-btc.md) |
| `src/fx_trader/predict/regime_parts.py` | 局面の部品(日の局面、直前の変動の段階、暦と季節、VIXとS&P500の印)を、予想の入力の列にする(物差しの版10) | [版10の事前登録](features/prediction-scoreboard.md#版10の事前登録局面の部品をまとめて足す実行の前に固定) | `tests/predict/test_regime_parts.py` | [版10の記録](verification/20261226-scoreboard-v10-regime-parts.md) |
| `scripts/research/regime_parts_breakdown.py` | 版10の控えた予想を日の局面ごとに分ける | [予想の物差し](features/prediction-scoreboard.md) | なし | [版10の記録](verification/20261226-scoreboard-v10-regime-parts.md) |
| `src/fx_trader/predict/trend_duration.py` | 流れの向き・経過・速さを判断時点までの価格から出し、残りの長さとペースの継続を過去の似た流れから見積もる（評価の基準つき）。物差しの版9では `trend_columns` で為替の行の4列にする（未測定） | [流れの長さとペース](features/trend-duration.md)、[版9の事前登録](features/prediction-scoreboard.md#版9の事前登録為替の行に流れの長さとペース実行の前に固定) | `tests/predict/test_trend_duration.py`、`tests/predict/test_scoreboard_trend.py` | なし（実データ測定は版9の測定待ち） |
| `scripts/research/scoreboard_run.py`（関数 attach_trend、add_trend） | 版9の流れの列を、判断時点の値として為替の行へ付ける（1時間足の格子から作り、欠けはnanで行を落とさない） | [予想の物差し](features/prediction-scoreboard.md#版9の事前登録為替の行に流れの長さとペース実行の前に固定) | `tests/predict/test_scoreboard_trend.py` | 版9の記録は測定後に作成 |
| `scripts/research/trend_duration_run.py`、`config/trend_duration.toml`、`results/trend_duration/measure.json`、`results/trend_duration/measure_v2.json` | 流れの長さとペースの予想を実データ（2026-08-29より前）で測り、事前登録の合否を付ける | [流れの長さとペース](features/trend-duration.md) | [実データ測定](verification/20261224-trend-duration.md)、[経過の長さ版の基準](verification/20261224-trend-duration-agebase.md) | `tests/research/test_trend_duration_run.py` |
| `src/fx_trader/predict/trend_trade.py` | 流れの向きに乗る取引を判断時点までの情報だけで模擬する（次の足の始値で建て、基準で決めた本数で決済、円の費用の計算） | [流れの長さとペース](features/trend-duration.md#取引の模擬) | [取引の事前登録と結果](verification/20261224-trend-age-trade.md) | `tests/predict/test_trend_trade.py` |
| `src/fx_trader/predict/equity_units.py` | 株・ETFの分割の表（`config/equity_splits.json`）を読み、分割の前の日の最小数量を分割の比で求める | [株式とETF](features/equities.md) | [積立てて売る方式](verification/20261224-accumulate-sell.md)、[株・ETFの日足の取引](verification/20261224-trend-equity-daily.md) | `tests/test_equity_units.py`、`tests/predict/test_trend_equity_units.py` |
| `scripts/ops/fetch_equity_splits.py` | 対象銘柄の分割（chart API の events=split）を銘柄ごとに1回取り、`config/equity_splits.json` を書く | [株式とETF](features/equities.md) | [積立てて売る方式](verification/20261224-accumulate-sell.md) | - |
| `src/fx_trader/predict/trend_equity_trade.py` | 株・ETFの日足の取引を1口座（同時1銘柄・レバレッジなし）で模擬する（費用の門、帰無、買って持つだけ） | [流れの長さとペース](features/trend-duration.md#株etfの日足の取引) | [株・ETFの日足の取引](verification/20261224-trend-equity-daily.md) | `tests/predict/test_trend_equity_trade.py` |
| `scripts/research/trend_equity_daily_run.py` | 株・ETFの日足の取引（版1）の測定の実行口。日本と米国を別の口座で測り、合否を付けて結果を書く | [流れの長さとペース](features/trend-duration.md#株etfの日足の取引) | [株・ETFの日足の取引](verification/20261224-trend-equity-daily.md) | `tests/predict/test_trend_equity_trade.py` |
| `src/fx_trader/predict/accumulate_sell.py` | 積立てて売る方式を1銘柄の日足で模擬する（週・月の積立て、利益の目標・損切り、現金の繰り越し、日の損益） | [積立てて売る方式](features/accumulate-sell.md) | [積立てて売る方式](verification/20261224-accumulate-sell.md) | `tests/test_accumulate_sell.py` |
| `scripts/research/accumulate_sell_run.py` | 積立てて売る方式の測定の実行口。4市場を事前登録どおりに測り、比べる相手との差の下限で合否を付けて結果を書く | [積立てて売る方式](features/accumulate-sell.md) | [積立てて売る方式](verification/20261224-accumulate-sell.md) | `tests/test_accumulate_sell.py` |
| `src/fx_trader/predict/dipbuy_hold.py` | 押し目（直近N日の高値から D 下）で買い、利益の目標で全部売る方式を1銘柄の日足で模擬する。1分足から日足（寄・高・終）を作る | [押し目買いの版](features/accumulate-sell.md#押し目買いの版暗号資産の現物保有を長くする) | [押し目買いの版](verification/20261225-crypto-dip-hold.md) | `tests/test_dipbuy_hold.py` |
| `scripts/research/dipbuy_hold_run.py` | 押し目買いの版の測定の実行口。暗号資産12銘柄を事前登録どおりに測り、比べる相手との差の下限で合否を付け、開始日の窓を報告する | [押し目買いの版](features/accumulate-sell.md#押し目買いの版暗号資産の現物保有を長くする) | [押し目買いの版](verification/20261225-crypto-dip-hold.md) | `tests/test_dipbuy_hold.py` |
| `scripts/research/accumulate_starts_run.py` | 積立てて売る版の開始日チェックの実行口。毎月の開始日で365日の窓と末尾までの窓を、積立てのみ・一括と比べて勝ち割合・差の中央値・最悪値で判定する | [積立てて売る方式](features/accumulate-sell.md) | [開始日の偶然チェック](verification/20261224-accumulate-start-dates.md) | `tests/test_accumulate_starts.py` |
| `scripts/research/trend_age_trade_run.py`、`results/trend_duration/trade_v1.json` | 経過の長さで保有を決める取引を、費用の正本の後の円で測り、事前登録（config/trend_duration.toml の [trade]）の合否を付ける | [流れの長さとペース](features/trend-duration.md#取引の模擬) | [取引の事前登録と結果](verification/20261224-trend-age-trade.md) | なし（分析スクリプト。部品の試験で検査） |
| `scripts/research/trend_cost_gate_run.py`、`results/trend_duration/trade_v2.json` | 費用の門（期待の値幅が往復の費用を上回る時だけ建てる）を、費用の正本の後の円で測り、事前登録（config/trend_duration.toml の [trade_v2]）の合否を付ける。帰無は1週間ずらした取引 | [流れの長さとペース](features/trend-duration.md#取引の模擬) | [費用の門の事前登録と結果](verification/20261224-trend-cost-gate.md) | `tests/predict/test_trend_cost_gate.py`（部品の試験） |
| `scripts/research/trend_regime_gate_run.py`、`results/regime_gate/v1.json` | 版2の費用の門の取引を局面（6通り）で絞り、前半で選んだ局面を後半で、同じ件数の無作為抽出（帰無）と比べる。事前登録（config/regime_gate.toml）の合否を付ける | [流れの長さとペース](features/trend-duration.md#取引の模擬) | [局面で場面を絞る事前登録と結果](verification/20261224-regime-gate.md) | `tests/predict/test_regime_gate.py`（部品の試験） |
| `src/fx_trader/predict/regime_gate.py` | 局面の振り分け（決済が前半・建値が後半）、区画の選び、同じ件数の帰無、1時間足の格子への並べ直しと局面の表（既存の integration/regime.py を使う） | [局面で場面を絞る事前登録と結果](verification/20261224-regime-gate.md) | [局面で場面を絞る事前登録と結果](verification/20261224-regime-gate.md) | `tests/predict/test_regime_gate.py` |
| `src/fx_trader/predict/session_vol_gate.py` | 時間帯（UTC）と直前の変動の段階（判断の日より前の三分位）で区画を作り、前半で区画を選び後半の取引を返す（版2。版1の振り分け・帰無を再利用） | [時間帯と直前の変動で絞る事前登録と結果](verification/20261224-session-vol-gate.md) | [時間帯と直前の変動で絞る事前登録と結果](verification/20261224-session-vol-gate.md) | `tests/predict/test_session_vol_gate.py` |
| `scripts/research/session_vol_gate_run.py`、`results/session_vol_gate/v1.json` | 版2の費用の門の取引を時間帯と直前の変動で絞り、前半で選んだ区画を後半で、同じ件数の無作為抽出（帰無）と比べる。事前登録（config/session_vol_gate.toml）の合否を付ける | [流れの長さとペース](features/trend-duration.md#取引の模擬) | [時間帯と直前の変動で絞る事前登録と結果](verification/20261224-session-vol-gate.md) | `tests/predict/test_session_vol_gate.py` |
| `src/fx_trader/predict/macro.py`（関数 macro_matrix）、`scripts/research/scoreboard_run.py`（関数 add_macro） | 外部市場の日足の列を予測の時刻ごとに行へ付ける（物差しの版6、欠けはnanで行を落とさない） | [予想の物差し](features/prediction-scoreboard.md#版6の事前登録外部市場の日足実行の前に固定) | `tests/predict/test_scoreboard_macro.py` | [版6の記録](verification/20261223-predictor-macro.md) |
| `src/fx_trader/reports.py` | 品質の判定結果をCSVに出力する |  | | |
| `src/fx_trader/respawn.py` | 保存先の読み書きが壊れた記録を、新しいプロセスに入れ替える | [data-collection](features/data-collection.md) | | |
| `src/fx_trader/runtime/` |  | [2026-11-29-multi-accounts](plans/2026-11-29-multi-accounts.md)、[2026-11-29-runtime](plans/2026-11-29-runtime.md) | | |
| `src/fx_trader/services/` |  | [services-control](features/services-control.md) | | |
| `src/fx_trader/sources/` | 取得元ごとの応答を共通のデータ型へ変換する | [adoption-log](features/adoption-log.md)、[data-collection](features/data-collection.md) | | |
| `src/fx_trader/stats.py` | 時間帯ごとの値動きとスプレッドの統計を計算する | [2026-11-27-data-collection](plans/2026-11-27-data-collection.md) | | |
| `src/fx_trader/status/` | 状態の画面、一括承認、APIキーの保存先と登録の画面 | [status-screen](features/status-screen.md)、[accounts-and-execution](features/accounts-and-execution.md) | | `tests/status/` |
| `src/fx_trader/storage.py` | 価格データ、取り込みの状態、予測の試行の記録をSQLiteに保存する | [2026-11-27-data-collection](plans/2026-11-27-data-collection.md) | | |
| `src/fx_trader/strategies/` |  | [adoption-log](features/adoption-log.md)、[commodity-tokens](features/commodity-tokens.md) | | |
| `src/fx_trader/streams.py` | 起動の方法に関係なく、出力を日本語で残せるようにする |  | | |
| `src/fx_trader/brokers/` | 実際の業者の接続部品(GMOコインFX)。実注文は送らない | [gmo-fx-adapter](features/gmo-fx-adapter.md) | | `tests/brokers/` |
| `src/fx_trader/trading/` |  | [fx-pro-review](features/fx-pro-review.md)、[2026-11-29-accounts-and-risk](plans/2026-11-29-accounts-and-risk.md) | | |
| `scripts/ops/backup_stores.py` | 記録の保存先を別の物理ディスクへ写して確かめる。最後の控えの検査 | [データ収集の記録の控え](features/data-collection.md#記録の控え) | [初回の実測](verification/20261205-store-backup.md) | `tests/ops/test_backup_stores.py` |
| `.claude/hooks/prompt_cloud.py` | 「次」の入力に、一巡の指示と毎回の設計の手順を添える | [設計の毎回の手順](workflow/designer.md) | `tests/test_cloud_hooks.py` |
| `scripts/ops/engineering_review.py` | エンジニアリング分析で毎回見る検査をまとめて実行し、前回との違いを出す | [エンジニアリング分析の手順](workflow/engineering-review.md) | なし（運用の道具） | `tests/ops/test_engineering_review.py` |
| `scripts/sync_main.py` | 手元のmainを origin/main へ早送りし、ずれを警告する | [実装者間の作業共有](workflow/worklog.md) | なし（運用の道具） | `tests/test_sync_main_script.py` |
| `scripts/worklog.py`、`config/roles.toml` | 担当と領域の宣言、依頼、作業ログ、報告番号の確保 | [担当と連携の決まり](workflow/roles.md) | なし（運用の道具） | `tests/test_worklog_script.py` |
| `scripts/coord_inbox.py`、`.claude/settings.json` | 作業中のチャットへ、宛ての依頼・回答・重なりを入力のたびに届ける（UserPromptSubmit のフック） | [チャット間の届け方](workflow/roles.md#チャット間の届け方) | なし（運用の道具） | `tests/test_coord_inbox.py` |
| `scripts/ops/daily_forward.py` | 前向きの確認の毎日の入口(依存のグラフ、状態の保存) | [ハーネス・ループ・グラフ](ENGINEERING.md)、[3規則の仮想取引](features/discovery-forward.md) | [前向きの入力の不具合](verification/20261204-forward-inputs.md) | `tests/ops/test_daily_forward.py` |
| `src/fx_trader/runtime/dag.py` | 手順の依存の実行と引き継ぎの行 | [ハーネス・ループ・グラフ](ENGINEERING.md) | | `tests/runtime/test_dag.py` |
| `src/fx_trader/runtime/paper_account_trades.py` | `paper` の判定の口座の取引を読み、昇格の基準C7の2つ目の口座にする | [銘柄の昇格](features/symbol-promotion.md) | `runtime/runtime.py`（昇格の判定の元） | `tests/runtime/test_paper_account_trades.py` |
| `src/fx_trader/runtime/equity_daily_series.py` | 株・ETFの日足の予想の、日次の円の列（費用の後の円）を作る。規則は `scripts/research/equity_daily_run.py` と同じで、費用は `[equity_daily.markets.*]` から引く | [銘柄の昇格](features/symbol-promotion.md) | 利用者が実行（登録は `scripts/ops/promotion_register.py`） | `tests/runtime/test_equity_daily_series.py` |
| `src/fx_trader/predict/equity_symbol_series.py` | 株の版（trade_equity_daily）の規則のまま、銘柄ごとの日次の円の列を作る（`scripts/ops/promotion_series.py --equity` から使う）。判定できない銘柄は理由つきで返す。CSV（date,yen）と版の内容を新規に書く | [銘柄の昇格](features/symbol-promotion.md#株の日次の円の列銘柄ごと) | 利用者が実行（登録は `scripts/ops/promotion_register.py`） | `tests/runtime/test_equity_symbol_series.py` |
| `src/fx_trader/runtime/version_series.py`、`scripts/ops/promotion_series.py` | 版を固定した歩進検証の日次の列（費用の後の円）を作り、CSVに書く | [銘柄の昇格](features/symbol-promotion.md) | 利用者が実行（登録は `scripts/ops/promotion_register.py`） | `tests/predict/test_version_series.py` |
| `scripts/ops/check_research_rules.py` | 調査の決まりの静的検査と依存の向き | [ハーネス・ループ・グラフ](ENGINEERING.md) | | `tests/ops/test_check_research_rules.py` |
| `scripts/research/stats_gate.py` | 合否の決まりが結果より前に固定されたかと、検証記録の抜けの検査 | [統計分析の作業手順](workflow/statistician.md) | なし（手順の道具） | `tests/analysis/test_stats_gate.py` |
| `scripts/register-backup.ps1` | 記録の控えの定期実行の登録 | [データ収集の記録の控え](features/data-collection.md#記録の控え) | | |
| `scripts/register-daily-forward.ps1` | 毎日の前向きの確認の定期実行の登録 | [ハーネス・ループ・グラフ](ENGINEERING.md) | | |
| `scripts/research/disc3_forward_run.py` | 3規則の仮想取引と局面別の表 | [3規則の仮想取引](features/discovery-forward.md) | [再計算](verification/20261203-disc3-recompute.md)、[入力の不具合](verification/20261204-forward-inputs.md) | `tests/discovery/test_forward3.py` |
| `scripts/research/disc3_variants.py` | 3規則の建て方120通りの測定 | [3規則の仮想取引](features/discovery-forward.md) | [建て方](verification/20261203-disc3-variants.md) | `tests/discovery/test_forward3_path.py` |
| `scripts/research/disc3_conf.py` | 信号の強さが自信として使えるかの測定 | [3規則の仮想取引](features/discovery-forward.md) | [強さ](verification/20261203-disc3-strength.md) | `tests/discovery/test_forward3_path.py` |
| `scripts/research/bar_cost_breakeven.py` | 銘柄×足の値幅と往復費用から、損益分岐の的中率と仮定の円を出す | [費用の正本](features/canonical-cost.md) | [足ごとの損益分岐](verification/20261223-bar-cost-breakeven.md) | `tests/analysis/test_bar_cost_breakeven.py` |
| `scripts/research/bar_cost_methods.py` | 仮の予想に取引の方法を当てて、費用の後の円を比べる | [費用の正本](features/canonical-cost.md) | [取引の方法の比較](verification/20261223-bar-cost-methods.md) | `tests/analysis/test_bar_cost_methods.py` |
| `scripts/research/confidence_calibration.py` | 保存予想の自信を過去の結果だけで較正し、費用の後の円の変化を測る | [費用の正本](features/canonical-cost.md) | [自信の較正](verification/20261223-confidence-calibration.md) | `tests/analysis/test_confidence_calibration.py` |
| `scripts/research/forced_flows_run.py` | FXの強制フロー5本で倍率20倍を使えるかの測定（道筋3、コアは `src/fx_trader/flows/forced.py`、固定は `config/forced_flows.toml`） | [円の式を変える道筋](features/yen-equation-levers.md) | [強制フローと20倍](verification/20261203-forced-flows.md) | `tests/flows/test_forced.py` |
| `scripts/research/limit_capacity_run.py` | 規則4の指値版の容量曲線と厚い日ゲートの測定（コアは `src/fx_trader/integration/limit_fill.py`） | [容量と建玉](features/sizing-and-capacity.md#実測3b-指値版の容量曲線と厚い日ゲート2026-12-03事前に固定p1p2) | [指値版とゲート](verification/20261203-limit-capacity.md) | `tests/integration/test_limit_fill.py` |
| `scripts/research/disc3_forward_judge.py`、`src/fx_trader/discovery/forward_judge.py` | 局面の仮説を前向きの取引だけで判定（事前固定の基準） | [3規則の仮想取引](features/discovery-forward.md) | [局面別](verification/20261203-disc3-regime-by-symbol.md) | `tests/discovery/test_forward_judge.py` |
| `src/fx_trader/discovery/forward_judge_v2.py`、`config/disc3_judge_v2.toml`、`src/fx_trader/analysis/judge_null.py`、`scripts/research/disc3_judge_null.py`、`config/disc3_judge_null.toml` | 局面の判定の版2（120日で1回）と、毎日見る時の誤りの合格の模擬 | [3規則の仮想取引](features/discovery-forward.md#前向きの判定) | [見直しの検証](verification/20261211-forward-judge-peeking.md) | `tests/discovery/test_forward_judge_v2.py` |
| `scripts/research/disc3_yen.py` | 3規則を元手10万円の円で評価（建玉の上限、破産確率） | [3規則の仮想取引](features/discovery-forward.md) | [円](verification/20261204-disc3-yen.md) | なし（分析スクリプト。レビューで検査） |
| `scripts/research/disc3_yen_sensitivity.py` | 3規則の費用の感度（往復1〜4bp）と、資産に対して建玉を割合固定した複利の版 | [3規則の仮想取引](features/discovery-forward.md) | [費用と複利](verification/20261204-yen-cost-and-compounding.md) | なし（分析スクリプト） |
| `scripts/research/disc3_margin_alloc.py` | 3規則を正本の費用（手数料+スプレッド）で測り直し、固定と空き証拠金の建て方を前半・後半で比べる | [円の天井の統合設計](features/yen-ceiling-architecture.md) | [正本の費用と証拠金](verification/20261204-disc3-margin-alloc.md) | なし（分析スクリプト。R16の再現で検査） |
| `src/fx_trader/costs/canonical.py`、`config/cost_model.toml` | 往復の費用(手数料・価格差・滑り・持ち越し)の正本 | [費用の正本](features/canonical-cost.md) | [3規則の再採点](verification/20261204-disc3-canonical-cost.md) | `tests/costs/test_canonical.py` |
| `scripts/research/spread_profile_gmo_leverage.py`、`config/spread_profile_gmo_leverage.toml` | 気配の記録から銘柄×日本時間の時の価格差の表を作る | [費用の正本](features/canonical-cost.md) | [3規則の再採点](verification/20261204-disc3-canonical-cost.md) | `tests/costs/test_canonical.py` |
| `scripts/research/disc3_canonical_rescore.py` | 3規則を費用の正本で測り直し、負けを分解する | [費用の正本](features/canonical-cost.md) | [3規則の再採点](verification/20261204-disc3-canonical-cost.md) | なし(分析スクリプト。前の2つの値の再現で検査) |
| `scripts/research/xlag_canonical_rescore.py`、`config/xlag_canonical.toml` | 先行遅行を費用の正本で測り直し、建玉の探索をする | [費用の正本](features/canonical-cost.md) | [先行遅行の再採点](verification/20261204-xlag-canonical.md) | `tests/analysis/test_xlag_canonical.py` |
| `scripts/research/xlag_forward_timing.py` | 先行遅行の前向き確認の所要時間を区分ごとに測る | [取引所間の価格差](features/cross-venue-lag.md) | [所要時間の内訳](verification/20261205-xlag-forward-runtime.md) | |
| `src/fx_trader/flows/daycache.py` | 終わった日の計算結果を保存し、材料が同じなら使い回す | [取引所間の価格差](features/cross-venue-lag.md) | [保存の確認](verification/20261205-xlag-forward-daycache.md) | `tests/flows/test_daycache.py` |
| `scripts/research/r37_xlag_capital.py` | 先行遅行の取引を元手10万円の円と費用と同時の建玉へ分解する | [R37](reports/r37-xlag-capital-slots.md) | [建玉の本数の分解](verification/20261205-xlag-capital-slots.md) | `tests/flows/test_r37_capital.py` |
| `scripts/research/r38_xrp_rebound_audit.py`、`scripts/research/r38_xrp_rebound_concentration.py`、`scripts/research/r38_xrp_dayshift_null.py`、`config/r38_xrp_rebound_audit.toml` | 急落後の反発の合図を、後の足を消す検査と次の約定の値で監査する | [急落後の反発](features/capitulation-leadlag.md) | [監査の記録](verification/20261205-xrp-rebound-audit.md) | `tests/predict/test_r38_audit.py` |
| `scripts/research/flow_xlag_forward_run.py`、`scripts/research/r31_forward_exit.py`、`config/xlag_forward_addendum.toml`、`src/fx_trader/flows/xlag.py` の返し待ちの関数 | 先行遅行を記録した気配で前向きに確かめる。返しを捨てず、費用の正本の手数料を引く | [取引所間の価格差](features/cross-venue-lag.md#前向きの測り方) | [前向きの測り方の偏り](verification/20261205-r31-forward-exit.md) | - |
| `scripts/research/risk_budget_like_r30.py` | R30と同じ倍率で配分器の仮想の口座を並べる（探索） | [R34](reports/r34-allocator-vs-fixed.md) | [未検証の一斉の検証](verification/20261205-unverified-sweep.md) | `tests/allocation/test_risk_budget_like_r30.py` |
| `scripts/research/stream_money_table.py`、`config/stream_money_table.toml` | 全部の流れを費用の正本と元手10万円の1表にする | [費用の正本](features/canonical-cost.md) | [流れの円の1表](verification/20261205-stream-money-table.md) | `tests/analysis/test_stream_money_table.py` |
| `src/fx_trader/predict/carry_leverage.py`、`scripts/research/r29_carry_leverage.py`、`scripts/research/r29_sensitivity.py`、`config/r29_carry_leverage.toml` | 倍率をかけたキャリーの複利、ロスカット、1年の分布を測る | [スワップとキャリー](features/fx-swaps.md) | [キャリーの倍率](verification/20261205-carry-leverage.md) | `tests/predict/test_carry_leverage.py` |
| `scripts/research/r30_one_account.py`、`config/r30_one_account.toml` | キャリーと決済日の流れを外国為替FXの1口座で同時に持った円を測る | [円の天井の統合設計](features/yen-ceiling-architecture.md) | [1口座の記録](verification/20261205-one-account.md) | なし（研究の測定。R27の関数を使う） |
| `scripts/research/holding_fx_account_run.py`、`src/fx_trader/predict/holding_fx.py`、`config/holding_fx_account.toml` | 持つ分と為替の口座を分けた円・落ち込み・証拠金を測る | [持つ分と為替の口座](features/holding-plus-fx-account.md) | [版1の記録](verification/20261226-holding-plus-fx.md) | `tests/predict/test_holding_fx.py` |
| `scripts/research/r32_gotobi_execution.py`、`config/r32_gotobi_execution.toml` | 決済日の仲値の売りが、建てと返しの遅れ、分の中の不利な約定にどれだけ耐えるかを円で測る | [時刻が決まった流れ](features/flow-windows.md#決済日の仲値の戻り) | [約定の感度の記録](verification/20261205-gotobi-execution.md) | `tests/test_r32_gotobi_execution.py` |
| `scripts/research/r33_spread_in_fills.py`、`config/r33_spread_in_fills.toml`、`config/r33_spread_in_fills_confirm.toml` | 公開約定の価格を直前の気配と突き合わせ、価格差が入っているかを判定する | [費用の正本](features/canonical-cost.md#約定価格から作った値) | [価格差の突き合わせの記録](verification/20261205-spread-in-fills.md) | `tests/test_r33_spread_in_fills.py` |
| `scripts/research/r41_fx_quote_check.py`、`config/r41_fx_quote_check.toml` | 外国為替FXの費用の表を受け取った気配と1分足で突き合わせ、建てる時刻の費用を円で測る | [費用の正本](features/canonical-cost.md) | [気配の突き合わせの記録](verification/20261205-fx-quote-check.md) | `tests/predict/test_r41_fx_quote_check.py` |
| `scripts/research/r46_fx_cost_period.py`、`config/r46_fx_cost_period.toml` | 外国為替FXの費用の表の期間を替えて、ペソ円キャリーと1口座の円を測り直す | [費用の正本](features/canonical-cost.md#外国為替fxの費用) | [表の期間の記録](verification/20261206-fx-cost-period.md) | `tests/predict/test_r46_fx_cost_period.py` |
| `src/fx_trader/flows/settlement_null.py`、`scripts/research/settlement_null_run.py`、`config/settlement_null.toml` | 決まった時刻の売買の、近くの設定の格子と暦の帰無（R43） | [時刻の決まった流れ](features/flow-windows.md) | [近くの設定と暦の帰無の記録](verification/20261205-settlement-null.md) | `tests/flows/test_settlement_null.py` |
| `src/fx_trader/flows/expiry.py`、`scripts/research/expiry_flow_run.py`、`scripts/research/expiry_flow_decompose.py`、`config/expiry_flow.toml` | 暗号資産の金曜の満期の時刻の前後の固定した3版と暦の帰無（R49） | [満期の時刻の前後](features/expiry-flow.md) | [満期の測定の記録](verification/20261206-expiry-flow.md) | `tests/flows/test_expiry.py` |
| `src/fx_trader/flows/currency_resid.py`、`scripts/research/fw3_resid_run.py`、`config/fw3_resid.toml` | 為替の通貨の強弱の残りの戻りの固定した3版（R56、FW3） | [通貨の強弱の残り](features/currency-resid.md) | [通貨の強弱の残りの測定の記録](verification/20261207-currency-resid.md) | `tests/flows/test_currency_resid.py`、`tests/flows/test_fw3_resid_run.py` |
| `src/fx_trader/flows/settle_early.py`、`scripts/research/settle_early_run.py`、`config/settle_early.toml` | 決済日の売りを早く建てる版の、固定した件数で1回の判定と力（R47） | [時刻の決まった流れ](features/flow-windows.md) | [早く建てる版の記録](verification/20261206-settle-early.md) | `tests/flows/test_settle_early.py` |
| `src/fx_trader/flows/settle_cost.py`、`scripts/ops/settle_cost_judge.py`、`config/settle_cost_interim.toml` | 決済日の前向き40回の執行の費用の中間判定（区間の模擬は`scripts/research/settle_cost_interval_sim.py`） | [円の天井の設計](features/yen-ceiling-architecture.md) | [区間の記録](verification/20261206-settle-cost-interval.md) | `tests/flows/test_settle_cost.py` |
| `scripts/ops/exit_crash_probe.py`、`tests/conftest.py` | テストの終了時の強制終了の場所を記録 | [検査の手順](ENGINEERING.md) | 検証記録はまだありません | `tests/ops/test_exit_crash_probe.py` |
| `scripts/research/spread_profile_gmo_fx_bars.py`、`config/spread_profile_gmo_fx_jst.toml` | GMOの1分足の買値と売値から、外国為替FXの日本時間の時ごとの価格差の表を作る | [費用の正本](features/canonical-cost.md) | [流れの円の1表](verification/20261205-stream-money-table.md) | `tests/costs/test_canonical.py` |
| `src/fx_trader/allocation/cards.py`、`src/fx_trader/allocation/budget.py`、`scripts/research/risk_budget_run.py`、`config/risk_budget.toml` | 流れのカードを作り、日のリスク予算の中で建玉を決めて円で測る | [配分器](features/risk-budget-allocator.md) | [配分器の測定](verification/20261205-risk-budget.md) | `tests/allocation/test_risk_budget_script.py`、`tests/allocation/test_cards.py`、`tests/allocation/test_budget.py` |
| `scripts/ops/allocator_forward.py`、`scripts/research/allocator_forward_power.py`、`scripts/research/r36_pair_power.py`、`config/allocator_forward.toml` | 配分器の仮想の口座を前向きに積み上げ、判定の力を計算する | [配分器の前向き記録](features/allocator-forward.md) | [判定の力](verification/20261205-allocator-forward.md) | `tests/ops/test_allocator_forward.py`、`tests/ops/test_allocator_forward_power.py`、`tests/ops/test_r36_pair_power.py` |
| `src/fx_trader/discovery/yen_sim.py`、`scripts/research/disc3_yen_compound.py` | 資本に応じて建てる円の模擬（上限、手数料、最小注文） | [3規則の仮想取引](features/discovery-forward.md) | [複利](verification/20261204-disc3-yen-compound.md) | `tests/discovery/test_yen_sim.py` |
| `src/fx_trader/discovery/breakdown.py`、`scripts/research/disc3_yen_decompose.py` | 円の模擬の年ごとの成績を規則・費用・建て方に分解し、直前の同時数で割合を決める版を測る | [3規則の仮想取引](features/discovery-forward.md) | [分解](verification/20261204-disc3-yen-2026.md) | `tests/discovery/test_breakdown.py`、`tests/discovery/test_yen_sim.py` |
| `scripts/research/audit_stats_run.py`、`src/fx_trader/analysis/audit.py` | 主要な結論の統計監査（試した数、必要な日数、費用の置き換え、毎日見る判定の動作特性） | [統計・数値分析の手法](features/statistical-methods.md) | [統計の監査](verification/20261204-statistics-audit.md) | `tests/analysis/test_audit.py` |
| `scripts/research/dsr_breakeven_run.py`、`scripts/research/combine_all.py` | DSRの呼び出し元の監査(試行数の分岐点、束の数え方) | [統計・数値分析の手法](features/statistical-methods.md) | [DSRの監査](verification/20261204-dsr-callers.md) | - |
| `scripts/research/candidate_robustness_run.py`、`config/candidate_robustness.toml` | 残った2候補の選びの割引、要る観測の数、元手10万円の円 | [統計・数値分析の手法](features/statistical-methods.md) | [2候補の選びの割引](verification/20261205-candidate-robustness.md) | `tests/analysis/test_candidate_robustness.py` |
| `scripts/research/combine_earnings_run.py` | 流れの束の円と、日をずらした対照 | [多数の手法の束ね直し](features/multi-method-portfolio.md) | [R23](reports/r23-bundle-assumption-dependence.md) | - |
| `scripts/research/multi_tf_scan.py`、`scripts/research/multi_tf_regime.py`、`scripts/research/multi_tf_hold.py`、`scripts/research/multi_tf_candidate_regime.py`、`scripts/research/multi_tf_holdout.py` | 多時間足・多表現の関係探索（第1段〜第2d段）。遷移表、循環シフトの帰無、局面分割、保有期間、候補の保留1回読み | [多時間足・多表現の関係探索](features/multi-timeframe-relations.md) | [2026-12-14の記録](verification/20261214-multi-tf-scan-stage1.md) | `tests/research/test_multi_tf_scan.py`、`tests/research/test_multi_tf_regime.py`、`tests/research/test_multi_tf_hold.py`、`tests/research/test_multi_tf_candidate_regime.py`、`tests/research/test_multi_tf_holdout.py` |
| `scripts/research/disc3_integrate.py` | 3規則の軸による配分の歩進測定 | [手法の信頼の軸](features/method-reliability-axes.md) | [3規則の配分](verification/20261203-disc3-integration.md) | `tests/integration/test_reliability_axes.py` |
| `src/fx_trader/integration/metrics_features.py`、`scripts/research/metrics_gross_run.py`、`config/metrics_gross.toml` | 先物の建玉・上位トレーダー比・買い売りの量比・資金調達率から判断時刻の特徴を作り、3規則の費用の前の値との関係を二段の検定と円で測る（[R53](reports/r53-metrics-gross.md)） | [手法の信頼の軸](features/method-reliability-axes.md#判断の記録への入力) | [先物の指標と費用の前の値](verification/20261206-metrics-gross.md) | `tests/integration/test_metrics_features.py` |
| `config/scoreboard_h1440.toml`、`scripts/research/scoreboard_run.py` | 予想の時間幅を1日にした比較（money_interval、updates_doc）。日の損益の95%区間を出し、別の設定は設計書の表を上書きしない（[R54](reports/r54-horizon-1d.md)） | [予想の物差し](features/prediction-scoreboard.md#時間幅を1日にした比較実行の前に固定) | [時間幅1日](verification/20261206-horizon-1d.md) | `tests/predict/test_scoreboard_horizon.py` |
| `src/fx_trader/integration/judge_integrator.py`、`scripts/research/judge_integrator_run.py`、`config/judge_integrator.toml` | 判断単位の記録を、信頼の軸と局面と費用で1件ずつ選ぶ統合器を歩進で判定する（[R52](reports/r52-judge-integrator.md)） | [手法の信頼の軸](features/method-reliability-axes.md#判断単位の統合器) | [判断単位の統合器](verification/20261206-judge-integrator.md) | `tests/integration/test_judge_integrator.py` |
| `scripts/research/rank_persist_run.py` | 流れの直近の順位が翌日に残るかの測定（コアは `src/fx_trader/integration/persistence.py`） | [手法の信頼の軸](features/method-reliability-axes.md) | [順位の持続](verification/20261204-rank-persistence.md) | `tests/integration/test_persistence.py` |
| `scripts/research/rank_equity_run.py` | 順位の上位へ資金を寄せた成績の測定（コアは `src/fx_trader/integration/allocation_growth.py`） | [手法の信頼の軸](features/method-reliability-axes.md) | [R19](reports/r19-rank-allocation-growth.md) | `tests/integration/test_allocation_growth.py` |
| `scripts/research/streams_integrate.py` | 多数の流れの軸による配分の歩進測定 | [手法の信頼の軸](features/method-reliability-axes.md) | [3,724流れの配分](verification/20261203-streams-integration.md) | `tests/integration/test_reliability_axes.py`、`tests/integration/test_streams_integrate_paths.py` |
| `src/fx_trader/integration/admissibility.py` | 統合と順位の入力にしてよい流れの台帳 | [流れの台帳](features/stream-admissibility.md) | [建玉の重なりの確認](verification/20261205-stream-sizing.md) | `tests/integration/test_admissibility.py` |
| `src/fx_trader/integration/stream_reverse.py`、`scripts/research/ml_eqidx_reverse_run.py` | 作る処理がない流れの建玉の逆読み | [流れの逆読み](features/stream-reverse.md) | [株価指数の模型の流れ](verification/20261205-ml-eqidx-reverse.md) | `tests/integration/test_stream_reverse.py` |
| `scripts/research/ml_fx_monday_run.py` | 為替の順位の模型の流れの作り直しと月曜の分解 | [流れの逆読み](features/stream-reverse.md) | [為替の順位の模型の流れ](verification/20261205-ml-fx-monday.md) | `tests/integration/test_stream_reverse.py` |
| `src/fx_trader/integration/stream_cost.py`、`scripts/research/regime_cost_split_run.py` | 続く流れの円を費用の前と費用に分ける | [局面別の配分](features/regime-allocation.md) | [前向きの合否](verification/20261205-regime-forwardable.md) | `tests/integration/test_stream_cost.py` |
| `src/fx_trader/integration/stream_extension.py`、`scripts/research/flow_extension_run.py`、`scripts/research/flow_extension_cost_run.py` | 打ち切られた流れの延長の照合と、後の期間の円 | [流れの延長](features/stream-extension.md) | [打ち切られた流れの後の期間](verification/20261205-flow-extension.md) | `tests/integration/test_stream_extension.py` |
| `src/fx_trader/flows/carry_gates.py`、`scripts/research/r42_carry_regime.py`、`config/r42_carry_regime.toml` | キャリーを局面で持たない規則と、決済日の大きさの傾けを円で測る。1口座の直近の窓、稼ぎの元の分解、過去の窓の中の位置、付与の実績との比べも出す（[R48](reports/r48-account-earnings.md)） | [メキシコペソ円のキャリー](features/fx-swaps.md) | [キャリーと決済日の局面分け](verification/20261205-carry-regime.md)、[1口座の稼ぎの分解](verification/20261206-account-earnings.md) | `tests/flows/test_carry_gates.py` |
| `scripts/research/carry_volsize.py`、`config/carry_volsize.toml` | ペソ円キャリーの建玉を変動の逆数にする版の測定 | [R58](reports/r58-carry-volsize.md) | `tests/flows/test_carry_volsize.py` |
| `src/fx_trader/flows/trend_venue.py`、`scripts/research/trend_venue_run.py`、`config/trend_venue.toml` | 暗号資産の日足の順張り3規則を、GMOの現物とレバレッジの形と費用で円にして判定する（[R50](reports/r50-trend-venue.md)） | [暗号資産の日足の順張り](features/trend-venue.md) | [順張りの検証](verification/20261206-trend-venue.md) | `tests/flows/test_trend_venue.py` |
| `src/fx_trader/predict/capitulation_forward.py`、`scripts/research/xrp_forward_run.py`、`scripts/research/xrp_forward_power.py`、`scripts/research/xrp_forward_cost_yen.py`、`config/xrp_forward.toml` | 急落後の反発（XRP）の固定した模型の前向き記録と、判定の力（R44） | [急落後の反発](features/capitulation-leadlag.md) | [前向き記録の固定の記録](verification/20261205-xrp-forward.md) | `tests/predict/test_capitulation_forward.py` |
| `src/fx_trader/flows/settle_sizing.py`、`scripts/research/settle_sizing_run.py`、`config/settle_sizing.toml` | 決済日の建玉を前の日までの揺れで決める版と、日の種類の分解（R45） | [時刻の決まった流れ](features/flow-windows.md) | [決済日の建玉を揺れで決める版](verification/20261205-settle-sizing.md) | `tests/flows/test_settle_sizing.py` |
| `scripts/research/pool_yen_summary.py` | 版ごとの固定の建玉の円と帰無の要約 | [流れの台帳](features/stream-admissibility.md) | [建玉の重なりの確認](verification/20261205-stream-sizing.md) | （なし） |
| `src/fx_trader/integration/alloc_timing.py`、`scripts/research/alloc_timing_run.py`、`scripts/research/alloc_timing_checks.py`、`config/alloc_timing.toml` | 配分の時期の力を、相関と稼働を保つ帰無と円で測る | [手法の信頼の軸](features/method-reliability-axes.md#測定の結論) | [配分の時期の力](verification/20261205-allocation-timing.md) | `tests/integration/test_alloc_timing.py` |
| `src/fx_trader/integration/regime_alloc.py` | 局面別の配分の重みと帰無 | [局面別の配分](features/regime-allocation.md) | [局面別の配分](verification/20261205-regime-allocation.md) | `tests/integration/test_regime_alloc.py` |
| `scripts/research/regime_neighbors_run.py`、`scripts/research/regime_cells_run.py` | 合格した版の周辺の設定の確認と、束×局面の上乗せの持ち越し | [局面別の配分](features/regime-allocation.md) | [局面別の配分](verification/20261205-regime-allocation.md) | `tests/integration/test_regime_cells.py`、`tests/integration/test_regime_alloc.py` |
| `scripts/research/regime_label_compare.py` | 欠けの閾値の旧版と因果版の局面の列の比較 | [局面別の配分](features/regime-allocation.md) | [欠けの閾値の因果版化](verification/20261224-regime-causal-default.md) | （なし） |
| `scripts/research/regime_alloc_run.py` | 局面別の配分の測定 | [局面別の配分](features/regime-allocation.md) | [局面別の配分](verification/20261205-regime-allocation.md) | `tests/integration/test_regime_alloc.py`、`tests/integration/test_regime_bundle_table.py` |
| `src/fx_trader/integration/regime_attrib.py`、`scripts/research/regime_attrib_run.py` | 配分の版と基準の円の差を束と局面へ分ける | [局面別の配分](features/regime-allocation.md) | [局面別の配分](verification/20261205-regime-allocation.md) | `tests/integration/test_regime_attrib.py` |
| `scripts/research/stream_exposure_screen.py` | 流れの建玉の重なりの洗い出し | [流れの台帳](features/stream-admissibility.md) | [建玉の重なりの確認](verification/20261205-stream-sizing.md) | （なし） |
| `scripts/research/newc_xl_residual_run.py`、`src/fx_trader/integration/residual_scale.py` | XRPの流れに残る揺れの原因 | [流れの台帳](features/stream-admissibility.md) | [建玉の重なりの確認](verification/20261205-stream-sizing.md) | `tests/integration/test_residual_scale.py` |
| `scripts/research/repair_split_streams.py` | 分割の欠陥がある保存済みの流れの差し替え（取り込みは `src/fx_trader/sources/yahoo.py`） | [株式とETF](features/equities.md) | [分割の修正](verification/20261204-split-repair.md) | `tests/integration/test_stream_data.py`、`tests/test_yahoo.py` |
| `scripts/research/macro_axes.py` | 外部要因が向き・荒さ・値幅・連動に効くかの多軸の測定 | [継続的な調整](features/continuous-adjustment.md) | [外部要因の多軸](verification/20261203-macro-axes.md) | |
| `scripts/research/macro_factory.py` | 外部要因と価格の状態の661指標を8軸で測る（帰無の循環ずらしつき） | [継続的な調整](features/continuous-adjustment.md) | [661指標の多軸](verification/20261203-macro-factory.md) | |
| `scripts/research/r51_monday_report.py` | 週明けの行の判定の予想から、元手10万円の円と分解を作る | [予想の物差し](features/prediction-scoreboard.md) | [週明けの行](verification/20261206-monday-rows.md) | `tests/predict/test_monday_rows.py` |
| `scripts/research/scoreboard_seeds.py` | 版の採否が学習の乱数の種で揺れるかの測定と、種の組ごとの採否 | [予想の物差し](features/prediction-scoreboard.md) | [週明けの行](verification/20261206-monday-rows.md) | `tests/predict/test_scoreboard_seeds.py` |
| `src/fx_trader/evolve/units.py` | 判断の単位の表。規則の建て候補を、正本の費用の後の円にそろえる。結果の列は特徴に使わない | [遺伝的な専門家](features/evolved-experts.md) | [判断の単位の表](verification/20261206-units-table.md) | `tests/evolve/test_units.py` |
| `src/fx_trader/evolve/regime.py` | 局面の記述子(時間帯、曜日、荒さ)と、判断の時刻より前に確定した行だけを学ぶ分割 | [遺伝的な専門家](features/evolved-experts.md) | [判断の単位の表](verification/20261206-units-table.md) | `tests/evolve/test_regime.py` |
| `src/fx_trader/predict/ensemble.py` | 版4の部品。種の予想の平均と、学習の道具の固定の確認 | [予想の物差し](features/prediction-scoreboard.md) | [週明けの行](verification/20261206-monday-rows.md) | `tests/predict/test_scoreboard_ensemble.py` |
| `scripts/research/macro_gate.py` | 予想した値幅の三分位で価格だけの信号を分ける | [継続的な調整](features/continuous-adjustment.md) | [661指標の多軸](verification/20261203-macro-factory.md) | |
| `scripts/research/macro_size.py` | 予想した荒さで建玉を変えた版を一定の建玉と比べる | [継続的な調整](features/continuous-adjustment.md) | [荒さの予想と建玉](verification/20261203-macro-size.md) | |
| `scripts/research/macro_intraday.py` | 1時間足の逆張り・順張りを荒さの予想の三分位で分けて測る | [継続的な調整](features/continuous-adjustment.md) | [荒さの予想と1時間足](verification/20261203-macro-intraday.md) | |
| `scripts/research/macro_rules_gate.py` | 暗号資産の3規則の取引を荒さの予想の三分位で分けて測る | [継続的な調整](features/continuous-adjustment.md) | [荒さの予想と3規則](verification/20261203-macro-rules-gate.md) | |
| `scripts/research/source_check.py` | FXCMとGMOコインFXの1時間収益の一致を確かめる | [継続的な調整](features/continuous-adjustment.md) | [測定のデータ元](features/continuous-adjustment.md) | |
| `scripts/research/tri_check.py` | 三角関係の残差の戻りが実行可能な価格で取れるかを確かめる | [継続的な調整](features/continuous-adjustment.md) | [三角関係の残差](features/continuous-adjustment.md) | |
| `scripts/research/stream_cluster.py` | 流れの日損益の表と、相関による束ね | [手法の信頼の軸](features/method-reliability-axes.md) | [3,724流れの配分](verification/20261203-streams-integration.md) | |
| `scripts/ops/gmo_order_latency.py` | 約定しない指値の発注と取消の往復時間の測定（実行は利用者） | [注文往復の測定](features/order-latency.md) | [道具のレビュー](verification/20261203-latency-tool-review.md) | `tests/ops/test_gmo_order_latency.py` |
| `scripts/ops/check_code_doc_map.py` | このコード対応表の生成と検査 | [コード対応表](code-map.md) | | `tests/ops/test_check_code_doc_map.py` |
| `scripts/research/r17_growth_frontier.py` | 日次損益から、推定誤差・建玉の滑り・倍率を入れた1年後の分布を測る | [R17](reports/r17-growth-frontier.md) | [記録](verification/20261204-r17-growth-frontier.md) | |
| `scripts/research/r18_concentration.py` | 先行遅行の稼ぎの、BCH・大きい日・遅れ・返しの待ちへの依存を測る | [R18](reports/r18-lag-concentration.md) | [記録](verification/20261204-r18-lag-concentration.md) | `tests/analysis/test_r18_concentration.py` |
| `scripts/research/r18_exit_split.py` | 取引表との行の照合と、返しの待ち別・捨てた合図の分解 | [R18](reports/r18-lag-concentration.md) | [記録](verification/20261204-r18-lag-concentration.md) | |
| `scripts/research/core_satellite_starts_run.py`（関数 window_core、measure_market） | 核と衛星の開始日チェック。毎月1日の開始日・365日の窓で、9版と一括の差を判定する（先読みなし） | [核と衛星](features/core-satellite.md#開始日の偶然チェック版1事前登録) | `tests/test_core_satellite_starts.py` | [検証記録](verification/20261225-core-satellite-starts.md) |
