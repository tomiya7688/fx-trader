# Issue #2〜#12 要求の項目別監査 (読み取り専用、2026-12-03)

判定: 済 / 部分 / 未 / 不能。証拠は実在を開いて確認したものだけ。`docs/features/issue-response-map.md`(2026-12-02)は一部が古く、その記述は鵜呑みにしていない(#11は同表が「仮想取引は未」だが、実装・テストが実在)。

## #2 予測精度の改善：執行条件と学習ラベルを一致させる
| # | 要求 | 判定 | 証拠 | 残り |
| --- | --- | --- | --- | --- |
| 1 | 基準版・設定・評価行・データ版を凍結 | 部分 | config/scoreboard.toml、results/scoreboard/champion.json(版v3_pooled) | 新ラベル比較用の凍結なし |
| 2 | 予測生成/注文可能時点/約定/決済の時刻・価格を突合し、符号・古い価格・欠損・費用二重計上を監査 | 未 | 該当する監査スクリプト/結果なし。next.md 項目4が未着手と明記 | 全部 |
| 3 | 終値方向ラベルと、注文可能価格起点の買い/売り別の費用後損益ラベルを同一行で比較 | 未 | predict/labels.py は終値方向+barrier_labelsのみ。買い/売り別費用後ラベルなし | 全部 |
| 4 | TP/SL/期限の先着(トリプルバリア)を教師値に | 部分 | predict/labels.py:barrier_labels(上下の壁のみ。TPと期限の別管理なし)、tests/predict/test_barrier_labels.py(3テスト)、config label_barrier 既定0 | 採否の比較結果なし |
| 5 | 最大有利/不利変動、到達時間を別の教師値に | 未 | labels.py に該当なし。scripts/research/excursion_study.py は研究用(教師値化なし。推測) | 教師値化 |
| 6 | OHLC内の先着不明は保守側/不明、可能ならティックで確認 | 部分 | barrier_labels は同足で両方届けば終値差(保守側ではなく中立)。ティック確認なし | 保守側/不明扱い、ティック確認 |
| 7 | ラベル確定前に学習に入れない | 部分 | labels.py:_label_end、test_barrier_does_not_look_past_label_end | 学習行全体の漏れ検査テストは未確認 |
| 8 | 買い/売り/見送り別の条件付き純損益分布・期待値・下方分位 | 部分 | integration/expected_profit_eval.py:trade_level_study、integration-redesign.md §9.1(GBDT下方25%分位)。ただし対象は暗号の先行遅行取引であってFX予測行ではない | 買い/売り別の分布、FX予測行への適用 |
| 9 | 分位点回帰・Ridge/ElasticNet・ロジスティック・GBDT・既存TCNを同じ行で比較 | 部分 | 上記§9.1表にRidge・GBDT・分位あり。TCNと同一行の比較なし(issue-response-map自身が認める) | TCN・ElasticNet・ロジスティック |
| 10 | 銘柄/期間/時間帯別の誤差、Brier skill、ECE、傾き、選択率別精度、期待損益較正 | 部分 | predict/calibration.py:ece,slope、predict/error_decomp.py:slice_table,calibration_deciles,confidence_decile_table | Brier skill、時間帯別、コスト前後の劣化の一括表 |
| 11 | 高自信の誤りの主因(特徴/ラベル/較正/執行)の検証 | 部分 | docs/features/prediction.md 「60分予測の外れの分解」(暗号・為替) | 執行起因の切り分け |
| 12 | 重複ラベル排除・境界除外、半減期を内側歩進で選び90/180/365日併記 | 部分 | predict/timeweight.py、predict/splits.py、integration/metrics.py:recent_windows(90/180/365) | 内側歩進の半減期選択の予測側確認 |
| 13 | 完了: 同一評価行で既存版/新ラベル/直接学習/単純基準/見送りを比較 | 未 | 該当比較の結果なし | 全部 |
| 14 | 完了: 円損益・日勝率・費用感度・稼働日と全取引可能日の区別 | 部分 | integration/metrics.py:daily_metrics(abstain_days) | 上記比較に対して未実施 |
| 15 | 完了: 未来情報/足内順序/費用/欠損/日境界のテスト | 部分 | tests/predict/test_barrier_labels.py、test_execution.py(足内順序) | 新ラベル比較用の漏れテスト |
| 16 | 完了: 提案書に仮説・データ・検証・効果・状態、resultsに再現手順と採否理由 | 部分 | docs/features/proposals.md FW5 が「未検証」で登録 | 効果・採否理由 |
クローズ可否: いいえ(核の「同一行での新ラベル比較」「買い/売り別分布」が未実施で、next.md項目4も未着手)。

## #3 新しい為替の勝ち筋：実需・政策サプライズ・オプション・通貨固有因子
| # | 要求 | 判定 | 証拠 | 残り |
| --- | --- | --- | --- | --- |
| 1 | 東京仲値・ロンドンフィックス前後の共通/円固有成分 | 部分 | flows/windows.py、results/flows/flow_windows.json、docs/features/flow-windows.md(仲値の戻りは前向き確認中。ロンドンは弱い)。ドル共通/円固有の分解は未確認 | 共通/円固有の成分分解 |
| 2 | 月末・四半期末・決算期・両国の休日・営業日繰越 | 部分 | flows/calendar.py(gotobi_mask、各国休日)、flow-windows.md 暦の表 | 休日×実需の交互作用の事前登録(grep上なし) |
| 3 | 輸出入・海外配当/償還の代理変数 | 不能 | 公表時点付き代理が得られる場合のみ(Issue本文)。データ不在。未確認 | データ確認の記録 |
| 4 | 公表実績−市場予想の標準化サプライズ、OIS/先物/利回り変化の分離 | 未 | src/ に surprise 実装なし。docs/reports/r3-daily-macro.md が「Issue #3の…はまだ」と明記 | 全部(予想値データの有無も未確認) |
| 5 | 声明の前回差分、期待反応と初動の差が後続を説明するか | 未 | 同上 | 全部 |
| 6 | オプション(IV期間構造、RR、BF、IV−実現差)と利用条件確認 | 不能 | データ無/有料(proposals.md「データが無いか有料」151〜158)。実装なし | 無料の公開履歴の確認記録 |
| 7 | CFTC建玉(公表遅れ反映) | 部分 | predict/cot.py(報告日=火曜からの遅れ定数、JPY/EUR/GBP/AUD)、tests/predict/test_cot.py | 特徴としての効果測定(FW1は未検証) |
| 8 | 国の構造(対外純資産・経常収支等)を低頻度特徴に | 未 | macro_context/country.py は大型株収益の先行遅行走査で別物。tips-catalog.md 131〜140は項目のみ | 全部 |
| 9 | 通貨固有因子(識別制約つきWLS、共通要因除去の残差) | 未 | proposals.md FW3「未検証」。実装なし | 全部 |
| 10 | 市場参加者(業者個人ポジション、スキュー、スクイーズ) | 未 | proposals.md FW1「未検証」 | 全部 |
| 11 | 検証契約: 目録に出所・期間・公表時点・利用条件・欠損を追加 | 部分 | docs/features/datasets.md(出所・期間・頻度のみ) | 公表時点・利用条件・欠損の列 |
| 12 | 一次選別・試行群補正・逐次評価・90/180/365・費用/遅延感度・placebo・別提供元再現 | 部分 | flows/ と integration/gating.py:shift_placebo、metrics.recent_windows(新仮説自体は未検証のため適用対象が未成立) | 新仮説への適用 |
| 13 | 日シャープ0.1以上目安・補完性・低変動日の成績 | 未 | 新仮説の結果なし | 全部 |
| 14 | 提案書に仮説・データ・検証・効果・状態、成功/失敗を登録簿に | 部分 | proposals.md FW1〜FW5と外部案仕分け表 | 効果の記入 |
クローズ可否: いいえ(要求6系統のうち未検証が過半、サプライズ・オプション・国構造・通貨固有は未着手)。

## #4 統合器の改善：日勝率80%に必要な独立性・見送り・期待損益の較正
| # | 要求 | 判定 | 証拠 | 残り |
| --- | --- | --- | --- | --- |
| 1 | 日損益の平均・分散・共分散、負け日の同時発生、低/高ボラ別相関を逐次推定 | 部分 | analysis/portfolio_stats.py:ledoit_wolf_cov,effective_n_corr,effective_number_of_bets | 裾の依存・負け日同時発生率・ボラ別相関の逐次推定(grep上なし) |
| 2 | S√(n/(1+(n−1)ρ))と正規近似0.84、実日勝率、ブロック再標本区間を別に測る | 済 | portfolio_stats.py:streams_needed_for_win_rate(式をコメントに明記)、daily_win_rate_theory、integration/metrics.py:block_bootstrap_win、tests/analysis/test_stat_portfolio_stats.py:test_win_rate_theory | なし |
| 3 | P18 Ridge/P21較正を基準に期待損益・下方分位メタモデル、縮小推定、階層較正、変化点、実現変動・セミバリアンス・ジャンプ・自己相関 | 部分 | integration-redesign.md §9.1(3q下方25%分位、5.17倍)、integration/gating.py:meta_label_gate、day_prob.py:walk_forward_calibrate、metrics.extended_metrics(autocorr1、sortino) | 変化点検出、ジャンプ、既存場面特徴とのアブレーション |
| 4 | 同資金・上限・費用で単体/等配分/既存統合/縮小共分散/条件付き統合を比較 | 部分 | results/review/integration_methods_comparison_fee2bp.txt(select/ewma/ctx/multi/hier/pool/meta)。縮小共分散配分の行は未確認 | 縮小共分散配分の比較行 |
| 5 | 重み・半減期の選択に未来を使わない | 部分 | gating.py:walk_forward_gate、expected_profit_eval.py:quarterly_refit(推測を含む。全経路は未確認) | 全経路のテスト |
| 6 | 同一口座・同一商品の反対注文の相殺可能分だけ費用削減を評価 | 未 | integration/positions.py等にgrep該当なし | 実装と評価 |
| 7 | 稼働日勝率と全取引可能日の勝/負/0円日数、カバレッジ、総円損益、最悪日、CVaR、資金拘束 | 部分 | metrics.py:daily_metrics(days、abstain_days、worst_bp、max_dd_bp)、extended_metrics(cvar5_bp)。評価の梯子(evaluation-ladder.md)は設計のみで未接続 | 勝/負/0円日数の標準出力、資金拘束 |
| 8 | 同カバレッジのランダムゲート・既存固定ゲート・較正ゲート比較、事後最適は診断上限のみ | 済 | integration/gating.py:random_gate,shifted_gate,shift_placebo、gate_factory.py:placebo_summary、docs/features/gated-streams.md(技量=ランダムとの差 前半+0.37・後半-0.13bp) | なし |
| 9 | 完了: 90/180/365・試行数補正・期待値/日勝率/リスク/較正を併記 | 部分 | metrics.recent_windows、gating.bh_fdr、expected_profit_eval.calibration_summary | 1表への併記(統合表では区間つき日勝率・最悪・DDまで) |
| 10 | 完了: 80%目標維持、費用後期待値が悪化する案は採用しない、未到達なら原因報告 | 済 | proposals.md ゲート工場の結論「日勝率80%に近い構成は無い(最良77.8%は場面なし上位5本追従)」、stream-integration.md | なし |
| 11 | 完了: 全期間探索・逐次評価・前向きペーパーを区別 | 部分 | integration-redesign.md §9.2(前向きは2026-12-02以降で未実施と明記) | 前向き結果 |
クローズ可否: いいえ(相殺評価・変化点・縮小共分散行・前向きペーパーが未完)。

## #5 約定・検証の改善：優位が消える原因を費用・遅延・多重探索から特定
| # | 要求 | 判定 | 証拠 | 残り |
| --- | --- | --- | --- | --- |
| 1 | 仮説ID・データ版・コード版・パラメータ・学習/評価期間・費用・試行群IDを揃える | 部分 | results/ideas_runs.jsonl のキー=exp,date,data,metrics,summary,extra,spec_hash のみ | コード版、費用設定、試行群ID(#12に引継ぎ) |
| 2 | DSR/FDR等の既存実装を再利用・監査し、依存試行群・選択バイアス・PBO前提を記録 | 部分 | analysis/inference_overfit.py、integration/gating.py:bh_fdr、results/flows/xlag_ev_overfit*.json、docs/reports/r5-overfit-test.md | 前提の記録の監査 |
| 3 | 粗利→Bid/Ask→手数料/持越し→遅延→滑り/市場影響→未約定の段階比較、損益分岐の最大費用・遅延 | 部分 | results/flows/xlag_latency.json(lat0..lat800のtotal_bp)、flows/stage2.py:test_signal_trades_decomposes_costs、docs/reports/r11-latency-spread.md | 市場影響・未約定の段階、損益分岐値の明示、予測の流れへの適用 |
| 4 | 暗号と店頭FXを分ける、気配なし期間は近似と明記 | 部分 | gmo_symbols.toml(暗号/FX別手数料)、docs/reports/r8-fee-correction.md | 近似明記の確認 |
| 5 | 注文後markout(1/5/30/60秒)、約定率、部分約定、逆選択、半減時間、指値失効 | 部分 | markoutは strategies/mm_sim.py と scripts/research/mm_lib.py(板貼りのみ)。P25メイカーは逆選択で却下 | 先行遅行・予測への適用、部分約定 |
| 6 | 既存ペーパー・板記録で遅延・欠損・実効スプレッドを実測 | 部分 | scripts/ops/measure_latency.py、results/flows/latency_probe.json(GMO暗号中央値10.6ms、Binance19.6ms)、book_recorder | 実効スプレッド、ペーパー経由の遅延 |
| 7 | 固定候補と基準を同時にシャドー評価、凍結日と変更履歴 | 部分 | config/xlag_candidate_v2.toml(frozen=2026-12-02)、flow_xlag_forward*.toml。results/flows/forward.jsonl は0行 | 前向き結果 |
| 8 | 敗因を分類 | 部分 | docs/reports/r7-integration-decompose.md | 分類表の網羅 |
| 9 | P18/P44等の組合せを事前固定して比較、低頻度戦略の標本不足は未判定 | 未 | P84等の前向き未実施。事前固定の組合せ比較結果なし | 全部 |
| 10 | 完了: 費用後期待値・日勝率と区間・90/180/365・稼働率・円損益・DD/CVaR・較正を同一データで比較 | 部分 | metrics.py(block_bootstrap_win、recent_windows、cvar5_bp) | 同一データでの1表 |
| 11 | 完了: 未来価格/古い価格/欠損/足内順序/約定可能性/日境界の回帰テスト | 部分 | tests/predict/test_execution.py、tests/flows/test_xlag.py、tests/paper/test_runner.py(test_slow_prediction_never_fills_a_known_price) | 約定可能性の網羅は未確認 |
| 12 | 完了: 提案書に採否理由とデータ不足を登録、実資金・有料購入なし | 部分 | docs/features/proposals.md、idea-registry.md | 採否理由の完備 |
クローズ可否: いいえ(markout・段階比較の一部・前向き・事前固定組合せが未了)。

## #6 [P0] 学習・検証・運用間の価格と特徴量の整合性検査
| # | 要求 | 判定 | 証拠 | 残り |
| --- | --- | --- | --- | --- |
| 1 | 約定足と気配中値(prefer_quotes)を同一時刻・銘柄で測定 | 未 | predict/series.py:load_series(prefer_quotes)の実装のみ。差分測定結果なし。roadmap.md「過去データの模擬と学習の入力の違い」は未測定と読める | 差分表 |
| 2 | quote_tail・記録中足と確定足の差 | 部分 | src/fx_trader/live_check.py(記録中足と確定足の銘柄別合否)、tests/test_live_check.py、test_quote_tail_is_stored_and_kept_out_of_the_judge_account | 費用後損益への影響の数値 |
| 3 | ATR・損切り幅、平滑化指標の40日起点差 | 部分 | docs/features/prediction.md:172「vol_ratioは40日前より古い行を作らない」(対策のみ) | 起点差の測定 |
| 4 | FXCM学習/GMO入力の差 | 未 | prediction.md「2社の価格の差を記録します」(設計文のみ)。結果なし | 測定 |
| 5 | TCN fp16/fp32を同一条件で比較 | 未 | prediction.md「評価指標をfp32と実機で比べていない」と明記 | 比較 |
| 6 | 価格選択と時刻基準(HistData UTC-5等)の正本を明確化し設定とコードの不一致を修正 | 未 | sources/histdata.py:_EST固定、roadmap.md「時刻の基準の置き場所」が未決と明記 | 決定と修正 |
| 7 | 暗号の直前足補完と建玉禁止、FX週末・欠損 | 部分 | virtual-trading.md「気配の足を含む入力の扱い」、paper/test_runner.py:test_closed_market_and_missing_bars_are_day_states | 補完の影響測定 |
| 8 | 完了: 差分表、費用後損益・拒否理由への影響 | 未 | なし | 全部 |
| 9 | 完了: JST7時境界・3:30決済を含む回帰テスト | 部分 | tests/paper、tests/predict/test_execution.py(境界の網羅は未確認) | 差分に紐づくテスト |
| 10 | 完了: 採否理由をresultsに保存 | 未 | なし | 全部 |
クローズ可否: いいえ(差分測定と正本の決定が未着手)。

## #7 [P0] 公式取引条件・費用・数量・丸め規則の監査
| # | 要求 | 判定 | 証拠 | 残り |
| --- | --- | --- | --- | --- |
| 1 | 暗号レバレッジ手数料(適用日・商品・口座種別付き) | 済 | config/gmo_symbols.toml(14銘柄 fee_oneway_bp、checked=2026-12-02、BTC/ETH/BCH/LTC/XRP=0、他3bp)、docs/reports/r8-fee-correction.md | 公式資料のURL/適用日の原文転記は未確認 |
| 2 | BCH/LTC現物の確認 | 部分 | integration-redesign.md「GMO現物のみ…後回し」。現物手数料の公式根拠なし | 現物の根拠 |
| 3 | 一部FX最小数量の不一致 | 部分 | config/predict.toml lot_sizes gmo_fx="*"=100(銘柄別の公式最小数量は未確認) | 21組の公式最小数量との照合 |
| 4 | FX手数料の公式一致 | 済 | gmo_symbols.toml fx_fee_oneway_bp(21組0.2bp)、fx-pro-review.md D7「対応済み」、テストあり | なし |
| 5 | predict/backtest.py・portfolio.pyとpaperの浮動小数/10進数差を同一取引列で測定 | 未 | roadmap.md「金額の計算の型」が食い違いとして未解決。測定結果なし | 同一取引列での差 |
| 6 | 業者の丸め・数量刻み・費用計上規則の統一 | 部分 | paper/account.py(Decimal、ROUND_FLOOR)、test_paper_exit_matches_backtest | 統一と境界値テスト |
| 7 | money_groupsの追加円ペア漏れと上限適用 | 未 | config/predict.toml:126 money_groups は4ペアのみ。roadmap.md が未解決と明記 | 確認と修正 |
| 8 | 完了: 修正前後の損益差 | 部分 | r8-fee-correction.md(手数料の効果は記述、損益差の数値は未確認) | 数値 |
| 9 | 完了: 境界値テスト、仮想口座とバックテストの照合 | 部分 | tests/paper/test_account.py:test_paper_exit_matches_backtest、tests/integration/test_expected_profit.py:test_symbol_of_and_per_trade_cost | 境界値(最小数量・刻み)テスト |
クローズ可否: いいえ(丸め差の測定、money_groups、FX最小数量の公式照合が未了)。

## #8 [P1] 収集済み未使用データの予測能力検証
| # | 要求 | 判定 | 証拠 | 残り |
| --- | --- | --- | --- | --- |
| 1 | 板の既存記録を棚卸し・特徴化 | 未 | docs/features/market-microstructure.md「予想への利用はまだです」 | 全部 |
| 2 | 資金調達率・建玉の特徴を既存モデルと歩進比較 | 済 | docs/reports/r2-ext-derivatives-loses.md(入れた版が最も負けた。原因は未確定と明記) | 負けの原因 |
| 3 | データ量・欠損・公表遅れの記録 | 部分 | data-collection.md(取得範囲)。公表遅れの表は未確認 | 欠損率・公表遅れ |
| 4 | FRED金利差・経済指標予定で発表前後の見送りゲート比較 | 部分 | flows/event_calendar.py、docs/reports/r9-event-window.md(米指標前後。窓3通り。FX/予測には未結線)、event-calendar.md「流れへの結線は未実施」 | 金利差、FXでの比較 |
| 5 | bitFlyerを十分な記録後にGMOと分けて学習 | 不能 | 記録蓄積待ち(data-collection.md「記録を早く始めます」)。量は未確認 | 蓄積後 |
| 6 | アブレーション、費用後期待値・日勝率・稼働率・採否理由 | 部分 | R2/R3の結論(日全体ゲートには効かない) | 稼働率、日勝率の併記 |
| 7 | 新規収集基盤・有料データを前提にしない | 済 | external-factors.md(手元のexternal.sqlite3のみ) | なし |
クローズ可否: いいえ(板が未使用、発表ゲート比較がFXで未実施)。

## #9 [P1] 遅い先行遅行の複数週検証と前向き評価
| # | 要求 | 判定 | 証拠 | 残り |
| --- | --- | --- | --- | --- |
| 1 | 10秒〜数分の既存候補を凍結 | 済 | config/xlag_candidate_v2.toml(frozen=2026-12-02)、config/flow_xlag_forward_rule2.toml(2026-12-03固定) | なし |
| 2 | 複数週・週別成績 | 部分 | results/slow_leadlag/*.csv(開発/検証B/検証C=49日)、cross-venue-lag.md(+13,349円)。週別表は未確認 | 週別表 |
| 3 | 実測遅延 | 部分 | results/flows/xlag_latency.json(lat0〜800)、latency_probe.json | 約定側の実遅延 |
| 4 | 実効費用・スワップ | 部分 | gmo_symbols.toml(手数料)、docs/features/fx-swaps.md。先行遅行へのスワップ反映は未確認 | スワップ込み |
| 5 | 速い側の追加遅延0.5秒・1bpで崩れる指摘を既存結果で照合 | 済 | cross-venue-lag.md「遅れ500ms・滑り1bpの主の合否は通らず(t=1.32)」、slow-leadlag.md要点 | なし |
| 6 | 低変動日専用の流れと見送りゲートを独立比較 | 部分 | cross-venue-lag.md 規則2/4(静かさあり/なし) | 独立比較表 |
| 7 | relationships/groupsの既存候補の再採用判定 | 部分 | docs/features/relationship-results.md(22関係、0件通過)、asset-groups-results.md | 各候補の採否の一覧 |
| 8 | verify-frozen等の既存手順で確認 | 部分 | predict/frozen_command.py(verify-frozen。FX予測向け)。先行遅行は flow_xlag_forward_run.py | 前向きの実結果: results/flows/forward.jsonl は0行 |
| 9 | 完了: 日勝率・稼働率、標本不足なら未判定 | 部分 | cross-venue-lag.md「前向きに確認中」 | 前向き結果 |
クローズ可否: いいえ(前向き結果が空で、週別・スワップが未了)。

## #10 [P1] 停止・昇格判定の統計的改善
| # | 要求 | 判定 | 証拠 | 残り |
| --- | --- | --- | --- | --- |
| 1 | G3(連敗3日)・S2(件数窓)の誤停止を検証 | 未 | docs/features/modes.md:56,96は規則定義のみ。誤停止を測る研究/テストなし | 全部 |
| 2 | 真の日勝率80%仮定で、連敗・自己相関・年間誤停止・20日再昇格の機会損失 | 未 | 該当なし(metrics.extended_metrics の autocorr1/max_losing_streakは別用途) | 全部 |
| 3 | 日勝率下限型・日数窓・流れ別窓の比較 | 未 | なし | 全部 |
| 4 | 予測確率なしの外部戦略にG6/S1/S3相当の監視を設計 | 未 | なし | 設計 |
| 5 | 週次再学習・候補入替・欠け日除外の手順固定 | 部分 | scripts/retrain-weekly.ps1(失敗時は再投入せず現行版継続)、virtual-trading.md 候補口座で比較、modes/market_days.py | 欠け日除外の手順の明文化 |
| 6 | 完了: 旧新ルール比較と回帰テスト、緊急停止を緩和しない | 未 | tests/modes/*は現行ルールのテスト | 比較と新テスト |
クローズ可否: いいえ(統計的な検証が着手されていない)。

## #11 [P1] 仮想取引の建玉永続化・生死監視・連続運転
| # | 要求 | 判定 | 証拠 | 残り |
| --- | --- | --- | --- | --- |
| 1 | 建玉・台帳の再起動復元と照合 | 済 | tests/paper/test_store.py:test_open_state_is_rebuilt_from_appended_rows,test_open_state_keeps_old_day_positions、test_runner.py:test_restart_settles_positions_from_bars,test_restart_keeps_the_exit_method | なし(仮想口座。注: issue-response-mapは「未」と記載しており古い) |
| 2 | 重複建玉防止 | 済 | test_runner.py:test_restart_resumes_without_duplicates、test_store.py:test_replay_is_idempotent | なし |
| 3 | 障害注入・復元 | 済 | test_runner.py:test_ledger_failure_stops_entries,test_broken_model_does_not_stop_other_versions,test_busy_market_gives_no_bar_and_continues、test_store.py:test_append_is_atomic | 実機での障害注入 |
| 4 | 価格/板記録の生死監視 | 済 | scripts/ops/check_recorders.py(停止があれば終了コード1)、freshness.py | 通知方式 |
| 5 | paper/run-virtualの生死監視 | 部分 | test_runner.py:test_paper_command_uses_lock_log_and_pid(PIDあり)。roadmap.md「止まったことを知らせる仕組みはなく、方式は未決」 | 監視・通知 |
| 6 | late/no_bar/quote_tail/model_errorの日次分率、欠け日検知 | 部分 | test_runner.py:test_daily_summary_shows_the_no_bar_rate_per_symbol,test_overrun_marks_late,test_fully_stopped_days_are_not_invented。model_error分率は未確認 | model_errorの分率 |
| 7 | 記録容量とバックアップの実測・保持方針(10GB/年・68GBは要確認) | 未 | virtual-trading.md:240「合成の行で測った見積もり(実データは未測定)」、roadmap.md「実データで…測る」未了 | 実測と方針 |
| 8 | 保留(paper大規模移行・状態画面)を維持し、触る場合は設計判断を先に記録 | 済 | roadmap.md/ADR-0005 | なし |
| 9 | 完了: 連続運転の記録 | 未 | 20取引日の運転記録なし(推測: 実運転が未開始。data/配下に台帳の確認はできず) | 全部 |
クローズ可否: いいえ(実測容量・生死通知・連続運転の記録が未了)。

## #12 [P2] 研究環境の再現性・保守性改善
| # | 要求 | 判定 | 証拠 | 残り |
| --- | --- | --- | --- | --- |
| 1 | 仮説ID・データ版・コード版・費用設定・試行群IDの必須化(#5と連携) | 部分 | results/ideas_runs.jsonl のキーに spec_hash のみ | コード版・費用設定・試行群IDの必須化 |
| 2 | scriptsのlint対象外を確認し段階的に検査対象へ戻す | 未 | pyproject.toml:79 `"scripts/**" = ["E","F","I","UP","B"]` で全規則無効のまま。段階的復帰の形跡なし | 復帰 |
| 3 | READMEに起動・学習・仮想運転・結果の見方 | 未 | README.md は `# fx-trader` の1行のみ | 全部 |
| 4 | 生成戦略・合算・paperの責務と正本、保留中の移行を一枚に明記 | 部分 | docs/architecture/overview.md「部品と設計書」表、docs/features/system-map.md(「未確認」を含む)、roadmap.md。生成戦略・合算を含む一枚は未確認 | 一枚への統合 |
| 5 | 実口座の注文番号・逆指値・建玉指定決済・緊急停止を将来確認事項として記録 | 済 | docs/features/accounts-and-execution.md:85(確認項目として記録) | なし |
| 6 | 完了: 再現手順の実行確認 | 未 | 手順文書・実行記録なし | 全部 |
| 7 | 完了: CI | 部分 | scripts/check.ps1(ruff format/check+pytest。AGENTS.md:12からリンク)。.github が存在せずGitHub上のCIは未確認 | CI設定 |
| 8 | 完了: 正本へのリンク | 部分 | AGENTS.md → docs/README.md | README.mdからのリンク |
クローズ可否: いいえ(README・lint復帰・再現手順の実行確認が未了)。

## 件数集計(上記表の行ベース)
- 済/部分/未/不能: #2 0/11/5/0、#3 0/6/6/2、#4 3/7/1/0(行9は部分に計上)、#5 0/10/2/0、#6 0/4/6/0、#7 2/5/2/0、#8 2/3/1/1、#9 2/7/0/0、#10 0/1/5/0、#11 4/3/2/0、#12 1/3/4/0。
- 全Issue「クローズ可否: いいえ」。
