# 分析結果（リポジトリに入れる、データそのものではない）

## 要約

- 目的: 分析の結果（手法・流れの日損益、取引ごとの損益、検定・探索の記録）を、後から再検証・比較できるように、リポジトリへ反映する。
- 入れないもの: 元のデータセット（価格・約定・板の生データ、DB、npz）。これは `data/` に置き、リポジトリには入れない。使ったデータは [データ目録](../docs/features/datasets.md) に、名前・出所・期間・取得方法だけを書く。
- 最終確認日: 2026-12-01
- 関連: [目標と恒常の指示](../docs/requirements.md)、[採用記録](../docs/features/adoption-log.md)

## 中身

| フォルダ・ファイル | 何の結果か | 作り方（スクリプト） | 使ったデータ（目録の名前） |
| --- | --- | --- | --- |
| `streams/base_cr_fx_20.csv` | 暗号資産8本・為替12本の予測の流れ（日損益、費用後bp）。統合の基準 | `scripts/research/streams_from_npz.py` | GMO-CRYPTO-5M、FXCM-1M |
| `streams/ml_walkforward.csv` | 機械学習の逐次（四半期再学習）の流れ | `scripts/research/method_streams.py` | GMO-CRYPTO-5M、FXCM-1M |
| `streams/literature_26plus.csv.gz` | 論文・公開手法（海亀・Supertrend・一目・IBS・RSI2 など）の流れ | `scripts/research/literature_streams.py` | COINBASE-DAILY、YAHOO-DAILY、FXCM-1M |
| `streams/survey_*.csv(.gz)` | 世の中の手法の探索（資金調達率・建玉・仲値など）の流れ | `src/fx_trader/strategies/survey_run.py` | BINANCE-FUTURES、HISTDATA、GMO-CRYPTO |
| `streams/flow_settlement.csv` | 決済日（五十日と月末）の仲値の直後の円クロス売りの日の流れ（費用後bp） | `scripts/research/flow_settlement_run.py` | FXCM-1M、GMOコインの為替の1分足 |
| `flows/xlag.json` | 取引所間の価格差を追う形の2026年の追試と内訳 | `scripts/research/flow_xlag_run.py` | Binance現物の1秒足、GMOコインのレバレッジの約定（`scripts/collect/xlag_ticks.py`） |
| `flows/xlag_network.json` | 銘柄をまたぐ追随（先行側3×追随側3）の全部の組 | `scripts/research/flow_xlag_network_run.py` | 上と同じ |
| `flows/xlag_gate.json` | 偏差の閾値ごとの1取引の値幅と、滑りへの強さ | `scripts/research/flow_xlag_gate_run.py` | 上と同じ |
| `flows/xlag_latency.json` | 同じ形を、ミリ秒の遅れ、帰無、PBOとDSRで測り直した結果 | `scripts/research/flow_xlag_latency_run.py` | 上と同じ |
| `analysis/integration_scale.json` | 実際に取れる仮定の流れを、元手10万円で束ねた比較（変動をそろえる前後） | `scripts/research/integration_scale_run.py` | `results/streams/` |
| `flows/*.json`、`flows/forward.jsonl` | 実需の時刻の流れの分解と、固定した決まりの前向きの結果 | `scripts/research/flow_windows_run.py`、`flow_settlement_run.py`、`flow_forward_run.py`、`flow_rollover_run.py` | 同上、GMOコインの気配の記録、GMOコインの暗号資産の1分足 |
| `streams/discovery_rules.csv` | データの自動探索で見つかった規則の流れ | `scripts/research/disc_k_streams.py` | GMO-CRYPTO-5M、BINANCE-FUTURES |
| `streams/combo_*.csv(.gz)` | 手法の組み合わせの探索（個数自由の選択を含む）。`wfsel*` の損益の単位は過去の標準偏差で割った値 | `scripts/research/combos_export.py` | 上と同じ |
| `trades/leadlag_spot_2025-06_10.csv` | 先行遅行（現物）の取引ごとの結果。列: sym,lag,ts_s,pnl_bp | `scripts/research/ll6.py` | GMO-TRADES、BINANCE-AGGTRADES |
| `trades/leadlag_leverage_2025-06_08_strength.csv` | 先行遅行（レバレッジ取引）。合図の強さz・約定価格つき | `scripts/research/ll6.py`（`LL_GMO_SUFFIX=_JPY`） | 同上 |
| `trades/leadlag_doge_leverage_2025-06_08.csv` | DOGEのレバレッジ | 同上（`LL_SYMS=DOGE`） | 同上 |
| `sizing/` | 金額（予算・建玉・レバレッジ）の格子の結果と、建玉ごとの影響 | `scripts/research/sizing_grid.py`、`sizing_impact.py` | 上の取引結果、GMO-TRADES |
| `slow_leadlag/` | 遅い先行遅行の凍結仕様の日損益 | `scripts/research/slow_*.py` | GMO-TRADES、BINANCE-AGGTRADES |
| `analysis/groups/` | グループ分けの測定（説明力、予測・統合の前後、季節） | `scripts/research/groups_*.py` | 目録の複数 |
| `analysis/stat_methods/` | 統計手法の適用（HY、試行へのDSR・FDR、レジーム、統合） | `scripts/research/stat_apply_*.py` | 同上 |
| `analysis/discovery/trials.jsonl` | データ探索の試行の記録（試した数の補正に使う） | `src/fx_trader/discovery/` | 同上 |
| `streams/commodity_streams.csv`、`streams/gap_streams.csv`、`commodity_tokens/` | 金トークンの乖離の収れん、週末ギャップ追随の流れと結果 | `scripts/research/commodity_*.py` | HISTDATA、BINANCE-KLINES、GMO-TRADES |
| `streams/relationships.csv`、`relationships/` | 関係の洗い出し22件の測定（寄り→引け、仲値、精算、ペグ、円建てBTC、ETF乖離など） | `scripts/research/rel_*.py` | YAHOO-DAILY、BINANCE-KLINES、HYPERLIQUID(公開) |
| `ideas.json`、`ideas_runs.jsonl`、`ideas/`（metrics.csv・fdr.csv） | 再検討の登録簿の機械可読版、試験の実行記録（追記のみ）、全試験の指標表と補正（FDR）表 | `src/fx_trader/engine/registry.py`、`scripts/research/idea_retest_all.py`（登録元は `config/ideas/*.toml`） | BINANCE-AGGTRADES・GMO-TRADES（ticks1s、`scripts/collect/bulk_ticks.py`）、上の流れ（`streams/`） |
| `streams/mm_streams.csv`、`streams/mm_hedged_streams.csv`、`mm/` | 板貼り（GMO現物5銘柄、2025-01〜11、保守的な約定モデル）の日損益の流れ（主設定P。`mm_hedged` は在庫をGMOレバレッジで反対売買した事後の版）と、探索・感度・診断の結果 | `scripts/research/mm_study.py`・`mm_report.py`・`mm_integrate.py`（約定の取得は `scripts/collect/mm_ticks.py`） | MM-TICKS、TICKS-1S（ヘッジの価格） |
| `gated/` | ゲートつきの流れ（`gated_streams_main.csv.gz`、評価期間のみ・閉じた日は稼働なし）、補正後の検定・placebo・取引単位・統合の前後比較（`gate_result_main.json`、`main_int_snapshot13.log`、`gate_ablation_*`）、通年の先行遅行の場面つき期待損益（`gate_ll25_sp*.json`） | `src/fx_trader/integration/gate_factory.py`、`scripts/research/gate_ll25.py` | 上の流れ、GMO-TRADES、BINANCE-AGGTRADES(ticks1s) |
| `review/` | 統合の方式比較の出力 | `scripts/research/integrate_methods.py` | 上の流れ |

## 再現と更新

- 流れのCSVは、`python -m fx_trader --config <設定> integrate --streams <CSV>` にそのまま渡せる（列 `stream,group,day,pnl_bp,trades`）。
- 新しい結果は、同じ形式で追加し、この表に1行足す。大きいCSV（約3MB超）は `.gz` にする。
- 元データ（生の価格・約定・板）は入れない。必要なら、目録の取得方法で取り直す。
