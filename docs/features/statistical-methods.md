# 統計・数値分析の手法

## 要約

- 目的: 過学習の判定、予測の評価、時系列の構造、特徴の重要度、ポートフォリオ、非同期データの先行遅行を、自作の簡易指標でなく、有名な手法・論文・公開ライブラリの手法で測ります。
- 状態: 実装済み（手法は下の一覧。各関数に既知の答えか合成データのテストあり）。実データへの適用結果は「実測」の節に書きます。
- 最終確認日: 2026-12-05
- 親ページ: [設計書の目次](../README.md)
- 関連: [要求の正本](../requirements.md)、[過学習の防止](overfitting-guard.md)、[流れの統合](stream-integration.md)、[構造の走査と仮説の検証](research-structure-scan.md)、[結果の分析ツール](analysis-toolkit.md)

## 範囲

- 対象: `src/fx_trader/analysis/` の6モジュール（純粋関数）と、実データへの適用スクリプト `scripts/research/stat_*.py`。
- 対象外: 手法の予測そのもの、発注、運用。ここは「測る道具」です。
- 利用者の決定（2026-12-01）により、全期間のデータを使います。全期間の成績は過大になりやすいので、各表に『未来を使わない逐次』（四半期ごとに直近の成績で選ぶ、年末までのデータだけで検定）を並べます。

## 実装の場所

| モジュール | 内容 |
| --- | --- |
| `analysis/inference_overfit.py` | 過学習と多重検定（A） |
| `analysis/inference_forecast.py` | 予測の評価と較正（B） |
| `analysis/timeseries.py` | 時系列と構造（C） |
| `analysis/importance.py` | 特徴の重要度（D） |
| `analysis/portfolio_stats.py` | ポートフォリオと日勝率（E） |
| `analysis/leadlag_estimators.py` | 非同期データの先行遅行（Hayashi-Yoshida） |
| `tests/analysis/test_stat_*.py` | 各手法のテスト（既知の答え、statsmodelsやscikit-learnとの突き合わせ、合成データ） |

依存は `pyproject.toml` の `stats`（scipy、statsmodels、arch、pandas）です。ADF・KPSS・共和分・GARCH・Markov-switchingは、公開ライブラリの実装を呼びます。

## 手法の一覧（出典と実装）

### A. 過学習・多重検定（`inference_overfit.py`）

| 手法 | 出典 | 関数 | テストの答え合わせ |
| --- | --- | --- | --- |
| Probabilistic Sharpe Ratio | Bailey & López de Prado 2012 | `psr`, `psr_from_returns` | 帰無でPSRが一様（平均0.5） |
| 試行の最大シャープの期待値 | Bailey & López de Prado 2014（[SSRN 2460551](https://papers.ssrn.com/abstract=2460551)） | `expected_max_sharpe` | N=100でV=1のとき2.53 |
| Deflated Sharpe Ratio | 同上 | `dsr` | 試行が増えると下がる |
| DSRを基準以上に保てる最大の試行数 | 上の式の逆算 | `dsr_breakeven_trials` | その本数では基準以上、1本増やすと基準未満 |
| 自己相関を考えた実効の標本数 | 分散と長期分散（Newey-West）の比 | `hac_effective_n` | 正の自己相関で小さくなる。元の数より大きくしない |
| Minimum Track Record Length | Bailey & López de Prado 2012 | `min_track_record_length` | SR=0.1で約274日 |
| Probability of Backtest Overfitting（CSCV） | Bailey et al. 2017（[SSRN 2326253](https://papers.ssrn.com/abstract=2326253)） | `cscv_pbo` | 雑音のみで約0.5、真の優位ありで0.1未満 |
| White's Reality Check | White 2000 | `whites_reality_check` | 雑音でp>0.05、1列に優位で p<0.01 |
| Hansen SPA | Hansen 2005 | `hansen_spa` | 同上（下限・一貫・上限の3種のp値）。3つの順序と、`arch` の実装との一致 |
| Romano-Wolf stepdown | Romano & Wolf 2005 | `romano_wolf` | 優位な1列だけが残る |
| Benjamini-Hochberg / Yekutieli（FDR）、Holm、Bonferroni | Benjamini & Hochberg 1995、Benjamini & Yekutieli 2001、Holm 1979 | `benjamini_hochberg` ほか | statsmodels `multipletests` と完全一致 |
| Harvey-Liu-Zhu のシャープのhaircut | Harvey, Liu & Zhu 2016 | `hlz_haircut` | Bonferroni調整p=0.02を確認 |
| Purged K-Fold、Combinatorial Purged CV | López de Prado 2018 | `purged_kfold`, `combinatorial_purged_cv`, `cpcv_n_paths` | パージ後に学習と検証のラベルが重ならない。経路数5（N=6,k=2） |
| Stationary bootstrap | Politis & Romano 1994 | `stationary_bootstrap_indices`, `_ci` | AR(1)の平均の区間が0を含む |
| Newey-West（HAC） | Newey & West 1987 | `newey_west_variance`, `hac_tstat` | AR(1)（φ=0.7）の長期分散 1/(1-φ)² ≈ 11.1 |

SPAの上限p値は「全手法の平均が0」という最も不利な帰無で、再抽出を必ず中心化します。2026-12-04より前に保存した上限p値は中心化が欠けていて大きすぎます（下限と一貫のp値は変わりません）。`results/analysis/stat_methods/` に残る上限p値は古い値なので使いません。Purged K-Foldは、検証の区間の前だけでなく、検証のラベルが届く後ろの行も学習から除きます。

### 結論の監査（`audit.py`）

選んだ後の結論がどこまで言えるかを測る計算です。結果は[統計の監査](../verification/20261204-statistics-audit.md)にあります。

| 問い | 関数 |
| --- | --- |
| 観測した検定値は、何本の独立な試行の偶然の最大で説明できるか | `effective_trials_for_z` |
| 別の日の損益で説明できない部分があるか | `alpha_over_factor` |
| 何日あれば言えるか（検出力） | `power_one_sided`, `days_for_power` |
| 前向きの判定を毎日見ると、誤って合格する確率はいくつか | `gate_state`, `simulate_gate`, `simulate_daily_gate` |
| 目標の日勝率・倍率に要る本数と年率シャープ | `sharpe_from_win_rate`, `streams_needed`, `required_sharpe_for_multiple` |

DSRを使う時は、次の3点をそろえます（[DSRの監査](../verification/20261204-dsr-callers.md)）。

- 選んだ系列のシャープと、試行間のシャープの分散は、同じ数え方（同じ日の選び方、不偏標準偏差）で出します。
- 試した数は、呼ぶ側が数えて渡します。数え切れない時は `dsr_breakeven_trials` で、何本まで結論が保つかを併記します。
- 性質の大きく違う試行（費用で大きく負ける流れなど）を混ぜると、試行間の分散が大きくなり、DSRは厳しい側に振れます。
- 近くの設定の格子のように試行が強く重なる時は、本数と分散の取り方でDSRが大きく変わります。独立な試行の数と、同じ格子の最大の分布（暦の帰無、`flows/settlement_null.py`）を併記します（[R43](../reports/r43-settlement-null.md)）。

### B. 予測の評価（`inference_forecast.py`）

| 手法 | 出典 | 関数 |
| --- | --- | --- |
| Diebold-Mariano（Harvey-Leybourne-Newboldの補正） | Diebold & Mariano 1995 | `diebold_mariano` |
| Mincer-Zarnowitz | Mincer & Zarnowitz 1969 | `mincer_zarnowitz` |
| Giacomini-White | Giacomini & White 2006 | `giacomini_white` |
| Brier、対数損失、Brier分解（信頼性・解像度・不確実性） | Murphy 1973 | `brier_score`, `log_loss`, `brier_decomposition` |
| CRPS（正規の閉形式、標本） | Gneiting & Raftery 2007 | `crps_gaussian`, `crps_ensemble` |
| Murphy図 | Ehm et al. 2016 | `murphy_diagram`（θ積分が二乗誤差/2に一致） |
| 等温回帰、Platt、Beta較正、ECE | Zadrozny & Elkan 2002、Platt 1999、Kull et al. 2017 | `isotonic_calibrate`, `platt_scaling`, `beta_calibration`, `expected_calibration_error` |
| 情報係数のFisher z検定 | Fisher 1915 | `ic_test_fisher_z` |
| Pesaran-Timmermann（方向） | Pesaran & Timmermann 1992 | `pesaran_timmermann` |
| 的中率の二項検定（Clopper-Pearson区間） | — | `hit_rate_binom_test` |

### C. 時系列・構造（`timeseries.py`、`leadlag_estimators.py`）

| 手法 | 出典 | 関数 |
| --- | --- | --- |
| Hurst（R/S）、DFA | Hurst 1951、Peng et al. 1994 | `hurst_rs`, `hurst_dfa` |
| 分散比（同分散z、頑健z*） | Lo & MacKinlay 1988 | `variance_ratio` |
| Ljung-Box | Ljung & Box 1978 | `ljung_box` |
| ADF、KPSS、Engle-Granger、Johansen | statsmodels の実装 | `adf_test`, `kpss_test`, `engle_granger`, `johansen_trace` |
| GARCH、EGARCH、GJR-GARCH | `arch` の実装 | `garch_fit` |
| HAR-RV | Corsi 2009 | `har_rv` |
| Hawkes（指数核、最尤） | Hawkes 1971、Ogata 1981 | `hawkes_loglik`, `hawkes_fit`（分岐比0.5を復元） |
| HMM（Baum-Welch、Viterbi） | Rabiner 1989 | `gaussian_hmm`（状態列の一致90%超） |
| Markov-switching | Hamilton 1989（statsmodels） | `markov_switching` |
| 変化点: PELT、OLS-CUSUM、Bai-Perron型 | Killick 2012、Ploberger-Krämer 1992、Bai & Perron 1998 | `pelt`（全部の区切りを調べる最適な分割と完全一致）、`ols_cusum`、`bai_perron_mean` |
| Kalman（局所水準） | Durbin & Koopman 2012 | `kalman_local_level` |
| スペクトル（ピリオドグラム＋Fisher g）、Haarウェーブレット分散 | Fisher 1929 | `periodogram_peak`, `haar_wavelet_variance` |
| 主成分、通貨の強弱の分解、FastICA | Hyvärinen 1999 | `pca_analysis`, `currency_strength`, `ica_components` |
| Granger因果 | Granger 1969 | `granger_causality`（statsmodelsとF値・p値が一致） |
| 転送エントロピー、相互情報量（KSG、ヒストグラム） | Schreiber 2000、Kraskov et al. 2004 | `transfer_entropy`, `mutual_information`（二変量正規の理論値 0.51） |
| Hayashi-Yoshida共分散・相関 | Hayashi & Yoshida 2005 | `hy_covariance`, `hy_correlation`（総当たりと一致） |
| 先行遅行の推定（HY対照関数＋ブロック再抽出） | Hoffmann, Rosenbaum & Yoshida 2013（[arXiv 1303.4871](https://arxiv.org/abs/1303.4871)） | `estimate_lead_lag`（合成の遅れ1.3秒を復元） |
| Epps効果の曲線 | Epps 1979 | `epps_curve`（1秒間隔の相関は真値0.6に対して0.04〜0.2に下がる） |

### D. 特徴の重要度（`importance.py`）

| 手法 | 出典 | 関数 |
| --- | --- | --- |
| 順列重要度 | Breiman 2001 | `permutation_importance` |
| MDI、MDA、SFI（Purged CVつき） | López de Prado 2018 | `mdi_importance`, `mda_importance`, `sfi_importance` |
| Shapley値（標本法。TreeSHAPではない） | Štrumbelj & Kononenko 2014 | `shapley_values`, `mean_abs_shap`（線形モデルで w·(x-平均)） |
| 特徴のクラスタリングと群単位の重要度 | López de Prado 2016, 2018 | `cluster_features`（`groups` を MDA に渡す） |
| Boruta | Kursa & Rudnicki 2010 | `boruta_selection` |

### E. ポートフォリオ・日勝率（`portfolio_stats.py`）

| 手法 | 出典 | 関数 |
| --- | --- | --- |
| Ledoit-Wolf縮小、Marchenko-Pasturのノイズ除去 | Ledoit & Wolf 2004、López de Prado 2018 | `ledoit_wolf_cov`（scikit-learnと一致）、`mp_denoise_corr` |
| HRP | López de Prado 2016 | `hrp_weights` |
| リスクパリティ（ERC） | Spinu 2013 | `risk_parity_weights`, `risk_contributions` |
| Kelly、分数Kelly、多資産 | Kelly 1956、Thorp 2006 | `kelly_binary`, `kelly_from_returns`, `kelly_multi_gaussian` |
| CVaR、CVaR最適化（線形計画） | Rockafellar & Uryasev 2000 | `cvar`, `cvar_optimize` |
| 日損益の分布当てはめ（Student-t、正規混合）による日勝率の理論値 | — | `fit_normal_mixture`, `daily_win_rate_theory` |
| 有効な独立本数（固有値の参加比、Meucci） | Meucci 2009 | `effective_n_corr`, `effective_number_of_bets` |
| 必要な流れの本数（相関つきの正規近似） | — | `streams_needed_for_win_rate`（日シャープ0.25・独立で約11本 = 要求の正本の値） |

数は約85手法です（同じ手法の変種を別に数えると増えます）。

## 実測（2026-12-01）

再現: `scripts/research/stat_hy_collect.py`（約定を1日ずつ取得して捨てる）、`stat_apply_hy.py`、`stat_apply_trials.py`、`stat_apply_regime.py`、`stat_apply_integrate.py`。結果のJSONと流れのCSVは `data/stat_methods/` に置きました。

### 1. 試行・流れの多重検定

| 家族 | 本数と日数 | 結果 | 解釈 |
| --- | --- | --- | --- |
| A: trialsの学習96件（為替、先1〜24時間） | 96本、4834日 | シャープの最大は負（-0.03）。Reality Check p=1.0、SPA p=0.96、FDR・Holm・Romano-Wolfの棄却は0本。PBO=0.06（標本内最良が標本外で必ず負けるので過学習の確率は低く見えるが、損失確率1.0） | **残る流れは0本**。採用の関門が全部不採用にした結果と一致 |
| 逐次（A） | 四半期ごとに直近365日の最良を選ぶ（49回、25種） | 標本外の稼働日の勝率45.6%、PSR=0.0 | 選んでも将来は負 |
| 逐次（A、年末までのデータだけ） | 14時点 | RC p=0.94〜1.0、Romano-Wolfの最小の調整p=1.0（全時点） | どの時点でも見つからない |
| C: 為替・暗号資産20本（2022-07以降） | 1583日 | RC p=0.047、SPA p=0.013、FDR（BH/BY）3本、Romano-Wolf（5%）2本。残るのは cr60m:ETH（調整p=0.013）、cr60m:XRP（0.041）。cr240m:SOLはBH・BYは通るがRWで0.060 | 試した数121でDSRを引くと cr240m:SOL 0.79、cr60m:ETH 0.10、cr60m:XRP 0.00。稼働日は26〜230日と少なく、**DSRの閾値0.95を超える流れは無い** |
| 逐次（C） | 四半期ごとに直近365日の最良を選ぶ（13回） | 標本外の稼働日の勝率57%、PSR=0.72 | 全期間の優位（RC p=0.047）より弱い。確定とは言えない |
| D: edge流れ（dev/full/wf、30本） | 3785日 | BH 9本、BY 6本、RW 6本。ただし多くは equity系（日本株・米国株のロング偏り）の同じ流れの別版 | 株の上昇の影響を含む。為替・暗号資産の流れではない |
| B: 先行遅行の仕様の格子162本（採取20日） | 20日、取引55308件 | RC p=0.0、SPA p=0.0、RW 5%で160本、BH 156本、BY 131本、Bonferroni 86本。PBO=0.10。手数料往復2bpを引いても RW 133本、BY 114本 | 手数料0の採取20日では、先行遅行の格子が多重検定の後も残る。ただし[費用の正本](canonical-cost.md)を通すと、固定した口座は対象外（下の限界）。為替の1〜24時間先は残らない |

仕様（窓10秒・3倍・保有30秒・遅れ1秒）の成績（採取20日、手数料0。試した数162のDSR、Romano-Wolf調整p）:

| 銘柄 | 日シャープ | 日勝率 | DSR（N=162） | DSRを0.95以上に保てる最大の試行数 | RW調整p | 判定 |
| --- | --- | --- | --- | --- | --- | --- |
| BTC | 0.96 | 100% | 0.945 | 149 | 0.000 | RWは通る（DSRは0.95の手前） |
| ETH | 0.95 | 94% | 0.948 | 155 | 0.003 | RWは通る（DSRは0.95の手前） |
| SOL | 0.45 | 76% | 0.002 | 5 | 0.017 | RWは通るがDSRが通らない（取引が少なく、日により欠ける） |

限界: 先行遅行の日数は20日だけです（連続でない）。日のシャープが高いのは、1日に数十〜数百件の取引があるためです。手数料0・遅れ1〜3秒の仮定は未確認です。日勝率100%は、この20日の標本の値で、連続期間の勝率の保証ではありません（Wilson下限83.9%）。

DSRが0.95以上の仕様は、161本のうち、試行162本の割引で52本、121本の割引で60本です。最大はBTCの窓5秒・4倍・保有60秒（日シャープ1.34、DSR 0.998）です。ただし各仕様の標本は20日以下で、歪度と尖度の推定は弱いです。

**この節の結果は、費用の前の値です。**建玉20万円では、費用の前の値幅8〜11bpを、手数料4.5〜5.5bpと滑り6.3〜7.6bpが上回ります（[R26](../reports/r26-xlag-canonical.md)）。固定した7口座は対象外です（[R27](../reports/r27-stream-money-table.md)）。この節は「先行と遅行の関係がある」ことの根拠です。稼げる根拠ではありません。

### 2. Hayashi-Yoshidaによる先行遅行（Binance→GMO）

標本は2023-11から2026-11の20日（銘柄ごと19〜20日）。最適な遅れは、遅れの格子でHY相関が最大になる点を放物線で補間し、日の再抽出で95%区間を出しました。

| 銘柄 | 最適な遅れ（95%区間） | 最大のHY相関（遅れ0の値） | 最大の近く（最大から0.01以内）の遅れ | 相関が半減する遅れ | 日ごとの最適な遅れ（中央値、四分位） |
| --- | --- | --- | --- | --- | --- |
| BTC | 1.16秒（0.84〜1.74） | 0.315（0.299） | 0.3〜2.0秒 | 約15秒 | 1.66秒（1.09〜2.04） |
| ETH | 1.21秒（-0.03〜1.92） | 0.529（0.521） | 0.0〜2.0秒 | 約19秒 | 1.19秒（0.33〜1.74） |
| SOL | 1.40秒（0.42〜3.16） | 0.368（0.363） | 0.0〜4.1秒 | 約24秒 | 2.80秒（1.80〜3.84） |

- 先行は**約1〜1.5秒**です。ただし曲線は平らな頂上を持ち、遅れ0.5〜3秒の相関は最大から0.02以内です。遅れ0と最大の差も0.004〜0.016と小さいので、「GMOの約定価格はBinanceに1秒前後遅れる」ことは確かですが、遅れの値の精度は±1秒です。
- ETHは前半1.49秒、後半-0.01秒と不安定です（前半と後半で最大の相関は0.41と0.69）。時期別の推定は、標本が少なく（半期に1〜6日）、区間が広いので、時期による変化は断定できません。
- 前の約定を持ち越す方法の相関は、1秒間隔でBTC 0.04、ETH 0.05、SOL 0.04、HY相関は0.42、0.61、0.45です。**同期化する方法は10倍近く過小**になります（Epps効果）。5分の格子の研究で効果が消えたのは、この偏りの一因です。
- 現在の仕様の評価（保有時間と窓を動かした1取引の平均bp、遅れ1秒、3倍。括弧はt値）:

| 銘柄 | 窓5・保有10 | 窓10・保有10 | 窓10・保有30 | 窓10・保有60 | 窓30・保有30 |
| --- | --- | --- | --- | --- | --- |
| BTC | 5.9（15.7） | 6.5（13.8） | 7.8（11.8） | 8.2（9.8） | 7.3（9.4） |
| ETH | 9.5（13.3） | 9.9（12.8） | 9.0（7.8） | 10.3（6.5） | 10.6（8.7） |
| SOL | 12.8（8.9） | 12.9（7.7） | 13.7（5.5） | 9.7（2.8） | 10.8（3.9） |

- 判定: 窓10秒は、窓5秒・30秒と同程度で妥当です。遅れ1〜3秒の入りは、曲線の頂上の範囲にあり妥当です。保有30秒は、BTC・ETHで保有10〜60秒の平均が同程度（応答の半減が15〜19秒）なので妥当、**SOLは保有60秒で劣化**（13.7→9.7bp、t 5.5→2.8）するので、SOLは保有10〜30秒がよいです。保有を伸ばしても平均は増えず、取引数が減るだけです。
- 時期別の仕様の成績（BTC、窓10・保有30・遅れ1秒、1取引の平均bp）: 2024年は+8.8〜+9.0（t 7〜8.5）、2025年上期+4.2、下期+5.3、2026年下期+7.4。ETHは2025年下期が+2.3（t 0.8）と弱く、2026年下期+5.3（t 1.8）です。2024年より小さく、弱まっている兆候があります（標本は少ない）。

### 3. レジームと変化点（為替・暗号資産20本の統合）

| 対象 | 日勝率 | HMM（2状態）の状態別の日勝率 | 変化点（PELT、Bai-Perron） | 年別の勝率の幅 |
| --- | --- | --- | --- | --- |
| 統合（1362稼働日） | 60.0% | 静かな状態（66%の日）64.1%、荒い状態（34%）51.9%。荒い状態の平均滞在は3.4日 | 変化点0、OLS-CUSUM p=0.16（勝率は期間を通して安定） | 51〜69% |
| 暗号資産の等配分（542日） | 64.0% | 静か69.3%、荒い46.4%（23%の日） | 0、p=0.89 | 61〜68% |
| 為替の等配分（2647日） | 58.1% | 静か61.5%、荒い48.2%（26%の日） | 0、p=0.58 | 53〜65% |

- **日勝率が崩れる局面**は、変化点のような「ある期間から恒久的に下がる」形ではなく、損益の分散が大きい日（荒い状態）に出ます。荒い状態は暗号資産で46%、統合で52%です。
- 市場の側から見ると、BTCの日次収益率のHMMで荒い状態の日（147日）の統合の勝率は53.7%、静かな日（289日）は65.4%。USD/JPYの荒い状態では60%と59%で差がありません。
- 日損益は裾が非常に重く（尖度16〜18）、Student-tの自由度は1.0〜1.8です。正規近似は日勝率を51.7%と見積もり、実測60%に合いません。Student-t（57.8%）と正規混合（57.6%）が近いです。正規近似で『日シャープから日勝率を出す』と、重い裾の流れでは過小になります。
- 逐次: 直前60日の勝率が50%を下回った後の翌日の勝率は、統合で77%（39日）と下がらず、勝率の低い期間は続きません。
- 長期記憶と分散比（日足）: 為替・暗号資産10銘柄のHurst（DFA）は0.48〜0.55、分散比VR(5)の頑健な検定は全銘柄でランダムウォークを棄却せず（p=0.29〜0.92）。収益率の絶対値の自己相関（Ljung-Box）は全銘柄で強く有意（p<0.0001）で、変動の持続性がある（GJRのα+β/2+βは0.99）。方向は予測できず、変動は予測できます。HAR-RVのR2は0.08です。

### 4. 通貨の強弱と共和分

- 円クロス6本の日次収益率の主成分: 第1成分が75.3%（全通貨が同符号の「円の強弱」）、第2成分9.4%、第3成分6.5%。有効な独立本数は1.7本で、円クロス6本はほぼ1本分です。ICAの尖度は5.1、53.0、8.2。
- 暗号資産4銘柄: 第1成分が79.4%、有効な独立本数は1.5本です。
- 共和分（Engle-Granger、全21ペア、BH補正）: 残るのは BTC/ETH（p=0.002、ヘッジ比0.52、半減期19日）だけです。前半で決めたヘッジ比を後半に当てはめた残差のADFのp=0.67で、**後半では定常でない**ので、逐次では成立しません。為替6本のJohansenの階数は0、暗号資産4本は1。円クロスのペアは共和分しません（最小p=0.14）。

### 5. 効いた手法の統合への適用（`integrate`）

| 条件 | 稼働日 | 日勝率（95%区間） | 日シャープ |
| --- | --- | --- | --- |
| 現在の統合（20本、方針の既定） | 1362 | 60.0%（57.4〜62.6%） | 0.043 |
| 荒いBTCの日（HMMの前日までの予測確率が0.5超）に暗号資産の流れを止める（年ごとに学習し直し、675流れ日を除去） | 1270 | 59.8%（57.0〜62.4%） | 0.046 |
| 同、2022-07以降だけで比較 | 407→315 | 60.7%→60.0% | 0.078→0.104 |
| 重みをHRP／リスクパリティ／等配分（Ledoit-Wolf縮小、直前180日・毎月、平均が正の流れ） | 2252 | 58.3％／58.4％／58.3％ | 0.011／0.022／0.025 |
| 先行遅行の仕様（窓10・保有30・遅れ1秒、BTC・ETH・SOLの合算。採取20日のみ） | 20 | 100%（下限83.9%） | 0.82 |

- HMMによるゲートと、HRP・リスクパリティの重みは、日勝率をほぼ変えません（60%前後）。日シャープだけが2022年以降で0.078から0.104に上がります。**日勝率80%の柱は、統計手法の追加では作れず、先行遅行のような別種の流れです**。
- 日シャープ0.05の流れで日勝率80%に要る本数は、独立なら約283本で、相関0.1でも届きません（上限は日シャープ0.16、正規近似）。20本の有効な独立本数は約6本です。

## 解釈のまとめ

| 問い | 答え | 根拠の表 |
| --- | --- | --- |
| 多重検定の後に残る流れは | 手数料0の採取20日では先行遅行（BTC・ETH。SOLは弱い）。費用の正本を通すと固定した口座は対象外。為替の予測の流れは0本。暗号資産の60分の反発（ETH・XRP）は、補正の方法によって境界 | 1 |
| 先行の最適な遅れは | Binance→GMOで約1〜1.5秒（BTC 1.16、ETH 1.21、SOL 1.40。区間は±1秒） | 2 |
| 現在の仕様（窓10秒・保有30秒）は | 妥当。SOLは保有を10〜30秒に | 2 |
| 日勝率が崩れるのは | 変動の大きい日（荒い状態）で、恒久的な変化点はない | 3 |
| 統計手法で日勝率が上がったか | 上がっていない（60%前後）。80%には別の柱が要る | 5 |

## 未解決

- 先行遅行は、建玉20万円の費用の正本では赤字です（[R26](../reports/r26-xlag-canonical.md)）。滑りが小さくなる建て方や取引の場所があるかは、未確認です。
- 呼び出し元ごとの試行間の分散の取り方は、[DSRの監査](../verification/20261204-dsr-callers.md)のとおりです。新しい呼び出し元は、同じ3点をそろえます。
- Shapley値は標本法で、木に特化したTreeSHAPではありません。特徴の重要度（D）は、合成データでテストしましたが、実データには未適用です。
- Bai-Perronは平均の変化だけ、Hawkesは1変量、Kalmanは局所水準だけです。多変量への拡張は未着手です。
