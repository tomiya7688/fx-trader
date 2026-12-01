# 統計・数値分析の手法

## 要約

- 目的: 過学習の判定、予測の評価、時系列の構造、特徴の重要度、ポートフォリオ、非同期データの先行遅行を、自作の簡易指標でなく、有名な手法・論文・公開ライブラリの手法で測ります。
- 状態: 実装済み（手法は下の一覧。各関数に既知の答えか合成データのテストあり）。実データへの適用結果は「実測」の節に書きます。
- 最終確認日: 2026-12-01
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

依存は `pyproject.toml` の `stats`（scipy、statsmodels、arch、ruptures、pandas）です。ADF・KPSS・共和分・GARCH・Markov-switchingは、公開ライブラリの実装を呼びます。

## 手法の一覧（出典と実装）

### A. 過学習・多重検定（`inference_overfit.py`）

| 手法 | 出典 | 関数 | テストの答え合わせ |
| --- | --- | --- | --- |
| Probabilistic Sharpe Ratio | Bailey & López de Prado 2012 | `psr`, `psr_from_returns` | 帰無でPSRが一様（平均0.5） |
| 試行の最大シャープの期待値 | Bailey & López de Prado 2014（[SSRN 2460551](https://papers.ssrn.com/abstract=2460551)） | `expected_max_sharpe` | N=100でV=1のとき2.53 |
| Deflated Sharpe Ratio | 同上 | `dsr` | 試行が増えると下がる |
| Minimum Track Record Length | Bailey & López de Prado 2012 | `min_track_record_length` | SR=0.1で約274日 |
| Probability of Backtest Overfitting（CSCV） | Bailey et al. 2017（[SSRN 2326253](https://papers.ssrn.com/abstract=2326253)） | `cscv_pbo` | 雑音のみで約0.5、真の優位ありで0.1未満 |
| White's Reality Check | White 2000 | `whites_reality_check` | 雑音でp>0.05、1列に優位で p<0.01 |
| Hansen SPA | Hansen 2005 | `hansen_spa` | 同上（下限・一貫・上限の3種のp値） |
| Romano-Wolf stepdown | Romano & Wolf 2005 | `romano_wolf` | 優位な1列だけが残る |
| Benjamini-Hochberg / Yekutieli（FDR）、Holm、Bonferroni | Benjamini & Hochberg 1995、Benjamini & Yekutieli 2001、Holm 1979 | `benjamini_hochberg` ほか | statsmodels `multipletests` と完全一致 |
| Harvey-Liu-Zhu のシャープのhaircut | Harvey, Liu & Zhu 2016 | `hlz_haircut` | Bonferroni調整p=0.02を確認 |
| Purged K-Fold、Combinatorial Purged CV | López de Prado 2018 | `purged_kfold`, `combinatorial_purged_cv`, `cpcv_n_paths` | パージ後に学習と検証のラベルが重ならない。経路数5（N=6,k=2） |
| Stationary bootstrap | Politis & Romano 1994 | `stationary_bootstrap_indices`, `_ci` | AR(1)の平均の区間が0を含む |
| Newey-West（HAC） | Newey & West 1987 | `newey_west_variance`, `hac_tstat` | AR(1)（φ=0.7）の長期分散 1/(1-φ)² ≈ 11.1 |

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
| 変化点: PELT、OLS-CUSUM、Bai-Perron型 | Killick 2012、Ploberger-Krämer 1992、Bai & Perron 1998 | `pelt`（`ruptures` と完全一致）、`ols_cusum`、`bai_perron_mean` |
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

## 実測

[実データの結果は、適用の完了後にこの節へ書きます]
