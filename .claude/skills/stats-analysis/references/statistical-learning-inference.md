# 統計的学習と推論の技法辞書

目的: 教科書の技法を、市場データ(裾が厚い・非定常・自己相関・ラベルが重なる・低いS/N比)の分析で選べる形にまとめた辞書。
出典の読取状況: WebFetchはこの環境のガードで拒否されたため、Codex CLI(gpt-6-luna)経由で目次を確認した(ISLP、What If、Mixtape、scikit-learn User Guide、Statistical Rethinking、BDA目次PDFへのリンク)。ESL・CASIのページは取得不可。各項目の内容は教科書の一般知識に基づく自分の言葉の要約で、章番号は目安。
共通の注意: 市場の収益率は i.i.d. でも正規でもない。標準誤差・p値・CVは、自己相関とラベルの重なりを無視すると過小評価になる。検定やモデルを何本試したかを必ず記録し、多重検定補正(E群)を通す。

略号: ISLP=An Introduction to Statistical Learning、ESL=The Elements of Statistical Learning、CASI=Computer Age Statistical Inference、BDA=Bayesian Data Analysis、SR=Statistical Rethinking、WhatIf=Causal Inference: What If、Mixtape=Causal Inference: The Mixtape、sklearn=scikit-learn User Guide。

## A. 記述統計と頑健統計

### 1. 中央値とMAD(中央絶対偏差)
- 何が分かるか: 外れ値に強い位置と尺度。
- 使う場面: 収益率・スプレッドのスケール推定、ロバストz値。
- 前提と壊れ方: 対称でなくても使えるが、MADは正規で1.4826倍しないと標準偏差に揃わない。崩壊点50%。
- 市場での落とし穴: 裾が厚い系列では標準偏差が不安定でMADが安定するが、ボラティリティ・クラスタリング中は窓内で尺度が変わる。ゼロ収益が多い低頻度データではMAD=0になる。
- コード: `from scipy.stats import median_abs_deviation as mad; s = mad(x, scale="normal"); z = (x - np.median(x)) / s`
- 出典: ISLP 第2章、ESL 第2章(頑健性の議論)。

### 2. トリム平均とウィンザー化
- 何が分かるか: 両端を切る/丸めた後の平均。
- 使う場面: 外れ値込みの収益率の平均推定、特徴量の裾処理。
- 前提と壊れ方: 裾の比率(例5%)の選択に依存。非対称な裾は偏りを生む。
- 市場での落とし穴: 本当の利益源が極端な日にある戦略(トレンド追随)では、ウィンザー化が利益を消す。訓練窓の分位だけで境界を決め、検証へ漏らさない。
- コード: `from scipy.stats import trim_mean; from scipy.stats.mstats import winsorize; m = trim_mean(x, 0.05); w = winsorize(x, limits=(0.01, 0.01))`
- 出典: ESL 第10章(ロバスト損失)・ISLP 第2章。

### 3. Huber M推定(ロバスト回帰)
- 何が分かるか: 大きな残差の影響を抑えた回帰係数。
- 使う場面: 外れ値が混じる収益率の回帰、ベータ推定。
- 前提と壊れ方: 説明変数側の外れ値(高レバレッジ)には弱い。閾値 epsilon の選択が必要。
- 市場での落とし穴: 異常日(ニュース・フラッシュクラッシュ)を一律に下げ重みすると、実際に損益を決める日を無視する。重みの理由を確認する。
- コード: `from sklearn.linear_model import HuberRegressor; m = HuberRegressor(epsilon=1.35).fit(X, y); m.coef_`
- 出典: ESL 第10章、sklearn 線形モデル(Robustness regression)。

### 4. Theil-Sen / RANSAC(高崩壊点の直線あてはめ)
- 何が分かるか: 大量の外れ値がある中での傾きの推定。
- 使う場面: 少数説明変数のロバストなトレンド・ベータ。
- 前提と壊れ方: 次元が高いと計算量が増える。RANSACは確率的で再現性に乱数種が必要。
- 市場での落とし穴: 非定常でレジームごとに傾きが違うと、多数派レジームだけを拾う。
- コード: `from sklearn.linear_model import TheilSenRegressor; m = TheilSenRegressor(random_state=0).fit(X, y)`
- 出典: sklearn 線形モデル(Robustness regression)。

### 5. ロバスト共分散(MCD / Ledoit-Wolf縮小)
- 何が分かるか: 外れ値に強い共分散、または少標本でも条件数が安定する共分散。
- 使う場面: ポートフォリオの共分散、マハラノビス距離による異常検知。
- 前提と壊れ方: MCDは次元が大きいと失敗。縮小は目標行列(単位行列等)の選択に依存。
- 市場での落とし穴: 資産数 > 観測数に近いと標本共分散は特異に近い。危機時に相関が1へ寄る非定常は、固定窓では追えない。
- コード: `from sklearn.covariance import LedoitWolf, MinCovDet; S = LedoitWolf().fit(X).covariance_; mcd = MinCovDet(random_state=0).fit(X)`
- 出典: ESL 第3・14章、sklearn Covariance estimation。

### 6. 分位点・経験分布関数
- 何が分かるか: 分布の形を仮定しない水準(VaR、裾の閾値、分位変換の基礎)。
- 使う場面: リスク量、閾値の設定、条件付き分位の比較。
- 前提と壊れ方: 極端な分位は標本が少なく分散が大きい。
- 市場での落とし穴: 1%分位に必要な標本数は日次で数年分。自己相関があると実効標本数がさらに減る。
- コード: `q = np.quantile(x, [0.01, 0.05, 0.5, 0.95, 0.99]); es = x[x <= q[0]].mean()`
- 出典: ISLP 第2章、CASI 第11章(ブートストラップとの組合せ)。

## B. 分布のあてはめと裾

### 7. Student-t / 混合分布の最尤あてはめ
- 何が分かるか: 厚い裾を持つ分布の自由度・尺度。
- 使う場面: 収益率の周辺分布、尤度に使う誤差分布の選択。
- 前提と壊れ方: 独立同分布を仮定。自由度推定は裾に敏感で、標本が少ないと不安定。
- 市場での落とし穴: ボラティリティ変動(条件付き分散)を無視した無条件のtは、見かけの厚い裾を作る。標準化残差で再あてはめする。
- コード: `from scipy import stats; df, loc, scale = stats.t.fit(x); ll = stats.t.logpdf(x, df, loc, scale).sum()`
- 出典: CASI 第4章(最尤)、BDA 第17章(ロバストモデル)。

### 8. 極値理論: 閾値超過(POT)とGPD
- 何が分かるか: 閾値を超える損失の裾の形(形状パラメータ xi)と尺度。
- 使う場面: 極端な損失・VaR/ESの外挿、裾リスクの比較。
- 前提と壊れ方: 閾値が十分高く超過がほぼ独立であること。閾値が低いと偏り、高いと標本不足。
- 市場での落とし穴: 超過がクラスタ化する(ボラが続く)ので、脱クラスタ(declustering)または条件付き尺度で標準化してから適用する。xi の信頼区間は広い。
- コード: `from scipy.stats import genpareto; u = np.quantile(l, 0.95); ex = l[l > u] - u; xi, _, beta = genpareto.fit(ex, floc=0)`
- 出典: CASI 第5章(最尤の応用)、ESL に直接の章なし。極値理論は別資料(Coles)で補う。

### 9. Hill推定量(裾指数)
- 何が分かるか: パレート型の裾の指数 alpha(小さいほど厚い)。
- 使う場面: 裾の厚さの比較、モーメントが存在するかの目安。
- 前提と壊れ方: 真の分布がパレート型の裾を持つこと。上位k個の選択に非常に敏感(Hillプロット)。
- 市場での落とし穴: 安定して見えるkが無いことが多い。alpha<2 なら分散が無限になり、通常のCI・シャープ比の標準誤差が壊れる。
- コード: `xs = np.sort(l)[::-1]; k = 100; hill = np.mean(np.log(xs[:k]) - np.log(xs[k])); alpha = 1 / hill`
- 出典: CASI 第5章の枠組み。Hillは別資料(de Haan-Ferreira)。

### 10. カーネル密度推定(KDE)
- 何が分かるか: 分布の形のなめらかな推定。
- 使う場面: 多峰性の確認、尤度比、密度比に基づく異常検知。
- 前提と壊れ方: 帯域幅の選択に依存。境界でバイアスが出る。
- 市場での落とし穴: 裾の領域の推定は不安定で、そこが最も重要。外挿はできない。
- コード: `from sklearn.neighbors import KernelDensity; kd = KernelDensity(bandwidth="scott").fit(x[:, None]); ll = kd.score_samples(g[:, None])`
- 出典: ESL 第6章、sklearn Density Estimation。

### 11. QQプロット・平均超過関数による診断
- 何が分かるか: 分布仮定(正規・t・パレート)の当てはまりと裾の傾向。
- 使う場面: モデル化の前の分布確認、閾値の目視決定。
- 前提と壊れ方: 目視は主観的で、標本の揺らぎを区別しにくい。
- 市場での落とし穴: 自己相関・ボラ変動の影響を受けた図を「分布の形」と誤読する。標準化残差で描く。
- コード: `stats.probplot(x, dist=stats.t, sparams=(4,), plot=plt)`
- 出典: ISLP 第3章(診断図)、BDA 第6章(事後予測チェックの考え方)。

## C. ノンパラメトリック検定

### 12. Wilcoxon符号順位検定 / Mann-Whitney U
- 何が分かるか: 位置のずれ(対応あり/なし)の順位に基づく検定。
- 使う場面: 2群の収益率比較、対応のある差(戦略A-戦略B)。
- 前提と壊れ方: 独立性。Mann-Whitneyは形が同じと仮定した位置の差として読む。
- 市場での落とし穴: 日次の収益率は独立でなく、p値が小さく出すぎる。ブロック化した差を使うか並べ替え検定(15)へ。
- コード: `from scipy.stats import wilcoxon, mannwhitneyu; p1 = wilcoxon(a - b).pvalue; p2 = mannwhitneyu(a, b).pvalue`
- 出典: ISLP 第13章(検定の基礎)、CASI 第15章。

### 13. Kolmogorov-Smirnov検定
- 何が分かるか: 分布全体の差(2標本)または仮定分布との差。
- 使う場面: 訓練期と検証期の分布ずれ(共変量シフト)の検査。
- 前提と壊れ方: 母数を推定した後の1標本検定は棄却されにくくなる(Lilliefors補正が必要)。裾に感度が低い。
- 市場での落とし穴: 非定常下では差が出るのが普通で、p値より効果量(KS統計量)を見る。
- コード: `from scipy.stats import ks_2samp; r = ks_2samp(train, test); r.statistic, r.pvalue`
- 出典: CASI 第15章、ESL 第7章(分布の比較は補助的)。

### 14. Anderson-Darling検定
- 何が分かるか: 裾に重みを置いた分布適合度。
- 使う場面: 裾が正規/指数等に合うかの検査。
- 前提と壊れ方: 仮定分布ごとに臨界値が違う。大標本では些細な差も棄却する。
- 市場での落とし穴: 市場データでは常に棄却される。棄却は「正規でない」ことしか言わない。
- コード: `from scipy.stats import anderson; r = anderson(x, dist="norm"); r.statistic, r.critical_values`
- 出典: CASI 第15章の検定の議論。

### 15. 並べ替え(permutation)検定
- 何が分かるか: 帰無(ラベルが交換可能)の下での統計量の分布を作り、p値を得る。
- 使う場面: 戦略とランダム戦略の差、特徴量の予測力の有意性。
- 前提と壊れ方: 交換可能性。時系列では並べ替えが構造を壊す。
- 市場での落とし穴: 素の並べ替えは自己相関を壊し、帰無が簡単すぎる。ブロック並べ替えか、位相ランダム化、シグナルだけをずらす並べ替えを使う。
- コード: `from scipy.stats import permutation_test; r = permutation_test((a, b), lambda x, y: x.mean() - y.mean(), n_resamples=9999)`
- 出典: CASI 第15章、ISLP 第13章。

### 16. 符号検定・ラン検定(方向の当たり率)
- 何が分かるか: 正負の方向が偶然以上に当たるか。
- 使う場面: 方向予測の的中率、ラン長の偏り。
- 前提と壊れ方: 独立な試行を仮定。
- 市場での落とし穴: 的中率55%でも損益はサイズ次第で負になる。重なるラベルは試行数を過大に数える。
- コード: `from scipy.stats import binomtest; binomtest(hits, n, 0.5, alternative="greater").pvalue`
- 出典: ISLP 第13章。

## D. ブートストラップ

### 17. 通常(i.i.d.)ブートストラップとパーセンタイル/BCa CI
- 何が分かるか: 任意の統計量の標準誤差と信頼区間。
- 使う場面: 中央値・シャープ比・分位の不確かさ。
- 前提と壊れ方: i.i.d.。極値や端点の統計量では一致性が崩れる。
- 市場での落とし穴: 自己相関があると区間が狭すぎる。最大・最小の統計量は不可。
- コード: `from scipy.stats import bootstrap; r = bootstrap((x,), np.median, n_resamples=5000, method="BCa"); r.confidence_interval`
- 出典: ISLP 第5章、CASI 第10-11章。

### 18. ブロック・ブートストラップ(移動ブロック)
- 何が分かるか: 自己相関を保った標準誤差。
- 使う場面: 時系列のシャープ比・平均の不確かさ。
- 前提と壊れ方: ブロック長の選択(通常 n^(1/3) 程度から)に依存。弱定常を仮定。
- 市場での落とし穴: ブロック長が短いと依存が残らず、長いと標本が減る。ボラ・クラスタリングの長い記憶には不足しがち。
- コード: `from arch.bootstrap import MovingBlockBootstrap; bs = MovingBlockBootstrap(20, x, seed=0); ci = bs.conf_int(np.mean, 1000)`
- 出典: CASI 第10章(拡張)。ブロック法の原典は別資料(Kunsch、Politis-Romano)。archは外部ライブラリ。

### 19. 定常ブートストラップ
- 何が分かるか: ブロック長を幾何分布でランダム化し、再標本系列も定常になる版。
- 使う場面: ブロック長の選択に不安がある時の既定、SPA検定(25)の内部。
- 前提と壊れ方: 弱定常、平均ブロック長の選択が必要。
- 市場での落とし穴: 構造変化があると定常性が崩れ、窓を区切って適用する。
- コード: `from arch.bootstrap import StationaryBootstrap; bs = StationaryBootstrap(20, x, seed=0); ci = bs.conf_int(np.mean, 1000)`
- 出典: CASI 第10章の発展。原典はPolitis-Romano(1994)。

### 20. ワイルド・ブートストラップ(Rademacher重み)
- 何が分かるか: 不均一分散のある回帰係数の分布。
- 使う場面: 残差のボラが変動する回帰の推論。
- 前提と壊れ方: 説明変数を固定し残差を符号反転。自己相関には別の工夫が必要。
- 市場での落とし穴: 残差の依存構造を壊さない設計にしないと過信になる。
- コード: `w = np.random.choice([-1, 1], size=n); y_star = X @ beta + w * resid; beta_star = np.linalg.lstsq(X, y_star, rcond=None)[0]`
- 出典: CASI 第11章、Mixtape(推論の章の考え方)。

## E. 多重検定

### 21. Bonferroni補正
- 何が分かるか: 全検定で1つでも誤棄却する確率(FWER)を alpha 以下にする。
- 使う場面: 候補が少数の確認的検定。
- 前提と壊れ方: 保守的。検定が相関していると強すぎる。
- 市場での落とし穴: 数千の特徴量では何も残らない。ただし「試した数」の下限として p×m を見る習慣は有用。
- コード: `from statsmodels.stats.multitest import multipletests; rej, p_adj, *_ = multipletests(p, method="bonferroni")`
- 出典: ISLP 第13章。

### 22. Holm法
- 何が分かるか: Bonferroniより検出力が高いFWER制御。
- 使う場面: FWERが必要で、Bonferroniの代替。
- 前提と壊れ方: 任意の依存で有効。
- 市場での落とし穴: 依存を使わないので、強く相関する戦略群では保守的。
- コード: `rej, p_adj, *_ = multipletests(p, method="holm")`
- 出典: ISLP 第13章。

### 23. Benjamini-Hochberg(BH)によるFDR制御
- 何が分かるか: 発見のうち偽の割合(FDR)の期待値を制御。
- 使う場面: 多数の特徴量・戦略から候補を絞る探索。
- 前提と壊れ方: 独立または正の依存(PRDS)。
- 市場での落とし穴: 同じ元データ由来の特徴量は依存が複雑。FDR制御後も、選ばれた集合の効果量は過大(勝者の呪い)なので再検証する。
- コード: `rej, q, *_ = multipletests(p, alpha=0.1, method="fdr_bh")`
- 出典: ISLP 第13章、CASI 第15章。

### 24. Benjamini-Yekutieli(BY)
- 何が分かるか: 任意の依存でも有効なFDR制御。
- 使う場面: 依存の形が不明なとき。
- 前提と壊れ方: BHより保守的(対数補正)。
- 市場での落とし穴: 検出力が大きく下がる。依存が強い市場データの保守的な既定として使える。
- コード: `rej, q, *_ = multipletests(p, alpha=0.1, method="fdr_by")`
- 出典: CASI 第15章。

### 25. White Reality Check / Hansen SPA / Romano-Wolf
- 何が分かるか: 多数の戦略の最良がベンチマークに勝つか、データスヌーピングを補正して検定する。
- 使う場面: 多数の候補ルールから最良を選んだ後の有意性。
- 前提と壊れ方: 定常ブートストラップ(19)で損益差の依存を保存。RCは劣悪な戦略に結果が左右される。SPAは劣悪な候補を除き改善。Romano-Wolfはstepwiseで個別に棄却できる。
- 市場での落とし穴: 候補集合の定義を事前に固定しないと意味がない。試した全候補を含めること。
- コード: `from arch.bootstrap import SPA; spa = SPA(bench_loss, model_losses, reps=1000); spa.compute(); spa.pvalues`
- 出典: 原典はWhite(2000)、Hansen(2005)、Romano-Wolf(2005)。ISLP 第13章が多重検定の入口。

### 26. ノックオフ(knockoff)フィルタ
- 何が分かるか: 本物の特徴量とそっくりな偽物と競わせ、FDRを制御して変数選択する。
- 使う場面: 多数の特徴量から有効なものを選ぶとき。
- 前提と壊れ方: 特徴量の分布を近似する必要(Gaussian近似など)。標本数 > 次元が基本。
- 市場での落とし穴: 非定常・厚い裾でノックオフ生成の前提が崩れる。結果は目安として扱う。
- コード: `# 外部ライブラリ(knockpy)の利用が一般的\nfrom knockpy import KnockoffFilter; kf = KnockoffFilter(fstat="lasso"); sel = kf.forward(X, y, fdr=0.1)`
- 出典: CASI 第15-16章(選択後推論の流れ)、原典Barber-Candes(2015)。

### 27. Deflated Sharpe比(試行回数補正)
- 何が分かるか: 試行数と非正規性を考慮した、最良戦略のシャープ比の有意性。
- 使う場面: 多数の設定を試した結果の最良の評価。
- 前提と壊れ方: 試行数と分散の見積もりに依存。
- 市場での落とし穴: 試行数の過少申告が最大の罠。試した全ての設定をログに残す。
- コード: `# 期待最大SR ≈ sqrt(V)*((1-g)*z(1-1/N)+g*z(1-1/(N*e))); SRがそれを超えるかを検定`
- 出典: 原典Bailey-Lopez de Prado(2014)。ISLP 第13章が一般論。

## F. 効果量・信頼区間・検出力

### 28. 効果量(Cohen's d / 相関 / AUC)
- 何が分かるか: p値でなく大きさ。
- 使う場面: 特徴量やシグナルの強さの比較。
- 前提と壊れ方: 分布の形で意味が変わる。
- 市場での落とし穴: S/N比が低く、情報係数(IC)0.02〜0.05が現実的な水準。大きな効果量は漏洩を疑う。
- コード: `d = (a.mean() - b.mean()) / np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)`
- 出典: ISLP 第3・13章。

### 29. 信頼区間(解析的 / ブートストラップ / HAC)
- 何が分かるか: 推定の不確かさの範囲。
- 使う場面: 平均収益・係数・シャープ比の報告。
- 前提と壊れ方: 漸近正規と依存構造の扱いに依存。
- 市場での落とし穴: 自己相関・不均一分散を考慮したNewey-West(HAC)標準誤差かブロック法を使う。ラグ数は標本数の関数で選ぶ。
- コード: `import statsmodels.api as sm; r = sm.OLS(y, sm.add_constant(X)).fit(cov_type="HAC", cov_kwds={"maxlags": 10}); r.conf_int()`
- 出典: ISLP 第3章、CASI 第11章。

### 30. 検出力とサンプルサイズ
- 何が分かるか: 効果量・有意水準・標本数・検出力の関係。
- 使う場面: 期待するエッジを検出するのに必要な期間の見積もり。
- 前提と壊れ方: 効果量の事前見積もりが必要で、不確か。
- 市場での落とし穴: 年率シャープ0.5の戦略をt=2で見分けるのに約16年かかる(目安: T ≈ (z/SR)^2 年)。短期の結果は検出力不足で、成功も失敗も語れない。
- コード: `from statsmodels.stats.power import TTestPower; n = TTestPower().solve_power(effect_size=0.1, alpha=0.05, power=0.8)`
- 出典: ISLP 第13章、CASI 第15章。

### 31. 自己相関を考慮した実効標本数
- 何が分かるか: 依存で目減りした、独立換算の標本数。
- 使う場面: ラベルが重なる(保有期間>1)データの有効なn。
- 前提と壊れ方: 自己相関の推定の精度に依存。
- 市場での落とし穴: h日先ラベルを毎日作ると実効nは約 n/h。CVや検定のn をそのまま使わない。
- コード: `from statsmodels.tsa.stattools import acf; r = acf(x, nlags=20); n_eff = len(x) / (1 + 2 * r[1:].sum())`
- 出典: BDA 第11章(MCMCの有効標本数と同じ考え方)。

## G. ベイズ

### 32. 共役事前分布と事後分布(Beta-二項、正規)
- 何が分かるか: データで更新された信念の分布。
- 使う場面: 勝率・的中率の不確かさ、少数標本。
- 前提と壊れ方: 尤度モデルと事前分布の妥当性。
- 市場での落とし穴: 非定常では古いデータの重みを下げる(割引)。事前を強くしすぎると過小反応。
- コード: `from scipy.stats import beta; post = beta(1 + wins, 1 + n - wins); post.interval(0.9)`
- 出典: BDA 第2-3章、SR 第2章。

### 33. 階層モデルと部分プーリング(縮小)
- 何が分かるか: グループ(銘柄・戦略)ごとの効果を全体に引き寄せて推定する。
- 使う場面: 多数銘柄の少データ推定、戦略群の真の効果の推定。
- 前提と壊れ方: 交換可能性、グループ間の分散の推定。
- 市場での落とし穴: 勝者の呪いへの強力な対策。最良の戦略の効果を自動的に割り引く。共通の市場要因が残ると独立でない。
- コード: `import pymc as pm\nwith pm.Model():\n  mu = pm.Normal("mu", 0, 1); tau = pm.HalfNormal("tau", 1)\n  th = pm.Normal("th", mu, tau, shape=J)\n  pm.Normal("y", th, se, observed=y)\n  idata = pm.sample()`
- 出典: BDA 第5章、SR 第13章。

### 34. 事前分布の選択(弱情報事前・正則化事前)
- 何が分かるか: 事前が推定へ与える影響。
- 使う場面: 係数の事前(平均0、狭い分散)をL2/L1正則化の確率版として使う。
- 前提と壊れ方: 事前が不適切だと偏る。事前予測チェックで確認。
- 市場での落とし穴: S/N比が低い領域では事前が結論を決める。効果量の現実的な上限(上記28)を事前に反映する。
- コード: `# 事前予測: with model: pm.sample_prior_predictive() で事前が非現実的な収益を生まないか確認`
- 出典: BDA 第2章、SR 第4章。

### 35. 事後予測チェック(PPC)
- 何が分かるか: モデルが再現できない観測の特徴。
- 使う場面: モデル不備の発見(裾、自己相関、ボラ変動)。
- 前提と壊れ方: 検査統計量の選び方に依存。
- 市場での落とし穴: 平均だけでなく、最大ドローダウン、分位、ACFで検査する。
- コード: `pm.sample_posterior_predictive(idata, extend_inferencedata=True); az.plot_ppc(idata)`
- 出典: BDA 第6章、SR 第3章。

### 36. ベイズ因子
- 何が分かるか: 2つのモデルへのデータの支持の比。
- 使う場面: 点仮説の比較(効果ゼロ対あり)。
- 前提と壊れ方: 事前分布に非常に敏感。周辺尤度の計算が難しい。
- 市場での落とし穴: 事前の幅で結論が反転する。予測性能(37)の比較を優先する。
- コード: `# BIC近似: bf ≈ exp((bic1 - bic0)/2) (単位情報事前の近似)`
- 出典: BDA 第7章、SR 第7章(批判的)。

### 37. WAIC / PSIS-LOO(予測性能による比較)
- 何が分かるか: 未知データでの対数予測密度の推定。
- 使う場面: ベイズモデルの比較。
- 前提と壊れ方: 観測が条件付き独立。Pareto k診断が悪いと不安定。
- 市場での落とし穴: 時系列では通常のLOOが未来を使うため、先読みLOO(LFO、逐次)を使う。
- コード: `import arviz as az; az.loo(idata); az.compare({"a": ia, "b": ib}, ic="loo")`
- 出典: BDA 第7章、SR 第7章。

### 38. MCMC診断(R-hat / ESS / 発散)
- 何が分かるか: サンプリングが収束し信頼できるか。
- 使う場面: ベイズ推定の結果を使う前の必須確認。
- 前提と壊れ方: 複数チェーンが必要。
- 市場での落とし穴: 裾が厚く階層が深いと発散が出やすい。非中心化パラメータ化やt尤度で直す。
- コード: `az.summary(idata, var_names=["mu", "tau"])[["r_hat", "ess_bulk"]]`
- 出典: BDA 第11-12章、SR 第9章。

### 39. ベイズ線形回帰とARD/ホースシュー事前
- 何が分かるか: 係数のスパース性を事前で表現した推定。
- 使う場面: 多数の特徴量から少数の有効なものを不確かさ付きで選ぶ。
- 前提と壊れ方: 事前の尺度設定が結果を左右する。
- 市場での落とし穴: 低S/Nでは全部ゼロへ縮む(正しい挙動の場合が多い)。
- コード: `from sklearn.linear_model import ARDRegression; m = ARDRegression().fit(X, y); m.coef_`
- 出典: ESL 第3章(縮小)、sklearn Bayesian Regression。

## H. 正則化

### 40. Ridge回帰
- 何が分かるか: 係数を縮小して分散を下げた線形モデル。
- 使う場面: 多重共線性の強い特徴量、p が n に近い問題。
- 前提と壊れ方: 特徴量の標準化が必須。スパースにはならない。
- 市場での落とし穴: 窓内の標準化に未来を使わない。lambda は時系列CVで選ぶ。
- コード: `from sklearn.linear_model import RidgeCV; from sklearn.pipeline import make_pipeline; from sklearn.preprocessing import StandardScaler; m = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 4, 20))).fit(X, y)`
- 出典: ISLP 第6章、ESL 第3章。

### 41. Lasso
- 何が分かるか: 係数のスパース化を伴う変数選択。
- 使う場面: 多数の候補特徴量から少数を選ぶ。
- 前提と壊れ方: 相関する特徴量から恣意的に1つだけ選ぶ。選択は不安定。
- 市場での落とし穴: 窓ごとに選ばれる変数が入れ替わる。選択頻度(安定性選択)を見る。
- コード: `from sklearn.linear_model import LassoCV; m = LassoCV(cv=TimeSeriesSplit(5)).fit(Xs, y); np.flatnonzero(m.coef_)`
- 出典: ISLP 第6章、ESL 第3章。

### 42. Elastic Net
- 何が分かるか: L1とL2の混合で、相関特徴量をまとめて選ぶ。
- 使う場面: 相関の強い特徴量群(複数のモメンタム窓など)。
- 前提と壊れ方: 2つのハイパーパラメータ(alpha、l1_ratio)。
- 市場での落とし穴: 探索範囲が広いと CV 自体への過学習。探索数を試行数へ数える。
- コード: `from sklearn.linear_model import ElasticNetCV; m = ElasticNetCV(l1_ratio=[.2, .5, .8], cv=TimeSeriesSplit(5)).fit(Xs, y)`
- 出典: ISLP 第6章、ESL 第3章。

### 43. 適応Lasso(adaptive lasso)
- 何が分かるか: 初期推定で重みを付け直し、選択の一致性を改善したLasso。
- 使う場面: 真のスパース構造の回復を狙うとき。
- 前提と壊れ方: 初期推定(Ridge/OLS)が妥当であること。
- 市場での落とし穴: 初期推定がノイズだと重みが誤る。
- コード: `w = 1 / (np.abs(RidgeCV().fit(Xs, y).coef_) + 1e-6); m = LassoCV().fit(Xs / w, y); coef = m.coef_ / w`
- 出典: ESL 第3章(Lassoの拡張)、原典Zou(2006)。

### 44. グループLasso
- 何が分かるか: 特徴量群(同じ指標の複数ラグ等)をまとめて選択/除外する。
- 使う場面: カテゴリのダミー変数群、同一情報源のラグ群。
- 前提と壊れ方: グループ分けが適切であること。
- 市場での落とし穴: グループが大きいと全体が残りやすい。
- コード: `# 外部: from group_lasso import GroupLasso; m = GroupLasso(groups=g, group_reg=0.05).fit(Xs, y)`
- 出典: ESL 第3章の拡張、原典Yuan-Lin(2006)。

### 45. 勾配ブースティング等の暗黙的正則化(学習率・早期停止・縮小)
- 何が分かるか: 小さな学習率と早期停止で複雑さを制御する。
- 使う場面: 表形式データの非線形予測。
- 前提と壊れ方: 木の深さ・数・学習率の相互作用。
- 市場での落とし穴: 浅い木(深さ2〜4)・低学習率・サブサンプル・min_samples_leaf大が低S/N比の定番。早期停止の検証集合を時間順で分ける。
- コード: `from sklearn.ensemble import HistGradientBoostingRegressor; m = HistGradientBoostingRegressor(learning_rate=0.03, max_depth=3, min_samples_leaf=200, early_stopping=True, validation_fraction=0.2).fit(X, y)`
- 出典: ESL 第10章、ISLP 第8章。

## I. 次元削減

### 46. 主成分分析(PCA)
- 何が分かるか: 分散を最大化する直交軸と寄与率。
- 使う場面: 資産群の共通因子、特徴量の次元削減、ノイズ除去。
- 前提と壊れ方: 線形、尺度に敏感(標準化)、分散=情報とは限らない。
- 市場での落とし穴: 第1主成分は市場要因になりやすい。窓ごとに軸が回転・符号反転する。固有値の分布をランダム行列(Marchenko-Pastur)と比べ、ノイズの軸を除く。
- コード: `from sklearn.decomposition import PCA; p = PCA(n_components=0.9).fit(Xs); p.explained_variance_ratio_`
- 出典: ISLP 第12章、ESL 第14章。

### 47. 因子分析
- 何が分かるか: 観測変数を共通因子と固有分散へ分解する潜在因子モデル。
- 使う場面: 共通リスク因子の抽出。
- 前提と壊れ方: 因子数の選択と回転の不定性。
- 市場での落とし穴: 因子の解釈は不安定で、時期で変わる。
- コード: `from sklearn.decomposition import FactorAnalysis; f = FactorAnalysis(n_components=3).fit(Xs); f.components_`
- 出典: ESL 第14章、sklearn Decomposition。

### 48. 独立成分分析(ICA)
- 何が分かるか: 統計的に独立な非ガウス成分への分離。
- 使う場面: 混合信号の分離(複数要因が混ざる系列)。
- 前提と壊れ方: 成分が非ガウスで独立。順序と符号が不定。
- 市場での落とし穴: 成分は安定性が低く、解釈が恣意的になりやすい。
- コード: `from sklearn.decomposition import FastICA; s = FastICA(n_components=4, random_state=0).fit_transform(Xs)`
- 出典: ESL 第14章。

### 49. 非負値行列分解(NMF)
- 何が分かるか: 非負の部品の加法的な組合せへの分解。
- 使う場面: 出来高プロファイルやテキストのトピック。
- 前提と壊れ方: 非負データ。初期値依存の局所解。
- 市場での落とし穴: 収益率は符号があり直接は不可。
- コード: `from sklearn.decomposition import NMF; m = NMF(n_components=5, init="nndsvda", random_state=0).fit(V)`
- 出典: ESL 第14章、sklearn Decomposition。

### 50. スパースPCA
- 何が分かるか: 負荷量をスパース化したPCAで解釈しやすい軸。
- 使う場面: 軸を少数の資産・特徴量で説明したいとき。
- 前提と壊れ方: 直交性や寄与率の最適性は失う。
- 市場での落とし穴: 窓ごとに構成銘柄が入れ替わる。
- コード: `from sklearn.decomposition import SparsePCA; m = SparsePCA(n_components=3, alpha=1, random_state=0).fit(Xs)`
- 出典: ESL 第14章。

### 51. ロバストPCA(低ランク+スパース分解)
- 何が分かるか: 低ランクの共通構造とスパースな異常成分の分離。
- 使う場面: 異常日が混じる共通因子の抽出。
- 前提と壊れ方: 低ランク+疎の仮定。スケールが大きいと計算が重い。
- 市場での落とし穴: スパース成分=ニュース日のとき、それが実際の損益源である可能性。
- コード: `# 外部実装(主成分追跡 PCP)を使う。簡易には MCD(5) の外れ度で行を除いて PCA`
- 出典: 原典Candes ほか(2011)。ESL 第14章が背景。

### 52. t-SNE / UMAP(可視化)
- 何が分かるか: 高次元データの局所構造の2次元表示。
- 使う場面: 探索的な可視化のみ。
- 前提と壊れ方: 距離・クラスタの大きさは解釈できない。パラメータ依存。
- 市場での落とし穴: 特徴量として使うとCV漏洩になりやすい。時間順の分離を確認する。
- コード: `from sklearn.manifold import TSNE; z = TSNE(perplexity=30, random_state=0).fit_transform(Xs)`
- 出典: sklearn Manifold learning。

## J. クラスタリング

### 53. K-means
- 何が分かるか: 距離最小のK個のグループ。
- 使う場面: 市場レジームの粗い分類、銘柄のグループ化。
- 前提と壊れ方: 球形・等分散のクラスタ、Kを事前指定、初期値依存。
- 市場での落とし穴: 常にクラスタを返す。安定性(再標本化での一致、ARI)で確認し、将来データへの割当の持続性を見る。
- コード: `from sklearn.cluster import KMeans; km = KMeans(4, n_init=20, random_state=0).fit(Xs); km.labels_`
- 出典: ISLP 第12章、ESL 第14章。

### 54. ガウス混合モデル(GMM)
- 何が分かるか: 確率的な軟クラスタと各成分の共分散。
- 使う場面: ボラ別のレジーム(低ボラ/高ボラ)、混合分布による裾の表現。
- 前提と壊れ方: 成分数をBIC(70)で選ぶ。特異な共分散に注意。
- 市場での落とし穴: 時間順を無視して独立に扱うため、レジームが頻繁に切り替わって見える。隠れマルコフ(HMM)で持続性を入れる。
- コード: `from sklearn.mixture import GaussianMixture; g = GaussianMixture(3, covariance_type="full", random_state=0).fit(Xs); g.bic(Xs)`
- 出典: ESL 第8・14章、sklearn Mixture。

### 55. 階層的クラスタリング
- 何が分かるか: 樹形図によるマルチスケールのグループ構造。
- 使う場面: 資産の階層構造、階層的リスクパリティの前段。
- 前提と壊れ方: 連結法(単・完全・Ward)で結果が変わる。
- 市場での落とし穴: 距離には相関 d=sqrt((1-rho)/2) を使う。相関の推定誤差が構造を変える。
- コード: `from scipy.cluster.hierarchy import linkage, fcluster; d = np.sqrt((1 - C) / 2); Z = linkage(d[np.triu_indices_from(d, 1)], "ward"); fcluster(Z, 5, "maxclust")`
- 出典: ISLP 第12章、ESL 第14章。

### 56. DBSCAN / HDBSCAN
- 何が分かるか: 密度の高い領域のクラスタとノイズ点。
- 使う場面: 形が不規則なクラスタ、外れ値の分離。
- 前提と壊れ方: eps と min_samples が必要で、密度が一様でないと失敗。次元が高いと距離が効かない。
- 市場での落とし穴: スケールが違う特徴量で距離が一部に支配される。標準化必須。
- コード: `from sklearn.cluster import DBSCAN; lab = DBSCAN(eps=0.8, min_samples=20).fit_predict(Xs)`
- 出典: sklearn Clustering。

### 57. スペクトラル・クラスタリング
- 何が分かるか: 類似度グラフの固有ベクトルによる非凸クラスタ。
- 使う場面: 類似度行列(相関ネットワーク)からのグループ分け。
- 前提と壊れ方: 類似度の定義とKの指定に依存。大規模では計算が重い。
- 市場での落とし穴: 負の相関の扱い(絶対値か変換か)で構造が変わる。
- コード: `from sklearn.cluster import SpectralClustering; lab = SpectralClustering(4, affinity="precomputed").fit_predict(np.abs(C))`
- 出典: ESL 第14章。

## K. 木とアンサンブル

### 58. 決定木と剪定
- 何が分かるか: 条件分岐による解釈しやすい非線形規則。
- 使う場面: ルール抽出、レジーム条件の探索。
- 前提と壊れ方: 分散が大きく不安定。深いと過学習。
- 市場での落とし穴: 小さなデータ変化で分岐が変わる。木の「ルール」を戦略と見なさない。
- コード: `from sklearn.tree import DecisionTreeRegressor; t = DecisionTreeRegressor(max_depth=3, min_samples_leaf=200).fit(X, y)`
- 出典: ISLP 第8章、ESL 第9章。

### 59. ランダムフォレスト
- 何が分かるか: 木の平均による、分散の小さい非線形予測と袋外(OOB)誤差。
- 使う場面: 特徴量の相互作用を含む表形式予測。
- 前提と壊れ方: 外挿はできない。相関する特徴量で重要度が分散。
- 市場での落とし穴: OOB誤差は重なるラベルの下で楽観的(近い行が木の内外に分かれる)。サンプル重複を考慮した袋詰め(逐次ブートストラップ)や max_samples を小さくする。
- コード: `from sklearn.ensemble import RandomForestRegressor; m = RandomForestRegressor(300, min_samples_leaf=100, max_features=0.3, max_samples=0.3, n_jobs=2, random_state=0).fit(X, y)`
- 出典: ISLP 第8章、ESL 第15章。

### 60. Extra-Trees
- 何が分かるか: 分割点もランダムにして分散をさらに減らす木アンサンブル。
- 使う場面: ノイズの多い特徴量での頑健な予測。
- 前提と壊れ方: 無関係な特徴量が多いと精度が落ちる場合も。
- 市場での落とし穴: 低S/N比ではRFより安定することがある。比較は同じCVで。
- コード: `from sklearn.ensemble import ExtraTreesRegressor; m = ExtraTreesRegressor(300, min_samples_leaf=100, max_features=0.3, random_state=0).fit(X, y)`
- 出典: sklearn Ensembles、ESL 第15章の周辺。

### 61. 勾配ブースティング(GBM / XGBoost / LightGBM)
- 何が分かるか: 残差を逐次学習する強力な非線形予測。
- 使う場面: 表形式の特徴量からの予測。
- 前提と壊れ方: ハイパーパラメータが多く過学習しやすい。
- 市場での落とし穴: 正則化(45)を強く。ラベルの重なりでCVが漏れる(71-73)。単調性制約で経済的に妥当な方向を強制できる。
- コード: `from sklearn.ensemble import HistGradientBoostingClassifier; m = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.03, l2_regularization=10, monotonic_cst=None).fit(X, y)`
- 出典: ESL 第10章、ISLP 第8章。

## L. カーネル法・SVM・ガウス過程

### 62. サポートベクターマシン(SVM)
- 何が分かるか: マージン最大化による分類/回帰境界(カーネルで非線形)。
- 使う場面: 中規模の分類問題。
- 前提と壊れ方: スケーリング必須。Cとgammaの選択。確率は後付け。
- 市場での落とし穴: 標本数が増えると遅い。出力のスコアは較正されていない(74)。
- コード: `from sklearn.svm import SVC; from sklearn.pipeline import make_pipeline; from sklearn.preprocessing import StandardScaler; m = make_pipeline(StandardScaler(), SVC(C=1, kernel="rbf")).fit(X, y)`
- 出典: ISLP 第9章、ESL 第12章。

### 63. カーネルリッジ回帰
- 何が分かるか: カーネルによる非線形回帰の閉形式解。
- 使う場面: 中小規模の非線形回帰、ガウス過程の代替。
- 前提と壊れ方: n^3 の計算量、ハイパーパラメータ依存。
- 市場での落とし穴: カーネルの形が時間不変の関係を仮定する。
- コード: `from sklearn.kernel_ridge import KernelRidge; m = KernelRidge(alpha=1.0, kernel="rbf", gamma=0.1).fit(X, y)`
- 出典: ESL 第5・12章。

### 64. ガウス過程回帰
- 何が分かるか: 関数の事後分布と予測の不確かさ。
- 使う場面: 少数データでの滑らかな関数推定、ベイズ最適化。
- 前提と壊れ方: カーネル選択、n^3。
- 市場での落とし穴: ノイズ項(WhiteKernel)を大きく許さないとデータに過剰適合する。
- コード: `from sklearn.gaussian_process import GaussianProcessRegressor as G; from sklearn.gaussian_process.kernels import RBF, WhiteKernel; m = G(RBF() + WhiteKernel()).fit(X, y); mu, sd = m.predict(Xt, return_std=True)`
- 出典: ESL 第5章、BDA 第21章。

## M. ニューラルネット

### 65. 多層パーセプトロン(正則化・早期停止)
- 何が分かるか: 非線形関数の柔軟な近似。
- 使う場面: 多数特徴量の非線形予測、表現学習。
- 前提と壊れ方: 大量データ・調整が必要。
- 市場での落とし穴: 低S/N比で簡単にノイズを暗記する。重み減衰・ドロップアウト・小さなネット・アンサンブル平均(複数seed)が必須。
- コード: `from sklearn.neural_network import MLPRegressor; m = MLPRegressor((32, 16), alpha=1e-2, early_stopping=True, random_state=0).fit(Xs, y)`
- 出典: ISLP 第10章、ESL 第11章。

### 66. オートエンコーダ(再構成誤差・潜在表現)
- 何が分かるか: 圧縮した表現と、再構成できない異常度。
- 使う場面: 非線形の次元削減、異常検知。
- 前提と壊れ方: 訓練分布に似たデータのみ再構成できる。
- 市場での落とし穴: 非定常で再構成誤差が常に増えるため、異常の閾値がドリフトする。標準化の窓に未来を入れない。
- コード: `from sklearn.neural_network import MLPRegressor; ae = MLPRegressor((8, 3, 8), early_stopping=True).fit(Xs, Xs); err = ((ae.predict(Xs) - Xs) ** 2).mean(1)`
- 出典: ESL 第14章、ISLP 第10章。

## N. 特徴量重要度と解釈

### 67. 順列重要度
- 何が分かるか: 特徴量をシャッフルしたときの検証性能の低下。
- 使う場面: モデル非依存の重要度。
- 前提と壊れ方: 相関する特徴量が互いを補うため、重要度が過小評価される。
- 市場での落とし穴: 検証用データ(時間的に後)で計算し、訓練データで計算しない。相関特徴はグループ単位でシャッフルする。
- コード: `from sklearn.inspection import permutation_importance; r = permutation_importance(m, Xv, yv, n_repeats=20, random_state=0); r.importances_mean`
- 出典: ESL 第15章、sklearn Inspection。

### 68. SHAP値
- 何が分かるか: 予測への各特徴量の寄与の分解(Shapley値)。
- 使う場面: 木モデルの説明、個別予測の分解。
- 前提と壊れ方: 特徴量の相関下で寄与の解釈が曖昧。因果ではない。
- 市場での落とし穴: SHAPの大きさ=経済的重要とは限らない。時期別に安定かを見る。
- コード: `import shap; e = shap.TreeExplainer(m); sv = e.shap_values(Xv); np.abs(sv).mean(0)`
- 出典: 原典Lundberg-Lee(2017)。ESL 第10章(木の解釈)の周辺。

### 69. 部分依存図(PDP)とICE
- 何が分かるか: 1特徴量を動かしたときの平均/個別の予測変化。
- 使う場面: 非線形効果の形、相互作用の確認(ICEの散らばり)。
- 前提と壊れ方: 特徴量が独立でないと非現実的な点を評価する。
- 市場での落とし穴: 非定常で形が時期により反転する。時期別に描く。
- コード: `from sklearn.inspection import PartialDependenceDisplay; PartialDependenceDisplay.from_estimator(m, Xv, [0, 1], kind="both")`
- 出典: ESL 第10章、sklearn Inspection。

### 70. 単純な代替モデルとの比較(説明の基準線)
- 何が分かるか: 複雑なモデルが線形モデルに対して付加価値を持つか。
- 使う場面: 重要度・説明の前に、モデルが必要かの確認。
- 前提と壊れ方: 同じCV・同じ特徴量で比較。
- 市場での落とし穴: 低S/N比では単純な線形/縮小モデルが勝つことが多い。
- コード: `from sklearn.dummy import DummyRegressor; base = DummyRegressor().fit(X, y); # 同じfoldでR2_oos(m) - R2_oos(base)`
- 出典: ISLP 第2章(バイアスと分散のトレードオフ)。

## O. 交差検証と評価

### 71. 時系列CV(拡張窓/ローリング窓)
- 何が分かるか: 時間順を守った汎化性能。
- 使う場面: 時系列の通常の評価。
- 前提と壊れ方: 過去の関係が未来に及ぶこと。
- 市場での落とし穴: ラベルが将来の期間を使う場合、訓練末尾と検証先頭が重なる(72)。
- コード: `from sklearn.model_selection import TimeSeriesSplit; cv = TimeSeriesSplit(5, gap=20)`
- 出典: ISLP 第5章、sklearn Cross-validation。

### 72. パージとエンバーゴ
- 何が分かるか: 検証期間と重なるラベルを持つ訓練標本を除く(パージ)、直後を空ける(エンバーゴ)。
- 使う場面: ラベルが h 日先の収益率など、期間が重なる場合。
- 前提と壊れ方: 各標本のラベルの時間区間が既知。
- 市場での落とし穴: 除かないと漏洩で性能が大幅に過大になる。gap ≥ ラベル期間。
- コード: `# 検証区間 [a,b] に対し訓練から t_end>=a かつ t_start<=b+embargo の行を除外\nmask = (t_end < a) | (t_start > b + emb)`
- 出典: 原典Lopez de Prado(2018)。ISLP 第5章が一般論。

### 73. CPCV(組合せパージCV)
- 何が分かるか: 複数の経路に分けた検証で、1本の履歴に依存しない性能分布。
- 使う場面: 戦略の性能の分布を見たい、過学習確率(PBO)を測りたい。
- 前提と壊れ方: 計算量が組合せで増える。
- 市場での落とし穴: パージ(72)と併用。経路は独立ではない。
- コード: `from itertools import combinations; folds = np.array_split(np.arange(n), 8); paths = list(combinations(range(8), 2))  # 各組を検証、残りを訓練(パージ)`
- 出典: 原典Lopez de Prado(2018)。

### 74. 入れ子CV(ネスト)
- 何が分かるか: ハイパーパラメータ選択とモデル評価の分離による偏りの少ない性能。
- 使う場面: 調整後の性能を報告するとき。
- 前提と壊れ方: 内側も外側も時間順とパージを守る。
- 市場での落とし穴: 外側の結果を見て内側の設定を変えると、結局漏れる。最終の保持期間(ホールドアウト)は1回だけ使う。
- コード: `from sklearn.model_selection import GridSearchCV, cross_val_score; g = GridSearchCV(est, grid, cv=TimeSeriesSplit(4)); cross_val_score(g, X, y, cv=TimeSeriesSplit(5))`
- 出典: ISLP 第5章、ESL 第7章。

## P. 較正と共形予測

### 75. 確率の較正(Platt / isotonic)
- 何が分かるか: モデルの出力確率を実際の頻度に合わせる。
- 使う場面: 確率に基づく賭け金配分、閾値決定。
- 前提と壊れ方: 較正用データが別に必要。isotonicは標本が少ないと過学習。
- 市場での落とし穴: 較正は非定常で劣化する。時間順の較正集合で定期的に再較正する。
- コード: `from sklearn.calibration import CalibratedClassifierCV; c = CalibratedClassifierCV(m, method="sigmoid", cv=TimeSeriesSplit(3)).fit(X, y)`
- 出典: sklearn Probability calibration、ESL 第7章。

### 76. 信頼性曲線とBrierスコア
- 何が分かるか: 確率の当たり具合(較正と鋭さ)。
- 使う場面: 較正の診断。
- 前提と壊れ方: ビン分けに依存。
- 市場での落とし穴: 基準率(約50%)近辺に集中する出力が普通で、鋭さは小さい。
- コード: `from sklearn.calibration import calibration_curve; from sklearn.metrics import brier_score_loss; calibration_curve(y, p, n_bins=10); brier_score_loss(y, p)`
- 出典: sklearn Probability calibration。

### 77. 共形予測(split conformal)
- 何が分かるか: 分布仮定なしで、指定被覆率を持つ予測区間。
- 使う場面: 予測の不確かさの区間、閾値に基づく取引判断。
- 前提と壊れ方: 交換可能性。
- 市場での落とし穴: 時系列では交換可能性が崩れ、被覆率が保てない。適応的共形(ACI)や直近の残差で更新する。
- コード: `res = np.abs(yc - m.predict(Xc)); q = np.quantile(res, np.ceil((len(res)+1)*0.9)/len(res)); lo, hi = m.predict(Xt) - q, m.predict(Xt) + q`
- 出典: 原典Vovk ほか。ESL 第7章が背景。

## Q. モデル選択

### 78. AIC / BIC
- 何が分かるか: 尤度に複雑さのペナルティを加えた比較基準(AICは予測、BICは真のモデル選択寄り)。
- 使う場面: ARMAの次数、GMMの成分数、回帰の変数選択。
- 前提と壊れ方: 尤度が正しく指定されていること。
- 市場での落とし穴: 厚い裾で尤度が誤っていると過剰な成分を選ぶ。BICの方が保守的で既定に向く。
- コード: `from sklearn.mixture import GaussianMixture; bic = [GaussianMixture(k, random_state=0).fit(Xs).bic(Xs) for k in range(1, 7)]`
- 出典: ISLP 第6章、ESL 第7章。

### 79. 最小記述長(MDL)
- 何が分かるか: データを最も短く記述するモデル(複雑さの情報論的な定式化)。
- 使う場面: モデル複雑さの理論的な根拠。
- 前提と壊れ方: 符号化の選び方に依存。
- 市場での落とし穴: 実務ではBICと同様に使う(ほぼ同じ形)。
- コード: `# MDL ≈ -loglik + 0.5 * k * np.log(n) (BICと同値の近似)`
- 出典: ESL 第7章。

## R. 欠損・外れ値処理・変換

### 80. 欠損値の補完(単純/反復/多重補完)
- 何が分かるか: 欠損の機構(MCAR/MAR/MNAR)に応じた補完。
- 使う場面: 欠損のある特徴量。
- 前提と壊れ方: MARを仮定した補完が多い。
- 市場での落とし穴: 前方補完は許されるが、後方補完・全期間の平均は未来を使う。欠損の有無自体が情報(指示変数を追加)。
- コード: `from sklearn.impute import SimpleImputer; imp = SimpleImputer(strategy="median", add_indicator=True).fit(Xtr); Xte2 = imp.transform(Xte)`
- 出典: ISLP 第12章(行列補完)、SR 第15章、BDA 第18章。

### 81. 外れ値の検出と処理(IQR / ロバストz / 分位クリップ)
- 何が分かるか: 異常値の候補。
- 使う場面: データクレンジング。
- 前提と壊れ方: 外れ値が誤り(ティックの誤り)か実際の現象かを区別する必要。
- 市場での落とし穴: 誤ったティックは除き、実際の暴落日は残す。閾値は訓練期間のみで決める。
- コード: `med = np.median(x); s = mad(x, scale="normal"); x_c = np.clip(x, med - 5 * s, med + 5 * s)`
- 出典: ISLP 第3章(外れ値・高レバレッジ)。

### 82. Box-Cox / Yeo-Johnson変換
- 何が分かるか: 歪みを減らして対称に近づける冪変換。
- 使う場面: 正の歪んだ特徴量(出来高など)の整形。
- 前提と壊れ方: Box-Coxは正の値のみ。パラメータは訓練で推定。
- 市場での落とし穴: 非定常でパラメータが時間で変わる。単純なlog変換で十分なことが多い。
- コード: `from sklearn.preprocessing import PowerTransformer; pt = PowerTransformer("yeo-johnson").fit(Xtr); Xt = pt.transform(Xte)`
- 出典: ISLP 第3章(変数変換)、sklearn Preprocessing。

### 83. 分位変換・順位変換
- 何が分かるか: 分布を一様/正規に写す単調変換。
- 使う場面: 外れ値に強い特徴量、横断面の順位化。
- 前提と壊れ方: 値の大きさの情報を捨てる。
- 市場での落とし穴: 横断面(同時点の銘柄間)で順位化すれば未来漏れを避けやすい。時系列方向の分位は訓練窓のみで。
- コード: `from sklearn.preprocessing import QuantileTransformer; q = QuantileTransformer(output_distribution="normal").fit(Xtr); Xt = q.transform(Xte)`
- 出典: sklearn Preprocessing。

### 84. 標準化の窓(拡張窓/ローリング/指数加重)
- 何が分かるか: 非定常な特徴量のスケールを時間で揃える方法。
- 使う場面: 特徴量のスケーリング全般。
- 前提と壊れ方: 窓長の選択。
- 市場での落とし穴: 全期間の平均・標準偏差を使うと未来漏れ。窓の直前まで(shift 1)で計算する。
- コード: `mu = x.rolling(250).mean().shift(1); sd = x.rolling(250).std().shift(1); z = (x - mu) / sd`
- 出典: ISLP 第6章(標準化の必要性)。

## S. 異常検知

### 85. Isolation Forest
- 何が分かるか: ランダム分割で孤立しやすい点の異常度。
- 使う場面: 多次元の異常日の検出、データ異常の検査。
- 前提と壊れ方: contamination(異常の割合)の指定。
- 市場での落とし穴: 非定常でスコアの分布が変わり、固定閾値が合わなくなる。
- コード: `from sklearn.ensemble import IsolationForest; s = IsolationForest(random_state=0).fit(Xtr).score_samples(Xte)`
- 出典: sklearn Novelty and Outlier Detection。

### 86. マハラノビス距離 / One-Class SVM / LOF
- 何が分かるか: 通常の領域から外れた度合い。
- 使う場面: 共変量シフトの監視、通常領域外でモデルを止める判断。
- 前提と壊れ方: 正規近似(マハラノビス)、密度の違い(LOF)。
- 市場での落とし穴: 厚い裾で正規近似の距離は過剰に警報を出す。ロバスト共分散(5)を併用。
- コード: `from sklearn.covariance import EllipticEnvelope; d = EllipticEnvelope(random_state=0).fit(Xtr).mahalanobis(Xte)`
- 出典: sklearn Novelty and Outlier Detection。

## T. 因果推論

### 87. DAGとバックドア基準
- 何が分かるか: 交絡・合流点・媒介を図で整理し、調整すべき変数を決める。
- 使う場面: 特徴量の投入や調整の判断、因果の主張の前の設計。
- 前提と壊れ方: 図の因果仮定が正しいこと。
- 市場での落とし穴: 合流点(結果の共通結果)を条件づけると偽の相関が生まれる。例: 取引した銘柄だけを分析する選択バイアス。
- コード: `# 手順: 図を描く -> 処置と結果の間のバックドア経路を列挙 -> 調整集合を決める(コードより設計の作業)`
- 出典: WhatIf 第6-8章、Mixtape DAGの章。

### 88. 傾向スコア(マッチング / 逆確率重み付け)
- 何が分かるか: 処置の割当確率で交絡を調整した処置効果。
- 使う場面: 観察データでの処置(例: イベント有無)の効果。
- 前提と壊れ方: 無交絡性と重なり(positivity)。重みが極端だと不安定。
- 市場での落とし穴: 観測されない共通要因(市場全体)で無交絡性が成り立ちにくい。
- コード: `from sklearn.linear_model import LogisticRegression; ps = LogisticRegression().fit(X, t).predict_proba(X)[:, 1]; w = t / ps + (1 - t) / (1 - ps); ate = np.average(y, weights=w * (2*t-1)) # 簡易: 重み付き平均差を計算`
- 出典: WhatIf 第12-15章、Mixtape(無交絡の章)。

### 89. 差の差(DiD)
- 何が分かるか: 処置群と対照群の、処置前後の変化の差。
- 使う場面: ルール変更・規制・上場等のイベント効果。
- 前提と壊れ方: 平行トレンド。同時期の他の変化がないこと。
- 市場での落とし穴: 事前トレンドの検定(イベントスタディ)が必須。市場全体のショックは時点固定効果で吸収。
- コード: `import statsmodels.formula.api as smf; r = smf.ols("y ~ treat*post", df).fit(cov_type="cluster", cov_kwds={"groups": df.unit}); r.params["treat:post"]`
- 出典: Mixtape 差の差の章、WhatIf。

### 90. 回帰不連続デザイン(RDD)
- 何が分かるか: 閾値の前後での結果の飛び。
- 使う場面: 閾値で処置が決まる場合(指数への採用基準など)。
- 前提と壊れ方: 閾値の周りで操作できないこと。帯域幅の選択。
- 市場での落とし穴: 閾値付近の標本が少なく検出力が低い。価格に基づく閾値は操作され得る。
- コード: `import statsmodels.formula.api as smf; d = df[abs(df.x) < h]; r = smf.ols("y ~ D + x + D:x", d.assign(D=(d.x >= 0).astype(int))).fit(); r.params["D"]`
- 出典: Mixtape 回帰不連続の章。

### 91. 操作変数法(IV / 2SLS)
- 何が分かるか: 内生性がある説明変数の因果効果。
- 使う場面: 処置が結果と同時決定されるとき。
- 前提と壊れ方: 関連性と除外制約。弱い操作変数でバイアス。
- 市場での落とし穴: 市場データで除外制約を満たす良い操作変数は稀。第1段階のF統計量を報告する。
- コード: `from linearmodels.iv import IV2SLS; r = IV2SLS(y, X_exog, X_endog, Z).fit(cov_type="robust"); r.params`
- 出典: Mixtape 操作変数の章、WhatIf 第16章。

### 92. 合成コントロール
- 何が分かるか: 対照群の重み付き結合で、処置群の反事実を作る。
- 使う場面: 単一の処置単位(国・銘柄・市場)のイベント効果。
- 前提と壊れ方: 処置前の適合が良いこと。外挿はできない。
- 市場での落とし穴: 処置前期間が短いと過学習。プラセボ(他の単位に適用)で有意性を測る。
- コード: `from scipy.optimize import minimize; f = lambda w: np.sum((y1 - Y0 @ w) ** 2); w = minimize(f, np.ones(J)/J, bounds=[(0,1)]*J, constraints={"type":"eq","fun":lambda w: w.sum()-1}).x`
- 出典: Mixtape 合成コントロールの章。

### 93. イベントスタディ(累積異常収益)
- 何が分かるか: イベント前後の期待からの超過収益。
- 使う場面: 発表・指標・規制の価格への影響。
- 前提と壊れ方: 期待収益モデルの妥当性、イベントが同時期に集中しないこと。
- 市場での落とし穴: 事前に情報が漏れると前に反応が出る。異分散と横断相関でt値が過大。
- コード: `beta = np.polyfit(mkt_est, r_est, 1); ar = r_ev - (beta[1] + beta[0] * mkt_ev); car = ar.cumsum()`
- 出典: Mixtape 差の差の章の関連、WhatIf(因果の枠組み)。

## U. 情報理論

### 94. 相互情報量
- 何が分かるか: 非線形も含む2変数の依存の大きさ。
- 使う場面: 特徴量選択、非線形な関係の探索。
- 前提と壊れ方: 推定にバイアスがあり、次元・標本数に敏感。
- 市場での落とし穴: S/N比が低い領域では推定誤差とほぼ同程度。並べ替えで帰無分布(15)を作って比較する。
- コード: `from sklearn.feature_selection import mutual_info_regression; mi = mutual_info_regression(X, y, random_state=0)`
- 出典: sklearn Feature selection、ESL 第14章の周辺。

### 95. 転送エントロピー(因果的な情報の流れ)
- 何が分かるか: Xの過去がYの将来を、Yの過去に加えてどれだけ予測するか。
- 使う場面: リード・ラグ関係の探索。
- 前提と壊れ方: 離散化と標本数に敏感。グレンジャー因果の非線形版。
- 市場での落とし穴: 共通の原因(市場全体)で見かけの流れが出る。因果ではなく予測的な関係。
- コード: `# 離散化(分位)した x, y で: TE = I(y_t ; x_{t-1} | y_{t-1}) を条件付き相互情報量で推定`
- 出典: 原典Schreiber(2000)。

### 96. KLダイバージェンス
- 何が分かるか: 2つの分布の非対称な隔たり。
- 使う場面: 分布のドリフト検出、モデル比較(尤度の期待値差)。
- 前提と壊れ方: 台が合わないと無限大。非対称。
- 市場での落とし穴: ビン分けと0頻度の扱いで値が変わる。対称なJensen-Shannonを併用。
- コード: `from scipy.stats import entropy; kl = entropy(p + 1e-9, q + 1e-9); from scipy.spatial.distance import jensenshannon`
- 出典: CASI 第5章(情報量)、BDA 第7章。

## V. 最適輸送・分布距離

### 97. Wasserstein距離
- 何が分かるか: 1つの分布を別の分布へ動かす最小コスト(値の距離を反映)。
- 使う場面: 訓練/検証期間の分布ドリフトの大きさ、レジームの距離。
- 前提と壊れ方: 1次元は容易、高次元は計算が重く標本誤差が大きい。
- 市場での落とし穴: 単位(尺度)に依存するので標準化する。裾の差を過小に見る場合がある。
- コード: `from scipy.stats import wasserstein_distance; wasserstein_distance(a, b)`
- 出典: 原典Villani。CASI の分布比較の周辺。

### 98. MMD(最大平均不一致)
- 何が分かるか: カーネル平均埋め込み間の距離による2標本の差。
- 使う場面: 多次元の分布ずれ検定。
- 前提と壊れ方: カーネルの帯域幅選択に依存(中央値ヒューリスティック)。
- 市場での落とし穴: 並べ替え検定(15)でp値を出すが、時系列の依存を考慮したブロック並べ替えにする。
- コード: `from sklearn.metrics.pairwise import rbf_kernel; mmd2 = rbf_kernel(a, a).mean() + rbf_kernel(b, b).mean() - 2 * rbf_kernel(a, b).mean()`
- 出典: 原典Gretton ほか(2012)。sklearn Pairwise metrics。

## W. 変化点検出

### 99. PELT(線形時間のコスト最小化)
- 何が分かるか: 平均・分散などの変化点の位置(罰則付きコストの厳密最小化)。
- 使う場面: レジーム切替の事後的な区切り、データの構造変化の確認。
- 前提と壊れ方: コスト関数と罰則(BIC型など)の選択に依存。
- 市場での落とし穴: オフラインなので未来を使う。リアルタイム判断には使えない。罰則が小さいと変化点を出しすぎる。
- コード: `import ruptures as rpt; bk = rpt.Pelt(model="rbf", min_size=20).fit(x[:, None]).predict(pen=10)`
- 出典: 原典Killick ほか(2012)。ESL 第7章(モデル選択の罰則)が背景。

### 100. ベイズオンライン変化点検出(BOCPD)
- 何が分かるか: 各時点で「現在の連続区間の長さ」の事後分布をオンラインで更新。
- 使う場面: リアルタイムのレジーム変化の確率。
- 前提と壊れ方: 区間内のモデル(共役)と変化点の事前(ハザード)の設定。
- 市場での落とし穴: ハザード率の設定で感度が大きく変わる。収益率の厚い裾はt尤度で扱わないと誤警報が増える。
- コード: `# 実装は外部。要点: 事後 P(r_t | x_1:t) を、成長(区間延長)と変化点(r=0)の2分岐で再帰更新(Adams-MacKay 2007)`
- 出典: 原典Adams-MacKay(2007)。BDA 第5章の逐次更新の考え方。

### 101. CUSUM(累積和)
- 何が分かるか: 平均のずれの累積による素早い検出。
- 使う場面: 戦略の性能劣化・平均の変化の監視。
- 前提と壊れ方: 基準の平均・分散の事前推定、閾値の設定。
- 市場での落とし穴: 自己相関で誤警報が増える。閾値を平均連続誤警報間隔(ARL)で設計する。
- コード: `s = np.zeros(len(z)); k = 0.5\nfor t in range(1, len(z)): s[t] = max(0, s[t-1] + z[t] - k)  # s > h で警報`
- 出典: 原典Page(1954)。CASI 第15章の逐次検定の背景。
