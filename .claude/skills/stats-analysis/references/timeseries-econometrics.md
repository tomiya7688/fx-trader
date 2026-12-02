# 時系列・計量経済学 技法辞書

注意: 本書は著者の既存知識から自分の言葉でまとめたもの。Web取得(fpp3/Hansen/Shumway-Stoffer)は、このセッションでは取得ガードとCodex起動の拒否により実行できていない。出典欄の章は教科書の一般的な章立てに基づく目安で、章番号・URLの照合は未確認。使う前に一次情報で確認すること。
共通の前提: 市場データは裾が厚い・分散が時間で変わる・時間帯(東京/ロンドン/NY)で性質が違う・約定費用がある。以降の「落とし穴」はこの前提で書く。各コードは `y` (pd.Series)、`df` (pd.DataFrame) を持つ前提。

## A. 定常性と単位根

### 1. ADF検定
- 何が分かるか: 系列に単位根(ランダムウォーク的な非定常)があるという帰無仮説を検定する。
- 使う場面: 価格の対数系列(1本)。差分を取るべきか、平均回帰を前提にできるか。
- 前提と壊れ方: 誤差が白色になるようラグ次数を選ぶ。検出力が低く、構造変化があると単位根を見逃す方向に偏る。定数・トレンド項の指定で結論が変わる。
- 市場の落とし穴: 価格は単位根を棄却しにくく、リターンは常に棄却される(自明)。ボラ変動(異分散)で水準がずれる。標本が長くても、レジームをまたぐと誤判定。
- コード:
```python
from statsmodels.tsa.stattools import adfuller
stat, p, lags, nobs, crit, _ = adfuller(y.dropna(), regression="c", autolag="AIC")
print(stat, p, crit)
```
- 出典: fpp3 第9章(定常性・差分)、Hansen Econometrics 時系列の章、Shumway-Stoffer 第3章。

### 2. KPSS検定
- 何が分かるか: 帰無仮説を「定常」とし、単位根検定と逆向きに確認する。
- 使う場面: ADFと併用し、両者の結論が一致するか見る。
- 前提と壊れ方: 長期分散の推定(バンド幅)に敏感。強い自己相関で棄却しすぎる(サイズ歪み)。
- 市場の落とし穴: 長期記憶や構造変化でも棄却される。ADF棄却+KPSS棄却=どちらとも言えない、と読む。
- コード:
```python
from statsmodels.tsa.stattools import kpss
stat, p, lags, crit = kpss(y.dropna(), regression="c", nlags="auto")
print(stat, p, crit)
```
- 出典: fpp3 第9章(KPSS)、Hansen 時系列。

### 3. Phillips-Perron検定
- 何が分かるか: ADFと同じ単位根の検定を、ラグ項でなく長期分散の補正で頑健にしたもの。
- 使う場面: 系列相関・異分散がある1本の系列。
- 前提と壊れ方: 小標本でサイズが歪みやすい。バンド幅選択に依存。
- 市場の落とし穴: 高頻度の微細構造ノイズ(買値売値の跳ね)で負の移動平均が入り、棄却しすぎる。
- コード:
```python
from arch.unitroot import PhillipsPerron
pp = PhillipsPerron(y.dropna(), trend="c")
print(pp.summary())
```
- 出典: Hansen 時系列、arch公式 unitroot。

### 4. Zivot-Andrews検定
- 何が分かるか: 水準またはトレンドに1回の構造変化がある場合の単位根検定。変化点も推定する。
- 使う場面: 政策・制度変更の前後をまたぐ長い系列。
- 前提と壊れ方: 変化点が1つと仮定。複数あると検出力が落ちる。
- 市場の落とし穴: 推定された変化点を「事件」の根拠にしない(後知恵になる)。
- コード:
```python
from statsmodels.tsa.stattools import zivot_andrews
stat, p, crit, bl, bp = zivot_andrews(y.dropna(), regression="c")
print(stat, p, bp)
```
- 出典: Hansen 時系列(構造変化と単位根)。

### 5. Box-Cox変換と差分
- 何が分かるか: 分散を安定化する(Box-Cox/対数)ことと、差分で平均を安定化することを分けて扱える。
- 使う場面: 水準に比例して振れ幅が増える系列。
- 前提と壊れ方: 正の値が必要。過剰差分は偽の負の自己相関を作る。
- 市場の落とし穴: 価格→対数収益率は標準だが、収益率の分散変動は変換では消えない(GARCHへ)。
- コード:
```python
import numpy as np
from scipy.stats import boxcox
z, lam = boxcox(y.dropna() + 0.0)   # y>0
dz = np.diff(np.log(y.dropna()))
```
- 出典: fpp3 第3章(変換)、第9章(差分)。

## B. 自己相関と線形時系列モデル

### 6. ACF(自己相関関数)
- 何が分かるか: 各ラグでの系列自身との相関の強さ。
- 使う場面: リターン・二乗リターン・絶対リターンの記憶の長さを見る。
- 前提と壊れ方: 定常が前提。信頼帯(約±1.96/√T)は白色雑音下のもので、異分散では狭すぎる。
- 市場の落とし穴: リターンのACFはほぼ0でも、絶対値・二乗のACFは長く続く(ボラのクラスタ)。時間帯の周期(日内パターン)がラグに出る。
- コード:
```python
from statsmodels.tsa.stattools import acf
r = acf(y.dropna(), nlags=40, fft=True, alpha=0.05)
```
- 出典: fpp3 第2章・第9章、Shumway-Stoffer 第1章。

### 7. PACF(偏自己相関)
- 何が分かるか: 間のラグの影響を除いた直接の相関。AR次数の目安。
- 使う場面: AR(p)の次数選び。
- 前提と壊れ方: ACFと同じ。MAが混じると次数が読みにくい。
- 市場の落とし穴: 高頻度のbid-ask跳ね返りで lag1 が負になる。
- コード:
```python
from statsmodels.tsa.stattools import pacf
p = pacf(y.dropna(), nlags=30, method="ywm")
```
- 出典: fpp3 第9章、Shumway-Stoffer 第3章。

### 8. Ljung-Box検定
- 何が分かるか: 複数ラグの自己相関がまとめて0かどうか。残差が白色かの確認にも使う。
- 使う場面: モデル残差の診断。二乗残差に使えばARCH効果の目安。
- 前提と壊れ方: モデルの推定パラメータ数で自由度を補正しないと誤る。異分散に弱い。
- 市場の落とし穴: 標本が大きいと微小な相関でも有意になる。効果の大きさ(相関値)も見る。
- コード:
```python
from statsmodels.stats.diagnostic import acorr_ljungbox
print(acorr_ljungbox(resid, lags=[10, 20], model_df=0))
```
- 出典: fpp3 第5章(残差診断)、Shumway-Stoffer 第3章。

### 9. ARIMA/SARIMAX(Box-Jenkins)
- 何が分かるか: 系列の線形な自己依存を、AR・差分・MAで表した平均の予測モデル。
- 使う場面: 1本の系列の短期の平均予測。外生変数付き(X)も可。
- 前提と壊れ方: 線形・定常化後に一定の分散が前提。次数をAICcで探索するとデータ掘りになる。
- 市場の落とし穴: 収益率の平均は予測できず、予測はほぼゼロに収束する。使うならボラ(GARCH)の平均式として。
- コード:
```python
from statsmodels.tsa.arima.model import ARIMA
m = ARIMA(y, order=(1, 1, 1)).fit()
print(m.aicc, m.forecast(5))
```
- 出典: fpp3 第9章、Shumway-Stoffer 第3章。

### 10. ARFIMA/分数階差分
- 何が分かるか: 差分の階数を非整数にして、長い記憶(ゆっくり減衰する自己相関)を表す。
- 使う場面: 絶対リターン・実現ボラの長期記憶、価格の記憶を残した定常化。
- 前提と壊れ方: 階数dの推定が不安定。構造変化は偽の長期記憶に見える。
- 市場の落とし穴: 機械学習の特徴量として使う際は、固定窓の分数階差分(重みを打ち切る)で先読みを防ぐ。
- コード:
```python
import numpy as np
def fracdiff(x, d, k=100):
    w = [1.0]
    for i in range(1, k): w.append(-w[-1] * (d - i + 1) / i)
    w = np.array(w)[::-1]
    return np.convolve(x, w, mode="valid")
```
- 出典: Shumway-Stoffer 第5章(長期記憶)、arch/statsmodelsに完全な実装なし(自作)。

### 11. 指数平滑(ETS)
- 何が分かるか: 水準・トレンド・季節を重み付き平均で更新する、単純で頑健な予測。
- 使う場面: 短い系列・多数の系列の一括予測。
- 前提と壊れ方: 加法/乗法の選択で結果が変わる。急変には遅れる。
- 市場の落とし穴: ボラの簡易予測(RiskMetricsのEWMA)として有用。価格の水準予測には無力。
- コード:
```python
from statsmodels.tsa.holtwinters import ExponentialSmoothing
m = ExponentialSmoothing(y, trend="add", seasonal=None).fit()
print(m.forecast(5))
```
- 出典: fpp3 第8章。

### 12. 時系列の古典的分解
- 何が分かるか: トレンド・季節・残りに分ける基本の方法。
- 使う場面: 季節の大きさがほぼ一定の系列の可視化。
- 前提と壊れ方: 季節が固定と仮定、外れ値に弱い。
- 市場の落とし穴: 日内の季節(時間帯)は曜日で形が変わる。固定とみなすと誤る。
- コード:
```python
from statsmodels.tsa.seasonal import seasonal_decompose
d = seasonal_decompose(y, model="additive", period=24)
```
- 出典: fpp3 第3章。

### 13. STL分解
- 何が分かるか: LOESS平滑でトレンド・季節・残差に分け、季節が時間で変わるのも許す。
- 使う場面: 日内・週次の周期の抜き取り、残差からの異常検出。
- 前提と壊れ方: 季節周期を指定する必要あり。複数周期はMSTLで。窓幅で結果が変わる。
- 市場の落とし穴: 周期(24h)は夏時間・休場で歪む。残差の外れ値は頑健オプション(robust)で。
- コード:
```python
from statsmodels.tsa.seasonal import STL
res = STL(y, period=24, robust=True).fit()
trend, seas, resid = res.trend, res.seasonal, res.resid
```
- 出典: fpp3 第3章(STL)。

### 14. 季節性の扱い(季節ダミー・フーリエ項)
- 何が分かるか: 周期の形を、ダミー変数または正弦・余弦の少数項で回帰に入れる。
- 使う場面: 時間帯別のボラ・出来高の周期補正。
- 前提と壊れ方: 周期が固定の場合に有効。次数Kの選択が必要。
- 市場の落とし穴: 時間帯ダミーはボラの日内U字を除くのに必須。除かずにGARCHを当てると周期が残差に残る。
- コード:
```python
import numpy as np
h = df.index.hour + df.index.minute / 60
X = np.column_stack([f(2*np.pi*k*h/24) for k in (1,2,3) for f in (np.sin,np.cos)])
```
- 出典: fpp3 第10章(動的調和回帰)。

### 15. 動的調和回帰・TBATS
- 何が分かるか: 長い・複数の季節周期を、フーリエ項とARIMA誤差で表す。
- 使う場面: 1時間足で日・週の複数周期。
- 前提と壊れ方: 周期が安定している必要。過剰な項は過学習。
- 市場の落とし穴: 週末の欠損(休場)で周期が崩れる。休場を除いた「取引時間軸」で扱う。
- コード:
```python
from statsmodels.tsa.arima.model import ARIMA
m = ARIMA(y, exog=X, order=(1, 0, 0)).fit()
```
- 出典: fpp3 第10章。

### 16. 時系列交差検証(ローリング/拡張窓)
- 何が分かるか: 時間順を守った汎化誤差。
- 使う場面: モデル・ハイパーパラメータの比較。
- 前提と壊れ方: ラベルが将来に重なる(ホライズン>1)と、訓練と検証の間に隙間(パージ・エンバーゴ)が必要。
- 市場の落とし穴: 重なるリターンで漏れが出る。購入費用込みで評価する。
- コード:
```python
from sklearn.model_selection import TimeSeriesSplit
for tr, te in TimeSeriesSplit(n_splits=5, gap=24).split(X):
    pass
```
- 出典: fpp3 第5章(時系列交差検証)。

### 17. 予測区間のブートストラップ
- 何が分かるか: 残差を再抽出して、正規性に頼らない予測区間を作る。
- 使う場面: 残差が非正規のモデルの区間。
- 前提と壊れ方: 残差が独立同分布が前提。異分散では標準化残差で行う。
- 市場の落とし穴: 通常の再抽出は自己相関・ボラ群を壊す。ブロックまたは標準化残差で。
- コード:
```python
import numpy as np
rng = np.random.default_rng(0)
sims = [rng.choice(resid, 10).sum() for _ in range(5000)]
lo, hi = np.percentile(sims, [5, 95])
```
- 出典: fpp3 第5章(bootstrap)。

### 18. 残差診断
- 何が分かるか: モデルが構造を取り切ったか(白色性・平均0・等分散・正規性)。
- 使う場面: すべてのモデル当てはめの後。
- 前提と壊れ方: 検定が多いと偶然の棄却が出る。
- 市場の落とし穴: 正規性は常に棄却される。重要なのは分散変動の残りと自己相関。
- コード:
```python
m.plot_diagnostics(figsize=(10, 8))
from scipy.stats import jarque_bera
print(jarque_bera(m.resid))
```
- 出典: fpp3 第5章。

## C. 状態空間・スペクトル・長期記憶

### 19. カルマンフィルタ/平滑化
- 何が分かるか: 観測できない状態(真の水準・傾き)を、観測ノイズと分けて逐次推定する。
- 使う場面: ノイズ付きの水準追跡、時変ベータ、欠損の補完。
- 前提と壊れ方: 線形・ガウスが前提。ノイズ分散の設定・推定に結果が依存。
- 市場の落とし穴: 裾が厚い外れ値に過剰反応。ロバスト化か外れ値除去を先に。
- コード:
```python
from statsmodels.tsa.statespace.structural import UnobservedComponents
m = UnobservedComponents(y, level="local level").fit(disp=False)
lvl = m.smoothed_state[0]
```
- 出典: Shumway-Stoffer 第6章、fpp3 第8章(状態空間ETS)。

### 20. 局所線形トレンド
- 何が分かるか: 水準と傾きが緩やかに動くトレンドの推定。
- 使う場面: ゆっくり動くトレンドの抽出(平滑化)。
- 前提と壊れ方: 水準・傾きの分散の比率で滑らかさが決まる。
- 市場の落とし穴: 平滑値(smoothed)は将来を使うので、取引判断には予測値/フィルタ値のみ使う(先読み禁止)。
- コード:
```python
m = UnobservedComponents(y, level="local linear trend").fit(disp=False)
filt = m.filtered_state[0]   # smoothed は使わない
```
- 出典: Shumway-Stoffer 第6章。

### 21. 時変係数回帰(カルマンによる動的ベータ)
- 何が分かるか: 回帰係数がランダムウォークで動くと仮定して、時点ごとの係数を推定する。
- 使う場面: ペア取引のヘッジ比、時変ベータ。
- 前提と壊れ方: 状態の分散(遷移ノイズ)の設定が要。
- 市場の落とし穴: 状態分散を大きくしすぎると価格に追従しすぎ、費用倒れ。
- コード:
```python
from statsmodels.regression.recursive_ls import RecursiveLS
rls = RecursiveLS(y, X).fit()
beta_t = rls.recursive_coefficients.filtered
```
- 出典: Shumway-Stoffer 第6章。

### 22. スペクトル解析(ピリオドグラム)
- 何が分かるか: どの周期にどれだけ変動の力があるかを周波数領域で見る。
- 使う場面: 隠れた周期(日・週)の発見。
- 前提と壊れ方: 定常が前提。ピリオドグラム単体は分散が大きく、平滑化(Welch)が要る。
- 市場の落とし穴: 偽の周期はトレンド残りや日内パターンから出る。非等間隔の約定時刻には不適(Lomb-Scargle)。
- コード:
```python
from scipy.signal import welch
f, P = welch(y.dropna().values, fs=24, nperseg=256)  # fs=1日あたり本数
```
- 出典: Shumway-Stoffer 第4章。

### 23. ウェーブレット分解
- 何が分かるか: 時間と周波数の両方で局所的に、どの尺度で変動が大きいかを分解する。
- 使う場面: 尺度別のボラ、ノイズ除去、局所的に現れる周期。
- 前提と壊れ方: 境界効果。普通のDWTは時刻に非因果(将来を使う)。
- 市場の落とし穴: 全期間でウェーブレット係数を計算してから特徴量にすると先読みになる。逐次(因果)計算に直す。
- コード:
```python
import pywt  # PyWavelets
coeffs = pywt.wavedec(y.dropna().values, "db4", level=4)
```
- 出典: Shumway-Stoffer 第4章(ウェーブレット)。

### 24. Hurst指数/R-S解析
- 何が分かるか: 系列の持続性(H>0.5=トレンド持続、H<0.5=反転)の指標。
- 使う場面: 平均回帰性の簡易スクリーニング。
- 前提と壊れ方: 小標本で偏る。短期自己相関・構造変化で偽の値。
- 市場の落とし穴: 推定値の信頼区間が広く、0.5との差を鵜呑みにしない。実運用ではペア・分散比検定と併用。
- コード:
```python
import numpy as np
def hurst(x, lags=range(2, 100)):
    tau = [np.std(x[l:] - x[:-l]) for l in lags]
    return np.polyfit(np.log(list(lags)), np.log(tau), 1)[0]
```
- 出典: Shumway-Stoffer 第5章(長期記憶)。

### 25. GPH推定(長期記憶の階数d)
- 何が分かるか: スペクトル密度の低周波の形から、分数階差分の階数dを回帰で推定する。
- 使う場面: 絶対リターン・実現ボラの記憶の定量化。
- 前提と壊れ方: 使う周波数の本数に敏感。
- 市場の落とし穴: 構造変化・季節で過大(偽の長期記憶)。
- コード:
```python
import numpy as np
x = np.abs(r.dropna().values); n = len(x); m = int(n**0.5)
lam = 2*np.pi*np.arange(1, m+1)/n
I = np.abs(np.fft.fft(x - x.mean()))[1:m+1]**2/(2*np.pi*n)
d = -0.5*np.polyfit(np.log(4*np.sin(lam/2)**2), np.log(I), 1)[0]
```
- 出典: Shumway-Stoffer 第5章。

### 26. 分散比検定(Lo-MacKinlay)
- 何が分かるか: k期間リターンの分散がk倍の1期間分散かで、ランダムウォークを検定する。
- 使う場面: 平均回帰・モメンタムの有無の検定。
- 前提と壊れ方: 異分散にはロバスト版を使う。
- 市場の落とし穴: 時間帯で性質が違うため、期間を時間帯別に分けて検定する。
- コード:
```python
from arch.unitroot import VarianceRatio
print(VarianceRatio(y.dropna(), lags=8, robust=True).summary())
```
- 出典: Hansen 時系列、arch公式。

## D. ボラティリティ

### 27. ARCH-LM検定
- 何が分かるか: 残差の二乗に自己相関があるか(条件付き異分散)。
- 使う場面: GARCHを当てる前の必要性の確認。
- 前提と壊れ方: ラグ数に依存。
- 市場の落とし穴: ほぼ常に棄却される。判断は棄却の有無でなく、GARCH後の残りで。
- コード:
```python
from statsmodels.stats.diagnostic import het_arch
lm, p, f, fp = het_arch(resid, nlags=10)
```
- 出典: Hansen 時系列、statsmodels。

### 28. ARCHモデル
- 何が分かるか: 分散が過去の二乗ショックに依存するモデル。
- 使う場面: 分散の最小限のモデル化。
- 前提と壊れ方: 次数が多く必要になりがち(長い記憶)。
- 市場の落とし穴: GARCHで置き換える方が節約的。
- コード:
```python
from arch import arch_model
res = arch_model(r*100, mean="Constant", vol="ARCH", p=5).fit(disp="off")
```
- 出典: Hansen 時系列、arch公式。

### 29. GARCH(1,1)
- 何が分かるか: 分散を過去の二乗ショックと過去の分散の和で表し、クラスタと持続性を捉える。
- 使う場面: 日次〜時間足のボラ予測、リスク量(VaR)。
- 前提と壊れ方: ショックの符号の非対称を捉えない。パラメータの和が1に近い=持続性が非常に高い。
- 市場の落とし穴: 収益率は%に直す(スケール)と収束しやすい。高頻度では日内周期を先に除く。構造変化で持続性が過大になる。
- コード:
```python
from arch import arch_model
res = arch_model(r*100, vol="GARCH", p=1, q=1, dist="t").fit(disp="off")
print(res.params); f = res.forecast(horizon=5).variance
```
- 出典: Hansen 時系列、arch公式(univariate volatility)。

### 30. EGARCH
- 何が分かるか: 対数分散をモデル化し、符号による非対称(レバレッジ)も許す。
- 使う場面: 下落でボラが増える資産(株・暗号資産)。
- 前提と壊れ方: 予測の再帰が複雑(多期先は解析式でなくシミュレーション)。
- 市場の落とし穴: 為替は非対称が弱く、有意でない場合が多い。
- コード:
```python
res = arch_model(r*100, vol="EGARCH", p=1, o=1, q=1, dist="t").fit(disp="off")
```
- 出典: arch公式、Hansen 時系列。

### 31. GJR-GARCH
- 何が分かるか: 負のショックでだけ分散への効きが増える非対称GARCH。
- 使う場面: 下落でボラが上がる傾向の検証。
- 前提と壊れ方: 非対称係数の有意性は標本で不安定。
- 市場の落とし穴: BTCは下落側の非対称が大きい期間と小さい期間が混在。
- コード:
```python
res = arch_model(r*100, vol="GARCH", p=1, o=1, q=1, dist="skewt").fit(disp="off")
```
- 出典: arch公式。

### 32. 裾の厚い分布(Student-t/skew-t)の誤差
- 何が分かるか: 標準化残差の裾の厚さ・歪みを推定し、VaRや確率の質を上げる。
- 使う場面: GARCHの誤差分布。
- 前提と壊れ方: 自由度が小さい(≤4)と分散・尖度が不安定。
- 市場の落とし穴: 擬似最尤(正規)でもパラメータは一致するが、分位点・VaRは分布を合わせないと外れる。
- コード:
```python
print(res.params[["nu", "lambda"]])
q = res.forecast(horizon=1).variance
```
- 出典: arch公式。

### 33. 実現分散(RV)
- 何が分かるか: 日中の高頻度リターンの二乗和で、その日の分散をほぼ直接測る。
- 使う場面: 日次ボラの測定・評価の基準値。
- 前提と壊れ方: 標本頻度が高いと微細構造ノイズで偏る。5分程度が定番。
- 市場の落とし穴: 為替は24h取引で「日」の区切りを決める必要。ジャンプは二乗変動(bipower)で分けられる。
- コード:
```python
rv = (r5.pow(2)).resample("D").sum()          # r5=5分対数収益率
bv = (r5.abs()*r5.abs().shift()).resample("D").sum()*(3.14159/2)
```
- 出典: Hansen 時系列(関連文献)、arch公式。

### 34. HAR-RV
- 何が分かるか: 実現分散を、日・週・月の平均で回帰するだけで長期記憶を近似する。
- 使う場面: 日次ボラの予測。
- 前提と壊れ方: OLSで簡単。ジャンプ・分散の分散で誤差が大きい。HAC標準誤差が要る。
- 市場の落とし穴: 対数RVで当てる方が安定。QLIKEで評価。
- コード:
```python
import statsmodels.api as sm
d = df.assign(w=df.rv.rolling(5).mean(), m=df.rv.rolling(22).mean()).shift(1)
X = sm.add_constant(d[["rv", "w", "m"]]); y1 = df.rv
fit = sm.OLS(y1, X, missing="drop").fit(cov_type="HAC", cov_kwds={"maxlags": 5})
```
- 出典: arch公式(HARX)、関連文献。

### 35. ボラ予測の評価(QLIKE/MSE)
- 何が分かるか: 分散予測の誤差を、真の分散の代理(RV)に対して測る損失。
- 使う場面: GARCH/HAR等の比較。
- 前提と壊れ方: 代理に雑音があっても、QLIKEとMSEは順位を保つ(頑健な損失)。
- 市場の落とし穴: 二乗リターンを代理にすると雑音が大きすぎる。RVを使う。
- コード:
```python
import numpy as np
qlike = np.mean(np.log(f) + rv / f)   # f=予測分散
```
- 出典: Hansen 予測評価(関連)、arch公式。

## E. 構造変化・レジーム

### 36. Chow検定
- 何が分かるか: 既知の時点の前後で回帰係数が同じかどうか。
- 使う場面: 事件(政策・上場)前後の関係の変化。
- 前提と壊れ方: 時点が既知であること。事後に選ぶと偽陽性。
- 市場の落とし穴: 分散が前後で違うと検定が歪む(ロバスト版を)。
- コード:
```python
import statsmodels.api as sm
from scipy.stats import f
def chow(y,X,k):
    r=lambda a,b:sm.OLS(y[a:b],X[a:b]).fit().ssr
    n=len(y);p=X.shape[1];s=r(0,n)
    F=((s-r(0,k)-r(k,n))/p)/((r(0,k)+r(k,n))/(n-2*p));return F,1-f.cdf(F,p,n-2*p)
```
- 出典: Hansen 構造変化の章。

### 37. CUSUM/CUSUMSQ
- 何が分かるか: 再帰残差の累積和が範囲を外れるかで、係数・分散の不安定を検出する。
- 使う場面: 時点を知らずに安定性をざっと確認。
- 前提と壊れ方: 検出力が低い。変化が早期か後半かで感度が違う。
- 市場の落とし穴: 二乗版はボラの変化を検出するが、異分散の定常な変動でも反応する。
- コード:
```python
from statsmodels.stats.diagnostic import breaks_cusumolsresid
import statsmodels.api as sm
print(breaks_cusumolsresid(sm.OLS(y, X).fit().resid))
```
- 出典: Hansen 構造変化。

### 38. Quandt-Andrews/supF検定
- 何が分かるか: 時点が未知の1回の構造変化を、全候補の最大F統計量で検定する。
- 使う場面: 変化点の有無と位置の推定。
- 前提と壊れ方: 端を除く(トリミング15%程度)。臨界値が通常のFと異なる。
- 市場の落とし穴: 最大統計量は常に何か見つける。臨界値を正しく使う。
- コード:
```python
from statsmodels.stats.diagnostic import breaks_hansen
# 時点未知のsupF: 各時点のChow Fを自作し最大を取り、Andrews臨界値と比べる
```
- 出典: Hansen 構造変化(Quandt-Andrews)。

### 39. Bai-Perron(複数の変化点)
- 何が分かるか: 複数の構造変化点の数と位置を、最小二乗の動的計画法で推定する。
- 使う場面: 長い系列のレジーム区切り。
- 前提と壊れ方: 最小区間長の設定・変化点の最大数の指定が必要。
- 市場の落とし穴: 変化点数の選択(BIC)で過分割しやすい。検出時点は事後にしか分からない(運用に使えない)。
- コード:
```python
import ruptures as rpt   # statsmodelsに実装なし。近い手法
algo = rpt.Dynp(model="l2", min_size=50).fit(y.values)
bkps = algo.predict(n_bkps=3)
```
- 出典: Hansen 構造変化。

### 40. マルコフスイッチング(レジーム)
- 何が分かるか: 観測できない状態(高ボラ/低ボラ等)が確率的に切り替わるモデル。
- 使う場面: 平均・分散が状態で変わる収益率、トレンド局面/レンジ局面。
- 前提と壊れ方: 状態数の選択、局所最適、状態が定義的に不安定。
- 市場の落とし穴: 平滑化確率は将来を使う。運用ではフィルタ確率(因果)だけ使う。状態の入れ替わり(ラベルスイッチ)に注意。
- コード:
```python
from statsmodels.tsa.regime_switching.markov_regression import MarkovRegression
m = MarkovRegression(r, k_regimes=2, switching_variance=True).fit()
p_filt = m.filtered_marginal_probabilities
```
- 出典: Hansen 時系列、statsmodels。

### 41. 閾値自己回帰(TAR/SETAR)
- 何が分かるか: 閾値を超えたかでAR係数が変わる非線形モデル。
- 使う場面: 価格差が大きい時だけ回帰する(裁定コストの閾値)。
- 前提と壊れ方: 閾値の探索で偽陽性、検定の分布が非標準。
- 市場の落とし穴: 取引コストが閾値を作るので、内的に整合。閾値の推定誤差で性能は過大評価されやすい。
- コード:
```python
import numpy as np, statsmodels.api as sm
def tar(y, c):
    x = y.shift(1); lo = (x <= c)
    X = np.column_stack([lo*x, ~lo*x]); return sm.OLS(y[1:], X[1:]).fit().ssr
```
- 出典: Hansen 非線形の章(関連)。

## F. 多変量

### 42. VAR
- 何が分かるか: 複数の系列の相互の遅れ依存を、全式同形の回帰で表す。
- 使う場面: 通貨ペア間・暗号資産間のリード・ラグ。
- 前提と壊れ方: 定常、パラメータ数が多く標本が必要。次数はAIC/BIC。
- 市場の落とし穴: 同時点の相関が主で、遅れの予測力は小さい。取引費用で消える。
- コード:
```python
from statsmodels.tsa.api import VAR
m = VAR(df.dropna()); sel = m.select_order(10)
res = m.fit(sel.aic)
```
- 出典: Hansen 多変量時系列、Shumway-Stoffer 第5章。

### 43. インパルス応答
- 何が分かるか: ある系列にショックを入れたときの、各系列の反応の経路。
- 使う場面: VARの結果の解釈。
- 前提と壊れ方: 同時点の順序(コレスキー)で結果が変わる。構造識別の仮定が必要。
- 市場の落とし穴: 順序の恣意性が大きい。一般化IR(順序に依存しない)も併記。
- コード:
```python
irf = res.irf(10); irf.plot(orth=True)
```
- 出典: Hansen 多変量時系列。

### 44. 予測誤差分散分解
- 何が分かるか: ある系列の予測誤差分散のうち、各ショックが占める割合。
- 使う場面: どの市場が他へ影響を与えるか(波及)。
- 前提と壊れ方: インパルス応答と同じ順序依存。
- 市場の落とし穴: 危機時に割合が変わる(時変)。ローリングで確認。
- コード:
```python
fe = res.fevd(10); fe.summary()
```
- 出典: Hansen 多変量時系列。

### 45. グレンジャー因果
- 何が分かるか: Xの過去がYの予測を改善するかの検定。真の因果ではない。
- 使う場面: リード・ラグ関係の探索。
- 前提と壊れ方: 定常が必要。第三の変数や、共通のショックで見かけの関係。
- 市場の落とし穴: 非同期の時刻(取引所の時差・約定遅延)で見かけの因果が生じる。
- コード:
```python
from statsmodels.tsa.stattools import grangercausalitytests
grangercausalitytests(df[["y", "x"]].dropna(), maxlag=5)
```
- 出典: Hansen 多変量時系列、Shumway-Stoffer。

### 46. VECM
- 何が分かるか: 共和分のある系列で、長期の均衡への引き戻しと短期の動きを同時に表す。
- 使う場面: 共和分が確認されたペア・バスケット。
- 前提と壊れ方: 共和分階数の選択に依存。
- 市場の落とし穴: 共和分関係は標本外で壊れやすい(構造変化)。ローリングで検証。
- コード:
```python
from statsmodels.tsa.vector_ar.vecm import VECM
res = VECM(df, k_ar_diff=2, coint_rank=1, deterministic="co").fit()
print(res.alpha, res.beta)
```
- 出典: Hansen 多変量時系列(共和分)。

### 47. Engle-Granger共和分
- 何が分かるか: 2系列の線形結合(スプレッド)が定常かを、残差のADFで検定する。
- 使う場面: ペア取引の候補選び。
- 前提と壊れ方: 従属変数の選び方で結果が変わる。係数推定の誤差を考慮した臨界値が必要。
- 市場の落とし穴: 多数ペアから選ぶと多重検定で偽の共和分が出る。
- コード:
```python
from statsmodels.tsa.stattools import coint
stat, p, crit = coint(y1, y2, trend="c")
```
- 出典: Hansen 時系列、Shumway-Stoffer。

### 48. Johansen共和分
- 何が分かるか: 3本以上でも共和分の本数(階数)を、最尤で検定する。
- 使う場面: バスケット(複数通貨・指数)の均衡関係。
- 前提と壊れ方: 次数・定数項の指定に敏感。小標本でサイズが歪む。
- 市場の落とし穴: 次元が増えると過剰検出しやすい。
- コード:
```python
from statsmodels.tsa.vector_ar.vecm import coint_johansen
j = coint_johansen(df, det_order=0, k_ar_diff=2)
print(j.lr1, j.cvt)
```
- 出典: Hansen 多変量時系列。

### 49. OUプロセスと半減期
- 何が分かるか: スプレッドが平均へ戻る速さ(半減期)。
- 使う場面: ペア取引の保有期間の目安。
- 前提と壊れ方: AR(1)係数の推定の小標本バイアス。
- 市場の落とし穴: 半減期が取引コスト・約定遅延に対して短すぎれば実行不可。
- コード:
```python
import numpy as np, statsmodels.api as sm
d = s.diff().dropna(); l = s.shift(1).dropna()
b = sm.OLS(d, sm.add_constant(l)).fit().params.iloc[1]
half = -np.log(2) / np.log(1 + b)
```
- 出典: Shumway-Stoffer(AR・状態空間)。

## G. 回帰の推論と診断

### 50. HAC標準誤差(Newey-West)
- 何が分かるか: 自己相関・異分散があっても妥当な係数の標準誤差。
- 使う場面: 重なるリターンの予測回帰、HAR、イベント回帰。
- 前提と壊れ方: バンド幅(maxlags)の選択。小標本でサイズが歪む。
- 市場の落とし穴: 重なる期間hの回帰ではlags≥h-1。高頻度は自己相関が強く、バンド幅不足で過大なt値。
- コード:
```python
import statsmodels.api as sm
fit = sm.OLS(y, sm.add_constant(X)).fit(cov_type="HAC", cov_kwds={"maxlags": 10})
print(fit.summary())
```
- 出典: Hansen 時系列の推定・推論の章。

### 51. 異分散検定(White/Breusch-Pagan)
- 何が分かるか: 誤差の分散が説明変数に依存するか。
- 使う場面: 回帰の事前診断。
- 前提と壊れ方: 対立仮説の形に依存。
- 市場の落とし穴: ほぼ常に棄却。堅牢な標準誤差(HC/HAC)を最初から使う。
- コード:
```python
from statsmodels.stats.diagnostic import het_white, het_breuschpagan
print(het_breuschpagan(fit.resid, fit.model.exog)[:2])
```
- 出典: Hansen 回帰の診断の章。

### 52. 自己相関検定(Durbin-Watson/Breusch-Godfrey)
- 何が分かるか: 回帰残差に系列相関があるか。
- 使う場面: 時系列回帰の残差確認。
- 前提と壊れ方: DWは遅れ変数があると使えない。BGは一般的。
- 市場の落とし穴: 残差に相関があるとOLSのSEが誤る→HACへ。
- コード:
```python
from statsmodels.stats.diagnostic import acorr_breusch_godfrey
print(acorr_breusch_godfrey(fit, nlags=5)[:2])
```
- 出典: Hansen 時系列の回帰。

### 53. 多重共線性(VIF)
- 何が分かるか: 説明変数が互いにどれだけ重なっているか。
- 使う場面: 特徴量の絞り込み、係数の不安定さの診断。
- 前提と壊れ方: 予測だけが目的なら大問題ではない(解釈が目的の時に問題)。
- 市場の落とし穴: 同じ指標の複数窓(RSI9/14/21)は強く相関。
- コード:
```python
from statsmodels.stats.outliers_influence import variance_inflation_factor as vif
v = [vif(X.values, i) for i in range(X.shape[1])]
```
- 出典: Hansen 回帰の診断。

### 54. 外れ値・影響点(Cook距離/てこ比)
- 何が分かるか: 少数の観測が係数をどれだけ動かすか。
- 使う場面: 回帰結果が少数日・少数約定に依存していないかの確認。
- 前提と壊れ方: 単一点の影響を見る。複数の外れ値が互いを隠す。
- 市場の落とし穴: 経済指標・流動性枯渇の数点が係数を決めることが多い。除いた結果も併記。
- コード:
```python
inf = fit.get_influence()
cooks = inf.cooks_distance[0]; lev = inf.hat_matrix_diag
```
- 出典: Hansen 回帰の診断(影響点)。

### 55. ロバスト回帰(Huber/RLM)
- 何が分かるか: 外れ値の影響を抑えた回帰係数。
- 使う場面: 裾が厚い誤差の回帰。
- 前提と壊れ方: 重み関数の選択。解釈が平均でなくなる。
- 市場の落とし穴: 本物の大きな動き(情報)まで抑えてしまう可能性。
- コード:
```python
import statsmodels.api as sm
m = sm.RLM(y, sm.add_constant(X), M=sm.robust.norms.HuberT()).fit()
```
- 出典: Hansen 回帰の診断。

### 56. 分位点回帰
- 何が分かるか: 平均でなく条件付き分位点(例: 5%点)が説明変数にどう依存するか。
- 使う場面: VaR、尾部リスクの要因、非対称な効果。
- 前提と壊れ方: 分位が極端だとデータが少なく不安定。分位の交差。
- 市場の落とし穴: 異分散を内包する。ボラが説明変数なら分位の傾きが自然に変わる。
- コード:
```python
import statsmodels.formula.api as smf
q = smf.quantreg("y ~ x", df).fit(q=0.05)
print(q.params)
```
- 出典: Hansen 分位点回帰の章。

### 57. 操作変数/2SLS
- 何が分かるか: 説明変数が誤差と相関(内生)でも、外生の操作変数で因果効果を推定する。
- 使う場面: 内生性(同時決定・測定誤差)がある回帰。
- 前提と壊れ方: 操作変数の関連性(弱い操作変数)と外生性が必要。弱いとバイアスと大きい分散。
- 市場の落とし穴: 良い操作変数が少ない。遅れ変数を操作変数にしても自己相関で外生性が崩れる。
- コード:
```python
from linearmodels.iv import IV2SLS
r = IV2SLS(y, exog, endog, instr).fit(cov_type="robust")
print(r.first_stage)
```
- 出典: Hansen 操作変数の章。

### 58. GMM
- 何が分かるか: モーメント条件から推定する。過剰識別(J検定)でモデルを検定できる。
- 使う場面: 資産価格モデル、パネル動学。
- 前提と壊れ方: 操作変数が多いと小標本バイアス。
- 市場の落とし穴: 重み行列の推定が不安定。
- コード:
```python
from linearmodels.iv import IVGMM
r = IVGMM(y, exog, endog, instr).fit()
print(r.j_stat)
```
- 出典: Hansen GMMの章。

### 59. 固定効果(パネル)
- 何が分かるか: 個体(銘柄・通貨)ごとの不変の差を除いて、時間変動の関係を推定する。
- 使う場面: 複数資産のクロスセクション+時間のデータ。
- 前提と壊れ方: 時間不変の変数は推定できない。
- 市場の落とし穴: 時間固定効果(日ダミー)を入れて市場共通ショックを除く。
- コード:
```python
from linearmodels.panel import PanelOLS
m = PanelOLS(y, X, entity_effects=True, time_effects=True).fit(cov_type="clustered", cluster_entity=True)
```
- 出典: Hansen パネルデータの章。

### 60. 変量効果とHausman検定
- 何が分かるか: 個体効果が説明変数と無相関と置いてよいかの検定。
- 使う場面: 固定効果と変量効果の選択。
- 前提と壊れ方: 通常の形は等分散・独立が必要。
- 市場の落とし穴: 通貨・銘柄の個体効果はリスクと相関しやすく、固定効果が無難。
- コード:
```python
from linearmodels.panel import RandomEffects
re = RandomEffects(y, X).fit()
```
- 出典: Hansen パネルデータの章。

### 61. クラスタ標準誤差
- 何が分かるか: 同じ群(銘柄・日)内の相関を許した標準誤差。
- 使う場面: パネル回帰、イベント回帰。
- 前提と壊れ方: 群の数が少ない(<30程度)と過小評価。
- 市場の落とし穴: 日と銘柄の両方で相関があるので二重クラスタが望ましい。
- コード:
```python
fit = sm.OLS(y, X).fit(cov_type="cluster", cov_kwds={"groups": groups})
```
- 出典: Hansen クラスタ・パネルの章。

### 62. イベントスタディ(累積異常収益)
- 何が分かるか: 事件(発表・上場)の前後の、通常のリターンからの逸脱の累積。
- 使う場面: 経済指標・ニュースの価格への影響。
- 前提と壊れ方: 推定窓で通常の関係を推定し、事象窓で比較。事象の重なり・クラスタ化に注意。
- 市場の落とし穴: 発表時刻が秒単位で重要。ボラ上昇時の分散を補正しないと棄却しすぎる(標準化異常収益)。
- コード:
```python
import statsmodels.api as sm
est = sm.OLS(r_asset[est_win], sm.add_constant(r_mkt[est_win])).fit()
ar = r_asset[ev_win] - est.predict(sm.add_constant(r_mkt[ev_win]))
car = ar.cumsum()
```
- 出典: Hansen 回帰・政策評価の章(関連)。

### 63. 差の差(DiD)
- 何が分かるか: 処置群の前後の変化から対照群の前後の変化を引き、効果を推定する。
- 使う場面: 規則変更・取引制度変更の効果。
- 前提と壊れ方: 平行トレンドの仮定。
- 市場の落とし穴: 対照群が市場共通ショックを受けていないと偏る。
- コード:
```python
import statsmodels.formula.api as smf
m = smf.ols("y ~ treat*post", df).fit(cov_type="cluster", cov_kwds={"groups": df.unit})
```
- 出典: Hansen 因果推論の章。

### 64. 回帰の誤特定検定(RESET)
- 何が分かるか: 関数形(非線形項の欠落)がないか。
- 使う場面: 線形回帰の検証。
- 前提と壊れ方: 検出するだけで原因は示さない。
- 市場の落とし穴: 非線形性は閾値・レジームで出る。
- コード:
```python
from statsmodels.stats.diagnostic import linear_reset
print(linear_reset(fit, power=3, use_f=True))
```
- 出典: Hansen 回帰の診断。

### 65. 正則化回帰(Ridge/Lasso)
- 何が分かるか: 係数を縮めて、多数の特徴量でも過学習を抑える。
- 使う場面: 特徴量が多い予測。
- 前提と壊れ方: 標準化が必須。選択された変数は標本で不安定。
- 市場の落とし穴: 時系列交差検証で罰則を選ぶ。漏れ(将来情報)に注意。
- コード:
```python
from sklearn.linear_model import LassoCV
from sklearn.model_selection import TimeSeriesSplit
m = LassoCV(cv=TimeSeriesSplit(5)).fit(Xs, y)
```
- 出典: Hansen 高次元回帰(関連)。

## H. 予測評価・結合

### 66. 予測精度指標(MAE/RMSE/MASE)
- 何が分かるか: 予測の誤差の大きさ。MASEは素朴予測で割り、系列間で比較できる。
- 使う場面: 予測モデルの比較。
- 前提と壊れ方: 指標で順位が変わる。損失を用途(損益)に合わせる。
- 市場の落とし穴: 方向の的中率・誤差でなく、費用控除後の損益で評価する。
- コード:
```python
import numpy as np
mase = np.mean(np.abs(e)) / np.mean(np.abs(np.diff(y_train)))
```
- 出典: fpp3 第5章(精度)。

### 67. Diebold-Mariano検定
- 何が分かるか: 2つの予測の損失差の平均が0かを検定する。
- 使う場面: 新モデルが基準より有意に良いか。
- 前提と壊れ方: 損失差の自己相関にHACを使う。小標本で過大棄却(補正版が要る)。入れ子モデルでは使えない。
- 市場の落とし穴: 多数のモデルから勝者を選ぶと多重検定。MCSやSPAへ。
- コード:
```python
import numpy as np, statsmodels.api as sm
d = (e1**2 - e2**2)
r = sm.OLS(d, np.ones(len(d))).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
print(r.tvalues, r.pvalues)
```
- 出典: fpp3(予測比較)、Hansen 予測の章。

### 68. Mincer-Zarnowitz回帰
- 何が分かるか: 実現値を予測値へ回帰し、切片0・傾き1(偏りなし・較正)かを検定する。
- 使う場面: 予測の較正チェック、ボラ予測の偏り。
- 前提と壊れ方: HAC標準誤差を使う。
- 市場の落とし穴: 傾きが1未満(予測が過大)は過学習のサイン。
- コード:
```python
import statsmodels.api as sm
m = sm.OLS(actual, sm.add_constant(pred)).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
print(m.wald_test("const = 0, x1 = 1", scalar=True))
```
- 出典: Hansen 予測評価(関連)。

### 69. モデル信頼集合(MCS)
- 何が分かるか: 多数のモデルのうち、最良と区別できないモデルの集合。
- 使う場面: 多数のモデル・特徴量から1つを選ぶ前の多重性の補正。
- 前提と壊れ方: ブロックブートストラップが必要。損失の定義に依存。
- 市場の落とし穴: 標本が短いと集合が大きく、選べない。それ自体が情報。
- コード:
```python
from arch.bootstrap import MCS
mcs = MCS(losses_df, size=0.10); mcs.compute()
print(mcs.included)
```
- 出典: arch公式(multiple comparison)。

### 70. 予測の結合
- 何が分かるか: 複数予測の平均(単純平均や重み付き)で、単独より安定した予測を得る。
- 使う場面: 似た精度の複数モデル。
- 前提と壊れ方: 重みの推定誤差が大きい。単純平均がしばしば最良。
- 市場の落とし穴: 相関が高い予測は分散効果が小さい。
- コード:
```python
combo = pd.concat([f1, f2, f3], axis=1).mean(axis=1)
```
- 出典: fpp3 第5章(結合)・第13章。

### 71. 階層的予測(リコンサイル)
- 何が分かるか: 階層(全体と各部分)の予測が足し上げで整合するよう調整する。
- 使う場面: 全体と個別、時間粒度の階層(日・時)。
- 前提と壊れ方: 階層構造が既知。ボトムアップ/MinTなどの選択。
- 市場の落とし穴: 通貨ペアのトライアングル(EURUSD・USDJPY・EURJPY)の整合を保つ用途で応用できる。
- コード:
```python
import numpy as np
S = np.array([[1,1],[1,0],[0,1]])           # 合計, A, B
P = np.linalg.pinv(S)                        # 最小二乗の調整行列
coherent = S @ P @ base_forecasts
```
- 出典: fpp3 第11章。

### 72. ブロックブートストラップ(定常/移動ブロック)
- 何が分かるか: 自己相関を保って再標本化し、統計量の分布・信頼区間を得る。
- 使う場面: シャープレシオ・損益の信頼区間、検定。
- 前提と壊れ方: ブロック長の選択。長期記憶には短すぎる。
- 市場の落とし穴: 単純な独立再標本化はボラのクラスタを壊し、区間が狭すぎる。
- コード:
```python
from arch.bootstrap import StationaryBootstrap
bs = StationaryBootstrap(20, ret.values)
ci = bs.conf_int(lambda x: x.mean()/x.std(), 1000, method="percentile")
```
- 出典: arch公式(bootstrap)、Hansen ブートストラップの章。
