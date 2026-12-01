# 論文・公開手法の調査表

## 要約

- 目的: 論文と、実際に使われている手法・公開ソフトを広く調べ、出典・主張・必要データ・実装の要点を1つの表にします。
- 状態: 調査済み(2026-12-01)。33件。実測は [実測表](literature-methods-results.md) にあります。
- 最終確認日: 2026-12-01
- 親ページ: [論文・公開手法の調査と実測](literature-methods.md)
- 関連: [公開手法の予想役](external-experts-open-source.md)、[構造の走査と仮説の検証](research-structure-scan.md)
- 対象外: 実測の数値と判定(親ページと実測表に書きました)。


調べ方: WebSearch で論文・公開ソフトの書誌を確認しました(2026-12-01)。「確認」は検索結果で書誌を確認できたもの、「既知」は検索では確認できず、著者と年を記憶から書いたもの(URLなし)です。成績の主張は、出典の主張であり、このページの実測ではありません。出典が確認できないものも、データで答えを出すために一覧に入れます。

| # | 手法 | 出典(著者・年・URL) | 出典の主張 | 必要データ | 実装の要点 | 出典の確認 |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 時系列モメンタム(TSMOM) | Moskowitz, Ooi, Pedersen, J. Financial Economics 104(2), 2012。https://econpapers.repec.org/RePEc:eee:jfinec:v:104:y:2012:i:2:p:228-250 | 58の先物・為替で、1〜12か月の過去の変化が続く。長い期間では一部戻る | 日足(終値) | 過去L本の変化の符号、変動で割って建てる(`tsmom`、`tsmom_vt`) | 確認 |
| 2 | 暗号資産のモメンタム・サイズ | Liu, Tsyvinski, Wu, J. Finance 77(2), 2022。https://www.nber.org/papers/w25882 | 市場・サイズ・モメンタムの3因子が暗号資産の横断面を説明する。1〜4週のモメンタムが効く | 日足・週足 | 暗号資産の日足TSMOM、横断面の順位(`rank_gbm`) | 確認 |
| 3 | 暗号資産の資産クラスの総覧 | Borri, Liu, Tsyvinski, Wu, arXiv:2510.14435(2026)。https://arxiv.org/pdf/2510.14435v3 | 暗号資産の経験則の整理 | - | 参考のみ | 確認(書誌のみ) |
| 4 | 注文フロー不均衡(OFI) | Cont, Kukanov, Stoikov, J. Financial Econometrics 12(1), 2014。https://arxiv.org/abs/1011.6402 | 短い区間の中値の変化は、最良気配の需給の不均衡でほぼ決まる(傾きは板の厚さに反比例) | 板の変化(最良気配) | 板が無いので、taker買い-売りの偏り(Binance現物の1分足)で代理(`ofi`) | 確認 |
| 5 | Hawkes過程・マイクロ構造 | Bacry, Mastromatteo, Muzy, arXiv:1502.04592(2015)。https://arxiv.org/abs/1502.04592 | 取引の到着は自己励起で、波になる | 約定の時刻 | 取引数の指数減衰の強度÷基準の波と、taker偏りの向き(`hawkes`)。カーネルの当てはめはしない(代理) | 確認 |
| 6 | HAR-RV | Corsi, J. Financial Econometrics 7(2), 2009(既知) | 日・週・月の平均の実現ボラの回帰が、長い記憶のボラをよく予測する | 日の実現ボラ(時間足の二乗の和) | 四半期ごとに学び直すHAR(対数)とEWMAの比較(`har`) | 既知 |
| 7 | ボラ管理ポートフォリオ | Moreira, Muir, J. Finance 2017。https://www.nber.org/papers/w22208 | 前月の分散の逆数で建てると、シャープが上がる | 日の分散 | 位置=目標÷予測ボラ(上限3)の買い持ち | 確認 |
| 8 | 為替のモメンタム | Menkhoff, Sarno, Schmeling, Schrimpf, J. Financial Economics 106(3), 2012。https://www.bis.org/publ/work366.pdf | 通貨のモメンタムはキャリーと別物で、取引費用の後も残る(横断面) | 通貨の日・月足 | 円クロス6本の時系列版(`tsmom`)と横断面の順位(`rank_gbm`) | 確認 |
| 9 | 為替のキャリー | Lustig, Roussanov, Verdelhan, Rev. Financial Studies 24, 2011。https://www.nber.org/papers/w14082 | 先物ディスカウントで並べた通貨に共通のリスク因子がある | 各国の短期金利 | 金利の系列がデータに無く、測れない(ECBの金利のみ) | 確認 |
| 10 | 為替のバリュー・キャリー・トレンド | Russell Investments, Absolute Return Currency Strategy(公開記事)。https://russellinvestments.com/content/ri/us/en/insights/russell-research/2024/05/case-study-absolute-return-currency-strategy.html | キャリー・購買力平価のバリュー・トレンドの3因子 | 金利・PPP・価格 | トレンドだけ測定。PPPと金利は無いので測れない | 確認 |
| 11 | ASRR | 利用者が挙げた名称。検索では該当の手法を確認できませんでした | 不明 | 不明 | 測れない(定義を確認できない) | 未確認 |
| 12 | 通貨の強弱の主成分 | 自作(円の共通の動きを第1主成分にする。因子の考え方は Lustig 他 2011) | 円の共通の動きが円クロス全体の分散の大半を占める | 円クロス6本の日足 | 250日の窓・21日ごと更新の第1主成分、残差の反転と共通因子のモメンタム(`pca`) | 自作 |
| 13 | ペアトレード | Gatev, Goetzmann, Rouwenhorst, Rev. Financial Studies 19(3), 2006。https://econpapers.repec.org/RePEc:oup:rfinst:v:19:y:2006:i:3:p:797-827 | 正規化価格の距離が近いペアの乖離は戻り、年11%の超過 | 日足 | 対数価格のスプレッドのz。比率は固定1、ローリングOLS、Kalman(`pairs`) | 確認 |
| 14 | 共和分・Kalmanのペア | Elliott, van der Hoek, Malcolm, Quantitative Finance 5(3), 2005(Kalmanの使用は検索で未確認)。Engle-Grangerの検定は statsmodels `coint` | スプレッドを平均回帰の状態空間で扱う | 日足 | Kalmanで傾きと切片を逐次更新し、予測誤差のzで建てる | 確認(書誌のみ) |
| 15 | タートル・ドンチアン | Faith, Way of the Turtle, 2007(既知)。解説: https://www.stockopedia.com/content/turtle-trading-rules-trend-following-investing-based-on-20-55-day-highs-58024 | 20日・55日の高安の突破で建て、10日・20日の反対側で手仕舞い | 日足(高安) | `donchian`(出口あり・なし) | 解説で確認 |
| 16 | 一目均衡表 | 細田悟一, 1969(既知)。公開の指標の定義 | 価格が雲の上で転換線が基準線の上なら買い | 高安 | `ichimoku`(9-26-52、7-22-44、18-52-104) | 既知 |
| 17 | Supertrend | freqtrade-strategies の Supertrend.py。https://raw.githubusercontent.com/freqtrade/freqtrade-strategies/a9a3fc2bbfce51985eee28f2145a71ed1c790a3a/user_data/strategies/Supertrend.py(GPL-3.0。コードは写さず定義だけ) | ATRの帯の上下で買い売り | 高安終値 | `supertrend`(ATR 7・10・14、倍率2・3・4) | 確認 |
| 18 | RSI(2)(Connors) | Connors, Alvarez, Short Term Trading Strategies That Work, 2008/2009。解説: https://chartschool.stockcharts.com/table-of-contents/trading-strategies-and-models/trading-strategies/rsi-2 | 200日平均の上でRSI(2)が低ければ買い、5日平均の上で手仕舞い | 日足 | `rsi2`(閾値5・10・20、トレンド条件の有無) | 解説で確認(数値は版で違う) |
| 19 | IBS | Connors系の公開の指標(既知) | 終値が足の下端なら翌日戻る | 高安終値 | `ibs`(閾値0.1・0.2・0.3) | 既知 |
| 20 | 短期の反転 | Jegadeesh 1990、Lehmann 1990(既知) | 1週〜1か月の勝ち負けは反転する | 日足 | `reversal`(1〜10本) | 既知 |
| 21 | メタラベリング | López de Prado, Advances in Financial Machine Learning, Wiley 2018, 第3章。https://www.wiley-vch.de/en/areas-interest/finance-economics-law/advances-in-financial-machine-learning-978-1-119-48208-6 | 主の合図の向きは固定し、副のモデルが「建てるか」だけを決める | 主の合図の結果 | 63本モメンタムを主、勾配ブースティングが「当たる確率」(`meta`) | 確認(目次) |
| 22 | 分数の差分 | 同書 第5章 | 価格の記憶を残して定常化する | 価格 | 固定幅(100本)・d=0.4の重み(`fd`) | 確認(目次) |
| 23 | パージ・禁止期間つきCV | 同書 第7章(パージ、禁止期間) | 重なるラベルの漏れを防ぐ | - | 検証の前後200行を学習から除く5分割(`purged_cv`) | 確認(目次) |
| 24 | funding・basis | Schmeling, Schrimpf, Todorov, Crypto Carry, BIS WP 1087(2023)。https://www.bis.org/publ/work1087.pdf | 先物-現物の差(キャリー)は年10%超で、高いと暴落を予測する | 先物の価格・資金調達率 | 保存は2024-01のBTC約1か月だけ。相関のみ(`funding`) | 確認 |
| 25 | 清算カスケード・ストップ高低の反発 | 一次の論文は確認できません。既存の自作仮説([急落後の反発](capitulation-leadlag.md))と同じ型 | 急落の後は反発する | 1時間足 | 変動のk倍の急落の逆向きをh本持つ(`crash_rebound`) | 自作 |
| 26 | 曜日・時間帯・月末月初 | Lakonishok, Smidt, Rev. Financial Studies 1988(既知。月末月初=月末前日から3日目の効果は二次資料で確認) | 月末前後は高い | 日足・時間足 | 曜日・時間帯のバケット平均の符号。月末月初は固定の出典の向き(`season`) | 二次資料で確認 |
| 27 | オーバーナイトとイントラデイ | Lou, Polk, Skouras, J. Financial Economics 134(1), 2019。https://econpapers.repec.org/RePEc:eee:jfinec:v:134:y:2019:i:1:p:192-213 | 利益は夜(寄り前)か昼のどちらかに偏る。Cliff, Cooper, Gulen 2008も同じ方向 | 始値と終値 | 引け買い・寄り売り(`overnight`) | 確認 |
| 28 | ボラが低い時のブレイク | ボリンジャーのスクイーズ、Crabel 1990のORB(既知)。公開のTradingViewの指標が多数 | 収縮の後は拡大する | 高安 | 短期ボラ÷長期ボラが閾値未満の時だけ新規のドンチアン(`lowvol_breakout`) | 既知 |
| 29 | 分位点回帰 | Koenker, Bassett 1978(既知) | 平均でなく条件付き分位を予測する | 特徴 | 勾配ブースティングの0.2・0.5・0.8分位。区間が0をまたがない時だけ建てる(`quantile`) | 既知 |
| 30 | ランク学習 | G-Researchの暗号資産予測コンペ(上位3組が LightGBM)。https://www.gresearch.com/news/wrapping-up-the-g-research-crypto-forecasting-competition/ | 特徴の作り込みが効く。時系列APIで先読みを防ぐ | 多銘柄 | 同時刻の銘柄の順位を回帰し、上位1/3を買い下位1/3を売る(`rank`) | 確認 |
| 31 | 恐怖と強欲の指数 | alternative.me のCrypto Fear and Greed Index。データは `data/external.sqlite3` の `crypto_fng` | 極端な恐怖は買い場 | 日次の指数 | 閾値20/80、25/75、35/65の逆張りと順張り(`fng`) | データを使用 |
| 32 | 公開ソフトの枠組み(Freqtrade、Jesse、vectorbt、QuantConnect) | freqtrade-strategies(上記)。Jesse、vectorbt、QuantConnectの個別の公開戦略は、検索では確認できませんでした | 指標の組み合わせの戦略が多数 | - | 指標の定義だけ使い、コードは写さない | 一部確認 |
| 33 | Pythonの指標ライブラリ | ta 0.11.0(MIT)、statsmodels、arch、lightgbm を `.venv` に入れた(pyprojectの依存は変えていない)。pandas-ta、tsfresh、sktimeは重く、手法の定義だけで足りるので入れていない | - | - | 研究用。手法は自前で書いた(numba) | 実施 |
