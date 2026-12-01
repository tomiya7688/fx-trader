# 調査の記録（未知の手法・データの探索）

## 要約

- 目的: 『調査』（requirements.md 2.0）として、自分の既知の手法の再確認ではなく、世の中にある未知の手法・データ・実装を広く探し、有望なものを実データで試した記録です。
- 範囲: Kaggleの金融競技会、取引者のコミュニティ、近年の論文、GitHub、公開データの在り処。英語・日本語・中国語・韓国語・ロシア語で検索しました。
- 結果の要点は、下の「実測」に書きます。出典の本文まで読めたものと、検索結果の要旨だけのものは、列「確認の深さ」で分けています。
- 状態: 実施中（2026-12-01）
- 最終確認日: 2026-12-01
- 親ページ: [設計書の目次](../README.md)
- 関連: [公開手法の予想役](external-experts-open-source.md)、[構造の走査と仮説の検証](research-structure-scan.md)、[データ収集](data-collection.md)

## 調べ方と限界

- 道具は WebSearch（標準と拡張）と WebFetch です。Kaggleの議論ページは本文を取得できず（動的ページ）、勝者の特徴量の詳細は、二次資料（解説記事、再実装のリポジトリ）に頼りました。二次資料は「確認の深さ」を「要旨」としています。
- 日本語・中国語・韓国語・ロシア語の検索は、いずれも学術的な検証記事には当たらず、一般向けの解説が中心でした。日本語では仲値（ごとおび）の検証だけ、論文に当たりました。
- 『勝てる』という自己申告の数値は、再現できるまで採用の根拠にしません。出典の主張は、そのまま書き、再現性の所見を別の列に書きました。

## 調査表

確認の深さ: 本文=本文または要約ページを読んだ。要旨=検索結果の要旨だけ。名のみ=存在を確認しただけ。

| # | 分類 | 手法・データ | 出典 | 主張 | 必要データ | 再現性の所見 | 確認の深さ | 試した番号 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | Kaggle | G-Research Crypto: 上位3チームはLightGBM、特徴の作り込みが効いた | [G-Research](https://www.gresearch.com/news/wrapping-up-the-g-research-crypto-forecasting-competition/) | モデルより特徴が効く。2チームが最後の3か月を実市場で採点 | 暗号資産の1分足 | 勝者の特徴の詳細は未公開（本文に無い）。考え方のみ使える | 本文 | S08 |
| 2 | Kaggle | G-Research: 市場に対する残差の15分の対数収益を標的にし、t+1から測る | [再実装 Wy66wy](https://github.com/Wy66wy/g-research-crypto-forecasting) | 標的を市場成分で割り引くと、銘柄固有の動きが取れる | 複数銘柄の1分足 | 再実装でありコンペの勝者のコードではない。標的の作り方は自前で再現できる | 要旨 | S06 |
| 3 | Kaggle | Jane Street 2021: 教師あり自己符号化器とMLPの同時学習＋XGBoost | [解説](https://bullettech.github.io/BulletTech/Main_Course/Machine_Learning/2022-01-30-Kaggle-exp-s2) | 事前学習を分けず同時に学ぶと、検証の漏れを避けられる | 匿名化した特徴 | 特徴が匿名で、当方のデータに直接は使えない。考え方のみ | 本文 | なし |
| 4 | Kaggle | Jane Street: 購入前の期間を空けた時系列の分割（PurgedGroupTimeSeriesSplit） | [解説](https://bullettech.github.io/BulletTech/Main_Course/Machine_Learning/2021-09-02-Kaggle-janestreet) | 上位解法の共通の過学習防止 | なし | 当方の逐次の四半期学習（学習は予測の直前まで保有分を空ける）で同等 | 要旨 | S08 |
| 5 | Kaggle | Jane Street 2025 リアルタイム予測: GRU＋オンライン学習、補助の目的変数 | [まとめ](https://anilkeshwani.github.io/garden/Clippings/Jane-Street-Real-Time-Market-Data-Forecasting--Kaggle) | オンライン学習でCVが+0.008 | 79特徴・9目的変数 | 出所不明の二次資料。数値は検証できない | 要旨 | なし |
| 6 | Kaggle | Optiver Trading at the Close: 一致量・不均衡量の移動統計が最大の効き | [議論481600](https://www.kaggle.com/competitions/optiver-trading-at-the-close/discussion/481600) | ローリング特徴を削ると検証が悪化 | 株の板の不均衡 | 銀メダル解。当方に引け前の板は無い | 要旨 | なし |
| 7 | Kaggle | Optiver: 二項の比（x−y）/（x+y）を価格・数量の全組で作る | [nimashahbazi](https://github.com/nimashahbazi/optiver-trading-close) | 不均衡の比が利得 | 板 | 比の作り方は、暗号資産の買い手主導の比（S04）に流用 | 要旨 | S04 |
| 8 | Kaggle | Optiver: 合成の市場平均価格と超過の注文の流れ（市場全体との差） | [martinlpp](https://github.com/martinlpp/60-second-closing-auction-return-prediction---Late-Submission-Kaggle-project) | 市場全体との差の特徴 | 全銘柄の板 | 銘柄間の差は、BTC残差（S06）で代用 | 要旨 | S06 |
| 9 | Kaggle | Optiver Realized Vol: 取引の順序を刻み値から復元（漏れ）、似た時刻のKNN | [解説](https://chrisrichardmiles.github.io/chrisrichardmiles/projects/optiver/index_optiver.html) | 時刻IDの並びが漏れになる | 匿名の株 | 漏れの利用は運用で使えない。除外 | 要旨 | なし |
| 10 | Kaggle | DRW Crypto Market Prediction: 5〜30期間のローリング統計 | [yykwan](https://yykwan.github.io/proj/DRW.html) | 板の不均衡特徴は触れていない | 匿名の特徴 | 個人の記事で、順位の根拠は不明 | 要旨 | なし |
| 11 | Kaggle | Ubiquant: 勝者の解法は見つからなかった | （検索で出ず） | - | - | 調査の空白。Kaggleの議論は動的で取得できなかった | 名のみ | なし |
| 12 | 論文 | 暗号資産の微細構造: 板・約定の少数の特徴（OFI、スプレッド、VWAPと中値の差）が銘柄をまたいで同じ重要度。CatBoost＋GMADL。テイカー・メイカー両方で検証 | [arXiv 2602.00776](https://arxiv.org/abs/2602.00776) | 短期の収益に単調なOFI効果。メイカーとテイカーは急落時に分かれた | Binance先物の秒の板・約定 | 本文の成績の数値は取得できず。当方のデータは1分の買い手主導の出来高までで、秒の板は無い | 要旨 | S04、S08 |
| 13 | 論文 | 板の注文の流れの不均衡の他株への影響（Cont-Cucuringu-Zhang） | [arXiv 2112.13213](https://arxiv.org/abs/2112.13213) | 他銘柄の過去のOFIが予測を改善。短い時間で減衰 | 株の板 | 株の話。暗号資産のBTC→アルトに置き換えた考え方は既に先行遅行で試験済み | 要旨 | なし |
| 14 | 論文 | ビットコインの市場分断と相互影響（取引所の先行・遅行のネットワーク） | [arXiv 2108.09750](https://arxiv.org/abs/2108.09750) | 手数料体系が先行・遅行の役割を決める。500ms先の分散の10〜37%を説明。実運用（1.5百万ドル）で検証 | 取引所の秒未満の板 | 先行遅行の設計の根拠。当方の1分足では秒未満は見えない | 要旨 | なし |
| 15 | 論文 | Hawkesと連続出力誤差による暗号資産の板の予測 | [arXiv 2312.16190](https://arxiv.org/abs/2312.16190) | 次の注文時刻の推定から符号を予測。ベンチマークより良い | USDT/USDの板 | シミュレーションの比重が大きい。コードの有無は未確認 | 要旨 | なし |
| 16 | 論文 | デジタル資産の板に対する深層学習（時間畳み込み） | [arXiv 2010.01241](https://arxiv.org/abs/2010.01241) | Coinbaseの板でBTCの動きを予測。コードとデータを公開 | 板 | [Globe-Research/deep-orderbook](https://github.com/Globe-Research/deep-orderbook)で再現可能と記載。2020年で、費用後の収益は未確認 | 要旨 | なし |
| 17 | 論文 | 深層の板予測の枠組み LOBFrame（NASDAQ） | [arXiv 2403.09267](https://arxiv.org/abs/2403.09267) | 公開コードで深層モデルを同じ条件で比較 | 板 | 株の話。暗号資産の板があれば移せる | 要旨 | なし |
| 18 | 論文 | 暗号資産の板: 層を重ねるより入力を良くする | [arXiv 2506.05764](https://arxiv.org/abs/2506.05764) | 手作りの1段目・5段目の不均衡の特徴が効く | 板 | 古典的な不均衡は雑音が大きく、平滑化が要る（別の論文の指摘と一致） | 要旨 | S08 |
| 19 | 論文 | 板の不均衡の予測のためのVARとニューラルの混合（Binance） | [arXiv 2411.08382](https://arxiv.org/abs/2411.08382) | 注文の流れの不均衡自体を予測 | Binanceの板 | 収益ではなく不均衡の予測。直接の優位ではない | 要旨 | なし |
| 20 | 論文 | 板の予測（株）、価格変化の深層予測 | [arXiv 2409.14157](https://arxiv.org/abs/2409.14157) | 高頻度の価格変化の深層予測 | 株の板 | コードのリンクは確認できず | 名のみ | なし |
| 21 | 論文 | VPIN（情報の毒性）は予測力が議論中。分類の仕方に依存 | [Easley SSRN 4814346](https://stoye.economics.cornell.edu/docs/Easley_ssrn-4814346.pdf) | VPINは将来の短期変動と相関するが、取引様式に吸収される | 約定 | 向きの予測ではない。変動の予測の補助 | 要旨 | なし |
| 22 | 論文 | 永久先物の基礎（資金調達率、基準、無裁定） | [arXiv 2212.06888](https://arxiv.org/abs/2212.06888) | 資金調達率は先物と現物の乖離を引き戻す | 資金調達率、価格 | 理論。向きの予測の根拠は薄い | 名のみ | S01 |
| 23 | 論文 | 清算の連鎖の早期警戒（7件の暗号資産の清算連鎖） | [arXiv 2607.27070](https://arxiv.org/abs/2607.27070) | 警戒の信号は事象ごとに異なる。Binanceの清算の日次データは終了（2024-03まで） | 清算（有償に限られる） | 清算は公開では取れない。建玉の減少で代用（S03） | 要旨 | S03 |
| 24 | 論文 | 清算の連鎖の分岐の測定 | [arXiv 2608.03616](https://arxiv.org/abs/2608.03616) | 部分臨界の分岐構造 | 清算 | 同上 | 名のみ | なし |
| 25 | 論文 | 暗号資産の資産価格: 機械学習と横断面（Cakici他、IRFA 2024） | [IDEAS](https://ideas.repec.org/a/eee/finana/v94y2024ics1057521924001765.html) | ほとんどのML戦略が費用後も利益。利益は買い側 | 銘柄の横断面の日足 | 当方は4銘柄のみで横断面が成り立たない | 要旨 | なし |
| 26 | 論文 | CTREND: 暗号資産の技術指標からの機械学習による傾向因子（JFQA 2024） | [JFQA](https://jfqa.org/wp-content/uploads/2024/09/24955-trend-factor-cross-section-crypto-returns.pdf) | 3000超の銘柄で傾向の因子 | 日足・多数の銘柄 | 当方の銘柄数では再現できない | 要旨 | なし |
| 27 | 論文 | Empirical Asset Pricing via Machine Learning（Gu-Kelly-Xiu） | [SSRN 3159577](https://papers.ssrn.com/abstract=3159577) | 木とニューラルが線形を上回る | 株の月次 | 著者のコードは未公開。[コペンハーゲン大の再現](https://aef-course.ku.dk/exercises/gu_kelly_xiu.html)あり。月次の株で当方の範囲外 | 要旨 | なし |
| 28 | 論文 | 為替の固定（フィクシング）の前後の収益の巡り（Krohn他） | [Krohn](https://www.wu.ac.at/fileadmin/wu/d/ri/isk/VSFX_2022/Paper/Session_III_1a_Krohn__foreign_Exchange_Fixings_Returns_Around_The_Clock_0712.pdf) | ドルは東京・欧州・ロンドンの固定の前に約2.5bp上がり、後に同じだけ戻る。ディーラーのヘッジ | 為替の分足 | 当方のFXCMの1分足で再現できる。費用（スプレッド）次第 | 要旨 | S09 |
| 29 | 論文 | 東京の仲値の謎（Ito-Yamada） | [WP 352](https://business.columbia.edu/sites/default/files-efs/imce-uploads/Research/Research_Papers/WP_352.Ito-Yamada.Tokyo_Fixing_Puzzles.pdf)、[NBER w22820](https://www.nber.org/papers/w22820) | 仲値の前の注文はドルに偏り、銀行の発表値はドル高に偏る | 為替の分足 | 同上 | 要旨 | S09 |
| 30 | 論文 | 為替の日中の逆転とディーラー（Bank of Canada） | [swp2021-48](https://www.bankofcanada.ca/wp-content/uploads/2021/10/swp2021-48.pdf) | 先物の注文の偏りは日中の逆転と関係せず、仲介者が限界の投資家 | 為替 | 解釈の補強 | 要旨 | S09 |
| 31 | 論文 | ごとおび（5・10の付く日）の仲値アノマリーの統計検定（JAFEE） | [J-STAGE](https://www.jstage.jst.go.jp/article/jafee/19/0/19_57/_html/-char/ja) | ごとおび・金曜で通常日と有意差。USD/JPYで強く、クロス円では弱い | 為替の分足 | 日本語の査読論文。再現はFXCMの1分足で可能 | 要旨 | S09 |
| 32 | 論文 | 日本のごとおびに関する卒業論文（神戸大） | [PDF](https://www.econ.kobe-u.ac.jp/wp-content/uploads/2023/05/R2_shirakisho2.pdf) | ごとおびの仲値前の円安 | 為替 | 卒業論文で査読なし | 要旨 | S09 |
| 33 | 論文 | ビットコインはマクロ指標にほぼ反応しない（CPIのみ例外）、NY連銀 | [SR1052](https://www.newyorkfed.org/medialibrary/media/research/staff_reports/sr1052.pdf) | 日中の窓で、CPI以外は反応なし | 分足、発表時刻 | 当方の発表時刻の表は、実績・予想の値が空（surpriseは測れない）。符号は初動の動きで代用 | 要旨 | S10 |
| 34 | 論文 | 2015〜2025の暗号資産の発表への反応（非見出しのCPI・NFPが効く） | [二次の要約](https://rwatimes.substack.com/p/how-do-cryptocurrencies-price-economic) | 利回り上昇でBTC・ETHが下落 | 分足、発表の値 | 元の論文の著者・掲載は未確認。信頼性は低い | 名のみ | なし |
| 35 | 論文 | ビットコインの時刻・曜日・月の効果（Baur他 2019） | [IDEAS](https://ideas.repec.org/a/eee/finlet/v31y2019icp78-92.html) | 時間帯の偏りはあるが、一貫して続かない | 取引所の分足 | 一貫しないという結論そのものが、逐次の時間帯戦略の見込みを下げる | 要旨 | S07 |
| 36 | 論文 | ビットコインの日中の出来高・変動の型 | [arXiv 2109.12142](https://arxiv.org/abs/2109.12142) | 時間・曜日・分の中の型。株の開場に連動 | 分足 | 変動の型。向きの優位ではない（ポジションの縮尺には使える） | 要旨 | なし |
| 37 | 論文 | 暗号資産の資金調達率を使った現物・先物の基準取引 | [HF 2605.05089](https://huggingface.co/papers/2605.05089.md) | 動的な担保管理 | 資金調達率 | 中立の取引。当方の日勝率の柱ではない | 名のみ | なし |
| 38 | 論文 | 自動デレバレッジ（取引所の清算の仕組み） | [arXiv 2512.01112](https://arxiv.org/abs/2512.01112) | 取引所の仕組みの不可能性 | - | 優位の根拠にならない。除外 | 名のみ | なし |
| 39 | 論文 | 暗号資産先物のリスク配慮の強化学習（FineFT） | [arXiv 2512.23773](https://arxiv.org/abs/2512.23773) | アンサンブル強化学習 | 先物 | 自己申告の成績。再現は未確認。除外 | 名のみ | なし |
| 40 | 論文 | 実現ボラティリティのCNN（HARNet） | [arXiv 2205.07719](https://arxiv.org/abs/2205.07719) | 変動予測 | 日中の変動 | 向きではなく変動の予測。縮尺に使える | 名のみ | なし |
| 41 | 論文 | 暗号資産の感情・検索量: 社会メディアの感情は収益に因果せず、収益が感情に先行 | [Ciganovic 2023](https://iris.uniroma1.it/retrieve/1d32ef71-fae2-444c-a49b-40d528a423d4/Ciganovic_Forecasting_2023.pdf) | 感情は収益の先行指標ではない | Reddit、Twitter | 逆向きの因果。短期の優位としては弱い | 要旨 | なし |
| 42 | 論文 | Google検索量による月次の暗号資産収益の予測（Bocconi 2026） | [PDF](https://iris.unibocconi.it/retrieve/ca0d5636-301d-4177-b28c-1e88a6b6cdb1/Guidolin%20and%20Ionta%20JIFMIM%202026.pdf) | 月次では予測 | Google Trends | 月次で、日の勝率には使えない | 要旨 | なし |
| 43 | コミュニティ | 資金調達率の逆張り（z得点）はBinanceのBTC・ETHで衰え、変動で絞るとBTCで残る | [askrubyai](https://askrubyai.github.io/blog/posts/2026-02-26-funding-regime-filter/index.html) | 2022〜2026で逆張りは減衰、変動の高い局面で回復 | 資金調達率、日足 | 個人のブログで、検定は不明。当方のデータで確かめられる | 要旨 | S01 |
| 44 | コミュニティ | キムチ・プレミアムのゼロ交差で7日+1.7%、30日+6.2%（CoinbaseのPremiumは平ら） | [CryptoSlate](https://cryptoslate.com/does-thes-kimchi-premium-still-front-run-btc/) | プレミアムの水準と先の収益の相関は−0.06 | 韓国取引所とBinanceの価格 | 2025年の短い期間。CryptoQuantの有料データ。方法は不明で、当方では取れない | 要旨 | なし |
| 45 | コミュニティ | 時間帯別のBTC収益（UTC22・23時が高い） | [Quantpedia](https://quantpedia.com/the-seasonality-of-bitcoin/) | Geminiの時間足で22・23時が有意 | 時間足 | 2022〜2023年は苦戦したとある | 要旨 | S07 |
| 46 | コミュニティ | 日本語: 板の不均衡に当たる日本語の検証記事は見つからず（Zenn、noteは一般的な試行のみ） | [Zenn](https://zenn.dev/kobao/articles/9cbe418d78fcba) | 短期反転と流動性の紹介 | - | 実践の記録は少ない。調査の空白として記録 | 要旨 | なし |
| 47 | GitHub | freqtrade: 資金調達率を candle_type="funding_rate" で戦略に渡す。資金調達の絞り込み戦略 | [clawhub](https://clawhub.ai/superior-ai/funding-squeeze) | 価格上昇と資金調達の悪化が同時の絞り上げ | 資金調達率 | 未検証のコード。建玉を使う戦略は見つからず | 要旨 | S01 |
| 48 | GitHub | hummingbot: 取引所間のマーケットメイク（遅れた側に指値、流動性の高い側で即時の反対売買） | [hummingbot.org](https://hummingbot.org/strategies/v1-strategies/cross-exchange-market-making/) | 遅れが優位の源泉 | 2取引所の板 | 公式の設計。先行遅行専用の戦略は無い。当方は実際の板で測る段階 | 本文 | なし |
| 49 | GitHub | awesome-systematic-trading: 696の学術戦略の表（資産別、シャープ順） | [paperswithbacktest](https://github.com/paperswithbacktest/awesome-systematic-trading) | 論文由来の戦略の一覧 | 各種 | 一覧であり、再現コードは各論文に依存。暗号資産の項は[wangzhe3224版](https://wangzhe3224.github.io/awesome-systematic-trading/)にある | 要旨 | なし |
| 50 | データ | Binance公開アーカイブ: 先物の資金調達率、プレミアム指数の1分足、1分足、日次のmetrics（建玉、買い売り口座比、テイカー比）、bookDepth、清算（2023-06〜2024-03で停止） | [binance-public-data](https://github.com/binance/binance-public-data) | 無料。全期間（2020〜現在）の月次・日次のzip | 上記 | 取得に成功（ファイルの形式を確認）。未取得だった期間を作業場所に取得（下の節） | 本文 | S01〜S05、S08 |
| 51 | データ | Tardis.dev: 暗号資産の全取引所の板・約定・清算。無料は各月1日分のみ | [docs.tardis.dev](https://docs.tardis.dev/downloadable-csv-files/overview) | Bybit・OKX・Deribitの清算、板の更新 | 有償（無料は月初日のみ） | 全期間は取れない。月初の1日分は検証用に使える | 要旨 | なし |
| 52 | データ | Bybit公開の板データ（登録なし）、cryptohftdata.com（無料と主張） | [BybitMarketData](https://github.com/sferez/BybitMarketData)、[cryptohftdata](https://www.cryptohftdata.com) | 無料の板・清算 | 板、清算 | 無料の主張は宣伝で未確認。公式の保存先が現在も有効かは未確認 | 名のみ | なし |
| 53 | データ | Deribit DVOL（30日の暗黙の変動）とBTCの実現変動の差（変動リスクプレミアム） | [Deribit API](https://docs.deribit.com/api-reference/market-data/public-get_historical_volatility) | 公開APIで取得可能（本番での確認は未） | 日足のDVOL | 向きではなく変動の水準。縮尺に使える。短期の予測の研究は見つからず | 要旨 | なし |
| 54 | データ | 外部の発表時刻表（FOMC、NFP、CPI、日銀）は既に保有（実績・予想は無し） | 手元の external.sqlite3 | 時刻だけ | - | 既知のため試験は初動の符号のみ | 本文 | S10 |
| 55 | データ | ステーブルコインの発行・焼却がBTCに先行するか | [Cointelegraph](https://cointelegraph.com/news/usdt-mints-bitcoin-price) | 相関はあるが、発行が価格の後のことが多い | オンチェーン | 因果の向きが逆の疑い。日勝率の柱にならない。除外 | 要旨 | なし |
| 56 | データ | 日本語・ロシア語・中国語・韓国語の一般向けの解説（取引所間の価格差、HFTの概説、資金調達率の裁定） | [bybit.com ja](https://www.bybit.com/ja-JP/learn/crypto/why-bitcoin-prices-differ-across-exchanges)、[ロシア連邦中央銀行HFT](https://cbr.ru/Collection/Collection/File/24038/research_HFT.pdf) | 取引所間の価格差は流動性の差から | - | 学術的な検証は無し。ロシア中銀の資料は株式市場のHFT。空白として記録 | 要旨 | なし |

調査した件数は56件です。うち、上位の10件を下で実測しました。

## 取得したデータ（無料・全期間）

- Binance先物（USDT建て、BTC・ETH・XRP・SOL）の月次zip（2021-01〜2026-10）: 資金調達率、プレミアム指数の1分足、先物の1分足（買い手主導の出来高つき）。
- Binance先物の日次metrics（2023-06〜2026-11）: 建玉、買い売りの口座比、上位の取引者の比、テイカーの買い売り比。5分ごと。
- 置き場所は作業場所（`/tmp/claude-0/.../scratchpad/raw`）で、`data/` には置いていません。解析の中間の保存は `/tmp/fx_survey` です。
- 取得できなかったもの: 清算（Binanceの公開は2024-03で停止、以後は有償）、板の秒単位（有償）、韓国取引所の価格（公開の全期間は見つからず）。

## 実測

### 方法

- 実装: `src/fx_trader/strategies/survey_*.py`（データ読み込み、共通の測定、暗号資産の手法、勾配ブースティング、為替の手法、ランナー）。テストは `tests/strategies/test_survey_common.py` と `test_survey_fx.py`。
- 暗号資産: 合図はBinance先物（BTC・ETH・XRP・SOL、USDT建て）の1分足の特徴。入りはGMOの約定価格で、合図の足の終わりから1分遅れ。往復の費用は12bp（手数料5bp×2、価格差2bp）。費用前も併記します。
- 為替: FXCMの円クロスの1分足の買値と売値。買いはaskで入ってbidで出る（価格差が費用）。
- 期間は全期間（暗号資産は2021〜2026年、為替は2012〜2026年）。全期間の使用は、requirements.md 2.6の決定によります。ただし試した数の補正（Bonferroni）は行いました。試した数は、暗号資産と為替の合計の流れ数66（S08は含まない）（下の「補正後p」の分母）です。
- 手法は、事前に方向を1つ決めて試し、逆向きは別の試行として数えました。しきい値は出典の値か、仮置き（z=2〜3）で、結果を見て動かしていません。

### 結果（上位10手法）

費用後は1取引あたりのbpです。日勝率は、取引のあった日のうち日の損益が正だった割合です。

| 番号 | 手法 | 結果（費用後、正解率、日勝率、日シャープ） | 判定 |
| --- | --- | --- | --- |
| S01 | 資金調達率の逆張り（8時間保有） | 取引は銘柄ごとに40〜157件。BTC +9.3bp、XRP +9.3bp、ETH -89bp、SOL -34bp。正解率41〜54%。t値は絶対値で3.2以下で、符号が銘柄で割れた | 不採用。件数が少なく符号が不安定。順張り側（逆向き）はETHで+65bp |
| S02 | 先物のプレミアムの急変の追随（15分） | 約5千〜1.3万件。費用前は+0.6〜+1.8bpで、費用後は-10〜-12bp。正解率50〜51% | 不採用。向きは弱くあるが費用の約1/10 |
| S03 | 建玉の急減と下落の後の反発（60分） | 約3千件。費用前は-4〜-10bp。費用後は-16〜-22bp | 不採用。清算の代用は反発ではなく続落 |
| S04 | 買い手主導の出来高の偏りの追随（5分） | BTC 1068件（正解率52.0%）、ETH 969件（55.8%、上位2%で84%）、XRP 2330件（53.6%）、SOL 481件（55.9%）。費用前は+1.4〜+4.8bp、費用後は-7〜-11bp | 向きは当たるが費用に届かない。メイカー約定やゼロ手数料なら再検討。逆張り側は費用前が負 |
| S05 | 全口座の買い売り比の逆張り（4時間） | ETH +18bp（正解率54.4%、日勝率50.0%、シャープ0.10、t 1.5）、XRP +11bp、SOL +43bp（日シャープ0.18、t 2.2）、BTC -8bp。件数は172〜313 | 暗号資産で唯一、費用後が複数銘柄で正。補正後は有意でない。追試の候補 |
| S06 | BTC残差の極端な動きの逆張り（15分） | 約3.6千〜7.6千件。費用前は-0.8〜-3.0bp。逆向き（順張り）は+0.8〜+3.0bpだが費用後は-9〜-11bp | 不採用 |
| S07 | 時間帯の偏り（逐次t>2、60分） | 336〜1918件。正解率44〜51%、費用後は-10〜-21bp | 不採用。Baur他(2019)の「一貫しない」と合う |
| S08 | 勾配ブースティングの逐次（Binanceの特徴＋時間帯） | 実装済み（`survey_gbdt.py`）。BTC・ETHで四半期ごとの逐次学習を実行したが、共有の計算機の負荷が高く（負荷平均約25、CPU 5分で未完了）、結果が出る前に停止した | 未測定。次の候補（上の#1、#12の型）。CPUの空きがある時に `--only S08 --syms BTC` で再実行する |
| S09 | 東京の仲値の後のUSD/JPYの売り（00:56〜01:55 UTC） | 3724件、費用後+0.71bp、正解率54.1%、日勝率53.1%、日シャープ+0.057、t 3.46、補正後p 0.036。EUR/JPY +0.13、GBP/JPY -0.04、AUD/JPY -0.46 | 唯一、補正後も有意（p<0.05）。ただし日シャープ0.06で小さい。USD/JPYに限る |
| S09b | 仲値前のUSD/JPY買い（ごとおび日のみ、前日23:30〜00:55 UTC） | ごとおび577件 +0.49bp（正解率54.1%）、それ以外2396件 +0.16bp。補正後は有意でない。クロス円は負 | 不採用。JAFEEの「USD/JPYで強くクロス円で弱い」と向きは一致、費用後は届かない |
| S10 | 指標発表後の5分の動きの続き・戻り（30分保有、USD/JPY） | NFPの戻り +3.9bp（n=170、日シャープ0.17、t 2.2）、日銀の戻り +1.8bp（n=141）、CPIの続き +1.9bp。FOMCは±1bp以内 | 不採用。件数が少なく、補正後は有意でない |

### 統合への影響

`integrate` を、手元のPythonが3.13でCLI全体を読めないため、同じ関数（`fx_trader.integration.command`）を直接呼んで実行しました（既存の20本＋為替の流れ=`streams_cr_fx.csv`を基準）。

| 構成 | 統合の日勝率（95%区間） | 日シャープ | 稼働日 |
| --- | --- | --- | --- |
| 基準（既存の流れ21本） | 60.0%（57〜63%） | +0.04 | 1362 |
| 基準＋調査の流れの全部（約66本） | 53.4%（51〜56%） | -0.01 | 1929 |
| 基準＋有望な7本のみ（S09後USD/JPY、S09bごとおび、S05 ETH・XRP・SOL、S10 NFP・日銀の戻り） | 57.3%（55〜60%） | +0.04 | 1811 |
| 調査の流れのみ（66本） | 49.0%（47〜51%） | -0.05 | 1675 |

- 結論: 調査で見つけた手法は、日勝率を上げませんでした。損失の流れを混ぜると統合が下がり、有望な7本だけでも基準を下回りました（有望な7本は事後に選んだもので、補正後は有意でない）。
- 理由: 有望な流れは、稼働日が少なく（S05は150〜280日）、日シャープが0.1〜0.2で、基準の暗号資産の急落後の反発と日が重なって補完にならなかった、と見ています（日の重なりの測定は未実施）。

### 学んだこと

1. 暗号資産の1分の特徴（先物のプレミアム、買い手主導の偏り、建玉）は、向きは50〜56%で当たるものの、費用12bpに対して費用前の期待値は1〜5bpです。優位は、費用の小さい約定（メイカー、ゼロ手数料）か、秒単位の先行遅行にしかないと分かりました。
2. 日の勝率80%に効く柱は、この調査では見つかりませんでした。為替の仲値の後（S09）が、補正後も残る唯一の優位ですが、日シャープ0.06です。
3. 清算とキムチプレミアムは、全期間を公開で取れず（清算は2024-03で停止、キムチは有償）、試せませんでした。

### 未実施と次の候補

- S05の4時間の逆張りを、口座比の上位の取引者の比（`top_ls`）とテイカー比（`taker_ls`）にも広げる（試した数が増えるので、事前に方向と上限を決める）。
- S04を、メイカーの約定価格（GMOの気配の中間）で測る。GMOの板の記録（`book_recorder`）が貯まってから。
- Deribitの変動指数（DVOL）を縮尺に使う（調査表 #53）。
