# 業者とデータの調査

## 要約

- 目的: 業者、価格データ、税の区分の調査結果を記録します。
- 状態: 最新
- 最終確認日: 2026-11-28
- 親ページ: [設計書の目次](../README.md)
- 関連機能・ADR: [ADR-0002](../decisions/0002-brokers.md)、[データ収集](../features/data-collection.md)

条件は変わるため、口座開設や実装の前に出典を再確認します。「未確認」は、公式の資料で確認できなかった項目です。

## FXの業者

| 業者 | 自動化の方法 | 無料の練習環境 | 主な条件 |
| --- | --- | --- | --- |
| [GMOコイン](https://coin.z.com/jp/corp/product/info/fx/api/) | 独自API | APIのデモは未確認 | 通常100通貨から。キー作成の30日後から約定金額の0.002% |
| [OANDA証券](https://www.oanda.jp/platform/api) | MT5、REST | デモは原則30日 | 1,000通貨から。RESTは残高などの条件あり |
| [外為ファイネスト](https://www.gaitamefinest.com/demo-account-MT5-individual) | MT5 | デモは90日、再申込可 | 費用と最小数量は未確認 |
| [サクソバンク証券](https://www.home.saxo/ja-jp/platforms/api) | OpenAPI | デモは90日 | APIの個別条件は未確認 |
| [Interactive Brokers証券](https://www.interactivebrokers.co.jp/en/trading/tws.php) | API | 口座開設後の模擬取引 | 日本居住者のFXの条件は未確認 |
| [IG証券](https://www.ig.com/jp/help-and-support/articles/838654-api%E3%82%A2%E3%82%AF%E3%82%BB%E3%82%B9%E3%81%AF%E6%8F%90%E4%BE%9B%E3%81%97%E3%81%A6%E3%81%84%E3%81%BE%E3%81%99%E3%81%8B) | 日本向けのAPIは確認できず | 対象外 | 候補から外します |

### GMOコインのFX API

- 価格の取得（Public API）は認証が不要です。[API仕様](https://api.coin.z.com/fxdocs/)
- 過去の分足は、2023年10月28日以降を取得できます。
- 逆指値注文を業者側に置けます。
- 注文などのPrivate APIは、取得が毎秒6回、送信が毎秒1回までです。
- 定期メンテナンスは毎週土曜9時から11時です。

### 実データで確かめた内容

2026-11-27に、公開APIを実際に呼び出して確かめました。

- 設定の全銘柄で、現在の価格と前の営業日の足を取得できました。
- bitFlyerの約定の時刻はUTCです。
- GMOコインFXのWebSocketの通知には、`channel` の項目がありません。公式の例とは違います。
- GMOコインの現物BTCは、2026-11-26の1分足が1440分中1137件でした。足のない分は、取引のない時間だったと考えられます（未確認）。

## 暗号資産の業者

| 業者 | 最小数量・倍率 | 過去データ | 練習環境 |
| --- | --- | --- | --- |
| [bitFlyer](https://bitflyer.com/ja-jp/s/commission) | BTCは0.001から。CFDは最大2倍 | APIの約定履歴は直近31日 | 未確認 |
| [GMOコイン](https://api.coin.z.com/docs/) | 未調査 | 分足は2021年4月15日以降 | 未調査 |
| [bitbank](https://github.com/bitbankinc/bitbank-api-docs/blob/master/public-api.md) | 未調査 | 足のAPIあり。開始日はペアごと | 未調査 |

bitFlyerの定期メンテナンスは毎日4時から4時10分です。[FAQ](https://bitflyer.com/ja-jp/faq/9-25)

## 暗号資産の注文APIと費用

2026-11-27にCodexで追加調査しました。主担当は一次ページを直接確認していません。

| 項目 | GMOコイン | bitFlyer |
| --- | --- | --- |
| 現物の最小数量（BTC、ETH） | 0.00001、0.001 | 0.001、0.01 |
| 現物の手数料 | 指値（Maker）-0.01%、成行など（Taker）0.05% | 0.15%（30日の取引高10万円未満） |
| 逆指値 | 現物と証拠金取引で対応 | 特殊注文で対応。使える市場は未確認 |
| 証拠金取引の最小数量 | BTC 0.001、ETH 0.01 | BTCのCFDだけで0.001 |
| 証拠金取引の費用 | 取引手数料は0。6時をまたぐ建玉に1日0.04% | 1日3回計算する調整金（受け取りもある）。取引手数料は未確認 |

- GMOコインの出典は[API仕様](https://api.coin.z.com/docs/)、[公開APIの銘柄一覧](https://api.coin.z.com/public/v1/symbols)、[手数料](https://coin.z.com/jp/corp/guide/fees/)です。
- bitFlyerの出典は[手数料](https://bitflyer.com/ja-jp/s/commission)、[API仕様](https://lightning.bitflyer.com/docs?lang=ja)、[Crypto CFD](https://lightning.bitflyer.com/docs/crypto-cfd?lang=ja)です。
- GMOコインのロスカットには、建玉ごとに0.5%の手数料があります。
- GMOコインの現物の銘柄名は `BTC`、`ETH` です。`BTC_JPY`、`ETH_JPY` は証拠金取引です。
- [SBI VCトレード](https://www.sbivc.co.jp/auction)の注文APIは今後公開予定とされ、今は自動売買に使えません。
- [bitbank](https://github.com/bitbankinc/bitbank-api-docs/blob/master/rest-api.md)には注文APIと逆指値があります。最小数量の現在値は未確認です。
- 売値と買値の差（スプレッド）は比べていません。記録を始めてから比べます。

## 公開されている過去データ

| 提供元 | 内容 | 注意 |
| --- | --- | --- |
| [HistData.com](https://www.histdata.com/f-a-q/) | FXの分足とティック。買値（Bid）のみ | 再配布の条件は未確認。手動で入手します |
| [Dukascopy](https://www.dukascopy.com/swiss/english/marketwatch/historical/) | FXなどのティックと足 | 利用条件は未確認 |
| GMOコイン | FXと暗号資産の足 | 再配布の許諾は未確認 |
| bitbank | 暗号資産の足 | 再配布の許諾は未確認 |
| [Binance](https://github.com/binance/binance-public-data/blob/master/TERMS_AND_CONDITIONS.md) | 暗号資産の履歴 | 非商用の条件付き。使いません（提案） |

## 長期の過去データ

2026-11-27にCodexで調べました。主担当は一次ページを直接確認していません。年数と条件は取得の前に再確認します。

| 提供元 | 最古と細かさ | 取り方と条件 |
| --- | --- | --- |
| [HistData.com](https://www.histdata.com/f-a-q/) | FXのティック（買値と売値）。EUR/USDとUSD/JPYは2000年から | 無料は画面から手動。[FTP](https://www.histdata.com/download-by-ftp/)は有料（27ドル） |
| [Dukascopy](https://www.dukascopy.com/swiss/english/legal-pages/terms-of-use/) | FXのティック（買値と売値）。5銘柄とも2003年から | 書面の同意がない自動取得は規約で禁止。自動では取得しません |
| [FXCM](https://github.com/fxcm/MarketData) | FXの1分足（買値と売値）。2012年から | 公式の取得手順がある。個人利用向けで、利用許諾に従う |
| [Kraken](https://support.kraken.com/articles/360047543791-downloadable-historical-market-data-time-and-sales-?mode=consumerapp) | 暗号資産の全約定 | まとめて取得できる。円の銘柄の収録と開始日は未確認 |
| [bitbank](https://github.com/bitbankinc/bitbank-api-docs/blob/master/public-api.md) | 暗号資産の約定と足 | 公開APIで日付を指定する。最古の日は未確認 |

- 2026-11-27に実物を取得して確かめました。FXCMの1分足は2012、2018、2020、2023、2026年で取得できました。ティックは2015、2019、2021、2023、2025年のどれも取得できませんでした。
- FXCMの[利用許諾のページ](https://www.fxcm.com/uk/forms/eula/)には条文が表示されず、中身は未確認です。自動取得を禁じる記載は見つかっていません。
- Dukascopyの規約は、サイトの自動取得を禁じ、非商用の例外を書いていません。データの配信サーバーに及ぶかは未確認です。
- 暗号資産は取引の歴史が短いため、20年分はありません。
- 暗号資産の約定の履歴には、その時点の買値と売値は含まれません。
- HistDataのGBP/JPYの開始時期は未確認です。EUR/JPYは2002-03、AUD/JPYは2002-08からとされます（非公式の目録）。

## 税の区分

| 取引 | 区分 | 出典 |
| --- | --- | --- |
| 国内の店頭FX | 先物取引に係る雑所得等。申告分離課税。所得税15%、住民税5%、復興の特別所得税 | [国税庁 No.1521](https://www.nta.go.jp/taxes/shiraberu/taxanswer/shotoku/1521.htm) |
| 暗号資産の現物 | 原則として雑所得。総合課税 | [国税庁FAQ](https://www.nta.go.jp/publication/pamph/pdf/virtual_currency_faq_03.pdf) |
| 暗号資産の証拠金取引 | 総合課税 | [国税庁FAQ](https://www.nta.go.jp/publication/pamph/pdf/virtual_currency_faq.pdf) |

- 暗号資産を20%の分離課税にする方針は、税制改正大綱にあります。開始時期は法律の施行日で決まります。[財務省](https://www.mof.go.jp/tax_policy/tax_reform/outline/fy2026/08taikou_01.html)
- FXの損失と暗号資産の利益は、区分が違うため相殺できない前提で集計します。
- 個別の申告の要否は、税務署か税理士に確認します。

## FXと暗号資産以外の取引商品

2026-11-28に、Codexへ依頼してWeb調査をしました。公式ページでの再確認はまだです。業者の条件、証拠金、手数料は変わります。

| 候補 | 自動の注文 | 小口の目安 | 往復の手数料の目安 | 未確認と注意 |
| --- | --- | --- | --- | --- |
| 日経225マイクロ先物（楽天証券） | MarketSpeed II RSS。Excelと常駐ソフトが必要 | 1枚。証拠金は約4.4万円 | 22円 | 分足の過去分は数日分。板は未確認 |
| 日経225マイクロ先物（三菱UFJ eスマート証券） | kabuステーションAPI。利用の条件あり | 1枚。証拠金は約5.5万円の例 | 22円 | 無料の条件、過去の分足は未確認 |
| 日経225マイクロ先物（IB証券） | TWS API。常駐ソフトが必要 | 証拠金は未確認 | 約30.6円 | 板は有料の購読 |
| 米国株とETF（moomoo証券） | Moomoo API。常駐ソフトが必要 | 1株から | 未確認（為替の費用も必要） | 過去の足の無料の期間は未確認 |

- 日経225マイクロの取引額は指数の10倍です。指数が7万円なら1枚で約70万円で、手数料の割合は約0.003%です。呼値の5円の差は約0.007%です（計算値）。
- 同じ条件で1枚は、予算100,000円の約7倍です。固定の倍率の段階に合わず、1回の損失2%以内にするには、損切りの幅を約0.28%以内にする必要があります。
- 指数先物の値動きと費用の比較は、データを取得していないため未測定です。
- IG証券の指数CFDは、日本向けのAPIがないと案内されています。
- 最初は記録と仮想取引だけにします。口座の開設と利用条件への同意は利用者が行います。
- 2026-11-29に、利用者がYahoo Financeの公開チャートAPIで日本株、米国株、ETFの1分足を記録することを了承しました。1分足は直近の数日分、5分足は約60日、日足は数年分です。設計は[株式とETF](../features/equities.md)です。

調査で挙がった公式ページは次のとおりです。

- [日経225マイクロ先物の制度（JPX）](https://www.jpx.co.jp/derivatives/products/domestic/225micro-futures/01.html)
- [kabuステーションAPI](https://kabu.com/item/kabustation_api/default.html)
- [IB証券のAPI](https://www.interactivebrokers.co.jp/jp/index.php?f=50761)
- [moomoo APIの利用条件](https://www.moomoo.com/jp/support/topic7_474)

## 既存の自動売買ソフトのやり方

2026-11-28に、Codexへ依頼してWeb調査をしました。公式ページでの再確認はまだです。

| ソフト | 予想と判断のやり方 | 参考にする点 |
| --- | --- | --- |
| [freqtradeのFreqAI](https://www.freqtrade.io/en/latest/freqai/) | 利用者が特徴と予想の対象を決め、銘柄ごとの模型を定期的に学習し直します。例は30日の学習と週1回の更新です | 定期的な学習し直し、先読みの検査 |
| [Hummingbot](https://hummingbot.org/docs/) | 値付けと注文の実行が中心です。持ち高の偏りで注文の量を調整します | 指値の値付けと持ち高の調整 |
| [Jesse](https://docs.jesse.trade/docs/research/ml/) | 検証で正解を作り、模型で合図を選別します | 合図を採るかの二段目の判定 |
| [LEAN](https://www.quantconnect.com/docs/v2/writing-algorithms/reality-modeling/key-concepts) | 予想、配分、リスク、注文を差し替えられる部品にします。約定や費用のモデルを設定します | 部品の分け方 |
| [Qlib](https://qlib.readthedocs.io/en/latest/component/online.html) | 期間ごとに模型を作り直し、最新の模型を使います | 模型の入れ替えの管理 |
| [MetaTrader 5](https://www.metatrader5.com/en/terminal/help/algotrading/strategy_optimization) | 規則は利用者が作り、数値の最適化と後の期間の確認をします | 最適化し過ぎへの注意 |

- 調査の範囲では、どの仕組みも、利益の出る予想を最初から持っていません。予想と売買の規則は利用者が作ります。
- 短いFXの指標の規則は、費用を入れると利益の大半が消えるという[報告](https://www.sciencedirect.com/science/article/pii/S1544612316300587)があります。
- 板の注文の偏りと短い時間の値動きに関係があるという[研究](https://arxiv.org/abs/1011.6402)があります。費用を引いた利益を示すものではありません。
- 多くの設定を同じ期間で試すと、偶然良い設定を選びやすくなります。確率を評価する[方法](https://www.davidhbailey.com/dhbpapers/backtest-prob.pdf)があります。
