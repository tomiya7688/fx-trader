# 取引できる場とAPI（日本の居住者・個人の前提）

## 要約

- 目的: [関係のカタログ](relationship-catalog.md)の各関係を、日本の居住者・個人が、どの場で、どのAPIから取引できるかを表にします。公式文書で確認できた事実と、確認できなかった点を分けて書きます。
- 結論: 暗号資産は国内取引所（GMOコイン、bitFlyer、bitbank、Coincheck、Zaif）に公開APIがあり、レバレッジ取引ができるのは GMOコイン、bitFlyer（FX_BTC_JPY）、bitbank（信用）、楽天ウォレット（証拠金）です。24時間の商品・株・指数の無期限先物は、国内には無く、Hyperliquid（xyz市場）と Binance の TradFi 無期限契約にあります。ただし後者2つは日本の居住者の利用が規制上どうなるか、利用者本人が確認する必要があります。株・指数は kabuステーションAPI（三菱UFJ eスマート証券）と立花証券 e支店API が国内の現物・信用・先物の入口です。FXで公開された個人向け取引APIを確認できたのは OANDA Japan（REST v20、条件あり）だけです。指数CFDは、OANDA Japan（MT5）、楽天証券（MT4のEA）、サクソバンク証券（OpenAPI）などで発注できます。元手10万円で上限の内に建てられると確かめたのは、OANDAと楽天MT4の日経225のCFD（約6万円）と、現物のETFです。楽天証券のRSSは日経225マイクロ先物を発注できますが、1枚が約60万円で上限を超えます（[比較](../reports/r61-index-broker-comparison.md)）。
- 状態: 有効（2026-12-01 調査、指数の行は2026-12-11に更新。条件・手数料は変わるので、使う前に各社の公式文書で再確認する）。
- 最終確認日: 2026-12-11
- 親ページ: [設計書の目次](../README.md)
- 関連: [関係のカタログ](relationship-catalog.md)、[関係の測定結果](relationship-results.md)、[提案書](proposals.md)

## 確認の度合い（表の「確」の列）

| 記号 | 意味 |
| --- | --- |
| A | この調査で、公式文書（API仕様・公式ページ）を直接読んだ、または公開APIへ実際に接続して応答を確かめた |
| B | 検索結果（比較記事・報道・第三者の説明）で確認した。公式文書は読めていない |
| C | 確認できなかった。公式サイトで確認が必要 |

個人情報（口座・氏名・鍵）は、この文書にも調査にも使っていません。この作業環境（海外のクラウド）から接続を試した結果は、居住地の規制の有無とは別です（例: `api.binance.com` は451、Bybitは403で拒否されましたが、これは作業環境の地域の問題で、日本の居住者の利用可否を示しません）。

## 1. 国内の暗号資産取引所

| 取引所 | 公開API | 取引（私的）API | 取扱い・レバレッジ | 手数料（公開情報） | 最小数量・制約 | 確 |
| --- | --- | --- | --- | --- | --- | --- |
| GMOコイン | あり。REST `https://api.coin.z.com/public`（status、ticker、orderbooks、trades、klines、symbols）、WebSocket `wss://api.coin.z.com/ws/public/v1`（ticker、orderbooks、trades）。接続して ticker の応答を確認 | あり。注文・変更・取消・一括取消、約定、建玉、決済注文、ロスカット率の変更。WebSocketの私的チャネル（約定・注文・建玉）。IP制限、権限つきAPIキー | 取引所（現物）とレバレッジの2系統。レバレッジの最大倍率は2倍（比較サイト。公式のAPI文書では倍率の記載を見つけられなかった）。取扱銘柄は26前後（比較サイト、時期でぶれる） | APIの例示では BTC は taker 0.05%・maker -0.01%（板に置くと戻る）、`BTC_JPY`（レバレッジ）は 0/0。比較サイトでは BTC・ETH・XRP・DAI が maker -0.01%/taker 0.05%、その他 -0.03%/0.09% | 例示: BTC 現物の最小 0.0001、`BTC_JPY` の最小 0.01、最大5。レートは GET・POST それぞれ20回/秒（週の取引高10億円未満）。WebSocketの購読は1秒に1回まで。post-only（SOK）は一部銘柄 | A（レバレッジ倍率・全銘柄の手数料はB） |
| bitFlyer | あり。`https://api.bitflyer.com/v1/`（ticker に接続して応答を確認）。別にRealtime API（WebSocket） | あり。LIMIT・MARKET、IFD・OCO・IFDOCO、STOP・STOP_LIMIT・TRAIL、時間条件 GTC・IOC・FOK。HMAC署名、キーごとの権限 | 現物: BTC_JPY・XRP_JPY・ETH_JPY・XLM_JPY・MONA_JPY・ETH_BTC・BCH_BTC。レバレッジ: FX_BTC_JPY（Lightning FXは2024-03-28終了、後継）。先物は文書に無い | 取引手数料は Get Trading Commission で取得（例 0.1%）。FXは SFD（現物との乖離の調整費）と建玉の手数料 | 同一IP 500回/5分、私的 500回/5分、注文系 300回/5分（超過で一時遮断）。最小数量は文書に無い | A（手数料の数値はC） |
| bitbank | あり。`https://api.bitbank.cc/v1`、`GET /spot/pairs` で銘柄・手数料・最小数量（unit_amount）、WebSocket（PubNub） | あり。limit・market・stop・stop_limit・take_profit・stop_loss・losscut。成行は サーキットブレーカーで制限されることがある | 現物（JPY建て多数）と信用取引（買い・売り）。信用の口座状態 API あり | `GET /spot/pairs` の maker・taker、信用の建玉手数料・日々の金利 | 照会 約10回/秒、更新 約6回/秒、超過は429。上限の引き上げは問い合わせ | A（具体的な数値はC） |
| Coincheck | あり。`https://coincheck.com/api/*`、WebSocket `wss://ws-api.coincheck.com`（trades 約0.1秒、orderbook差分） | あり。指値・成行（成行買いは円指定）、post_only、WebSocket私的 | 現物のみ（レバレッジ取引はAPIに無い）。JPY建て26銘柄（btc、eth、xrp、sol、doge、dai、wbtc、shib、pepe など） | `GET /api/accounts` で料率。取引所は一部銘柄が板取引（メイカー・テイカー）、販売所は広いスプレッド（一般に） | 新規注文 4回/秒、注文詳細 1回/秒。最小数量は文書に無い | A |
| Zaif | あり。`https://api.zaif.jp/api/1`、WebSocket あり | あり。`https://api.zaif.jp/tapi`（現物、信用） | 現物・信用（第三者のライブラリと文書の目次から） | 未確認 | 未確認 | B |
| SBI VCトレード | APIの記述を検索で見つけられなかった | 同左 | 現物・レバレッジ。DMM Bitcoinの口座・預かり資産は2025-03-08に移管（移管に遅延が出た顧客あり） | 未確認 | 未確認 | C |
| 楽天ウォレット | 公開APIの文書を見つけられなかった | 証拠金取引アプリの説明に『APIによる自動売買』の記載（仕様は未確認） | 現物、証拠金（最大2倍、建玉管理料 0.04%/日の記載）。2026-10に現物と証拠金を1つのアプリに統合（旧2アプリは2027年初めに終了予定） | 未確認 | 未確認 | B（API仕様はC） |
| OKJ | 公開・私的APIはあり（旧OKCoinJapanの V3 から V5 へ移行した。照会専用キーの発行が第三者税務ツールの手順に載る） | 取引APIの仕様は未確認 | 現物。レバレッジは未確認 | 未確認 | 未確認 | B |
| Binance Japan | 国内版の専用APIの文書は見つからず。海外版と同じ形式か未確認 | 取引履歴のAPI連携が税務ツールに載る（取引の発注可否は未確認） | 現物（約60銘柄、報道）。レバレッジは無い | 取引手数料 0.01〜0.1%（BNB割引あり、VIP段階あり） | 未確認 | B |
| DMM Bitcoin | 終了。2024-05の不正流出ののち、口座・預かり資産をSBI VCトレードへ移管して事業を廃止（2025-03-08予定、一部遅延）。レバレッジの建玉は移管せず、事前の決済が求められた | なし | なし | なし | なし | B |

## 2. 海外の暗号資産・無期限先物（日本の居住者の利用可否は規制の事実のみ）

| 場 | API・商品 | 手数料・制約 | 日本の居住者について（事実のみ） | 確 |
| --- | --- | --- | --- | --- |
| Binance（グローバル） | REST・WebSocket。市場データ専用の `data-api.binance.vision` は200。`api.binance.com` はこの環境から451。先物に TradFi 無期限契約（金 XAUUSDT・銀 XAGUSDT を2026-01、TSLAUSDT を同年1月28日、以後株・ETF・商品が拡大。2026-06には USDS 証拠金の契約も） | 現物・先物とも段階手数料。TradFi契約は24時間・USDT建て | 国内の居住者の利用可否は、利用規約と各社の対応で変わる。金融庁の無登録業者の警告対象に含まれるかは、公式ページ（暗号資産）の最新の一覧で確認が必要。私は一覧を読めていない | B |
| Hyperliquid | REST `https://api.hyperliquid.xyz/info`（POSTで `meta`・`candleSnapshot` を実際に呼んで応答を確認。直近5000本まで）。HIP-3 の xyz 市場に株（NVDA、TSLA、TSM、SOFTBANK、KIOXIA…）、指数（SP500、XYZ100、JP225、KR200）、商品（GOLD、SILVER、CL、BRENTOIL、COPPER、NATGAS）、為替（JPY、EUR、GBP、KRW、DXY）、ETF（EWJ、XLE…）、VIX。確認時点で約150銘柄 | 無期限先物 taker 0.045%/maker 0.015%（最低段階）、現物 0.07%/0.04%。HIP-3 は配備者の手数料配分があり実質はより高い場合がある。最大レバレッジは銘柄ごと（GOLD 25、JP225 20、JPY 50）。基礎の市場が閉じている間は、オラクルと資金調達率で価格が決まる（報道） | 日本の居住者の利用可否は、確認できなかった（公式の地域制限の一覧は読めていない）。無登録業者の扱いは別に確認が必要 | A（API・銘柄・手数料）、居住者はC |
| Bybit・OKX・MEXC・Bitget | OKXの公開 `/api/v5/public/time` は200。Bybitはこの環境から403 | 各社の段階手数料 | 金融庁は Bybit Fintech、MEXC Global、Bitget Limited などを、無登録で日本居住者に暗号資産交換業を行ったとして警告している（金融庁の無登録業者の一覧、報道）。OKXの居住者の扱いは文書から読めなかった | B |
| dYdX | 無期限先物。API仕様・日本の居住者の扱いは、この調査で確認できなかった | 未確認 | 未確認 | C |
| Polymarket・Kalshi | 予測市場のAPI | 未確認 | Polymarket: 日本は制限地域とする報道が多い（ウェブ）。APIだけ許可とする追跡サイトが1つあるが、他に裏づけなし。日本の暗号資産取引所 bitbank が、Polymarket向けの送金で口座が制限されうると利用者へ注意を出した（報道）。Kalshi: 日本の扱いの確かな情報なし。国内の法的位置づけは議論中（報道、2026-10） | B |

## 3. FX（店頭）

| 会社 | 個人向けの取引API | 確 |
| --- | --- | --- |
| OANDA Japan | あり。REST v20（`developer.oanda.com`）。口座（fxTrade 本番またはPractice）が要る。パーソナルトークンを発行。初期費用・月額は無料。利用条件に『Goldステータス・プロコース・NYサーバー口座残高25万円以上』（日本語の案内。個別の条件は変わりうる）。注文は成行・指値・逆指値・MIT・利確・損切り・トレイリング。MT5の標準API（Python）は口座開設だけで使え、東京サーバー。技術サポートは英語メールのみ | B（日本語の案内と公式の開発者ページの存在） |
| GMOクリック証券（FXネオ）、外貨ex byGMO、外為どっとコム、DMM FX、SBI FXトレード | 検索では、取引APIの有無を確認できなかった。比較記事の一覧表だけが見つかった。MT4・MT5などの自動売買の経路がある会社は多いが、この調査では確認していない | C |
| 為替の無期限先物（Hyperliquid の xyz:JPY・EUR・GBP・KRW・DXY） | 上の Hyperliquid の行。円の無期限先物があり、国内のFXの時間外（週末）にも価格が付く | A（商品）、居住者はC |

## 4. 株・ETF・指数・先物

| 場 | API | 範囲・条件 | 確 |
| --- | --- | --- | --- |
| kabuステーションAPI（三菱UFJ eスマート証券） | あり。ローカルで動く kabuステーション に接続するREST/WebSocket。先物・オプションにも対応（2020年に開放） | 利用条件はプラン（Professional 以上、一定の条件で無料との説明）。先物の登録で価格が取れなかったという利用者の報告（公式の回答ではない）。登録銘柄数の上限・レート制限は、公式の参照ページの本文を取得できず未確認 | B |
| 立花証券 e支店 API | あり。国内株式の現物・信用が対象。利用料は無料（ブログ）。先物・オプション・米国株は対象外。仕様に癖がある（ブログ） | e支店の口座が前提 | B |
| SBI証券 | 先物・オプションのAPIは全サービスが一時停止中（公式の告知、2026-12-11確認）。株式はHyperSBI2のローカルHTTPサーバー機能で、公式のAPIとは位置づけない。米国株のAPIは無い（比較記事） | 指数の先物は、再開まで使えない | A（停止の告知） |
| 楽天証券 | 公開のWeb APIは確認できないが、マーケットスピードII RSS（Excel）で現物・信用・指数先物を、MT4のEAでCFDを発注できる | 端末の起動とログインが要る | A |
| マネックス・松井 | 個人向けの公開APIは見つけられなかった（比較記事） | | C |
| moomoo証券 OpenAPI | 2026-03に提供開始。ローカルのゲートウェイ OpenD と、Python・Java・C#・C++・JavaScriptのSDK。米国株のリアルタイムと取引、デモ取引あり。公式サポートの記載は香港・米国・中国A株で、日本株・先物がAPIの対象か未確認 | 口座とAPI規約への同意が要る | B |
| Interactive Brokers（IBSJ） | 日本の居住者は Interactive Brokers Securities Japan の口座に限られる（一般口座のみ）。TWS API を日本の居住者が個人で使えるかは、文書では確認できなかった | | B（口座）、API は C |
| Alpaca | 米国株・ETF・オプションのAPI。無料の市場データは IEX のみ（15分遅れの履歴）。日本の居住者の口座開設可否は確認できなかった | | B（機能）、居住者は C |

## 5. CFD・商品先物

| 場 | 確認できたこと | 確 |
| --- | --- | --- |
| OANDA Japan（指数CFD） | 東京サーバーのMT5の標準API（Python、EA）で発注できる。REST v20はFXだけ。日経225（JP225）は最小1、取引額約6万円、必要証拠金約6千円、最大10倍。口座と端末が要る。スプレッド・金利調整・配当調整の今の値は未確認 | A（費用はC） |
| サクソバンク証券（指数CFD） | OpenAPIは私的利用が無料で、指数CFDを発注できる。最小の数量・必要証拠金と、本番利用の追加の条件は未確認 | A（最小の数量はC） |
| 楽天証券（楽天MT4のCFD） | MT4のEAで発注できる。日本225は最小1（指数の1倍、約6万円）。Pythonからは橋渡しが要る。2026-12-11の金利調整は1単位で買い8円、売り4円の支払い | A（何日分かはC） |
| FOREX.com（指数CFD） | MT5のEAで発注できる。日本225は10単位から（約60万円）で、今の1銘柄の上限を超える | A |
| 日経225マイクロ先物（楽天RSSなど） | RSSの先物の注文はマイクロに対応。1枚は指数の10倍（約60万円）で、今の上限を超える。比較は[R61](../reports/r61-index-broker-comparison.md) | A |
| IG証券 | 日本の口座はAPIを提供していない | A |
| GMOクリック証券・DMM CFD | 公式の取引APIを確認できなかった。 | C |
| 商品先物（東京商品取引所、CME） | 国内の商品先物はkabuステーション等の先物経路で扱えるものがあるが、APIの対応商品は未確認。CMEの金・原油はIBKR等の経由で扱うが、API可否は未確認 | C |
| 24時間の商品・株・指数の無期限先物 | Hyperliquid（xyz市場）、Binance（TradFi契約）。国内の暗号資産取引所には、金・原油・株の24時間の無期限先物は見つからなかった | A/B |

## 6. 対応表（この関係を、この場のこのAPIで取引できるか）

| 関係（[カタログ](relationship-catalog.md)の番号） | 先行・基準側のデータの取り先 | 取引する側 | 取引できる場とAPI | 注意 |
| --- | --- | --- | --- | --- |
| 米国の大型・指数 → 日本のETF・個別株（型D） | Yahoo日足、moomoo OpenAPI（米国のリアルタイム）、Alpaca | 日本のETF・株の寄付〜引け | kabuステーションAPI、立花証券 e支店API | 空売りは信用取引の売り（貸株料）。ETFの取引コストは約4〜8bpで見積り |
| 米国指標・金利・原油・金 → 為替・資源国通貨（型D） | Yahoo、FRED | USD/JPY、CAD/JPY、AUD/JPY | OANDA Japan REST v20（条件あり）。他社はAPI未確認 | 手動発注なら全社可能。自動はOANDA Japanが唯一確認できた |
| 暗号資産の円建てと外貨建ての乖離（型A） | Binance公開API、GMO/bitFlyer/bitbank/Coincheckの公開API | 円建て側 | GMOコイン（レバレッジ）、bitFlyer（FX_BTC_JPY）、bitbank | 外貨建て側を同時に取引できる場（Binance・Hyperliquid）は居住者の利用可否の確認が先 |
| ステーブル・ラップドのペグ乖離（型A） | Binance公開API | JPYC、DAI、WBTC など | Coincheck（dai、wbtc の円建て）、GMOコイン（DAI） | 乖離は数bpで、現物の手数料（5〜10bp）と同じ大きさ |
| 週末・時間外の金・原油・株・指数（型B・C） | Hyperliquid、Binance の24時間の商品・株の無期限先物 | 月曜の寄付での国内CFD・先物、または24時間側そのもの | 24時間側: Hyperliquid・Binance（居住者の利用可否を要確認）。月曜の寄付側: kabuステーションAPI（先物）、OANDA（金・指数CFDは未確認）、GMOクリック等（API未確認） | 国内の窓（金曜終値→月曜寄り）は、閉場中は建てられず、取れる価格が無い |
| 資金調達率の精算・仲値・フィキシング（型F） | 取引所のAPI、FXの1分足 | USD/JPY、BTC | OANDA Japan（USD/JPY）、GMOコイン（BTC） | 時刻の精度（秒）が要る |
| 予測市場の確率 → 資産（型D） | Polymarket・Kalshi のAPI | 資産側 | 予測市場は日本の居住者に制限（Polymarket）。データの閲覧のみ | 取引の入口にはならない |

## 7. 確認できなかった点

- GMOコインの全銘柄の手数料表とレバレッジ倍率の公式な記載、bitFlyer・bitbank・Coincheck の最小注文数量の数値。
- SBI VCトレード、楽天ウォレット、Zaif、OKJ、Binance Japan の取引APIの仕様と条件。
- Hyperliquid・Binance TradFi・dYdX・OKX・Bybit の、日本の居住者に対する公式の利用可否と、金融庁の最新の警告の一覧。
- FX各社（GMOクリック証券、外貨ex、外為どっとコム、DMM FX、SBI FXトレード）とCFD各社の取引API。
- kabuステーションAPIの登録銘柄数の上限・レート制限、moomoo OpenAPIの日本株・先物の対象、IBKR TWS APIの日本の居住者の利用可否、Alpacaの日本の居住者の口座開設。
- 上記は、公式サイトで、取引を始める前に確認します。確認できていない点を、可能として扱いません。
